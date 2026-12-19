"""Periodic lightweight async recovery probe after transient failover.

WHY THIS EXISTS. When a session fails over from its primary model to a
configured fallback because of a temporary/transient fault (HTTP 5xx, timeout,
dropped connection, or quota without ``usageAwareFallback``), leaving it on a
fallback for hours degrades quality unnecessarily, while retrying the full
conversation prompt every 60 seconds wastes tokens and stalls interactive turns.

This module runs a minimal, isolated, out-of-band probe (``"ping"``,
``max_tokens=16``, no system prompt, no tools, 10 s timeout, calling
``stream_with_failover`` directly so it bypasses ``SessionStreamFn.__call__``
spend/analytics/transcript/route-state side effects) on a configurable cadence
(default 15 min initial delay, 30 min interval). Probes are deduplicated
process-wide with single-flight sharing and a 60 s success TTL keyed on
``(provider, model_id, base_url)`` so N concurrent sessions pinned off the same
primary send at most ONE probe per window.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import time
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Final, Literal

if TYPE_CHECKING:
    from local_operator.harness.types import ChatRequest, ModelSpec
    from local_operator.providers.failover import (
        ClientFactory,
        FailoverAuthStore,
        FailoverRouteState,
    )

logger = logging.getLogger(__name__)

RECOVERY_PROBE_TIMEOUT_S: Final = 10.0
RECOVERY_PROBE_MAX_TOKENS: Final = 16
RECOVERY_PROBE_SUCCESS_TTL_S: Final = 60.0

ProbeOutcome = Literal["healthy", "stop_probing", "transient_failure"]
ProbeKey = tuple[str, str, str]


@dataclasses.dataclass
class _InFlightProbe:
    task: asyncio.Task[ProbeOutcome]
    waiters: int = 0


#: Process-wide 60 s success cache: ``(provider, model_id, base_url) -> monotonic_s``.
#: Failures are NEVER cached past the shared in-flight batch.
_SUCCESS_CACHE: dict[ProbeKey, float] = {}

#: Process-wide single-flight map scoped per event loop so tests with fresh loops
#: never collide on cross-loop futures.
_IN_FLIGHT: dict[tuple[asyncio.AbstractEventLoop, ProbeKey], _InFlightProbe] = {}


def reset_recovery_probe_cache() -> None:
    """Clear the process-wide probe success cache and in-flight table (for tests)."""
    _SUCCESS_CACHE.clear()
    _IN_FLIGHT.clear()


def probe_key(spec: "ModelSpec") -> ProbeKey:
    """Stable deduplication key for a primary model endpoint."""
    return (spec.provider, spec.model_id, spec.base_url or "")


def build_recovery_probe_request(primary_spec: "ModelSpec") -> "ChatRequest":
    """Build the smallest valid isolated request that exercises ``primary_spec``.

    Clears ``reasoning_effort`` and ``fast_mode`` so reasoning/speed knobs do
    not inflate probe latency or token spend, and sets ``isolated=True`` so
    ``stream_with_failover`` skips retries, fallback walks, route-state writes,
    and mutable credential blocks/demotions.
    """
    from local_operator.harness.types import ChatRequest, Message

    probe_spec = primary_spec.model_copy(update={"reasoning_effort": None, "fast_mode": False})
    return ChatRequest(
        model=probe_spec,
        system_blocks=[],
        messages=[Message.user("ping")],
        tools=[],
        tool_choice="none",
        max_tokens=RECOVERY_PROBE_MAX_TOKENS,
        cache_markers="none",
        isolated=True,
        purpose="recovery_probe",
    )


async def run_recovery_probe(
    primary_spec: "ModelSpec",
    auth_store: "FailoverAuthStore",
    settings: Mapping[str, Any] | None,
    client_for: "ClientFactory",
    *,
    session_id: str | None = None,
    timeout_s: float = RECOVERY_PROBE_TIMEOUT_S,
) -> ProbeOutcome:
    """Execute one bounded, isolated recovery probe against ``primary_spec``.

    Calls :func:`stream_with_failover` directly rather than
    ``SessionStreamFn.__call__`` so probe traffic produces zero spend/analytics,
    transcript, context-tracker, or route-state side effects.
    """
    from local_operator.harness.types import StreamEndEvent
    from local_operator.providers.failover import (
        PREWIRE_REFUSAL_ATTR,
        ProviderError,
        stream_with_failover,
    )

    probe_request = build_recovery_probe_request(primary_spec)
    stream = stream_with_failover(
        probe_request,
        auth_store,
        settings,
        client_for,
        session_id=session_id,
        route_state=None,
    )
    terminal: StreamEndEvent | None = None
    try:
        async with asyncio.timeout(timeout_s):
            async for event in stream:
                if isinstance(event, StreamEndEvent):
                    terminal = event
    except asyncio.CancelledError:
        raise
    except ProviderError as exc:
        if (
            exc.kind in ("auth", "billing", "request")
            or exc.status == 402
            or (
                not exc.retryable
                and (exc.request_sent is False or bool(getattr(exc, PREWIRE_REFUSAL_ATTR, False)))
            )
        ):
            return "stop_probing"
        return "transient_failure"
    except (TimeoutError, Exception):  # noqa: BLE001 — probes never propagate faults
        return "transient_failure"
    finally:
        try:
            aclose = getattr(stream, "aclose", None)
            if callable(aclose):
                close_res = aclose()
                if asyncio.iscoroutine(close_res) or hasattr(close_res, "__await__"):
                    await close_res  # type: ignore[misc]
        except Exception:  # noqa: BLE001 — cleanup must never raise
            pass

    if terminal is not None and terminal.error is None and terminal.stop_reason != "aborted":
        # Any clean terminal (including empty-text ``stop_reason="length"``
        # capped at 16 tokens) proves the endpoint is accepting requests again.
        return "healthy"
    return "transient_failure"


async def probe_primary_deduped(
    primary_spec: "ModelSpec",
    auth_store: "FailoverAuthStore",
    settings: Mapping[str, Any] | None,
    client_for: "ClientFactory",
    *,
    session_id: str | None = None,
    timeout_s: float = RECOVERY_PROBE_TIMEOUT_S,
    now_fn: Callable[[], float] = time.monotonic,
) -> ProbeOutcome:
    """Single-flight deduplicated probe with a 60 s success-only TTL."""
    key = probe_key(primary_spec)
    cached_at = _SUCCESS_CACHE.get(key)
    if cached_at is not None and (now_fn() - cached_at) < RECOVERY_PROBE_SUCCESS_TTL_S:
        return "healthy"

    loop = asyncio.get_running_loop()
    slot_key = (loop, key)
    entry = _IN_FLIGHT.get(slot_key)
    if entry is None or entry.task.done():

        async def _execute() -> ProbeOutcome:
            try:
                outcome = await run_recovery_probe(
                    primary_spec,
                    auth_store,
                    settings,
                    client_for,
                    session_id=session_id,
                    timeout_s=timeout_s,
                )
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 — fail safe to transient
                outcome = "transient_failure"
            finally:
                if _IN_FLIGHT.get(slot_key) is entry:
                    _IN_FLIGHT.pop(slot_key, None)
            if outcome == "healthy":
                _SUCCESS_CACHE[key] = now_fn()
            return outcome

        entry = _InFlightProbe(
            task=loop.create_task(_execute(), name=f"recovery-probe-rpc:{key[0]}/{key[1]}")
        )
        _IN_FLIGHT[slot_key] = entry

    entry.waiters += 1
    try:
        # Shield so one session closing/cancelling does not abort a shared
        # single-flight probe still awaited by another session; when the LAST
        # waiter leaves, we cancel the underlying task below so teardown leaks
        # zero background tasks.
        return await asyncio.shield(entry.task)
    finally:
        entry.waiters -= 1
        if entry.waiters <= 0 and not entry.task.done():
            entry.task.cancel()
            try:
                await entry.task
            except (asyncio.CancelledError, Exception):
                pass
            if _IN_FLIGHT.get(slot_key) is entry:
                _IN_FLIGHT.pop(slot_key, None)


class RecoveryProbeController:
    """Session-owned background loop that probes a transiently failed primary.

    Owned 1:1 by :class:`~local_operator.model.configure.SessionStreamFn` (so
    forked child streams get their own independent controller). Never raises
    unhandled exceptions, re-reads live ``RetrySettings`` on every wakeup, and
    cancels cleanly before the stream's HTTP client closes.
    """

    def __init__(
        self,
        *,
        route_state: "FailoverRouteState",
        auth_store: "FailoverAuthStore",
        get_settings: Callable[[], Mapping[str, Any] | None],
        get_primary_spec: Callable[[], "ModelSpec | None"],
        client_for: "ClientFactory",
        session_id: str | None = None,
    ) -> None:
        self._route_state = route_state
        self._auth_store = auth_store
        self._get_settings = get_settings
        self._get_primary_spec = get_primary_spec
        self._client_for = client_for
        self._session_id = session_id
        self._task: asyncio.Task[None] | None = None

    @property
    def is_running(self) -> bool:
        return self._task is not None and not self._task.done()

    def ensure_started(self) -> None:
        """Start the probe loop if a running event loop exists and probing is due."""
        from local_operator.providers.failover import RetrySettings

        retry = RetrySettings.from_settings(self._get_settings())
        if (
            not retry.recovery_probe_enabled
            or self._route_state.active is None
            or not self._route_state.probe_eligible
            or (
                self._route_state.next_probe_at_ms <= 0
                and not self._route_state.primary_probe_pending
            )
        ):
            self._route_state.notify_probe_wake()
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # Synchronous context (e.g. ``restore_fallback`` at boot before the
            # first async turn): defer spawn until the first async entry.
            return
        if self._task is None or self._task.done():
            self._task = loop.create_task(
                self._run(),
                name=f"recovery-probe:{self._session_id or 'session'}",
            )
        else:
            self._route_state.notify_probe_wake()

    def cancel(self) -> None:
        """Synchronously cancel any running probe loop (e.g. explicit model switch)."""
        task, self._task = self._task, None
        if task is not None and not task.done():
            task.cancel()
        self._route_state.notify_probe_wake()

    async def aclose(self) -> None:
        """Cancel and await the probe loop before closing shared HTTP transport."""
        task, self._task = self._task, None
        if task is None or task.done():
            return
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass

    async def _run(self) -> None:
        from local_operator.providers.failover import RetrySettings

        wake = self._route_state.probe_wake_event()
        try:
            while True:
                wake.clear()
                retry = RetrySettings.from_settings(self._get_settings())
                if (
                    self._route_state.active is None
                    or not self._route_state.probe_eligible
                    or not retry.recovery_probe_enabled
                ):
                    return
                if (
                    self._route_state.primary_probe_pending
                    or self._route_state.next_probe_at_ms <= 0
                ):
                    # A real-turn probe is already armed; wait quietly for the
                    # turn to either clear the route (exit) or rearm cooldown
                    # (resume periodic probing).
                    await wake.wait()
                    continue
                now_ms = int(time.time() * 1000)
                delay_ms = self._route_state.next_probe_at_ms - now_ms
                if delay_ms > 0:
                    try:
                        async with asyncio.timeout(delay_ms / 1000.0):
                            await wake.wait()
                    except TimeoutError:
                        pass
                    continue
                primary_spec = self._get_primary_spec()
                if primary_spec is None or primary_spec.provider == "google-ai-ultra":
                    return
                # Refresh interval from live config so runtime edits take effect.
                self._route_state.probe_interval_ms = retry.recovery_probe_interval_ms
                outcome = await probe_primary_deduped(
                    primary_spec,
                    self._auth_store,
                    self._get_settings(),
                    self._client_for,
                    session_id=self._session_id,
                )
                # Re-check live state after awaiting the wire probe.
                retry_after = RetrySettings.from_settings(self._get_settings())
                if (
                    self._route_state.active is None
                    or not self._route_state.probe_eligible
                    or not retry_after.recovery_probe_enabled
                ):
                    return
                if outcome == "healthy":
                    logger.info(
                        "recovery probe succeeded for %s/%s; arming primary return on next turn",
                        primary_spec.provider,
                        primary_spec.model_id,
                    )
                    self._route_state.schedule_primary_probe(
                        "primary model recovered (background probe)"
                    )
                elif outcome == "stop_probing":
                    logger.info(
                        "recovery probe hit permanent refusal for %s/%s; stopping probes",
                        primary_spec.provider,
                        primary_spec.model_id,
                    )
                    self._route_state.stop_probing()
                    return
                else:
                    logger.debug(
                        "recovery probe still failing for %s/%s; next attempt in %dms",
                        primary_spec.provider,
                        primary_spec.model_id,
                        self._route_state.probe_interval_ms,
                    )
                    self._route_state.record_probe_failure()
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 — background probes must never surface unhandled
            logger.debug("recovery probe controller stopped unexpectedly", exc_info=True)
