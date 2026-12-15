"""Authenticated loopback HTTP/1.1 client for the Local Operator Computer host.

Mirrors :mod:`local_operator.ui_browser.backend` with the locked ``proto: 1``
transport guarantees:

* Strictly targets ``http://127.0.0.1:<port>`` (no redirects, no proxy/env
  overrides, no external binds).
* Sends ``X-Local-Operator-Computer-Key`` on every call including ``GET /health``
  and ``X-Local-Operator-Computer-Instance`` on every ``POST`` call, and verifies
  the response ``instance_id`` matches the pinned discovery record.
* Agent calls unconditionally stamp ``invocation_source="agent_tool"`` and NEVER
  carry the private direct-UI control token.
* Rediscovery retries ONCE ONLY on definite pre-delivery failure
  (:class:`ComputerPreDeliveryFailure`). Mutating requests (``/act``, ``/batch``,
  ``/lease``, ``/apps`` focus/launch) are NEVER replayed after a timeout, read
  error, or mid-request disconnect where side effects may already have occurred.
* ``status()`` is strictly read-only and NEVER auto-launches the companion.
  Explicit verified launch of the staged companion bundle
  (``~/.local/share/lop/computer/Local Operator Computer.app`` on macOS) is
  opt-in for authorized operations only.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from local_operator.computer_use import state as state_store
from local_operator.computer_use.protocol import (
    HEADER_INSTANCE_ID,
    HEADER_SESSION_KEY,
    PROTO_VERSION,
    ComputerAction,
    ErrorCode,
    HealthResponse,
    HostStatusResult,
    LeaseMode,
    Observation,
    ObserveMode,
    PermissionName,
    Receipt,
    SettleMode,
    Target,
    encode_strict_json,
    parse_health_bytes,
    parse_response_bytes,
)
from local_operator.computer_use.state import BUNDLE_ID, ComputerHostState, Liveness

logger = logging.getLogger(__name__)

HEALTH_PROBE_TIMEOUT_S = 1.5
HEALTH_RETRY_TIMEOUT_S = 5.0
HEALTH_RETRY_BACKOFF_S = 0.5
DEFAULT_CALL_TIMEOUT_S = 30.0
LAUNCH_READY_TIMEOUT_S = 8.0
PROBE_CLI_FLAG = "--lo-computer-probe"
PROBE_MARKER = "LOCAL_OPERATOR_COMPUTER_PROBE "

#: Endpoints whose delivery may cause desktop side effects and therefore must
#: NEVER be replayed after delivery begins.
_MUTATING_ENDPOINTS: frozenset[str] = frozenset({"/act", "/batch", "/lease"})


class ComputerHostUnreachable(RuntimeError):
    """The native Local Operator Computer host is absent or not answering."""


class ComputerPreDeliveryFailure(ComputerHostUnreachable):
    """Failure definitely occurred before the host accepted the RPC request.

    Safe to trigger at most ONE rediscovery of ``host.json`` and one re-attempt
    against a newly rotated host generation.
    """


class ComputerHostError(RuntimeError):
    """Typed ``ok: false`` error envelope returned by the companion host."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        details: dict[str, Any] | None = None,
        http_status: int = 400,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable
        self.details = dict(details or {})
        self.http_status = http_status


@dataclass(frozen=True)
class CompanionProbeResult:
    """Verified metadata returned by ``<companion> --lo-computer-probe``."""

    ok: bool
    path: Path
    proto: int = 0
    platform: str = ""
    arch: str = ""
    bundle_id: str = ""
    version: str = ""
    cdhash: str | None = None
    error: str = ""


def default_staged_companion_path(home: Path | None = None) -> Path:
    """Default staged location of the native Local Operator Computer companion."""
    base = (home if home is not None else Path.home()) / ".local" / "share" / "lop" / "computer"
    if sys.platform == "darwin":
        return base / "Local Operator Computer.app"
    if sys.platform == "win32":
        return base / "local-operator-computer.exe"
    return base / "local-operator-computer"


def companion_executable_for(staged_path: Path) -> Path:
    """Resolve the executable inside a macOS ``.app`` bundle or return binary path."""
    if sys.platform == "darwin" and staged_path.suffix == ".app":
        candidates = (
            staged_path / "Contents" / "MacOS" / "Local Operator Computer",
            staged_path / "Contents" / "MacOS" / "local-operator-computer",
        )
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return candidates[0]
    return staged_path


def verify_staged_companion(
    staged_path: Path | None = None,
    *,
    timeout_s: float = 5.0,
    verify_codesign: bool = True,
) -> CompanionProbeResult:
    """Verify the staged companion binary via ``--lo-computer-probe`` (no UI/prompts).

    Read-only: never launches the daemon, opens a window, registers a hotkey,
    or triggers an OS permission prompt.
    """
    target = staged_path if staged_path is not None else default_staged_companion_path()
    if not target.exists():
        return CompanionProbeResult(ok=False, path=target, error="staged companion not found")
    if target.is_symlink():
        return CompanionProbeResult(
            ok=False, path=target, error="staged companion must not be a symlink"
        )
    executable = companion_executable_for(target)
    if not executable.is_file() or executable.is_symlink():
        return CompanionProbeResult(
            ok=False, path=target, error=f"companion executable missing: {executable}"
        )

    cdhash: str | None = None
    if verify_codesign and sys.platform == "darwin" and target.suffix == ".app":
        try:
            cs = subprocess.run(
                ["/usr/bin/codesign", "--verify", "--deep", "--strict", str(target)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            if cs.returncode != 0:
                return CompanionProbeResult(
                    ok=False,
                    path=target,
                    error=f"codesign verification failed: {(cs.stderr or cs.stdout).strip()[:200]}",
                )
            info = subprocess.run(
                ["/usr/bin/codesign", "-dvv", str(target)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            for line in (info.stderr or "").splitlines():
                if line.startswith("CDHash="):
                    cdhash = line.split("=", 1)[1].strip()
                    break
        except (OSError, subprocess.SubprocessError) as exc:
            return CompanionProbeResult(
                ok=False, path=target, error=f"codesign check failed: {exc}"
            )

    try:
        proc = subprocess.run(
            [str(executable), PROBE_CLI_FLAG],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return CompanionProbeResult(ok=False, path=target, error=f"probe failed: {exc}")

    if proc.returncode != 0:
        return CompanionProbeResult(
            ok=False,
            path=target,
            cdhash=cdhash,
            error=f"probe exited {proc.returncode}: {(proc.stderr or proc.stdout).strip()[:200]}",
        )

    probe_json: dict[str, Any] | None = None
    for line in proc.stdout.splitlines():
        if line.startswith(PROBE_MARKER):
            try:
                parsed = json.loads(line[len(PROBE_MARKER) :])
                if isinstance(parsed, dict):
                    probe_json = parsed
                    break
            except json.JSONDecodeError:
                pass
    if probe_json is None:
        return CompanionProbeResult(
            ok=False,
            path=target,
            cdhash=cdhash,
            error="probe output missing LOCAL_OPERATOR_COMPUTER_PROBE JSON marker",
        )
    if probe_json.get("ok") is not True or probe_json.get("proto") != PROTO_VERSION:
        return CompanionProbeResult(
            ok=False,
            path=target,
            cdhash=cdhash,
            error=f"probe contract mismatch: {probe_json!r}",
        )
    if probe_json.get("bundle_id") != BUNDLE_ID:
        return CompanionProbeResult(
            ok=False,
            path=target,
            cdhash=cdhash,
            error=f"unexpected bundle_id: {probe_json.get('bundle_id')!r}",
        )
    return CompanionProbeResult(
        ok=True,
        path=target,
        proto=int(probe_json["proto"]),
        platform=str(probe_json.get("platform", "")),
        arch=str(probe_json.get("arch", "")),
        bundle_id=str(probe_json.get("bundle_id", "")),
        version=str(probe_json.get("version", "")),
        cdhash=cdhash,
    )


def _record_identity(record: ComputerHostState) -> tuple[int, int, str, str]:
    return (record.pid, record.port, record.instance_id, record.session_key)


def _is_mutating(endpoint: str, params: Mapping[str, Any]) -> bool:
    if endpoint in _MUTATING_ENDPOINTS:
        return True
    if endpoint == "/apps" and params.get("operation") in ("focus", "launch"):
        return True
    return False


class ComputerHostClient:
    """Authenticated ``proto: 1`` loopback HTTP/1.1 client for agent tool calls."""

    def __init__(
        self,
        root: Path | None = None,
        *,
        staged_path: Path | None = None,
        verify_codesign: bool = True,
    ) -> None:
        self._root = root
        self._staged_path = staged_path
        self._verify_codesign = verify_codesign

    @property
    def root(self) -> Path | None:
        return self._root

    def _read_state(self) -> ComputerHostState | None:
        return state_store.read(self._root)

    def _base_url(self, current: ComputerHostState) -> str:
        # Hardcoded loopback host: discovery records carry only an integer port.
        return f"http://127.0.0.1:{current.port}"

    def _health_headers(self, current: ComputerHostState) -> dict[str, str]:
        return {HEADER_SESSION_KEY: current.session_key}

    def _post_headers(self, current: ComputerHostState) -> dict[str, str]:
        return {
            HEADER_SESSION_KEY: current.session_key,
            HEADER_INSTANCE_ID: current.instance_id,
            "Content-Type": "application/json",
        }

    def _make_client(self, timeout_s: float) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_s),
            follow_redirects=False,
            trust_env=False,
        )

    async def probe_health(
        self,
        current: ComputerHostState,
        *,
        deadline: float | None = None,
    ) -> HealthResponse:
        """Bounded ``GET /health`` probe with at most one retry on timeout."""
        loop = asyncio.get_running_loop()
        budgets = (HEALTH_PROBE_TIMEOUT_S, HEALTH_RETRY_TIMEOUT_S)
        last_exc: Exception | None = None
        for attempt, budget in enumerate(budgets):
            if attempt > 0:
                # Abandon retry early if host.json rotated to a new instance.
                latest = self._read_state()
                if latest is not None and _record_identity(latest) != _record_identity(current):
                    raise ComputerPreDeliveryFailure("host.json rotated during health retry")
                sleep_s = HEALTH_RETRY_BACKOFF_S
                if deadline is not None:
                    sleep_s = min(sleep_s, max(0.0, deadline - loop.time()))
                if sleep_s > 0:
                    await asyncio.sleep(sleep_s)

            req_timeout = budget
            if deadline is not None:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise ComputerPreDeliveryFailure(
                        "computer host deadline exhausted before health probe"
                    )
                req_timeout = min(req_timeout, remaining)

            try:
                async with self._make_client(req_timeout) as client:
                    resp = await client.get(
                        f"{self._base_url(current)}/health",
                        headers=self._health_headers(current),
                    )
            except httpx.TimeoutException as exc:
                last_exc = exc
                continue
            except httpx.ConnectError as exc:
                raise ComputerPreDeliveryFailure(
                    f"Local Operator Computer is not answering on 127.0.0.1:{current.port}"
                ) from exc
            except httpx.HTTPError as exc:
                raise ComputerPreDeliveryFailure(
                    f"Local Operator Computer health probe failed: {exc}"
                ) from exc

            if resp.status_code == 401:
                raise ComputerPreDeliveryFailure(
                    "Local Operator Computer rejected the state-file session key"
                )
            if resp.status_code != 200:
                raise ComputerPreDeliveryFailure(
                    f"Local Operator Computer /health returned HTTP {resp.status_code}"
                )
            try:
                health = parse_health_bytes(resp.content)
            except Exception as exc:  # noqa: BLE001
                raise ComputerPreDeliveryFailure(
                    f"Local Operator Computer /health returned invalid JSON: {exc}"
                ) from exc

            if health.instance_id != current.instance_id:
                raise ComputerPreDeliveryFailure(
                    "Local Operator Computer instance_id mismatch (host restarted or port recycled)"
                )
            if not health.ok or not health.ready:
                raise ComputerPreDeliveryFailure("Local Operator Computer reported not ready")
            return health

        raise ComputerPreDeliveryFailure(
            f"Local Operator Computer /health timed out: {last_exc}"
        )

    async def launch_verified_companion(
        self,
        *,
        timeout_s: float = LAUNCH_READY_TIMEOUT_S,
        extra_args: Sequence[str] = ("--daemon",),
    ) -> ComputerHostState:
        """Explicitly verify and launch the staged companion binary, awaiting readiness."""
        probe = await asyncio.to_thread(
            verify_staged_companion,
            self._staged_path,
            verify_codesign=self._verify_codesign,
        )
        if not probe.ok:
            raise ComputerHostUnreachable(
                f"Cannot launch Local Operator Computer: {probe.error}"
            )
        executable = companion_executable_for(probe.path)
        env = dict(os.environ)
        if self._root is not None:
            env["LOCAL_OPERATOR_CONFIG_DIR"] = str(self._root)

        if sys.platform == "darwin" and probe.path.suffix == ".app" and self._root is None:
            cmd = ["/usr/bin/open", "-g", "-a", str(probe.path), "--args", *extra_args]
        else:
            cmd = [str(executable), *extra_args]

        try:
            subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=env,
                start_new_session=True,
            )
        except OSError as exc:
            raise ComputerHostUnreachable(
                f"Failed to launch Local Operator Computer: {exc}"
            ) from exc

        deadline = asyncio.get_running_loop().time() + timeout_s
        while asyncio.get_running_loop().time() < deadline:
            live, current = state_store.liveness(self._root)
            if live is Liveness.FRESH and current is not None:
                try:
                    await self.probe_health(current, deadline=deadline)
                    return current
                except ComputerHostUnreachable:
                    pass
            await asyncio.sleep(0.15)
        raise ComputerHostUnreachable(
            f"Local Operator Computer did not become ready within {timeout_s:.1f}s"
        )

    async def _discover_live_state(
        self,
        *,
        auto_start: bool,
        deadline: float,
    ) -> ComputerHostState:
        live, current = state_store.liveness(self._root)
        if current is None or live is Liveness.ABSENT:
            if auto_start:
                remaining = max(1.0, deadline - asyncio.get_running_loop().time())
                return await self.launch_verified_companion(
                    timeout_s=min(LAUNCH_READY_TIMEOUT_S, remaining)
                )
            raise ComputerHostUnreachable(
                "Local Operator Computer is not running (no live host.json). "
                "Start it with 'lop computer start' or open the desktop app."
            )
        if current.proto != PROTO_VERSION:
            raise ComputerHostError(
                ErrorCode.PROTO_MISMATCH.value,
                f"Local Operator Computer protocol mismatch: host proto={current.proto}, "
                f"expected proto={PROTO_VERSION}. Update Local Operator Computer.",
                retryable=False,
                http_status=426,
            )
        return current

    async def call(
        self,
        endpoint: str,
        params: Mapping[str, Any],
        *,
        session_id: str,
        turn_id: str | None = None,
        worker_id: str | None = None,
        lease_id: str | None = None,
        timeout_s: float = DEFAULT_CALL_TIMEOUT_S,
        auto_start: bool = False,
    ) -> dict[str, Any]:
        """Execute one authenticated ``POST`` RPC call as ``invocation_source="agent_tool"``.

        Guarantees:
        - ``invocation_source`` is unconditionally ``"agent_tool"`` (never ``direct_ui``).
        - Rediscovers and retries ONCE ONLY when a definite pre-delivery failure
          occurs (health probe failure or ``ConnectError`` before dispatch).
        - NEVER replays mutating requests after dispatch begins.
        """
        if not endpoint.startswith("/"):
            raise ValueError(f"endpoint must start with '/': {endpoint!r}")
        if not session_id.strip():
            raise ValueError("session_id must be non-empty")

        mutating = _is_mutating(endpoint, params)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(1.0, float(timeout_s))
        rediscovered = False

        while True:
            current = await self._discover_live_state(auto_start=auto_start, deadline=deadline)
            try:
                await self.probe_health(current, deadline=deadline)
            except ComputerPreDeliveryFailure:
                if not rediscovered:
                    latest = self._read_state()
                    if latest is not None and _record_identity(latest) != _record_identity(current):
                        rediscovered = True
                        continue
                    if auto_start:
                        rediscovered = True
                        remaining = max(1.0, deadline - loop.time())
                        await self.launch_verified_companion(
                            timeout_s=min(LAUNCH_READY_TIMEOUT_S, remaining)
                        )
                        continue
                raise

            request_id = uuid.uuid4().hex
            # Unconditionally stamp agent_tool — never trust caller overrides.
            envelope = {
                "proto": PROTO_VERSION,
                "request_id": request_id,
                "invocation_source": "agent_tool",
                "session_id": session_id,
                "turn_id": turn_id,
                "worker_id": worker_id,
                "lease_id": lease_id,
                "params": dict(params),
            }
            body = encode_strict_json(envelope)
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise ComputerHostError(
                    ErrorCode.TIMEOUT.value,
                    f"computer RPC '{endpoint}' deadline exhausted before send",
                    retryable=not mutating,
                    http_status=504,
                )

            try:
                async with self._make_client(remaining) as client:
                    resp = await client.post(
                        f"{self._base_url(current)}{endpoint}",
                        content=body,
                        headers=self._post_headers(current),
                    )
            except httpx.ConnectError as exc:
                # ConnectError is a definite pre-delivery failure (no bytes reached host).
                if not rediscovered:
                    latest = self._read_state()
                    if latest is not None and _record_identity(latest) != _record_identity(current):
                        rediscovered = True
                        continue
                raise ComputerPreDeliveryFailure(
                    f"Local Operator Computer refused connection on 127.0.0.1:{current.port}"
                ) from exc
            except httpx.TimeoutException as exc:
                # NEVER replay after a request was dispatched: mutating side effects
                # may already have occurred on the desktop.
                raise ComputerHostError(
                    ErrorCode.TIMEOUT.value,
                    f"Local Operator Computer accepted '{endpoint}' but did not answer "
                    f"within {timeout_s:.1f}s (not replayed).",
                    retryable=not mutating,
                    http_status=504,
                ) from exc
            except httpx.HTTPError as exc:
                # Mid-request disconnect/read error: NEVER replay mutating calls.
                raise ComputerHostUnreachable(
                    f"Local Operator Computer connection failed during '{endpoint}': {exc}"
                ) from exc

            if resp.status_code == 401:
                if not rediscovered and not mutating:
                    latest = self._read_state()
                    if latest is not None and _record_identity(latest) != _record_identity(current):
                        rediscovered = True
                        continue
                raise ComputerHostError(
                    ErrorCode.UNAUTHORIZED.value,
                    "Local Operator Computer rejected the state-file authentication key.",
                    retryable=False,
                    http_status=401,
                )

            try:
                parsed = parse_response_bytes(resp.content)
            except Exception as exc:  # noqa: BLE001
                raise ComputerHostError(
                    ErrorCode.INTERNAL_ERROR.value,
                    "Local Operator Computer returned invalid response "
                    f"(HTTP {resp.status_code}): {exc}",
                    retryable=False,
                    http_status=resp.status_code,
                ) from exc

            if parsed.instance_id != current.instance_id:
                raise ComputerHostError(
                    ErrorCode.INSTANCE_MISMATCH.value,
                    "Local Operator Computer response instance_id did not match pinned host.",
                    retryable=False,
                    http_status=409,
                )
            if parsed.request_id != request_id:
                raise ComputerHostError(
                    ErrorCode.INTERNAL_ERROR.value,
                    "Local Operator Computer response request_id did not match request.",
                    retryable=False,
                    http_status=502,
                )

            if parsed.ok:
                return dict(parsed.result)
            raise ComputerHostError(
                parsed.error.code,
                parsed.error.message,
                retryable=parsed.error.retryable,
                details=dict(parsed.error.details),
                http_status=resp.status_code,
            )

    async def status(
        self,
        *,
        session_id: str,
        turn_id: str | None = None,
        worker_id: str | None = None,
        timeout_s: float = 10.0,
    ) -> HostStatusResult:
        """Strictly read-only status query: NEVER auto-starts the companion."""
        raw = await self.call(
            "/status",
            {},
            session_id=session_id,
            turn_id=turn_id,
            worker_id=worker_id,
            timeout_s=timeout_s,
            auto_start=False,
        )
        return HostStatusResult.model_validate(raw)

    async def apps(
        self,
        *,
        operation: str,
        session_id: str,
        target: Target | None = None,
        turn_id: str | None = None,
        worker_id: str | None = None,
        lease_id: str | None = None,
        auto_start: bool = False,
        timeout_s: float = DEFAULT_CALL_TIMEOUT_S,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"operation": operation}
        if target is not None:
            params["target"] = target.model_dump(mode="json", exclude_none=True)
        return await self.call(
            "/apps",
            params,
            session_id=session_id,
            turn_id=turn_id,
            worker_id=worker_id,
            lease_id=lease_id,
            auto_start=auto_start,
            timeout_s=timeout_s,
        )

    async def observe(
        self,
        *,
        target: Target,
        mode: ObserveMode,
        session_id: str,
        base_observation_id: str | None = None,
        max_depth: int | None = None,
        line_budget: int | None = None,
        scale: float | None = None,
        turn_id: str | None = None,
        worker_id: str | None = None,
        lease_id: str | None = None,
        auto_start: bool = False,
        timeout_s: float = DEFAULT_CALL_TIMEOUT_S,
    ) -> Observation:
        params: dict[str, Any] = {
            "target": target.model_dump(mode="json", exclude_none=True),
            "mode": mode,
        }
        if base_observation_id is not None:
            params["base_observation_id"] = base_observation_id
        if max_depth is not None:
            params["max_depth"] = max_depth
        if line_budget is not None:
            params["line_budget"] = line_budget
        if scale is not None:
            params["scale"] = scale
        raw = await self.call(
            "/observe",
            params,
            session_id=session_id,
            turn_id=turn_id,
            worker_id=worker_id,
            lease_id=lease_id,
            auto_start=auto_start,
            timeout_s=timeout_s,
        )
        return Observation.model_validate(raw)

    async def act(
        self,
        *,
        action: ComputerAction,
        session_id: str,
        settle: SettleMode = "change",
        turn_id: str | None = None,
        worker_id: str | None = None,
        lease_id: str | None = None,
        auto_start: bool = False,
        timeout_s: float = DEFAULT_CALL_TIMEOUT_S,
    ) -> Receipt:
        params: dict[str, Any] = {
            "action": action.model_dump(mode="json", exclude_none=True),
            "settle": settle,
        }
        raw = await self.call(
            "/act",
            params,
            session_id=session_id,
            turn_id=turn_id,
            worker_id=worker_id,
            lease_id=lease_id,
            auto_start=auto_start,
            timeout_s=timeout_s,
        )
        return Receipt.model_validate(raw)

    async def batch(
        self,
        *,
        actions: Sequence[ComputerAction],
        session_id: str,
        settle: SettleMode = "change",
        turn_id: str | None = None,
        worker_id: str | None = None,
        lease_id: str | None = None,
        auto_start: bool = False,
        timeout_s: float = 60.0,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "actions": [a.model_dump(mode="json", exclude_none=True) for a in actions],
            "settle": settle,
        }
        return await self.call(
            "/batch",
            params,
            session_id=session_id,
            turn_id=turn_id,
            worker_id=worker_id,
            lease_id=lease_id,
            auto_start=auto_start,
            timeout_s=timeout_s,
        )

    async def lease_acquire(
        self,
        *,
        mode: LeaseMode,
        target: Target,
        session_id: str,
        ttl_s: int | None = None,
        turn_id: str | None = None,
        worker_id: str | None = None,
        auto_start: bool = False,
        timeout_s: float = 15.0,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "operation": "acquire",
            "mode": mode,
            "target": target.model_dump(mode="json", exclude_none=True),
        }
        if ttl_s is not None:
            params["ttl_s"] = ttl_s
        return await self.call(
            "/lease",
            params,
            session_id=session_id,
            turn_id=turn_id,
            worker_id=worker_id,
            auto_start=auto_start,
            timeout_s=timeout_s,
        )

    async def lease_renew(
        self,
        *,
        lease_id: str,
        session_id: str,
        turn_id: str | None = None,
        worker_id: str | None = None,
        timeout_s: float = 10.0,
    ) -> dict[str, Any]:
        return await self.call(
            "/lease",
            {"operation": "renew"},
            session_id=session_id,
            turn_id=turn_id,
            worker_id=worker_id,
            lease_id=lease_id,
            auto_start=False,
            timeout_s=timeout_s,
        )

    async def lease_release(
        self,
        *,
        lease_id: str | None,
        session_id: str,
        turn_id: str | None = None,
        worker_id: str | None = None,
        timeout_s: float = 10.0,
    ) -> dict[str, Any]:
        return await self.call(
            "/lease",
            {"operation": "release"},
            session_id=session_id,
            turn_id=turn_id,
            worker_id=worker_id,
            lease_id=lease_id,
            auto_start=False,
            timeout_s=timeout_s,
        )

    async def permissions_guide(
        self,
        *,
        permission: PermissionName,
        session_id: str,
        turn_id: str | None = None,
        worker_id: str | None = None,
        timeout_s: float = 10.0,
    ) -> dict[str, Any]:
        """Query permission state/instructions; ``open`` is ALWAYS False for agents."""
        return await self.call(
            "/permissions/guide",
            {"permission": permission, "open": False},
            session_id=session_id,
            turn_id=turn_id,
            worker_id=worker_id,
            auto_start=False,
            timeout_s=timeout_s,
        )


async def release_session_lease_best_effort(
    session_id: str,
    *,
    root: Path | None = None,
    lease_id: str | None = None,
) -> bool:
    """Release any active companion lease held by ``session_id`` without raising."""
    if not session_id or not state_store.advertisable(root):
        return False
    client = ComputerHostClient(root)
    try:
        await client.lease_release(
            lease_id=lease_id,
            session_id=session_id,
            timeout_s=3.0,
        )
        return True
    except Exception:  # noqa: BLE001 - teardown cleanup never masks caller error
        logger.debug("best-effort computer lease release skipped/failed", exc_info=True)
        return False


__all__ = [
    "DEFAULT_CALL_TIMEOUT_S",
    "HEALTH_PROBE_TIMEOUT_S",
    "HEALTH_RETRY_BACKOFF_S",
    "HEALTH_RETRY_TIMEOUT_S",
    "LAUNCH_READY_TIMEOUT_S",
    "PROBE_CLI_FLAG",
    "PROBE_MARKER",
    "CompanionProbeResult",
    "ComputerHostClient",
    "ComputerHostError",
    "ComputerHostUnreachable",
    "ComputerPreDeliveryFailure",
    "companion_executable_for",
    "default_staged_companion_path",
    "release_session_lease_best_effort",
    "verify_staged_companion",
]
