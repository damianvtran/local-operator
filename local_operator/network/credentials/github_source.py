"""Bounded owner-side GitHub source reads, isolated from provider/MCP workers.

A single daemon worker is retained until its whole read finishes: timing out an
await must not spawn replacement threads around a wedged store or a slow GitHub.
The stored token and the repository policy are read afresh for every completed
flight; only GitHub's "this is a limited token" answer is remembered, briefly and
in memory, under the token's digest. No bearer is kept or persisted.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import dataclasses
import functools
import hashlib
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable

from local_operator.network.credentials import github

# Successful owner grant latency observed in the incident: n=98, p90=.7s,
# max=3.2s. Keep the whole-read deadline ABOVE one GitHub call's own 10s bound, so
# an unreachable GitHub is refused by name (github_token_unverified) rather than
# as a busy owner. It also covers a cold designation listing. This caps caller
# latency, not total background HTTP work: the one worker may finish warming the
# existing enumeration cache after a timeout.
SOURCE_TIMEOUT_S = 12.0
# How long one confirmed token is not asked about again. Shorter than the 900s
# permission lease, so every renewal of a lease re-checks with GitHub; long enough
# that the borrows of one burst of commands share a single round trip.
LIMITED_CHECK_S = 300.0


class SourceBusy(TimeoutError):
    """The whole owner source read missed its bound; nothing is known about the token."""


@dataclasses.dataclass(frozen=True)
class LendSource:
    """What the owner has to lend: ``token``/``expires``/``designated`` for a token only."""

    source: str
    #: Out of ``repr``: asyncio prints a future's result when it reports a problem.
    token: str = dataclasses.field(default="", repr=False)
    expires: str = ""
    designated: Any = None


class NamedExecutor(concurrent.futures.ThreadPoolExecutor):
    """The existing default pool, with bounded names-only timeout diagnostics."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._names_lock = threading.Lock()
        self._names: dict[object, tuple[str, float, bool]] = {}

    def submit(
        self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any
    ) -> concurrent.futures.Future[Any]:
        target = fn.func if isinstance(fn, functools.partial) else fn
        # asyncio.to_thread wraps the real callable in Context.run. Unwrap only
        # that known callable slot, never format its (possibly secret) args.
        if (
            isinstance(fn, functools.partial)
            and isinstance(getattr(target, "__self__", None), contextvars.Context)
            and fn.args
            and callable(fn.args[0])
        ):
            target = fn.args[0]
        name = re.sub(
            r"[^a-zA-Z0-9_.]", "_", getattr(target, "__qualname__", type(target).__name__)
        )[:96]
        slot = object()
        with self._names_lock:
            self._names[slot] = (name, time.monotonic(), False)

        def run() -> Any:
            with self._names_lock:
                self._names[slot] = (name, time.monotonic(), True)
            try:
                return fn(*args, **kwargs)
            finally:
                with self._names_lock:
                    self._names.pop(slot, None)

        try:
            future = super().submit(run)
        except BaseException:
            with self._names_lock:
                self._names.pop(slot, None)
            raise

        def done(_future: Any) -> None:
            if _future.cancelled():
                with self._names_lock:
                    self._names.pop(slot, None)

        future.add_done_callback(done)
        return future

    def diagnostics(self) -> dict[str, Any]:
        with self._names_lock:
            rows = list(self._names.values())
        return {
            "running": sorted({name for name, _at, running in rows if running})[:8],
            "queued": sorted({name for name, _at, running in rows if not running})[:8],
            "queue_wait_ms": int(
                1000
                * max(
                    (time.monotonic() - at for _name, at, running in rows if not running), default=0
                )
            ),
        }


class GithubSource:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._future: concurrent.futures.Future[Any] | None = None
        self._thread: threading.Thread | None = None
        self._epoch = 0
        self._started = 0.0
        self._started_wall = 0.0
        self._deadline = 0.0
        self._wall_deadline = 0.0
        self._closed = False
        #: ``(token digest, expires)`` of the last token GitHub confirmed.
        self._confirmed: tuple[str, str] | None = None
        self._confirmed_at = 0.0
        self._confirmed_wall = 0.0
        self._clock = time.monotonic
        self._wall_clock = time.time

    def diagnostics(self) -> dict[str, int]:
        """Age of the one retained flight; never a token, path or task argument."""
        with self._lock:
            age = max(self._clock() - self._started, self._wall_clock() - self._started_wall, 0)
            return {"flight_age_ms": int(age * 1000) if self._future is not None else 0}

    def invalidate(self) -> None:
        with self._lock:
            self._epoch += 1
            self._confirmed = None

    async def resolve(self, root: Path | None, minter: Any) -> LendSource:
        with self._lock:
            if self._closed:
                raise SourceBusy("the GitHub source reader is closed")
            future = self._future
            if future is None or future.done():
                future = concurrent.futures.Future()
                self._future = future
                self._started = self._clock()
                self._started_wall = self._wall_clock()
                self._deadline = self._started + SOURCE_TIMEOUT_S
                self._wall_deadline = self._started_wall + SOURCE_TIMEOUT_S
                epoch = self._epoch
                self._thread = threading.Thread(
                    # Preserve the owner's existing scope/audit context while
                    # moving its probe off-loop; do not infer it from child env.
                    target=contextvars.copy_context().run,
                    args=(self._run, future, epoch, root, minter),
                    name="mesh-github-source",
                    daemon=True,
                )
                self._thread.start()
            deadline, wall_deadline = self._deadline, self._wall_deadline
            remaining = min(deadline - self._clock(), wall_deadline - self._wall_clock())
        if remaining <= 0:
            raise SourceBusy("the in-flight GitHub source read already timed out")
        try:
            # Shield the flight: cancelling one caller must not cancel a source
            # another caller joined, nor free the slot while its worker runs.
            result = await asyncio.wait_for(asyncio.shield(asyncio.wrap_future(future)), remaining)
        except asyncio.TimeoutError as exc:
            raise SourceBusy("the whole GitHub source read timed out") from exc
        with self._lock:
            if self._closed or result[0] != self._epoch:
                raise SourceBusy("the GitHub source changed during its read")
            # Darwin's monotonic clock can exclude sleep. A resumed owner must
            # not deliver a flight whose wall bound already ran out while its lid
            # was closed. A backwards step fails closed too.
            if self._clock() >= deadline or self._wall_clock() >= wall_deadline:
                raise SourceBusy("the GitHub source read exceeded its wall deadline")
        return result[1]

    def _run(
        self, future: concurrent.futures.Future[Any], epoch: int, root: Path | None, minter: Any
    ) -> None:
        try:
            # The store read can block too; doing it on the loop before this
            # flight would escape the bound.
            source = github.resolve_source(root)
            if source != github.SOURCE_TOKEN:
                # The App mints on its own path, and nothing else is ever lent.
                future.set_result((epoch, LendSource(source)))
                return
            # The hint is read before the token (``check_stored_token``).
            hint = github.source_hint(source, root)
            token = github.read_token_secret(root)
            digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
            expires = self._confirmed_expires(digest)
            if expires is None:
                expires = github.check_stored_token(root, token, hint=hint, minter=minter)
                with self._lock:
                    # A result from before a revoke or panic is not remembered.
                    if self._epoch == epoch and not self._closed:
                        self._confirmed = (digest, expires)
                        self._confirmed_at = self._clock()
                        self._confirmed_wall = self._wall_clock()
            designated = github.designation(root, source=source, token=token, minter=minter)
            future.set_result((epoch, LendSource(source, token, expires, designated)))
        except BaseException as exc:
            future.set_exception(exc)
        finally:
            # The finished flight carries the token; its callers hold their own
            # reference, so this object keeps none between asks.
            with self._lock:
                if self._future is future:
                    self._future = None

    def _confirmed_expires(self, digest: str) -> str | None:
        """The remembered ``expires`` for this exact token, or ``None`` to ask GitHub.

        Both clocks must agree (a monotonic clock can exclude sleep), and a
        remembered answer never outlives the token's own expiry.
        """
        with self._lock:
            if self._confirmed is None or self._confirmed[0] != digest:
                return None
            expires = self._confirmed[1]
            wall = self._wall_clock()
            if not 0 <= self._clock() - self._confirmed_at < LIMITED_CHECK_S:
                return None
            if not 0 <= wall - self._confirmed_wall < LIMITED_CHECK_S:
                return None
        ends = github.expires_at(expires)
        return None if ends and wall >= ends else expires

    def close(self, timeout: float = 5.0) -> None:
        self.invalidate()
        with self._lock:
            self._closed = True
            thread = self._thread
        if thread is not None:
            thread.join(timeout)
