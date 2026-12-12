"""Destination-specific CROSS-PROCESS dispatch gate for Guard v2 uploads (C4 step 3a).

WHAT IT IS FOR.
A signed batch is built under ``handoff_lock`` and then sent OUTSIDE it, so a
Stop that lands between "signed" and "first body byte" could not stop the POST.
The gate closes that window without making Stop wait on a network call:

* Every sender takes the gate for ONE destination ``(account, tenant,
  install)``, re-reads the durable authority cut under it at the last point
  before the body is written, and releases it once the body is handed to the
  transport -- NOT when the response arrives. The gate therefore serializes
  senders and names the one attempt currently handing its body over.
* It does NOT gate Stop. Stop commits the durable cut first (the consent row)
  and only then purges; it never takes this gate, so a stalled or slow-drip
  receiver cannot delay a Stop. :func:`dispatch_in_progress` lets a caller ask
  non-blockingly whether a body is mid-handoff ("already dispatching") instead
  of promising a cancellation it cannot deliver.

FAIL CLOSED.
Exclusion across OS processes is the whole point, so a platform or filesystem
that cannot provide it (no ``fcntl``, ``flock`` refused, e.g. the process-only
Windows / non-flock fallback ``handoff_lock`` silently tolerates) gets NO
dispatch: :class:`DispatchGateUnavailable`. Queued data simply waits.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import os
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final

#: How long a SECOND sender waits for the gate before skipping this flush tick.
#: It bounds only other senders: Stop never waits. Rows stay queued, so a skipped
#: tick costs one flush cadence, never data. The value is justified by the
#: measured handoff distribution recorded in the PR's evidence, not by
#: ``requests``' per-socket-operation ``timeout=30`` (which is not a wall-clock
#: bound: a slow-drip peer resets it on every byte).
GATE_WAIT_S: Final = 5.0
_POLL_S: Final = 0.01


class DispatchGateUnavailable(Exception):
    """Cross-process exclusion cannot be provided here: do not dispatch."""


class DispatchGateBusy(Exception):
    """Another sender is handing its body to the transport; try the next flush tick."""


@dataclass(frozen=True)
class DispatchHolder:
    pid: int
    since: float


def gate_path(config_dir: Path | str, account_id: str, tenant_id: str, install_id: str) -> Path:
    """One lock file per destination; the name is a digest so no id is spelled on disk."""

    digest = hashlib.sha256(
        json.dumps([account_id, tenant_id, install_id], separators=(",", ":")).encode()
    ).hexdigest()[:32]
    return Path(config_dir) / "guard" / "dispatch" / f"{digest}.lock"


def _import_fcntl():  # -> module
    try:
        import fcntl
    except ImportError as exc:  # Windows: no cross-process advisory lock
        raise DispatchGateUnavailable("fcntl is unavailable on this platform") from exc
    return fcntl


def _open_lock(path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    fd = os.open(str(path), os.O_CREAT | os.O_RDWR, 0o600)
    os.chmod(path, 0o600)
    return fd


class DispatchGate:
    """A held gate. Use :func:`acquire`; call :meth:`handed_off` once the body is written."""

    def __init__(self, fd: int, clock: Callable[[], float]) -> None:
        self._fd: int | None = fd
        self._clock = clock
        self.released_at: float | None = None

    def handed_off(self) -> None:
        """Release after body handoff (idempotent). Safe to call from the transport hook."""

        fd, self._fd = self._fd, None
        if fd is None:
            return
        self.released_at = self._clock()
        fcntl = _import_fcntl()
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    @property
    def held(self) -> bool:
        return self._fd is not None


@contextlib.contextmanager
def acquire(
    config_dir: Path | str,
    account_id: str,
    tenant_id: str,
    install_id: str,
    *,
    wait_s: float = GATE_WAIT_S,
    clock: Callable[[], float] = time.time,
) -> Iterator[DispatchGate]:
    """Take the destination gate, or raise (:class:`DispatchGateBusy` / ``...Unavailable``).

    The caller is expected to call ``gate.handed_off()`` itself; leaving the
    ``with`` block releases it as a backstop so an exception can never leak it.
    """

    fcntl = _import_fcntl()
    path = gate_path(config_dir, account_id, tenant_id, install_id)
    fd = _open_lock(path)
    deadline = time.monotonic() + max(0.0, wait_s)
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if exc.errno not in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES):
                    # ENOLCK / ENOTSUP / ENOSYS ...: this filesystem cannot give us
                    # cross-process exclusion. Never degrade to "process lock only".
                    raise DispatchGateUnavailable(f"flock refused ({exc.errno})") from exc
                if time.monotonic() >= deadline:
                    raise DispatchGateBusy("another sender is dispatching") from exc
                time.sleep(_POLL_S)
        # Identify the attempt handing its body over (best effort; the flock is the truth).
        with contextlib.suppress(OSError):
            os.ftruncate(fd, 0)
            os.pwrite(fd, json.dumps({"pid": os.getpid(), "since": clock()}).encode(), 0)
    except BaseException:
        os.close(fd)
        raise
    gate = DispatchGate(fd, clock)
    try:
        yield gate
    finally:
        gate.handed_off()


def dispatch_in_progress(
    config_dir: Path | str, account_id: str, tenant_id: str, install_id: str
) -> DispatchHolder | None:
    """Non-blocking: who, if anyone, is handing a body to the transport right now.

    Never waits and never takes the exclusive lock, so Stop can call it to say
    "already dispatching" truthfully. ``None`` also when exclusion is
    unavailable (the caller then cannot make the claim either way).
    """

    path = gate_path(config_dir, account_id, tenant_id, install_id)
    if not path.exists():
        return None
    try:
        fcntl = _import_fcntl()
        fd = os.open(str(path), os.O_RDONLY)
    except (DispatchGateUnavailable, OSError):
        return None
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES):
                return None
            try:
                raw = json.loads(os.pread(fd, 256, 0).decode() or "{}")
                return DispatchHolder(pid=int(raw.get("pid", 0)), since=float(raw.get("since", 0)))
            except (ValueError, OSError, TypeError):
                return DispatchHolder(pid=0, since=0.0)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return None
    finally:
        os.close(fd)


__all__ = [
    "GATE_WAIT_S",
    "DispatchGate",
    "DispatchGateBusy",
    "DispatchGateUnavailable",
    "DispatchHolder",
    "acquire",
    "dispatch_in_progress",
    "gate_path",
]
