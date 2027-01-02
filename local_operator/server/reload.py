"""Move a running ``serve`` daemon onto the build ``current`` names, in place.

WHY THIS IS NOT AN EXIT, AND WHY IT IS NOT A RESTART EITHER
-----------------------------------------------------------
:mod:`local_operator.server.retire` establishes, with measurements behind it,
that a changed build stamp is not a licence for a daemon to leave: this process
owns ``SchedulerService`` work, and the desktop app holds an unbounded relay
(``GET /v1/desktop/sessions/{id}/events``) for as long as a conversation is on
screen, so the drain an exit waits for is never empty while anybody is using the
machine. A daemon started outside the app has no supervisor to bring it back
either, which is why that module's production path announces the new build and
then keeps serving the old one indefinitely.

The generation layout (``update.py``'s ``generations/<id>``) removes the reason
to leave at all. A build lives in a tree that is written once and never
rewritten, so a process can hand its **listening socket** to the new build's
interpreter and come back as the same pid, with the same cwd and the same
environment. Nothing has to prove that a *successor* is ready, because there is
no successor: this process is the successor, and the listening socket it keeps
is the same kernel object, so the port is never unbound and a client connecting
across the change is served rather than refused.

That is what makes this the honest answer to "the app updated the install and
the server is still serving the old build": the daemon moves ITSELF, so a server
the app did not start is brought along without the app having to own, kill or
respawn a process that is not its child. Measured on the reporting host while it
was serving eight live runtimes, the alternative — a kill and a relaunch — is
what a reload exists to avoid.

WHAT A RELOAD COSTS, AND WHAT IT DOES NOT
-----------------------------------------
It does NOT touch runtimes. A runtime is spawned with ``start_new_session=True``
(``session/runtime/launch.py``), holds its own transcript lease, and is not this
process's child in any sense an ``execve`` here can reach; a session engaged
after the reload is constructed on the build the pointer names, which is the
fleet-convergence rule ``launch._spawn_interpreter`` already implements.

It DOES cut the in-process, in-memory attachments, which is the whole reason the
drain below exists: a desktop relay stream, a watch lease, the SSE frames of a
turn streaming right now, and — measured on the end-to-end rig rather than
reasoned about — every ESTABLISHED connection, whose descriptor belongs to this
image and is not carried across the exec. Only the LISTENER is inherited. So a
keep-alive connection or an open relay is dropped and must be re-opened; the
port itself never has a gap, which is the property that makes this better than a
stop-and-start (measure it with the rig: a client dialling throughout the change
is served, while the one that was already connected is cut).

Those cuts are *recoverable by reconnect* — the app re-opens its relay and
re-reads history, and the turn itself is running inside the runtime, which never
stopped. Two things are NOT recoverable, and the original version of this
paragraph named only one of them (serve-reload review round 1, R1-6):

* **A runtime being SPAWNED**, whose ~1.2 s handshake would be cut in the middle.
  This is what the drain below waits for.
* **Daemon-owned `SchedulerService` work.** ``SchedulerService._run_tasks`` runs
  inside THIS process, and a reload does not run the lifespan's shutdown, so a
  scheduled run in flight is cut exactly as a SIGKILL would cut it. No probe
  reports it (``server/retire``'s own module docstring says the same about its
  drain predicate) and the drain deliberately does not gate on it: waiting for
  "no scheduled work anywhere" would be a reload that never happens, and this is
  a strictly better position than the status quo it replaces, which had no route
  off a stale build at all. It is recorded as a limit rather than smoothed over.

FAIL-CLOSED, ALWAYS
-------------------
Every failure below keeps the daemon serving the build it loaded. A reload whose
pointer cannot be read, whose interpreter cannot be resolved, whose drain does
not empty inside the budget, or which is asked to move onto the build it is
already running, logs why and leaves the daemon alone: the operator still has a
working backend, and ``lop services status`` still reports the drift.
"""

from __future__ import annotations

import asyncio
import ctypes
import ipaddress
import json
import logging
import math
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from local_operator.interpreter import SAFE_PATH_FLAG

if TYPE_CHECKING:  # pragma: no cover - typing only
    from fastapi import FastAPI
    from starlette.types import ASGIApp, Message, Receive, Scope, Send

    from local_operator.service_handoff import ListenerOwner

logger = logging.getLogger("local_operator.server.reload")

#: ``app.state`` attribute carrying the listening socket's fd for a reload.
#:
#: Set by ``cli.serve_command`` on the SAME app object it hands uvicorn, which
#: is the only process a reload can happen in: the socket lives in
#: ``serve_command``'s frame, and the lifespan runs inside the loop that frame is
#: about to enter, so ``app.state`` is the one channel that reaches both without
#: a second global (the reason ``registry.announce_address`` uses it too).
LISTENER_FD_ATTR = "serve_listener_fd"

#: ``app.state`` flag: a reload has been REQUESTED and not yet performed.
#:
#: Deliberately not the record's ``retiring_*`` pair, which is an announcement
#: about the install on disk that any reader may observe. This flag is this
#: process's private intent, set by the signal handler and cleared only when the
#: reload it asked for is either done (which ends the process) or refused.
PENDING_ATTR = "serve_reload_pending"

#: Loop-local admission, not a second install lock. Existing requests/tasks drain
#: while new requests receive a retryable refusal; detached runtime turns and
#: established replayable desktop relays are never treated as owned computation.
#: Closed as LATE as the reload can: ``ReloadWatch.perform`` drains and smoke-checks
#: the target build with admission still open (the old image keeps answering), and
#: closes this only once the inventory is clear, just before the final verdict.
ADMISSION_ATTR = "serve_reload_admission_closed"
REQUESTS_ATTR = "serve_reload_owned_requests"
FENCE_ATTR = "serve_reload_request_fence"
# Present only with a private desktop update channel.
UPDATE_STREAMS_ATTR = "serve_idle_update_streams"
UPDATE_FEED_KEY = "lop.idle_update.feed"
ROLLING_CONTRACT = "local-work-v1"

#: Bytecode-cache env vars that redirect CPython away from precompiled ``.pyc``
#: files inside a generation's ``site-packages``. Preserved ONLY when the target
#: interpreter (or its ``pyvenv.cfg`` base) lives inside a code-sealed ``.app``
#: bundle; stripped for standalone venv / generation installs so successors load
#: pre-compiled bytecode immediately.
BYTECODE_CACHE_ENV_KEYS: tuple[str, ...] = (
    "PYTHONPYCACHEPREFIX",
    "PYTHONDONTWRITEBYTECODE",
)

#: Optional operator/test overrides for ready-successor vs in-place ``execve``
#: rollover mode. Default (``auto``) uses zero-downtime ready-successor handoff
#: whenever PID continuity is not required by an owning supervisor (Desktop
#: ``ChildProcess`` or Linux systemd ``MainPID``).
HANDOFF_MODE_ENV = "LOCAL_OPERATOR_RELOAD_HANDOFF_MODE"
ALLOW_PID_CHANGE_ENV = "LOCAL_OPERATOR_RELOAD_ALLOW_PID_CHANGE"

#: Internal ready-successor bootstrap channel passed only to the spawned
#: successor ``lop serve`` process and consumed-and-cleared on startup so no
#: grandchild ever inherits it.
HANDOFF_SOCKET_ENV = "LOCAL_OPERATOR_HANDOFF_SOCKET"
HANDOFF_TOKEN_ENV = "LOCAL_OPERATOR_HANDOFF_TOKEN"
HANDOFF_HOST_ENV = "LOCAL_OPERATOR_HANDOFF_TARGET_HOST"
HANDOFF_PORT_ENV = "LOCAL_OPERATOR_HANDOFF_TARGET_PORT"
HANDOFF_INO_ENV = "LOCAL_OPERATOR_HANDOFF_LISTENER_INO"
HANDOFF_PREDECESSOR_PID_ENV = "LOCAL_OPERATOR_HANDOFF_PREDECESSOR_PID"
_HANDOFF_ENV_KEYS: tuple[str, ...] = (
    HANDOFF_SOCKET_ENV,
    HANDOFF_TOKEN_ENV,
    HANDOFF_HOST_ENV,
    HANDOFF_PORT_ENV,
    HANDOFF_INO_ENV,
    HANDOFF_PREDECESSOR_PID_ENV,
)

#: Per-session, runtime, and wake environment variables that must never survive
#: a rolling reload (in-place ``execve`` or ready-successor handoff) into future
#: ``lop serve`` generations or unrelated sessions spawned by the server.
_SESSION_LEAK_ENV_KEYS: tuple[str, ...] = (
    "LOCAL_OPERATOR_SESSION_ID",
    "LOCAL_OPERATOR_SCRATCHPAD",
    "LOCAL_OPERATOR_GUARD_HOST_CAN_ANSWER",
    "LOCAL_OPERATOR_RESOLVED_MEMORY_MB",
    "LOCAL_OPERATOR_HEAVY_LEASE",
    "LOP_MOBILE_CHILD_CWD",
    "LOP_MOBILE_CHILD_RESUME",
    "LOP_MOBILE_CHILD_PROVIDER",
    "LOP_MOBILE_CHILD_MODEL",
    "LOP_MOBILE_CHILD_EFFORT",
    "LOP_MOBILE_CHILD_FAST",
    "LOP_RUNTIME_ADOPT_SESSION",
    "LOP_RUNTIME_DEFER_MATERIALISE",
    "LOP_RUNTIME_GOAL_WAKE_DUE",
    "LOP_SPAWN_CHAIN",
)

#: Bounded patience for a warm-booting ready successor to finish imports +
#: ``_lifespan`` and announce ``READY``. While waiting, incumbent admission
#: stays 100% OPEN (zero 503s).
HANDOFF_READY_TIMEOUT_S = 45.0

#: Bounded patience for the successor to start accepting on the transferred
#: listening socket and send ``ACK`` after ``COMMIT`` (typically <5 ms).
HANDOFF_ACK_TIMEOUT_S = 10.0

#: Brief grace window after ``ACK`` for the retiring incumbent's already-accepted
#: HTTP responses to finish cleanly before SSE streams are closed and uvicorn exits.
HANDOFF_RETIRE_GRACE_S = 3.0

#: Poll interval while waiting for a ready successor to connect or exit early.
HANDOFF_WAIT_POLL_S = 0.05

#: Name and size cap for optional pre-verified health receipts written beside a
#: generation/venv root by ``install_health`` / the updater.
_VERIFIED_RECEIPT_NAME = ".verified"
_VERIFIED_RECEIPT_MAX_BYTES = 65536


def _path_has_app_bundle(path: Path) -> bool:
    """Return True if ``path`` (or its resolved symlink target) enters an ``.app`` bundle."""
    if any(part.lower().endswith(".app") for part in path.parts):
        return True
    try:
        resolved = path.resolve()
    except (OSError, RuntimeError):
        return False
    return any(part.lower().endswith(".app") for part in resolved.parts)


def is_inside_app_bundle(interpreter: Path) -> bool:
    """Whether ``interpreter`` (or its venv's ``pyvenv.cfg`` base) lives inside an ``.app``.

    A macOS ``.app`` bundle is code-sealed: writing ``__pycache__`` into its
    stdlib invalidates the bundle signature, so Desktop intentionally sets
    ``PYTHONPYCACHEPREFIX`` and ``PYTHONDONTWRITEBYTECODE=1`` for in-bundle
    Pythons. Generation venvs (``~/.local/share/lop/generations/...``) and
    ordinary venvs live outside ``.app`` and ship pre-compiled ``.pyc`` files
    that CPython ignores whenever ``PYTHONPYCACHEPREFIX`` is inherited.
    """
    if _path_has_app_bundle(interpreter):
        return True
    pyvenv_cfg = interpreter.parent.parent / "pyvenv.cfg"
    try:
        if pyvenv_cfg.is_file():
            for line in pyvenv_cfg.read_text(encoding="utf-8", errors="replace").splitlines():
                if "=" not in line:
                    continue
                key, value = line.split("=", 1)
                if key.strip().lower() == "home":
                    home = value.strip()
                    if home and _path_has_app_bundle(Path(home)):
                        return True
                    break
    except OSError:
        return False
    return False


def successor_env(
    interpreter: Path,
    *,
    base: Mapping[str, str] | None = None,
    extra: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build the clean environment for a successor spawn, ``execve``, or smoke probe.

    Strips ``PYTHONPYCACHEPREFIX`` and ``PYTHONDONTWRITEBYTECODE`` whenever
    ``interpreter`` is outside a macOS ``.app`` bundle so the new generation
    loads its pre-compiled ``.pyc`` bytecode immediately, strips any stale
    internal handoff variables, and strips leaked per-session/runtime/wake
    variables so they never survive across rolling reloads into future
    ``lop serve`` generations.
    """
    env = dict(os.environ if base is None else base)
    for key in _HANDOFF_ENV_KEYS:
        env.pop(key, None)
    for key in _SESSION_LEAK_ENV_KEYS:
        env.pop(key, None)
    if not is_inside_app_bundle(interpreter):
        for key in BYTECODE_CACHE_ENV_KEYS:
            env.pop(key, None)
    if extra:
        env.update(extra)
    return env


def _unix_socket_family() -> int | None:
    """Return ``socket.AF_UNIX`` when exposed on this platform, else ``None``."""
    family = getattr(socket, "AF_UNIX", None)
    return int(family) if isinstance(family, int) else None


def _remove_handoff_control_dir(control_dir: Path) -> None:
    """Remove a private ``lop-ho-*`` handoff control-socket tempdir."""
    if not control_dir.name.startswith("lop-ho-"):
        return
    shutil.rmtree(control_dir, ignore_errors=True)


def _is_generation_target_root(target_root: Path) -> bool:
    """Return True only for immutable ``.../generations/<id>/tools/<dist>`` roots."""
    candidates = [target_root]
    try:
        resolved = target_root.resolve()
    except (OSError, RuntimeError):
        resolved = target_root
    if resolved != target_root:
        candidates.append(resolved)
    for path in candidates:
        if (
            path.parent.name == "tools"
            and bool(path.parent.parent.name)
            and path.parent.parent.parent.name == "generations"
        ):
            return True
    return False


def _target_dist_metadata(target_root: Path) -> tuple[str | None, float | None]:
    """Return ``(version, mtime)`` for ``local_operator`` dist-info in ``target_root``."""
    patterns = (
        "lib/python*/site-packages/local_operator-*.dist-info/METADATA",
        "Lib/site-packages/local_operator-*.dist-info/METADATA",
    )
    matches: list[Path] = []
    for pattern in patterns:
        matches.extend(target_root.glob(pattern))
    if len(matches) != 1:
        return None, None
    metadata_path = matches[0]
    try:
        mtime = metadata_path.stat().st_mtime
        for line in metadata_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line:
                break
            if line.startswith("Version:"):
                ver = line.split(":", 1)[1].strip()
                return (ver or None), mtime
    except OSError:
        return None, None
    return None, None


def has_verified_health_receipt(target_root: Path, interpreter: Path) -> bool:
    """Return True only when a generation root carries a fresh, valid ``.verified`` receipt.

    Fail-closed: only immutable generation layouts
    (``.../generations/<id>/tools/<dist>``) are eligible, and the receipt must
    bind ``ok: true``, ``check_server: true``, resolved ``install_root``,
    resolved ``interpreter``, non-empty ``version``, finite positive
    ``verified_at``, and freshness against the interpreter (plus ``pyvenv.cfg``,
    dist-info ``METADATA``, and ``.lop-source`` when present). Any missing,
    unreadable, malformed, stale, or mismatched field returns ``False`` so the
    in-place ``execve`` path still runs :func:`_smoke`.
    """
    if not _is_generation_target_root(target_root):
        return False
    try:
        if not interpreter.is_file():
            return False
        if os.name != "nt" and not os.access(interpreter, os.X_OK):
            return False
        interp_mtime = interpreter.stat().st_mtime
    except OSError:
        return False

    dist_version, dist_mtime = _target_dist_metadata(target_root)
    pyvenv_mtime: float | None = None
    pyvenv_cfg = target_root / "pyvenv.cfg"
    try:
        if pyvenv_cfg.is_file():
            pyvenv_mtime = pyvenv_cfg.stat().st_mtime
    except OSError:
        pass
    source_ref_text: str | None = None
    source_ref_mtime: float | None = None
    for marker in (target_root / ".lop-source", target_root.parent.parent / ".lop-source"):
        try:
            if marker.is_file():
                source_ref_text = (
                    marker.read_text(encoding="utf-8", errors="replace").strip() or None
                )
                source_ref_mtime = marker.stat().st_mtime
                break
        except OSError:
            continue

    candidates: tuple[Path, ...] = (
        target_root / _VERIFIED_RECEIPT_NAME,
        target_root.parent.parent / _VERIFIED_RECEIPT_NAME,
    )
    now = time.time()
    for candidate in candidates:
        try:
            if not candidate.is_file():
                continue
            stat = candidate.stat()
            if stat.st_size <= 0 or stat.st_size > _VERIFIED_RECEIPT_MAX_BYTES:
                continue
            raw = candidate.read_text(encoding="utf-8")
            payload = json.loads(raw)
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        if payload.get("ok") is not True:
            continue
        if payload.get("check_server") is not True:
            continue
        recorded_root = payload.get("install_root")
        if not isinstance(recorded_root, str) or not recorded_root.strip():
            continue
        if not _same_tree(Path(recorded_root), target_root):
            continue
        recorded_interp = payload.get("interpreter")
        if not isinstance(recorded_interp, str) or not recorded_interp.strip():
            continue
        if not _same_tree(Path(recorded_interp), interpreter):
            continue
        recorded_version = payload.get("version")
        if not isinstance(recorded_version, str) or not recorded_version.strip():
            continue
        if dist_version is not None and recorded_version.strip() != dist_version:
            continue
        verified_at = payload.get("verified_at")
        if (
            not isinstance(verified_at, (int, float))
            or isinstance(verified_at, bool)
            or not math.isfinite(verified_at)
            or verified_at <= 0
            or verified_at > now + 60.0
        ):
            continue
        receipt_mtime = stat.st_mtime
        if receipt_mtime + 1e-6 < interp_mtime:
            continue
        if pyvenv_mtime is not None and receipt_mtime + 1e-6 < pyvenv_mtime:
            continue
        if dist_mtime is not None and receipt_mtime + 1e-6 < dist_mtime:
            continue
        if source_ref_mtime is not None and receipt_mtime + 1e-6 < source_ref_mtime:
            continue
        if source_ref_text is not None:
            recorded_source = payload.get("source_ref")
            if recorded_source is not None and (
                not isinstance(recorded_source, str) or recorded_source.strip() != source_ref_text
            ):
                continue
        return True
    return False


def _is_loopback_host(host: str) -> bool:
    text = host.strip().lower()
    if text == "localhost":
        return True
    try:
        return ipaddress.ip_address(text).is_loopback
    except ValueError:
        return False


def _is_desktop_owned(app: Any) -> bool:
    """Whether Electron Desktop directly spawned and monitors this daemon's PID.

    Desktop's ``BackendService`` holds a live ``ChildProcess`` handle to an
    owned serve process: its ``child.once('exit')`` handler tears down
    ``ownedServe`` on exit, and ``probeAttachedDaemon`` only re-anchors a
    reloaded identity when ``probe.identity.pid === attachedPid`` while that
    handle is still alive. Owned daemons therefore keep PID continuity via
    in-place ``os.execve`` unless explicitly opted in.

    That refusal is the default for a supervisor that cannot follow a PID
    change, NOT an invariant of the handoff. A supervisor that CAN re-anchor
    onto the successor opts the daemon in with
    ``LOCAL_OPERATOR_RELOAD_ALLOW_PID_CHANGE=1`` (``can_use_ready_successor``
    checks the explicit opt-in BEFORE this predicate, so the detection logic
    here is unchanged). A desktop-owned successor's announced record then
    carries ``handoff_from_pid == predecessor pid`` — the predecessor is the
    child Desktop spawned — which is the exact provenance Desktop matches
    against ``child.pid`` before re-anchoring.
    """
    state = getattr(app, "state", None)
    if hasattr(state, "desktop_idle_update_control"):
        return True
    from local_operator.server import desktop

    return desktop.has_adopted_spawn_bearer() or bool(os.environ.get(desktop.TOKEN_ENV))


def can_use_ready_successor(app: Any) -> tuple[bool, str]:
    """Decide whether ``app`` may perform zero-downtime ready-successor handoff.

    Returns ``(eligible, reason)``. Ready-successor handoff changes the serving
    PID while keeping the bound listening socket open continuously via POSIX
    ``SCM_RIGHTS``. That is safe for standalone and Desktop-adopted daemons
    (Desktop re-discovers and re-claims an adopted successor cleanly), and
    unsafe by default for supervisors that bind lifecycle state to this exact
    PID (Desktop-owned ``ChildProcess`` and Linux systemd ``MainPID``).
    """
    from local_operator import service_handoff

    mode = os.environ.get(HANDOFF_MODE_ENV, "").strip().lower()
    allow_pid_change = os.environ.get(ALLOW_PID_CHANGE_ENV, "").strip().lower()
    if mode == "execve" or allow_pid_change in ("0", "false", "no"):
        return False, "ready-successor handoff disabled by environment"
    if not service_handoff._fd_socket_path_supported():
        return False, "platform does not support POSIX descriptor passing"
    owner = getattr(getattr(app, "state", None), "listener_owner", None)
    if not isinstance(owner, service_handoff.ListenerOwner) or not owner.can_handoff:
        return False, "no active ListenerOwner with captured acceptors"
    if allow_pid_change in ("1", "true", "yes") or mode == "ready-successor":
        return True, "ready-successor handoff explicitly enabled"
    if _is_desktop_owned(app):
        return False, "desktop-owned daemon requires same-PID continuity"
    if sys.platform.startswith("linux") and os.environ.get("INVOCATION_ID"):
        return False, "systemd-supervised daemon requires MainPID continuity"
    return True, "standalone daemon supports zero-downtime ready-successor handoff"


class HandoffAborted(RuntimeError):
    """Raised inside a ready successor's lifespan when the handoff is aborted."""


@dataclass(frozen=True)
class SuccessorHandoffEnv:
    """Validated handoff parameters consumed once at ready-successor startup."""

    socket_path: Path
    token: str
    host: str
    port: int
    listener_ino: str
    predecessor_pid: int


class HandoffCommitHandle:
    """Open control channel held by a committed successor until serving starts."""

    def __init__(
        self,
        channel: socket.socket,
        *,
        token: str,
        instance_id: str,
        listener_ino: str,
        hot_session_ids: tuple[str, ...] = (),
        predecessor_pid: int = 0,
        claimed_desktop_restored: bool = False,
    ) -> None:
        self._channel: socket.socket | None = channel
        self.token = token
        self.instance_id = instance_id
        self.listener_ino = listener_ino
        self.hot_session_ids = hot_session_ids
        # The ``from_pid`` the predecessor put in its COMMIT frame: the PID this
        # successor's listener was handed off from, published on the successor's
        # serve record as ``handoff_from_pid`` so a supervisor that spawned the
        # predecessor can verify the successor descends from its child.
        self.predecessor_pid = predecessor_pid
        # Boolean indicator only (never stores the secret claim key on the
        # handle where a repr/debug dump could expose it).
        self.claimed_desktop_restored = bool(claimed_desktop_restored)
        self._settled = False

    def send_ack(self) -> None:
        """Confirm to the predecessor that this successor is actively accepting."""
        from local_operator import service_handoff

        channel, self._channel = self._channel, None
        if channel is None:
            raise service_handoff.HandoffError("handoff control channel already closed")
        payload = json.dumps(
            {
                "op": "ack",
                "token": self.token,
                "pid": os.getpid(),
                "instance_id": self.instance_id,
                "listener_ino": self.listener_ino,
            }
        ).encode("utf-8")
        try:
            channel.settimeout(2.0)
            service_handoff.send_control_frame(channel, payload)
            self._settled = True
        finally:
            try:
                channel.close()
            except OSError:
                pass

    def send_nack(self, reason: BaseException | str) -> None:
        """Best-effort NACK so the predecessor resumes accepting immediately."""
        from local_operator import service_handoff

        channel, self._channel = self._channel, None
        if channel is None:
            return
        payload = json.dumps(
            {
                "op": "nack",
                "token": self.token,
                "reason": str(reason)[:200],
            }
        ).encode("utf-8")
        try:
            channel.settimeout(1.0)
            service_handoff.send_control_frame(channel, payload)
        except OSError:
            pass
        finally:
            try:
                channel.close()
            except OSError:
                pass

    def close(self) -> None:
        channel, self._channel = self._channel, None
        if channel is not None:
            try:
                channel.close()
            except OSError:
                pass


def consume_successor_handoff_env() -> SuccessorHandoffEnv | None:
    """Read and unconditionally clear internal ready-successor env vars."""
    from local_operator import service_handoff

    raw_sock = os.environ.pop(HANDOFF_SOCKET_ENV, "").strip()
    raw_token = os.environ.pop(HANDOFF_TOKEN_ENV, "").strip()
    raw_host = os.environ.pop(HANDOFF_HOST_ENV, "").strip()
    raw_port = os.environ.pop(HANDOFF_PORT_ENV, "").strip()
    raw_ino = os.environ.pop(HANDOFF_INO_ENV, "").strip()
    raw_pred = os.environ.pop(HANDOFF_PREDECESSOR_PID_ENV, "").strip()
    if not raw_sock:
        return None
    if _unix_socket_family() is None or not service_handoff._fd_socket_path_supported():
        logger.warning("serve handoff: platform does not support POSIX descriptor passing")
        return None
    if not raw_token or not raw_host or not raw_ino:
        logger.warning("serve handoff: incomplete handoff environment; ignoring")
        return None
    if not _is_loopback_host(raw_host):
        logger.warning("serve handoff: non-loopback target host %r refused", raw_host)
        return None
    try:
        port = int(raw_port)
        predecessor_pid = int(raw_pred)
    except ValueError:
        logger.warning("serve handoff: invalid port or predecessor pid; ignoring")
        return None
    if not (1 <= port <= 65535) or predecessor_pid <= 0:
        logger.warning("serve handoff: out-of-range port or predecessor pid; ignoring")
        return None
    return SuccessorHandoffEnv(
        socket_path=Path(raw_sock),
        token=raw_token,
        host=raw_host,
        port=port,
        listener_ino=raw_ino,
        predecessor_pid=predecessor_pid,
    )


def report_successor_boot_error(handoff: SuccessorHandoffEnv, reason: str) -> None:
    """Best-effort error notification to predecessor when successor fails before READY."""
    from local_operator import service_handoff

    af_unix = _unix_socket_family()
    if af_unix is None:
        return
    channel = socket.socket(af_unix, socket.SOCK_STREAM)
    try:
        channel.settimeout(1.0)
        channel.connect(str(handoff.socket_path))
        peer = service_handoff.peer_pid(channel)
        if peer is not None and peer != handoff.predecessor_pid:
            return
        payload = json.dumps(
            {
                "op": "error",
                "token": handoff.token,
                "pid": os.getpid(),
                "reason": reason[:300],
            }
        ).encode("utf-8")
        service_handoff.send_control_frame(channel, payload)
    except OSError:
        pass
    finally:
        try:
            channel.close()
        except OSError:
            pass


def _exchange_successor_ready_and_commit(
    handoff: SuccessorHandoffEnv, instance_id: str
) -> tuple[socket.socket, socket.socket, dict[str, Any]]:
    """Blocking half of the successor handshake, run off-loop via ``to_thread``."""
    from local_operator import service_handoff

    af_unix = _unix_socket_family()
    if af_unix is None:
        raise HandoffAborted("platform does not support AF_UNIX handoff")
    channel = socket.socket(af_unix, socket.SOCK_STREAM)
    try:
        channel.settimeout(HANDOFF_READY_TIMEOUT_S)
        channel.connect(str(handoff.socket_path))
        # Authenticate the predecessor peer PID BEFORE sending the handoff token
        # so a spoofed/stale socket can never harvest the secret or hand us an FD.
        peer = service_handoff.peer_pid(channel)
        if peer is not None and peer != handoff.predecessor_pid:
            raise HandoffAborted(
                f"handoff control socket peer pid mismatch ({peer} != {handoff.predecessor_pid})"
            )
        ready_payload = json.dumps(
            {
                "op": "ready",
                "token": handoff.token,
                "pid": os.getpid(),
                "instance_id": instance_id,
            }
        ).encode("utf-8")
        service_handoff.send_control_frame(channel, ready_payload)

        decision_raw = service_handoff.recv_control_frame(channel)
        decision = json.loads(decision_raw.decode("utf-8"))
        if not isinstance(decision, dict):
            raise HandoffAborted("predecessor sent malformed handoff decision")
        op = decision.get("op")
        if op == "abort":
            raise HandoffAborted(str(decision.get("reason") or "predecessor aborted handoff"))
        if op != "commit_fd":
            raise HandoffAborted(f"unexpected handoff decision: {op!r}")

        transferred, commit_raw = service_handoff.receive_listener(channel)
        try:
            commit = json.loads(commit_raw.decode("utf-8"))
            if not isinstance(commit, dict) or commit.get("op") != "commit":
                raise HandoffAborted("predecessor sent malformed commit payload")
            if not secrets.compare_digest(str(commit.get("token", "")), handoff.token):
                raise HandoffAborted("commit token mismatch")
            info = os.fstat(transferred.fileno())
            actual_ino = f"{info.st_dev}:{info.st_ino}"
            if actual_ino != handoff.listener_ino or actual_ino != str(
                commit.get("listener_ino", "")
            ):
                raise HandoffAborted(
                    f"transferred listener inode mismatch ({actual_ino} != {handoff.listener_ino})"
                )
            bound_host, bound_port = transferred.getsockname()[:2]
            if not _is_loopback_host(str(bound_host)):
                raise HandoffAborted(f"refusing non-loopback transferred listener {bound_host!r}")
            if int(bound_port) != handoff.port:
                raise HandoffAborted(
                    f"transferred listener port mismatch ({bound_port} != {handoff.port})"
                )
        except BaseException:
            try:
                transferred.close()
            except OSError:
                pass
            raise
        return channel, transferred, commit
    except BaseException:
        try:
            channel.close()
        except OSError:
            pass
        raise


async def await_successor_handoff_commit(
    app: Any, handoff: SuccessorHandoffEnv
) -> HandoffCommitHandle:
    """Signal ``READY`` to predecessor, receive the live listener, and adopt it.

    Called inside the successor's ``_lifespan`` after imports, state setup, and
    fenced scheduler/hub initialization have completed, and BEFORE publishing
    the serve record or yielding to uvicorn. On ``ABORT`` or any verification
    failure, raises :class:`HandoffAborted` so the successor exits cleanly
    without ever binding the port or publishing a record.
    """
    from local_operator import service_handoff
    from local_operator.server import registry as serve_registry

    owner = getattr(getattr(app, "state", None), "listener_owner", None)
    if not isinstance(owner, service_handoff.ListenerOwner):
        report_successor_boot_error(handoff, "successor has no ListenerOwner")
        raise HandoffAborted("successor has no ListenerOwner")

    instance_id = str(getattr(app.state, "instance_id", ""))
    channel, transferred, commit = await asyncio.to_thread(
        _exchange_successor_ready_and_commit, handoff, instance_id
    )
    # Provenance, validated BEFORE adopting the listener: the COMMIT frame's
    # ``from_pid`` is the incumbent's own PID, and the handoff env's
    # predecessor_pid was set by that same process, so they must agree. A
    # frame that omits it (a predecessor built before the field existed) falls
    # back to the validated env value rather than losing provenance.
    predecessor_pid = handoff.predecessor_pid
    raw_from_pid = commit.get("from_pid")
    if raw_from_pid is not None and (
        isinstance(raw_from_pid, bool)
        or not isinstance(raw_from_pid, int)
        or raw_from_pid != handoff.predecessor_pid
    ):
        try:
            transferred.close()
        except OSError:
            pass
        try:
            channel.close()
        except OSError:
            pass
        raise HandoffAborted(f"commit predecessor pid mismatch ({raw_from_pid!r})")
    if raw_from_pid is not None:
        predecessor_pid = raw_from_pid
    try:
        owner.adopt_listener(transferred)
    finally:
        try:
            transferred.close()
        except OSError:
            pass
    bind_listener_fd(app, owner.socket.fileno())
    serve_registry.announce_address(app, handoff.host, handoff.port)
    # Restore a claimed desktop plane BEFORE returning (hence before uvicorn
    # calls ``create_server`` and before ``_publish_announced_daemon`` builds
    # the serve record) so Desktop's existing bearer answers 200 on the very
    # first request after cutover. Backward-compatible when omitted by older
    # predecessors; fail-closed on malformed payloads; never logs the key.
    from local_operator.server import desktop

    claimed_desktop_restored = False
    raw_claimed = commit.get("claimed_desktop")
    if raw_claimed is not None:
        if isinstance(raw_claimed, dict):
            raw_key = raw_claimed.get("key")
            raw_origins = raw_claimed.get("origins", ())
            if isinstance(raw_key, str) and (
                isinstance(raw_origins, list) or "origins" not in raw_claimed
            ):
                claimed_desktop_restored = desktop.restore_claimed_handoff(raw_key, raw_origins)
            else:
                logger.warning("serve handoff: ignoring malformed claimed_desktop handoff payload")
        else:
            logger.warning("serve handoff: ignoring malformed claimed_desktop handoff payload")
    raw_hot_ids = commit.get("hot_session_ids")
    hot_session_ids: tuple[str, ...] = ()
    if isinstance(raw_hot_ids, list):
        hot_session_ids = tuple(item for item in raw_hot_ids if isinstance(item, str) and item)[:32]
    return HandoffCommitHandle(
        channel,
        token=handoff.token,
        instance_id=instance_id,
        listener_ino=owner.listener_ino,
        hot_session_ids=hot_session_ids,
        predecessor_pid=predecessor_pid,
        claimed_desktop_restored=claimed_desktop_restored,
    )


@dataclass
class UpdateFeedAdmission:
    # The middleware owns the request count; the HTTP protocol owns the moment
    # that a successfully opened feed actually reaches the wire.
    on_headers: Callable[[], None] | None = None


def replayable_feed(scope: Scope) -> bool:
    if scope["type"] != "http" or scope.get("method") != "GET":
        return False
    path = str(scope.get("path", ""))
    parts = path.strip("/").split("/")
    return path == "/v1/desktop/events" or (
        len(parts) == 5 and parts[:3] == ["v1", "desktop", "sessions"] and parts[4] == "events"
    )


class ReloadAdmissionMiddleware:
    """Keep daemon-owned HTTP work alive across the final reload decision.

    Whole response lifetimes count except the TWO replayable desktop feeds.
    Their binding phase still counts until response headers; the pool's existing
    spawn predicate then owns any independent runtime handshake. Other streaming
    routes may compute in-process, so unknown streams are never called recoverable.
    """

    def __init__(self, app: ASGIApp, *, owner: Any) -> None:
        self.app = app
        # The OWNER, not its ``state`` object. ``app.state`` is a Starlette
        # ``State`` that a test fixture (``restore_app_state`` deletes every key
        # and restores the saved ones), a rebuilt app or a lifespan teardown can
        # CLEAR or REPLACE. A captured reference would then count admissions
        # into an object nobody reads — and, worse, would ``KeyError`` on the
        # first request after the reset. Read the live state per call instead.
        self.owner = owner
        self._init_state()

    @property
    def state(self) -> Any:
        """The state object the owner holds NOW, never a construction-time capture."""
        return self.owner.state

    def _init_state(self) -> None:
        """(Re)initialize the loop-local admission cells, idempotently.

        A State that LOST these attributes — a cleared fixture state, a replaced
        State object — must not break a request, so every entry point calls this
        first. The writes are conditional on ABSENCE for a reason: re-zeroing an
        existing counter would forget the in-flight admissions it holds and let a
        reload cut live daemon-owned work. Absent ⇒ a safe default; present ⇒ left
        exactly as it is.

        The FENCE is re-armed because it is the flag the reload's inventory read
        consults: with the middleware in the ASGI stack the admission counter IS
        being maintained, so a reset fence is "trusted again", not "unavailable".
        """
        state = self.state
        if getattr(state, REQUESTS_ATTR, None) is None:
            setattr(state, REQUESTS_ATTR, 0)
        if getattr(state, ADMISSION_ATTR, None) is None:
            setattr(state, ADMISSION_ATTR, False)
        if getattr(state, FENCE_ATTR, None) is None:
            setattr(state, FENCE_ATTR, True)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # Before ANY read below: a reset/replaced State is re-initialized here so
        # a request can never fail on a missing admission cell. ``_init_state`` is
        # idempotent and never resets an existing counter (see its docstring).
        self._init_state()
        state = self.state
        if scope["type"] != "http" or scope.get("path") == "/health":
            await self.app(scope, receive, send)
            return
        if getattr(state, ADMISSION_ATTR, False):
            from starlette.responses import JSONResponse

            await JSONResponse(
                {"detail": "service is preparing a safe reload; retry shortly"},
                status_code=503,
                headers={"Retry-After": "1"},
            )(scope, receive, send)
            return
        replayable = replayable_feed(scope)
        setattr(state, REQUESTS_ATTR, int(getattr(state, REQUESTS_ATTR, 0)) + 1)
        counted = True

        def release() -> None:
            nonlocal counted
            if counted:
                counted = False
                # Floored at 0: ``release`` can legitimately run after a state
                # reset (the increment it pairs with was lost), and a NEGATIVE
                # counter reads as truthy work to the reload's inventory — a
                # reload that never fires. The floor only ever fires on that
                # reset case, so it masks no double-release (the ``counted``
                # guard already makes release exactly-once per request).
                remaining = int(getattr(state, REQUESTS_ATTR, 0)) - 1
                setattr(state, REQUESTS_ATTR, remaining if remaining > 0 else 0)

        private_feed = replayable and getattr(state, UPDATE_STREAMS_ATTR, None) is not None
        if private_feed:
            # Without a wire-level binding, keep this response counted: there is
            # no proof the private stop can close its transport without waiting.
            feed = cast(UpdateFeedAdmission | None, scope.get(UPDATE_FEED_KEY))
            if feed is not None:
                feed.on_headers = release

        async def relay(message: Message) -> None:
            if replayable and not private_feed and message["type"] == "http.response.start":
                release()
            await send(message)

        try:
            await self.app(scope, receive, relay)
        finally:
            release()


def rolling_contract(app: Any) -> str:
    """Only the actual installed request/scheduler fence may advertise safety."""
    state = getattr(app, "state", None)
    scheduler = getattr(state, "scheduler_service", None)
    hooks = ("begin_reload", "end_reload", "reload_blocker")
    if getattr(state, FENCE_ATTR, False) is not True:
        return ""
    if scheduler is not None and not all(
        callable(getattr(scheduler, hook, None)) for hook in hooks
    ):
        return ""
    hub = getattr(state, "hub_sync", None)
    # The absent-runner route falls back to untracked to_thread work. Unknown is
    # unsupported, not proof that there are no outstanding profile operations.
    if hub is None or not all(callable(getattr(hub, hook, None)) for hook in hooks):
        return ""
    return ROLLING_CONTRACT


#: The signal that asks a daemon to move itself onto ``current``.
#:
#: ``SIGUSR1`` because it is the POSIX name for exactly this, and because its
#: DEFAULT action is to terminate — so a caller must never send it blind. The
#: guard against that is the record's ``reloadable`` field: the capability is
#: published BY the daemon that has it, so a caller that waits for ``reloadable``
#: can only ever signal a process that installed this handler.
#: The signal a reload is requested with, or ``None`` where the platform has none.
#:
#: ``getattr`` RATHER THAN ``signal.SIGUSR1``, because reading the attribute at import
#: time is an ``AttributeError`` on Windows and this module is imported
#: unconditionally by ``server/app.py`` — so the direct form made
#: ``local_operator.server`` unimportable there, which is a red
#: `filesystem-boundaries-windows` job rather than a graceful degradation (serve-reload
#: review round 7, R7-1; six rounds missed it because the local gates skip that job).
#:
#: ``None`` is not a degraded reload, it is the ABSENCE of the capability, and the
#: whole module is written so that absence is expressible: :func:`install` refuses,
#: the record publishes ``reloadable: false``, and every caller that would signal
#: checks that field first. Nothing here falls back to another signal — SIGUSR2 is
#: somebody else's, and a platform where a process cannot be asked politely is a
#: platform where it must not be asked at all.
RELOAD_SIGNAL: signal.Signals | None = getattr(signal, "SIGUSR1", None)


#: How long a requested reload may wait for the narrow drain before giving up.
#:
#: Sized against the two things it actually waits for: the desktop pool's spawn
#: handshake, measured at ~1.2 s in ``desktop_sessions.in_flight_reason``'s own
#: note, and an ordinary request handler, which is tens of milliseconds. Ten
#: seconds is several times that worst case rather than a guess, and an expiry
#: means something is genuinely stuck — a reason to keep serving, not a reason to
#: cut a client's work off.
DRAIN_BUDGET_S = 10.0

#: The poll period inside the drain. Not zero: a reload that spun the event loop
#: while it waited would stop the very handlers it is waiting for.
DRAIN_POLL_S = 0.1

#: The poll period once the admission fence is closed, waiting only for the
#: requests already admitted to finish. Ten times tighter than ``DRAIN_POLL_S`` on
#: purpose: every millisecond here is a 503 the desktop app did not need, while the
#: pre-fence drains poll at ``DRAIN_POLL_S`` with requests still being served.
FENCE_SETTLE_POLL_S = 0.01

#: A drain that has waited this long says so at WARNING, naming its blocker.
#: An operator move once spent 8.3 s behind one drain blocker and the daemon only
#: logged it at INFO — below the desktop log's WARNING floor — so the window left
#: no trace on the log an operator actually reads.
DRAIN_WARN_S = 0.5

#: How long the target build's CLI is given to prove it can start.
#:
#: Generous on purpose — a cold import of a CLI with a large dependency closure on
#: a loaded machine is seconds rather than milliseconds — but it has to FIT INSIDE
#: the caller's patience, because this runs before the exec and a caller that gave
#: up first would report a failure for a reload that then succeeded (serve-reload
#: review round 2, R2-2: the first version was 30 s, which with the 10 s drain
#: overran ``services.RELOAD_WAIT_S``). Thirty was never a measurement; ten is
#: still an order of magnitude over the measured cold import, and an expiry is
#: treated as "the check could not run" — see :func:`_smoke`.
#:
#: THE SUM THIS FITS INTO NOW CONTAINS THREE DRAINS, not one (serve-reload review
#: round 4, R4-2, narrowed this note to two; closing admission late added the
#: third):
#: ``ReloadWatch.perform`` drains, smoke-checks, and drains AGAIN, because the
#: smoke runs off the loop and a spawn can arrive during it; then it closes
#: admission and drains once more for the requests admitted before the fence — a
#: short settle in the ordinary case, still bounded by ``DRAIN_BUDGET_S``.
#: Worst honest sum is therefore 10 + 10 + 10 + 10 + ~2 s ≈ 42 s against
#: ``RELOAD_WAIT_S``'s 45 s. Raising either budget has to redo that sum — the point
#: of writing it down twice is that a reader of this file is the one who would
#: raise it.
SMOKE_TIMEOUT_S = 10.0

#: A reload phase at or beyond this says so at WARNING when the reload moves on
#: (or is refused). The daemon's console logging runs at WARNING by default, so
#: INFO phase timings never reach the desktop log an operator reads when a move
#: took ten seconds to come back (measured 0.136.11: the click during the move
#: waited 10,221 ms and the log showed none of it). ``exec -> Started server
#: process`` cannot be observed here — the successor image owns that half and
#: ``server/app._lifespan`` logs its own slow phases after the move.
RELOAD_PHASE_WARN_S = 0.5


class ReloadPhases:
    """Named wall-clock segments of one reload attempt, for the slow-phase log.

    ``mark`` closes the segment since the previous mark and charges it to a
    name; ``report`` writes ONE WARNING naming every segment at or over
    :data:`RELOAD_PHASE_WARN_S` — the fence-close window only when it is itself
    over the threshold — and nothing on a quick reload.
    """

    def __init__(self) -> None:
        self._started = time.monotonic()
        self._last = self._started
        self.phases: list[tuple[str, float]] = []

    def mark(self, name: str) -> float:
        now = time.monotonic()
        self.phases.append((name, now - self._last))
        self._last = now
        return now

    def report(self, outcome: str, *, window: tuple[str, float] | None = None) -> None:
        slow = [(name, seconds) for name, seconds in self.phases if seconds >= RELOAD_PHASE_WARN_S]
        if window is not None and window[1] >= RELOAD_PHASE_WARN_S:
            slow.append(window)
        if not slow:
            return
        logger.warning(
            "serve reload timing: %s in %.2fs (slow: %s)",
            outcome,
            time.monotonic() - self._started,
            ", ".join(f"{name} {seconds:.2f}s" for name, seconds in slow),
        )


class ReloadRefusal(Exception):
    """A reload that must not happen, with the sentence a caller can print."""


@dataclass(frozen=True)
class ReloadPlan:
    """What the replacement process will be.

    A value rather than a set of arguments, because it is the thing an operator
    and a test both want to see: which tree is being left, which is being entered,
    and what the daemon will be launched as.
    """

    #: The interpreter of the build ``current`` names — the replacement image.
    interpreter: Path
    #: The install root that interpreter belongs to, for the log line.
    target_root: Path
    #: ``sys.prefix`` of this process: the tree being left.
    loaded_root: Path
    #: The listening socket to hand across ``execve``.
    listener_fd: int
    #: The address to report. Cosmetic on the reload path (the socket is
    #: inherited, never re-bound) but it is what the record and the banner name.
    host: str
    port: int


def bind_listener_fd(app: "FastAPI", fd: int) -> None:
    """Publish the bound listener's fd to the lifespan. Called by ``serve_command``.

    A function rather than an attribute assignment at the call site so the
    attribute name lives in one place: ``cli.serve_command`` writes it and the
    lifespan reads it, and a rename that updated only one would end in a daemon
    whose reload silently never fires.
    """
    setattr(app.state, LISTENER_FD_ATTR, int(fd))


def listener_fd(app: Any) -> int | None:
    """The fd a reload should hand to the new build, or ``None``.

    ``None`` is a real answer rather than an error: a ``--reload`` child's port
    belongs to uvicorn's supervisor, and a boot that was never announced (a bare
    uvicorn, a nested import) has no socket of its own to preserve. Both cases
    refuse the reload instead of guessing.
    """
    value = getattr(getattr(app, "state", None), LISTENER_FD_ATTR, None)
    return int(value) if isinstance(value, int) else None


def is_reloadable(app: Any) -> bool:
    """The capability the record publishes, decided in ONE place.

    The record field and the armed watch must agree: a record claiming
    ``reloadable`` for a daemon that never installed the handler is a caller
    signalling a process whose default disposition for ``SIGUSR1`` is death.
    """
    return listener_fd(app) is not None and not _is_reload_child(app)


def _is_reload_child(app: Any) -> bool:
    from local_operator.server import registry as serve_registry

    return serve_registry.is_reload_child(app)


class ReloadWatch:
    """The pending flag, the signal that sets it, and the task that acts on it.

    ONE object rather than two globals, because the flag and the task have to
    agree about which daemon they belong to: the suite drives several apps in one
    process, and a signal that reached another app's loop would reload a daemon
    nobody asked to move.
    """

    def __init__(self, app: "FastAPI", *, stop: asyncio.Event | None = None) -> None:
        self.app = app
        self.stop = stop
        self.requested = asyncio.Event()
        setattr(app.state, PENDING_ATTR, False)

    def request(self) -> None:
        """Note that a reload was asked for. SAFE IN A SIGNAL HANDLER.

        It only sets an Event, which is what ``loop.add_signal_handler`` is for:
        the callback runs on the loop between iterations, so nothing here takes a
        lock, touches a socket, or allocates a task.

        INFO, and the daemon's console logging runs at WARNING by default, so this
        line may not appear where an operator is looking. That is deliberate and
        it is the same trade ``retire`` records for its own notice: the request is
        made by a command that reports the outcome itself (``lop services
        restart``), and a daemon that logged every request at WARNING would make a
        routine update look like a fault.
        """
        logger.info("serve reload requested; the daemon will move onto the current build")
        setattr(self.app.state, PENDING_ATTR, True)
        self.requested.set()

    @property
    def pending(self) -> bool:
        return bool(getattr(getattr(self.app, "state", None), PENDING_ATTR, False))

    async def wait(self) -> None:
        """Block until a reload is requested or the daemon is stopping."""
        if self.stop is None:
            await self.requested.wait()
            return
        requested = asyncio.ensure_future(self.requested.wait())
        stopped = asyncio.ensure_future(self.stop.wait())
        try:
            await asyncio.wait({requested, stopped}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in (requested, stopped):
                task.cancel()

    async def run(self) -> None:
        """The lifespan's task: wait for a request, drain, then replace this image.

        Returns only when the daemon is stopping, a ready-successor handoff
        committed (so this incumbent is now gracefully retiring), or the reload
        was refused and the loop continues waiting for the next request.
        """
        while True:
            await self.wait()
            if self.stop is not None and self.stop.is_set():
                return
            self.requested.clear()
            handed_off = False
            try:
                handed_off = bool(await self.perform())
            except ReloadRefusal as refusal:
                logger.warning("serve reload refused: %s", refusal)
            except Exception:  # noqa: BLE001 — a reload must never take the daemon down
                logger.warning(
                    "serve reload failed before the exec; still serving the loaded build",
                    exc_info=True,
                )
            if handed_off:
                # Ownership transferred to the live successor; keep PENDING_ATTR
                # raised while this incumbent finishes draining and exits.
                return
            # Reached only when the reload did NOT replace this process, so the
            # flag is cleared either way and the loop waits for the next request.
            setattr(self.app.state, PENDING_ATTR, False)

    async def perform(self) -> bool:
        """Move this daemon onto the current build without dropping traffic.

        When ready-successor handoff is eligible (:func:`can_use_ready_successor`),
        warm-boots the new generation while incumbent admission stays 100% OPEN
        (zero 503s), transfers the live listening socket atomically over POSIX
        ``SCM_RIGHTS`` (:mod:`local_operator.service_handoff`), waits for
        successor ``ACK``, and gracefully drains already-accepted incumbent
        responses before exiting cleanly (returning ``True``).

        When same-PID continuity is required (Desktop-owned ``ChildProcess``,
        Linux systemd ``MainPID``, Windows, or an embedder without a live
        ``ListenerOwner``), falls back to the in-place ``os.execve`` path —
        still keeping admission open across drain/smoke, stripping leaked
        ``PYTHONPYCACHEPREFIX``/``PYTHONDONTWRITEBYTECODE`` outside ``.app``
        bundles, and skipping redundant ``_smoke`` when the target generation
        carries a verified health receipt.
        """
        plan = self.plan()
        if rolling_contract(self.app) != ROLLING_CONTRACT:
            raise ReloadRefusal(
                "local-work-safe reload capability is unavailable; still serving old build"
            )
        state = self.app.state
        if getattr(state, ADMISSION_ATTR, False):
            raise ReloadRefusal("another daemon transition owns admission")

        eligible, _handoff_reason = can_use_ready_successor(self.app)
        if eligible:
            owner = cast("ListenerOwner", state.listener_owner)
            return await self._perform_ready_successor(plan, owner)

        scheduler = getattr(state, "scheduler_service", None)
        hub = state.hub_sync
        phases = ReloadPhases()
        fence_at: float | None = None
        reported = False
        try:
            if scheduler is not None:
                # Pausing timer dispatch starts NOW because a schedule firing
                # mid-drain would start an owned run the drain must then chase to
                # the budget; no HTTP handler waits on this event, so it costs the
                # serving half nothing (unlike the hub fence below).
                scheduler.begin_reload()
            # Admission is still OPEN. ``count_requests=False``: an in-flight
            # request is a client read that finishes on its own and is waited for
            # after the fence, where nothing new can join it — counting it here
            # would let steady traffic starve the drain to the budget.
            await self.drain(count_requests=False)
            phases.mark("drain")
            # Smoke may await a worker thread; the daemon keeps serving across it,
            # and the drain after it re-asks the inventory because a runtime spawn
            # can arrive during it. Skip the redundant subprocess when the target
            # generation already carries a valid ``install_health`` receipt.
            if has_verified_health_receipt(plan.target_root, plan.interpreter):
                logger.info(
                    "serve reload: skipping smoke check (verified health receipt for %s)",
                    plan.target_root,
                )
            else:
                await asyncio.to_thread(_smoke, plan.interpreter)
                phases.mark("smoke")
                await self.drain(count_requests=False)
                phases.mark("drain")
            fresh = self.plan()
            if fresh.target_root != plan.target_root:
                raise ReloadRefusal(
                    "current changed during reload preparation; retry its new target"
                )
            # Close admission NOW: inventory clear, smoke passed, target
            # unchanged. Every non-health request from here gets the retryable 503,
            # and the requests already admitted still count.
            setattr(state, ADMISSION_ATTR, True)
            fence_at = time.monotonic()
            # Let the requests admitted before the fence finish. Nothing new can
            # enter, so this converges; the tight poll keeps the fenced window at
            # the remainder of one request rather than a full poll tick, and a
            # settle that finds zero requests returns without yielding at all.
            await self.drain(poll_s=FENCE_SETTLE_POLL_S)
            phases.mark("fence settle")
            # No await below: tasks on the daemon loop cannot start new work in a
            # sampled-predicate-to-exec gap. The hub's new-dispatch fence closes
            # in this same synchronous block, NOT earlier: desktop hub routes
            # await ``run_exclusive``, which waits on that fence, so closing it
            # while admission was still open would park such a request for the
            # whole drain — and its admission would keep the request count above
            # zero until the budget refused the reload.
            hub.begin_reload()
            reason = self.blocker()
            if reason is not None:
                raise ReloadRefusal(reason)
            # Carry the pool's hot set (warm/focus order) to the image about to
            # replace this one BEFORE exec: an in-place execve keeps the pid and
            # the socket but nothing in memory, and the arriving boot prewarm
            # only has the store-derived sidebar head (pinned rows first). The
            # write is a tiny staged marker file; on a successful execve this
            # frame never resumes, and on a failed exec the marker is removed.
            handoff = capture_move_handoff(self.app)
            phases.mark("verdict + handoff")
            logger.info(
                "serve reload: pid %d is leaving %s for %s (interpreter %s, listener fd %d)",
                os.getpid(),
                plan.loaded_root,
                plan.target_root,
                plan.interpreter,
                plan.listener_fd,
            )
            # Slow phases at WARNING (the daemon's console floor), one line, no
            # await: the fence window is what every open admitted after the fence
            # was answered 503 behind (gate_delay_ms in the interaction row).
            phases.report(
                "fence closed -> exec",
                window=("fence close -> exec", time.monotonic() - fence_at),
            )
            reported = True
            try:
                _exec(plan)
            finally:
                _discard_handoff(handoff)
        finally:
            # Successful exec never returns. Every refusal restores the SAME old
            # daemon, without cancelling runs or rolling back installed B.
            setattr(state, ADMISSION_ATTR, False)
            try:
                if scheduler is not None:
                    scheduler.end_reload()
            finally:
                hub.end_reload()
            if not reported:
                phases.report(
                    "refused",
                    window=(
                        ("fence close -> abort", time.monotonic() - fence_at)
                        if fence_at is not None
                        else None
                    ),
                )
        return False

    async def _perform_ready_successor(self, plan: ReloadPlan, owner: "ListenerOwner") -> bool:
        """Warm-boot a ready successor with admission OPEN, then hand off the listener.

        Zero 503s and zero port blackout by construction:
        1. Spawn successor on ``plan.interpreter`` (stripped bytecode-cache env
           outside ``.app``) while this incumbent stays 100% open and accepting.
        2. Wait for the successor to finish imports + ``_lifespan`` and send
           ``READY`` over the private ``0700`` Unix control socket (skipping the
           redundant ``_smoke`` subprocess because the live successor proves
           full boot itself).
        3. Drain non-request local work (runtime mid-spawn, scheduler, hub) with
           admission STILL OPEN.
        4. Pause incumbent acceptors (accepted HTTP requests continue cleanly;
           new TCP dials sit safely in the kernel listen backlog), send the
           master listener FD over ``SCM_RIGHTS`` + ``COMMIT``, and wait for
           successor ``ACK``.
        5. On any failure before ``ACK``: resume incumbent acceptors, unfence
           scheduler/hub, reap the successor process group, and keep serving
           with zero 503s and zero dropped connections.
        6. On ``ACK``: release incumbent's master socket dup, unpublish
           incumbent's serve record, let already-accepted HTTP requests finish
           with ``Connection: close``, close SSE streams cleanly, and exit 0.
        """
        from local_operator import macos_disclaim, service_handoff
        from local_operator.server import desktop

        state = self.app.state
        scheduler = getattr(state, "scheduler_service", None)
        hub = state.hub_sync
        phases = ReloadPhases()
        started = time.monotonic()
        token = secrets.token_urlsafe(32)
        control_dir, control_sock, sock_path = _create_handoff_control_socket()
        proc: Any = None
        conn: socket.socket | None = None
        scheduler_fenced = False
        hub_fenced = False
        accept_paused = False
        abort_sent = False
        committed = False
        cutover_ms = 0.0

        try:
            bearer_env, bearer_fd = desktop.spawn_bearer_handoff()
            spawn_lock = threading.Lock()
            bearer_closed = False
            worker_entered = False
            worker_exited = False
            spawn_cancelled = False

            def _close_bearer_once() -> None:
                nonlocal bearer_closed
                with spawn_lock:
                    if bearer_fd is None or bearer_closed:
                        return
                    bearer_closed = True
                try:
                    os.close(bearer_fd)
                except OSError:
                    pass

            def _reap_late_successor(fut: asyncio.Future[Any]) -> None:
                if fut.cancelled():
                    return
                try:
                    late = fut.result()
                except BaseException:
                    return
                if late is not None:
                    threading.Thread(
                        target=_reap_successor,
                        args=(late,),
                        name=f"reap-late-succ-{getattr(late, 'pid', 'x')}",
                        daemon=True,
                    ).start()

            try:
                extra_env = {
                    HANDOFF_SOCKET_ENV: str(sock_path),
                    HANDOFF_TOKEN_ENV: token,
                    HANDOFF_HOST_ENV: plan.host,
                    HANDOFF_PORT_ENV: str(plan.port),
                    HANDOFF_INO_ENV: owner.listener_ino,
                    HANDOFF_PREDECESSOR_PID_ENV: str(os.getpid()),
                    **bearer_env,
                }
                argv = [
                    str(plan.interpreter),
                    SAFE_PATH_FLAG,
                    "-m",
                    "local_operator.cli",
                    "serve",
                    "--host",
                    plan.host,
                    "--port",
                    "0",
                ]
                env = successor_env(plan.interpreter, extra=extra_env)
                pass_fds = (bearer_fd,) if bearer_fd is not None else ()

                def _spawn_successor_off_loop() -> Any:
                    # Spawn off MainThread via spawn_disclaimed (kernel posix_spawn
                    # with SETSID + CLOEXEC_DEFAULT + pass_fds on macOS) so rolling
                    # reloads never fork() the multi-hundred-MiB lop serve process on
                    # the event loop. Once entered, THIS worker owns closing bearer_fd
                    # in its finally: so even double coroutine cancellation can never
                    # close bearer_fd out from under an active posix_spawn call.
                    nonlocal worker_entered, worker_exited
                    with spawn_lock:
                        if spawn_cancelled:
                            worker_exited = True
                            return None
                        worker_entered = True
                    try:
                        child = macos_disclaim.spawn_disclaimed(
                            argv,
                            env=env,
                            stdin=subprocess.DEVNULL,
                            pass_fds=pass_fds,
                            record_spawn_chain=False,
                        )
                    finally:
                        _close_bearer_once()
                        with spawn_lock:
                            worker_exited = True
                    with spawn_lock:
                        abort_now = spawn_cancelled
                    if abort_now:
                        _reap_successor(child)
                        return None
                    return child

                spawn_task: asyncio.Future[Any] = asyncio.ensure_future(
                    asyncio.to_thread(_spawn_successor_off_loop)
                )
                try:
                    proc = await asyncio.shield(spawn_task)
                except OSError as exc:
                    raise ReloadRefusal(
                        f"could not spawn ready successor {plan.interpreter}: {exc}; "
                        "still serving the loaded build"
                    ) from exc
                except asyncio.CancelledError:
                    with spawn_lock:
                        spawn_cancelled = True
                    reap_handled = False
                    try:
                        try:
                            late_proc = await asyncio.shield(spawn_task)
                        except BaseException:
                            late_proc = None
                            if isinstance(sys.exc_info()[1], asyncio.CancelledError):
                                raise
                        if late_proc is not None:
                            reap_handled = True
                            await asyncio.to_thread(_reap_successor, late_proc)
                        else:
                            reap_handled = True
                    finally:
                        if not reap_handled:
                            spawn_task.add_done_callback(_reap_late_successor)
                    raise
            finally:
                # Close bearer_fd here ONLY if the worker never started (e.g.
                # setup failed before scheduling or was cancelled before entry)
                # or has already exited. While worker_entered and not
                # worker_exited, the worker thread owns closing bearer_fd.
                with spawn_lock:
                    can_close_here = (not worker_entered) or worker_exited
                if can_close_here:
                    _close_bearer_once()

            if proc is None:  # pragma: no cover - defensive: only reachable if cancelled
                raise asyncio.CancelledError

            # Phase 1: Wait for successor READY while incumbent stays 100% open.
            conn, ready_msg = await _accept_ready_connection(
                control_sock,
                proc,
                token=token,
                timeout_s=HANDOFF_READY_TIMEOUT_S,
            )
            phases.mark("successor boot")

            # Verify target generation did not change while successor booted.
            fresh = self.plan()
            if fresh.target_root != plan.target_root:
                _send_abort_best_effort(conn, "current changed during successor startup")
                abort_sent = True
                raise ReloadRefusal(
                    "current changed during reload preparation; retry its new target"
                )

            # Phase 2: Drain unrecoverable local work (runtime spawn, scheduler,
            # legacy jobs, hub) with HTTP admission STILL 100% OPEN (zero 503s).
            if scheduler is not None:
                scheduler.begin_reload()
                scheduler_fenced = True
            await self.drain(count_requests=False)
            phases.mark("drain")

            # Phase 3: Synchronous atomic cutover — no await between verdict,
            # pause_accept, and SCM_RIGHTS pass_control.
            cutover_started = time.monotonic()
            hub.begin_reload()
            hub_fenced = True
            reason = self.blocker(count_requests=False)
            if reason is not None:
                _send_abort_best_effort(conn, reason)
                abort_sent = True
                raise ReloadRefusal(reason)

            owner.pause_accept()
            accept_paused = True

            handoff_ino = owner.listener_ino
            hot_session_ids = _capture_hot_session_ids(self.app)
            prepare_frame = json.dumps({"op": "commit_fd", "token": token}).encode("utf-8")
            commit_body: dict[str, Any] = {
                "op": "commit",
                "token": token,
                "listener_ino": handoff_ino,
                "host": plan.host,
                "port": plan.port,
                "from_pid": os.getpid(),
                "hot_session_ids": list(hot_session_ids),
            }
            # Carry a claimed desktop plane across the peer-PID- & token-verified
            # 0700 Unix control channel (never env/argv/disk/logs) so an adopted
            # standalone daemon keeps Desktop's bearer active without 503s.
            claim_payload = desktop.claimed_handoff_payload()
            if claim_payload is not None:
                commit_body["claimed_desktop"] = claim_payload
            commit_frame = json.dumps(commit_body).encode("utf-8")
            try:
                conn.settimeout(HANDOFF_ACK_TIMEOUT_S)
                service_handoff.send_control_frame(conn, prepare_frame)
                owner.pass_control(conn, commit_frame)
            except (OSError, service_handoff.HandoffError) as exc:
                raise ReloadRefusal(
                    f"failed to transfer listener to ready successor: {exc}; "
                    "resumed incumbent on loaded build"
                ) from exc

            # Phase 4: Wait for successor ACK proving it is actively accepting.
            ack = await _await_handoff_ack(
                conn,
                token=token,
                expected_ino=handoff_ino,
                timeout_s=HANDOFF_ACK_TIMEOUT_S,
            )
            cutover_ms = (time.monotonic() - cutover_started) * 1000.0
            phases.mark("cutover + ack")

            # Successor holds and is serving the listener; mark committed before
            # releasing incumbent's master socket and retiring cleanly.
            committed = True
            owner.close_master()
            successor_pid = ack.get("pid", ready_msg.get("pid", proc.pid))
            successor_instance = str(ack.get("instance_id", ready_msg.get("instance_id", "")))
            logger.info(
                "serve reload: handed off %s:%d (ino %s) from pid %d (%s) to ready "
                "successor pid %s (%s, instance %s) in %.2fs (cutover %.1fms)",
                plan.host,
                plan.port,
                handoff_ino,
                os.getpid(),
                plan.loaded_root,
                successor_pid,
                plan.target_root,
                successor_instance[:8],
                time.monotonic() - started,
                cutover_ms,
            )
            phases.report("ready-successor handoff")
            await _retire_incumbent_after_handoff(self.app, owner, grace_s=HANDOFF_RETIRE_GRACE_S)
            return True
        except BaseException:
            if not committed:
                if conn is not None and not accept_paused and not abort_sent:
                    _send_abort_best_effort(conn, "incumbent refused handoff")
                # Close the control channel and reap the uncommitted successor
                # BEFORE resuming incumbent acceptors or unfencing scheduler/hub
                # so no late successor ACK can succeed or create split-brain.
                if conn is not None:
                    try:
                        conn.close()
                    except OSError:
                        pass
                    conn = None
                if proc is not None:
                    await asyncio.to_thread(_reap_successor, proc)
                    proc = None
                if accept_paused:
                    try:
                        await owner.resume_accept()
                    except Exception:  # noqa: BLE001 — log loud, never mask refusal
                        logger.error(
                            "serve reload: failed to resume incumbent acceptors after "
                            "aborted ready-successor handoff",
                            exc_info=True,
                        )
                if hub_fenced:
                    hub.end_reload()
                if scheduler_fenced and scheduler is not None:
                    scheduler.end_reload()
                phases.report("ready-successor refused")
            raise
        finally:
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass
            try:
                control_sock.close()
            except OSError:
                pass
            _remove_handoff_control_dir(control_dir)

    def plan(self, *, allow_same_build: bool = False) -> ReloadPlan:
        """Resolve what the replacement will be, or refuse with the reason.

        NO WORK IS DONE HERE, deliberately: this is the half a test can drive on
        a machine with no install (it is a pure read of the pointer, this
        process's own prefix, and two pieces of app state), and keeping it
        separate from the drain means a refusal is decided before anything is
        interrupted.
        """
        return plan_for(self.app, allow_same_build=allow_same_build)

    async def drain(self, *, count_requests: bool = True, poll_s: float = DRAIN_POLL_S) -> None:
        """Wait for the narrow set of things a reload must not cut. Bounded.

        The predicate is the desktop pool's ``reload_blocker``, which is
        deliberately NARROWER than ``in_flight_reason``: that one counts the
        standing relay and the watch lease, both of which are recoverable by
        reconnect and both of which are held for as long as the app is open — so
        gating a reload on it would mean a reload that never happens on exactly
        the machine it exists for.

        ``count_requests=False`` is the SERVING-phase drain, run while admission
        is still open (see ``perform``): in-flight requests are the client's own
        reads, they finish on their own, and they are waited for once, after the
        fence, where no new one can join them.

        A wait that outlives ``DRAIN_WARN_S`` names its blocker at WARNING, once
        per drain: a multi-second blocker must leave a trace in the daemon log an
        operator reads (WARNING), not only at INFO.
        """
        loop = asyncio.get_running_loop()
        started = loop.time()
        deadline = started + DRAIN_BUDGET_S
        named = False
        while True:
            reason = self.blocker(count_requests=count_requests)
            if reason is None:
                return
            now = loop.time()
            if not named and now - started >= DRAIN_WARN_S:
                named = True
                logger.warning(
                    "serve reload: drain has waited %.1f s for %s", now - started, reason
                )
            remaining = deadline - now
            if remaining <= 0:
                raise ReloadRefusal(
                    f"{reason} and it did not finish within {DRAIN_BUDGET_S:.0f}s; "
                    "still serving the loaded build, and the next request will retry"
                )
            await asyncio.sleep(min(poll_s, remaining))

    def blocker(self, *, count_requests: bool = True) -> str | None:
        """Positive local work inventory; unreadable/unsupported always defers."""
        return work_blocker(self.app, count_requests=count_requests)


def work_blocker(app: Any, *, count_requests: bool = True) -> str | None:
    """The reload drain's inventory of work a re-exec must not cut, or ``None``.

    A module function rather than only ``ReloadWatch.blocker`` so the loop
    watchdog (``server/loop_watchdog.py``) applies the SAME rules from its own
    thread. Every probe it calls is a read (counters, ``task.done()``, a lock's
    ``locked()``), so reading it off the loop can only see a slightly stale
    value — never mutate one — and the exec it gates re-reads nothing after.

    ``count_requests=False`` skips the in-flight request count, for two callers
    that must not gate on it. The loop watchdog's emergency restart: on a wedged
    loop the in-flight requests are the work that CANNOT finish, so counting them
    would refuse the restart in exactly the state it exists for. And the reload's
    SERVING-phase drain (``ReloadWatch.perform`` before the admission fence
    closes): there the requests are still arriving and being answered, and they
    are waited for after the fence instead. Everything unrecoverable (a runtime
    mid-spawn, scheduler runs, legacy jobs, hub work, the Aida bootstrap) still
    blocks in both.
    """
    state = getattr(app, "state", None)
    try:
        pool = getattr(state, "desktop_sessions", None)
        if pool is not None:
            check = getattr(pool, "reload_blocker", None)
            if not callable(check):
                return "desktop reload safety capability is unavailable"
            reason = check()
            if reason is not None and not isinstance(reason, str):
                return "desktop reload safety probe is unreadable"
            if reason:
                return reason
        if getattr(state, FENCE_ATTR, False) is not True:
            return "request admission inventory is unavailable"
        # An ABSENT counter under a live fence is still unreadable inventory,
        # not "zero requests": a fixture or a rebuilt app can leave the fence
        # set and the counter gone, and reading that as 0 would let a reload
        # exec over work it cannot see. Same fail-closed direction as the
        # fence guard above.
        requests = getattr(state, REQUESTS_ATTR, None)
        if requests is None:
            return "request admission inventory is unavailable"
        if count_requests and int(requests):
            return f"{requests} daemon-owned request(s)"
        scheduler = getattr(state, "scheduler_service", None)
        if scheduler is not None:
            check = getattr(scheduler, "reload_blocker", None)
            if not callable(check):
                return "scheduler reload safety capability is unavailable"
            reason = check()
            if reason is not None and not isinstance(reason, str):
                return "scheduler reload safety probe is unreadable"
            if reason:
                return reason
        manager = getattr(state, "job_manager", None)
        if manager is not None:
            for job in manager.jobs.values():
                task = getattr(job, "task", None)
                if task is not None and not task.done():
                    return "daemon-owned legacy job is active"
                if getattr(job, "status", None) in ("pending", "processing"):
                    return "daemon-owned legacy job is pending"
        hub = getattr(state, "hub_sync", None)
        check = getattr(hub, "reload_blocker", None)
        if not callable(check):
            return "hub continuity is unsupported; handoff deferred"
        reason = check()
        if reason is not None and not isinstance(reason, str):
            return "hub reload safety probe is unreadable"
        if reason:
            return reason
        boot = getattr(state, "aida_boot_task", None)
        if boot is not None and not boot.done():
            return "daemon bootstrap work is active"
    except Exception:  # noqa: BLE001 — unreadable is never permission to exec
        logger.warning("serve reload: local work inventory is unreadable", exc_info=True)
        return "daemon-owned work inventory is unreadable; handoff deferred"
    return None


def plan_for(app: Any, *, allow_same_build: bool = False) -> ReloadPlan:
    """``ReloadWatch.plan`` as a function, so the loop watchdog can plan without a watch."""
    from local_operator import update
    from local_operator.server import registry as serve_registry

    fd = listener_fd(app)
    if fd is None:
        raise ReloadRefusal(
            "this daemon has no listening socket of its own to carry across an "
            "exec (a --reload child's port belongs to its supervisor)"
        )
    announced = serve_registry.advertised_address(app)
    if announced is None:
        raise ReloadRefusal("this daemon was never told which address it is serving on")
    interpreter = update.current_interpreter()
    if interpreter is None and allow_same_build:
        # The emergency restart's only question is "a build that can start",
        # and the loaded one can: an editable or rig run has no pointer.
        interpreter = sys.executable
    if interpreter is None:
        raise ReloadRefusal(
            "the install pointer resolves to nothing, so there is no build to move onto; "
            "run `lop update` or `lop-update` first"
        )
    target_root = update.current_install_root()
    loaded_root = Path(update.process_install_root())
    if not allow_same_build and target_root is not None and _same_tree(loaded_root, target_root):
        raise ReloadRefusal(
            f"this daemon is already running the build the pointer names ({loaded_root})"
        )
    host, port = announced
    return ReloadPlan(
        interpreter=Path(interpreter),
        target_root=target_root or Path(interpreter).parent.parent,
        loaded_root=loaded_root,
        listener_fd=fd,
        host=host,
        port=int(port),
    )


def restart_blocker(app: Any) -> str | None:
    """Why the loop watchdog's emergency restart must not happen now, or ``None``.

    A requested reload that is pending or mid-drain owns this process's exit
    (its admission fence is closed and it will exec or refuse on its own), so
    the watchdog never races it. Otherwise: :func:`work_blocker` minus the
    request count, for the reason that function's docstring gives.
    """
    state = getattr(app, "state", None)
    if getattr(state, PENDING_ATTR, False) or getattr(state, ADMISSION_ATTR, False):
        return "a requested reload is pending or draining; it owns this exit"
    return work_blocker(app, count_requests=False)


def emergency_restart(app: Any) -> str | None:
    """Re-exec this stalled daemon onto the current build; returns why not on refusal.

    THE SAME EXEC AN OPERATOR'S RELOAD PERFORMS (same pid, inherited listener,
    piped bearer, ``SIG_IGN`` across the boot window), with two deliberate
    differences, both because the caller is ``loop_watchdog``'s thread and the
    loop it watches is not turning:

    * no drain loop and no smoke: both await on the stalled loop. The gate is
      :func:`restart_blocker`, sampled by the caller immediately before this;
    * the loaded build is an acceptable target: the point is a fresh image of a
      build that can start, not a move, so "already running it" is not a refusal.

    Never raises: a refusal or a failed exec is returned as the sentence to log,
    and the daemon keeps running exactly as it was (fail closed).
    """
    try:
        resolved = plan_for(app, allow_same_build=True)
    except ReloadRefusal as refusal:
        return str(refusal)
    except Exception as error:  # noqa: BLE001 — an unplannable restart keeps the daemon
        return f"restart plan unreadable: {error!r}"
    logger.warning(
        "serve loop watchdog: pid %d re-executing onto %s (interpreter %s, listener fd %d)",
        os.getpid(),
        resolved.target_root,
        resolved.interpreter,
        resolved.listener_fd,
    )
    handoff = capture_move_handoff(app)
    try:
        _exec(resolved)
    except OSError as error:
        return f"re-exec failed: {error!r}"
    finally:
        _discard_handoff(handoff)
    return "re-exec returned without replacing the process"  # pragma: no cover


def _discard_handoff(path: Path | None) -> None:
    """Remove a move handoff after a failed or returning exec (best-effort)."""
    if path is None:
        return
    try:
        path.unlink()
    except OSError:
        pass


def _record_handoff_skipped(config_dir: Path, reason: str) -> None:
    """Best-effort observe-only "not written" record for a move handoff."""
    try:
        from local_operator.server.utils import desktop_sessions

        desktop_sessions.record_prewarm_handoff_skipped(config_dir, reason)
    except Exception:  # noqa: BLE001 — observe-only: never break a move
        logger.warning("[facade-prewarm] handoff skipped record not written", exc_info=True)


def _capture_hot_session_ids(app: Any) -> tuple[str, ...]:
    """Read this pool's hot conversation IDs for ready-successor ``COMMIT`` handoff.

    Mirrors :func:`capture_move_handoff` without writing a PID-scoped disk
    marker (the ready successor runs under a new PID, so IDs travel over the
    authenticated ``SCM_RIGHTS`` control channel instead). Best-effort: never
    blocks or fails a rollover.
    """
    try:
        pool = getattr(getattr(app, "state", None), "desktop_sessions", None)
        ids_of = getattr(pool, "prewarm_handoff_ids", None)
        if not callable(ids_of):
            return ()
        raw_ids = ids_of()
        if not isinstance(raw_ids, (list, tuple)) or not raw_ids:
            return ()
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in raw_ids:
            if isinstance(item, str) and item and item not in seen:
                seen.add(item)
                cleaned.append(item)
                if len(cleaned) >= 32:
                    break
        return tuple(cleaned)
    except Exception:  # noqa: BLE001 — warm hint never blocks a move
        logger.debug("[facade-prewarm] ready-successor hot set unavailable", exc_info=True)
        return ()


def _handoff_read_attach_outran_s(pool: Any) -> float:
    """Best-effort remaining read-attach quiet window from the leaving pool.

    Carried into the move marker so the successor's first open does not re-pay
    the first-frame grace the leaving image already learned to skip. Any
    failure or an older pool without the query reads as ``0.0`` (no carry):
    a warm hint never blocks a move.
    """
    hint_of = getattr(pool, "prewarm_handoff_read_attach_outran_s", None)
    if not callable(hint_of):
        return 0.0
    try:
        raw = hint_of()
    except Exception:  # noqa: BLE001 — a hint never blocks a move
        logger.debug("[facade-prewarm] read-attach outran hint unavailable", exc_info=True)
        return 0.0
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return 0.0
    return float(raw)


def capture_move_handoff(app: Any) -> Path | None:
    """Write this pool's hot set for the image about to replace this one.

    Called immediately before the reload ``execve`` (the operator move and the
    loop watchdog's emergency restart). The successor shares this pid but
    nothing else in memory: its boot prewarm would otherwise derive candidates
    only from the session store (pinned rows first), losing the conversations
    this image had warm and the user was just on. The file is one-shot and
    pid-checked by the reader (``consume_prewarm_handoff``). Best-effort by
    contract — a move must never fail because a hint could not be written.
    Returns the file path (for cleanup if the exec fails) or ``None``.
    """
    config_dir: Path | None = None
    try:
        state = getattr(app, "state", None)
        pool = getattr(state, "desktop_sessions", None)
        ids_of = getattr(pool, "prewarm_handoff_ids", None)
        config_manager = getattr(state, "config_manager", None)
        raw_config_dir = getattr(config_manager, "config_dir", None)
        if not callable(ids_of) or raw_config_dir is None:
            logger.warning("[facade-prewarm] handoff not written: no desktop pool with a hot set")
            return None
        config_dir = Path(raw_config_dir)
        raw_ids = ids_of()
        if not isinstance(raw_ids, (list, tuple)) or not raw_ids:
            logger.warning("[facade-prewarm] handoff not written: pool hot set is empty")
            _record_handoff_skipped(config_dir, "pool hot set is empty")
            return None
        ids = tuple(raw_ids)
        from local_operator.server.utils.desktop_sessions import (
            prewarm_handoff_path,
            write_prewarm_handoff,
        )

        if not write_prewarm_handoff(
            config_dir, ids, read_attach_outran_s=_handoff_read_attach_outran_s(pool)
        ):
            logger.warning("[facade-prewarm] handoff not written: no valid session ids")
            return None
        return prewarm_handoff_path(config_dir)
    except Exception:  # noqa: BLE001 — a warm hint never blocks a move
        logger.warning("[facade-prewarm] handoff not written", exc_info=True)
        if config_dir is not None:
            _record_handoff_skipped(config_dir, "handoff write failed")
        return None


def _ignore_reload_signal() -> Any:
    """Set :data:`RELOAD_SIGNAL` to ``SIG_IGN`` for the exec; return the restorer.

    ``signal.signal`` works only on the main thread, and the loop watchdog execs
    from its own thread while the main (loop) thread is stalled. The
    disposition is process-wide either way, so off the main thread the C
    library's ``signal`` sets it directly; the restorer puts back the exact
    handler pointer it replaced (only reached when the exec FAILED).
    """
    # Bind the narrowed value locally: the restorer lambdas would otherwise
    # re-read the module global, which the type checker cannot narrow.
    signum = RELOAD_SIGNAL
    if signum is None:
        return lambda: None
    if threading.current_thread() is threading.main_thread():
        previous = signal.getsignal(signum)
        signal.signal(signum, signal.SIG_IGN)
        return lambda: signal.signal(signum, previous)
    # ``ctypes`` is imported at module scope (review N1): this runs inside a
    # wedged process, where taking the import machinery is one more lock.
    libc = ctypes.CDLL(None, use_errno=True)
    libc.signal.restype = ctypes.c_void_p
    libc.signal.argtypes = (ctypes.c_int, ctypes.c_void_p)
    raw = libc.signal(int(signum), 1)  # 1 == SIG_IGN on POSIX
    return lambda: libc.signal(int(signum), raw)


def _same_tree(left: Path, right: Path) -> bool:
    """Are these two paths the same directory, compared through symlinks?

    ``current`` is a symlink, and a daemon's ``sys.prefix`` is the concrete
    generation path, so a string comparison would call an identical tree
    different and reload a daemon onto the build it is already running — the
    exact case this refusal exists to prevent.
    """
    try:
        return left.resolve() == right.resolve()
    except OSError:  # pragma: no cover - an unresolvable path is not a match
        return False


#: What ``readlink /proc/self/fd/N`` returns for an inotify instance on Linux.
INOTIFY_FD_TARGET = "anon_inode:inotify"


def close_inotify_on_exec(proc_fd_dir: str = "/proc/self/fd") -> list[int]:
    """Mark every inotify fd this process holds close-on-exec; return the fds marked.

    WHY: an in-place ``execve`` keeps every fd without ``FD_CLOEXEC``, and an inotify
    instance carries its WATCHES with it. Builds before #4193 (and watchdog's observer,
    which calls plain ``inotify_init()``) opened inotify fds without the flag, so each
    move onto a new build handed the old image's instances to an image that does not
    know they exist and never closes them. Measured on node2: a serve that had re-exec'd
    across two releases held 21 inotify fds and 176,515 watches; one fresh-pid restart
    brought it to 1 fd and 428 watches. The watches count against the per-user
    ``fs.inotify.max_user_watches`` limit, and once that is spent OTHER programs
    (editors, file watchers, ``tail -f``) fail with ENOSPC.

    WHY EVERY inotify fd, not only the stale ones: the successor image re-creates the
    watchers it needs (the Library watcher, watchdog observers) from scratch, so no
    inotify instance in this process is meant to cross the exec. Live watchers keep
    working until the exec itself, because ``FD_CLOEXEC`` only acts at exec time.

    ONLY inotify fds are touched (matched by their ``/proc`` link target), so the
    listening socket and the bearer pipe the exec deliberately passes are left exactly
    as they are. ``os.set_inheritable(fd, False)`` sets ``FD_CLOEXEC`` without a
    module-level ``fcntl`` import, keeping this module importable on Windows.

    Linux only (``/proc`` and inotify); a no-op returning ``[]`` elsewhere. Best
    effort: an fd that closes between the listing and the flag (another thread) is
    skipped, because failing the reload over a leak guard would be the worse outcome.
    """
    if not sys.platform.startswith("linux"):
        return []
    try:
        names = os.listdir(proc_fd_dir)
    except OSError:
        return []
    marked: list[int] = []
    for name in names:
        try:
            fd = int(name)
            if os.readlink(os.path.join(proc_fd_dir, name)) != INOTIFY_FD_TARGET:
                continue
            if os.get_inheritable(fd):
                os.set_inheritable(fd, False)
                marked.append(fd)
        except (OSError, ValueError):
            # The listing's own fd (closed by now) and any fd another thread closed
            # mid-walk land here; neither is a reason to abandon the reload.
            continue
    return marked


def _exec(plan: ReloadPlan) -> None:
    """Replace this process image. Separated so a test can observe the plan.

    ``os.execve`` and not ``os.execvpe``: the environment is passed explicitly
    because it is the whole of what this process knows that its successor needs
    — the desktop claim, the config root, the log directory, the auth posture —
    and ``execvpe`` would search ``PATH`` for an image this code has already
    resolved to an exact path.

    ``argv[0]`` IS THE INTERPRETER'S OWN PATH, and that is a deliberate trade
    against this repository's process-naming ladder. A branded ``argv[0]`` is
    only safe alongside a branded image (``procname.spawn_identity``), and the
    branded hardlink is planted per venv — the NEW generation's tree may not have
    one yet, which ``update._post_upgrade_invocation`` records for the same
    reason. CPython on Linux derives ``sys.executable`` from ``argv[0]``, so a
    labelled ``argv[0]`` here would hand the replacement an EMPTY
    ``sys.executable`` and break every ``subprocess.run([sys.executable, …])``
    in it. Correctness of the daemon wins over the name it appears under, and
    the role is still readable from the command line beside it and from the
    record the replacement republishes.

    ``-P`` (``SAFE_PATH_FLAG``) rides along for the reason it does on every other
    product spawn: the successor must import from its own generation rather than
    from whatever directory this one happened to be started in.

    TWO THINGS HAPPEN HERE THAT ARE NOT ABOUT THE EXEC ITSELF, and both exist for
    the window between this call and the successor's first instruction — a window
    the record CANNOT cover, because the record it will publish does not exist
    yet (serve-reload review round 1, R1-1 and NIT-2).
    """
    fd = plan.listener_fd
    # The fd must survive ``execve``. Python 3's PEP 446 makes every fd
    # non-inheritable by default, so without this the replacement starts with no
    # listener and the port is simply gone — the failure mode this whole module
    # exists to avoid, and it is silent from the outside.
    os.set_inheritable(fd, True)
    # AND THE SIGNAL MUST BE MADE HARMLESS, which is not belt-and-braces. For the
    # successor's whole boot the LAST published record is still live and
    # heartbeat-fresh, still advertising ``reloadable: true``, while the process
    # it names has not yet reached ``add_signal_handler`` — so SIGUSR1 is still
    # at its DEFAULT disposition of terminate. A second ``lop services restart``,
    # or the app's own updater firing twice (measured 24 s apart on the reporting
    # host), signals inside that window and kills the daemon it was moving.
    # Reproduced end to end in review: 1.45 s of stale-but-live record, SIGUSR1
    # at t=0.8 s, pid gone, port dead, nothing logged.
    #
    # ``SIG_IGN`` SURVIVES ``execve`` (POSIX inherits ignored dispositions across
    # it, unlike handlers), so the successor starts deaf and
    # ``add_signal_handler`` then installs the real handler. That closes the
    # window by construction rather than by timing.
    previous = _ignore_reload_signal()
    # No inotify instance (or its watches) may cross into the new image; see
    # ``close_inotify_on_exec`` for the measured leak this stops. Not undone on a
    # failed exec: the flag only matters at exec time, so it costs a live watcher
    # nothing.
    marked = close_inotify_on_exec()
    if marked:
        logger.info("serve reload: %d inotify fd(s) set close-on-exec", len(marked))
    argv = [
        str(plan.interpreter),
        SAFE_PATH_FLAG,
        "-m",
        "local_operator.cli",
        "serve",
        "--host",
        plan.host,
        "--port",
        str(plan.port),
        "--listener-fd",
        str(fd),
    ]
    # THE DESKTOP BEARER CROSSES BY PIPE, NEVER BY ENVIRONMENT (operator ask a-772b). The
    # serve start-up adopted it out of ``os.environ`` (``desktop.adopt_spawn_bearer``), so
    # ``dict(os.environ)`` no longer carries it; exporting it here would put it back in the
    # successor's exec-time block, which same-user ``ps -E`` reads for the process's life.
    # The successor adopts it from the descriptor, so the app's bearer stays the same across
    # the reload -- the invariant ``daemon-status.ts`` in the desktop app names.
    from local_operator.server import desktop

    bearer_env, bearer_fd = desktop.spawn_bearer_handoff()
    try:
        os.execve(
            str(plan.interpreter),
            argv,
            successor_env(plan.interpreter, extra=bearer_env),
        )
    finally:
        if bearer_fd is not None:
            # Reached only on a failed exec: the pipe is this attempt's, and a retry mints its own.
            os.close(bearer_fd)
        # Reached only when the exec FAILED — a successful one never returns.
        # Both restorations run even if the first raises (serve-reload review round 2, R2-7):
        # a daemon left deaf is worse off than one left with a writable
        # descriptor, because the first can never be asked to reload again.
        # The descriptor goes back exactly as the reload found it, because this
        # process is still serving: an fd left inheritable would be handed to
        # every child it later spawns, including the runtime spawns that are its
        # whole purpose.
        try:
            previous()
        finally:
            os.set_inheritable(fd, False)


def _smoke(interpreter: Path) -> None:
    """Prove the target build can even start its CLI, or refuse. Bounded.

    THE ONE THING THAT MAKES "FAIL-CLOSED, ALWAYS" TRUE ON THE FAR SIDE OF THE
    EXEC (serve-reload review round 1, R1-5). Every other refusal in this module happens
    BEFORE anything is interrupted, which is what makes a refusal cheap: the
    daemon keeps its pid, its socket and its record. An exec into a build that
    cannot import its own CLI is the one failure with no such floor — a dead
    daemon, a dead port, and no process left to log it. This is the cheapest
    check that distinguishes "a build is there" from "a build works".

    A CHECK THAT COULD NOT RUN IS NOT A BAD BUILD, which is the same rule
    ``server/retire`` applies to its own probes and the app's seal probe applies
    to ``codesign``: a spawn failure, a timeout or a vanished interpreter is
    logged and the reload PROCEEDS, because a machine where the probe cannot run
    is a machine where refusing would strand the daemon on the old build for that
    reason alone — and the pointer was already trusted enough to resolve. A check
    that RAN and exited non-zero is a refusal.
    """
    try:
        completed = subprocess.run(  # noqa: S603 — fixed argv, no shell
            [str(interpreter), SAFE_PATH_FLAG, "-c", "import local_operator.cli"],
            capture_output=True,
            text=True,
            timeout=SMOKE_TIMEOUT_S,
            check=False,
            env=successor_env(interpreter),
        )
    except (OSError, subprocess.SubprocessError):  # noqa: PERF203 — one probe, once
        logger.warning(
            "serve reload: the build at %s could not be smoke-tested; proceeding on the "
            "pointer's word alone",
            interpreter,
            exc_info=True,
        )
        return
    if completed.returncode == 0:
        return
    output = (completed.stderr or completed.stdout or "").strip().splitlines()
    detail = output[-1][:200] if output else "no output"
    raise ReloadRefusal(
        f"the build at {interpreter} cannot import its own CLI "
        f"(exit {completed.returncode}: {detail}); still serving the loaded build"
    )


def observe_reload(task: asyncio.Task[None]) -> None:
    """Report a reload task that DIED, rather than letting it die silently.

    The same reasoning as ``retire.observe_poll``, and it matters more here: a
    reload task that died leaves a daemon that still ADVERTISES the capability in
    its record, so a caller would go on signalling a process whose handler now
    sets an Event nothing is waiting on — the request accepted, the daemon
    unmoved, and no line anywhere explaining either.

    A cancelled task is the ordinary teardown and is not reported: the lifespan
    cancels this task as part of ``stop``, which is a successful ending.
    """
    if task.cancelled():
        return
    failure = task.exception()
    if failure is not None:
        logger.error(
            "serve reload task died; this daemon will keep serving its loaded build "
            "and its record still advertises the reload capability",
            exc_info=failure,
        )


def install(app: "FastAPI", stop: asyncio.Event | None = None) -> ReloadWatch | None:
    """Arm the reload for this daemon, or return ``None`` when it cannot be armed.

    Called from the lifespan, inside the running loop, because that is the only
    context in which ``add_signal_handler`` works — and it is the right one
    anyway: the handler must set an asyncio Event on THIS loop rather than a flag
    some other thread reads.

    ``None`` is refusal, not failure, and the daemon keeps serving: a ``--reload``
    child (whose port is its supervisor's), a boot that was never announced,
    a platform without ``SIGUSR1`` at all, and a platform whose ``asyncio`` cannot
    take signal handlers (Windows raises ``NotImplementedError``) all land here.
    Each is the pre-existing behaviour, which is what makes ``None`` safe to
    return without a fallback.
    """
    if RELOAD_SIGNAL is None:
        # R7-1's second half: the import no longer fails on such a platform, so the
        # refusal has to be stated here instead — and it is the same refusal the
        # rest of the module already understands, because the record's `reloadable`
        # is `watch is not None`.
        logger.debug("serve reload not armed: this platform has no SIGUSR1")
        return None
    if not is_reloadable(app):
        logger.debug("serve reload not armed: this boot has no listener of its own")
        return None
    watch = ReloadWatch(app, stop=stop)
    loop = asyncio.get_running_loop()
    try:
        loop.add_signal_handler(RELOAD_SIGNAL, watch.request)
    except (NotImplementedError, RuntimeError, ValueError):
        logger.debug("serve reload not armed: this platform has no asyncio signal handlers")
        return None
    return watch


def _create_handoff_control_socket() -> tuple[Path, socket.socket, Path]:
    """Bind a private ``0700``/``0600`` ``AF_UNIX`` listener inside the path cap."""
    af_unix = _unix_socket_family()
    if af_unix is None:
        raise ReloadRefusal("platform does not support AF_UNIX handoff control sockets")
    raw_dir = tempfile.mkdtemp(prefix="lop-ho-")
    sock_path = Path(raw_dir) / "c.sock"
    # macOS ``AF_UNIX`` ``sun_path`` caps at 104 bytes (Linux at 108); fall back
    # to ``/tmp`` when ``TMPDIR`` pushes the socket path near the kernel limit.
    if len(os.fsencode(str(sock_path))) > 96:
        _remove_handoff_control_dir(Path(raw_dir))
        raw_dir = tempfile.mkdtemp(prefix="lop-ho-", dir="/tmp")  # noqa: S108 — kernel sun_path cap
        sock_path = Path(raw_dir) / "c.sock"
    control_dir = Path(raw_dir)
    os.chmod(control_dir, 0o700)
    server = socket.socket(af_unix, socket.SOCK_STREAM)
    try:
        server.bind(str(sock_path))
        os.chmod(sock_path, 0o600)
        server.listen(4)
        server.setblocking(False)
    except BaseException:
        server.close()
        _remove_handoff_control_dir(control_dir)
        raise
    return control_dir, server, sock_path


async def _accept_ready_connection(
    control_sock: socket.socket,
    proc: Any,
    *,
    token: str,
    timeout_s: float,
) -> tuple[socket.socket, dict[str, Any]]:
    """Wait for the spawned successor to connect and announce ``READY``.

    Polls ``proc.poll()`` beside ONE persistent ``loop.sock_accept`` task
    (via ``asyncio.wait`` without cancelling on poll ticks) so an early crash
    is detected in milliseconds without ever dropping a connection that races
    a poll timeout boundary.
    """
    from local_operator import service_handoff

    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    accept_task: asyncio.Task[tuple[socket.socket, Any]] | None = None
    try:
        while True:
            rc = proc.poll()
            if rc is not None:
                raise ReloadRefusal(
                    f"ready successor exited before signalling READY (exit {rc}); "
                    "still serving the loaded build"
                )
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise ReloadRefusal(
                    f"ready successor did not signal READY within {timeout_s:g}s; "
                    "still serving the loaded build"
                )
            if accept_task is None:
                accept_task = asyncio.create_task(loop.sock_accept(control_sock))
            done, _ = await asyncio.wait(
                {accept_task},
                timeout=min(HANDOFF_WAIT_POLL_S, remaining),
            )
            if not done:
                continue
            completed_task = accept_task
            accept_task = None
            try:
                conn, _ = completed_task.result()
            except OSError as exc:
                rc = proc.poll()
                if rc is not None:
                    raise ReloadRefusal(
                        f"ready successor exited before signalling READY (exit {rc}); "
                        "still serving the loaded build"
                    ) from exc
                raise ReloadRefusal(
                    f"handoff control socket accept failed ({exc}); "
                    "still serving the loaded build"
                ) from exc

            # Authenticate the connecting peer before accepting its frame.
            peer = service_handoff.peer_pid(conn)
            if peer is not None and peer != proc.pid:
                logger.warning(
                    "serve reload: rejected unexpected peer pid %d on handoff control socket "
                    "(expected successor pid %d)",
                    peer,
                    proc.pid,
                )
                conn.close()
                continue

            try:
                conn.settimeout(min(5.0, max(0.5, deadline - loop.time())))
                raw = await asyncio.to_thread(service_handoff.recv_control_frame, conn)
                msg = json.loads(raw.decode("utf-8"))
            except (OSError, ValueError, service_handoff.HandoffError) as exc:
                conn.close()
                rc = proc.poll()
                if rc is not None:
                    raise ReloadRefusal(
                        f"ready successor exited during READY handshake (exit {rc}: {exc}); "
                        "still serving the loaded build"
                    ) from exc
                continue

            if not isinstance(msg, dict) or not secrets.compare_digest(
                str(msg.get("token", "")), token
            ):
                conn.close()
                continue

            op = msg.get("op")
            if op == "error":
                detail = str(msg.get("reason") or "unknown startup error")
                conn.close()
                raise ReloadRefusal(
                    f"ready successor failed during startup ({detail}); "
                    "still serving the loaded build"
                )
            if op == "ready":
                return conn, msg
            conn.close()
    finally:
        if accept_task is not None:
            if not accept_task.done():
                accept_task.cancel()
            results = await asyncio.gather(accept_task, return_exceptions=True)
            if results and isinstance(results[0], tuple) and len(results[0]) >= 1:
                leaked = results[0][0]
                if isinstance(leaked, socket.socket):
                    try:
                        leaked.close()
                    except OSError:
                        pass


def _send_abort_best_effort(conn: socket.socket, reason: str) -> None:
    """Tell a ready successor to exit cleanly before accepting."""
    from local_operator import service_handoff

    payload = json.dumps({"op": "abort", "reason": reason[:200]}).encode("utf-8")
    try:
        conn.settimeout(1.0)
        service_handoff.send_control_frame(conn, payload)
    except (OSError, service_handoff.HandoffError):
        pass


async def _await_handoff_ack(
    conn: socket.socket,
    *,
    token: str,
    expected_ino: str,
    timeout_s: float,
) -> dict[str, Any]:
    """Wait for the committed successor's ``ACK`` confirming live acceptance."""
    from local_operator import service_handoff

    def _read() -> dict[str, Any]:
        conn.settimeout(timeout_s)
        raw = service_handoff.recv_control_frame(conn)
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise service_handoff.HandoffError("malformed ACK frame")
        return parsed

    try:
        ack = await asyncio.wait_for(asyncio.to_thread(_read), timeout=timeout_s + 0.5)
    except (asyncio.TimeoutError, OSError, ValueError, service_handoff.HandoffError) as exc:
        raise ReloadRefusal(
            f"ready successor did not ACK listener cutover within {timeout_s:g}s ({exc}); "
            "resumed incumbent on loaded build"
        ) from exc

    if not secrets.compare_digest(str(ack.get("token", "")), token):
        raise ReloadRefusal(
            "ready successor ACK carried an invalid token; resumed incumbent on loaded build"
        )
    if ack.get("op") != "ack":
        reason = str(ack.get("reason") or ack.get("op") or "rejected")
        raise ReloadRefusal(
            f"ready successor rejected listener cutover ({reason}); "
            "resumed incumbent on loaded build"
        )
    if str(ack.get("listener_ino", "")) != expected_ino:
        raise ReloadRefusal(
            "ready successor ACK named a different listener inode; "
            "resumed incumbent on loaded build"
        )
    return ack


def _reap_successor(proc: Any) -> None:
    """Terminate and reap an uncommitted successor's process group cleanly."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            proc.terminate()
            proc.wait(timeout=2.0)
        except Exception:  # noqa: BLE001 — best-effort cleanup
            try:
                proc.kill()
                proc.wait(timeout=2.0)
            except Exception:  # noqa: BLE001
                pass
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.wait(timeout=2.0)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        pass


async def _retire_incumbent_after_handoff(
    app: Any,
    owner: "ListenerOwner",
    *,
    grace_s: float = HANDOFF_RETIRE_GRACE_S,
) -> None:
    """Drain already-accepted incumbent requests cleanly and exit after ACK.

    The successor is ALREADY live and accepting on the bound port. Existing
    keep-alive connections are asked to close once their in-flight response
    finishes (``Connection: close``), the incumbent's old serve record is
    unpublished immediately so discovery sees only the successor, lingering
    SSE streams are closed cleanly so clients reconnect instantaneously to the
    live successor, and uvicorn exits cleanly with code 0.
    """
    state = getattr(app, "state", None)
    # Unpublish the incumbent's old serve record immediately so ``services.scan``
    # sees only the live successor.
    heartbeat = getattr(state, "serve_heartbeat", None)
    if heartbeat is not None and not heartbeat.done():
        heartbeat.cancel()
        await asyncio.gather(heartbeat, return_exceptions=True)
    publisher = getattr(state, "serve_publisher", None)
    if publisher is not None:
        try:
            publisher.close()
        except Exception:  # noqa: BLE001 — best-effort unpublish
            pass
        setattr(state, "serve_publisher", None)
        setattr(state, "serve_heartbeat", None)

    # Close idle keep-alive sockets and mark active HTTP requests Connection: close.
    owner.retire_connections()

    # Wait briefly for already-accepted HTTP responses to finish cleanly.
    loop = asyncio.get_running_loop()
    deadline = loop.time() + max(0.0, grace_s)
    while int(getattr(state, REQUESTS_ATTR, 0) or 0) > 0:
        remaining = deadline - loop.time()
        if remaining <= 0:
            break
        await asyncio.sleep(min(0.025, remaining))

    # Close lingering SSE streams cleanly so clients reconnect to the live successor.
    from local_operator.server.shutdown import drain_active_streams

    drain_active_streams(app)
    desktop_feed = getattr(state, "desktop_feed", None)
    if desktop_feed is not None:
        try:
            await desktop_feed.close()
            setattr(state, "desktop_feed", None)
        except Exception:  # noqa: BLE001
            pass

    if not owner.retire_uvicorn(grace_s=1.0):
        try:
            os.kill(os.getpid(), signal.SIGTERM)
        except OSError:
            pass
