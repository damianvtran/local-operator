"""Peer-verified phone location courier authority between runtime and ``lop mobile`` daemon.

Why this module exists
----------------------
A phone's ``location_provide`` / ``location_cancel`` relayed by ``lop mobile`` over the
daemon's loopback TCP control socket arrives on a connection authenticated only by the
on-disk ``control_key``. A same-uid ``bash`` tool child can read that key and self-select
``client="daemon"``, so neither ``conn.kind == "daemon"`` nor ``device_key`` can prove a
location frame came from the daemon courier rather than from a local child.

Instead each :class:`~local_operator.session.runtime.server.RuntimeServer` mints its own
random 32-byte ``location_courier_key`` in RAM (independent of the spawn capability)
and pushes
it to the local daemon ONLY over a two-sided kernel-PID-verified bootstrap channel:

- POSIX: Unix domain socket at ``/tmp/lop-lcc-<sha256(config_dir)[:16]>.sock`` (``0600``).
  The daemon holds an exclusive ``flock`` on a sibling ``.lock`` file for its whole
  lifetime BEFORE unlinking any stale socket, so a second daemon never unlinks a live
  daemon's socket. Runtime verifies the UDS acceptor's kernel ``peer_identity`` PID
  equals ``tcp_listener_owner_pid(daemon_loopback_port)`` (the owner of the daemon's
  loopback HTTP TCP listener, resolved from config/default — NEVER from a frame) and
  that the process generation is still live BEFORE writing a single payload byte.
- Daemon: verifies kernel ``peer_identity`` of the UDS peer BEFORE reading payload,
  requires ``payload["pid"] == peer_pid`` (a child process sending the runtime's pid
  fails because the kernel reports the child's own pid), checks the live
  ``SessionEntry`` and process ``start_time`` generation, and stores the key ONLY in
  the daemon instance's RAM dict keyed by ``(pid, start_time)``.
- Windows: loopback TCP listener owner via ``iphlpapi.GetExtendedTcpTable`` (owner-PID
  table, ``TCP_TABLE_OWNER_PID_LISTEN``) and named pipe peer PID via
  ``GetNamedPipeServerProcessId`` / ``GetNamedPipeClientProcessId``. Any unavailable
  kernel PID check fails closed (never falls back to ``conn.kind`` or ``device_key``).

Per-frame HMAC binds ``courier_proof`` to a fresh per-connection server challenge
nonce (``conn.location_courier_nonce``) and the exact operation fields, so replaying a
captured proof on another TCP connection — or changing ``request_id``,
``relay_auth_device_id``, ``nonce`` or ``reason`` on the same connection — fails.

Key hygiene: never written to disk, ``SessionRecord``, ``SessionEntry`` serialized
fields, logs, exception ``repr`` or projections. Errors log ``type(exc).__name__`` only.
"""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import hashlib
import hmac
import json
import logging
import os
import socket
import struct
import subprocess
import sys
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

COURIER_DOMAIN = "lop-location-courier-v1"
COURIER_OPS = frozenset({"location_provide", "location_cancel"})
MAX_COURIER_KEYS = 256
MAX_BOOTSTRAP_BYTES = 4096
BOOTSTRAP_READ_TIMEOUT_S = 2.0
PUSH_TIMEOUT_S = 1.5

# Mirrors ``local_operator.mobile.daemon.DEFAULT_PORT`` without importing daemon
# (and its Starlette/web stack) into every runtime process at startup.
DEFAULT_DAEMON_PORT = 4098

_TCP_STATE_LISTEN = 0x0A
logger = logging.getLogger(__name__)

_MIB_TCP_STATE_LISTEN = 2
_TCP_TABLE_OWNER_PID_LISTEN = 5


class CourierRemoteError(ValueError):
    """Typed refusal returned by the runtime for a couriered location op."""

    # Typed refusal returned by the runtime for a couriered location op.
    # Subclasses ``ValueError`` (never ``OSError``/``TimeoutError``) so HTTP layers do
    # not misclassify a remote policy refusal as a dead socket or timeout. Carries
    # only the bounded machine ``code`` and an HTTP status hint — never frame bodies.

    def __init__(self, code: str, http_status: int = 422) -> None:
        clean_code = str(code or "location_refused")[:80]
        super().__init__(clean_code)
        self.code = clean_code
        status = (
            int(http_status)
            if isinstance(http_status, int)
            and not isinstance(http_status, bool)
            and 400 <= http_status <= 599
            else 422
        )
        self.http_status = status


def canonical_fields(
    *,
    conn_nonce: str,
    pid: int | str,
    op: str,
    frame: Mapping[str, Any],
) -> list[str]:
    """Exact canonical string tuple signed by both daemon and runtime."""
    # Exact canonical string tuple signed by both daemon and runtime.
    # One helper shared by both sides so the two canonicalizations can never drift.
    # Only the op-relevant field participates: ``nonce`` on ``location_provide`` and
    # ``reason`` on ``location_cancel``; the unused slot canonicalizes to ``""``.
    dev_raw = frame.get("relay_auth_device_id")
    nonce_raw = frame.get("nonce")
    reason_raw = frame.get("reason")
    return [
        COURIER_DOMAIN,
        conn_nonce,
        str(pid),
        op,
        str(frame.get("request_id") or ""),
        str(dev_raw or "") if isinstance(dev_raw, str) else "",
        str(nonce_raw or "") if (op == "location_provide" and isinstance(nonce_raw, str)) else "",
        str(reason_raw or "") if (op == "location_cancel" and isinstance(reason_raw, str)) else "",
    ]


def hmac_proof(
    key: bytes,
    *,
    conn_nonce: str,
    pid: int | str,
    op: str,
    frame: Mapping[str, Any],
) -> str | None:
    """HMAC-SHA256 hex over NUL-joined canonical fields, or ``None`` if malformed."""
    # HMAC-SHA256 hex over NUL-joined canonical fields, or ``None`` if malformed.
    # Rejects any field containing an embedded NUL (so a field cannot be spliced
    # into a neighbour's position) and requires a 32-byte key and non-empty nonce.
    if not isinstance(key, bytes) or len(key) != 32 or not conn_nonce:
        return None
    fields = canonical_fields(conn_nonce=conn_nonce, pid=pid, op=op, frame=frame)
    if any("\x00" in f for f in fields):
        return None
    digest = hmac.new(key, "\x00".join(fields).encode("utf-8"), hashlib.sha256)
    return digest.hexdigest()


def verify_proof(
    key: bytes,
    *,
    conn_nonce: str,
    pid: int | str,
    op: str,
    frame: Mapping[str, Any],
    proof: Any,
) -> bool:
    """Constant-time verification of a caller-supplied ``courier_proof``."""
    # Constant-time verification of a caller-supplied ``courier_proof``.
    if not isinstance(proof, str) or len(proof) != 64 or not conn_nonce:
        return False
    expected = hmac_proof(key, conn_nonce=conn_nonce, pid=pid, op=op, frame=frame)
    if expected is None:
        return False
    return hmac.compare_digest(proof, expected)


# ---------------------------------------------------------------------------
# Bootstrap channel paths and daemon loopback port resolution
# ---------------------------------------------------------------------------


def socket_stem(config_dir: Path | str) -> str:
    resolved = str(Path(config_dir).resolve())
    digest = hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:16]
    return f"lop-lcc-{digest}"


def posix_socket_path(config_dir: Path | str) -> str:
    # 13 + 16 + 5 = 34 chars, far below the 104-byte Darwin / 108-byte Linux sun_path limit.
    return f"/tmp/{socket_stem(config_dir)}.sock"


def posix_lock_path(config_dir: Path | str) -> str:
    return f"/tmp/{socket_stem(config_dir)}.lock"


def windows_pipe_path(config_dir: Path | str) -> str:
    return f"\\\\.\\pipe\\{socket_stem(config_dir)}"


def daemon_loopback_port(config_dir: Path | str | None = None) -> int | None:
    """Resolve daemon loopback HTTP port from LOP config or default."""

    # Resolve daemon loopback HTTP port from LOP config or default.
    # NEVER take the port from a caller frame: a caller-supplied port would let
    # a phishing socket point the runtime at a listener the attacker controls.
    # ``ConfigManager`` persists settings under ``values:`` (nested ``mobile.port``
    # or dotted key ``"mobile.port"``), while legacy/hand-written configs put
    # ``mobile_port`` / ``mobile.port`` at top level; accept both, top-level first.
    def _from_section(sec: Any) -> int | None:
        if not isinstance(sec, Mapping):
            return None
        mob = sec.get("mobile")
        for cand in (
            sec.get("mobile_port"),
            mob.get("port") if isinstance(mob, Mapping) else None,
            sec.get("mobile.port"),
        ):
            if isinstance(cand, int) and not isinstance(cand, bool) and 1 <= cand <= 65535:
                return cand
        return None

    try:
        root = Path(config_dir) if config_dir is not None else _default_config_dir()
        cfg_path = root / "config.yml"
        if cfg_path.is_file():
            # lazy: optional parse, never a bootstrap hard dependency
            from local_operator.yaml_io import yaml_safe_load

            data = yaml_safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            if isinstance(data, Mapping):
                found = _from_section(data)
                if found is None:
                    found = _from_section(data.get("values"))
                if found is not None:
                    return found
    except Exception:  # noqa: BLE001 — unreadable config falls back to default port
        pass
    return DEFAULT_DAEMON_PORT


def _valid_port(port: Any) -> bool:
    return isinstance(port, int) and not isinstance(port, bool) and 1 <= port <= 65535


def _default_config_dir() -> Path:
    from local_operator.paths import config_dir

    return config_dir()


# ---------------------------------------------------------------------------
# Cross-platform loopback TCP listener owner PID
# ---------------------------------------------------------------------------


def parse_proc_net_tcp_inodes(text: str, port: int) -> set[str]:
    """Parse ``/proc/net/tcp`` text for ``LISTEN`` sockets bound to ``port``."""
    # Parse ``/proc/net/tcp`` text for ``LISTEN`` sockets bound to ``port``.
    # Returns the socket inode strings (column 10). Pure helper so unit tests can
    # drive exact ``/proc`` layouts without root privileges.
    if not _valid_port(port):
        return set()
    out: set[str] = set()
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 10:
            continue
        local, state, inode = parts[1], parts[3], parts[9]
        if state != "0A" or ":" not in local:  # 0A == TCP_LISTEN
            continue
        _addr_hex, sep, port_hex = local.partition(":")
        if not sep or len(port_hex) != 4:
            continue
        try:
            local_port = int(port_hex, 16)
        except ValueError:
            continue
        if local_port != port:
            continue
        if inode.isdigit() and inode != "0":
            out.add(inode)
    return out


def _linux_tcp_socket_inodes(port: int) -> set[str]:
    inodes: set[str] = set()
    for candidate in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(candidate, encoding="ascii", errors="replace") as fh:
                inodes |= parse_proc_net_tcp_inodes(fh.read(), port)
        except OSError:
            continue
    return inodes


def _linux_inode_owners(inodes: set[str], proc_root: str = "/proc") -> set[int]:
    """Return PIDs owning ``socket:[<inode>]`` descriptors for ``inodes``."""
    # Return PIDs owning ``socket:[<inode>]`` descriptors for ``inodes``.
    # Per-entry ``OSError`` (vanished fd/process, or another uid's unreadable fd
    # directory) is skipped; caller still requires a single consistent owner PID
    # and returns ``None`` when no process matched or several disagree.
    if not inodes:
        return set()
    targets = {f"socket:[{ino}]" for ino in inodes}
    owners: set[int] = set()
    try:
        entries = os.listdir(proc_root)
    except OSError:
        return set()
    for name in entries:
        if not name.isdigit():
            continue
        pid = int(name)
        fd_dir = os.path.join(proc_root, name, "fd")
        try:
            fds = os.listdir(fd_dir)
        except OSError:
            continue
        for fd_name in fds:
            try:
                link = os.readlink(os.path.join(fd_dir, fd_name))
            except OSError:
                continue
            if link in targets:
                owners.add(pid)
                break
    return owners


def _darwin_tcp_listener_pids(port: int) -> set[int]:
    # Absolute path + fixed clean PATH, shell=False, hard 1.5s timeout so a hung
    # lsof never wedges a runtime background push thread.
    lsof_bin = "/usr/sbin/lsof"
    if not os.path.exists(lsof_bin):
        return set()
    try:
        proc = subprocess.run(
            [lsof_bin, "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-F", "p"],
            shell=False,
            capture_output=True,
            text=True,
            timeout=1.5,
            env={"PATH": "/usr/bin:/bin"},
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return set()
    if proc.returncode != 0:
        return set()
    pids: set[int] = set()
    for line in proc.stdout.splitlines():
        s = line.strip()
        if s.startswith("p") and s[1:].isdigit():
            pid = int(s[1:])
            if pid > 0:
                pids.add(pid)
    return pids


def _parse_windows_tcp_table_buffer(raw: bytes) -> list[tuple[int, int, int]]:
    """Decode ``MIB_TCPTABLE_OWNER_PID`` bytes into ``(state, local_port, pid)`` rows."""
    # Decode ``MIB_TCPTABLE_OWNER_PID`` bytes into ``(state, local_port, pid)`` rows.
    # Pure ``struct`` decoder so unit tests on POSIX exercise the exact byte layout
    # of the Windows API response. ``dwLocalPort`` is stored big-endian in a DWORD.
    if len(raw) < 4:
        return []
    (count,) = struct.unpack_from("<I", raw, 0)
    rows: list[tuple[int, int, int]] = []
    offset = 4
    row_size = 24  # 6 DWORDs: state, localAddr, localPort, remoteAddr, remotePort, pid
    for _ in range(min(count, (len(raw) - offset) // row_size)):
        state, _laddr, lport_raw, _raddr, _rport, pid = struct.unpack_from("<6I", raw, offset)
        local_port = int.from_bytes(struct.pack("<I", lport_raw)[:2], "big")
        rows.append((state, local_port, pid))
        offset += row_size
    return rows


def _windows_tcp_table_rows() -> list[tuple[int, int, int]] | None:
    """Query ``iphlpapi.GetExtendedTcpTable`` via ctypes (Windows only, fail closed)."""
    # Query ``iphlpapi.GetExtendedTcpTable`` via ctypes (Windows only, fail closed).
    if os.name != "nt":
        return None
    try:
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return None
        iphlpapi = windll.iphlpapi
        size = ctypes.c_ulong(0)
        # First call sizes the buffer (ERROR_INSUFFICIENT_BUFFER == 122 expected).
        rc = iphlpapi.GetExtendedTcpTable(
            None,
            ctypes.byref(size),
            False,
            2,  # AF_INET
            _TCP_TABLE_OWNER_PID_LISTEN,
            0,
        )
        if rc != 122 and rc != 0:
            return None
        if size.value == 0 or size.value > 16 * 1024 * 1024:
            return None
        buf = (ctypes.c_ubyte * int(size.value))()
        rc = iphlpapi.GetExtendedTcpTable(
            ctypes.byref(buf),
            ctypes.byref(size),
            False,
            2,
            _TCP_TABLE_OWNER_PID_LISTEN,
            0,
        )
        if rc != 0:
            return None
        return _parse_windows_tcp_table_buffer(bytes(buf[: int(size.value)]))
    except Exception:  # noqa: BLE001 — fail closed on any ctypes/platform failure
        return None


def windows_tcp_listener_owner_pid(
    port: int, table: list[tuple[int, int, int]] | None = None
) -> int | None:
    """Single unique PID owning a LISTEN socket on ``port`` from Windows table."""
    # Single unique PID owning a LISTEN socket on ``port`` from Windows table.
    if not _valid_port(port):
        return None
    rows = _windows_tcp_table_rows() if table is None else table
    if rows is None:
        return None
    pids = {
        int(pid)
        for state, local_port, pid in rows
        if state == _MIB_TCP_STATE_LISTEN and local_port == port and pid > 0
    }
    return next(iter(pids)) if len(pids) == 1 else None


def tcp_listener_owner_pid(port: int) -> int | None:
    """Kernel/OS-verified unique owner PID of the loopback TCP listener on ``port``."""
    # Kernel/OS-verified unique owner PID of the loopback TCP listener on ``port``.
    if not _valid_port(port):
        return None
    if sys.platform.startswith("linux"):
        owners = _linux_inode_owners(_linux_tcp_socket_inodes(port))
        return next(iter(owners)) if len(owners) == 1 else None
    if sys.platform == "darwin":
        owners = _darwin_tcp_listener_pids(port)
        return next(iter(owners)) if len(owners) == 1 else None
    if os.name == "nt":
        return windows_tcp_listener_owner_pid(port)
    return None


# ---------------------------------------------------------------------------
# Windows named-pipe kernel peer PID helpers (mockable on POSIX)
# ---------------------------------------------------------------------------


def _named_pipe_peer_pid(
    handle: int | None, fn_name: str, kernel32: Any | None = None
) -> int | None:
    if handle is None or handle < 0:
        return None
    try:
        if kernel32 is None:
            windll = getattr(ctypes, "windll", None)
            if windll is None:
                return None
            kernel32 = windll.kernel32
        fn = getattr(kernel32, fn_name, None)
        if fn is None:
            return None
        pid_val = ctypes.c_uint32(0)
        ok = fn(ctypes.c_void_p(handle), ctypes.byref(pid_val))
        if not ok or int(pid_val.value) <= 0:
            return None
        return int(pid_val.value)
    except Exception:  # noqa: BLE001 — fail closed, never fall back
        return None


def named_pipe_server_pid(handle: int | None, kernel32: Any | None = None) -> int | None:
    """Client-side kernel PID of a named pipe's server (``GetNamedPipeServerProcessId``)."""
    # Client-side kernel PID of a named pipe's server (``GetNamedPipeServerProcessId``).
    return _named_pipe_peer_pid(handle, "GetNamedPipeServerProcessId", kernel32)


def named_pipe_client_pid(handle: int | None, kernel32: Any | None = None) -> int | None:
    """Server-side kernel PID of a named pipe's client (``GetNamedPipeClientProcessId``)."""
    # Server-side kernel PID of a named pipe's client (``GetNamedPipeClientProcessId``).
    return _named_pipe_peer_pid(handle, "GetNamedPipeClientProcessId", kernel32)


# ---------------------------------------------------------------------------
# Key store (RAM-only on MobileDaemon instance, bounded, generation-keyed)
# ---------------------------------------------------------------------------


def store_courier_key(daemon: Any, pid: int, start_time: int, key: bytes) -> None:
    """Insert one verified key into daemon RAM keyed by ``(pid, start_time)``."""
    # Insert one verified key into daemon RAM keyed by ``(pid, start_time)``.
    # Never touches ``SessionEntry`` fields or ``SessionRecord``. Bounded to
    # ``MAX_COURIER_KEYS`` with insertion-order eviction of the oldest entry.
    keys = getattr(daemon, "_location_courier_keys", None)
    if not isinstance(keys, dict):
        keys = {}
        daemon._location_courier_keys = keys
    entry_key = (int(pid), int(start_time))
    keys.pop(entry_key, None)
    while len(keys) >= MAX_COURIER_KEYS:
        oldest = next(iter(keys), None)
        if oldest is None:
            break
        keys.pop(oldest, None)
    keys[entry_key] = bytes(key)


def lookup_courier_key(daemon: Any, pid: int, start_time: int) -> bytes | None:
    """Fetch the key bound to the exact live process generation, if present."""
    # Fetch the key bound to the exact live process generation, if present.
    keys = getattr(daemon, "_location_courier_keys", None)
    if not isinstance(keys, dict):
        return None
    key = keys.get((int(pid), int(start_time)))
    return key if isinstance(key, bytes) and len(key) == 32 else None


# ---------------------------------------------------------------------------
# Daemon-side bootstrap verification and serving
# ---------------------------------------------------------------------------


def verify_and_store_registration(
    daemon: Any,
    payload: Any,
    *,
    peer_pid: int | None,
    peer_start_time: int | None,
) -> bool:
    """Validate one bootstrap payload against kernel peer PID and live table entry."""
    # Validate one bootstrap payload against kernel peer PID and live table entry.
    # Pure decision + RAM store helper shared by POSIX UDS and Windows named pipe
    # paths, and directly unit-testable without sockets.
    try:
        if not isinstance(peer_pid, int) or peer_pid <= 0 or peer_start_time is None:
            return False
        if not isinstance(payload, dict) or payload.get("type") != "register":
            return False
        pid = payload.get("pid")
        if not isinstance(pid, int) or isinstance(pid, bool) or pid != peer_pid:
            # A bash child sending the runtime's pid fails here: the kernel
            # reported the child's own PID at connect time, before payload.
            return False
        key_hex = payload.get("key_hex")
        if (
            not isinstance(key_hex, str)
            or len(key_hex) != 64
            or any(c not in "0123456789abcdefABCDEF" for c in key_hex)
        ):
            return False
        key = bytes.fromhex(key_hex)
        if len(key) != 32:
            return False
        from local_operator.secrets.peer import process_info

        live = process_info(peer_pid)
        if live is None or int(live.start_time) != int(peer_start_time):
            return False
        claimed_start = payload.get("start_time")
        if claimed_start is not None and (
            not isinstance(claimed_start, int)
            or isinstance(claimed_start, bool)
            or int(claimed_start) != int(live.start_time)
        ):
            return False
        table = getattr(daemon, "table", None)
        entries = getattr(table, "entries", None)
        if not isinstance(entries, dict):
            return False
        entry = entries.get(pid)
        if entry is None or getattr(entry, "ended", True):
            return False
        record = getattr(entry, "record", None)
        if str(getattr(record, "session_id", "")) != str(payload.get("session_id") or ""):
            return False
        store_courier_key(daemon, pid, int(live.start_time), key)
        return True
    except Exception:  # noqa: BLE001 — any parse/lookup anomaly fails closed
        return False


def bind_posix_bootstrap(config_dir: Path | str) -> tuple[socket.socket, int, str, int] | None:
    """Acquire ``flock`` then bind the daemon UDS socket (``0600``), never stealing a live one."""
    # Acquire ``flock`` then bind the daemon UDS socket (``0600``), never stealing a live one.
    # Order is load-bearing: acquire exclusive non-blocking ``flock`` on the sibling
    # ``.lock`` FIRST; only a process holding that lock may unlink a stale socket
    # inode. Returns ``(bound_socket, lock_fd, sock_path, bound_inode)`` or ``None``
    # when another live daemon holds the lock.
    if os.name == "nt":
        return None
    import fcntl

    sock_path = posix_socket_path(config_dir)
    lock_path = posix_lock_path(config_dir)
    lock_fd: int | None = None
    sock: socket.socket | None = None
    try:
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        os.fchmod(lock_fd, 0o600)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(lock_fd)
            return None
        with contextlib.suppress(FileNotFoundError, OSError):
            os.unlink(sock_path)
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.bind(sock_path)
        os.chmod(sock_path, 0o600)
        sock.listen(64)
        sock.setblocking(False)
        st = os.stat(sock_path)
        return sock, lock_fd, sock_path, int(st.st_ino)
    except Exception:  # noqa: BLE001 — bind failure must never crash daemon HTTP
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.close()
        if lock_fd is not None:
            with contextlib.suppress(OSError):
                os.close(lock_fd)
        return None


def cleanup_posix_bootstrap_files(sock_path: str, lock_fd: int | None, bound_inode: int) -> None:
    """Unlink socket (inode-checked) while still holding lock, then release fd."""
    # Unlink socket (inode-checked) while still holding lock, then release fd.
    with contextlib.suppress(OSError):
        if int(os.stat(sock_path).st_ino) == int(bound_inode):
            os.unlink(sock_path)
    if lock_fd is not None:
        with contextlib.suppress(OSError):
            os.close(lock_fd)


# ---------------------------------------------------------------------------
# Windows named-pipe bootstrap server (peer PID via GetNamedPipeClientProcessId)
# ---------------------------------------------------------------------------


def handle_windows_pipe_payload(daemon: Any, payload: Any, client_pid: int | None) -> bool:
    """Verify a Windows named-pipe register payload against kernel client PID."""
    # Verify a Windows named-pipe register payload against kernel client PID.
    # Pure logic seam (unit-tested with mocks on POSIX): refuses when ``client_pid``
    # is missing or ``payload['pid'] != client_pid`` (e.g. a ``cmd`` child claiming
    # the runtime's pid), then delegates generation/session/key checks to
    # ``verify_and_store_registration``.
    from local_operator.secrets.peer import process_info

    if client_pid is None or client_pid <= 0:
        return False
    info = process_info(int(client_pid))
    if info is None:
        return False
    return verify_and_store_registration(
        daemon,
        payload,
        peer_pid=int(client_pid),
        peer_start_time=int(info.start_time),
    )


class WindowsCourierPipeServer:
    """Named-pipe bootstrap server for ``MobileDaemon`` on Windows."""

    # Named-pipe bootstrap server for ``MobileDaemon`` on Windows.
    # Runs blocking Win32 pipe calls on one daemon-owned thread so the asyncio
    # loop never blocks; key custody checks mirror the POSIX UDS path.

    PIPE_ACCESS_DUPLEX = 0x00000003
    PIPE_TYPE_BYTE = 0x00000000
    PIPE_WAIT = 0x00000000
    INVALID_HANDLE_VALUE = -1

    def __init__(self, daemon: Any, pipe_path: str) -> None:
        self.daemon = daemon
        self.pipe_path = pipe_path
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> bool:
        if os.name != "nt" or getattr(ctypes, "windll", None) is None:
            return False
        if self._thread is not None and self._thread.is_alive():
            return True
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._serve_loop, name="lop-courier-pipe", daemon=True
        )
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop.set()
        windll = getattr(ctypes, "windll", None)
        if windll is not None:
            with contextlib.suppress(Exception):
                # Self-connect once to wake a blocking ConnectNamedPipe so the
                # loop observes ``_stop`` and exits promptly.
                h = windll.kernel32.CreateFileW(
                    ctypes.c_wchar_p(self.pipe_path), 0xC0000000, 0, None, 3, 0, None
                )
                if int(h) not in (-1, 0):
                    windll.kernel32.CloseHandle(ctypes.c_void_p(int(h)))
        t = self._thread
        if t is not None:
            t.join(timeout=1.5)
        self._thread = None

    def _serve_loop(self) -> None:
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return
        kernel32 = windll.kernel32
        while not self._stop.is_set():
            raw_h = kernel32.CreateNamedPipeW(
                ctypes.c_wchar_p(self.pipe_path),
                self.PIPE_ACCESS_DUPLEX,
                self.PIPE_TYPE_BYTE | self.PIPE_WAIT,
                16,
                4096,
                4096,
                0,
                None,
            )
            h = int(raw_h)
            if h == self.INVALID_HANDLE_VALUE or h == 0:
                self._stop.wait(0.5)
                continue
            try:
                connected = kernel32.ConnectNamedPipe(ctypes.c_void_p(h), None)
                if not connected and kernel32.GetLastError() != 535:  # ERROR_PIPE_CONNECTED
                    continue
                if self._stop.is_set():
                    continue
                client_pid = named_pipe_client_pid(h, kernel32)
                buf = bytearray()
                tmp = (ctypes.c_ubyte * 1024)()
                while len(buf) <= MAX_BOOTSTRAP_BYTES:
                    nread = ctypes.c_ulong(0)
                    ok_r = kernel32.ReadFile(
                        ctypes.c_void_p(h), tmp, len(tmp), ctypes.byref(nread), None
                    )
                    if not ok_r or int(nread.value) == 0:
                        break
                    buf.extend(bytes(tmp[: int(nread.value)]))
                    if b"\n" in tmp[: int(nread.value)]:
                        break
                ok = False
                if b"\n" in buf or (buf and len(buf) <= MAX_BOOTSTRAP_BYTES):
                    try:
                        payload = json.loads(bytes(buf).split(b"\n", 1)[0].decode("utf-8"))
                        ok = handle_windows_pipe_payload(self.daemon, payload, client_pid)
                    except Exception as exc:  # noqa: BLE001
                        logger.debug("windows courier pipe frame refused (%s)", type(exc).__name__)
                        ok = False
                reply = b'{"ok":true}\n' if ok else b'{"ok":false}\n'
                written = ctypes.c_ulong(0)
                with contextlib.suppress(Exception):
                    kernel32.WriteFile(
                        ctypes.c_void_p(h),
                        reply,
                        len(reply),
                        ctypes.byref(written),
                        None,
                    )
            finally:
                with contextlib.suppress(Exception):
                    kernel32.DisconnectNamedPipe(ctypes.c_void_p(h))
                    kernel32.CloseHandle(ctypes.c_void_p(h))


def _unwrap_raw_socket(writer: asyncio.StreamWriter) -> Any:
    raw = writer.get_extra_info("socket")
    # asyncio.trsock.TransportSocket wraps the real socket in ``_sock``; peer_identity
    # wants a real socket-like object whose getsockopt reads SO_PEERCRED/LOCAL_PEERTOKEN.
    return getattr(raw, "_sock", raw)


async def _write_reply_and_close(writer: asyncio.StreamWriter, ok: bool) -> None:
    with contextlib.suppress(Exception):
        writer.write(b'{"ok":true}\n' if ok else b'{"ok":false}\n')
        await asyncio.wait_for(writer.drain(), timeout=1.0)
    writer.close()
    with contextlib.suppress(Exception):
        await asyncio.wait_for(writer.wait_closed(), timeout=1.0)


async def handle_bootstrap_stream(
    daemon: Any, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
) -> None:
    """Serve one daemon bootstrap connection (POSIX UDS)."""
    # Serve one daemon bootstrap connection (POSIX UDS). Never logs payload/key.
    try:
        if os.name == "nt":
            await _write_reply_and_close(writer, False)
            return
        from local_operator.secrets.peer import peer_identity

        raw = _unwrap_raw_socket(writer)
        try:
            ident = peer_identity(raw)  # kernel PID BEFORE any payload is trusted
        except Exception:  # noqa: BLE001 — unidentifiable peer is always refused
            await _write_reply_and_close(writer, False)
            return
        line = await asyncio.wait_for(reader.readline(), timeout=BOOTSTRAP_READ_TIMEOUT_S)
        if not line or len(line) > MAX_BOOTSTRAP_BYTES or not line.endswith(b"\n"):
            await _write_reply_and_close(writer, False)
            return
        try:
            payload = json.loads(line.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            await _write_reply_and_close(writer, False)
            return
        ok = verify_and_store_registration(
            daemon,
            payload,
            peer_pid=int(ident.pid),
            peer_start_time=int(ident.start_time),
        )
        await _write_reply_and_close(writer, ok)
    except Exception as exc:  # noqa: BLE001 — type name ONLY, never repr/body/key
        logger.debug("location courier bootstrap connection refused (%s)", type(exc).__name__)
        with contextlib.suppress(Exception):
            writer.close()


# ---------------------------------------------------------------------------
# Runtime-side key push (run in a worker thread via asyncio.to_thread)
# ---------------------------------------------------------------------------


def _read_line_bounded(sock: socket.socket, limit: int = MAX_BOOTSTRAP_BYTES) -> bytes:
    buf = bytearray()
    while len(buf) <= limit:
        chunk = sock.recv(min(1024, limit + 1 - len(buf)))
        if not chunk:
            break
        buf.extend(chunk)
        if b"\n" in chunk:
            break
    return bytes(buf).split(b"\n", 1)[0]


def _register_payload_bytes(session_id: str, key: bytes) -> bytes:
    # Shared by POSIX UDS and Windows pipe pushes so both paths sign/send the
    # exact same compact JSON line and never drift on fields or encoding.
    from local_operator.secrets.peer import process_info

    me = process_info(os.getpid())
    payload = {
        "type": "register",
        "pid": os.getpid(),
        "start_time": int(me.start_time) if me is not None else None,
        "session_id": str(session_id),
        "key_hex": key.hex(),
    }
    return (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")


def _reply_ok(raw: bytes) -> bool:
    if not raw:
        return False
    reply = json.loads(raw.split(b"\n", 1)[0].decode("utf-8"))
    return isinstance(reply, dict) and reply.get("ok") is True


def push_key_to_daemon(
    *,
    key: bytes,
    session_id: str,
    config_dir: Path | str,
    daemon_port: int | None = None,
    socket_path: str | None = None,
    timeout: float = PUSH_TIMEOUT_S,
) -> bool:
    """Push ``key`` to the local daemon ONLY after kernel two-sided PID verification."""
    # Push ``key`` to the local daemon ONLY after kernel two-sided PID verification.
    # Client-side, BEFORE writing ``key_hex``: reads ``u_pid`` from
    # ``peer_identity(client_sock)`` on the raw socket and ``t_pid`` from
    # ``tcp_listener_owner_pid(daemon_loopback_port)`` (resolved from LOP mobile
    # config or ``daemon_port`` override — NEVER from caller frame JSON), and
    # requires both non-``None`` and ``u_pid == t_pid`` plus the live process's
    # ``start_time`` matching the kernel peer's generation. If an attacker bound a
    # fake UDS socket, ``u_pid`` is the attacker's pid while ``t_pid`` is the real
    # daemon's pid (the attacker cannot bind the daemon's loopback TCP port), so
    # this returns ``False`` having written ZERO payload bytes.
    # Never logs ``key_hex``, raw socket bodies, or exception ``repr``.
    if not isinstance(key, bytes) or len(key) != 32:
        return False
    if os.name == "nt":
        return _push_key_windows(
            key=key, session_id=session_id, config_dir=config_dir, daemon_port=daemon_port
        )

    from local_operator.secrets.peer import peer_identity, process_info

    port = daemon_port if daemon_port is not None else daemon_loopback_port(config_dir)
    if port is None or not _valid_port(port):
        return False
    path = socket_path or posix_socket_path(config_dir)
    sock: socket.socket | None = None
    try:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        sock.connect(path)
        ident = peer_identity(sock)  # raw socket, before any payload written
        u_pid = int(ident.pid) if ident is not None else None
        t_pid = tcp_listener_owner_pid(port)
        if u_pid is None or t_pid is None or u_pid != t_pid:
            return False
        live = process_info(u_pid)
        if live is None or int(live.start_time) != int(ident.start_time):
            return False
        wire = _register_payload_bytes(session_id, key)
        if len(wire) > MAX_BOOTSTRAP_BYTES:
            return False
        sock.sendall(wire)
        return _reply_ok(_read_line_bounded(sock))
    except Exception:  # noqa: BLE001 — best-effort background push; never raise payload repr
        return False
    finally:
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.close()


def _push_key_windows(
    *,
    key: bytes,
    session_id: str,
    config_dir: Path | str,
    daemon_port: int | None = None,
) -> bool:
    """Windows named-pipe push with ``GetNamedPipeServerProcessId`` + TCP owner check."""
    # Windows named-pipe push with ``GetNamedPipeServerProcessId`` + TCP owner check.
    if os.name != "nt":
        return False
    from local_operator.secrets.peer import process_info

    port = daemon_port if daemon_port is not None else daemon_loopback_port(config_dir)
    if port is None or not _valid_port(port):
        return False
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return False
    handle: int | None = None
    try:
        kernel32 = windll.kernel32
        GENERIC_READ_WRITE = 0xC0000000
        OPEN_EXISTING = 3
        raw_h = kernel32.CreateFileW(
            ctypes.c_wchar_p(windows_pipe_path(config_dir)),
            GENERIC_READ_WRITE,
            0,
            None,
            OPEN_EXISTING,
            0,
            None,
        )
        handle = int(raw_h)
        if handle == -1 or handle == 0:
            return False
        u_pid = named_pipe_server_pid(handle, kernel32)
        t_pid = tcp_listener_owner_pid(port)
        if u_pid is None or t_pid is None or u_pid != t_pid:
            return False
        info = process_info(u_pid)
        if info is None:
            return False
        data = _register_payload_bytes(session_id, key)
        if not data or len(data) > MAX_BOOTSTRAP_BYTES:
            return False
        written = ctypes.c_ulong(0)
        if not kernel32.WriteFile(
            ctypes.c_void_p(handle), data, len(data), ctypes.byref(written), None
        ):
            return False
        buf = (ctypes.c_ubyte * 256)()
        read_n = ctypes.c_ulong(0)
        if not kernel32.ReadFile(ctypes.c_void_p(handle), buf, 256, ctypes.byref(read_n), None):
            return False
        return _reply_ok(bytes(buf[: int(read_n.value)]))
    except Exception:  # noqa: BLE001
        return False
    finally:
        if handle is not None and handle not in (-1, 0):
            with contextlib.suppress(Exception):
                windll.kernel32.CloseHandle(ctypes.c_void_p(handle))
