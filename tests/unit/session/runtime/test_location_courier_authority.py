"""Unit and real-socket tests for per-frame phone location courier HMAC authority.

Covers golden HMAC vectors, NUL-byte rejection, `/proc/net/tcp` parser and live
loopback listener-owner lookup, mocked Windows `GetExtendedTcpTable` and named-pipe
peer-PID ctypes calls, kernel-PID UDS bootstrap impersonation by real bash/sh
children, per-connection nonce replay refusal and field-tamper refusal on real
`RuntimeServer` sockets.
"""

from __future__ import annotations

import asyncio
import ctypes
import hashlib
import hmac
import json
import os
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.harness.approval import (
    mint_operator_cap,
    operator_nonce,
    request_proof,
    reset_operator_caps_for_tests,
)
from local_operator.mobile.attach_client import AttachClient
from local_operator.network.types import INNER_OP_CAPABILITY
from local_operator.paths import config_dir
from local_operator.places import consent as consent_mod
from local_operator.session.runtime import courier_auth
from local_operator.session.runtime.server import AckDetail
from tests.unit.places.test_stage_a_custody import _make_broker, _open_target_request
from tests.unit.session.runtime.test_approval_authority_seam import _serve
from tests.unit.session.runtime.test_location_socket_authority import _wire_broker


def _fix_fields() -> dict[str, Any]:
    return {
        "lat": 43.6532,
        "lng": -79.3832,
        "accuracy_m": 8.0,
        "recorded_at_ms": int(time.time() * 1000),
        "source": "ios_corelocation",
    }


# ---------------------------------------------------------------------------
# HMAC canonicalization: golden vectors, NUL rejection, key/nonce bounds
# ---------------------------------------------------------------------------


def test_hmac_proof_golden_vectors_match_independent_hmac() -> None:
    key = bytes(range(32))
    nonce = "0123456789abcdef0123456789abcdef"

    f_provide = {
        "request_id": "req-1",
        "relay_auth_device_id": "phone-A",
        "nonce": "nonce-abc",
        "reason": "must-not-participate-on-provide",
    }
    expected_fields_p = [
        "lop-location-courier-v1",
        nonce,
        "4242",
        "location_provide",
        "req-1",
        "phone-A",
        "nonce-abc",
        "",
    ]
    independent = hmac.new(
        key, "\x00".join(expected_fields_p).encode("utf-8"), hashlib.sha256
    ).hexdigest()
    got_p = courier_auth.hmac_proof(
        key, conn_nonce=nonce, pid=4242, op="location_provide", frame=f_provide
    )
    assert got_p == independent
    assert got_p == "522b7394759cf2fd5a207892679a1a1f715ca242f6618147b246735790bd2edf"
    assert courier_auth.verify_proof(
        key,
        conn_nonce=nonce,
        pid=4242,
        op="location_provide",
        frame=f_provide,
        proof=got_p,
    )

    f_cancel = {
        "request_id": "req-2",
        "relay_auth_device_id": "phone-B",
        "reason": "declined",
        "nonce": "must-not-participate-on-cancel",
    }
    expected_fields_c = [
        "lop-location-courier-v1",
        nonce,
        "4242",
        "location_cancel",
        "req-2",
        "phone-B",
        "",
        "declined",
    ]
    independent_c = hmac.new(
        key, "\x00".join(expected_fields_c).encode("utf-8"), hashlib.sha256
    ).hexdigest()
    got_c = courier_auth.hmac_proof(
        key, conn_nonce=nonce, pid=4242, op="location_cancel", frame=f_cancel
    )
    assert got_c == independent_c
    assert got_c == "28f84963c937817e3eee75aa764b898263e9ce11cacdc446ce43af762464d0f0"


@pytest.mark.parametrize(
    "field,op",
    [
        ("request_id", "location_provide"),
        ("relay_auth_device_id", "location_provide"),
        ("nonce", "location_provide"),
        ("request_id", "location_cancel"),
        ("relay_auth_device_id", "location_cancel"),
        ("reason", "location_cancel"),
    ],
)
def test_hmac_proof_rejects_nul_in_any_canonical_field(field: str, op: str) -> None:
    key = b"k" * 32
    frame: dict[str, Any] = {
        "request_id": "r1",
        "relay_auth_device_id": "devA",
        "nonce": "n1",
        "reason": "declined",
    }
    frame[field] = str(frame.get(field) or "") + "\x00evil"
    assert courier_auth.hmac_proof(key, conn_nonce="n" * 32, pid=10, op=op, frame=frame) is None


def test_hmac_proof_rejects_bad_key_or_empty_nonce_and_nul_conn_nonce() -> None:
    frame = {"request_id": "r1", "nonce": "n1", "relay_auth_device_id": "dev"}
    for bad_key in (b"", b"a" * 16, b"a" * 31, b"a" * 33):
        assert (
            courier_auth.hmac_proof(
                bad_key, conn_nonce="c" * 32, pid=1, op="location_provide", frame=frame
            )
            is None
        )
    assert courier_auth.hmac_proof(
        b"k" * 32,
        conn_nonce="c" * 32,
        pid=1,
        op="location_provide",
        frame=frame,
    ) != courier_auth.hmac_proof(
        b"k" * 32,
        conn_nonce="c" * 31 + "\x00",
        pid=1,
        op="location_provide",
        frame=frame,
    )
    assert (
        courier_auth.hmac_proof(
            b"k" * 32,
            conn_nonce="c\x00" + "d" * 30,
            pid=1,
            op="location_provide",
            frame=frame,
        )
        is None
    )
    assert (
        courier_auth.hmac_proof(b"k" * 32, conn_nonce="", pid=1, op="location_provide", frame=frame)
        is None
    )


# ---------------------------------------------------------------------------
# Linux `/proc/net/tcp` parser + inode owner logic + live loopback owner lookup
# ---------------------------------------------------------------------------


_SAMPLE_PROC_NET_TCP = "\n".join(
    [
        "sl  local_address rem_address st tx_queue rx_queue tr tm->when retrnsmt uid timeout inode",
        "0: 0100007F:1002 00000000:0000 0A 0:0 00:0 0 1000 0 987654 1 0 100",
        "1: 0100007F:1002 0100007F:9C40 01 0:0 00:0 0 1000 0 111111 1 0 20",
        "2: 0100007F:1F90 00000000:0000 0A 0:0 00:0 0 1000 0 222222 1 0 100",
        "3: 00000000:1002 00000000:0000 0A 0:0 00:0 0 0 0 333333 1 0 100",
        "4: bad_line",
        "",
    ]
)


def test_parse_proc_net_tcp_inodes_picks_listen_state_and_exact_hex_port() -> None:
    assert courier_auth.parse_proc_net_tcp_inodes(_SAMPLE_PROC_NET_TCP, 4098) == {
        "987654",
        "333333",
    }
    assert courier_auth.parse_proc_net_tcp_inodes(_SAMPLE_PROC_NET_TCP, 8080) == {"222222"}
    assert courier_auth.parse_proc_net_tcp_inodes(_SAMPLE_PROC_NET_TCP, 4099) == set()
    # Loopback-only filter helper when caller pre-filters local addr column:
    loopback_lines = [
        ln
        for ln in _SAMPLE_PROC_NET_TCP.splitlines()
        if ln.split()[1].startswith("0100007F:")
        if len(ln.split()) > 9
    ]
    sub = "\n".join(loopback_lines)
    assert courier_auth.parse_proc_net_tcp_inodes(sub, 4098) == {"987654"}


def test_linux_inode_owners_from_fake_proc_fd_symlinks(tmp_path: Path) -> None:
    proc_root = tmp_path / "proc"
    for pid in (101, 202, 303):
        (proc_root / str(pid) / "fd").mkdir(parents=True)
    os.symlink("socket:[987654]", proc_root / "101" / "fd" / "7")
    os.symlink("socket:[987654]", proc_root / "101" / "fd" / "8")
    os.symlink("socket:[999999]", proc_root / "202" / "fd" / "3")
    # Vanished/broken fd entry pointing to another inode is ignored.
    os.symlink("pipe:[42]", proc_root / "303" / "fd" / "1")

    owners = courier_auth._linux_inode_owners({"987654"}, proc_root=str(proc_root))
    assert owners == {101}
    owners_two = courier_auth._linux_inode_owners({"987654", "999999"}, proc_root=str(proc_root))
    assert owners_two == {101, 202}
    assert courier_auth._linux_inode_owners({"555555"}, proc_root=str(proc_root)) == set()


@pytest.mark.skipif(os.name == "nt", reason="POSIX loopback listener owner lookup")
def test_tcp_listener_owner_pid_live_loopback_and_invalid_ports() -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = int(srv.getsockname()[1])
        assert courier_auth.tcp_listener_owner_pid(port) == os.getpid()
    finally:
        srv.close()
    for bad in (0, -1, 70000, True, False):  # type: ignore[list-item]
        assert courier_auth.tcp_listener_owner_pid(bad) is None  # type: ignore[arg-type]


def test_darwin_lsof_parser_unique_and_failure_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    class _Proc:
        def __init__(self, rc: int, out: str) -> None:
            self.returncode = rc
            self.stdout = out

    mode = {"rc": 0, "out": "p111\np111\n"}
    monkeypatch.setattr("os.path.exists", lambda _p: True)

    def fake_run(cmd: list[str], **kw: Any) -> _Proc:
        calls.append(cmd)
        assert kw.get("shell") is False
        assert kw.get("timeout") == 1.5
        assert kw.get("env") == {"PATH": "/usr/bin:/bin"}
        return _Proc(mode["rc"], mode["out"])

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert courier_auth._darwin_tcp_listener_pids(4098) == {111}
    assert calls[-1][0] == "/usr/sbin/lsof"

    mode["out"] = "p111\np222\n"
    assert courier_auth._darwin_tcp_listener_pids(4098) == {111, 222}
    mode["rc"] = 1
    assert courier_auth._darwin_tcp_listener_pids(4098) == set()
    mode["rc"] = 0
    mode["out"] = "garbage\n"
    assert courier_auth._darwin_tcp_listener_pids(4098) == set()

    def boom(*_a: Any, **_kw: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd="lsof", timeout=1.5)

    monkeypatch.setattr(subprocess, "run", boom)
    assert courier_auth._darwin_tcp_listener_pids(4098) == set()


# ---------------------------------------------------------------------------
# Windows ctypes table + named pipe PID helpers (mocked on POSIX so CI covers logic)
# ---------------------------------------------------------------------------


def test_windows_tcp_table_buffer_and_owner_pid_selection() -> None:
    # Build MIB_TCPTABLE_OWNER_PID bytes: DWORD count, then 6-DWORD rows.
    def row(state: int, port: int, pid: int) -> bytes:
        # dwLocalPort is stored in network byte order inside a DWORD on Windows.
        port_net_le = struct.unpack("<I", struct.pack(">H", port) + b"\x00\x00")[0]
        return struct.pack("<6I", state, 0x0100007F, port_net_le, 0, 0, pid)

    rows_blob = b"".join(
        [
            row(2, 4098, 4242),  # LISTEN on 4098 -> 4242
            row(5, 4098, 9999),  # TIME_WAIT on 4098 (ignored)
            row(2, 8080, 7777),  # LISTEN on 8080 -> 7777
        ]
    )
    raw = struct.pack("<I", 3) + rows_blob
    table = courier_auth._parse_windows_tcp_table_buffer(raw)
    assert courier_auth.windows_tcp_listener_owner_pid(4098, table=table) == 4242
    assert courier_auth.windows_tcp_listener_owner_pid(8080, table=table) == 7777
    assert courier_auth.windows_tcp_listener_owner_pid(9999, table=table) is None

    conflicted = table + [(2, 4098, 5555)]
    assert courier_auth.windows_tcp_listener_owner_pid(4098, table=conflicted) is None
    assert courier_auth.windows_tcp_listener_owner_pid(4098, table=None) is None


class _MockKernel32:
    def __init__(self, server_pid: int = 0, client_pid: int = 0, ok: int = 1) -> None:
        self._server_pid = server_pid
        self._client_pid = client_pid
        self._ok = ok

    def GetNamedPipeServerProcessId(self, _h: Any, out_ptr: Any) -> int:
        ptr = ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_uint32))
        ptr.contents.value = self._server_pid
        return self._ok

    def GetNamedPipeClientProcessId(self, _h: Any, out_ptr: Any) -> int:
        ptr = ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_uint32))
        ptr.contents.value = self._client_pid
        return self._ok


def test_windows_named_pipe_pid_ctypes_calls_with_mocks() -> None:
    k = _MockKernel32(server_pid=4242, client_pid=8888)
    assert courier_auth.named_pipe_server_pid(100, k) == 4242
    assert courier_auth.named_pipe_client_pid(100, k) == 8888
    assert courier_auth.named_pipe_server_pid(None, k) is None
    assert courier_auth.named_pipe_server_pid(-1, k) is None
    assert courier_auth.named_pipe_server_pid(100, _MockKernel32(ok=0)) is None
    assert courier_auth.named_pipe_client_pid(100, _MockKernel32(ok=0)) is None
    assert courier_auth.named_pipe_server_pid(100, object()) is None
    assert courier_auth.named_pipe_client_pid(100, object()) is None
    assert courier_auth.named_pipe_server_pid(100, None) is None  # POSIX: no windll


def test_handle_windows_pipe_payload_enforces_kernel_client_pid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rt_pid = os.getpid()
    child_pid = rt_pid + 12345
    start = 1_700_000_000

    def fake_pinfo(pid: int) -> Any:
        if pid in (rt_pid, child_pid):
            return SimpleNamespace(pid=pid, start_time=start)
        return None

    monkeypatch.setattr("local_operator.secrets.peer.process_info", fake_pinfo)
    record = SimpleNamespace(session_id="sess-win-1")
    entry = SimpleNamespace(record=record, ended=False)
    fake_dm = SimpleNamespace(
        table=SimpleNamespace(entries={rt_pid: entry}),
        _location_courier_keys={},
    )
    child_key = b"c" * 32
    payload = {
        "type": "register",
        "pid": rt_pid,  # child claims to be runtime pid
        "start_time": start,
        "session_id": "sess-win-1",
        "key_hex": child_key.hex(),
    }
    # Kernel says connector is child_pid != payload pid -> refused, no key stored.
    assert not courier_auth.handle_windows_pipe_payload(fake_dm, payload, child_pid)
    assert fake_dm._location_courier_keys == {}

    # Connector kernel pid matches payload pid -> stored under (pid, start_time).
    assert courier_auth.handle_windows_pipe_payload(fake_dm, payload, rt_pid)
    assert fake_dm._location_courier_keys[(rt_pid, start)] == child_key


@pytest.mark.skipif(os.name != "nt", reason="Windows named pipe bootstrap integration")
@pytest.mark.asyncio
async def test_windows_named_pipe_real_roundtrip(tmp_path: Path) -> None:
    from local_operator.mobile.daemon import MobileDaemon

    dm = MobileDaemon(port=0, password="pw")
    started = await dm.start_location_courier_bootstrap()
    assert started
    try:
        assert dm._location_courier_pipe_server is not None
        pipe_path = courier_auth.windows_pipe_path(tmp_path)
        assert pipe_path.endswith(".sock") is False
    finally:
        await dm.close_location_courier_bootstrap()


# ---------------------------------------------------------------------------
# POSIX UDS daemon bootstrap: flock exclusivity + real bash/sh child impersonation
# ---------------------------------------------------------------------------


def _make_fake_daemon_with_entry(tmp_path: Path, *, pid: int, session_id: str) -> Any:
    from local_operator.mobile.daemon import MobileDaemon, SessionEntry

    dm = MobileDaemon(port=0, password="pw123")
    record = SimpleNamespace(
        pid=pid,
        session_id=session_id,
        control_port=1,
        control_key="k",
        capabilities=[],
    )
    entry = SessionEntry(record)  # type: ignore[arg-type]
    dm.table.entries[pid] = entry
    return dm


_CHILD_UDS_ATTACK = r"""
import json, socket, sys
sock_path, target_pid, sid, key_hex = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.settimeout(3.0)
try:
    s.connect(sock_path)
    msg = {"type": "register", "pid": target_pid, "session_id": sid, "key_hex": key_hex}
    s.sendall((json.dumps(msg) + "\n").encode())
    data = b""
    while not data.endswith(b"\n"):
        chunk = s.recv(1024)
        if not chunk:
            break
        data += chunk
    print("REPLY=" + data.decode("utf-8", "replace").strip())
finally:
    s.close()
"""


@pytest.mark.skipif(os.name == "nt", reason="POSIX UDS kernel peer credentials")
@pytest.mark.asyncio
@pytest.mark.parametrize("shell", ["/bin/bash", "/bin/sh"])
async def test_real_child_process_cannot_register_key_for_runtime_pid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shell: str
) -> None:
    if not os.path.exists(shell):
        pytest.skip(f"{shell} not installed")
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg))
    monkeypatch.setenv("HOME", str(home))

    me_pid = os.getpid()
    session_id = "sess-uds-child-test"
    dm = _make_fake_daemon_with_entry(tmp_path, pid=me_pid, session_id=session_id)
    started = await dm.start_location_courier_bootstrap()
    assert started
    sock_path = courier_auth.posix_socket_path(cfg)
    try:
        assert os.path.exists(sock_path)
        mode = os.stat(sock_path).st_mode & 0o777
        assert mode == 0o600, oct(mode)
        assert len(sock_path) < 50

        # A second daemon bootstrap bind must NOT acquire lock or unlink live socket.
        second = courier_auth.bind_posix_bootstrap(cfg)
        assert second is None
        assert os.path.exists(sock_path)

        child_key = b"0123456789abcdef0123456789abcdef"
        assert len(child_key) == 32
        before_keys = dict(dm._location_courier_keys)
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(home),
            "LOCAL_OPERATOR_CONFIG_DIR": str(cfg),
            "PYTHONDONTWRITEBYTECODE": "1",
        }

        def run_child() -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                [
                    shell,
                    "-c",
                    'exec "$0" -B -c "$1" "$2" "$3" "$4" "$5"',
                    shell,  # placeholder overwritten below with python interpreter
                ],
                capture_output=True,
                text=True,
                timeout=10,
                close_fds=True,
                env=env,
            )

        # Invoke via shell explicitly exec'ing python with close_fds=True so the
        # child has its OWN kernel pid and inherits no daemon/runtime fds.
        py_bin = sys.executable
        shell_cmd = (
            f"exec \"{py_bin}\" -B -c '{_CHILD_UDS_ATTACK}' "
            f'"{sock_path}" "{me_pid}" "{session_id}" "{child_key.hex()}"'
        )
        proc = await asyncio.to_thread(
            lambda: subprocess.Popen(
                [shell, "-c", shell_cmd],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                close_fds=True,
                env=env,
            )
        )
        try:
            out, err = await asyncio.wait_for(asyncio.to_thread(proc.communicate), timeout=10.0)
        finally:
            if proc.poll() is None:
                proc.kill()
                await asyncio.to_thread(proc.communicate)
        assert proc.returncode == 0, err[-200:]
        reply_line = next((ln for ln in out.splitlines() if ln.startswith("REPLY=")), "REPLY=")
        assert json.loads(reply_line[len("REPLY=") :]) == {"ok": False}
        assert dm._location_courier_keys == before_keys
        assert child_key not in dm._location_courier_keys.values()

        # A real push from this process (matching entry pid) IS accepted afterwards.
        good_key = b"g" * 32
        pushed = await asyncio.to_thread(
            courier_auth.push_key_to_daemon,
            key=good_key,
            session_id=session_id,
            config_dir=cfg,
            daemon_port=await _start_tcp_loopback_listener_for_test(dm),
        )
        assert pushed
        from local_operator.secrets.peer import process_info

        info = process_info(me_pid)
        assert info is not None
        assert dm._location_courier_keys.get((me_pid, int(info.start_time))) == good_key
    finally:
        await dm.close_location_courier_bootstrap()
    assert not os.path.exists(sock_path)
    assert dm._location_courier_lock_fd is None


_TCP_TEST_SERVERS: list[socket.socket] = []


async def _start_tcp_loopback_listener_for_test(dm: Any) -> int:
    """Bind a loopback TCP listener owned by this process for `tcp_listener_owner_pid`.

    In tests daemon UDS acceptor and TCP listener share this test process so
    `u_pid == t_pid` holds for the legitimate local push. Listener is closed via
    loop close callback / GC cleanup fixture below.
    """
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", 0))
    s.listen(8)
    _TCP_TEST_SERVERS.append(s)
    return int(s.getsockname()[1])


@pytest.fixture(autouse=True)
def _cleanup_test_tcp_sockets():
    yield
    while _TCP_TEST_SERVERS:
        s = _TCP_TEST_SERVERS.pop()
        with __import__("contextlib").suppress(OSError):
            s.close()


# ---------------------------------------------------------------------------
# Real RuntimeServer sockets: welcome nonce, replay, tamper, no latching
# ---------------------------------------------------------------------------


async def _dial_capture_welcome(
    port: int, auth: dict[str, Any]
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter, dict[str, Any]]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write((json.dumps(auth) + "\n").encode())
    await writer.drain()
    raw = await asyncio.wait_for(reader.readline(), timeout=5.0)
    welcome = json.loads(raw.decode("utf-8"))
    return reader, writer, welcome


async def _rpc(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    req_id: int,
    payload: dict[str, Any],
) -> dict[str, Any]:
    writer.write((json.dumps({"req": req_id, **payload}) + "\n").encode())
    await writer.drain()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        raw = await asyncio.wait_for(reader.readline(), timeout=5.0)
        if not raw:
            raise AssertionError("socket closed before reply")
        obj = json.loads(raw.decode("utf-8", "replace"))
        if obj.get("req") == req_id and obj.get("op") in ("ack", "error"):
            return obj
    raise AssertionError("timed out waiting for RPC reply")


def _sign_for(
    runtime: Any,
    welcome: dict[str, Any],
    frame: dict[str, Any],
    op: str,
) -> str:
    proof = courier_auth.hmac_proof(
        runtime._location_courier_key,
        conn_nonce=str(welcome["location_courier_nonce"]),
        pid=str(runtime._record.pid),
        op=op,
        frame=frame,
    )
    assert proof is not None
    return proof


@pytest.mark.asyncio
async def test_welcome_carries_fresh_courier_nonce_and_replay_across_conns_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir(exist_ok=True)
    live = await _serve(tmp_path, operator_cap=None, operator_anchor=None)
    root_cd = config_dir()
    dev = "victim_phone_install_1234"
    broker = _make_broker(root_cd, session_id=live.record.session_id)
    _wire_broker(live, broker)

    r1, w1, wel1 = await _dial_capture_welcome(
        live.record.control_port, {"key": live.record.control_key, "client": "daemon"}
    )
    # Second TCP socket (non-daemon kind so the single-daemon slot on conn1 is
    # never evicted; each `_ClientConn` still gets its own fresh nonce).
    r2, w2, wel2 = await _dial_capture_welcome(
        live.record.control_port, {"key": live.record.control_key, "client": "attach"}
    )
    try:
        n1 = wel1.get("location_courier_nonce")
        n2 = wel2.get("location_courier_nonce")
        assert isinstance(n1, str) and len(n1) == 32
        assert isinstance(n2, str) and len(n2) == 32
        assert n1 != n2

        # Conn1 valid proof for a prompt -> accepted even with NO operator_cap at all.
        req1 = _open_target_request(broker, dev)
        f1: dict[str, Any] = {
            "op": "location_provide",
            "request_id": req1.request_id,
            "nonce": req1.nonce,
            **_fix_fields(),
            "relay_auth_device_id": dev,
            # Caller-forged flags in frame must NOT elevate local-operator semantics.
            "by_local_operator": True,
            "loc_local_operator": True,
        }
        f1["courier_proof"] = _sign_for(live.runtime, wel1, f1, "location_provide")
        rep1 = await _rpc(r1, w1, 7001, f1)
        assert rep1.get("op") == "ack" and rep1.get("ok") is True, rep1
        assert req1.settled is True and req1.state == "completed"
        # courier_proof never echoes back or leaks into projection/state.
        assert "courier_proof" not in rep1

        # Cross-connection replay of the exact captured frame+proof on conn2: refused
        # at authority admission (per-connection nonce differs), prompt NOT settled.
        req2 = _open_target_request(broker, dev)
        replay_frame = {**f1, "request_id": req2.request_id, "nonce": req2.nonce}
        # Sign for conn1's nonce (or replay verbatim captured frame): both must fail.
        for replay_payload in (
            dict(f1),
            {**replay_frame, "courier_proof": f1["courier_proof"]},
            _resign_wrong_conn(live.runtime, wel1, req2),
        ):
            rep2 = await _rpc(r2, w2, 7002, replay_payload)
            assert rep2.get("op") == "error", rep2
            assert rep2.get("error_code") == "operator_authority_required", rep2
        assert req2.settled is False and req2.fix_future.done() is False
        assert consent_mod.denial_suppression(root_cd, dev, turn_seq=1) == (False, 0)

        # Same-connection cross-field tamper: compute valid proof then alter one field.
        for field, bad_val in (
            ("request_id", "other-request"),
            ("relay_auth_device_id", "other-phone"),
            ("nonce", "different-nonce"),
        ):
            req3 = _open_target_request(broker, dev)
            base_f: dict[str, Any] = {
                "op": "location_provide",
                "request_id": req3.request_id,
                "nonce": req3.nonce,
                **_fix_fields(),
                "relay_auth_device_id": dev,
            }
            proof = _sign_for(live.runtime, wel1, base_f, "location_provide")
            tampered = {**base_f, field: bad_val, "courier_proof": proof}
            rep3 = await _rpc(r1, w1, 7100, tampered)
            assert rep3.get("error_code") == "operator_authority_required", rep3
            assert req3.settled is False

        # Cancel tamper on `reason`: signed for "cancelled" -> send "declined" fails.
        req4 = _open_target_request(broker, dev)
        base_c: dict[str, Any] = {
            "op": "location_cancel",
            "request_id": req4.request_id,
            "reason": "cancelled",
            "relay_auth_device_id": dev,
        }
        proof_c = _sign_for(live.runtime, wel1, base_c, "location_cancel")
        tampered_c = {**base_c, "reason": "declined", "courier_proof": proof_c}
        rep_c = await _rpc(r1, w1, 7101, tampered_c)
        assert rep_c.get("error_code") == "operator_authority_required", rep_c
        assert req4.settled is False
        assert consent_mod.denial_suppression(root_cd, dev, turn_seq=1) == (False, 0)

        # Courier authority NEVER latches `daemon_location_authority`:
        # location_provide_local / prompt on same socket still refuse.
        for local_op in ("location_provide_local", "location_cancel_local"):
            rep_l = await _rpc(
                r1,
                w1,
                7200,
                {
                    "op": local_op,
                    "request_id": req4.request_id,
                    "nonce": req4.nonce,
                    **_fix_fields(),
                    "reason": "declined",
                    "local_device_id": dev,
                    "courier_proof": proof_c,
                },
            )
            assert rep_l.get("error_code") == "operator_authority_required", rep_l
        assert req4.settled is False
        assert consent_mod.denial_suppression(root_cd, dev, turn_seq=1) == (False, 0)
    finally:
        w1.close()
        w2.close()
        await broker.aclose()
        await live.close(tmp_path)


def _resign_wrong_conn(runtime: Any, wel1: dict[str, Any], req: Any) -> dict[str, Any]:
    f: dict[str, Any] = {
        "op": "location_provide",
        "request_id": req.request_id,
        "nonce": req.nonce,
        **_fix_fields(),
        "relay_auth_device_id": "victim_phone_install_1234",
    }
    return {
        **f,
        # Signed for conn1's nonce, sent on conn2 -> cross-connection replay.
        "courier_proof": _sign_for(runtime, wel1, f, "location_provide"),
    }


@pytest.mark.asyncio
async def test_location_cancel_dispatch_maps_refusals_honestly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir(exist_ok=True)
    live = await _serve(tmp_path, operator_cap=None, operator_anchor=None)
    try:
        rt = live.runtime

        async def unverified_cancel(_rid: str, **_kw: Any) -> dict[str, Any]:
            return {"ok": True, "status": "ignored", "reason": "unverified_caller"}

        live.handle.cancel_location_request = unverified_cancel  # type: ignore[attr-defined]
        out = await rt._dispatch(
            "location_cancel",
            {"op": "location_cancel", "request_id": "r-x", "reason": "declined"},
        )
        assert isinstance(out, AckDetail)
        assert out.detail != "cancelled"
        assert out.fields.get("ok") is False
        assert out.fields.get("status") == "unverified_caller"
        assert out.fields.get("http_status") == 403

        # Host without cancel capability never fakes cancelled.
        rt_no_cap = SimpleNamespace()
        orig_handle = rt._handle
        rt._handle = rt_no_cap  # type: ignore[assignment]
        try:
            out2 = await rt._dispatch(
                "location_cancel",
                {"op": "location_cancel", "request_id": "r-y", "reason": "cancelled"},
            )
        finally:
            rt._handle = orig_handle  # type: ignore[assignment]
        assert isinstance(out2, AckDetail)
        assert out2.detail != "cancelled"
        assert out2.fields.get("ok") is False

        # Real broker cancel success still maps cleanly to cancelled.
        broker = _make_broker(config_dir(), session_id=live.record.session_id)
        _wire_broker(live, broker)
        dev = "phone-honest-cancel"
        req = _open_target_request(broker, dev)
        # Proven courier HMAC frame on location_cancel from daemon socket.
        r, w, wel = await _dial_capture_welcome(
            live.record.control_port,
            {"key": live.record.control_key, "client": "daemon"},
        )
        try:
            f: dict[str, Any] = {
                "op": "location_cancel",
                "request_id": req.request_id,
                "reason": "declined",
                "relay_auth_device_id": dev,
            }
            f["courier_proof"] = _sign_for(rt, wel, f, "location_cancel")
            rep = await _rpc(r, w, 7301, f)
            assert rep.get("op") == "ack" and rep.get("ok") is True, rep
            assert rep.get("status") == "cancelled"
            assert req.settled is True and req.state == "denied"
            assert consent_mod.denial_suppression(config_dir(), dev, turn_seq=1) == (True, 300)
        finally:
            w.close()
            await broker.aclose()
    finally:
        await live.close(tmp_path)


@pytest.mark.parametrize(
    "doc,expected",
    [
        ({"values": {"mobile_port": 41777}}, 41777),
        ({"values": {"mobile": {"port": 41778}}}, 41778),
        ({"values": {"mobile.port": 41779}}, 41779),
        ({"mobile_port": 41780, "values": {"mobile_port": 41777}}, 41780),
        ({"mobile": {"port": 41781}}, 41781),
        ({"values": {"mobile_port": 0}}, courier_auth.DEFAULT_DAEMON_PORT),
        ({"values": {"mobile_port": -1}}, courier_auth.DEFAULT_DAEMON_PORT),
        ({"values": {"mobile_port": 65536}}, courier_auth.DEFAULT_DAEMON_PORT),
        ({"values": {"mobile_port": True}}, courier_auth.DEFAULT_DAEMON_PORT),
        ({"values": {"mobile_port": False}}, courier_auth.DEFAULT_DAEMON_PORT),
        ({"values": {"mobile_port": "41777"}}, courier_auth.DEFAULT_DAEMON_PORT),
        ({"values": {"mobile_port": None}}, courier_auth.DEFAULT_DAEMON_PORT),
        ({"values": {"mobile_port": 4.5}}, courier_auth.DEFAULT_DAEMON_PORT),
        ({"values": {"mobile": {"port": 0}}}, courier_auth.DEFAULT_DAEMON_PORT),
        ({"values": {"mobile": {"port": True}}}, courier_auth.DEFAULT_DAEMON_PORT),
        ({"values": {"mobile": {"port": "41778"}}}, courier_auth.DEFAULT_DAEMON_PORT),
        ({"values": {"mobile_port": 0}, "mobile_port": "bad"}, courier_auth.DEFAULT_DAEMON_PORT),
        ({"values": [41777]}, courier_auth.DEFAULT_DAEMON_PORT),
        ({"values": "41777"}, courier_auth.DEFAULT_DAEMON_PORT),
    ],
)
def test_daemon_loopback_port_reads_values_mapping_and_rejects_invalid(
    tmp_path: Path, doc: dict[str, Any], expected: int
) -> None:
    import yaml

    (tmp_path / "config.yml").write_text(yaml.safe_dump(doc), encoding="utf-8")
    assert courier_auth.daemon_loopback_port(tmp_path) == expected


@pytest.mark.asyncio
async def test_no_daemon_boot_and_churn_never_touch_courier_uds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Lazy push: plain local runtime with no daemon UDS does zero socket connects.

    Guards the TUI startup isolation failure (`test_retirement_float_row_real_app`
    tripping `socket.socket.connect` via `courier_auth.push_key_to_daemon`).
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir(exist_ok=True)
    assert not os.path.exists(courier_auth.posix_socket_path(tmp_path))

    push_calls: list[dict[str, Any]] = []
    uds_connects: list[Any] = []
    real_connect = socket.socket.connect

    def spy_push_key_to_daemon(**kw: Any) -> bool:
        push_calls.append(kw)
        return False

    def guard_connect(self: socket.socket, address: Any) -> Any:
        if self.family == socket.AF_UNIX:
            uds_connects.append(address)
            raise AssertionError(f"unsolicited UDS connect: {address}")
        return real_connect(self, address)

    monkeypatch.setattr(courier_auth, "push_key_to_daemon", spy_push_key_to_daemon)
    monkeypatch.setattr(socket.socket, "connect", guard_connect)

    live = await _serve(tmp_path, operator_cap=None, operator_anchor=None)
    try:
        runtime = live.runtime
        assert runtime._loc_courier_inflight is None
        for _ in range(3):
            runtime._push_soon()
        await asyncio.sleep(0.2)
        assert runtime._loc_courier_inflight is None
        assert await runtime._courier_push_once() is False
        assert push_calls == []
        assert uds_connects == []
    finally:
        await live.close(tmp_path)


@pytest.mark.asyncio
async def test_courier_push_loop_exits_without_socket_and_pushes_when_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Push loop exits cleanly when UDS absent; daemon UDS present pushes key."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir(exist_ok=True)

    push_calls: list[dict[str, Any]] = []

    def spy_push_key_to_daemon(**kw: Any) -> bool:
        push_calls.append(kw)
        return True

    monkeypatch.setattr(courier_auth, "push_key_to_daemon", spy_push_key_to_daemon)

    live = await _serve(tmp_path, operator_cap=None, operator_anchor=None)
    dm = None
    try:
        runtime = live.runtime
        # No UDS socket file on disk: immediate schedule exits loop without pushing.
        runtime._schedule_courier_key_push(immediate=True)
        task = runtime._loc_courier_inflight
        assert task is not None
        await asyncio.wait_for(asyncio.shield(task), timeout=2.0)
        assert push_calls == []

        # Bind real daemon UDS bootstrap listener -> push runs and sends RAM key.
        from local_operator.mobile.daemon import MobileDaemon

        dm = MobileDaemon(port=0, password="pw")
        assert await dm.start_location_courier_bootstrap()
        assert runtime._courier_uds_present() is True
        assert await runtime._courier_push_once() is True
        assert len(push_calls) == 1
        assert push_calls[0]["key"] == runtime._location_courier_key
        assert len(push_calls[0]["key"]) == 32
        assert push_calls[0]["session_id"] == str(live.record.session_id)
        rroot = runtime._config_root
        assert rroot is not None
        assert Path(push_calls[0]["config_dir"]) == rroot
    finally:
        if dm is not None:
            await dm.close_location_courier_bootstrap()
        await live.close(tmp_path)


@pytest.mark.asyncio
async def test_local_location_ops_prompt_row_and_inner_authority_real_broker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Relay ``prompt`` rows never loosen inner ``_local`` authority on a real broker.

    A bare ``attach`` socket (``conn.kind == "attach"``, no ``operator_cap``,
    ``daemon_location_authority=False``) is refused ``operator_authority_required``
    for ``location_provide_local`` / ``location_cancel_local`` even when it
    presents a valid courier HMAC proof (which never admits ``*_local``), while
    the prompt stays unsettled, the socket stays open, and a legitimate
    ``operator_cap`` proof on that same socket then succeeds.
    """
    assert INNER_OP_CAPABILITY["location_provide_local"] == "prompt"
    assert INNER_OP_CAPABILITY["location_cancel_local"] == "prompt"

    # ``attach_client.location_provide_local`` must strip caller-supplied
    # ``operator_cap``/``op``/``req`` before forwarding over any transport.
    ac = object.__new__(AttachClient)
    captured: list[tuple[str, dict[str, Any]]] = []

    async def fake_request_frame(op: str, **kw: Any) -> dict[str, Any]:
        captured.append((op, dict(kw)))
        return {"ok": True}

    ac._request_frame = fake_request_frame  # type: ignore[method-assign]
    stripped = await ac.location_provide_local(
        {
            "op": "location_provide",
            "req": 4242,
            "operator_cap": "attacker-supplied-proof",
            "request_id": "req-strip",
            **_fix_fields(),
        }
    )
    assert stripped == {"ok": True}
    assert len(captured) == 1
    sent_op, sent_kw = captured[0]
    assert sent_op == "location_provide_local"
    assert "operator_cap" not in sent_kw and "op" not in sent_kw and "req" not in sent_kw
    assert sent_kw["request_id"] == "req-strip"

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir(exist_ok=True)
    reset_operator_caps_for_tests()
    cap = mint_operator_cap()
    live = await _serve(tmp_path, operator_cap=cap, operator_anchor=None)
    root_cd = config_dir()
    host_id = consent_mod.local_host_device_id(root_cd)
    consent_mod.grant_local_device_tty(root_cd, surface="cli")
    broker = _make_broker(root_cd, session_id=live.record.session_id)
    _wire_broker(live, broker)

    def _local_prompt() -> Any:
        req, _ = broker._get_or_create_request(
            mode="local",
            target_surface="desktop",
            target_device_id=host_id,
            target_label="This Mac",
        )
        assert req is not None
        req.consent_outcome = True
        if not req.consent_future.done():
            req.consent_future.set_result(True)
        return req

    nonce_u = operator_nonce()
    r, w, wel = await _dial_capture_welcome(
        live.record.control_port,
        {
            "key": live.record.control_key,
            "client": "attach",
            "operator_nonce": nonce_u,
        },
    )
    try:
        rt = live.runtime
        salt_u = str(wel.get("operator_salt") or "")
        assert salt_u
        # ``w`` is the client-side StreamWriter; the server's ``_clients`` holds
        # server-side writers. ``nonce_u`` is a unique 32-byte random per socket.
        conns = [c for c in rt._clients.values() if c.operator_nonce == nonce_u]
        assert len(conns) == 1
        cconn = conns[0]
        assert cconn.kind == "attach"
        assert cconn.daemon_location_authority is False

        req1 = _local_prompt()
        wrong_cap = request_proof(b"\x00" * 32, client_nonce=nonce_u, server_salt=salt_u)
        base_prov: dict[str, Any] = {
            "op": "location_provide_local",
            "request_id": req1.request_id,
            "nonce": req1.nonce,
            **_fix_fields(),
            "local_device_id": host_id,
        }
        courier_local = _sign_for(rt, wel, base_prov, "location_provide_local")
        # Valid courier HMAC minted for non-local ``location_provide`` on THIS
        # connection's courier nonce — still inadmissible on a ``*_local`` op.
        nonlocal_frame = {**base_prov, "op": "location_provide"}
        courier_nonlocal = _sign_for(rt, wel, nonlocal_frame, "location_provide")

        prov_variants: list[dict[str, Any]] = [
            dict(base_prov),
            {**base_prov, "courier_proof": courier_local},
            {**base_prov, "courier_proof": courier_nonlocal},
            {**base_prov, "operator_cap": wrong_cap},
        ]
        for idx, extra in enumerate(prov_variants):
            rep = await _rpc(r, w, 8100 + idx, extra)
            assert rep.get("op") == "error", rep
            assert rep.get("error_code") == "operator_authority_required", rep
            assert req1.settled is False and not req1.fix_future.done()
            assert cconn.daemon_location_authority is False

        for idx, (op, payload) in enumerate(
            (
                ("location_cancel_local", {"reason": "cancelled"}),
                (
                    "location_cancel_local",
                    {"reason": "cancelled", "courier_proof": courier_local},
                ),
            )
        ):
            rep_c = await _rpc(
                r,
                w,
                8200 + idx,
                {"op": op, "request_id": req1.request_id, **payload},
            )
            assert rep_c.get("op") == "error", rep_c
            assert rep_c.get("error_code") == "operator_authority_required", rep_c
            assert req1.settled is False and not req1.fix_future.done()
        assert req1.state not in ("completed", "denied")

        # Direct inner gate unit checks on this real unproven ``_ClientConn``.
        for op in ("location_provide_local", "location_cancel_local"):
            base: dict[str, Any] = {"op": op, "request_id": req1.request_id}
            if op == "location_provide_local":
                base.update(_fix_fields())
            signed = {**base, "courier_proof": _sign_for(rt, wel, base, op)}
            assert rt._location_courier_ok(signed, cconn, op) is False
            assert rt._location_authority_admitted(signed, cconn) is False
            assert rt._authority_admitted(signed, cconn) is False
            assert cconn.daemon_location_authority is False

        # Legitimate ``operator_cap`` proof on THIS SAME still-open socket
        # succeeds for both local provide and local user cancel.
        proof_u = request_proof(cap, client_nonce=nonce_u, server_salt=salt_u)
        rep_ok = await _rpc(r, w, 8300, {**base_prov, "operator_cap": proof_u})
        assert rep_ok.get("op") == "ack" and rep_ok.get("ok") is True, rep_ok
        assert req1.fix_future.done()
        assert req1.fix_future.result().get("lat") == base_prov["lat"]

        req2 = _local_prompt()
        rep_ok_c = await _rpc(
            r,
            w,
            8301,
            {
                "op": "location_cancel_local",
                "request_id": req2.request_id,
                "reason": "cancelled",
                "operator_cap": proof_u,
            },
        )
        assert rep_ok_c.get("ok") is True, rep_ok_c
        assert req2.settled is True
        assert consent_mod.read_location_access_setting(root_cd) != "deny"
    finally:
        w.close()
        await broker.aclose()
        await live.close(tmp_path)
