"""Real OS boundaries on Windows and POSIX, plus portable Windows failure paths."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock, call

import pytest

from local_operator.network import approvals, enrollment, relay
from local_operator.network.types import MeshRefusal
from local_operator.operator import trust
from local_operator.session.runtime import control, registry
from local_operator.session.runtime.types import SessionRecord
from local_operator.wakes import lock as wake_lock


@pytest.fixture
def record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SessionRecord:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    return SessionRecord(
        pid=os.getpid(),
        kind="tui",
        session_id="fixture00001",
        conversation_name="fixture",
        cwd=str(tmp_path),
        model_label="test/mock",
        control_port=0,
        control_key="synthetic",
    )


@pytest.mark.asyncio
async def test_refresh_all_contacts_current_account_record(record: SessionRecord) -> None:
    """Keep discovery, the native owner check and the actual control dial in the path."""
    frames = []

    async def answer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            frames.append(json.loads(await reader.readline()))
            frames.append(json.loads(await reader.readline()))
            writer.write(b'{"op":"ack","req":1,"detail":"kept: busy"}\n')
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    async with await asyncio.start_server(answer, "127.0.0.1", 0) as server:
        record.control_port = server.sockets[0].getsockname()[1]
        path = registry.publish(record)
        if os.name == "nt":
            # Elevated runners can create Administrators-owned files. Prove we
            # refuse that shared owner, then exercise the ordinary user-owned
            # case with an independently identified SID on this fixture only.
            identity = subprocess.check_output(["whoami", "/user", "/fo", "csv", "/nh"])
            sid = identity.rsplit(b",", 1)[1].strip().strip(b'"').decode("ascii")
            assert control._windows_user_sid() == sid
            security = trust._windows_security(path)
            assert security is not None
            if security.owner != sid:
                assert not control._same_uid(record)
                subprocess.run(["icacls", path, "/setowner", f"*{sid}"], check=True)
        outcomes = await control.refresh_all()
    assert [(o.session_id, o.method) for o in outcomes] == [(record.session_id, "busy")]
    assert frames == [{"key": record.control_key}, {"op": control.REFRESH_OP, "req": 1}]


@pytest.mark.asyncio
async def test_windows_refresh_refuses_wrong_or_unreadable_owner_and_stale_record(
    record: SessionRecord, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = registry.publish(record)
    # Keep the observed record fixed while the file changes after discovery.
    monkeypatch.setattr(control, "_rotation_targets", lambda root, own_pid: [record])
    monkeypatch.setattr(control, "os", SimpleNamespace(name="nt"))  # no getuid
    exchange = AsyncMock(return_value={"op": "ack", "detail": "kept: busy"})
    monkeypatch.setattr(control, "_exchange", exchange)
    user = Mock(return_value="S-1-5-21-123")
    monkeypatch.setattr(control, "_windows_user_sid", user)
    owner = Mock(return_value=trust.WindowsSecurity(user.return_value, ()))
    monkeypatch.setattr(trust, "_windows_security", owner)
    assert (await control.refresh_all())[0].method == "busy"
    assert isinstance(owner.call_args.args[0], int)  # same descriptor as the identity read
    exchange.reset_mock()

    async def refused() -> None:
        assert (await control.refresh_all())[0].method == "unreachable"
        exchange.assert_not_called()

    user.return_value = "S-1-5-21-456"
    await refused()
    user.return_value = None
    await refused()
    user.side_effect = OSError("token unavailable")
    await refused()
    user.side_effect = None
    user.return_value = "S-1-5-21-123"
    owner.return_value = None
    await refused()
    owner.return_value = trust.WindowsSecurity(user.return_value, ())
    partial = json.dumps({"pid": record.pid, "session_id": record.session_id})
    for data in ("[", "[]", "null", "{}", partial):
        path.write_text(data)
        await refused()
    for change in (
        {"pid": record.pid + 1},
        {"session_id": "replacement"},
        {"pid": str(record.pid)},
    ):
        path.write_text(json.dumps({**record.to_json(), **change}))
        await refused()
    path.unlink()
    await refused()


def test_foreign_posix_uid_is_still_refused(
    record: SessionRecord, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = registry.publish(record)
    other = path.stat().st_uid + 1
    fake_os = SimpleNamespace(name="posix", fstat=os.fstat, getuid=lambda: other)
    monkeypatch.setattr(control, "os", fake_os)
    assert not control._same_uid(record)


# A *different process* probes non-blockingly at two known points, not after
# sleeping and guessing when its parent acquired or released a lock.
_PROBE = """
import errno, os, sys
for path in sys.argv[1:]:
    fd = os.open(path, os.O_RDWR)
    try:
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
            raise
        print('held')
    else:
        print('free')
    finally:
        os.close(fd)
"""


def test_approval_locks_exclude_another_process_until_exception_cleanup(tmp_path: Path) -> None:
    aid = "apn_0000000000001"
    paths = [
        approvals.lock_path("ap_fixture", tmp_path),
        approvals.lock_path(aid, tmp_path),
        *(
            approvals.index_path(tmp_path, enrollment_only=ns).with_name(".index.jsonl.lock")
            for ns in (False, True)
        ),
    ]

    def probe() -> list[str]:
        return subprocess.run(
            [sys.executable, "-c", _PROBE, *paths], check=True, capture_output=True, text=True
        ).stdout.splitlines()

    with (
        pytest.raises(RuntimeError, match="aborted"),
        approvals._record_lock("ap_fixture", tmp_path),
        approvals._record_lock(aid, tmp_path),
        approvals._index_flock(tmp_path),
        approvals._index_flock(tmp_path, enrollment_only=True),
    ):
        assert probe() == ["held"] * len(paths)
        raise RuntimeError("aborted")
    assert probe() == ["free"] * len(paths)


def test_windows_approval_contention_retries_but_io_failure_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    nt = SimpleNamespace(**{**vars(os), "name": "nt"})
    monkeypatch.setattr(approvals, "os", nt)
    monkeypatch.setattr(wake_lock, "os", nt)
    monkeypatch.setattr(errno, "EDEADLOCK", errno.EDEADLK, raising=False)
    locking = Mock(side_effect=[PermissionError(errno.EACCES, "busy"), None, None])
    crt = SimpleNamespace(locking=locking, LK_NBLCK=2, LK_UNLCK=0)
    monkeypatch.setitem(sys.modules, "msvcrt", crt)
    with approvals._index_flock(tmp_path) as fd:
        assert locking.call_args_list == [call(fd, 2, 1), call(fd, 2, 1)]
    assert locking.call_args == call(fd, 0, 1)
    locking.reset_mock()
    locking.side_effect = OSError(errno.EIO, "lock error")
    with pytest.raises(OSError, match="lock error"), approvals._record_lock("ap_fixture", tmp_path):
        pytest.fail("entered an unlocked mutation")
    assert locking.call_count == 1  # no unlock on a failed acquire
    with pytest.raises(OSError):
        os.fstat(locking.call_args.args[0])


@pytest.mark.parametrize("restricted", [False, True])
def test_approval_writes_and_pruning_preserve_namespace(tmp_path: Path, restricted: bool) -> None:
    what: dict[str, Any] = {"install": True}
    if restricted:
        what.update(
            connect=True,
            unattended=False,
            grant=[],
            network_id="n_fixture",
            role="drive",
            provisioning="network_only",
            anchor=dict(key_id="fixture", spki_fp="fixture", statement_digest="fixture"),
        )
    request: dict[str, Any] = dict(
        kind=enrollment.KIND if restricted else approvals.KIND_DEVICE_ONBOARD,
        request_id="req_fixture",
        requested_by=dict(surface="cli", session_id="fixture", device_id="d_fixture"),
        device=dict(
            device_id="",
            name="fixture",
            fingerprint="",
            host="fixture.test",
            user="fixture",
            transport="ssh",
            host_key_fp="SHA256:fixture",
        ),
        what=what,
        credential_ref={"kind": "ssh", "ref": "fixture-ssh-reference"},
        root=tmp_path,
    )
    aid = approvals.create_request(**request)["approval_id"]
    assert approvals.create_request(**request)["approval_id"] == aid
    approvals.deny(aid, root=tmp_path)
    assert approvals.load_record(aid, root=tmp_path)["state"] == "denied"
    assert approvals.lock_path(aid, tmp_path).is_file()
    later = time.time() + approvals.TERMINAL_PRUNE_AGE_S + 1
    assert approvals.sweep(root=tmp_path, now=later)["pruned"] == 1
    assert not approvals.lock_path(aid, tmp_path).exists()
    rows = approvals.read_index(tmp_path, enrollment_only=restricted)
    assert [row["request_id"] for row in rows] == ["req_fixture"]
    assert not approvals.read_index(tmp_path, enrollment_only=not restricted)
    with pytest.raises(MeshRefusal) as refused:
        approvals.create_request(**request)
    assert refused.value.code == "approval_request_conflict"


def test_relay_peer_and_control_ports_are_exclusive() -> None:
    # The bind methods do not require an identity or a running relay.
    server = object.__new__(relay.RelayServer)
    server.settings = relay.NetworkSettings(listen_address="127.0.0.1", port=0)
    for bind, attr in ((server.bind, "_listener"), (server.bind_control, "_control")):
        address = bind()
        listener = getattr(server, attr)
        assert listener is not None
        with listener, socket.socket() as second:
            assert address == listener.getsockname()
            reuse = listener.getsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR)
            assert bool(reuse) == (os.name != "nt")
            second.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            with pytest.raises(OSError):
                second.bind(address)
                second.listen()


def test_windows_exclusive_bind_failure_does_not_fall_back(monkeypatch: pytest.MonkeyPatch) -> None:
    listener = Mock()
    listener.setsockopt.side_effect = OSError("exclusive bind refused")
    monkeypatch.setattr(relay, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(socket, "SO_EXCLUSIVEADDRUSE", -5, raising=False)
    monkeypatch.setattr(socket, "socket", Mock(return_value=listener))
    with pytest.raises(OSError, match="exclusive bind refused"):
        relay._tcp_listener(("127.0.0.1", 0), 8)
    listener.setsockopt.assert_called_once_with(socket.SOL_SOCKET, -5, 1)
    listener.bind.assert_not_called()
    listener.close.assert_called_once_with()
