"""Which record the relay acts on when a killed runtime's is still on disk.

WHY THIS FILE EXISTS. A runtime that dies without cleaning up leaves its discovery
record behind until some reader sweeps it, and ``registry.scan`` returns it once
more, as ``stale``, on the scan that does. ``RelayServer._session_record`` took the
first record naming the session, so its answer could be the dead pid while a successor
was running.

These cells call the owner's side directly. Over a link the authoriser scans the same
directory first and normally sweeps the dead record, which hides the defect.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from local_operator.network import relay
from local_operator.session.runtime import registry
from local_operator.session.runtime.types import HEARTBEAT_TIMEOUT_S, SessionRecord
from local_operator.wakes import store as wake_store

SESSION = "9f3ac1e0b7d2"


@pytest.fixture()
def dead_pid() -> int:
    child = subprocess.Popen([sys.executable, "-c", ""])
    child.wait(timeout=30)
    return child.pid


def _publish(root: Path, pid: int, name: str, *, age_s: float = 0.0) -> None:
    """One record under a chosen file name: ``scan`` answers in file-name order."""
    record = SessionRecord(
        pid=pid,
        kind="daemon",
        session_id=SESSION,
        conversation_name="synthetic",
        cwd=str(root),
        model_label="test/mock",
        control_port=1,
        control_key="k" * 32,
        started=True,
    )
    path = registry.publish(record, root)
    if age_s:
        record.heartbeat_at = time.time() - age_s
        registry._staged_write(path, record.to_json(), prefix=".synthetic.")
    path.rename(path.with_name(name))


def _server(root: Path) -> relay.RelayServer:
    return relay.RelayServer(
        root=root, settings=relay.NetworkSettings(port=0, listen_address="127.0.0.1")
    )


@pytest.mark.parametrize("dead_name", ["0.json", "z.json"], ids=["dead-first", "dead-last"])
def test_the_running_owner_is_found_beside_a_dead_one(
    tmp_path: Path, dead_pid: int, dead_name: str
) -> None:
    _publish(tmp_path, dead_pid, dead_name)
    _publish(tmp_path, os.getpid(), "5.json")
    found = _server(tmp_path)._session_record(SESSION)
    assert found is not None and found.pid == os.getpid()


def test_a_dead_record_alone_is_not_a_running_session(tmp_path: Path, dead_pid: int) -> None:
    _publish(tmp_path, dead_pid, "5.json")
    assert _server(tmp_path)._session_record(SESSION) is None


@pytest.mark.parametrize("quiet_name", ["0.json", "z.json"], ids=["quiet-first", "quiet-last"])
def test_a_reporting_owner_is_preferred_and_a_quiet_one_still_counts(
    tmp_path: Path, quiet_name: str
) -> None:
    """``wedged`` means the process exists and is silent: a stop must still find it."""
    quiet = os.getppid()
    _publish(tmp_path, quiet, quiet_name, age_s=HEARTBEAT_TIMEOUT_S * 2)
    server = _server(tmp_path)
    found = server._session_record(SESSION)
    assert found is not None and found.pid == quiet
    _publish(tmp_path, os.getpid(), "5.json")
    found = server._session_record(SESSION)
    assert found is not None and found.pid == os.getpid()


def test_a_peer_stop_does_not_call_a_running_session_gone(tmp_path: Path, dead_pid: int) -> None:
    """What a wrong answer costs: "already gone", and a running session's wakes stopped."""
    _publish(tmp_path, dead_pid, "0.json")
    _publish(tmp_path, os.getpid(), "5.json")
    wake: dict[str, Any] = {
        "id": "w1",
        "message": "synthetic",
        "next_due_at": int(time.time() * 1000) + 3_600_000,
    }
    wake_store.write_entry(tmp_path, SESSION, cwd=str(tmp_path), schedules=[wake])

    # Idle-only, so nothing here can be signalled; port 1 refuses the dial.
    answer = _server(tmp_path)._op_session_stop_idle(
        None, {"session_id": SESSION}  # type: ignore[arg-type]
    )

    assert (answer["outcome"], answer["pid"]) == ("refused", os.getpid()), answer
    entry = wake_store.read_entry(tmp_path, SESSION)
    assert entry is not None and not entry.get("stopped_at")


@pytest.mark.parametrize("dead_name", ["0.json", "z.json"], ids=["dead-first", "dead-last"])
def test_a_dial_reaches_the_running_runtime_beside_a_dead_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dead_pid: int, dead_name: str
) -> None:
    """A real ``RuntimeServer`` over a real socket, dialled as a peer's request is."""
    from local_operator.session.runtime.server import RuntimeServer
    from tests.unit.network.test_session_plane import _Handle

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    runtime = RuntimeServer(_Handle(SESSION), kind="tui")
    runtime.start()
    try:
        deadline = time.monotonic() + 20
        while not any(state == "live" for _record, state in registry.scan(tmp_path)):
            assert time.monotonic() < deadline, "the runtime never published its record"
            time.sleep(0.02)
        _publish(tmp_path, dead_pid, dead_name)
        # Raises ``OwnerUnreachable`` when the dead record is the one dialled. The
        # welcome's own identity check has passed by the time this returns.
        dial = _server(tmp_path)._dial_owned(SESSION, capabilities=("prompt",))
        try:
            assert dial.session_id == SESSION
        finally:
            dial.close()
    finally:
        runtime.close()
