"""`lop exec --resume` starts a session in its RECORDED directory, not its caller's.

A viewer-less move records its destination and stops, and the tool's own reply says
the next thing to start the session starts it there — naming `lop exec` among the
ways in. Before this, exec built the session at the PROCESS's cwd, so the successor
booted somewhere else and its boot reconcile settled a real move as `superseded`
(QA round 1, Q1). This drives the exec composition root and reads the ``cwd`` it
hands ``create_session``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from local_operator import exec_mode, session_factory
from local_operator.config import ConfigManager
from local_operator.exec_mode import ExecArgs
from local_operator.paths import CONFIG_DIR_ENV
from local_operator.session import cwd_move

SID = "abc123def456"


@pytest.fixture()
def exec_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "config"
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv(CONFIG_DIR_ENV, str(root))
    ConfigManager(root).update_config({"hosting": "test", "model_name": "m"})
    directory = root / "sessions" / SID
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "transcript.jsonl").write_text(
        '{"id": "seed", "ts": 1, "type": "message", "payload": {"kind": "message", '
        '"role": "user", "content": [{"type": "text", "text": "seed"}]}}\n',
        encoding="utf-8",
    )
    return root


def _capture_create_session(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    seen: list[dict[str, Any]] = []

    async def fake_create_session(args: Any, *rest: Any, **kwargs: Any) -> Any:
        seen.append({"args": args, **kwargs})
        return object()

    monkeypatch.setattr(session_factory, "create_session", fake_create_session)
    return seen


@pytest.mark.asyncio
async def test_a_resume_starting_at_the_source_starts_in_the_destination(
    exec_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, destination = tmp_path / "src", tmp_path / "dest"
    source.mkdir()
    destination.mkdir()
    intent = cwd_move.enqueue_self_move(
        exec_root, SID, requested_cwd=str(destination), effective_cwd=str(source), owner_pid=1
    )
    assert cwd_move.accept_handoff(exec_root, SID, intent) is not None
    seen = _capture_create_session(monkeypatch)
    factory = exec_mode._make_default_session_factory(ExecArgs(resume=SID))
    monkeypatch.chdir(source)
    await factory()
    assert seen, "the factory built a session"
    assert seen[0]["cwd"] == str(
        destination.resolve()
    ), "exec honours the recorded move instead of the process cwd"


@pytest.mark.asyncio
async def test_a_resume_with_no_record_starts_at_the_callers_directory(
    exec_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "src"
    source.mkdir()
    seen = _capture_create_session(monkeypatch)
    factory = exec_mode._make_default_session_factory(ExecArgs(resume=SID))
    monkeypatch.chdir(source)
    await factory()
    assert seen[0]["cwd"] == str(source.resolve()), "no record, no redirect"


@pytest.mark.asyncio
async def test_a_fresh_run_is_untouched(
    exec_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "src"
    source.mkdir()
    seen = _capture_create_session(monkeypatch)
    factory = exec_mode._make_default_session_factory(ExecArgs())
    monkeypatch.chdir(source)
    await factory()
    assert seen[0]["cwd"] == str(source.resolve())


@pytest.mark.asyncio
async def test_a_destination_that_vanished_starts_the_run_where_the_session_was(
    exec_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A handoff nobody observed is WITHDRAWN when its destination is gone.

    The run used to be refused ("exec failed: ... can no longer be entered"),
    which also meant no message or wake could start the session. It now starts in
    the old directory and the request goes back to ``queued``, which the runtime
    holds with ``destination_unavailable`` and announces
    (``tests/unit/session/test_cwd_move_watch.py`` pins that half).
    """
    source, destination = tmp_path / "src", tmp_path / "dest"
    source.mkdir()
    destination.mkdir()
    intent = cwd_move.enqueue_self_move(
        exec_root, SID, requested_cwd=str(destination), effective_cwd=str(source), owner_pid=1
    )
    cwd_move.accept_handoff(exec_root, SID, intent)
    destination.rmdir()
    seen = _capture_create_session(monkeypatch)
    factory = exec_mode._make_default_session_factory(ExecArgs(resume=SID))
    monkeypatch.chdir(source)
    await factory()
    assert seen and seen[0]["cwd"] == str(source.resolve()), "built in the old directory"
    kept = cwd_move.read_move_intent(exec_root, SID)
    assert kept is not None and kept.stage == cwd_move.STAGE_QUEUED, "withdrawn, not dropped"
    assert kept.destination_cwd == str(destination.resolve())


def _worker_args(**overrides: Any) -> Any:
    """The parsed namespace ``exec --background`` hands its worker, minimally."""
    import argparse

    fields: dict[str, Any] = {
        "hosting": None,
        "model": None,
        "agent": None,
        "agent_id": None,
        "yolo": False,
        "resume": None,
    }
    fields.update(overrides)
    return argparse.Namespace(**fields)


@pytest.mark.asyncio
async def test_the_background_worker_resume_starts_in_the_destination(
    exec_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """THE ROUTE THE ``sessions`` TOOL'S ``resume`` TAKES (`exec --background --resume`).

    The detached worker has its own composition root, and it never called the
    resolver the foreground one calls: it built the session at the launcher's
    directory, so a session that had handed its move off was reopened in the OLD
    one and that boot settled the move ``superseded`` (2026-12-10, 0.120.0:
    ``pwd`` printed the source four minutes after "the next thing to start it
    starts it in the new directory").
    """
    from local_operator import exec_worker

    source, destination = tmp_path / "src", tmp_path / "dest"
    source.mkdir()
    destination.mkdir()
    intent = cwd_move.enqueue_self_move(
        exec_root, SID, requested_cwd=str(destination), effective_cwd=str(source), owner_pid=1
    )
    assert cwd_move.accept_handoff(exec_root, SID, intent) is not None
    seen = _capture_create_session(monkeypatch)
    monkeypatch.chdir(source)
    await exec_worker._default_session_factory(_worker_args(resume=SID))
    assert seen, "the worker built a session"
    assert seen[0].get("cwd") == str(
        destination.resolve()
    ), "the detached route honours the recorded move like the foreground one"


@pytest.mark.asyncio
async def test_a_fresh_background_run_starts_at_the_launchers_directory(
    exec_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No resume, no record: the worker's directory, stated instead of implied."""
    from local_operator import exec_worker

    source = tmp_path / "src"
    source.mkdir()
    seen = _capture_create_session(monkeypatch)
    monkeypatch.chdir(source)
    await exec_worker._default_session_factory(_worker_args())
    assert seen[0].get("cwd") == str(source.resolve())


async def _exec_host_with_a_queued_move(
    exec_root: Path, source: Path, destination: Path
) -> tuple[Any, Any]:
    """A real exec control surface whose session just asked to move, mid-run.

    The marker is written the way the tool writes it — ``enqueue_self_move`` then
    ``notify_move_queued`` — and the reply is asserted, because the promise in it
    is what the cells below hold the host to.
    """
    from local_operator.exec_session import session_cwd
    from local_operator.session.runtime import server as runtime_server
    from local_operator.session.runtime.exec_control import start_exec_control
    from tests.unit.session.runtime.test_exec_control import FakeSession

    session = FakeSession()
    session.session_id = SID
    setattr(session, "_cwd", str(source))
    # A turn is running: the request is asked for mid-turn, so the watcher finds
    # the host busy and the idle point it is waiting for is the run's own end.
    session.is_streaming = True
    control = await start_exec_control(session, cwd=session_cwd(session), supervised=False)
    intent = cwd_move.enqueue_self_move(
        exec_root,
        SID,
        requested_cwd=str(destination),
        effective_cwd=str(source),
        owner_pid=os.getpid(),
    )
    told = runtime_server.notify_move_queued(SID, exec_root)
    assert told == runtime_server.CWD_MOVE_HANDOFF, "the tool answers 'handing off'"
    return control, intent


@pytest.mark.asyncio
async def test_an_exec_host_that_stops_with_its_move_queued_hands_it_off(
    exec_root: Path, tmp_path: Path
) -> None:
    """THE ASKER'S HALF OF THE 2026-12-10 INCIDENT: the run's end is its idle point.

    A `lop exec` host never goes idle while it is alive, so the request its agent
    made was still ``queued`` when the process left — under an answer that said
    the next start would be in the destination. The teardown publishes it.
    """
    source, destination = tmp_path / "src", tmp_path / "dest"
    source.mkdir()
    destination.mkdir()
    control, intent = await _exec_host_with_a_queued_move(exec_root, source, destination)
    still = cwd_move.read_move_intent(exec_root, SID)
    assert still is not None and still.stage == cwd_move.STAGE_QUEUED, "busy: not consumed yet"
    await control.aclose()
    handed = cwd_move.read_move_intent(exec_root, SID)
    assert handed is not None and handed.stage == cwd_move.STAGE_HANDOFF, handed
    assert handed.request_id == intent.request_id
    # ...so the next start of ANY kind is told the destination: the worker route
    # naming the old directory, and a message or wake naming nothing.
    assert cwd_move.spawn_cwd_for_session(exec_root, SID, str(source)) == str(destination.resolve())
    assert cwd_move.spawn_cwd_for_session(exec_root, SID, "") == str(destination.resolve())


@pytest.mark.asyncio
async def test_an_exec_host_leaves_the_request_to_a_viewer_that_follows(
    exec_root: Path, tmp_path: Path
) -> None:
    """AN ATTACHED SESSION'S MOVE IS UNTOUCHED.

    A viewer that declared ``cwd_adoption`` moves the session through the
    ``retiring`` frame of the runtime it engages next; publishing a handoff under
    it would start that runtime in a directory the viewer was never told about.
    """
    source, destination = tmp_path / "src", tmp_path / "dest"
    source.mkdir()
    destination.mkdir()
    control, _intent = await _exec_host_with_a_queued_move(exec_root, source, destination)
    setattr(control.runtime, "cwd_move_viewer_follows", lambda: True)
    await control.aclose()
    kept = cwd_move.read_move_intent(exec_root, SID)
    assert kept is not None and kept.stage == cwd_move.STAGE_QUEUED


@pytest.mark.asyncio
async def test_an_exec_host_does_not_hand_off_toward_a_directory_that_is_gone(
    exec_root: Path, tmp_path: Path
) -> None:
    """Left ``queued`` and UNMARKED, so the runtime that boots next announces it.

    The hold's announcement is keyed off the marker's reason; recording it in a
    teardown, where nobody can be told, would silence the one that can.
    """
    source, destination = tmp_path / "src", tmp_path / "dest"
    source.mkdir()
    destination.mkdir()
    control, _intent = await _exec_host_with_a_queued_move(exec_root, source, destination)
    destination.rmdir()
    await control.aclose()
    kept = cwd_move.read_move_intent(exec_root, SID)
    assert kept is not None and kept.stage == cwd_move.STAGE_QUEUED
    assert kept.blocked_reason == ""


@pytest.mark.asyncio
async def test_the_exec_runtime_publishes_the_destination_and_that_boot_commits(
    exec_root: Path, tmp_path: Path
) -> None:
    """BOTH REAL STEPS IN ONE PROCESS: the record exec publishes, then the reconcile.

    The round-1 cell stopped one step short: it proved the SESSION was built at the
    destination, not that the RECORD says so. ``run_session`` passed ``os.getcwd()``
    to ``start_exec_control``, which becomes the published record's cwd, and the
    only writer of ``committed`` reconciles against the RECORD — so a correct start
    published the caller's directory, the move was settled ``superseded``, and the
    next start went back to the source (agent review round 2, MAJOR; QA round 2).

    No patched ``create_session`` here: a real ``start_exec_control`` publishes a
    real record, its runtime's own boot reconcile settles the marker, and a SECOND
    start is checked to stay in the destination.
    """
    from local_operator.exec_session import session_cwd
    from local_operator.session import cwd_move
    from local_operator.session.runtime import registry
    from local_operator.session.runtime.exec_control import start_exec_control
    from tests.unit.session.runtime.test_exec_control import FakeSession

    source, destination = tmp_path / "src", tmp_path / "dest"
    source.mkdir()
    destination.mkdir()
    intent = cwd_move.enqueue_self_move(
        exec_root, SID, requested_cwd=str(destination), effective_cwd=str(source), owner_pid=1
    )
    cwd_move.accept_handoff(exec_root, SID, intent)

    session = FakeSession()
    session.session_id = SID
    # What `create_session(cwd=...)` sets on a real Session; the double predates
    # the field, so it is attached rather than declared.
    setattr(session, "_cwd", str(destination))
    control = await start_exec_control(session, cwd=session_cwd(session), supervised=False)
    try:
        records = [r for r, _ in registry.scan(exec_root) if r.pid == os.getpid()]
        assert records, "the exec runtime published a record"
        assert records[0].cwd == str(destination.resolve()), "the record names the destination"
        _wait_for_stage(cwd_move, exec_root, cwd_move.STAGE_COMMITTED)
        # AND THE STATUS NO LONGER CLAIMS A CANCELLATION: it is the committed
        # sentence, not "the move was cancelled; this session stays in <src>".
        rendered = cwd_move_stage_sentence(cwd_move, exec_root)
        assert "cancelled" not in rendered, rendered
    finally:
        await control.aclose()

    # A SECOND START STAYS IN THE DESTINATION.
    again = FakeSession()
    again.session_id = SID
    setattr(again, "_cwd", cwd_move.spawn_cwd_for_session(exec_root, SID, str(source)))
    second = await start_exec_control(again, cwd=session_cwd(again), supervised=False)
    try:
        records = [r for r, _ in registry.scan(exec_root) if r.pid == os.getpid()]
        assert records and records[0].cwd == str(destination.resolve())
        final = cwd_move.read_move_intent(exec_root, SID)
        assert final is not None and final.stage == cwd_move.STAGE_COMMITTED
    finally:
        await second.aclose()


def _wait_for_stage(cwd_move_module: Any, root: Path, stage: str, *, ticks: int = 100) -> None:
    import time

    for _ in range(ticks):
        stored = cwd_move_module.read_move_intent(root, SID)
        if stored is not None and stored.stage == stage:
            return
        time.sleep(0.05)
    stored = cwd_move_module.read_move_intent(root, SID)
    raise AssertionError(f"stage never reached {stage}: {stored}")


def cwd_move_stage_sentence(cwd_move_module: Any, root: Path) -> str:
    from local_operator.tools.builtin import _sessions_move_state_sentence

    stored = cwd_move_module.read_move_intent(root, SID)
    assert stored is not None
    return _sessions_move_state_sentence(
        {
            "move_stage": stored.stage,
            "move_destination": stored.destination_cwd,
            "move_source": stored.source_cwd,
        }
    )
