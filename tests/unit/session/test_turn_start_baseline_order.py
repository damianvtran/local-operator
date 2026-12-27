"""The owner's durable admission lands BEFORE the turn-start verification scan.

Measured 2026-12-27 12:07 (first live-voice Option+Space command, host load
41-78 on 14 cores): the desktop's admission ACK — which is resolved at the
durable user-row append — arrived 4.8 s after the prompt was dispatched. The
row append runs inside ``_run_turn`` and is preceded by
``_run_turn_pipeline``'s setup; the completion-verification turn-start
baseline used to be awaited THERE, ahead of the append: two
``asyncio.to_thread`` hops (a 150 ms-bounded workspace stat walk measured at
190.7 ms against a home cwd, plus the passive-discovery exclusivity scan at
19.6 ms over ~3,200 session dirs). Only the completion-verification ledger
reads those fields, and only after the first provider request, so they are
armed in the pipeline and captured in ``_run_turn`` right after the admitted
future is resolved.

Round 5 (same host, warm): the capture was STILL awaited before the turn's
first provider request (174-1119 ms in the local split bench against a home
cwd). It now runs as a task beside that request and every reader joins
through ``_join_turn_start_verification_baseline`` — the pre-tool provenance
hook, the pre-mutation fingerprint hook, the workspace-delta scan and the
completion gates — with the capture fenced out of a later turn's fields by
``_turn_baseline_generation``.

These cells pin the ordering, the capture is not dropped, the first request
does not wait on it, the tool boundary joins it, a superseded capture never
lands in the next turn, and the off mode stays zero-I/O.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
from pathlib import Path
from typing import Any

import pytest

from local_operator.harness.types import AgentTool, Message
from tests.e2e.harness import ScriptedStream, build_session, text_turn


def _workspace_tool() -> AgentTool:
    async def execute(tool_call_id, args, signal, on_update, context):  # noqa: ANN001
        raise AssertionError("this cell never calls a tool")

    return AgentTool(name="bash", parameters={"type": "object", "properties": {}}, execute=execute)


@pytest.mark.asyncio
async def test_turn_start_baseline_is_captured_after_the_admitted_append(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The owner-ACK (admitted future) resolves before the verification scan."""
    stream = ScriptedStream([text_turn("ok") for _ in range(6)])
    session = build_session(tmp_path / "sess", stream, tools=[_workspace_tool()], cwd=tmp_path)
    session.set_completion_verification("on")
    try:
        admitted = asyncio.get_running_loop().create_future()
        seen: dict[str, Any] = {}

        def fake_capture(
            cwd: str,
            scratchpad_dir: Any,
            *,
            markup_backups_out: dict[str, Path] | None = None,
        ) -> tuple[Any, dict[str, tuple[int, int]], dict[str, Any], dict[str, Path], Any, bool]:
            # This is the cost that used to sit ahead of the append.
            seen["capture_saw_admitted_done"] = admitted.done()
            seen["capture_called"] = True
            return (None, {"a.txt": (1, 2)}, {"a.txt": {}}, {}, None, True)

        def fake_passive_gate() -> bool:
            seen["gate_saw_admitted_done"] = admitted.done()
            return True

        monkeypatch.setattr(session, "_capture_turn_start_workspace_snapshot_sync", fake_capture)
        monkeypatch.setattr(session, "_allow_passive_workspace_discovery_sync", fake_passive_gate)

        await session.prompt("open slack", message_id="m-order", admitted=admitted)

        assert admitted.done(), "the owner-ACK future resolves on the durable append"
        assert seen.get("capture_called") is True, "the armed baseline is still captured"
        assert (
            seen.get("capture_saw_admitted_done") is True
        ), "the turn-start scan ran ahead of the admitted append again"
        assert seen.get("gate_saw_admitted_done") is True
        # The captured values still land on the session for the ledger.
        assert session._turn_baseline_stats == {"a.txt": (1, 2)}
        assert session._turn_baseline_complete is True
        assert session._turn_baseline_armed is False, "the arm is consumed exactly once"
        assert session._turn_start_ns > 0
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_armed_baseline_is_captured_once_per_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Consuming the arm makes the deferred capture idempotent within a turn."""
    stream = ScriptedStream([text_turn("ok") for _ in range(4)])
    session = build_session(tmp_path / "sess", stream, tools=[_workspace_tool()], cwd=tmp_path)
    session.set_completion_verification("on")
    try:
        calls: list[int] = []

        def fake_capture(cwd: str, scratchpad_dir: Any, *, markup_backups_out: Any = None):
            calls.append(1)
            return (None, {}, {}, {}, None, True)

        monkeypatch.setattr(session, "_capture_turn_start_workspace_snapshot_sync", fake_capture)
        monkeypatch.setattr(session, "_allow_passive_workspace_discovery_sync", lambda: True)

        admitted = asyncio.get_running_loop().create_future()
        await session.prompt("hello", message_id="m-once", admitted=admitted)
        assert len(calls) == 1
        # A second explicit capture (a continuation's _run_turn) is a no-op.
        await session._capture_turn_start_verification_baseline([])
        assert len(calls) == 1
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_completion_verification_off_arms_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``off`` stays zero-I/O: no baseline scan is armed or captured."""
    stream = ScriptedStream([text_turn("ok") for _ in range(4)])
    session = build_session(tmp_path / "sess", stream, tools=[_workspace_tool()], cwd=tmp_path)
    try:
        called: list[int] = []

        def fake_capture(*args: Any, **kwargs: Any) -> Any:
            called.append(1)
            return (None, {}, {}, {}, None, True)

        monkeypatch.setattr(session, "_capture_turn_start_workspace_snapshot_sync", fake_capture)
        monkeypatch.setattr(session, "_allow_passive_workspace_discovery_sync", lambda: True)

        await session.prompt("hello", message_id="m-off")
        assert called == []
        assert session._turn_baseline_armed is False
        assert session._turn_start_ns == 0
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_deferred_capture_failure_never_fails_the_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A raising baseline capture fails closed without breaking admission."""
    stream = ScriptedStream([text_turn("answer")] + [text_turn("ok") for _ in range(4)])
    session = build_session(tmp_path / "sess", stream, tools=[_workspace_tool()], cwd=tmp_path)
    session.set_completion_verification("on")
    try:

        def boom(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("scan exploded")

        monkeypatch.setattr(session, "_capture_turn_start_workspace_snapshot_sync", boom)
        monkeypatch.setattr(session, "_allow_passive_workspace_discovery_sync", lambda: True)
        admitted = asyncio.get_running_loop().create_future()
        await session.prompt("hello", message_id="m-boom", admitted=admitted)
        assert admitted.done(), "admission still resolved"
        assert session._turn_baseline_complete is False
        assert session._turn_passive_discovery_allowed is False, "fail closed"
    finally:
        await session.dispose()


class _ReleaseOnFirstTurnRequest:
    """Marks whether the gated baseline walk was still in flight at the request."""

    def __init__(
        self,
        inner: ScriptedStream,
        release: threading.Event,
        started: threading.Event,
        seen: dict[str, Any],
    ) -> None:
        self.inner = inner
        self.release = release
        self.started = started
        self.seen = seen

    def __call__(self, request: Any, signal: Any = None) -> Any:
        if getattr(request, "purpose", "") == "turn" and "capture_in_flight" not in self.seen:
            # The walk runs in a worker thread, so waiting on it here does not
            # block the thread that has to set it.
            self.started.wait(5.0)
            self.seen["capture_started_in_time"] = self.started.is_set()
            self.seen["capture_in_flight"] = not self.release.is_set()
            self.release.set()
        return self.inner(request, signal)


@pytest.mark.asyncio
async def test_first_provider_request_does_not_wait_for_the_baseline_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 5: the turn-start walk runs BESIDE the first request, not in front of it."""
    release = threading.Event()
    started = threading.Event()
    seen: dict[str, Any] = {}
    inner = ScriptedStream([text_turn("ok") for _ in range(6)])
    stream = _ReleaseOnFirstTurnRequest(inner, release, started, seen)
    session = build_session(tmp_path / "sess", stream, tools=[_workspace_tool()], cwd=tmp_path)
    session.set_completion_verification("on")

    def gated_capture(cwd: str, scratchpad_dir: Any, *, markup_backups_out: Any = None) -> Any:
        # Blocks until the first request has gone out; an implementation that
        # awaited the capture ahead of the request would never get there.
        started.set()
        release.wait(30.0)
        return (None, {"a.txt": (1, 2)}, {}, {}, None, True)

    monkeypatch.setattr(session, "_capture_turn_start_workspace_snapshot_sync", gated_capture)
    monkeypatch.setattr(session, "_allow_passive_workspace_discovery_sync", lambda: True)
    try:
        await asyncio.wait_for(
            session.prompt("open slack", message_id="m-baseline-beside-request"), 15.0
        )
        assert started.is_set(), "the armed baseline is still captured"
        assert seen.get("capture_started_in_time") is True, (
            "the capture never reached its first step inside the 5 s handshake — "
            "the ordering assertion below would be vacuous"
        )
        assert (
            seen.get("capture_in_flight") is True
        ), "the first provider request waited on the turn-start baseline walk"
        # The deferred capture still joined and landed for the ledger.
        assert session._turn_baseline_stats == {"a.txt": (1, 2)}
        assert session._turn_baseline_complete is True
        assert session._turn_baseline_capture_task is None
    finally:
        release.set()
        await session.dispose()


@pytest.mark.asyncio
async def test_tool_execution_boundary_joins_the_deferred_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No tool may execute before the baseline it will be verified against lands."""
    session = build_session(
        tmp_path / "sess", ScriptedStream([]), tools=[_workspace_tool()], cwd=tmp_path
    )
    session.set_completion_verification("on")
    release = threading.Event()
    started = threading.Event()

    def gated_capture(cwd: str, scratchpad_dir: Any, *, markup_backups_out: Any = None) -> Any:
        started.set()
        release.wait(30.0)
        return (None, {"b.txt": (3, 4)}, {}, {}, None, True)

    monkeypatch.setattr(session, "_capture_turn_start_workspace_snapshot_sync", gated_capture)
    monkeypatch.setattr(session, "_allow_passive_workspace_discovery_sync", lambda: True)
    try:
        session._arm_turn_start_verification_baseline()
        session._start_turn_start_verification_baseline([Message.user("hello")])

        async def release_when_started() -> None:
            while not started.is_set():
                await asyncio.sleep(0.005)
            release.set()

        releaser = asyncio.create_task(release_when_started())
        try:
            await asyncio.wait_for(
                session._before_tool_execute_provenance("call-1", "bash", {"command": "echo hi"}),
                10.0,
            )
        finally:
            await releaser
        assert session._turn_baseline_stats == {"b.txt": (3, 4)}
        assert session._turn_baseline_complete is True
    finally:
        release.set()
        await session.dispose()


@pytest.mark.asyncio
async def test_superseded_capture_never_lands_in_the_next_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A walk still in flight when the next turn opens cannot write its fields."""
    session = build_session(
        tmp_path / "sess", ScriptedStream([]), tools=[_workspace_tool()], cwd=tmp_path
    )
    session.set_completion_verification("on")
    release = threading.Event()
    started = threading.Event()

    def gated_capture(cwd: str, scratchpad_dir: Any, *, markup_backups_out: Any = None) -> Any:
        started.set()
        release.wait(30.0)
        return (None, {"stale.txt": (9, 9)}, {}, {}, None, True)

    monkeypatch.setattr(session, "_capture_turn_start_workspace_snapshot_sync", gated_capture)
    monkeypatch.setattr(session, "_allow_passive_workspace_discovery_sync", lambda: True)
    try:
        session._arm_turn_start_verification_baseline()
        session._start_turn_start_verification_baseline([Message.user("first")])
        task = session._turn_baseline_capture_task
        assert task is not None
        while not started.is_set():
            await asyncio.sleep(0.005)
        generation = session._turn_baseline_generation
        # The next turn opens before the walk landed: its reset + arm fence it out.
        session._reset_completion_verification_turn_state()
        session._arm_turn_start_verification_baseline()
        assert session._turn_baseline_generation > generation
        release.set()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task
        assert (
            session._turn_baseline_stats == {}
        ), "the superseded walk wrote the next turn's fields"
        assert session._turn_baseline_complete is False
        assert session._turn_baseline_capture_task is None
    finally:
        release.set()
        await session.dispose()
