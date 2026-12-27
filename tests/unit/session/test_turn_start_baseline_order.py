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
reads those fields, and only after the first provider request, so they are now
armed in the pipeline and captured in ``_run_turn`` right after the admitted
future is resolved.

These cells pin the ordering, the capture is not dropped, and the off mode
stays zero-I/O.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from local_operator.harness.types import (
    AgentTool,
    ChatRequest,
    StreamEndEvent,
    StreamEvent,
    StreamTextDelta,
)
from tests.e2e.harness import ScriptedStream, build_session, text_turn


def _workspace_tool() -> AgentTool:
    async def execute(tool_call_id, args, signal, on_update, context):  # noqa: ANN001
        raise AssertionError("this cell never calls a tool")

    return AgentTool(name="bash", parameters={"type": "object", "properties": {}}, execute=execute)


class _ProbeStream(ScriptedStream):
    """ScriptedStream that records nothing extra; kept for clarity of intent."""

    def __call__(self, request: ChatRequest, signal: Any = None) -> AsyncIterator[StreamEvent]:
        return super().__call__(request, signal)


@pytest.mark.asyncio
async def test_turn_start_baseline_is_captured_after_the_admitted_append(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The owner-ACK (admitted future) resolves before the verification scan."""
    stream = _ProbeStream([text_turn("ok") for _ in range(6)])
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
        assert seen.get("capture_saw_admitted_done") is True, (
            "the turn-start scan ran ahead of the admitted append again"
        )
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
    stream = _ProbeStream([text_turn("ok") for _ in range(4)])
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
    stream = _ProbeStream([text_turn("ok") for _ in range(4)])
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
    stream = _ProbeStream([text_turn("answer")] + [text_turn("ok") for _ in range(4)])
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
