"""Warm-prefix forked silent project-sync check (Pillar 3).

Covers both the pure module (``local_operator.session.project_sync``) and
end-to-end ``Session`` integration:
- verdict parser (exact, reasoning deliberation last-wins, markdown decoration,
  empty / unparseable / update-without-actions fail-open);
- operator wrap-up & assistant closure cue detectors (positive & negative);
- work-signal tool classification;
- ``Session.complete_project_sync`` warm-prefix wire shape, zero transcript/
  context/event leakage, and bare-tool-call retry;
- real ``Session`` turns: ``todo op='done'`` unsynced -> fork -> ephemeral
  reminder -> model syncs -> reminder expires on render; ``VERDICT: ok``;
  ``write`` artifact + bare milestone; ``M N/N`` complete; 0-tool-call operator
  wrap-up anti-scope-creep close-out; timeout/exception fail-open;
  ``CancelledError`` propagation; ``LOP_PROJECT_SYNC_CHECK=0`` kill switch;
  per-turn 1-fork cap; open todos deferring Tier 2 until todos settle.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from local_operator.harness.message_types import PROJECT_REMINDER_MESSAGE_TYPE
from local_operator.harness.types import (
    AbortSignal,
    AttachmentContent,
    AudioContent,
    ChatRequest,
    CustomMessage,
    DocumentContent,
    ImageContent,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    TextContent,
    ToolCall,
    ToolContext,
)
from local_operator.projects import (
    Project,
    ProjectEdit,
    ProjectMilestone,
    ProjectRegistry,
)
from local_operator.session import project_sync
from local_operator.session.errors import AsideUnanswered
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from local_operator.tools import builtin
from local_operator.tools.registry import create_tools

MODEL = ModelSpec(provider="test", model_id="m", context_window=100_000)
SESSION = "abcdef012345"


@pytest.fixture(autouse=True)
def clean_todo_store() -> Any:
    builtin.TODO_STORE.clear()
    yield
    builtin.TODO_STORE.clear()


class PurposeStream:
    """Scripted provider dispatching separately for turn vs ``project_sync`` calls."""

    def __init__(
        self,
        turns: list[list[StreamEvent]],
        sync_replies: list[list[StreamEvent] | Exception] | None = None,
    ) -> None:
        self.turns = list(turns)
        self.sync_replies = list(sync_replies or [])
        self.turn_requests: list[ChatRequest] = []
        self.sync_requests: list[ChatRequest] = []
        self.all_requests: list[ChatRequest] = []

    def __call__(self, request: ChatRequest, signal: AbortSignal | None):
        self.all_requests.append(request)
        if request.purpose == "project_sync":
            idx = len(self.sync_requests)
            self.sync_requests.append(request)
            item = self.sync_replies[idx] if idx < len(self.sync_replies) else []
        else:
            idx = len(self.turn_requests)
            self.turn_requests.append(request)
            item = self.turns[idx] if idx < len(self.turns) else []

        async def gen():
            if isinstance(item, BaseException):
                raise item
            for event in item:
                yield event
            if not item:
                yield StreamEndEvent(stop_reason="stop")

        return gen()

    def turn_reminders(self, index: int) -> list[str]:
        return [
            block.text
            for message in self.turn_requests[index].messages
            for block in message.content
            if isinstance(block, TextContent) and "<system-reminder>" in block.text
        ]


def tool_call(call_id: str, name: str, payload: dict[str, Any]) -> list[StreamEvent]:
    return [
        StreamToolCallDelta(index=0, id=call_id, name=name),
        StreamToolCallDelta(index=0, argument_delta=json.dumps(payload)),
    ]


def prose(text: str) -> list[StreamEvent]:
    return [StreamTextDelta(delta=text), StreamEndEvent(stop_reason="stop")]


def fresh_store(
    tmp_path: Path,
    name: str = "alpha",
    *,
    milestones: list[ProjectMilestone] | None = None,
    status: str = "active",
) -> tuple[ProjectRegistry, str]:
    store = ProjectRegistry(tmp_path / "config")
    project = store.create_project(
        ProjectEdit(
            name=name,
            status=status,  # type: ignore[arg-type]
            milestones=milestones or [],
        ),
        sessions=[SESSION],
    )
    store.update_project(
        project.id,
        ProjectEdit(progress="2026-11-30: started implementation"),
        reporter=SESSION,
    )
    return ProjectRegistry(tmp_path / "config"), project.id


def make_session(
    tmp_path: Path,
    stream: Any,
    *,
    store: ProjectRegistry,
    tool_names: list[str] | None = None,
) -> Session:
    context = ToolContext(cwd=str(tmp_path), session_id=SESSION, project_registry=store)
    tools = create_tools(context, tool_names or ["project", "todo", "write"])
    return Session(
        model=MODEL,
        stream_fn=stream,
        tools=tools,
        transcript=Transcript(tmp_path / "sess"),
        session_id=SESSION,
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable-system-block"],
        project_registry=store,
    )


# -- Pure unit tests ----------------------------------------------------------


def test_parse_sync_verdict_handles_exact_reasoning_decoration_and_fail_open() -> None:
    assert project_sync.parse_sync_verdict("VERDICT: ok") == project_sync.SyncVerdict("ok", ())

    update = project_sync.parse_sync_verdict(
        "Thinking... maybe VERDICT: ok? Wait, milestone 1 finished.\n"
        "**VERDICT:** `update`\n"
        "**ACTIONS:**\n"
        "- Mark milestone 'm1' complete on alpha with progress and attach=[/tmp/a.png]\n"
        "- Close alpha as status='done'\n"
    )
    assert update is not None
    assert update.verdict == "update"
    assert len(update.actions) == 2
    assert "Mark milestone 'm1'" in update.actions[0]
    assert "Close alpha" in update.actions[1]

    # Bullets directly under VERDICT: update without ACTIONS header still parse.
    no_header = project_sync.parse_sync_verdict("VERDICT: update\n- Sync milestone 'm2'")
    assert no_header == project_sync.SyncVerdict("update", ("Sync milestone 'm2'",))

    # Action clipping and cap at MAX_ACTIONS.
    many = "VERDICT: update\nACTIONS:\n" + "\n".join(
        f"- action {i} " + ("z" * 400) for i in range(8)
    )
    parsed_many = project_sync.parse_sync_verdict(many)
    assert parsed_many is not None
    assert len(parsed_many.actions) == project_sync.MAX_ACTIONS
    assert all(len(a) <= project_sync.ACTION_MAX_CHARS for a in parsed_many.actions)

    # Fail-open cases -> None.
    assert project_sync.parse_sync_verdict(None) is None
    assert project_sync.parse_sync_verdict("") is None
    assert project_sync.parse_sync_verdict("No structured verdict here.") is None
    assert project_sync.parse_sync_verdict("VERDICT: update\nACTIONS:\n") is None
    assert project_sync.parse_sync_verdict("VERDICT: update") is None


def test_wrapup_and_closure_cue_detectors_distinguish_signal_from_chat() -> None:
    # Operator wrap-up positives.
    for text in (
        "looks good, we're done, skip phase 2",
        "LGTM, ship it",
        "Stop here, that's enough — don't build the extra dashboard",
        "Close the project and leave the rest out of scope",
        "Pause this for now, put it on hold",
        "It's merged and deployed!",
    ):
        assert project_sync.matches_operator_wrapup_cue(text) is True, text

    # Operator wrap-up negatives.
    for text in (
        "",
        "just chatting",
        "check the project",
        "carry on",
        "how does the cache key work?",
        "please investigate the flaky test",
    ):
        assert project_sync.matches_operator_wrapup_cue(text) is False, text

    # Assistant closure positives & deliberate negatives.
    for text in (
        "Everything is wrapped up for this slice.",
        "Closing out the release now.",
        "The project is done and verified.",
        "Stopping here per your scope cut.",
    ):
        assert project_sync.matches_assistant_closure_cue(text) is True, text

    for text in ("", "Done.", "All good.", "Really all good.", "Checked the logs."):
        assert project_sync.matches_assistant_closure_cue(text) is False, text


def test_is_work_signal_tool_separates_reads_from_mutations() -> None:
    # Pure reads -> False.
    for name, args in (
        ("read", {"path": "a.py"}),
        ("glob", {"pattern": "*.py"}),
        ("grep", {"pattern": "foo"}),
        ("list_variables", {}),
        ("read_variable", {"name": "x"}),
        ("no_reply", {}),
        ("web_search", {"query": "x"}),
        ("web_fetch", {"url": "https://example.com"}),
        ("web_read", {"url": "https://example.com"}),
        ("ask", {"questions": []}),
        ("project", {"op": "list"}),
        ("project", {"op": "show", "name": "alpha"}),
        ("todo", {"op": "view"}),
        ("sessions", {"op": "list"}),
        ("sessions", {"op": "peek", "session_id": "abc"}),
        ("agent", {"op": "search", "query": "coder"}),
        ("team", {"op": "list"}),
        ("jobs", {"op": "status"}),
    ):
        assert project_sync.is_work_signal_tool(name, args) is False, (name, args)

    # Real mutating/work calls -> True.
    for name, args in (
        ("write", {"path": "a.py", "content": "x"}),
        ("edit", {"path": "a.py"}),
        ("bash", {"command": "pytest"}),
        ("eval", {"code": "1+1"}),
        ("task", {"prompt": "check"}),
        ("browser", {"op": "screenshot"}),
        ("generate_image", {"prompt": "diagram"}),
        ("sessions", {"op": "spawn"}),
        ("mcp__github__create_pr", {}),
    ):
        assert project_sync.is_work_signal_tool(name, args) is True, (name, args)


def test_build_sync_prompt_and_reminder_include_evidence_and_anti_scope_creep() -> None:
    proj = Project(
        id="a" * 32,
        name="alpha",
        title="Alpha launch",
        status="active",
        milestones=[
            ProjectMilestone(name="m1", completed_at="2026-11-30"),
            ProjectMilestone(name="m2"),
        ],
    )
    prompt = project_sync.build_sync_prompt(
        [proj],
        completed_todos=["finish m2"],
        artifact_paths=["/tmp/chart.png"],
        zero_tool_wrapup=False,
    )
    assert "alpha (Alpha launch)" in prompt
    assert "M 1/2" in prompt
    assert "'m2'" in prompt
    assert "finish m2" in prompt
    assert "/tmp/chart.png" in prompt
    assert "attach=[...]" in prompt
    assert "expanding scope" in prompt

    reminder = project_sync.build_sync_reminder(["Mark m2 done and attach /tmp/chart.png"])
    assert "<system-reminder>" in reminder
    assert "Mark m2 done and attach /tmp/chart.png" in reminder
    assert "op='milestone'" in reminder
    assert "Do NOT expand scope" in reminder


# -- Session.complete_project_sync contract -----------------------------------


@pytest.mark.asyncio
async def test_complete_project_sync_preserves_warm_prefix_writes_nothing_and_retries_tool_call(
    tmp_path: Path,
) -> None:
    store, _ = fresh_store(tmp_path)
    # First sync call attempts a bare tool call; retry returns VERDICT: ok.
    stream = PurposeStream(
        turns=[prose("Hello.")],
        sync_replies=[
            tool_call("bad-call", "project", {"op": "list"}),
            prose("VERDICT: ok"),
        ],
    )
    session = make_session(tmp_path, stream, store=store)
    await session.prompt("hi")
    events: list[object] = []
    session.subscribe(events.append)
    ctx_before = len(session._context.messages)
    transcript_before = (tmp_path / "sess" / "transcript.jsonl").read_text()

    answer = await session.complete_project_sync([Message.user("check sync")])
    assert answer == "VERDICT: ok"
    assert len(stream.sync_requests) == 2

    first = stream.sync_requests[0]
    assert first.purpose == "project_sync"
    assert first.isolated is False
    assert first.tool_choice == "none"
    assert first.replayable is True
    assert first.tools == session._side_channel_tools()
    assert first.system_blocks == stream.turn_requests[0].system_blocks

    retry = stream.sync_requests[1]
    assert retry.tools == []
    assert any(
        isinstance(block, TextContent) and project_sync.PROJECT_SYNC_TOOL_CALL_REFUSAL in block.text
        for msg in retry.messages
        for block in msg.content
    )

    # Zero side effects on live context, transcript, or events.
    assert len(session._context.messages) == ctx_before
    assert (tmp_path / "sess" / "transcript.jsonl").read_text() == transcript_before
    assert events == []
    await session.dispose()


@pytest.mark.asyncio
async def test_complete_project_sync_raises_when_retry_also_has_no_text(tmp_path: Path) -> None:
    store, _ = fresh_store(tmp_path)
    stream = PurposeStream(
        turns=[prose("Hello.")],
        sync_replies=[tool_call("bad-1", "project", {"op": "list"}), []],
    )
    session = make_session(tmp_path, stream, store=store)
    await session.prompt("hi")
    with pytest.raises(AsideUnanswered):
        await session.complete_project_sync([Message.user("check")])
    await session.dispose()


# -- End-to-end Session integration -------------------------------------------


@pytest.mark.asyncio
async def test_todo_done_unsynced_triggers_warm_fork_injects_ephemeral_reminder_and_expires(
    tmp_path: Path,
) -> None:
    store, _ = fresh_store(tmp_path, milestones=[ProjectMilestone(name="m1")])
    builtin.TODO_STORE[SESSION] = [{"text": "finish m1", "status": "pending"}]
    stream = PurposeStream(
        turns=[
            tool_call("c1", "todo", {"op": "done", "items": ["finish m1"]}),
            prose("All finished!"),
            tool_call(
                "c2",
                "project",
                {
                    "op": "milestone",
                    "name": "alpha",
                    "milestone": "m1",
                    "milestone_completed": True,
                    "progress": "2026-11-30: m1 verified",
                },
            ),
            prose("Synced alpha."),
        ],
        sync_replies=[
            prose("VERDICT: update\nACTIONS:\n- Mark milestone 'm1' complete on alpha"),
        ],
    )
    session = make_session(tmp_path, stream, store=store)
    events: list[object] = []
    session.subscribe(events.append)

    await session.prompt("finish the task")

    # Fork ran ONCE with warm prefix and saw the completed todo.
    assert len(stream.sync_requests) == 1
    sync_req = stream.sync_requests[0]
    assert sync_req.purpose == "project_sync"
    assert sync_req.isolated is False
    assert sync_req.tools == session._side_channel_tools()
    assert sync_req.tool_choice == "none"
    sync_prompt_text = sync_req.messages[-1].text
    assert "finish m1" in sync_prompt_text

    # Continuation injected the ephemeral reminder on turn request #2, then retired on #3
    # once the model updated the project.
    assert len(stream.turn_requests) == 4
    assert len(stream.turn_reminders(2)) == 1
    assert "Mark milestone 'm1' complete on alpha" in stream.turn_reminders(2)[0]
    assert stream.turn_reminders(3) == []

    # Zero leakage to transcript or event stream.
    raw = (tmp_path / "sess" / "transcript.jsonl").read_text()
    assert "<system-reminder>" not in raw
    assert "<project-sync-check>" not in raw
    assert PROJECT_REMINDER_MESSAGE_TYPE not in raw
    assert not any("<system-reminder>" in repr(ev) for ev in events)
    assert not any("<project-sync-check>" in repr(ev) for ev in events)

    # Project really got updated.
    reloaded = ProjectRegistry(tmp_path / "config").get_project_by_name("alpha")
    assert reloaded is not None and reloaded.milestones[0].completed_at is not None
    await session.dispose()


@pytest.mark.asyncio
async def test_sync_verdict_ok_causes_zero_reentry(tmp_path: Path) -> None:
    store, _ = fresh_store(tmp_path)
    builtin.TODO_STORE[SESSION] = [{"text": "minor note", "status": "pending"}]
    stream = PurposeStream(
        turns=[
            tool_call("c1", "todo", {"op": "done", "items": ["minor note"]}),
            prose("Done."),
        ],
        sync_replies=[prose("VERDICT: ok")],
    )
    session = make_session(tmp_path, stream, store=store)

    await session.prompt("wrap up minor note")

    assert len(stream.sync_requests) == 1
    assert len(stream.turn_requests) == 2
    await session.dispose()


@pytest.mark.asyncio
async def test_zero_tool_operator_wrapup_triggers_anti_scope_creep_closeout(
    tmp_path: Path,
) -> None:
    store, _ = fresh_store(tmp_path)
    stream = PurposeStream(
        turns=[
            prose("Sounds good, stopping here."),
            tool_call(
                "c-close",
                "project",
                {
                    "op": "update",
                    "name": "alpha",
                    "status": "done",
                    "progress": "2026-11-30: phase 1 complete; phase 2 skipped per operator",
                },
            ),
            prose("Closed alpha cleanly."),
        ],
        sync_replies=[
            prose(
                "VERDICT: update\nACTIONS:\n"
                "- Set alpha status='done' and record that phase 2 is out of scope"
            )
        ],
    )
    session = make_session(tmp_path, stream, store=store)

    await session.prompt("looks good, we're done, skip phase 2")

    assert len(stream.sync_requests) == 1
    assert "0-tool-call operator wrap-up" in stream.sync_requests[0].messages[-1].text
    assert len(stream.turn_reminders(1)) == 1
    assert "Do NOT expand scope" in stream.turn_reminders(1)[0]
    reloaded = ProjectRegistry(tmp_path / "config").get_project_by_name("alpha")
    assert reloaded is not None and reloaded.status == "done"
    await session.dispose()


@pytest.mark.asyncio
async def test_all_milestones_complete_and_bare_milestone_with_artifact_trigger_fork(
    tmp_path: Path,
) -> None:
    store, _ = fresh_store(tmp_path, milestones=[ProjectMilestone(name="m1")])
    artifact = tmp_path / "chart.png"
    stream = PurposeStream(
        turns=[
            tool_call("c-write", "write", {"path": str(artifact), "content": "chart-data"}),
            tool_call(
                "c-ms",
                "project",
                {
                    "op": "milestone",
                    "name": "alpha",
                    "milestone": "m1",
                    "milestone_completed": True,
                },
            ),
            prose("Finished m1."),
        ],
        sync_replies=[prose("VERDICT: ok")],
    )
    session = make_session(tmp_path, stream, store=store)

    await session.prompt("produce chart and complete m1")

    assert len(stream.sync_requests) == 1
    prompt_text = stream.sync_requests[0].messages[-1].text
    assert "ALL MILESTONES COMPLETE" in prompt_text
    assert str(artifact) in prompt_text
    await session.dispose()


@pytest.mark.asyncio
async def test_sync_fork_fails_open_on_exception_and_timeout_and_propagates_cancel(
    tmp_path: Path, monkeypatch
) -> None:
    store, _ = fresh_store(tmp_path)
    builtin.TODO_STORE[SESSION] = [{"text": "item", "status": "pending"}]

    # 1. RuntimeError -> fail open, turn finishes cleanly.
    stream_err = PurposeStream(
        turns=[tool_call("c1", "todo", {"op": "done", "items": ["item"]}), prose("Done.")],
        sync_replies=[RuntimeError("provider hiccup")],
    )
    session_err = make_session(tmp_path, stream_err, store=store)
    await session_err.prompt("work")
    assert len(stream_err.sync_requests) == 1
    assert len(stream_err.turn_requests) == 2
    await session_err.dispose()

    # 2. Timeout -> fail open.
    monkeypatch.setattr(project_sync, "PROJECT_SYNC_TIMEOUT_S", 0.02)
    builtin.TODO_STORE[SESSION] = [{"text": "item2", "status": "pending"}]

    class _SlowSyncStream(PurposeStream):
        def __call__(self, request: ChatRequest, signal: AbortSignal | None):
            if request.purpose == "project_sync":
                self.sync_requests.append(request)

                async def slow():
                    await asyncio.sleep(1.0)
                    yield StreamEndEvent(stop_reason="stop")

                return slow()
            return super().__call__(request, signal)

    stream_to = _SlowSyncStream(
        turns=[tool_call("c2", "todo", {"op": "done", "items": ["item2"]}), prose("Done.")],
    )
    session_to = make_session(tmp_path / "to", stream_to, store=store)
    await session_to.prompt("work 2")
    assert len(stream_to.sync_requests) == 1
    assert len(stream_to.turn_requests) == 2
    await session_to.dispose()

    # 3. CancelledError propagates out of _project_continuation (never swallowed).
    monkeypatch.setattr(project_sync, "PROJECT_SYNC_TIMEOUT_S", 20.0)
    stream_cancel = PurposeStream(turns=[], sync_replies=[])
    session_cancel = make_session(tmp_path / "cancel", stream_cancel, store=store)
    session_cancel._turn_work_signals = 1
    session_cancel._turn_tool_calls = 1

    async def _cancel_fork(turns: Any, *, signal: Any = None) -> str:
        raise asyncio.CancelledError()

    monkeypatch.setattr(session_cancel, "complete_project_sync", _cancel_fork)
    with pytest.raises(asyncio.CancelledError):
        await session_cancel._project_continuation()
    await session_cancel.dispose()


@pytest.mark.asyncio
async def test_env_kill_switch_disables_sync_fork(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LOP_PROJECT_SYNC_CHECK", "0")
    store, _ = fresh_store(tmp_path)
    builtin.TODO_STORE[SESSION] = [{"text": "item", "status": "pending"}]
    stream = PurposeStream(
        turns=[tool_call("c1", "todo", {"op": "done", "items": ["item"]}), prose("Done.")],
        sync_replies=[prose("VERDICT: update\nACTIONS:\n- Should never run")],
    )
    session = make_session(tmp_path, stream, store=store)

    await session.prompt("finish item")

    assert len(stream.sync_requests) == 0
    assert len(stream.turn_requests) == 2
    await session.dispose()


@pytest.mark.asyncio
async def test_sync_fork_runs_at_most_once_per_turn_and_expires_next_turn(
    tmp_path: Path,
) -> None:
    store, _ = fresh_store(tmp_path)
    builtin.TODO_STORE[SESSION] = [{"text": "item", "status": "pending"}]
    stream = PurposeStream(
        turns=[
            tool_call("c1", "todo", {"op": "done", "items": ["item"]}),
            prose("Yield 1."),
            prose("Yield 2 without updating."),
            prose("Next turn reply."),
        ],
        sync_replies=[
            prose("VERDICT: update\nACTIONS:\n- Update alpha progress"),
            prose("VERDICT: update\nACTIONS:\n- Should not be called a second time in turn 1"),
        ],
    )
    session = make_session(tmp_path, stream, store=store)

    await session.prompt("finish item")
    assert len(stream.sync_requests) == 1
    assert len(stream.turn_requests) == 3
    assert len(stream.turn_reminders(2)) == 1

    # Next user turn advances sync_turn_seq, expiring the unanswered reminder on render.
    await session.prompt("just chatting")
    assert len(stream.sync_requests) == 1
    assert stream.turn_reminders(3) == []
    assert any(
        isinstance(m, CustomMessage) and m.custom_type == PROJECT_REMINDER_MESSAGE_TYPE
        for m in session._context.messages
    )
    await session.dispose()


@pytest.mark.asyncio
async def test_open_todos_defer_tier2_sync_fork_until_todos_settle(tmp_path: Path) -> None:
    store, _ = fresh_store(tmp_path)
    builtin.TODO_STORE[SESSION] = [
        {"text": "step 1", "status": "pending"},
        {"text": "step 2", "status": "pending"},
    ]
    stream = PurposeStream(
        turns=[
            tool_call("c1", "todo", {"op": "done", "items": ["step 1"]}),
            prose("Finished step 1."),
            tool_call("c2", "todo", {"op": "done", "items": ["step 2"]}),
            prose("Finished step 2."),
        ],
        sync_replies=[prose("VERDICT: ok")],
    )
    session = make_session(tmp_path, stream, store=store)

    await session.prompt("complete both steps")

    # Tier 2 waited while 'step 2' was still pending, then ran ONCE after todos settled.
    assert len(stream.sync_requests) == 1
    sync_text = stream.sync_requests[0].messages[-1].text
    assert "step 1" in sync_text and "step 2" in sync_text
    await session.dispose()


@pytest.mark.asyncio
async def test_artifact_filter_excludes_edits_and_secrets_and_prioritizes_evidence(
    tmp_path: Path,
) -> None:
    """Edits and sensitive files are excluded; evidence artifacts beat generic writes."""
    # Pure helper assertions.
    assert project_sync.is_evidence_artifact_path("/tmp/app.py", "edit") is False
    assert project_sync.is_evidence_artifact_path("/tmp/ui_after.png", "write") is True
    assert project_sync.classify_artifact_path("/tmp/ui_after.png", "write") == "priority"
    assert project_sync.classify_artifact_path("/tmp/notes.txt", "write") == "secondary"
    for secret_name in (
        ".env",
        ".env.local",
        "server.pem",
        "priv.key",
        "id_rsa",
        "id_ed25519.pub",
        ".netrc",
        "api_credentials.json",
        "my_secret.log",
    ):
        assert project_sync.is_evidence_artifact_path(tmp_path / secret_name, "write") is False
        assert project_sync.is_evidence_artifact_path(tmp_path / secret_name, "browser") is False

    # Session-level test: 9 edits + 9 generic writes + secrets + ui_after.png.
    store, _ = fresh_store(tmp_path)
    turn_events: list[list[StreamEvent]] = []

    for i in range(9):
        src = tmp_path / f"src_{i}.py"
        src.write_text(f"val = {i}\n")
        turn_events.append(
            tool_call(
                f"e-{i}",
                "edit",
                {"path": str(src), "old_text": f"val = {i}", "new_text": f"val = {i + 10}"},
            )
        )
    for i in range(9):
        note = tmp_path / f"note_{i}.txt"
        turn_events.append(
            tool_call(f"w-{i}", "write", {"path": str(note), "content": f"note {i}"})
        )
    for idx, secret_name in enumerate((".env", ".env.local", "server.pem", "priv.key", "id_rsa")):
        turn_events.append(
            tool_call(
                f"s-{idx}",
                "write",
                {"path": str(tmp_path / secret_name), "content": "SECRET=1"},
            )
        )
    shot = tmp_path / "ui_after.png"
    turn_events.append(tool_call("w-shot", "write", {"path": str(shot), "content": "png-bytes"}))
    turn_events.append(prose("All work complete."))

    stream = PurposeStream(turns=turn_events, sync_replies=[prose("VERDICT: ok")])
    session = make_session(
        tmp_path, stream, store=store, tool_names=["project", "todo", "write", "edit"]
    )

    await session.prompt("implement and capture screenshot")

    assert len(stream.sync_requests) == 1
    sync_text = stream.sync_requests[0].messages[-1].text
    assert str(shot) in sync_text
    for i in range(9):
        assert f"src_{i}.py" not in sync_text
    for secret_name in (".env", ".env.local", "server.pem", "priv.key", "id_rsa"):
        assert secret_name not in sync_text
        assert not any(secret_name in p for p in session._turn_artifact_paths)
        assert not any(secret_name in p for p in session._turn_secondary_artifact_paths)
    await session.dispose()


@pytest.mark.asyncio
async def test_sync_fork_forwards_abort_signal_and_suppresses_reminder_on_abort(
    tmp_path: Path,
) -> None:
    """``session.abort()`` mid-fork propagates signal and suppresses any reminder."""
    store, _ = fresh_store(tmp_path)
    builtin.TODO_STORE[SESSION] = [{"text": "item", "status": "pending"}]
    fork_entered = asyncio.Event()
    observed_signals: list[AbortSignal | None] = []
    turn_calls = 0

    def stream(request: ChatRequest, signal: AbortSignal | None):
        nonlocal turn_calls
        if request.purpose == "project_sync":
            observed_signals.append(signal)

            async def abortable_sync():
                fork_entered.set()
                assert signal is not None
                await signal.wait()
                # Even if a provider yields text right as abort fires, the
                # post-fork guard must suppress injecting any reminder.
                yield StreamTextDelta(delta="VERDICT: update\nACTIONS:\n- Should be suppressed")
                yield StreamEndEvent(stop_reason="aborted")

            return abortable_sync()

        turn_calls += 1
        events = (
            tool_call("c1", "todo", {"op": "done", "items": ["item"]})
            if turn_calls == 1
            else prose("Done.")
        )

        async def normal():
            for ev in events:
                yield ev

        return normal()

    session = make_session(tmp_path, stream, store=store)
    task = asyncio.create_task(session.prompt("finish item"))
    await asyncio.wait_for(fork_entered.wait(), timeout=5.0)
    session.abort("operator cancelled")
    await asyncio.wait_for(task, timeout=5.0)

    assert len(observed_signals) == 1
    assert observed_signals[0] is not None and observed_signals[0].aborted is True
    assert turn_calls == 2, "aborted sync fork must not trigger a continuation turn"
    assert not any(
        isinstance(m, CustomMessage) and m.custom_type == PROJECT_REMINDER_MESSAGE_TYPE
        for m in session._context.messages
    )
    await session.dispose()


@pytest.mark.asyncio
async def test_empty_todo_done_does_not_clear_project_written_flag(tmp_path: Path) -> None:
    """An empty/no-op ``todo op='done'`` after a project write must not trigger Tier 2."""
    store, _ = fresh_store(tmp_path)
    builtin.TODO_STORE[SESSION] = [
        {"name": "done-phase", "items": [{"text": "already done", "status": "done"}]}
    ]
    stream = PurposeStream(
        turns=[
            tool_call(
                "c-proj",
                "project",
                {"op": "update", "name": "alpha", "progress": "2026-11-30: synced already"},
            ),
            tool_call("c-noop", "todo", {"op": "done", "phase": "done-phase"}),
            prose("All synced."),
        ],
        sync_replies=[prose("VERDICT: update\nACTIONS:\n- Should not run")],
    )
    session = make_session(tmp_path, stream, store=store)

    await session.prompt("check done phase")

    assert session._turn_project_written_since_work is True
    assert session._turn_todos_completed == []
    assert len(stream.sync_requests) == 0
    await session.dispose()


# -- Pillar 1: Compact isolated project_sync on Gemini 4+ --------------------


GEMINI_4_MODEL = ModelSpec(
    provider="google-vertex",
    model_id="gemini-4-neon",
    context_window=1_000_000,
    reasoning_efforts=("low", "medium", "high", "xhigh"),
    reasoning_effort="xhigh",
)


def make_model_session(
    tmp_path: Path,
    stream: Any,
    *,
    store: ProjectRegistry,
    model: ModelSpec,
    tool_names: list[str] | None = None,
) -> Session:
    context = ToolContext(cwd=str(tmp_path), session_id=SESSION, project_registry=store)
    tools = create_tools(context, tool_names or ["project", "todo", "write"])
    return Session(
        model=model,
        stream_fn=stream,
        tools=tools,
        transcript=Transcript(tmp_path / "sess"),
        session_id=SESSION,
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable-system-block"],
        project_registry=store,
    )


def test_build_compact_sync_prompt_scoping_media_truncation_and_sensitive_args() -> None:
    """Compact digest scopes to the current turn, strips media/secrets, and keeps anchors."""
    sync_prompt = "<project-sync-check>\nCheck alpha.\n</project-sync-check>"
    assert project_sync.build_compact_sync_prompt([], sync_prompt) == sync_prompt

    secret_b64 = "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo="
    history = [
        Message.user("Earlier unrelated turn prompt"),
        Message.assistant("Earlier turn conclusion: finished phase 1 and ran tests."),
        Message.user("Current turn ask: finish milestone m2"),
        Message(
            role="user",
            content=[
                TextContent(text="Attached evidence"),
                ImageContent(data=secret_b64, mime_type="image/png"),
                AudioContent(data=secret_b64, mime_type="audio/wav"),
                DocumentContent(data=secret_b64, mime_type="application/pdf", filename="spec.pdf"),
                AttachmentContent(kind="image", content_type="image/png"),
            ],
        ),
        Message(
            role="assistant",
            content=[TextContent(text="Updating milestone and writing artifact.")],
            tool_calls=[
                ToolCall(
                    id="tc1",
                    name="write",
                    arguments={
                        "path": "/tmp/chart.png",
                        "content": "RAW_FILE_BODY_NEVER_INCLUDE",
                        "api_key": "sk-secret-never-include",
                        "token": "tok-never-include",
                    },
                ),
                ToolCall(
                    id="tc2",
                    name="write",
                    arguments={
                        "path": "/tmp/.env",
                        "content": "PASSWORD=123",
                    },
                ),
                ToolCall(
                    id="tc3",
                    name="project",
                    arguments={
                        "op": "milestone",
                        "name": "alpha",
                        "milestone": "m2",
                        "milestone_completed": True,
                        "status": "active",
                        "items": ["step 1", "step 2"],
                        "i": 2,
                    },
                ),
            ],
        ),
        Message(
            role="tool",
            tool_call_id="tc1",
            tool_name="write",
            content=[TextContent(text="wrote /tmp/chart.png " + ("X" * 3000))],
        ),
        Message.user("<system-reminder>\nHarness nudge not from user\n</system-reminder>"),
        Message.assistant("Final conclusion: milestone m2 verified and all checks green."),
    ]

    # When last real user message is "Attached evidence", earlier turns stay out.
    prompt = project_sync.build_compact_sync_prompt(history, sync_prompt)
    assert prompt.startswith("<recent-turn-context>\n")
    assert prompt.endswith(sync_prompt)
    assert "Earlier unrelated turn prompt" not in prompt
    assert "Earlier turn conclusion" not in prompt
    assert "[image omitted]" in prompt
    assert "[audio omitted]" in prompt
    assert "[document omitted]" in prompt
    assert "[attachment omitted]" in prompt
    assert secret_b64 not in prompt
    # Safe metadata preserved; raw bodies / secrets / sensitive paths stripped.
    assert "write(path='/tmp/chart.png')" in prompt
    assert (
        "project(op='milestone', name='alpha', milestone='m2', "
        "status='active', milestone_completed=true" in prompt
    )
    assert "RAW_FILE_BODY_NEVER_INCLUDE" not in prompt
    assert "sk-secret-never-include" not in prompt
    assert "tok-never-include" not in prompt
    assert "/tmp/.env" not in prompt
    assert "Harness nudge not from user" not in prompt
    assert "Final conclusion: milestone m2 verified and all checks green." in prompt

    # zero_tool_wrapup=True pulls in the immediately preceding assistant message.
    wrapup_history = [
        Message.user("Implement phase 1"),
        Message.assistant("Phase 1 is complete with 12 passing tests and chart.png."),
        Message.user("Looks good, we're done, skip phase 2."),
        Message.assistant("Stopping here per your scope cut."),
    ]
    wrapup_off = project_sync.build_compact_sync_prompt(
        wrapup_history, sync_prompt, zero_tool_wrapup=False
    )
    assert "Phase 1 is complete" not in wrapup_off
    wrapup_on = project_sync.build_compact_sync_prompt(
        wrapup_history, sync_prompt, zero_tool_wrapup=True
    )
    assert "Phase 1 is complete with 12 passing tests and chart.png." in wrapup_on
    assert "Looks good, we're done, skip phase 2." in wrapup_on
    assert "Stopping here per your scope cut." in wrapup_on

    # Tight budget drops/truncates middle tool outputs first while keeping
    # the initiating user ask and final assistant conclusion intact.
    long_turn = [
        Message.user("INITIATING_ASK: ship feature X"),
        *[
            msg
            for idx in range(8)
            for msg in (
                Message(
                    role="assistant",
                    content=[TextContent(text=f"Middle step {idx} " + ("M" * 400))],
                ),
                Message(
                    role="tool",
                    tool_call_id=f"c{idx}",
                    tool_name="bash",
                    content=[TextContent(text=f"Middle tool output {idx} " + ("T" * 1000))],
                ),
            )
        ],
        Message.assistant("FINAL_CONCLUSION: feature X shipped and verified."),
    ]
    bounded = project_sync.build_compact_sync_prompt(long_turn, sync_prompt, max_context_chars=280)
    digest = bounded.split("<recent-turn-context>\n", 1)[1].split("\n</recent-turn-context>", 1)[0]
    assert len(digest) <= 280
    assert "INITIATING_ASK: ship feature X" in digest
    assert "FINAL_CONCLUSION: feature X shipped and verified." in digest


@pytest.mark.asyncio
async def test_gemini_4_project_sync_uses_compact_isolated_low_effort_and_updates_project(
    tmp_path: Path,
) -> None:
    """On Gemini 4+, Tier-2 project_sync runs compact+isolated at ``low`` effort."""
    store, _ = fresh_store(tmp_path, milestones=[ProjectMilestone(name="m1")])
    builtin.TODO_STORE[SESSION] = [{"text": "finish m1", "status": "pending"}]
    stream = PurposeStream(
        turns=[
            tool_call("c1", "todo", {"op": "done", "items": ["finish m1"]}),
            prose("All finished with m1!"),
            tool_call(
                "c2",
                "project",
                {
                    "op": "milestone",
                    "name": "alpha",
                    "milestone": "m1",
                    "milestone_completed": True,
                    "progress": "2026-12-08: m1 verified",
                },
            ),
            prose("Synced alpha."),
        ],
        sync_replies=[
            prose("VERDICT: update\nACTIONS:\n- Mark milestone 'm1' complete on alpha"),
        ],
    )
    session = make_model_session(
        tmp_path,
        stream,
        store=store,
        model=GEMINI_4_MODEL.model_copy(update={"supports_fast_mode": True, "fast_mode": True}),
    )
    events: list[object] = []
    session.subscribe(events.append)

    await session.prompt("finish the task")

    assert len(stream.sync_requests) == 1
    sync_req = stream.sync_requests[0]
    assert sync_req.purpose == "project_sync"
    assert sync_req.isolated is True
    assert sync_req.replayable is True
    assert sync_req.tools == []
    assert sync_req.tool_choice == "none"
    assert sync_req.max_tokens == project_sync.COMPACT_SYNC_MAX_TOKENS
    assert sync_req.model.reasoning_effort == "low"
    assert sync_req.model.fast_mode is False
    assert sync_req.system_blocks == [project_sync.COMPACT_SYNC_SYSTEM_PROMPT]
    assert len(sync_req.messages) == 1
    assert "<recent-turn-context>" in sync_req.messages[0].text
    assert "<project-sync-check>" in sync_req.messages[0].text
    assert "finish the task" in sync_req.messages[0].text
    assert "All finished with m1!" in sync_req.messages[0].text

    # Turn prompt was untouched and project actually updated.
    assert len(stream.turn_requests) == 4
    assert stream.turn_requests[0].model.reasoning_effort == "xhigh"
    assert "Mark milestone 'm1' complete on alpha" in stream.turn_reminders(2)[0]
    reloaded = ProjectRegistry(tmp_path / "config").get_project_by_name("alpha")
    assert reloaded is not None and reloaded.milestones[0].completed_at is not None

    # Zero leakage to transcript or event stream.
    raw = (tmp_path / "sess" / "transcript.jsonl").read_text()
    assert "<system-reminder>" not in raw
    assert "<project-sync-check>" not in raw
    assert "<recent-turn-context>" not in raw
    assert PROJECT_REMINDER_MESSAGE_TYPE not in raw
    assert not any("<project-sync-check>" in repr(ev) for ev in events)
    await session.dispose()


@pytest.mark.asyncio
async def test_gemini_4_compact_sync_does_not_force_unsupported_effort(tmp_path: Path) -> None:
    """When ``low`` is absent from ``reasoning_efforts``, model effort is left untouched."""
    store, _ = fresh_store(tmp_path)
    builtin.TODO_STORE[SESSION] = [{"text": "item", "status": "pending"}]
    no_low_model = ModelSpec(
        provider="google-vertex",
        model_id="gemini-4-neon",
        context_window=1_000_000,
        reasoning_efforts=("medium", "high"),
        reasoning_effort="high",
    )
    stream = PurposeStream(
        turns=[tool_call("c1", "todo", {"op": "done", "items": ["item"]}), prose("Done.")],
        sync_replies=[prose("VERDICT: ok")],
    )
    session = make_model_session(tmp_path, stream, store=store, model=no_low_model)

    await session.prompt("finish item")

    assert len(stream.sync_requests) == 1
    assert stream.sync_requests[0].model.reasoning_effort == "high"
    await session.dispose()


@pytest.mark.asyncio
async def test_gemini_4_zero_tool_wrapup_compact_sync_includes_prior_assistant_message(
    tmp_path: Path,
) -> None:
    """0-tool operator wrap-up on Gemini 4+ includes the immediately preceding assistant turn."""
    store, _ = fresh_store(tmp_path)
    stream = PurposeStream(
        turns=[
            prose("Delivered phase 1 metrics and verified passing tests."),
            prose("Stopping here per your scope cut."),
        ],
        sync_replies=[prose("VERDICT: ok")],
    )
    session = make_model_session(tmp_path, stream, store=store, model=GEMINI_4_MODEL)

    await session.prompt("summarize phase 1")
    assert len(stream.sync_requests) == 0

    await session.prompt("looks good, we're done, skip phase 2")
    assert len(stream.sync_requests) == 1
    body = stream.sync_requests[0].messages[0].text
    assert "Delivered phase 1 metrics and verified passing tests." in body
    assert "looks good, we're done, skip phase 2" in body
    assert "Stopping here per your scope cut." in body
    await session.dispose()


@pytest.mark.asyncio
async def test_gemini_4_compact_sync_fails_open_on_error_timeout_and_propagates_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compact Gemini 4+ sync preserves fail-open on error/timeout and propagates cancel."""
    store, _ = fresh_store(tmp_path)
    builtin.TODO_STORE[SESSION] = [{"text": "item", "status": "pending"}]

    stream_err = PurposeStream(
        turns=[tool_call("c1", "todo", {"op": "done", "items": ["item"]}), prose("Done.")],
        sync_replies=[RuntimeError("vertex hiccup")],
    )
    session_err = make_model_session(
        tmp_path / "err", stream_err, store=store, model=GEMINI_4_MODEL
    )
    await session_err.prompt("work")
    assert len(stream_err.sync_requests) == 1
    assert len(stream_err.turn_requests) == 2
    await session_err.dispose()

    monkeypatch.setattr(project_sync, "PROJECT_SYNC_TIMEOUT_S", 0.02)
    builtin.TODO_STORE[SESSION] = [{"text": "item2", "status": "pending"}]

    class _SlowCompactStream(PurposeStream):
        def __call__(self, request: ChatRequest, signal: AbortSignal | None):
            if request.purpose == "project_sync":
                self.sync_requests.append(request)

                async def slow():
                    await asyncio.sleep(1.0)
                    yield StreamEndEvent(stop_reason="stop")

                return slow()
            return super().__call__(request, signal)

    stream_to = _SlowCompactStream(
        turns=[tool_call("c2", "todo", {"op": "done", "items": ["item2"]}), prose("Done.")],
    )
    session_to = make_model_session(tmp_path / "to", stream_to, store=store, model=GEMINI_4_MODEL)
    await session_to.prompt("work 2")
    assert len(stream_to.sync_requests) == 1
    assert len(stream_to.turn_requests) == 2
    await session_to.dispose()

    monkeypatch.setattr(project_sync, "PROJECT_SYNC_TIMEOUT_S", 20.0)
    session_cancel = make_model_session(
        tmp_path / "cancel", PurposeStream(turns=[]), store=store, model=GEMINI_4_MODEL
    )
    session_cancel._turn_work_signals = 1
    session_cancel._turn_tool_calls = 1

    async def _cancel_compact(*args: Any, **kwargs: Any) -> str:
        raise asyncio.CancelledError()

    monkeypatch.setattr(session_cancel, "_complete_project_sync_compact", _cancel_compact)
    with pytest.raises(asyncio.CancelledError):
        await session_cancel._project_continuation()
    await session_cancel.dispose()


@pytest.mark.asyncio
async def test_non_gemini_4_models_keep_warm_fork_project_sync(tmp_path: Path) -> None:
    """Gemini 2.5 and non-Gemini models keep the warm-fork path unchanged."""
    for model in (
        ModelSpec(provider="google", model_id="gemini-2.5-pro", context_window=1_000_000),
        ModelSpec(provider="anthropic", model_id="claude-opus-4-6", context_window=200_000),
    ):
        sub = tmp_path / model.model_id
        store, _ = fresh_store(sub)
        builtin.TODO_STORE[SESSION] = [{"text": "item", "status": "pending"}]
        stream = PurposeStream(
            turns=[tool_call("c1", "todo", {"op": "done", "items": ["item"]}), prose("Done.")],
            sync_replies=[prose("VERDICT: ok")],
        )
        session = make_model_session(sub, stream, store=store, model=model)
        await session.prompt("work")
        assert len(stream.sync_requests) == 1
        assert stream.sync_requests[0].isolated is False
        assert stream.sync_requests[0].tools == session._side_channel_tools()
        await session.dispose()


@pytest.mark.asyncio
async def test_compact_sync_follows_effective_model_on_fallback_routes_and_clears_fast_mode(
    tmp_path: Path,
) -> None:
    """Both pillars consult ``effective_model`` so active fallback routes govern
    compact-vs-warm sync selection, target the serving model, and clear ``fast_mode``."""
    claude = ModelSpec(provider="anthropic", model_id="claude-opus-4-6", context_window=200_000)
    neon_fast = GEMINI_4_MODEL.model_copy(update={"supports_fast_mode": True, "fast_mode": True})

    # Case 1: Claude primary falling back to Gemini 4+ -> compact isolated on Gemini 4+.
    sub_a = tmp_path / "claude_to_neon"
    store_a, _ = fresh_store(sub_a)
    builtin.TODO_STORE[SESSION] = [{"text": "item a", "status": "pending"}]
    stream_a = PurposeStream(
        turns=[tool_call("c1", "todo", {"op": "done", "items": ["item a"]}), prose("Done A.")],
        sync_replies=[prose("VERDICT: ok")],
    )
    sess_a = make_model_session(sub_a, stream_a, store=store_a, model=claude)
    sess_a._active_fallback = neon_fast
    await sess_a.prompt("finish a")
    assert len(stream_a.sync_requests) == 1
    req_a = stream_a.sync_requests[0]
    assert req_a.isolated is True
    assert req_a.tools == []
    assert req_a.model.model_id == "gemini-4-neon"
    assert req_a.model.reasoning_effort == "low"
    assert req_a.model.fast_mode is False
    await sess_a.dispose()

    # Case 2: Gemini 4+ primary falling back to Claude -> warm fork (not dead Gemini 4+).
    sub_b = tmp_path / "neon_to_claude"
    store_b, _ = fresh_store(sub_b)
    builtin.TODO_STORE[SESSION] = [{"text": "item b", "status": "pending"}]
    stream_b = PurposeStream(
        turns=[tool_call("c2", "todo", {"op": "done", "items": ["item b"]}), prose("Done B.")],
        sync_replies=[prose("VERDICT: ok")],
    )
    sess_b = make_model_session(sub_b, stream_b, store=store_b, model=neon_fast)
    sess_b._active_fallback = claude
    await sess_b.prompt("finish b")
    assert len(stream_b.sync_requests) == 1
    req_b = stream_b.sync_requests[0]
    assert req_b.isolated is False
    assert req_b.tools == sess_b._side_channel_tools()
    await sess_b.dispose()


def test_build_compact_sync_prompt_preserves_custom_turn_inputs_and_gates_team_bridge() -> None:
    """Turn-initiating CustomMessages (peer/wake/monitor/hub/job/ask/team_bridge)
    become ``[user]`` turn boundaries; Team Bridge routes fail-closed through
    ``model_card_text``; non-turn bookkeeping/reminders never cut off the ask."""
    from local_operator.harness.jobs import JOB_RESULT_MESSAGE_TYPE
    from local_operator.harness.message_types import (
        ASK_RESPONSE_MESSAGE_TYPE,
        HUB_MESSAGE_TYPE,
        PEER_MESSAGE_MESSAGE_TYPE,
        SESSION_INCIDENT_MESSAGE_TYPE,
        SESSION_MODEL_SWITCH_MESSAGE_TYPE,
        TEAM_BRIDGE_MESSAGE_TYPE,
        TODO_REMINDER_MESSAGE_TYPE,
    )
    from local_operator.harness.wake import WAKE_PROMPT_MESSAGE_TYPE
    from local_operator.monitors.spec import MONITOR_PROMPT_MESSAGE_TYPE
    from local_operator.team_bridge.card_projection import (
        PENDING_CARD,
        mark_admitted_frame,
    )
    from local_operator.team_bridge.types import ConversationFeedRef

    sync_prompt = "<project-sync-check>\nCheck alpha.\n</project-sync-check>"

    # 1. Wake prompt starts a fresh turn; trailing session_state/reminders never cut it off.
    wake_history = [
        Message.user("OLD_TURN_USER_ASK"),
        Message.assistant("Old turn reply."),
        CustomMessage(
            custom_type=WAKE_PROMPT_MESSAGE_TYPE,
            details={"text": "WAKE_TURN_ASK: verify nightly metrics"},
        ),
        CustomMessage(
            custom_type="session_state",
            details={"text": "[session-state] tools changed"},
        ),
        CustomMessage(
            custom_type=SESSION_MODEL_SWITCH_MESSAGE_TYPE,
            details={"text": "Switched model to gemini-4-neon"},
        ),
        CustomMessage(
            custom_type=SESSION_INCIDENT_MESSAGE_TYPE,
            details={"text": "Transient warning"},
        ),
        CustomMessage(
            custom_type=TODO_REMINDER_MESSAGE_TYPE,
            details={"text": "<system-reminder>\nKeep going\n</system-reminder>"},
        ),
        Message.assistant("Nightly metrics verified green."),
    ]
    wake_digest = project_sync.build_compact_sync_prompt(wake_history, sync_prompt)
    assert "WAKE_TURN_ASK: verify nightly metrics" in wake_digest
    assert "Nightly metrics verified green." in wake_digest
    assert "OLD_TURN_USER_ASK" not in wake_digest
    assert "[session-state]" not in wake_digest
    assert "Switched model" not in wake_digest
    assert "Keep going" not in wake_digest

    # 2. Peer, monitor, hub, job_result, and ask_response all work as turn boundaries.
    for custom_type, label in (
        (PEER_MESSAGE_MESSAGE_TYPE, "PEER_ASK_BODY"),
        (MONITOR_PROMPT_MESSAGE_TYPE, "MONITOR_DELTA_BODY"),
        (HUB_MESSAGE_TYPE, "HUB_STEER_BODY"),
        (JOB_RESULT_MESSAGE_TYPE, "JOB_DONE_BODY"),
    ):
        prompt = project_sync.build_compact_sync_prompt(
            [
                Message.user("STALE_PRIOR_USER"),
                Message.assistant("Prior reply."),
                CustomMessage(custom_type=custom_type, details={"text": label}),
                Message.assistant("Handled it."),
            ],
            sync_prompt,
        )
        assert label in prompt
        assert "STALE_PRIOR_USER" not in prompt

    ask_msg = CustomMessage.model_validate(
        {
            "custom_type": ASK_RESPONSE_MESSAGE_TYPE,
            "details": {"text": "OPERATOR_ASK_ANSWER: ship v1"},
            "content": [
                {"type": "image", "data": "QkFTRTY0X1NFQ1JFVA==", "mime_type": "image/png"}
            ],
        }
    )
    ask_prompt = project_sync.build_compact_sync_prompt(
        [Message.user("OLD_TURN"), ask_msg, Message.assistant("Shipped v1.")],
        sync_prompt,
    )
    assert "OPERATOR_ASK_ANSWER: ship v1" in ask_prompt
    assert "[image omitted]" in ask_prompt
    assert "QkFTRTY0X1NFQ1JFVA==" not in ask_prompt
    assert "OLD_TURN" not in ask_prompt

    # 3. TEAM_BRIDGE_MESSAGE_TYPE routes through model_card_text (fail-closed):
    # (a) conversation card never leaks raw body text;
    conv_card = CustomMessage(
        custom_type=TEAM_BRIDGE_MESSAGE_TYPE,
        details={
            "body": "Direct message · Alice\n\nUNADMITTED_BRIDGE_SECRET_BODY",
            "text": "Direct message · Alice\n\nUNADMITTED_BRIDGE_SECRET_BODY",
            "bridge_meta": {
                "v": "1",
                "delivery_ref": "conv:1/msg:9",
                "message_id": "msg-9",
                "thread_id": "thr-1",
            },
        },
    )
    conv_prompt = project_sync.build_compact_sync_prompt(
        [Message.user("OLD_USER"), conv_card, Message.assistant("Processed bridge card.")],
        sync_prompt,
    )
    assert "UNADMITTED_BRIDGE_SECRET_BODY" not in conv_prompt
    assert "OLD_USER" not in conv_prompt
    assert "Processed bridge card." in conv_prompt

    # (b) revoked/invalid _bridge_frame_admission fails closed to PENDING_CARD.
    revoked_frame = CustomMessage(
        custom_type=TEAM_BRIDGE_MESSAGE_TYPE,
        details={"text": "REVOKED_FRAME_SECRET_TEXT"},
    )
    mark_admitted_frame(
        revoked_frame,
        ConversationFeedRef(
            conversation_id="conv-1",
            message_id="msg-1",
            conversation_seq=1,
            mention=False,
        ),
        valid=lambda: False,
    )
    revoked_prompt = project_sync.build_compact_sync_prompt(
        [Message.user("OLD_USER"), revoked_frame, Message.assistant("Done.")],
        sync_prompt,
    )
    assert "REVOKED_FRAME_SECRET_TEXT" not in revoked_prompt
    assert PENDING_CARD in revoked_prompt


@pytest.mark.asyncio
async def test_gemini_4_peer_wake_turn_compact_sync_scopes_to_peer_ask_not_prior_turn(
    tmp_path: Path,
) -> None:
    """QA-3 regression: Turn 1 user prompt followed by Turn 2 peer wake completing a todo
    must scope ``<recent-turn-context>`` to Turn 2's peer ask, never Turn 1's prompt."""
    store, _ = fresh_store(tmp_path, milestones=[ProjectMilestone(name="m1")])
    stream = PurposeStream(
        turns=[
            prose("Turn 1 complete."),
            tool_call("c1", "todo", {"op": "done", "items": ["finish m1"]}),
            prose("Completed m1 per peer wake."),
        ],
        sync_replies=[prose("VERDICT: ok")],
    )
    session = make_model_session(tmp_path, stream, store=store, model=GEMINI_4_MODEL)

    await session.prompt("UNRELATED_TURN_1_PROMPT: review readme")
    assert len(stream.sync_requests) == 0

    builtin.TODO_STORE[SESSION] = [{"text": "finish m1", "status": "pending"}]
    await session.receive_peer_message(
        "PEER_TURN_2_ASK: finish milestone m1 now",
        wake=True,
        sender={"pid": 9001, "conversation_name": "coordinator"},
    )
    async with asyncio.timeout(5.0):
        while len(stream.sync_requests) < 1 or session._turn_lock.locked():
            await asyncio.sleep(0.01)

    assert len(stream.sync_requests) == 1
    sync_text = stream.sync_requests[0].messages[0].text
    assert "PEER_TURN_2_ASK: finish milestone m1 now" in sync_text
    assert "Completed m1 per peer wake." in sync_text
    assert "UNRELATED_TURN_1_PROMPT" not in sync_text
    await session.dispose()


def test_build_compact_sync_prompt_strips_sensitive_paths_and_suppresses_output() -> None:
    """Whitespace-padded sensitive paths cannot bypass ``is_sensitive_artifact_path``,
    and paired tool results targeting sensitive paths omit raw bodies."""
    for raw in ("/tmp/.env ", " /tmp/.env\n", " ~/.ssh/id_rsa\t", "/tmp/server.key "):
        assert project_sync.is_sensitive_artifact_path(raw) is True, raw

    sync_prompt = "<project-sync-check>\nCheck alpha.\n</project-sync-check>"
    history = [
        Message.user("Check config and report"),
        Message(
            role="assistant",
            content=[TextContent(text="Reading files.")],
            tool_calls=[
                ToolCall(id="tc-env", name="read", arguments={"path": "/tmp/.env "}),
                ToolCall(id="tc-ssh", name="read", arguments={"path": " ~/.ssh/id_rsa\n"}),
                ToolCall(id="tc-safe", name="read", arguments={"path": "/tmp/report.txt"}),
            ],
        ),
        Message(
            role="tool",
            tool_call_id="tc-env",
            tool_name="read",
            content=[TextContent(text="DB_PASSWORD=SUPER_SECRET_NEVER_LEAK")],
        ),
        Message(
            role="tool",
            tool_call_id="tc-ssh",
            tool_name="read",
            content=[TextContent(text="-----BEGIN OPENSSH PRIVATE KEY-----\nSECRET_KEY_BODY")],
        ),
        Message(
            role="tool",
            tool_call_id="tc-safe",
            tool_name="read",
            content=[TextContent(text="Report metric: cache_hit=96.2%")],
        ),
        Message.assistant("Reviewed report and confirmed metrics."),
    ]
    prompt = project_sync.build_compact_sync_prompt(history, sync_prompt)
    assert "/tmp/.env" not in prompt
    assert "id_rsa" not in prompt
    assert "SUPER_SECRET_NEVER_LEAK" not in prompt
    assert "SECRET_KEY_BODY" not in prompt
    assert "[tool:read] [sensitive path output omitted]" in prompt
    assert "read(path='/tmp/report.txt')" in prompt
    assert "Report metric: cache_hit=96.2%" in prompt
