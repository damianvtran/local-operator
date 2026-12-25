"""The projection fold is the phone's single source of render semantics —
these tests pin the TUI-parity contract: one line per tool call, diff counts,
streaming rows that update in place, subagent roster aggregation."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace
from typing import Any, cast

import pytest

from local_operator.harness.comms import SubagentComms
from local_operator.harness.jobs import AsyncJob, AsyncJobManager
from local_operator.harness.types import (
    AgentEndEvent,
    AgentMessage,
    AgentStartEvent,
    AgentToolUpdate,
    CustomMessage,
    ImageContent,
    Message,
    MessageEndEvent,
    MessageStartEvent,
    MessageUpdateEvent,
    ModelChangeEvent,
    NoticeEvent,
    ReasoningDeltaEvent,
    SubagentEndEvent,
    SubagentProgressEvent,
    SubagentStartEvent,
    TextContent,
    ToolCall,
    ToolCallComposeEvent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
    ToolExecutionUpdateEvent,
    ToolResult,
    TurnEndEvent,
)
from local_operator.mobile.projection import (
    ProjectionFold,
    _diff_counts,
    _image_refs,
    _peer_cycle_child_row,
    _summarize_args,
    fold_messages_to_entries,
    lazy_tool_details_frame,
    monotonic_from_epoch,
)
from local_operator.mobile.types import (
    PROJECTION_TRANSCRIPT_LIMIT,
    PendingRequest,
    SessionProjection,
    SubagentRow,
    _projection_from_json,
)
from local_operator.session.runtime.registry import SessionRecord
from local_operator.session.session import Session


def make_fold() -> ProjectionFold:
    return ProjectionFold(SessionProjection(session_id="s1", pid=1))


@pytest.fixture()
def hide_cross_session(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """The flag, through the real config file and reader.

    Written through ``settings_io`` rather than by patching ``settings_get``,
    so the flat-dotted key the reader actually looks up is the one exercised.
    Absent means OFF: tests that need the default leave ``set_hidden``
    uncalled.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    from local_operator.tui.settings import settings_reload

    settings_reload()

    def set_hidden(on: bool) -> None:
        from local_operator import settings_io
        from local_operator.config import ConfigManager

        settings_io.write_setting(
            ConfigManager(tmp_path), settings_io.BY_KEY["display.hide_cross_session"], on
        )

    yield set_hidden
    settings_reload()


def test_session_state_metadata_is_not_a_history_row() -> None:
    """Typed context metadata must not consume display rows or the tail budget."""
    metadata = CustomMessage(
        custom_type="session_state",
        attribution="system",
        details={"text": "[session-state] private context"},
    )
    quote = Message.user("I saw [session-state] in the transcript")
    history = [quote, metadata]
    fold = make_fold()
    fold.fold_history(history)
    assert [row.id for row in fold.projection.transcript] == [quote.id]
    assert history == [quote, metadata]  # Projection must not mutate agent context.


def test_session_state_does_not_displace_visible_history() -> None:
    quote = Message.user("[session-state] is quoted, not injected")
    history = [quote] + [
        CustomMessage(custom_type="session_state", details={"text": "private metadata"})
        for _ in range(PROJECTION_TRANSCRIPT_LIMIT + 1)
    ]
    rows = fold_messages_to_entries(history)
    assert [row.id for row in rows] == [quote.id]
    fold = make_fold()
    fold.fold_history(history)
    assert [row.id for row in fold.projection.transcript] == [quote.id]


def test_session_state_filter_preserves_typed_and_text_controls() -> None:
    from local_operator.harness.message_types import PEER_MESSAGE_MESSAGE_TYPE

    peer = CustomMessage(
        custom_type=PEER_MESSAGE_MESSAGE_TYPE,
        details={"body": "[session-state] peer quote", "sender": {"name": "synthetic peer"}},
    )
    unknown = CustomMessage(
        custom_type="future_notice", details={"text": "[session-state] meaningful notice"}
    )
    rows = fold_messages_to_entries([peer, unknown])
    assert [(row.kind, row.text) for row in rows] == [
        ("peer_message", "[session-state] peer quote"),
        ("notice", "[session-state] meaningful notice"),
    ]
    assert rows[1].custom_type == "future_notice"


def test_live_session_state_delivery_is_invisible_without_hiding_controls() -> None:
    from local_operator.harness.types import PeerMessageDeliveredEvent

    fold = make_fold()
    before = fold.projection.to_json()
    fold.note_nonpeer_delivery(
        "private metadata", custom_type="session_state", message_id="state-only"
    )
    assert fold.projection.to_json() == before
    fold.fold_event(
        PeerMessageDeliveredEvent(
            body="private metadata", custom_type="session_state", message_id="state-event"
        )
    )
    assert not fold.projection.transcript
    fold.note_user_message("[session-state] user quote")
    fold.note_peer_message("[session-state] peer quote")
    fold.note_nonpeer_delivery(
        "[session-state] real notice", custom_type="future_notice", message_id="real-notice"
    )
    fold.fold_event(NoticeEvent(text="[session-state] warning", kind="warning"))
    assert [(row.kind, row.text) for row in fold.projection.transcript] == [
        ("user", "[session-state] user quote"),
        ("peer_message", "[session-state] peer quote"),
        ("notice", "[session-state] real notice"),
        ("notice", "[session-state] warning"),
    ]
    assert fold.projection.transcript[-1].details == {"severity": "warning"}


def test_model_change_repaints_the_composer_chip() -> None:
    """A fallback must rename the chip the phone shows, not just the notice."""
    fold = make_fold()
    fold.projection.model_label = "anthropic/claude-opus-4-8"
    fold.fold_event(
        ModelChangeEvent(
            provider="xai",
            model_id="grok-4.6",
            effort="high",
            is_fallback=True,
            reason="quota exhausted",
        )
    )
    assert fold.projection.model_label == "xai/grok-4.6"
    assert fold.projection.effort == "high"


def test_streaming_assistant_row_updates_in_place() -> None:
    fold = make_fold()
    fold.fold_event(AgentStartEvent(generation=1))
    assert fold.projection.streaming is True

    message = Message.assistant()
    fold.fold_event(MessageStartEvent(message=message))
    fold.fold_event(MessageUpdateEvent(message=message, delta="Hel"))
    fold.fold_event(MessageUpdateEvent(message=message, delta="lo"))
    fold.fold_event(
        MessageEndEvent(message=message.model_copy(update={"content": [TextContent(text="Hello")]}))
    )
    fold.fold_event(AgentEndEvent(generation=1))

    rows = [e for e in fold.projection.transcript if e.kind == "assistant"]
    assert len(rows) == 1
    assert rows[0].text == "Hello"
    assert rows[0].final is True
    assert fold.projection.streaming is False


def test_reasoning_streams_onto_one_row_above_the_answer() -> None:
    """Reasoning gets ONE row per model call, ordered above the answer.

    Three properties, each of which a simpler fold would break: the fragments
    accumulate onto a single row rather than one row per token (the phone
    re-renders the whole projection on every repaint); the row sits ABOVE the
    assistant row the same call opened at ``message_start`` (so the answer does
    not materialise above the thinking that produced it); and the row is sealed
    at message end so the NEXT call's phase opens its own.
    """
    fold = make_fold()
    fold.fold_event(AgentStartEvent(generation=1))
    message = Message.assistant()
    fold.fold_event(MessageStartEvent(message=message))
    fold.fold_event(ReasoningDeltaEvent(message_id=message.id, delta="weigh"))
    fold.fold_event(ReasoningDeltaEvent(message_id=message.id, delta="ing"))
    fold.fold_event(MessageUpdateEvent(message=message, delta="the answer"))

    reasoning_rows = [e for e in fold.projection.transcript if e.kind == "reasoning"]
    assert len(reasoning_rows) == 1
    assert reasoning_rows[0].text == "weighing"
    assert reasoning_rows[0].final is False
    kinds = [e.kind for e in fold.projection.transcript]
    assert kinds.index("reasoning") < kinds.index("assistant")

    fold.fold_event(
        MessageEndEvent(
            message=message.model_copy(update={"content": [TextContent(text="the answer")]})
        )
    )
    assert reasoning_rows[0].final is True

    # A second model call in the same turn reasons on a row of its own.
    second = Message.assistant()
    fold.fold_event(MessageStartEvent(message=second))
    fold.fold_event(ReasoningDeltaEvent(message_id=second.id, delta="again"))
    assert [e.text for e in fold.projection.transcript if e.kind == "reasoning"] == [
        "weighing",
        "again",
    ]


def test_reasoning_row_keeps_the_newest_words_and_never_becomes_the_answer() -> None:
    """Bounded to the TAIL, and it never touches the assistant row's text.

    The bound is a wire cost, not taste: this row rides the whole projection on
    every repaint, so an unbounded thinking phase would re-send its entire
    thought per frame. The tail rather than the head because reasoning streams --
    what a reader wants is what the model is thinking NOW. And the assistant row
    must stay exactly the answer: folding the private reasoning into it is the
    transcript corruption ``ReasoningDeltaEvent`` forbids.
    """
    from local_operator.mobile.projection import REASONING_PREVIEW_CHARS

    fold = make_fold()
    fold.fold_event(AgentStartEvent(generation=1))
    message = Message.assistant()
    fold.fold_event(MessageStartEvent(message=message))
    fold.fold_event(ReasoningDeltaEvent(message_id=message.id, delta="HEAD" + "x" * 2000))
    fold.fold_event(MessageUpdateEvent(message=message, delta="the answer"))
    fold.fold_event(
        MessageEndEvent(
            message=message.model_copy(update={"content": [TextContent(text="the answer")]})
        )
    )

    reasoning = next(e for e in fold.projection.transcript if e.kind == "reasoning")
    assert len(reasoning.text) == REASONING_PREVIEW_CHARS
    assert reasoning.text.startswith("…")
    assert "HEAD" not in reasoning.text
    # Not a transport truncation: the bound is this row's own, and there is no
    # fuller row to page. ``text_complete`` keeps its documented meaning (a
    # pageable PREFIX), so it stays true.
    assert reasoning.text_complete is True
    assistant = next(e for e in fold.projection.transcript if e.kind == "assistant")
    assert assistant.text == "the answer"


def test_tool_row_lifecycle_one_line_with_diff_counts() -> None:
    fold = make_fold()
    fold.fold_event(
        ToolExecutionStartEvent(
            tool_call_id="t1", tool_name="write", args={"path": "/a/b/c.py", "content": "x"}
        )
    )
    row = fold.projection.transcript[-1]
    assert row.kind == "tool"
    assert row.tool_state == "running"
    assert row.summary == "/a/b/c.py"

    fold.fold_event(
        ToolExecutionEndEvent(
            tool_call_id="t1",
            tool_name="write",
            duration_s=1.25,
            result=ToolResult(
                tool_call_id="t1",
                content=[TextContent(text="wrote 10 lines")],
                # ``diff_truncated_rows`` is the producer's count of rows the
                # stored diff omits; the phone needs it to say the record is
                # partial, so it must ride the allowlist with ``diff``.
                details={"added": 8, "removed": 2, "diff": "@@", "diff_truncated_rows": 7},
                duration_s=1.25,
            ),
        )
    )
    assert row.tool_state == "done"
    assert (row.diff_added, row.diff_removed) == (8, 2)
    assert row.details["output"] == "wrote 10 lines"
    assert row.details["diff"] == "@@"
    assert row.details["diff_truncated_rows"] == 7
    assert row.details["args"]["path"] == "/a/b/c.py"
    assert row.elapsed_s == 1.2


def test_failed_tool_row_carries_the_error() -> None:
    fold = make_fold()
    fold.fold_event(
        ToolExecutionStartEvent(tool_call_id="t2", tool_name="bash", args={"command": "false"})
    )
    fold.fold_event(
        ToolExecutionEndEvent(
            tool_call_id="t2",
            tool_name="bash",
            result=ToolResult(
                tool_call_id="t2", content=[TextContent(text="exit 1: boom")], is_error=True
            ),
        )
    )
    row = fold.projection.transcript[-1]
    assert row.tool_state == "failed"
    assert "boom" in row.error


def test_canonical_image_update_details_reach_the_row_verbatim() -> None:
    """The live-detail transport seam (the wave this fold change exists for).

    `generate_image` reports its canonical live bag — `stage` / `queue_position`
    / `progress_fraction` / `log_lines` / `error` / `error_type` plus
    `tool_name` — as UPDATE details (PR #2089). Until the update arm copied
    them through, the fold carried no update details at all, so the field
    names the card's adapter reads never arrived on a real stream; the capture
    fixtures seed the fold's OUTPUT, which is why the rig replay looked green
    without it. A present key is copied VERBATIM — `None` included, the
    canonical "no provider value" statement — and an absent key is left
    alone: no synthesis.
    """
    fold = make_fold()
    fold.fold_event(
        ToolExecutionStartEvent(
            tool_call_id="img1", tool_name="generate_image", args={"prompt": "red panda"}
        )
    )
    fold.fold_event(
        ToolExecutionUpdateEvent(
            tool_call_id="img1",
            tool_name="generate_image",
            partial_result=AgentToolUpdate(
                content=[TextContent(text="Generating via Radient (flux): queued")],
                details={
                    "tool_name": "generate_image",
                    "stage": "queued",
                    "queue_position": 2,
                    "progress_fraction": None,
                    "log_lines": [{"message": "queued at 2", "timestamp": "t0"}],
                    "error": None,
                    "error_type": None,
                },
            ),
        )
    )
    row = fold.projection.transcript[-1]
    assert row.tool_state == "running"
    assert row.details["stage"] == "queued"
    assert row.details["queue_position"] == 2
    assert row.details["progress_fraction"] is None
    assert row.details["log_lines"] == [{"message": "queued at 2", "timestamp": "t0"}]
    assert row.details["error"] is None
    assert row.details["error_type"] is None
    assert row.details["tool_name"] == "generate_image"

    # A later update REPLACES per key: the canonical bag re-sends every key,
    # so a field that stopped applying arrives as None and overwrites the old
    # value rather than lingering.
    fold.fold_event(
        ToolExecutionUpdateEvent(
            tool_call_id="img1",
            tool_name="generate_image",
            partial_result=AgentToolUpdate(
                content=[TextContent(text="Generating via Radient (flux): running")],
                details={
                    "tool_name": "generate_image",
                    "stage": "in_progress",
                    "queue_position": None,
                    "progress_fraction": 0.42,
                    "log_lines": None,
                    "error": None,
                    "error_type": None,
                },
            ),
        )
    )
    assert row.details["stage"] == "in_progress"
    assert row.details["queue_position"] is None
    assert row.details["progress_fraction"] == 0.42
    assert row.details["log_lines"] is None

    # An update with NO canonical bag — another tool's, or an older runtime's —
    # leaves the folded details alone (no synthesis, no clearing) and its
    # non-canonical keys are never copied.
    fold.fold_event(
        ToolExecutionUpdateEvent(
            tool_call_id="img1",
            tool_name="generate_image",
            partial_result=AgentToolUpdate(
                content=[TextContent(text="still working")], details={"unrelated": 1}
            ),
        )
    )
    assert row.details["stage"] == "in_progress"
    assert row.details["progress_fraction"] == 0.42
    assert "unrelated" not in row.details


def test_the_canonical_settle_bag_reaches_the_settled_row() -> None:
    """The settle REPLACES `row.details`, so the update arm's pass-through is
    discarded there (review round 1, F1). Without the same allowlist on this
    path the card's settle arms — a landed cancel's `stage`, the
    `media_already_completed` conflict — are unreachable on a real stream,
    and the fixtures seed the fold's OUTPUT (this very function), so they
    cannot see the drop. Driven start -> update -> end through the REAL fold,
    with the producer's own settle shapes (#2089: a landed cancel is
    error-shaped with `stage: "cancelled"` and NO `error_type`; the conflict
    adds the code beside the platform sentence).
    """
    # The landed cancel: the adapter's `cancelled` arm reads stage + the
    # ABSENCE of `error_type` — both must survive the settle.
    fold = make_fold()
    fold.fold_event(
        ToolExecutionStartEvent(
            tool_call_id="img2", tool_name="generate_image", args={"prompt": "red panda"}
        )
    )
    fold.fold_event(
        ToolExecutionUpdateEvent(
            tool_call_id="img2",
            tool_name="generate_image",
            partial_result=AgentToolUpdate(
                content=[TextContent(text="Generating via Radient (flux): queued")],
                details={
                    "tool_name": "generate_image",
                    "stage": "queued",
                    "queue_position": 2,
                    "progress_fraction": None,
                    "log_lines": None,
                    "error": None,
                    "error_type": None,
                },
            ),
        )
    )
    fold.fold_event(
        ToolExecutionEndEvent(
            tool_call_id="img2",
            tool_name="generate_image",
            result=ToolResult(
                tool_call_id="img2",
                tool_name="generate_image",
                is_error=True,
                content=[TextContent(text="Cancelled.")],
                details={
                    "cancel_handle": {"provider": "radient", "request_id": "r1"},
                    "stage": "cancelled",
                },
            ),
        )
    )
    row = fold.projection.transcript[-1]
    assert row.tool_state == "failed"
    assert row.details["stage"] == "cancelled"
    assert "error_type" not in row.details
    assert row.details["output"] == "Cancelled."
    # An absent canonical key is not retained from the live phase: updates
    # are live-only, so a replayed row could never reproduce a kept value —
    # the drop is what keeps live and replayed rows identical.
    assert "queue_position" not in row.details

    # The conflict: the same settle plus the code and the platform sentence.
    fold = make_fold()
    fold.fold_event(
        ToolExecutionStartEvent(
            tool_call_id="img3", tool_name="generate_image", args={"prompt": "red panda"}
        )
    )
    fold.fold_event(
        ToolExecutionEndEvent(
            tool_call_id="img3",
            tool_name="generate_image",
            result=ToolResult(
                tool_call_id="img3",
                tool_name="generate_image",
                is_error=True,
                content=[TextContent(text="not cancelled — it had already completed")],
                details={
                    "stage": "cancelled",
                    "error": "The generation had already completed when the cancel arrived.",
                    "error_type": "media_already_completed",
                },
            ),
        )
    )
    row = fold.projection.transcript[-1]
    assert row.details["stage"] == "cancelled"
    assert row.details["error_type"] == "media_already_completed"
    assert row.details["error"] == "The generation had already completed when the cancel arrived."


def test_a_marked_abort_settles_interrupted_and_an_unmarked_failure_stays_failed() -> None:
    """The phone's live end-event ladder reads the marker before `is_error`.

    One call stopped by the user (a receipt MARKED `aborted`), one genuine
    failure (same wire shape, no marker). The stopped row takes the phone's
    interrupted tier and keeps its measured interval; the failure keeps the
    red wash. The discrimination is the whole change — a ladder that flipped
    both would be as wrong as the one that flipped neither.
    """
    fold = make_fold()
    fold.fold_event(
        ToolExecutionStartEvent(tool_call_id="t3", tool_name="bash", args={"command": "sleep 300"})
    )
    fold.fold_event(
        ToolExecutionEndEvent(
            tool_call_id="t3",
            tool_name="bash",
            duration_s=2.4,
            result=ToolResult(
                tool_call_id="t3",
                tool_name="bash",
                is_error=True,
                content=[TextContent(text="aborted (stop): sleep 300")],
                details={"__fault": "aborted"},
                duration_s=2.4,
            ),
        )
    )
    stopped = fold.projection.transcript[-1]
    assert stopped.tool_state == "interrupted"
    assert "aborted (stop)" in stopped.error
    assert stopped.elapsed_s == 2.4

    fold.fold_event(
        ToolExecutionStartEvent(tool_call_id="t4", tool_name="bash", args={"command": "exit 3"})
    )
    fold.fold_event(
        ToolExecutionEndEvent(
            tool_call_id="t4",
            tool_name="bash",
            result=ToolResult(
                tool_call_id="t4",
                tool_name="bash",
                is_error=True,
                content=[TextContent(text="exit 3: boom")],
            ),
        )
    )
    failing = fold.projection.transcript[-1]
    assert failing.tool_state == "failed"


def test_subagent_roster_running_first_then_settled() -> None:
    fold = make_fold()
    fold.fold_event(SubagentStartEvent(job_id="j1", label="first"))
    fold.fold_event(SubagentStartEvent(job_id="j2", label="second"))
    fold.fold_event(SubagentProgressEvent(job_id="j1", label="first", progress="reading files"))
    fold.fold_event(
        SubagentEndEvent(job_id="j2", label="second", status="completed", result_text="done")
    )

    rows = fold.projection.subagents
    assert rows[0].job_id == "j1"  # running sorts first
    assert rows[0].progress == "reading files"
    assert rows[1].status == "completed"
    assert rows[1].result_text == "done"


def test_subagent_end_event_fold_failure_window_and_stable_running_order() -> None:
    """Wire order from the event fold: running/queued first in stable insertion
    order (never ``job_id`` lexical order), then recent failures, quietly settled
    rows, and finally failures past the 15-minute attention window.
    """
    fold = make_fold()
    # Reverse-alphabetical running ids so a ``job_id`` tie-break would reorder them.
    for jid in ("run-z", "run-a", "run-m"):
        fold.fold_event(SubagentStartEvent(job_id=jid, label=jid))
    fold.fold_event(
        SubagentEndEvent(job_id="fail-old", label="old", status="failed", error_text="boom")
    )
    fold.fold_event(
        SubagentEndEvent(job_id="done-1", label="done", status="completed", result_text="ok")
    )
    fold.fold_event(
        SubagentEndEvent(job_id="fail-new", label="new", status="failed", error_text="boom")
    )
    fold.fold_event(SubagentEndEvent(job_id="cancel-1", label="cancel", status="cancelled"))

    assert fold._subagent_settled_at["fail-new"] > 0
    assert fold._subagent_settled_at["fail-old"] > 0

    # Age only the stored settle stamp of ``fail-old`` past 15 minutes.
    fold._subagent_settled_at["fail-old"] = time.time() - 3600.0
    fold._sync_subagents()

    rows = fold.projection.subagents
    assert [r.job_id for r in rows] == [
        "run-z",
        "run-a",
        "run-m",  # rank 0: running, insertion order
        "fail-new",  # rank 1: recent failure
        "done-1",
        "cancel-1",  # rank 3: quietly settled, insertion order
        "fail-old",  # rank 4: aged failure, last
    ]
    assert [r.status for r in rows] == [
        "running",
        "running",
        "running",
        "failed",
        "completed",
        "cancelled",
        "failed",
    ]

    # A resumed child is running again and loses its settle stamp.
    fold.fold_event(SubagentStartEvent(job_id="fail-old", label="resumed"))
    assert "fail-old" not in fold._subagent_settled_at
    assert "fail-old" in {r.job_id for r in fold.projection.subagents if r.status == "running"}


def test_set_subagent_details_failure_age_order_stamps_and_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Graph sync path: cross-status wire order shared by mobile relay web and
    native mobile, settle stamps from ``job.settled_at`` / comms ``record.settled_at``
    (independent of ``elapsed_s``), and bounded settle-map cleanup."""
    now = time.time()
    rows: dict[str, Any] = {}

    class Jobs:
        def get(self, job_id: str) -> Any:
            return rows.get(job_id)

        def list(self, **_kw: Any) -> list[Any]:
            return list(rows.values())

    session = SimpleNamespace(jobs=Jobs())
    comms = SubagentComms(cast(Session, cast(Any, session)))

    def launch(
        jid: str, status: str, *, settled_ago: float | None = None, queued: bool = False
    ) -> None:
        stamp = (now - settled_ago) if settled_ago is not None else None
        job = SimpleNamespace(
            id=jid,
            status=status,
            queued=queued,
            agent_role="task",
            model_label="",
            latest_details={},
            result_text="ok" if status == "completed" else None,
            error_text="boom" if status == "failed" else None,
            settled_at=stamp,
            start_time=now - 1200.0,
            trajectory=[],
        )
        rows[jid] = job
        comms.record_launch(jid, label=jid, prompt="work")
        if status == "paused":
            comms._records[jid].paused = True
            job.status = "cancelled"
            comms._records[jid].settled_at = stamp
        elif status in ("failed", "completed", "cancelled"):
            comms.record_outcome(
                jid, status, result_text=job.result_text, error_text=job.error_text
            )
            comms._records[jid].settled_at = stamp

    launch("run-z", "running")
    launch("run-a", "running")
    launch("q-1", "running", queued=True)
    launch("fail-new", "failed", settled_ago=60)
    launch("park-1", "paused", settled_ago=1200)
    launch("done-1", "completed", settled_ago=600)
    launch("cancel-1", "cancelled", settled_ago=500)
    # Non-alphabetical aged-failure launch order pins stable ties.
    launch("fail-old-b", "failed", settled_ago=3600)
    launch("fail-old-a", "failed", settled_ago=2700)

    fold = make_fold()
    fold.set_subagent_details(comms)

    assert [(r.job_id, r.status) for r in fold.projection.subagents] == [
        ("run-z", "running"),
        ("run-a", "running"),
        ("q-1", "queued"),
        ("fail-new", "failed"),
        ("park-1", "parked"),
        ("done-1", "completed"),
        ("cancel-1", "cancelled"),
        ("fail-old-b", "failed"),
        ("fail-old-a", "failed"),
    ]
    assert fold._subagent_settled_at["fail-new"] == pytest.approx(now - 60)
    assert fold._subagent_settled_at["fail-old-a"] == pytest.approx(now - 2700)
    # ``elapsed_s`` for settled rows is seconds-since-settle here, but order must
    # come from the settle stamp: corrupt elapsed_s on aged rows and re-sync.
    for jid in ("fail-old-a", "fail-old-b"):
        fold._subagents[jid].elapsed_s = 1.0
    fold._sync_subagents()
    assert fold.projection.subagents[-2].job_id == "fail-old-b"
    assert fold.projection.subagents[-1].job_id == "fail-old-a"

    # Fallback to comms ``record.settled_at`` when the job row lookup returns None
    # (reduced pass with records snapshot present).
    real_pass = comms.roster_pass()

    class NoJobRowPass:
        records = real_pass.records
        keys = real_pass.keys

        def lifecycles(self) -> dict[str, Any]:
            return real_pass.lifecycles()

        def nodes(self) -> list[Any]:
            return real_pass.nodes()

        def job(self, job_id: str) -> Any:
            return None

    orig_roster_pass = comms.roster_pass
    monkeypatch.setattr(comms, "roster_pass", lambda: NoJobRowPass())
    fold.set_subagent_details(comms)
    assert [r.job_id for r in fold.projection.subagents][-2:] == ["fail-old-b", "fail-old-a"]
    assert fold._subagent_settled_at["fail-old-a"] == pytest.approx(now - 2700)
    monkeypatch.setattr(comms, "roster_pass", orig_roster_pass)

    # Rows retained in ``_subagents`` after leaving comms keep their settle
    # stamps; the stamp map is pruned against ``_subagents``, not ``nodes()``.
    comms._records.pop("fail-old-a")
    fold.set_subagent_details(comms)
    assert fold._subagent_settled_at["fail-old-a"] == pytest.approx(now - 2700)
    assert "fail-old-b" in fold._subagent_settled_at
    assert fold.projection.subagents[-1].job_id == "fail-old-a"

    fold._subagents.pop("fail-old-a")
    fold._sync_subagents()
    assert "fail-old-a" not in fold._subagent_settled_at
    assert set(fold._subagent_settled_at) <= set(fold._subagents)


def test_aged_failure_stamp_survives_departure_from_live_nodes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An event-folded failure still in ``_subagents`` but absent from ``nodes()``
    keeps its settle stamp across graph syncs and clock advances (MAJOR-1).
    """
    t0 = 1_700_000_000.0
    clock = {"now": t0 - 3600.0}
    monkeypatch.setattr(time, "time", lambda: clock["now"])

    fold = make_fold()
    fold.fold_event(
        SubagentEndEvent(job_id="ev-fail", label="old", status="failed", error_text="boom")
    )
    clock["now"] = t0
    fold.fold_event(
        SubagentEndEvent(job_id="ev-done", label="done", status="completed", result_text="ok")
    )

    assert fold._subagent_settled_at["ev-fail"] == pytest.approx(t0 - 3600.0)
    assert [r.job_id for r in fold.projection.subagents] == ["ev-done", "ev-fail"]

    # Empty comms registry: neither job is in ``nodes()`` / ``live_job_ids``.
    jobs_mgr = AsyncJobManager()
    comms = SubagentComms(cast(Session, cast(Any, SimpleNamespace(jobs=jobs_mgr))))
    assert comms.roster_pass().nodes() == []

    fold.set_subagent_details(comms)
    assert fold._subagent_settled_at["ev-fail"] == pytest.approx(t0 - 3600.0)
    assert [r.job_id for r in fold.projection.subagents] == ["ev-done", "ev-fail"]

    # Same-clock repeats and >24h later never resurrect rank 1 from a lost stamp.
    for advance in (0.0, 60.0, 25 * 3600.0):
        clock["now"] = t0 + advance
        fold._sync_subagents()
        assert [r.job_id for r in fold.projection.subagents] == ["ev-done", "ev-fail"]
        assert fold._subagent_settled_at["ev-fail"] == pytest.approx(t0 - 3600.0)
        assert set(fold._subagent_settled_at) <= set(fold._subagents)


def test_aged_failure_rank4_survives_resume_record_replacement(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """Real ``comms.attach`` resume folds a settled predecessor out of ``_records``
    (and ``bind_logical_identity`` out of the job manager) while its row remains
    in ``_subagents``; its aged failure stamp must survive and stay rank 4.
    """
    now = 1_700_000_000.0
    clock = {"now": now}
    monkeypatch.setattr(time, "time", lambda: clock["now"])

    jobs_mgr = AsyncJobManager()
    comms = SubagentComms(cast(Session, cast(Any, SimpleNamespace(jobs=jobs_mgr))))

    class _Child:
        def __init__(self, session_id: str) -> None:
            self.session_id = session_id

        def subscribe(self, _handler: Any) -> Any:
            return lambda: None

        def queue_aside(self, _thunk: Any) -> None:
            return None

        @property
        def is_streaming(self) -> bool:
            return False

    def launch(
        jid: str,
        status: str,
        *,
        settled_ago: float | None = None,
        session_dir: Any = None,
    ) -> None:
        stamp = (now - settled_ago) if settled_ago is not None else None
        job = AsyncJob(
            id=jid,
            type="task",
            status="running" if status in ("running", "paused") else cast(Any, status),
            start_time=now - 1200.0,
            settled_at=stamp,
            label=jid,
            result_text="ok" if status == "completed" else None,
            error_text="boom" if status == "failed" else None,
        )
        jobs_mgr._jobs[jid] = job
        comms.record_launch(jid, label=jid, prompt="work")
        if session_dir is not None:
            comms.attach(jid, cast(Any, _Child(f"session-{jid}")), session_dir)
        if status == "paused":
            comms._records[jid].paused = True
            job.status = "cancelled"
            comms._records[jid].settled_at = stamp
            comms._records[jid].settled = True
        elif status in ("failed", "completed", "cancelled"):
            comms.record_outcome(
                jid, status, result_text=job.result_text, error_text=job.error_text
            )
            comms._records[jid].settled_at = stamp
            comms._records[jid].settled = True

    dir_a = tmp_path / "child-a"
    launch("run-P", "running")
    launch("fail-recent", "failed", settled_ago=60)
    launch("park-P", "paused", settled_ago=1200)
    launch("done-P", "completed", settled_ago=600)
    launch("job-A", "failed", settled_ago=3600, session_dir=dir_a)

    fold = make_fold()
    fold.set_subagent_details(comms)
    assert [r.job_id for r in fold.projection.subagents] == [
        "run-P",
        "fail-recent",
        "park-P",
        "done-P",
        "job-A",
    ]
    assert fold._subagent_settled_at["job-A"] == pytest.approx(now - 3600.0)

    # Real resume: register the continuation and attach it to the same directory.
    jobs_mgr._jobs["job-B"] = AsyncJob(
        id="job-B", type="task", status="running", start_time=now, label="job-B"
    )
    comms.record_launch("job-B", label="job-B", prompt="continue")
    comms.attach("job-B", cast(Any, _Child("session-job-B")), dir_a)

    assert "job-A" not in comms._records
    assert "job-A" not in {n.job_id for n in comms.roster_pass().nodes()}
    assert "job-A" in fold._subagents

    fold.set_subagent_details(comms)
    expected = ["run-P", "job-B", "fail-recent", "park-P", "done-P", "job-A"]
    assert [r.job_id for r in fold.projection.subagents] == expected
    assert fold._subagent_settled_at["job-A"] == pytest.approx(now - 3600.0)
    assert set(fold._subagent_settled_at) <= set(fold._subagents)

    # 24h later (with a fresh failure at that clock): ``job-A`` stays rank 4 and
    # never jumps above recent-failed, parked, or completed rows.
    clock["now"] = now + 25 * 3600.0
    fresh_stamp = clock["now"] - 60.0
    jobs_mgr._jobs["fail-recent"].settled_at = fresh_stamp
    comms._records["fail-recent"].settled_at = fresh_stamp
    fold._sync_subagents()
    fold.set_subagent_details(comms)
    assert [r.job_id for r in fold.projection.subagents] == expected
    assert fold.projection.subagents[-1].job_id == "job-A"
    assert fold._subagent_settled_at["job-A"] == pytest.approx(now - 3600.0)

    # Removing the row itself from ``_subagents`` prunes its stamp on sync.
    fold._subagents.pop("job-A")
    fold._sync_subagents()
    assert "job-A" not in fold._subagent_settled_at
    assert set(fold._subagent_settled_at) <= set(fold._subagents)
    assert "job-A" not in {r.job_id for r in fold.projection.subagents}


def test_malformed_record_settled_at_does_not_wipe_valid_stamps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One non-floatable ``record.settled_at`` is skipped per record rather than
    resetting the whole ``record_settled`` fallback map (MINOR-1).
    """
    now = 1_700_000_000.0
    monkeypatch.setattr(time, "time", lambda: now)
    rows: dict[str, Any] = {}

    class Jobs:
        def get(self, job_id: str) -> Any:
            return rows.get(job_id)

        def list(self, **_kw: Any) -> list[Any]:
            return list(rows.values())

    comms = SubagentComms(cast(Session, cast(Any, SimpleNamespace(jobs=Jobs()))))

    def launch_failed(jid: str) -> None:
        # ``job.settled_at`` is None so each row relies on ``record.settled_at``.
        rows[jid] = SimpleNamespace(
            id=jid,
            status="failed",
            queued=False,
            agent_role="task",
            model_label="",
            latest_details={},
            result_text=None,
            error_text="boom",
            settled_at=None,
            start_time=now - 7200.0,
            trajectory=[],
        )
        comms.record_launch(jid, label=jid, prompt="work")
        comms.record_outcome(jid, "failed", error_text="boom")
        comms._records[jid].settled = True

    for jid in ("bad-stamp", "bad-overflow", "good-old-fail"):
        launch_failed(jid)
    real_pass = comms.roster_pass(now=now)
    # Reduced pass with no job rows (``job() -> None``) and a records snapshot
    # carrying restored settle stamps; ``lifecycles``/``nodes`` still supply
    # ``status="failed"`` from the clean registry records.
    reduced_records = [
        SimpleNamespace(job_id="bad-stamp", settled_at="corrupt-non-numeric"),
        SimpleNamespace(job_id="bad-overflow", settled_at=10**1000),
        SimpleNamespace(job_id="good-old-fail", settled_at=now - 3600.0),
    ]

    class ReducedPass:
        records = reduced_records
        keys = real_pass.keys

        def lifecycles(self) -> Any:
            return real_pass.lifecycles()

        def nodes(self) -> Any:
            return real_pass.nodes()

        def job(self, _job_id: str) -> Any:
            return None

    monkeypatch.setattr(comms, "roster_pass", lambda: ReducedPass())
    fold = make_fold()
    fold.set_subagent_details(comms)

    assert fold._subagent_settled_at["good-old-fail"] == pytest.approx(now - 3600.0)
    assert "bad-stamp" not in fold._subagent_settled_at
    assert "bad-overflow" not in fold._subagent_settled_at
    # Malformed rows fall back cleanly (missing stamp -> rank 1); the valid aged
    # failure keeps its stamp and sorts last (rank 4).
    assert [r.job_id for r in fold.projection.subagents] == [
        "bad-stamp",
        "bad-overflow",
        "good-old-fail",
    ]


def test_legacy_subagent_projection_rebuilds_new_detail_collections() -> None:
    """A rolling upgrade can pair an older registrant with the current daemon.

    The older row lacks every recursive-detail collection added by this PR;
    rebuilding at the shared socket seam must produce the complete browser
    contract rather than forwarding undefined values into React.
    """
    record = SessionRecord(
        pid=42,
        kind="tui",
        session_id="s1",
        conversation_name="legacy",
        cwd="/tmp",
        model_label="test/model",
        control_port=1,
        control_key="secret",
    )
    projection = _projection_from_json(
        {
            "session_id": "s1",
            "pid": 0,
            "subagents": [{"job_id": "legacy", "label": "legacy child"}],
        },
        record,
    )

    row = projection.subagents[0]
    assert projection.pid == 42
    assert row.ancestors == []
    assert row.ancestor_ids == []
    assert row.child_ids == []
    assert row.peer_ids == []
    assert row.transcript == []
    assert row.todos == []
    assert projection.to_json()["subagents"][0]["child_ids"] == []


def test_subagent_details_seed_nested_descendants_for_recursive_navigation() -> None:
    """Nested jobs never emit lifecycle events through the root fold.

    The shared registry must still project a complete root -> child ->
    grandchild graph so every advertised child id resolves on the phone, and a
    later refresh must keep enriching that same nested record.
    """

    class Jobs:
        def __init__(self) -> None:
            self.rows = {
                "parent": SimpleNamespace(status="running", agent_role="coder", latest_details={}),
                "child": SimpleNamespace(
                    status="completed", agent_role="reviewer", latest_details={}
                ),
                "grandchild": SimpleNamespace(
                    status="running", agent_role="scout", latest_details={"progress": "reading"}
                ),
            }

        def get(self, job_id: str):
            return self.rows.get(job_id)

    session = SimpleNamespace(jobs=Jobs())
    comms = SubagentComms(cast(Session, cast(Any, session)))
    comms.record_launch("parent", "parent", prompt="plan")
    comms.record_launch("child", "child", parent_job_id="parent", prompt="build")
    comms.record_launch("grandchild", "grandchild", parent_job_id="child", prompt="inspect")
    fold = make_fold()
    # Only the direct child reaches the root event stream.
    fold.fold_event(SubagentStartEvent(job_id="parent", label="parent"))

    fold.set_subagent_details(comms)
    by_id = {row.job_id: row for row in fold.projection.subagents}
    assert set(by_id) == {"parent", "child", "grandchild"}
    assert by_id["parent"].child_ids == ["child"]
    assert by_id["child"].child_ids == ["grandchild"]
    assert by_id["grandchild"].parent_job_id == "child"
    assert by_id["grandchild"].ancestors == ["parent", "child"]
    assert by_id["grandchild"].ancestor_ids == ["parent", "child"]
    assert by_id["grandchild"].activity == "reading"

    session.jobs.rows["grandchild"].latest_details = {"progress": "summarizing"}
    fold.set_subagent_details(comms)
    refreshed = {row.job_id: row for row in fold.projection.subagents}
    assert refreshed["grandchild"].activity == "summarizing"


def test_subagent_compaction_reuses_only_identical_sources_and_prunes_removed_jobs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Memoize the O(L) normalization without changing any projection values."""
    import local_operator.mobile.projection as projection_module

    job = SimpleNamespace(
        status="running",
        agent_role="coder",
        model_label="test/model",
        latest_details={},
        result_text=None,
        error_text=None,
    )
    session = SimpleNamespace(jobs=SimpleNamespace(get=lambda job_id: job))
    comms = SubagentComms(cast(Session, cast(Any, session)))
    prompt = "  first line  \n\n second line\t"
    comms.record_launch("child", "child", prompt=prompt)
    fold = make_fold()

    calls = {"flat": 0, "multiline": 0}
    compact = projection_module._compact
    compact_multiline = projection_module._compact_multiline

    def count_flat(text: str, limit: int) -> str:
        calls["flat"] += 1
        return compact(text, limit)

    def count_multiline(text: str, limit: int) -> str:
        calls["multiline"] += 1
        return compact_multiline(text, limit)

    monkeypatch.setattr(projection_module, "_compact", count_flat)
    monkeypatch.setattr(projection_module, "_compact_multiline", count_multiline)

    fold.set_subagent_details(comms)
    first = fold.projection.subagents[0]
    prompt_value = first.prompt
    assert first.result_text == first.error_text == ""
    assert calls == {"flat": 1, "multiline": 2}

    fold.set_subagent_details(comms)
    assert calls == {"flat": 1, "multiline": 2}
    assert fold.projection.subagents[0].prompt == prompt_value

    # A distinct but equal string is a cache miss: equality/hash work must not be
    # substituted for the intended identity check on potentially huge sources.
    changed_prompt = ("!" + prompt)[1:]
    assert changed_prompt == prompt and changed_prompt is not prompt
    comms._records["child"].prompt = changed_prompt
    # The prompt and result deliberately hold the same source object: their
    # different normalizers must still produce different, uncached semantics.
    result = prompt
    job.status = "completed"
    job.result_text = result
    job.error_text = "provider failed\n  at call site"
    comms.record_outcome("child", "completed", result_text=result, error_text=job.error_text)
    fold.set_subagent_details(comms)
    settled = fold.projection.subagents[0]
    assert prompt_value == "first line second line"
    assert settled.prompt == prompt_value
    assert settled.result_text == "first line\n\nsecond line"
    assert settled.error_text == "provider failed\nat call site"
    assert calls == {"flat": 2, "multiline": 4}

    fold.set_subagent_details(comms)
    assert calls == {"flat": 2, "multiline": 4}

    # Whitespace/empty normalizer inputs retain their exact source distinctions;
    # a later source object, even if the compacted output is the same, is new work.
    whitespace = " \n  "
    comms._records["child"].prompt = whitespace
    job.result_text = whitespace
    job.error_text = ""
    comms.record_outcome("child", "completed", result_text=whitespace, error_text="")
    fold.set_subagent_details(comms)
    whitespace_row = fold.projection.subagents[0]
    assert whitespace_row.prompt == ""
    assert whitespace_row.result_text == ""
    assert whitespace_row.error_text == ""
    assert calls == {"flat": 3, "multiline": 6}

    # A node can outlive its lifecycle reader in compatibility facades. Clear
    # only terminal payload slots (the row's existing values remain untouched).
    real_roster_pass = comms.roster_pass
    current_pass = real_roster_pass()

    class MissingLifecyclePass:
        def roster(self) -> list[Any]:
            return []

        def lifecycles(self) -> dict[str, Any]:
            return {}

        def nodes(self) -> list[Any]:
            return current_pass.nodes()

        def job(self, job_id: str) -> Any:
            return current_pass.job(job_id)

    monkeypatch.setattr(comms, "roster_pass", lambda: MissingLifecyclePass())
    fold.set_subagent_details(comms)
    assert ("child", "prompt") in fold._subagent_compact_cache
    assert ("child", "result_text") not in fold._subagent_compact_cache
    assert ("child", "error_text") not in fold._subagent_compact_cache

    # When lifecycle data becomes available again, terminal outputs equal the
    # uncached normalizers and repopulate their slots.
    monkeypatch.setattr(comms, "roster_pass", real_roster_pass)
    fold.set_subagent_details(comms)
    assert fold.projection.subagents[0].result_text == ""
    assert fold.projection.subagents[0].error_text == ""
    assert calls == {"flat": 3, "multiline": 8}

    # Removing the registry record releases all field refs on the next pass.
    comms._records.pop("child")
    fold.set_subagent_details(comms)
    assert fold._subagent_compact_cache == {}
    assert len(fold.projection.subagents) == 1  # the row's legacy removal is unchanged


def _roster_with_todos(count: int) -> tuple[ProjectionFold, SubagentComms]:
    """A fold over ``count`` children: long prompts, one settled child, todos.

    The shape the frame cap actually meets on a deep roster — previews worth
    re-capping, and roster todos, which are the tier's real per-repaint work.
    """
    jobs = SimpleNamespace(rows={})

    class Jobs:
        def get(self, job_id: str) -> Any:
            return jobs.rows.get(job_id)

    comms = SubagentComms(cast(Session, cast(Any, SimpleNamespace(jobs=Jobs()))))
    for index in range(count):
        job_id = f"child-{index}"
        comms.record_launch(job_id, job_id, prompt=("preview line 工作项\n" * 20) + f"#{index}")
        jobs.rows[job_id] = SimpleNamespace(status="running", agent_role="coder", latest_details={})
    jobs.rows["child-1"].status = "completed"
    jobs.rows["child-1"].result_text = "settled result\nsecond line"
    comms.record_outcome("child-1", "completed", result_text=jobs.rows["child-1"].result_text)
    fold = make_fold()
    fold.set_subagent_details(comms)
    for index in range(count):
        fold.set_subagent_hydrated_details(
            f"child-{index}",
            [],
            [
                {
                    "name": "Verification",
                    "items": [
                        {
                            "text": f"todo {item} of child {index} " + "detail " * 90,
                            "status": "pending",
                            "reason": "reason " + "x" * 200,
                        }
                        for item in range(6)
                    ],
                }
            ],
        )
    return fold, comms


def _counted_compaction(
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, int]:
    """Count both normalizers BEFORE any memo is filled — see the test below."""
    import local_operator.mobile.projection as projection_module

    calls = {"flat": 0, "multiline": 0}
    compact = projection_module._compact
    compact_multiline = projection_module._compact_multiline

    def count_flat(text: str, limit: int) -> str:
        calls["flat"] += 1
        return compact(text, limit)

    def count_multiline(text: str, limit: int) -> str:
        calls["multiline"] += 1
        return compact_multiline(text, limit)

    monkeypatch.setattr(projection_module, "_compact", count_flat)
    monkeypatch.setattr(projection_module, "_compact_multiline", count_multiline)
    return calls


def _frame_row(data: dict[str, Any], job_id: str) -> dict[str, Any]:
    return next(row for row in data["subagents"] if row["job_id"] == job_id)


def _over_cap(projection: SessionProjection) -> int:
    """A cap the frame exceeds by roughly half, so the text tiers are reached.

    Self-scaling rather than a literal: where the tiers land is a property of
    the fixture's own size, and a literal would quietly stop exercising them the
    day that fixture changes.
    """
    from local_operator.mobile.projection import cap_projection_frame

    uncapped, degraded = cap_projection_frame(projection, cap_bytes=1_000_000_000)
    assert degraded is False
    return max(1, len(json.dumps(uncapped, sort_keys=True, ensure_ascii=False)) // 2)


def test_frame_cap_recaps_only_changed_sources_and_repeats_byte_for_byte(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An over-cap repaint re-caps what CHANGED, not what the roster holds.

    Tiers 1 and 1c run on every repaint that is over the soft cap (~30x/s while
    a turn streams), and ``_compact`` walks the whole source even when the cap
    keeps a fraction of it, so an unchanged roster used to re-derive every
    preview and every roster todo on every frame — measured at N=256 with a
    hydrated roster as 13,824 normalizer calls scanning 3.56 MB per frame.

    The memo may only skip work it would reproduce exactly, so the frames are
    compared as WHOLE dicts, not field by field.
    """
    from local_operator.mobile.projection import (
        FRAME_CAP_PROMPT_CHARS,
        _compact,
        cap_projection_frame,
    )

    # Counters go in FIRST: an entry keys on the normalizer OBJECT, so a swap
    # after a fold or a cap has run invalidates every entry it wrote by design.
    calls = _counted_compaction(monkeypatch)
    fold, comms = _roster_with_todos(8)
    projection = fold.projection

    # Cold, every source once. The fold compacts one prompt and two outcome
    # fields per child as the fixture builds; the cap then re-caps a prompt and
    # two outcome fields per row, plus three todo items x (text, reason).
    cap = _over_cap(projection)
    fold_flat, fold_multiline = 8, 8 * 2
    cap_flat, cap_multiline = 8 + 8 * 12, 8 * 2
    cold = {"flat": fold_flat + cap_flat, "multiline": fold_multiline + cap_multiline}

    first, degraded = cap_projection_frame(projection, cap_bytes=cap)
    assert degraded is True
    assert calls == cold

    second, degraded_again = cap_projection_frame(projection, cap_bytes=cap)
    assert calls == cold, "nothing changed, nothing re-capped"
    assert second == first
    assert degraded_again is degraded

    # ONE record's prompt replaced by a NEW object of a different length: two
    # sources to re-derive — one in the fold's own memo, one in the cap's — and
    # the published preview follows it.
    rewritten = ("rewritten prompt 工作项\n" * 12).strip()
    comms._records["child-2"].prompt = rewritten
    fold.set_subagent_details(comms)
    third, _ = cap_projection_frame(projection, cap_bytes=cap)
    assert calls == {"flat": cold["flat"] + 2, "multiline": cold["multiline"]}
    assert _frame_row(third, "child-2")["prompt"] == _compact(rewritten, FRAME_CAP_PROMPT_CHARS)
    assert _frame_row(third, "child-2")["prompt"] != _frame_row(second, "child-2")["prompt"]

    # Re-hydrating ONE row's todos replaces its item objects, so that row's
    # items are new work (6 items x text/reason) and the other seven rows are
    # not: the cost tracks the change, not the roster. The texts stay long
    # enough that the cap still needs tier 1c to fit, or the row's items would
    # simply not be reached.
    fold.set_subagent_hydrated_details(
        "child-3",
        [],
        [
            {
                "name": "Verification",
                "items": [
                    {
                        "text": f"rehydrated {item} " + "detail " * 90,
                        "status": "pending",
                        "reason": "r" * 200,
                    }
                    for item in range(6)
                ],
            }
        ],
    )
    before = dict(calls)
    fourth, _ = cap_projection_frame(projection, cap_bytes=cap)
    assert calls == {"flat": before["flat"] + 12, "multiline": before["multiline"]}
    assert _frame_row(fourth, "child-3")["todos"][0]["items"][0]["text"].startswith("rehydrated 0 ")

    # A gate that skipped the normalizer whenever the value was already SHORT
    # would republish this raw double space: the cap still normalises it, and
    # the reuse path must not turn that into a second frame's work either.
    projection.subagents[0].prompt = "double  space\ttext"
    fifth, _ = cap_projection_frame(projection, cap_bytes=cap)
    short_row = _frame_row(fifth, projection.subagents[0].job_id)
    assert short_row["prompt"] == "double space text"
    before = dict(calls)
    cap_projection_frame(projection, cap_bytes=cap)
    assert calls == before


def test_frame_cap_memo_is_slotted_per_row_and_releases_departed_rows() -> None:
    """Bounded by the roster the frame publishes: one slot per row, and freed."""
    from local_operator.mobile.projection import cap_projection_frame

    fold, _comms = _roster_with_todos(4)
    projection = fold.projection
    cap = _over_cap(projection)
    cap_projection_frame(projection, cap_bytes=cap)
    memo = projection._frame_cap_memo

    assert set(memo) == {row.job_id for row in projection.subagents}
    # Per row: three text fields plus text/reason for each of its six items.
    assert {len(slot) for slot in memo.values()} == {3 + 2 * 6}

    # A projection that publishes a SHORTER roster than the last capped frame
    # releases the departed row's slot, which is what keeps the cache bounded
    # by the roster rather than by every child it has ever carried.
    departed = projection.subagents.pop()
    cap_projection_frame(projection, cap_bytes=cap)
    assert departed.job_id not in memo
    assert set(memo) == {row.job_id for row in projection.subagents}


def _memo_source_bytes(memo: dict[str, dict[Any, Any]], live: set[str]) -> int:
    """Bytes of source text the memo pins for rows the roster no longer carries.

    Superseded SOURCES are the whole of what the memo holds — the entry keeps the
    row's own preview/result/reason objects alive, not copies of any frame — so
    this is the quantity review round 1 and QA round 1 both measured on their own
    fixtures, quoted here in the bytes they measured (1,694,671 B for a 32 -> 3
    row shrink, 18,409,240 B at 256 x 25).

    ENCODED rather than ``len(str)``, and that is not cosmetic on this fixture:
    ``len`` is CHARACTERS, every prompt here ends in CJK (``工作项``), and
    measured with the memo filled at 32 rows the same 480 pinned sources are
    **175,284 characters against 179,124 bytes** — 32 of the 480 carrying the
    non-ASCII preview. The name, this docstring and the figures cited above are
    all bytes, so the sum has to be too (review round 2 on this PR, R2-3).

    Both callers assert ``== 0``, so no caller depends on the unit — only on the
    release being total.
    """
    return sum(
        len(entry[0].encode("utf-8"))
        for row_id, row_memo in memo.items()
        if row_id not in live
        for entry in row_memo.values()
    )


def test_frame_cap_memo_is_released_by_a_frame_that_comes_in_under_the_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R1-1: the release keys on the PUBLISHED ROSTER, never on a tier having run.

    The frame that most needs the release is the one that just shrank a roster —
    and that frame is the SMALLER one, so it can land under the cap and return
    before a tier runs. That is exactly where the release used to live, which is
    why the slots of every departed row stayed pinned: 1,694,671 B measured on a
    32 -> 3 row shrink with the frame under the cap, and 18,409,240 B at 256 rows
    x 25 todos (review round 1 R1-1; QA round 1 section 5, byte figures).
    """
    from local_operator.mobile.projection import (
        PROJECTION_FRAME_SOFT_CAP_BYTES,
        cap_projection_frame,
    )

    fold, _comms = _roster_with_todos(32)
    projection = fold.projection
    memo = projection._frame_cap_memo
    calls = _counted_compaction(monkeypatch)
    cap_projection_frame(projection, cap_bytes=_over_cap(projection))
    assert len(memo) == 32
    live = {row.job_id for row in projection.subagents}
    assert _memo_source_bytes(memo, live) == 0

    while len(projection.subagents) > 3:
        projection.subagents.pop()
    shrunk_live = {row.job_id for row in projection.subagents}
    before = dict(calls)

    frame, degraded = cap_projection_frame(projection, cap_bytes=PROJECTION_FRAME_SOFT_CAP_BYTES)

    # The cell has to be the UNDER-cap one or it would not reproduce R1-1 at all:
    # no tier ran on this push, which is precisely why the old release site —
    # inside tier 1 — was never reached for it.
    assert degraded is False
    assert calls == before, "no tier ran on the shrunken frame"
    assert len(frame["subagents"]) == 3
    assert set(memo) == shrunk_live
    assert _memo_source_bytes(memo, shrunk_live) == 0
    assert sum(len(row_memo) for row_memo in memo.values()) < 32 * (3 + 2 * 6)


def test_the_memo_source_figure_counts_bytes_and_not_characters() -> None:
    """R2-3: the name, the docstring and the figures cited from it are all bytes.

    ``len(str)`` is CHARACTERS, and this fixture's prompts carry CJK, so the two
    units genuinely diverge: measured with the memo filled at 32 rows, the same
    480 pinned sources are 175,284 characters against 179,124 bytes, 32 of the
    480 being the non-ASCII preview. A helper that summed characters while
    reporting a byte figure would be quoting a quantity it never measured.
    """
    source = "工作项" * 1000
    entry = (source, 10, lambda text, limit: text, source)
    memo: dict[str, dict[Any, Any]] = {"departed": {"prompt": entry}}

    assert len(source.encode("utf-8")) > len(source)
    assert _memo_source_bytes(memo, set()) == len(source.encode("utf-8"))


def test_frame_cap_memo_is_reduced_to_the_shape_a_row_still_publishes() -> None:
    """A LIVE row's superseded slots are released too, not only a departed row's.

    Review round 1 measured a row grown to 40 items and then shrunk to 1 keeping
    all 89 of its slots (``3 + 2 x 40``), because entries are replaced in place
    and nothing dropped the ones the row had shed. What the memo holds per row is
    now the shape that row publishes — its three previews plus two slots per todo
    item it still carries — and nothing else.
    """
    from local_operator.mobile.projection import cap_projection_frame

    fold, _comms = _roster_with_todos(2)
    projection = fold.projection
    memo = projection._frame_cap_memo
    cap = _over_cap(projection)
    cap_projection_frame(projection, cap_bytes=cap)
    assert len(memo["child-0"]) == 3 + 2 * 6

    def hydrate(items: int) -> None:
        fold.set_subagent_hydrated_details(
            "child-0",
            [],
            [
                {
                    "name": "Verification",
                    "items": [
                        {
                            "text": f"grown {item} " + "detail " * 90,
                            "status": "pending",
                            "reason": "reason " + "x" * 200,
                        }
                        for item in range(items)
                    ],
                }
            ],
        )

    hydrate(40)
    cap_projection_frame(projection, cap_bytes=cap)
    assert len(memo["child-0"]) == 3 + 2 * 40

    hydrate(1)
    cap_projection_frame(projection, cap_bytes=cap)
    assert len(memo["child-0"]) == 3 + 2 * 1
    # The other row is untouched: the release is per row, not a reset.
    assert len(memo["child-1"]) == 3 + 2 * 6


def test_a_phase_reshape_costs_the_frame_a_sweep_and_not_a_grown_memo() -> None:
    """R2-2: the per-row bound is ``previews + 4 x``, and the envelope is ATTAINED.

    The reconcile's sweep test is a ``len()`` comparison taken BEFORE the tiers,
    against the shape the row is publishing. A row whose item COUNT is unchanged
    and whose ``(phase, item)`` POSITIONS moved passes it and then adds the new
    positions' keys, so the honest bound after any frame is ``previews + 4 x``
    rather than the ``+ 2 x`` the docstring used to claim (review round 2 on this
    PR, R2-2). Pinned here on this file's fixture, one row of six items, where
    ``previews + 2 x`` is 15 and ``previews + 4 x`` is 27:

    * ``[6] -> [6]`` — nothing moved, so nothing new: ``15 -> 15``.
    * ``[6] -> [3, 3]`` — three items moved: ``15 -> 21``.
    * ``[6] -> [0, 6]`` — no old position survives, because a leading empty phase
      is published rather than merged away, so the bound is reached: ``15 -> 27``.

    Each peak is one frame wide — the NEXT frame sweeps back to ``15`` — which is
    why the wider bound is documented rather than enforced in the code.
    """
    from local_operator.mobile.projection import cap_projection_frame

    def phases(shape: list[int]) -> list[dict[str, Any]]:
        return [
            {
                "name": f"Phase {index}",
                "items": [
                    {
                        "text": f"todo {index}.{item} " + "detail " * 90,
                        "status": "pending",
                        "reason": "reason " + "x" * 200,
                    }
                    for item in range(count)
                ],
            }
            for index, count in enumerate(shape)
        ]

    def reshape_frame(before: list[int], after: list[int]) -> tuple[int, int, int]:
        """``(slots before the reshaping frame, its peak, the next frame)``.

        A FRESH fixture per pair, because the peak depends on the positions the
        row was holding when the frame began — the sweep the previous frame left
        behind is what decides how many of this frame's keys are new.
        """
        fold, _comms = _roster_with_todos(2)
        projection = fold.projection
        memo = projection._frame_cap_memo
        cap = _over_cap(projection)
        cap_projection_frame(projection, cap_bytes=cap)
        fold.set_subagent_hydrated_details("child-0", [], phases(before))
        cap_projection_frame(projection, cap_bytes=cap)
        before_slots = len(memo["child-0"])
        fold.set_subagent_hydrated_details("child-0", [], phases(after))
        cap_projection_frame(projection, cap_bytes=cap)
        peak = len(memo["child-0"])
        cap_projection_frame(projection, cap_bytes=cap)
        # The sibling is never reshaped, so it stays on the settled shape.
        assert len(memo["child-1"]) == 3 + 2 * 6
        return before_slots, peak, len(memo["child-0"])

    two_x = 3 + 2 * 6
    # Nothing moved, so no key is added: the frame is a pure hit.
    assert reshape_frame([6], [6]) == (two_x, two_x, two_x)
    # Three items move to positions the row had nothing at. The count is
    # unchanged, so the frame's own sweep test passes and the keys land on top.
    assert reshape_frame([6], [3, 3]) == (two_x, two_x + 2 * 3, two_x)
    # No old position survives — a leading empty phase is published rather than
    # merged away — so this is the bound itself, not a step toward it.
    assert reshape_frame([6], [0, 6]) == (two_x, 3 + 4 * 6, two_x)


def test_nested_subagent_completion_refreshes_selected_detail() -> None:
    """A nested row has no root lifecycle event to settle its phone detail."""

    job = SimpleNamespace(
        status="running",
        agent_role="coder",
        model_label="test/running",
        latest_details={"progress": "working"},
        result_text=None,
        error_text=None,
    )
    session = SimpleNamespace(jobs=SimpleNamespace(get=lambda job_id: job))
    comms = SubagentComms(cast(Session, cast(Any, session)))
    comms.record_launch("parent", "parent")
    comms.record_launch("nested", "nested", parent_job_id="parent")
    fold = make_fold()

    fold.set_subagent_details(comms)
    selected = {row.job_id: row for row in fold.projection.subagents}["nested"]
    assert (selected.status, selected.progress, selected.activity) == (
        "running",
        "working",
        "working",
    )

    job.status = "completed"
    job.model_label = "test/completed"
    job.latest_details = {}
    job.result_text = "finished result"
    fold.set_subagent_details(comms)

    selected = {row["job_id"]: row for row in fold.projection.to_json()["subagents"]}["nested"]
    assert selected["status"] == "completed"
    assert selected["model_label"] == "test/completed"
    assert selected["result_text"] == "finished result"
    assert selected["error_text"] == ""
    assert selected["progress"] == ""
    assert selected["activity"] == ""


@pytest.mark.parametrize(
    ("status", "result_text", "error_text"),
    [
        ("completed", "durable completed result", None),
        ("failed", None, "provider failed; retry from the parent"),
    ],
)
def test_swept_nested_outcome_survives_fresh_projection_and_reconnect(
    status: str, result_text: str | None, error_text: str | None
) -> None:
    """The comms record is the only lifecycle source after manager retention."""

    class Jobs:
        def __init__(self) -> None:
            self.rows = {
                "nested": SimpleNamespace(
                    status="running",
                    agent_role="coder",
                    model_label="test/model",
                    latest_details={"progress": "stale progress"},
                    result_text=None,
                    error_text=None,
                )
            }

        def get(self, job_id: str):
            return self.rows.get(job_id)

    session = SimpleNamespace(jobs=Jobs())
    comms = SubagentComms(cast(Session, cast(Any, session)))
    comms.record_launch("parent", "parent")
    comms.record_launch("nested", "nested", parent_job_id="parent")
    fold = make_fold()
    fold.set_subagent_details(comms)
    assert {row.job_id: row for row in fold.projection.subagents}["nested"].activity == (
        "stale progress"
    )

    comms.record_outcome("nested", status, error_text=error_text, result_text=result_text)
    del session.jobs.rows["nested"]

    # Refreshing the selected projection must clear stale live activity, and a
    # brand-new fold models the first SSE snapshot after a reconnect.
    fold.set_subagent_details(comms)
    reconnect = make_fold()
    reconnect.set_subagent_details(comms)
    for projection in (fold.projection, reconnect.projection):
        selected = {row.job_id: row for row in projection.subagents}["nested"]
        assert selected.status == status
        assert selected.result_text == (result_text or "")
        assert selected.error_text == (error_text or "")
        assert selected.progress == ""
        assert selected.activity == ""


@pytest.mark.parametrize(
    "parents",
    [
        {"a": "a"},
        {"a": "b", "b": "a"},
    ],
)
def test_subagent_metadata_projection_tolerates_legacy_parent_cycles(
    parents,
) -> None:  # noqa: ANN001
    session = SimpleNamespace(jobs=SimpleNamespace(get=lambda job_id: None))
    comms = SubagentComms(cast(Session, cast(Any, session)))
    for job_id, parent_id in parents.items():
        comms.record_launch(job_id, job_id, parent_job_id=parent_id)
    fold = make_fold()
    fold.set_subagent_details(comms)
    assert {row.job_id for row in fold.projection.subagents} == set(parents)


def test_subagent_metadata_projection_never_constructs_transcript(monkeypatch) -> None:
    """The ordinary event path must remain memory-only regardless of child count."""
    session = SimpleNamespace(jobs=SimpleNamespace(get=lambda job_id: None))
    comms = SubagentComms(cast(Session, cast(Any, session)))
    for index in range(75):
        comms.record_launch(f"child-{index}", f"child {index}")

    class ForbiddenTranscript:
        def __init__(self, *args, **kwargs) -> None:  # noqa: ANN002, ANN003
            raise AssertionError("metadata projection opened a child transcript")

    monkeypatch.setattr("local_operator.session.transcript.Transcript", ForbiddenTranscript)
    fold = make_fold()
    for _ in range(100):
        fold.set_subagent_details(comms)
    assert len(fold.projection.subagents) == 75


def test_hydrated_subagent_details_never_place_transcript_on_the_wire() -> None:
    """A subagent's transcript is fetched lazily, never carried in the fold.

    Embedding even a tail-capped child transcript per subagent pushed the
    full-repaint projection past the daemon's 1 MB control-frame limit, so every
    push was dropped as oversized and the phone fell back to the stale durable
    fold. ``set_subagent_hydrated_details`` must therefore land todos (small,
    needed for the live working line) while leaving ``row.transcript`` empty; the
    transcript is served on demand from the child-history endpoint instead.
    """
    from local_operator.mobile.types import TranscriptEntry

    session = SimpleNamespace(jobs=SimpleNamespace(get=lambda job_id: None))
    comms = SubagentComms(cast(Session, cast(Any, session)))
    comms.record_launch("child", "child")
    fold = make_fold()
    fold.set_subagent_details(comms)

    heavy = [
        TranscriptEntry(id=f"row-{i}", kind="assistant", text="x" * 4096)
        for i in range(PROJECTION_TRANSCRIPT_LIMIT * 2)
    ]
    assert fold.set_subagent_hydrated_details(
        "child", heavy, [{"text": "verify", "status": "pending"}]
    )
    row = fold._subagents["child"]
    assert row.transcript == []
    assert row.todos and row.todos[0].items[0].text == "verify"
    # The serialized wire frame must contain no subagent transcript entries.
    wire = fold.projection.to_json()
    assert all(sub["transcript"] == [] for sub in wire["subagents"])


def test_live_fold_bounds_subagent_prompt_and_outcome_on_the_wire() -> None:
    """Uncapped prompt/result text re-wedges the frame the transcript cap saved.

    The list projection is a full repaint pushed ~30x/s and every subagent row
    rides in it, so uncapped prompt/result/error text scales the frame with
    roster depth: a power-user session at 80+ subagents put hundreds of KB of
    prompt text into one frame, back toward the 1 MB control-frame cap. The row
    only needs a preview; the full text is retained by the daemon and served
    through getSubagentDetail. This pins the wire bounds so the regression cannot
    silently return.
    """
    from local_operator.mobile.projection import (
        SUBAGENT_OUTCOME_CHARS,
        SUBAGENT_PROMPT_PREVIEW_CHARS,
    )

    session = SimpleNamespace(jobs=SimpleNamespace(get=lambda job_id: None))
    comms = SubagentComms(cast(Session, cast(Any, session)))
    comms.record_launch("child", "child", prompt="P" * 50_000)
    comms.record_outcome("child", "completed", result_text="R" * 50_000)
    fold = make_fold()
    fold.set_subagent_details(comms)

    wire_row = fold.projection.to_json()["subagents"][0]
    assert len(wire_row["prompt"]) <= SUBAGENT_PROMPT_PREVIEW_CHARS
    assert len(wire_row["result_text"]) <= SUBAGENT_OUTCOME_CHARS
    # An empty error field stays empty (a cap must not manufacture a placeholder).
    assert wire_row["error_text"] == ""


#: Production-shaped job ids: 12 hex chars, as ``uuid4().hex[:12]`` builds them.
#: The LENGTH is load-bearing — ``peer_ids`` costs ~16 bytes per sibling id on
#: the wire, so a 256-wide group of this shape crosses the 1 MiB line limit
#: while the same group with ``child-0``-style ids stays ~100 KB under it.
_SIBLING_ID_HEX = 12


def _flat_roster_fold(width: int) -> ProjectionFold:
    """A flat sibling group folded by the REAL roster path.

    Every child sits under one parent (``parent_job_id: None``), which is the
    production shape — 256 parallel eval children — and the one that makes
    ``peer_ids`` O(n^2): each row lists every sibling but itself.
    """
    session = SimpleNamespace(jobs=SimpleNamespace(get=lambda job_id: None))
    comms = SubagentComms(cast(Session, cast(Any, session)))
    for index in range(width):
        comms.record_launch(
            f"{index:0{_SIBLING_ID_HEX}x}",
            f"osworld-eval-{index}",
            prompt="Analyse the episode and click the correct element " * 4,
        )
    fold = make_fold()
    fold.set_subagent_details(comms)
    for row in fold.projection.subagents:
        row.result_text = "observed the agent fail to click the correct element " * 4
    return fold


def _projection_line(data: dict[str, Any]) -> int:
    """Exactly what the socket writes for a projection frame."""
    return len(json.dumps({"op": "projection", "data": data}).encode()) + 1


@pytest.mark.parametrize("width", [1, 50, 250, 1000])
def test_a_wide_sibling_group_cannot_make_the_projection_unreadable(width: int) -> None:
    """The cap's CONTRACT, at every roster width that matters.

    ``cap_projection_frame`` is a soft cap: it degrades optional tiers and may
    still return an over-limit payload, which the socket then writes raw. The
    welcome projection is therefore the one frame family that could make a
    session unopenable by ANY viewer — the client's ``readline`` raises over the
    same 1 MiB, its pump dies, and every retry dies the same way. This pins the
    contract structurally (the frame the send path would report as oversize is
    None) rather than with a byte ceiling, so it stays true whatever the row
    payload happens to weigh.
    """
    from local_operator.mobile.projection import (
        FRAME_CAP_DERIVED_ROSTER_FIELDS,
        cap_projection_frame,
    )
    from local_operator.session.frontend_state import oversized_frame_report
    from local_operator.session.runtime.server import _MAX_LINE_BYTES

    fold = _flat_roster_fold(width)
    data, _degraded = cap_projection_frame(fold.projection)

    assert oversized_frame_report({"op": "projection", "data": data}, _MAX_LINE_BYTES) is None

    rows = data["subagents"]
    assert rows
    # ``parent_job_id`` is what every shed field can be REBUILT from, so it must
    # survive on every row no matter which tier fired (the canonical side
    # reasons the same way, and the phone normalises an absent list as empty).
    assert all("parent_job_id" in row for row in rows)
    # The derived graph is shed ALL OR NOTHING per frame: a half-shed roster
    # would leave a reader unable to tell "no peers" from "not carried".
    for field in FRAME_CAP_DERIVED_ROSTER_FIELDS:
        carried = {bool(row.get(field)) for row in rows}
        assert len(carried) == 1, f"{field} was shed for only some rows"


def test_the_derived_roster_graph_is_what_fits_a_cliff_width_roster() -> None:
    """256 flat siblings: the frame production could not send, and what fixed it.

    The tiers that existed before this shed only TEXT, and none of them can
    touch the field that actually grows this frame: ``peer_ids`` is every
    sibling's job id, so a flat group of width n costs O(n^2). At production
    width the derived graph alone is ~1 MB against a 1 MiB line limit, which is
    why the cap's own "the control socket will drop it" warning (30,839 lines
    across five sessions) was followed by an unreadable write.
    """
    from local_operator.mobile.projection import cap_projection_frame
    from local_operator.session.runtime.server import _MAX_LINE_BYTES

    fold = _flat_roster_fold(256)
    naive = _projection_line(fold.projection.to_json())
    derived = sum(len(str(list(row.peer_ids)).encode()) for row in fold.projection.subagents)
    assert naive > _MAX_LINE_BYTES, (
        f"the fixture no longer reproduces the unreadable welcome: {naive:,} B is "
        f"inside the {_MAX_LINE_BYTES:,} B limit"
    )
    assert derived > 1_000_000, (
        "the fixture no longer reproduces WHY it was fatal: without an O(n^2) "
        f"derived graph ({derived:,} B here) the text tiers could have fitted it"
    )

    data, degraded = cap_projection_frame(fold.projection)
    rows = data["subagents"]
    assert degraded is True
    assert len(rows) == 256, "the shed tier must shed fields, not children"
    assert all(row.get("peer_ids") == [] for row in rows)
    assert all(row.get("child_ids") == [] for row in rows)
    assert all(row.get("ancestor_ids") == [] for row in rows)
    assert all(row.get("ancestors") == [] for row in rows)
    assert all("parent_job_id" in row for row in rows)
    assert _projection_line(data) <= _MAX_LINE_BYTES
    # Nothing else was spent to get there: the row TEXT is still the reader's.
    assert all(row["label"] for row in rows)


def test_a_wide_roster_never_costs_the_transcript() -> None:
    """A 256-wide flat roster: shed the DERIVED graph, never the reader's messages.

    ``peer_ids`` is every sibling's job id, so a flat group of width n costs
    O(n^2) — measured on this fixture: 1,044,992 B of a 1,396,444 B frame
    (74.8%). While that graph was shed AFTER the transcript tiers, the cap spent
    the transcript first (text floored to 200 chars, tail cut to 16 rows) and
    dropped the graph anyway, so a frame that would have fitted with every row
    and character intact reached the phone cut short. Every field in it is a
    pure derivation of ``parent_job_id`` (kept on every row), which is what
    makes it the right thing to give up when that alone buys the frame.

    256 is ``SubagentComms.MAX_RECORDS``: a wider request is clamped by the
    fold, so a larger number here would only rename the same fixture.
    """
    from local_operator.mobile.projection import cap_projection_frame
    from local_operator.mobile.types import TranscriptEntry
    from local_operator.session.runtime.server import _MAX_LINE_BYTES

    fold = _flat_roster_fold(256)
    fold.projection.transcript = [
        TranscriptEntry(id="opener", kind="user", text="open the conversation"),
        *[
            TranscriptEntry(id=f"answer-{index}", kind="assistant", text="evidence " * 160)
            for index in range(PROJECTION_TRANSCRIPT_LIMIT - 1)
        ],
    ]

    data, degraded = cap_projection_frame(fold.projection)

    assert degraded is True
    assert all(
        row.get("peer_ids") == [] for row in data["subagents"]
    ), "the derivable graph has to be shed to fit a 256-wide roster"
    assert all("parent_job_id" in row for row in data["subagents"])
    assert (
        len(data["transcript"]) == PROJECTION_TRANSCRIPT_LIMIT
    ), "the cap cut the reader's rows to make room for a field it then dropped"
    assert not any(
        str(row.get("text") or "").endswith("…") for row in data["transcript"]
    ), "a message was truncated to fit a field it then dropped"
    assert all(row.get("text_complete") is True for row in data["transcript"])
    assert len(data["transcript"][0]["text"]) == len(
        "open the conversation"
    ), "the opening row is the one row the phone must always read in full"
    assert (
        len(json.dumps({"op": "projection", "data": data}).encode()) <= 700_000
    ), "the transcript survived by spending a different field, not by breaking the cap"
    assert len(json.dumps({"op": "projection", "data": data}).encode()) < _MAX_LINE_BYTES


def test_a_small_rosters_graph_is_not_spent_to_save_a_transcript() -> None:
    """A graph worth a few hundred bytes must not be shed before the cheap tiers.

    Shed FIRST and unconditionally, the graph left the Agents sheet for nothing
    whenever the frame was over the cap for a different reason: the sheet reads
    ``peer_ids``/``ancestor_ids`` and nothing on the client rebuilds them. The
    tier is now gated on ``total - derived <= cap`` — it fires only when the
    graph alone is the whole fix. Here the transcript's expand payloads are the
    weight, so tier 3 fits the frame and the roster keeps its edges.
    """
    from local_operator.mobile.projection import cap_projection_frame
    from local_operator.mobile.types import TranscriptEntry

    fold = _flat_roster_fold(5)
    fold.projection.transcript = [
        TranscriptEntry(id="opener", kind="user", text="open the conversation"),
        *[
            TranscriptEntry(
                id=f"answer-{index}",
                kind="assistant",
                text="short answer",
                details={"expanded": "x" * 12_000},
            )
            for index in range(PROJECTION_TRANSCRIPT_LIMIT - 1)
        ],
    ]

    data, degraded = cap_projection_frame(fold.projection)

    assert degraded is True
    assert any(
        row.get("peer_ids") for row in data["subagents"]
    ), "a five-child graph cannot buy this frame; shedding it only costs the sheet"
    assert all(
        row.get("details") == {} for row in data["transcript"]
    ), "the expand payload is the cheaper thing to spend"
    assert len(data["transcript"]) == PROJECTION_TRANSCRIPT_LIMIT
    assert len(json.dumps({"op": "projection", "data": data}).encode()) <= 700_000


def test_the_text_tier_never_walks_the_answer_down_to_the_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cap may spend tool output to fit a frame; the ANSWER is not spent.

    The text tier is the last one, and it walks ``text``/``summary``/``error``
    down from ``FRAME_CAP_ENTRY_TEXT_CHARS`` to ``FRAME_CAP_ENTRY_TEXT_FLOOR``.
    It used to treat an answer exactly like a tool result, so two messages of
    3,012 and 1,842 source characters crossed to the phone as 200-character
    rows ending in a "…" — reproduced over a real session, where the phone's
    rendering matched the frame character for character — and nothing could get
    the text back: the flag is not a recovery path (its only reader, the
    peer-cycle restore predicate, refuses a drill-in over a clipped row) and
    nothing re-fetches the row.

    The walk usually cannot even buy the frame it is spent for. The tail floor
    keeps at most ``FRAME_CAP_TRANSCRIPT_FLOOR`` rows, so 4,000 ASCII chars/row
    is ~64 KB of a 700 KB budget. This fixture is sized (``asks``, which no tier
    bounds, plus a ``cap_bytes`` just above what the floor reaches) so the tool
    and notice walk reaches its floor and FITS there, and both behaviours are
    visible side by side: the answer stops at its first bound, while the
    notice's text and the tool rows' summary/error go all the way down. A frame
    that does not fit even then is the next test's case.
    """
    import local_operator.mobile.projection as projection_module
    from local_operator.mobile.projection import (
        FRAME_CAP_ENTRY_TEXT_CHARS,
        FRAME_CAP_ENTRY_TEXT_FLOOR,
        FRAME_CAP_TRANSCRIPT_FLOOR,
        cap_projection_frame,
    )
    from local_operator.mobile.types import (
        PendingAskWire,
        SessionProjection,
        TranscriptEntry,
    )

    projection = SessionProjection(session_id="s1", pid=1, kind="tui")
    projection.transcript = [
        TranscriptEntry(id="opener", kind="user", text="open the conversation"),
        # The long answer: 12,000 source characters, three times the first bound.
        TranscriptEntry(id="answer", kind="assistant", text="A" * 12_000),
        # The REPRO length: one of the two messages that reached a phone as 200
        # characters. It is under the first bound, so it must not move at all.
        TranscriptEntry(id="short-answer", kind="assistant", text="B" * 3_012),
        # A notice is prose the tier may still spend: its text walks.
        TranscriptEntry(id="notice", kind="notice", text="N" * 50_000),
        # A tool row's payload lives in ``summary`` (the args line) and
        # ``error``; its ``text`` is empty, and its output is ``details``,
        # which tier 3 drops before this tier runs.
        *[
            TranscriptEntry(
                id=f"tool-{index}",
                kind="tool",
                summary="S" * 50_000,
                error="E" * 50_000,
                tool_name="bash",
            )
            for index in range(12)
        ],
    ]
    projection.asks = [
        PendingAskWire(
            ask_id="a1",
            questions=[{"qid": f"q{index}", "question": "Q" * 225_000} for index in range(3)],
        )
    ]

    # Spy on the normalizer to pin WHICH bounds the tier asked for, per source
    # text: the answer must be asked exactly once, tool output once per step.
    calls: list[tuple[int, int]] = []
    real_compact_multiline = projection_module._compact_multiline

    def spy(text: str, limit: int) -> str:
        calls.append((len(text), limit))
        return real_compact_multiline(text, limit)

    monkeypatch.setattr(projection_module, "_compact_multiline", spy)

    # 693,000 sits between what the floor reaches (692,780) and what the 250
    # step reaches (694,030): the walk must go to the floor to fit.
    data, degraded = cap_projection_frame(projection, cap_bytes=693_000)

    assert degraded is True
    assert len(json.dumps({"op": "projection", "data": data}).encode()) <= 693_000
    rows = {row["id"]: row for row in data["transcript"]}
    assert len(rows) == FRAME_CAP_TRANSCRIPT_FLOOR, "the tail was already at its floor"

    # The answer keeps its first bound and says so, instead of becoming a
    # 200-character stub.
    answer = rows["answer"]
    assert len(answer["text"]) == FRAME_CAP_ENTRY_TEXT_CHARS
    assert answer["text"].endswith("…")
    assert answer["text_complete"] is False, "a clipped answer must not claim completeness"
    assert answer["kind"] == "assistant"

    # The repro row fits inside the bound, so it is untouched — and, being
    # whole, it reports complete.
    repro = rows["short-answer"]
    assert len(repro["text"]) == 3_012
    assert repro["text_complete"] is True

    # Tool output is still the tier's spending money: floored, and its text
    # (none of it here) untouched. The notice walks with it.
    assert len(rows["notice"]["text"]) == FRAME_CAP_ENTRY_TEXT_FLOOR
    assert rows["notice"]["text_complete"] is False
    for index in range(12):
        tool_row = rows[f"tool-{index}"]
        assert len(tool_row["summary"]) == FRAME_CAP_ENTRY_TEXT_FLOOR
        assert len(tool_row["error"]) == FRAME_CAP_ENTRY_TEXT_FLOOR
        assert tool_row["text"] == "", "a tool row carries no answer text to clip"

    # The opener is under every bound, so it never moves either.
    assert rows["opener"]["text"] == "open the conversation"
    assert rows["opener"]["text_complete"] is True

    # WHICH bounds were asked for. The answer's source text is normalised
    # EXACTLY ONCE, at the first bound; the notice's text and the tool rows'
    # summary/error are walked four times each (the ladder from the first bound
    # to the floor) and reach the floor. The rows already inside a bound are
    # never normalised at all.
    limits = [limit for _length, limit in calls]
    assert [limit for length, limit in calls if length == 12_000] == [
        FRAME_CAP_ENTRY_TEXT_CHARS
    ], "the answer was walked down after its first bound"
    assert len(limits) == 1 + 25 * 4, (
        "one answer pass plus four spendable passes (one notice text and twelve "
        "tool rows x summary/error)"
    )
    assert min(limits) == FRAME_CAP_ENTRY_TEXT_FLOOR, "output stopped above the floor"
    assert not any(
        length in (3_012, 21) for length, _limit in calls
    ), "a row already inside the bound must be skipped, not rewritten"


def test_the_answers_walk_too_when_sparing_them_would_drop_the_frame(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Sparing the answer must never cost the frame: a frame over the cap is lost.

    The daemon's reader drops a frame still over the cap whole, so a repaint the
    old walk kept and this tier lost would be a worse outcome than a clipped
    answer. The ~64 KB the first bound costs is ASCII: JSON-escaped, an emoji is
    12 bytes, so thirty answers of 6,000 emoji beside an unbounded ``asks``
    question stayed at 1,055,583 bytes with the answers held at 4,000 characters,
    where the old walk fit them at 515,476. The answers are therefore spared
    FIRST and walked only when everything else is already at its floor and the
    frame is still over the cap.
    """
    import logging

    from local_operator.mobile.projection import (
        FRAME_CAP_ENTRY_TEXT_CHARS,
        FRAME_CAP_ENTRY_TEXT_FLOOR,
        PROJECTION_FRAME_SOFT_CAP_BYTES,
        cap_projection_frame,
    )
    from local_operator.mobile.types import (
        PendingAskWire,
        SessionProjection,
        TranscriptEntry,
    )

    projection = SessionProjection(session_id="s1", pid=1, kind="tui")
    projection.transcript = [
        TranscriptEntry(id="opener", kind="user", text="open the conversation"),
        *[
            TranscriptEntry(id=f"answer-{index}", kind="assistant", text="\U0001f600" * 6_000)
            for index in range(30)
        ],
    ]
    projection.asks = [
        PendingAskWire(ask_id="a1", questions=[{"qid": "q0", "question": "Q" * 330_000}])
    ]

    with caplog.at_level(logging.WARNING):
        data, degraded = cap_projection_frame(projection)

    assert degraded is True
    size = len(json.dumps({"op": "projection", "data": data}).encode())
    assert size <= PROJECTION_FRAME_SOFT_CAP_BYTES, "the frame the old walk kept was lost"
    assert not [r for r in caplog.records if "after every degradation tier" in r.getMessage()]
    answers = [row for row in data["transcript"] if row["kind"] == "assistant"]
    assert answers and all(row["text_complete"] is False for row in answers)
    longest = max(len(row["text"]) for row in answers)
    assert (
        FRAME_CAP_ENTRY_TEXT_FLOOR < longest < FRAME_CAP_ENTRY_TEXT_CHARS
    ), "the answers walk only as far as the frame needs, not straight to the floor"
    assert data["transcript"][0]["text"] == "open the conversation"


def test_a_text_heavy_frame_still_fits_with_the_answer_at_its_bound() -> None:
    """The exemption must not switch the tier off: text-heavy frames still fit.

    Row payload IS the weight here — twelve tool rows of 50,000-character
    ``summary`` plus 50,000-character ``error``, a 1.2 MB frame. The tier's
    first pass (answers bounded once, tool payload at 4,000) is what brings it
    under the cap, and nothing else is spent: the tail is already at its floor
    and no row is dropped.
    """
    from local_operator.mobile.projection import (
        FRAME_CAP_ENTRY_TEXT_CHARS,
        PROJECTION_FRAME_SOFT_CAP_BYTES,
        cap_projection_frame,
    )
    from local_operator.mobile.types import SessionProjection, TranscriptEntry

    projection = SessionProjection(session_id="s1", pid=1, kind="tui")
    projection.transcript = [
        TranscriptEntry(id="opener", kind="user", text="open the conversation"),
        TranscriptEntry(id="answer", kind="assistant", text="A" * 12_000),
        TranscriptEntry(id="short-answer", kind="assistant", text="B" * 3_012),
        *[
            TranscriptEntry(
                id=f"tool-{index}",
                kind="tool",
                summary="S" * 50_000,
                error="E" * 50_000,
                tool_name="bash",
            )
            for index in range(12)
        ],
    ]

    data, degraded = cap_projection_frame(projection)

    assert degraded is True
    size = len(json.dumps({"op": "projection", "data": data}).encode())
    assert size <= PROJECTION_FRAME_SOFT_CAP_BYTES
    assert len(data["transcript"]) == 15, "the tail floor already held every row"

    rows = {row["id"]: row for row in data["transcript"]}
    assert len(rows["answer"]["text"]) == FRAME_CAP_ENTRY_TEXT_CHARS
    assert rows["answer"]["text_complete"] is False
    assert len(rows["short-answer"]["text"]) == 3_012
    assert rows["short-answer"]["text_complete"] is True
    assert rows["opener"]["text"] == "open the conversation"
    assert rows["opener"]["text_complete"] is True
    for index in range(12):
        assert len(rows[f"tool-{index}"]["summary"]) == FRAME_CAP_ENTRY_TEXT_CHARS
        assert len(rows[f"tool-{index}"]["error"]) == FRAME_CAP_ENTRY_TEXT_CHARS


def test_the_pinned_head_is_stated_on_the_wire() -> None:
    """The pin is a FACT the daemon publishes, not something the client infers.

    The client's first history cursor must be the oldest row of the tail, and a
    pinned opener is not it. Length cannot say so: the frame cap can publish a
    pinned tail of ``FRAME_CAP_TRANSCRIPT_FLOOR`` rows, and an older owner's
    pinned 80-row frame is indistinguishable from an uncapped one. SPARSE: an
    unpinned projection omits the key entirely, which is also what an older
    daemon means.
    """
    from local_operator.mobile.types import TranscriptEntry

    fold = make_fold()
    fold._append(TranscriptEntry(id="opener", kind="user", text="the brief"))
    for index in range(PROJECTION_TRANSCRIPT_LIMIT):
        fold._append(TranscriptEntry(id=f"row-{index}", kind="assistant", text="body"))

    assert fold.projection.transcript_head_pinned is True
    assert fold.projection.to_json()["transcript_head_pinned"] is True
    assert len(fold.projection.transcript) == PROJECTION_TRANSCRIPT_LIMIT
    assert fold.projection.transcript[0].id == "opener"

    small = make_fold()
    small._append(TranscriptEntry(id="opener", kind="user", text="the brief"))
    for index in range(4):
        small._append(TranscriptEntry(id=f"row-{index}", kind="assistant", text="body"))

    assert small.projection.transcript_head_pinned is False
    assert "transcript_head_pinned" not in small.projection.to_json()


def test_the_graph_is_offered_again_after_details() -> None:
    """A graph that did not buy the frame alone may buy it once details are gone.

    Tier 2 asks "is shedding the graph enough by itself". The answer can only
    improve after a spend, so the same measured question is asked again after
    tier 3. Without it, a roster whose graph plus expand payloads is the whole
    weight sends the tail and the text to the floor and drops the graph anyway
    (measured in round 2: 435 siblings with 8 KB details per row ended at 16
    rows and 199 KB, where details then graph keeps 80 rows at 218 KB).

    The cap is derived from the fixture's own sizes rather than hard-coded, so
    the test lands inside the band it is about: ``total - derived > cap`` (tier
    2 declines) and ``total - derived - details <= cap`` (tier 3 + graph fits).
    """
    from local_operator.mobile.projection import (
        FRAME_CAP_DERIVED_ROSTER_FIELDS,
        cap_projection_frame,
    )
    from local_operator.mobile.types import TranscriptEntry

    fold = _flat_roster_fold(160)
    fold.projection.transcript = [
        TranscriptEntry(id="opener", kind="user", text="open the conversation"),
        *[
            TranscriptEntry(
                id=f"answer-{index}",
                kind="assistant",
                text="short",
                details={"expanded": "x" * 6_000},
            )
            for index in range(PROJECTION_TRANSCRIPT_LIMIT - 1)
        ],
    ]

    def measure(value: object) -> int:
        return len(json.dumps(value, ensure_ascii=False, sort_keys=True).encode())

    whole = fold.projection.to_json()
    total = measure(whole)
    derived = sum(
        measure(row.get(field) or [])
        for row in whole["subagents"]
        for field in FRAME_CAP_DERIVED_ROSTER_FIELDS
    )
    details = sum(measure(row.get("details") or {}) for row in whole["transcript"])
    cap = total - derived - details // 2

    assert 0 < cap
    assert total - derived > cap, "tier 2 must decline, or the case is not the one tested"
    assert total - derived - details <= cap, "tier 3 plus the graph must fit"

    frame, degraded = cap_projection_frame(fold.projection, cap_bytes=cap)

    assert degraded is True
    assert all(row.get("peer_ids") == [] for row in frame["subagents"])
    assert (
        len(frame["transcript"]) == PROJECTION_TRANSCRIPT_LIMIT
    ), "the tail was halved to make room for a graph it then dropped"
    assert all(row.get("details") == {} for row in frame["transcript"])
    assert measure(frame) <= cap


def test_the_roster_falls_back_to_identity_rows_when_shedding_is_not_enough() -> None:
    """The last tier before the honest warning: identity rows only.

    A roster wide enough that even identity rows cannot fit is genuinely
    unbounded, so the frame degrades to one row per child carrying only what a
    reader can neither derive nor fetch: job id, label, parent edge and
    lifecycle. The rows ARE the count (no ``subagent_count`` key: the client's
    rebuild filters to ``SessionProjection``'s fields and would drop an unknown
    key on the floor). Everything else is fetchable per child — except
    ``error_text``, which exists nowhere else and is the real price of this
    tier.
    """
    from local_operator.mobile.projection import (
        FRAME_CAP_ROSTER_IDENTITY_FIELDS,
        cap_projection_frame,
    )
    from local_operator.session.frontend_state import oversized_frame_report
    from local_operator.session.runtime.server import _MAX_LINE_BYTES

    rows = [
        SubagentRow(
            job_id=f"child-{index}",
            label=f"child {index}",
            parent_job_id=None,
            progress="working",
            prompt="P" * 120,
        )
        for index in range(4_000)
    ]
    projection = SessionProjection(session_id="s1", pid=1, subagents=rows)
    data, degraded = cap_projection_frame(projection)

    assert degraded is True
    assert len(data["subagents"]) == 4_000
    assert all(set(row) <= set(FRAME_CAP_ROSTER_IDENTITY_FIELDS) for row in data["subagents"])
    assert all("parent_job_id" in row for row in data["subagents"])
    assert "subagent_count" not in data
    assert oversized_frame_report({"op": "projection", "data": data}, _MAX_LINE_BYTES) is None
    # The frame must still rebuild into a projection on the client, or the
    # degradation would trade an unreadable frame for an unusable one.
    record = SessionRecord(
        pid=7,
        kind="tui",
        session_id="s1",
        conversation_name="c",
        cwd="/tmp",
        model_label="m",
        control_port=1,
        control_key="k",
        protocol=1,
    )
    rebuilt = _projection_from_json(data, record)
    assert rebuilt.session_id == "s1"
    assert len(rebuilt.subagents) == 4_000
    assert rebuilt.subagents[0].label == "child 0"


def test_live_fold_keeps_failed_child_error_text_generous() -> None:
    """A failed child's ``error_text`` must survive on the wire, unlike result.

    ``error_text`` is ``str(exc)`` from the parent runner and is never in the
    child transcript, so the lazy /history fetch cannot recover it — the wire
    value is the only copy the phone's Outcome panel renders. Capping it at the
    200-char ``result_text`` preview would truncate the failure tail everywhere
    with no recovery (F1), so the live lifecycle merge must carry it generously
    (``SUBAGENT_ERROR_CHARS``) while still bounding it. Pins that behaviour and
    that a multi-line trace keeps its line breaks.
    """
    from local_operator.mobile.projection import (
        SUBAGENT_ERROR_CHARS,
        SUBAGENT_OUTCOME_CHARS,
    )

    error = "Traceback (most recent call last):\n" + "\n".join(
        f"  frame {i}: boom in module_{i}" for i in range(200)
    )
    assert len(error) > SUBAGENT_ERROR_CHARS  # long enough to exercise the cap
    job = SimpleNamespace(
        status="running",
        agent_role="reviewer",
        model_label="test/model",
        latest_details={"progress": "checking"},
        result_text=None,
        error_text=None,
    )
    session = SimpleNamespace(jobs=SimpleNamespace(get=lambda job_id: job))
    comms = SubagentComms(cast(Session, cast(Any, session)))
    comms.record_launch("child", "child")
    comms.record_outcome("child", "failed", error_text=error)
    fold = make_fold()
    fold.set_subagent_details(comms)

    wire_row = fold.projection.to_json()["subagents"][0]
    # NOT clipped to the 200-char result preview; the failure tail rides.
    assert len(wire_row["error_text"]) > SUBAGENT_OUTCOME_CHARS
    assert len(wire_row["error_text"]) <= SUBAGENT_ERROR_CHARS
    assert "\n" in wire_row["error_text"]  # multi-line structure preserved


def test_a_capacity_parked_child_is_not_drawn_as_running() -> None:
    """UX round 3: the roster header COUNTS this field, so ``queued`` ≠ ``running``.

    ``mobile/projection.py``'s mapping is what the session view's roster header
    counts — it prints ``{running}/{direct.length} running`` over these rows — so
    folding a capacity-parked child into ``running`` made the view claim a child
    waiting for a slot was spending, one tap after a list chip that had just been
    taught to keep the two apart (UX round 3's contradiction). The runtime keeps
    them apart in ``RUNNING_SUBAGENT_STATUSES`` and the phone's summary does too;
    only the fold disagreed.

    ``starting`` is deliberately left in the running lane by the mapping (an
    admitted child spinning up IS spending); this route cannot produce that
    status from a job row, so it is stated in the mapping rather than asserted
    here.
    """

    def job(*, queued: bool = False) -> SimpleNamespace:
        return SimpleNamespace(
            status="running",
            queued=queued,
            agent_role="coder",
            model_label="test/model",
            latest_details={},
            result_text=None,
            error_text=None,
        )

    jobs = {
        "admitted": job(),
        "waiting": job(queued=True),
    }
    session = SimpleNamespace(jobs=SimpleNamespace(get=lambda job_id: jobs[job_id]))
    comms = SubagentComms(cast(Session, cast(Any, session)))
    for job_id in jobs:
        comms.record_launch(job_id, job_id)

    fold = make_fold()
    fold.set_subagent_details(comms)

    statuses = {row.job_id: row.status for row in fold.projection.subagents}
    assert statuses == {"admitted": "running", "waiting": "queued"}, statuses

    # The roster header's own arithmetic, over the same rows: one of the two
    # direct children is spending, so the view reads `1/2 running · 1 queued`
    # rather than `2/2 running`.
    direct = [row for row in fold.projection.subagents if row.parent_job_id is None]
    assert sum(1 for row in direct if row.status == "running") == 1, [
        (row.job_id, row.status) for row in direct
    ]
    assert sum(1 for row in direct if row.status == "queued") == 1, [
        (row.job_id, row.status) for row in direct
    ]


def test_recorded_terminal_outcome_never_regresses_to_running_job_row() -> None:
    """The runner records terminal state before the manager stamps its row."""

    job = SimpleNamespace(
        status="running",
        agent_role="coder",
        model_label="test/model",
        latest_details={"progress": "stale progress"},
        result_text=None,
        error_text=None,
    )
    session = SimpleNamespace(jobs=SimpleNamespace(get=lambda job_id: job))
    comms = SubagentComms(cast(Session, cast(Any, session)))
    comms.record_launch("nested", "nested")
    comms.record_outcome("nested", "completed", result_text="settled result")

    fold = make_fold()
    fold.set_subagent_details(comms)
    selected = fold.projection.subagents[0]
    assert (selected.status, selected.result_text) == ("completed", "settled result")
    assert (selected.progress, selected.activity) == ("", "")


def test_nested_subagent_failure_refreshes_error_and_clears_progress() -> None:
    job = SimpleNamespace(
        status="running",
        agent_role="reviewer",
        model_label="test/model",
        latest_details={"progress": "checking"},
        result_text=None,
        error_text=None,
    )
    session = SimpleNamespace(jobs=SimpleNamespace(get=lambda job_id: job))
    comms = SubagentComms(cast(Session, cast(Any, session)))
    comms.record_launch("parent", "parent")
    comms.record_launch("nested", "nested", parent_job_id="parent")
    fold = make_fold()

    fold.set_subagent_details(comms)
    job.status = "failed"
    job.latest_details = {"progress": "stale progress"}
    job.error_text = "provider failed"
    fold.set_subagent_details(comms)

    selected = {row.job_id: row for row in fold.projection.subagents}["nested"]
    assert selected.status == "failed"
    assert selected.result_text == ""
    assert selected.error_text == "provider failed"
    assert selected.progress == ""
    assert selected.activity == ""


def test_history_fold_pairs_tool_calls_with_results() -> None:
    fold = make_fold()
    call = ToolCall(id="c1", name="read", arguments={"path": "/x.py"})
    history: list[AgentMessage] = [
        Message.user("look at x"),
        Message.assistant("reading it", tool_calls=[call]),
        Message.tool_result(ToolResult(tool_call_id="c1", content=[TextContent(text="file body")])),
    ]
    fold.fold_history(history)
    kinds = [e.kind for e in fold.projection.transcript]
    assert kinds == ["user", "assistant", "tool"]
    tool_row = fold.projection.transcript[-1]
    assert tool_row.tool_state == "done"
    assert tool_row.summary == "/x.py"
    assert tool_row.details["output"] == "file body"


def test_a_durable_marked_abort_rebuilds_as_interrupted_not_failed() -> None:
    """A reconnect fold must agree with the live fold about one stopped call.

    The persisted result is error-shaped (the model-facing form), so a durable
    rebuild that only reads `is_error` paints the phone's failure wash for the
    user's own stop — while the live frame it was watching said interrupted.
    The marker in `provider_payload.details` is the classifier, exactly as on
    the live and compose arms.
    """
    fold = make_fold()
    call = ToolCall(id="c9", name="bash", arguments={"command": "sleep 300"})
    history: list[AgentMessage] = [
        Message.user("run it"),
        Message.assistant("running", tool_calls=[call]),
        Message.tool_result(
            ToolResult(
                tool_call_id="c9",
                tool_name="bash",
                is_error=True,
                content=[TextContent(text="aborted (stop): sleep 300")],
                details={"__fault": "aborted"},
                duration_s=2.4,
            )
        ),
    ]
    fold.fold_history(history)
    row = fold.projection.transcript[-1]
    assert row.tool_state == "interrupted"
    # The interval the executor measured survives the rebuild, as it must for
    # the duration column to agree with the live row.
    assert row.elapsed_s == 2.4
    # And the reason is not dropped: the row carries it behind a tap.
    assert "aborted (stop)" in row.error


def test_history_fold_maps_peer_message_to_its_own_kind() -> None:
    from local_operator.harness.message_types import PEER_MESSAGE_MESSAGE_TYPE

    fold = make_fold()
    sender = {"pid": 42, "conversation_name": "peer", "model_label": "test/model"}
    peer = CustomMessage(
        custom_type=PEER_MESSAGE_MESSAGE_TYPE,
        attribution="user",
        details={"text": "<wrapped>hi</wrapped>", "body": "hi there", "sender": sender},
    )
    fold.fold_history([peer])
    rows = fold.projection.transcript
    assert len(rows) == 1
    # The phone renders the raw body, never the model-facing wrapped envelope,
    # and carries the sender for the card label.
    assert rows[0].kind == "peer_message"
    assert rows[0].text == "hi there"
    assert rows[0].details["sender"] == sender


def test_note_peer_message_appends_optimistic_row() -> None:
    fold = make_fold()
    fold.note_peer_message("live echo", sender={"pid": 7, "conversation_name": "peer"})
    row = fold.projection.transcript[-1]
    assert row.kind == "peer_message"
    assert row.text == "live echo"
    assert row.details["sender"]["pid"] == 7


def _cross_session_history() -> list[Any]:
    """A history carrying one peer receipt and one `send` call, plus a keeper."""
    from local_operator.harness.message_types import PEER_MESSAGE_MESSAGE_TYPE

    sender = {"pid": 42, "conversation_name": "peer", "model_label": "test/model"}
    peer = CustomMessage(
        custom_type=PEER_MESSAGE_MESSAGE_TYPE,
        attribution="user",
        details={"text": "<wrapped>hi</wrapped>", "body": "hi there", "sender": sender},
    )
    return [
        Message.user("go"),
        peer,
        Message(
            role="assistant",
            content=[TextContent(text="")],
            tool_calls=[ToolCall(id="cs1", name="send", arguments={"text": "hi"})],
            stop_reason="toolUse",
        ),
        Message(
            role="assistant",
            content=[TextContent(text="")],
            tool_calls=[ToolCall(id="r1", name="read", arguments={"path": "a.py"})],
            stop_reason="toolUse",
        ),
    ]


def test_history_fold_drops_cross_session_rows_when_hidden(hide_cross_session) -> None:
    """The two hidden kinds vanish; everything else keeps its identity and order.

    The flag-off fold is written out in full because that is the default-off
    contract: byte-identical rows. The hidden fold must equal that list with
    exactly the peer receipt and the `send` row removed — nothing else may
    move.
    """
    from local_operator.mobile.projection import fold_messages_to_entries

    history = _cross_session_history()
    off = fold_messages_to_entries(history)
    assert [(e.kind, e.tool_call_id, e.tool_name) for e in off] == [
        ("user", "", ""),
        ("peer_message", "", ""),
        ("tool", "cs1", "send"),
        ("tool", "r1", "read"),
    ]
    peer_row = next(e for e in off if e.kind == "peer_message")
    assert peer_row.text == "hi there"
    assert peer_row.details["sender"]["pid"] == 42

    hide_cross_session(True)
    on = fold_messages_to_entries(history)
    keepers = [
        e
        for e in off
        if not (e.kind == "peer_message" or (e.kind == "tool" and e.tool_name == "send"))
    ]
    # FULL dataclass equality, not a triple of fields: the contract is that
    # NOTHING else on a keeper may move — a hidden-path change to a keeper's
    # text, details or state would slip past a partial comparison (review
    # round 1, N1). ``TranscriptEntry`` is a plain dataclass, so this is
    # field-for-field by construction.
    assert on == keepers


def test_the_attach_seed_drops_hidden_rows_and_their_correlation_maps(
    hide_cross_session,
) -> None:
    """`fold_history` rebuilds `_tool_rows` from the fold's OUTPUT, so a dropped
    send must leave no correlation entry for a later live event to settle."""
    hide_cross_session(True)
    fold = make_fold()
    fold.fold_history(_cross_session_history())
    assert "cs1" not in fold._tool_rows
    assert all(e.tool_name != "send" for e in fold.projection.transcript)
    assert any(e.tool_name == "read" for e in fold.projection.transcript)

    # A late end event for the dropped call is consumed, not resurrected.
    fold.fold_event(
        ToolExecutionEndEvent(
            tool_call_id="cs1",
            tool_name="send",
            result=ToolResult(
                tool_call_id="cs1", tool_name="send", content=[TextContent(text="delivered")]
            ),
        )
    )
    assert all(e.tool_name != "send" for e in fold.projection.transcript)


def test_note_peer_message_is_a_noop_when_hidden(hide_cross_session) -> None:
    hide_cross_session(True)
    fold = make_fold()
    before = fold.projection.version
    fold.note_peer_message("live echo", sender={"pid": 7, "conversation_name": "peer"})
    assert fold.projection.transcript == []
    # No append and no `_bump`: nothing changed on screen, so no frame to push.
    assert fold.projection.version == before


def test_live_send_events_never_mint_a_row_when_hidden(hide_cross_session) -> None:
    """All four live arms consume a hidden send; none may create or crash.

    The update and end frames arrive even though their row was never minted —
    the dropped-row tolerance is asserted here rather than assumed, because a
    missing-row crash on a `send` end would be a regression the flag caused.
    """
    hide_cross_session(True)
    fold = make_fold()
    fold.fold_event(ToolCallComposeEvent(tool_call_id="cs1", tool_name="send", intent="messaging"))
    fold.fold_event(
        ToolExecutionStartEvent(tool_call_id="cs1", tool_name="send", args={"text": "hi"})
    )
    fold.fold_event(
        ToolExecutionUpdateEvent(
            tool_call_id="cs1", tool_name="send", partial_result=AgentToolUpdate()
        )
    )
    fold.fold_event(
        ToolExecutionEndEvent(
            tool_call_id="cs1",
            tool_name="send",
            result=ToolResult(
                tool_call_id="cs1", tool_name="send", content=[TextContent(text="delivered")]
            ),
        )
    )
    assert fold.projection.transcript == []
    assert "cs1" not in fold._tool_rows
    # The arms return before the fold's activity tail, so the phone's working
    # line cannot name the hidden call either.
    assert fold.projection.activity == ""


def test_a_send_row_created_before_the_flip_still_settles(hide_cross_session) -> None:
    """Forward-only: the flag suppresses CREATION, never a settle.

    A row that exists (built while the flag was off) must keep updating —
    tearing it down would apply a mid-session flip backwards.
    """
    fold = make_fold()
    fold.fold_event(ToolCallComposeEvent(tool_call_id="cs1", tool_name="send", intent="messaging"))
    fold.fold_event(
        ToolExecutionStartEvent(tool_call_id="cs1", tool_name="send", args={"text": "hi"})
    )
    row = fold.projection.transcript[-1]
    assert row.tool_state == "running"

    hide_cross_session(True)  # a mid-flight flip, applied forward only

    fold.fold_event(
        ToolExecutionEndEvent(
            tool_call_id="cs1",
            tool_name="send",
            duration_s=1.5,
            result=ToolResult(
                tool_call_id="cs1",
                tool_name="send",
                content=[TextContent(text="delivered")],
                duration_s=1.5,
            ),
        )
    )
    assert fold.projection.transcript == [row]
    assert row.tool_state == "done"
    assert row.elapsed_s == 1.5


def _steer_envelope(body: str) -> str:
    """The model-facing wrapper ``SubagentComms._format_to_child`` builds for a
    steer, restated here so the fold tests pin the render contract against the
    exact shape a persisted steer row carries."""
    return (
        "<parent-message>\n"
        "This changes your instructions. Apply it from now on, and drop work it "
        "makes pointless.\n\n"
        f"{body}\n"
        "</parent-message>"
    )


def test_history_fold_renders_a_persisted_steer_as_the_parents_words() -> None:
    """A hub steer persists as a plain user Message whose text is the
    model-facing envelope. The phone must show the parent's own words as a
    parent_message row, never the XML — the phone's history fold sees only
    LLM-visible messages (the journaled fact is a custom row that never
    replays), so body extraction is its only path."""
    from local_operator.mobile.projection import fold_messages_to_entries

    steer = Message.user(_steer_envelope("Focus on retries"), id="steer-1")
    entries = fold_messages_to_entries([Message.user("do the thing"), steer])

    assert [(entry.kind, entry.text) for entry in entries] == [
        ("user", "do the thing"),
        ("parent_message", "Focus on retries"),
    ]
    assert "<parent-message>" not in " ".join(entry.text for entry in entries)


def test_fold_history_renders_a_persisted_steer_as_the_parents_words() -> None:
    """The attach rebuild applies the same rule as the lazy-load fold, so an
    attaching phone and a paged history agree about the row."""
    fold = make_fold()
    fold.fold_history([Message.user(_steer_envelope("Focus on retries"), id="steer-1")])

    rows = fold.projection.transcript
    assert len(rows) == 1
    assert rows[0].kind == "parent_message"
    assert rows[0].text == "Focus on retries"
    assert "<parent-message>" not in rows[0].text


def test_a_live_delivered_steer_never_renders_the_envelope() -> None:
    """A hub steer delivered mid-turn announces itself as a user
    MessageStartEvent carrying the envelope text. The fold must paint the
    parent's words, not the XML, exactly like the durable folds."""
    fold = make_fold()
    message = Message.user(_steer_envelope("Focus on retries"), id="steer-1")

    added = fold.absorb_user_event(message)

    assert added is True
    row = fold.projection.transcript[-1]
    assert row.kind == "parent_message"
    assert row.text == "Focus on retries"
    assert "<parent-message>" not in row.text


def _marked_steer(body: str = "Focus on retries") -> Message:
    """The producer's typed marker on a persisted hub steer row (``comms.py``)."""
    message = Message.user(_steer_envelope(body), id="steer-marked-1")
    message.provider_payload = {
        "hub_receipt": {
            "direction": "to_child",
            "expects_reply": False,
            "steer": True,
            "body": body,
        }
    }
    return message


def test_marker_first_folds_keep_kind_body_and_typed_facts() -> None:
    """A marked row classifies by positive provenance, not by re-reading the
    envelope: both durable folds and the live rail keep the typed facts beside
    the body, and the envelope never renders."""
    from local_operator.mobile.projection import fold_messages_to_entries

    entries = fold_messages_to_entries([_marked_steer()])
    assert [(entry.kind, entry.text) for entry in entries] == [
        ("parent_message", "Focus on retries")
    ]
    assert entries[0].details.get("steer") is True
    assert entries[0].details.get("direction") == "to_child"

    fold = make_fold()
    fold.fold_history([_marked_steer()])
    history_row = fold.projection.transcript[-1]
    assert (history_row.kind, history_row.text) == ("parent_message", "Focus on retries")
    assert history_row.details.get("steer") is True

    live = make_fold()
    assert live.absorb_user_event(_marked_steer()) is True
    live_row = live.projection.transcript[-1]
    assert (live_row.kind, live_row.text) == ("parent_message", "Focus on retries")
    assert live_row.details.get("steer") is True
    assert "<parent-message>" not in live_row.text


def test_a_malformed_marker_is_not_re_guessed_from_its_envelope() -> None:
    """A present marker that fails validation is still the modern producer's
    stamp on the row, so the row stays a human row — never the legacy
    envelope classification, which is the inference the marker programme
    deletes (review round 3, R3-1 acceptance). Unstamped rows keep the legacy
    parse; that half is pinned beside this test."""
    from local_operator.mobile.projection import fold_messages_to_entries

    message = Message.user(_steer_envelope("Focus on retries"), id="steer-legacy-1")
    message.provider_payload = {"hub_receipt": {"steer": True}}
    entries = fold_messages_to_entries([message])
    assert entries[0].kind == "user"


def test_a_stamped_but_invalid_marker_is_not_re_guessed_from_its_envelope() -> None:
    """R3-1 acceptance on the relay's two folds: an INVALID modern marker on
    an envelope-looking row stays a user row on BOTH the durable and live
    paths; the identical UNSTAMPED text keeps the legacy parent parse."""
    envelope = _steer_envelope("Focus on retries")
    invalid = Message.user(envelope, id="stamped-invalid")
    invalid.provider_payload = {
        "hub_receipt": {"direction": "sideways", "body": "Focus on retries"}
    }
    legacy = Message.user(envelope, id="legacy-unstamped")

    fold = make_fold()
    fold.fold_history([invalid, legacy])
    by_id = {entry.id: entry for entry in fold.projection.transcript}
    assert by_id["stamped-invalid"].kind == "user"
    assert (by_id["legacy-unstamped"].kind, by_id["legacy-unstamped"].text) == (
        "parent_message",
        "Focus on retries",
    )

    live = make_fold()
    live.absorb_user_event(invalid)
    assert live.projection.transcript[-1].kind == "user"
    live.absorb_user_event(legacy)
    legacy_rows = [entry for entry in live.projection.transcript if entry.id == "legacy-unstamped"]
    assert legacy_rows and legacy_rows[-1].kind == "parent_message"


def test_marker_rows_keep_their_source_image_refs_durable_and_live() -> None:
    """R3-3 relay half (review round 3): reclassifying a marked row as a
    receipt keeps its image references — original index/mime — on BOTH folds,
    exactly as the unmarked control beside it does."""
    from local_operator.mobile.projection import fold_messages_to_entries

    control = Message.user(
        "with a shot", [ImageContent(data="AAAA", mime_type="image/png")], id="control-1"
    )
    control_entry = fold_messages_to_entries([control])[0]
    assert control_entry.images == [{"index": 0, "mime_type": "image/png"}]

    def marked_with_image() -> Message:
        message = _marked_steer()
        message.content.append(ImageContent(data="AAAA", mime_type="image/png"))
        return message

    entries = fold_messages_to_entries([marked_with_image()])
    assert entries[0].kind == "parent_message"
    assert entries[0].images == [{"index": 0, "mime_type": "image/png"}]

    fold = make_fold()
    fold.fold_history([marked_with_image()])
    assert fold.projection.transcript[-1].images == [{"index": 0, "mime_type": "image/png"}]

    live = make_fold()
    assert live.absorb_user_event(marked_with_image()) is True
    live_row = live.projection.transcript[-1]
    assert live_row.kind == "parent_message"
    assert live_row.images == [{"index": 0, "mime_type": "image/png"}]


def test_a_phone_typed_envelope_reconciles_its_echo_instead_of_doubling() -> None:
    """A message the phone sent that happens to carry the envelope shape must
    reconcile against its optimistic echo, not append beside it.

    The envelope branch used to return before the pending-echo pop, so the row
    rendered twice under ONE id — and the stranded echo still displayed the raw
    XML this path exists to suppress. Two rows sharing an id is also bad input
    for the web client's list reconciliation.
    """
    fold = make_fold()
    envelope = _steer_envelope("Focus on retries")
    fold.note_user_message(envelope, steer=True, message_id="cmd-1")

    added = fold.absorb_user_event(Message.user(envelope, id="cmd-1"))

    assert added is False
    rows = fold.projection.transcript
    assert len(rows) == 1
    assert (rows[0].id, rows[0].kind, rows[0].text) == (
        "cmd-1",
        "parent_message",
        "Focus on retries",
    )
    assert "<parent-message>" not in rows[0].text


def test_a_user_quoting_the_envelope_keeps_their_own_words() -> None:
    """Extraction requires the builder's exact instruction preamble, so a human
    quoting the wrapper keeps their words and their ``user`` row."""
    from local_operator.mobile.projection import fold_messages_to_entries

    quoted = "<parent-message>\nwhy does my log show this?\n\nsecret plan\n</parent-message>"
    entries = fold_messages_to_entries([Message.user(quoted, id="human-1")])

    assert [(entry.kind, entry.text) for entry in entries] == [("user", quoted)]


def test_transcript_is_capped_from_the_front() -> None:
    fold = make_fold()
    for i in range(PROJECTION_TRANSCRIPT_LIMIT + 25):
        fold.fold_event(NoticeEvent(text=f"note {i}"))
    assert len(fold.projection.transcript) == PROJECTION_TRANSCRIPT_LIMIT
    # The OLDEST rows dropped: the tail is what a phone renders.
    assert fold.projection.transcript[-1].text == f"note {PROJECTION_TRANSCRIPT_LIMIT + 24}"
    assert fold.projection.transcript[0].text == "note 25"


def test_mid_run_turn_end_does_not_settle_streaming() -> None:
    """Regression: a multi-batch turn must stay "in progress" across the
    per-model-turn boundaries inside it.

    ``TurnEndEvent`` fires after every assistant turn that made tool calls and
    the run will continue (harness.loop ~589), so a turn with several tool
    batches emits several TurnEndEvents before its single AgentEndEvent. The
    session keeps ``is_streaming`` True across them and the TUI working line
    stays up; the phone must match. Folding TurnEndEvent as a streaming
    terminal blanked the working line mid-run and (with the reconcile latch)
    pinned it off. Only AgentEndEvent settles the turn.
    """
    fold = make_fold()
    fold.fold_event(AgentStartEvent(generation=1))

    # Batch 1: a tool runs, then a mid-run TurnEndEvent (more work to come).
    fold.fold_event(
        ToolExecutionStartEvent(tool_call_id="c1", tool_name="bash", args={}, intent="step 1")
    )
    fold.fold_event(
        ToolExecutionEndEvent(
            tool_call_id="c1",
            tool_name="bash",
            result=ToolResult(tool_call_id="c1", content=[TextContent(text="ok")], is_error=False),
        )
    )
    fold.fold_event(TurnEndEvent(message=Message.assistant()))

    # Still streaming; the working line shows the model-wait, not blank.
    assert fold.projection.streaming is True
    assert fold.projection.activity == "thinking"

    # Batch 2 continues normally, then the run's single terminal settles it.
    fold.fold_event(
        ToolExecutionStartEvent(tool_call_id="c2", tool_name="bash", args={}, intent="step 2")
    )
    assert fold.projection.streaming is True
    assert fold.projection.activity == "step 2"
    fold.fold_event(AgentEndEvent(generation=1))
    assert fold.projection.streaming is False
    assert fold.projection.activity == ""
    assert fold.projection.stop_reason == "completed"


@pytest.mark.parametrize(
    ("name", "path", "args", "expected"),
    [
        ("read", "docs/a", {}, "docs/a"),
        ("write", "b" * 100, {}, "b" * 79 + "…"),
        (" Edit ", " docs/c ", {}, "docs/c"),
        ("read", "other", {"path": "original"}, "original"),
        ("edit", "other", {"path": "edit"}, "edit"),
        *(
            (name, "private", {}, None)
            for name in ("bash", "mcp__fs__read", "grep", "patch", "apply_patch")
        ),
        *(("read", path, {}, None) for path in ("", "   ", 123, ["a"], None)),
    ],
)
def test_file_result_path_summary_on_live_and_replayed_rows(
    name: str, path: object, args: dict[str, Any], expected: str | None
) -> None:
    fold = make_fold()
    if args:
        fold.fold_event(ToolExecutionStartEvent(tool_call_id="f", tool_name=name, args=args))
    result = ToolResult(
        tool_call_id="f",
        tool_name=name,
        content=[TextContent(text="output")],
        details={"path": path, "diff": "+changed"},
    )
    fold.fold_event(ToolExecutionEndEvent(tool_call_id="f", tool_name=name, result=result))
    call = ToolCall(id="f", name=name, arguments=args)
    history = fold_messages_to_entries(
        [Message.assistant(tool_calls=[call]), Message.tool_result(result)]
    )
    # Empty arguments replay as the bare name; an end-only row starts blank.
    # Neither should send a second copy of the path or synthesize arguments.
    for row, fallback in ((fold.projection.transcript[-1], ""), (history[-1], name)):
        assert row.summary == (expected if expected is not None else fallback)
        assert "path" not in row.details
        assert row.details.get("args", {}) == args
    lazy = lazy_tool_details_frame(fold.projection.to_json(), enabled=True)
    assert lazy["transcript"][-1]["summary"] == (expected or "")
    assert "output" not in lazy["transcript"][-1]["details"]


def test_working_line_says_thinking_until_text_actually_streams() -> None:
    """``message_start`` is a model call in flight, not prose.

    The loop yields ``MessageStartEvent`` from a placeholder at the top of every
    provider call, before the first token; a tool-only call never streams text
    after it. Folding that as "responding" told the phone the model was
    writing for the whole of every call. The TUI's WorkingBlock keys on the
    first non-empty delta, and the phone's working line follows the same rule.
    """
    fold = make_fold()
    fold.fold_event(AgentStartEvent(generation=1))

    # A tool-only call in the loop's real order: placeholder, the call being
    # dictated, message_end closing the model call, then (after the approval
    # gate's wait) the tool starting. The composed intent must hold across
    # message_end — that boundary ends prose, not a call still being composed.
    first = Message.assistant()
    fold.fold_event(MessageStartEvent(message=first))
    assert fold.projection.activity == "thinking"
    fold.fold_event(ToolCallComposeEvent(tool_call_id="c1", tool_name="bash", intent="probing"))
    assert fold.projection.activity == "probing"
    fold.fold_event(MessageEndEvent(message=first))
    assert fold.projection.activity == "probing"
    fold.fold_event(
        ToolExecutionStartEvent(tool_call_id="c1", tool_name="bash", args={}, intent="probing")
    )
    assert fold.projection.activity == "probing"
    fold.fold_event(
        ToolExecutionEndEvent(
            tool_call_id="c1",
            tool_name="bash",
            result=ToolResult(tool_call_id="c1", content=[TextContent(text="ok")], is_error=False),
        )
    )
    assert fold.projection.activity == "thinking"

    # A prose call: still the model-wait until the first non-empty delta.
    second = Message.assistant()
    fold.fold_event(MessageStartEvent(message=second))
    assert fold.projection.activity == "thinking"
    fold.fold_event(MessageUpdateEvent(message=second, delta=""))
    assert fold.projection.activity == "thinking"
    fold.fold_event(MessageUpdateEvent(message=second, delta="Here "))
    assert fold.projection.activity == "responding"
    fold.fold_event(MessageUpdateEvent(message=second, delta="it is."))
    assert fold.projection.activity == "responding"
    fold.fold_event(
        MessageEndEvent(
            message=second.model_copy(update={"content": [TextContent(text="Here it is.")]})
        )
    )
    assert fold.projection.activity == "thinking"
    fold.fold_event(AgentEndEvent(generation=1))
    assert fold.projection.activity == ""


def test_pinned_opener_never_costs_the_newest_row() -> None:
    """Regression: once the transcript passed the cap WITH the opening user
    message pinned at the head, the newest row stopped reaching the phone.

    ``_cap_tail`` pins the first user message and fills the rest from the tail.
    It used to make room by dropping ``tail[-1]`` — the row JUST appended — and
    because the cap runs on every append, the transcript froze: past the cap no
    new tool call or notice ever appeared (the field report's missing "last
    several tool calls"). The pin must cost the OLDEST tail row, never the
    newest, and the tail must keep advancing.
    """
    fold = make_fold()
    fold.note_user_message("the opening ask — this names the whole conversation")
    for i in range(PROJECTION_TRANSCRIPT_LIMIT + 40):
        fold.fold_event(NoticeEvent(text=f"note {i}"))

    transcript = fold.projection.transcript
    assert len(transcript) == PROJECTION_TRANSCRIPT_LIMIT
    # Opener stays pinned at the head so the phone always knows the topic.
    assert transcript[0].kind == "user"
    assert transcript[0].text.startswith("the opening ask")
    # The single newest row is present — the whole point of the fix.
    assert transcript[-1].text == f"note {PROJECTION_TRANSCRIPT_LIMIT + 39}"

    # The tail keeps advancing on further appends (it used to be frozen).
    fold.fold_event(NoticeEvent(text="the very latest"))
    transcript = fold.projection.transcript
    assert len(transcript) == PROJECTION_TRANSCRIPT_LIMIT
    assert transcript[0].kind == "user"
    assert transcript[-1].text == "the very latest"


def test_todo_refresh_replaces_wholesale() -> None:
    # The store is phased: one implicit "Todos" phase carries a flat list.
    fold = make_fold()
    fold.set_todos(
        [
            {
                "name": "Todos",
                "items": [
                    {"text": "a", "status": "pending"},
                    {"text": "b", "status": "done"},
                ],
            }
        ]
    )
    assert len(fold.projection.todos) == 1
    assert [t.status for t in fold.projection.todos[0].items] == ["pending", "done"]
    fold.set_todos([{"name": "Todos", "items": [{"text": "a", "status": "done"}]}])
    assert len(fold.projection.todos) == 1
    assert len(fold.projection.todos[0].items) == 1


def test_todo_wire_selects_only_explicit_pending_work() -> None:
    fold = make_fold()
    fold.set_todos(
        [
            {"name": "Design", "items": [{"text": "sketch", "status": "done", "active": True}]},
            {
                "name": "Build",
                "items": [
                    {"text": "code", "status": "pending", "active": True},
                    {"text": "test", "status": "pending", "active": True},
                    {"text": "read", "status": "pending", "active": False},
                    {"text": "ship", "status": "blocked", "active": True},
                ],
            },
        ]
    )
    wire = fold.projection.to_json()["todos"]
    assert [item.get("active") for phase in wire for item in phase["items"]] == [
        None,
        True,
        True,
        None,
        None,
    ]
    assert wire[1]["items"][2] == {"text": "read", "status": "pending", "reason": ""}


def test_todo_history_keeps_structured_arguments_without_repeating_snapshot() -> None:
    phases = [{"phase": "Track", "items": ["a  b", 'don\'t break "quotes"', "check 🌀" * 60]}]
    args = {"op": "init", "phases": phases}
    result = ToolResult(tool_call_id="plan", tool_name="todo", content=[TextContent(text="ok")])
    call = ToolCall(id="plan", name="todo", arguments=args)
    history = fold_messages_to_entries(
        [Message.assistant(tool_calls=[call]), Message.tool_result(result)]
    )
    wire = history[-1].details["args"]
    assert set(wire) == {"op", "phases"}
    assert json.loads(wire["phases"]) == phases


def test_todo_history_preserves_exact_phase_selector_and_marks_partial_names() -> None:
    from local_operator.mobile.projection import TOOL_ARGS_CHARS

    for name in ("A  B", " A\tB ", "👌" * TOOL_ARGS_CHARS, "a" * TOOL_ARGS_CHARS + "b"):
        call = ToolCall(id="phase", name="todo", arguments={"op": "done", "phase": name})
        result = ToolResult(
            tool_call_id="phase", tool_name="todo", content=[TextContent(text="ok")]
        )
        history = fold_messages_to_entries(
            [Message.assistant(tool_calls=[call]), Message.tool_result(result)]
        )
        details = history[-1].details
        if len(name) <= TOOL_ARGS_CHARS:
            assert details["args"]["phase"] == name
            assert "todo_phase_truncated" not in details
        else:
            assert len(details["args"]["phase"]) == TOOL_ARGS_CHARS
            assert details["todo_phase_truncated"] is True


def test_todo_multi_phase_structure_preserved() -> None:
    """A real multi-phase store maps to TodoPhase/TodoItem with every field —
    text/status/reason — intact and phase order preserved."""
    fold = make_fold()
    fold.set_todos(
        [
            {
                "name": "Design",
                "items": [
                    {"text": "sketch", "status": "done"},
                    {"text": "review", "status": "dropped"},
                ],
            },
            {
                "name": "Build",
                "items": [
                    {"text": "impl", "status": "pending"},
                    {"text": "deploy", "status": "blocked", "reason": "waiting on infra"},
                ],
            },
        ]
    )
    phases = fold.projection.todos
    assert [p.name for p in phases] == ["Design", "Build"]
    assert [t.text for t in phases[0].items] == ["sketch", "review"]
    blocked = phases[1].items[1]
    assert blocked.status == "blocked"
    assert blocked.reason == "waiting on infra"
    # to_json is the wire shape the front-end reads: nested phase → items.
    wire = phases[1].to_json()
    assert wire == {
        "name": "Build",
        "items": [
            {"text": "impl", "status": "pending", "reason": ""},
            {"text": "deploy", "status": "blocked", "reason": "waiting on infra"},
        ],
    }


def test_todo_legacy_flat_list_coerced_to_one_phase() -> None:
    """A hand-attached legacy flat list (item dicts at the top level, no phase
    wrapper) is coerced via ``_as_phases`` to a single implicit "Todos" phase
    rather than rendering empty-text rows — the bug the phased callers exposed."""
    fold = make_fold()
    fold.set_todos([{"text": "a", "status": "pending"}, {"text": "b", "status": "done"}])
    assert len(fold.projection.todos) == 1
    assert fold.projection.todos[0].name == "Todos"
    assert [t.text for t in fold.projection.todos[0].items] == ["a", "b"]


def test_todo_open_count_across_phases() -> None:
    """The session-list ``todos_open`` badge counts open (pending OR blocked)
    items across ALL phases; done/dropped never count."""
    fold = make_fold()
    fold.set_todos(
        [
            {
                "name": "A",
                "items": [
                    {"text": "1", "status": "pending"},
                    {"text": "2", "status": "done"},
                ],
            },
            {
                "name": "B",
                "items": [
                    {"text": "3", "status": "blocked", "reason": "x"},
                    {"text": "4", "status": "dropped"},
                    {"text": "5", "status": "pending"},
                ],
            },
        ]
    )
    # Mirror the daemon's list-summary arithmetic: pending + blocked across
    # phases = 3 (items 1, 3, 5), done/dropped excluded.
    p = fold.projection
    open_count = sum(
        1 for phase in p.todos for t in phase.items if t.status in ("pending", "blocked")
    )
    assert open_count == 3


def test_summarize_args_priority_and_compaction() -> None:
    assert _summarize_args("write", {"path": "/p/q.py", "content": "long"}) == "/p/q.py"
    assert _summarize_args("bash", {"command": "ls -la"}) == "ls -la"
    long_value = "x" * 200
    assert len(_summarize_args("read", {"path": long_value})) <= 80
    assert _summarize_args("noop", {}) == "noop"


def test_summarize_args_ask_extracts_first_question_and_avoids_raw_dump() -> None:
    assert (
        _summarize_args(
            "ask",
            {
                "timeout": "45m",
                "questions": [
                    {"id": "q1", "question": "Which region should we deploy to?"},
                    {"id": "q2", "question": "Enable canary?"},
                ],
            },
        )
        == "Which region should we deploy to?"
    )
    # Legacy string arrays are structured; a scalar collection is ambiguous.
    assert _summarize_args("ask", {"timeout": "45m", "questions": ["Deploy?"]}) == "Deploy?"
    assert _summarize_args("ask", {"questions": "[{'question': 'Confirm rollback?'}]"}) == "ask"
    assert _summarize_args("ask", {"questions": [None, "Confirm rollback?"]}) == "ask"
    # Blank leading prompts do not hide the first readable question.
    assert (
        _summarize_args(
            "ask",
            {
                "questions": [
                    "   ",
                    {"id": "q1", "question": "   "},
                    {"id": "q2", "question": "Proceed with migration?"},
                ]
            },
        )
        == "Proceed with migration?"
    )
    # Legacy single-question shape (`args.question`).
    assert _summarize_args("ask", {"question": "Approve release?", "timeout": "10m"}) == (
        "Approve release?"
    )
    # Compacts long questions to the uniform 80-char row cap.
    bounded = _summarize_args("ask", {"questions": [{"question": "Q" * 160}]})
    assert len(bounded) <= 80 and bounded.endswith("…")
    # Never leaks `timeout=45m`, `questions=[...]`, or object reprs when unreadable.
    assert _summarize_args("ask", {"timeout": "45m", "questions": []}) == "ask"
    assert _summarize_args("ask", {"questions": [{"question": {"nested": 1}}]}) == "ask"
    assert _summarize_args("ask", {"question": {"nested": 1}, "timeout": "45m"}) == "ask"
    assert _summarize_args("ask", {"relay": "sess-1/a-1234", "timeout": "45m"}) == "ask"
    assert _summarize_args("ask", {}) == "ask"


def test_sessions_file_rows_name_the_direction_device_file_and_session() -> None:
    for op, path, shown in (
        ("pull", "scratchpad://shots/final%20shot.png", "final shot.png"),
        ("pull", "attachment:" + "a" * 32, "attachment:" + "a" * 32),
        ("push", "/private/work/design.png", "design.png"),
        ("push", r"C:\work\design.png", "design.png"),
    ):
        args = {"op": op, "peer": "laptop", "path": path, "session": "abcdef123456"}
        assert _summarize_args("sessions", args) == f"{op} · laptop · {shown} · abcdef123456"
    malformed = {"op": "pull", "peer": "mac\nbook", "path": "scratchpad://a%1Bb%0Ac.txt"}
    assert _summarize_args("sessions", malformed) == "pull · mac book · a b c.txt · ?"


def test_summarize_args_sessions_rows_are_the_shared_decision() -> None:
    """PR C: the phone's sessions summary comes from ``harness/rows.py``.

    The SAME function the TUI's tool card calls (``sessions_row_summary``), so
    the two surfaces cannot disagree about one call; these literals pin the
    contract at the phone's edge, and the TUI's own tests pin the same strings
    on the terminal's. The generic ``op=…`` fallback this replaces never drew
    the op at all — a `stop` and a `peek` on one session rendered identical
    rows — and the op now leads because both rows shed from the right.
    """
    assert (
        _summarize_args("sessions", {"op": "spawn", "name": "night-audit", "prompt": "go"})
        == "spawn · workstream · night-audit"
    )
    assert (
        _summarize_args(
            "sessions", {"op": "spawn", "prompt": "fix the shard", "visibility": "ephemeral"}
        )
        == "spawn · ephemeral · fix the shard"
    )
    assert (
        _summarize_args("sessions", {"op": "stop", "target": "release-crew"})
        == "stop · release-crew"
    )
    assert _summarize_args("sessions", {"op": "stop", "pid": 48213}) == "stop · pid 48213"
    assert (
        _summarize_args("sessions", {"op": "resume", "session": "abcdef123456"})
        == "resume · session abcdef123456"
    )
    assert (
        _summarize_args("sessions", {"op": "peek", "target": "release-crew", "steps": 12})
        == "peek · release-crew · last 12"
    )
    # R1 (round 1): `query` is the discriminator that survives beside a
    # window — `query` + `steps=N` is the tool's own "N around the match"
    # (its validation keeps `steps` as the size of the match window), so a
    # row painting "last 6" claimed a tail read this call never makes.
    assert (
        _summarize_args(
            "sessions", {"op": "peek", "target": "release-crew", "query": "needle", "steps": 6}
        )
        == "peek · release-crew · search needle · 6 around"
    )
    assert (
        _summarize_args("sessions", {"op": "peek", "target": "release-crew", "query": "needle"})
        == "peek · release-crew · search needle"
    )
    assert (
        _summarize_args("sessions", {"op": "list", "include_stored": True, "query": "flaky shard"})
        == "list · stored · flaky shard"
    )
    assert _summarize_args("sessions", {"op": "list"}) == "list"
    assert _summarize_args("sessions", {"op": "stop"}) == "stop · ?"
    # R1-6 (session park): park names its target; no address is the self-park.
    assert _summarize_args("sessions", {"op": "park", "pid": 48213}) == "park · pid 48213"
    assert _summarize_args("sessions", {"op": "park", "target": "crew"}) == "park · crew"
    assert _summarize_args("sessions", {"op": "park"}) == "park · self"
    # A live row describes a request; success belongs to the runtime receipt.
    assert _summarize_args("sessions", {"op": "goal"}) == "goal · status"
    assert (
        _summarize_args("sessions", {"op": "goal", "prompt": "fix\nCSV"}) == "goal · set · fix CSV"
    )
    assert _summarize_args("sessions", {"op": "loop"}) == "loop · status"
    assert _summarize_args("sessions", {"op": "loop", "prompt": "123"}) == "loop · start · 123"
    assert _summarize_args("sessions", {"op": "loop", "iterations": 3}) == "loop · start · ×3"
    assert _summarize_args("sessions", {"op": "loop", "stop": True}) == "loop · stop"
    assert _summarize_args("sessions", {"op": "frobnicate"}) == "frobnicate"
    # R2 (round 1): a degenerate call stands on the tool name, exactly as the
    # TUI's row does — `sessions_row_summary` returns "" when even the op is
    # unreadable, and the substitution back to the name is the contract both
    # hosts document (a bare `sessions` beats a blank summary cell).
    assert _summarize_args("sessions", {}) == "sessions"
    assert _summarize_args("sessions", {"op": None}) == "sessions"
    # This module's uniform cap still bounds the row: a long name cannot make
    # a projection repaint carry an unbounded string.
    bounded = _summarize_args("sessions", {"op": "spawn", "name": "x" * 300})
    assert len(bounded) <= 80 and bounded.endswith("…")


def test_diff_counts_only_from_reported_details() -> None:
    assert _diff_counts(None) == (0, 0)
    assert _diff_counts({}) == (0, 0)
    assert _diff_counts({"added": 3, "removed": 1}) == (3, 1)
    assert _diff_counts({"lines_added": "5", "lines_removed": 2}) == (5, 2)
    assert _diff_counts({"added": "junk"}) == (0, 0)


def test_a_live_notice_carries_its_severity_to_the_phone() -> None:
    """Design round 1, D1: a LIVE notice must arrive with its tier.

    ``NoticeRow`` reads the glyph and the ink from ``details.severity`` alone,
    so a fold that drops it draws a ``warning`` truncation as the quiet ``·``
    in ``text-ink-dim`` -- and then flips the SAME event to amber ``!`` on the
    next refresh, when it arrives through the replay fold, which carries the
    field. The two produces must agree, so this asserts the live entry against
    the replayed one rather than against a literal.
    """
    from local_operator.mobile.projection import fold_messages_to_entries

    fold = make_fold()
    live = NoticeEvent(text="the model hit the output limit", kind="warning")
    fold.fold_event(live)
    live_entry = fold.projection.transcript[-1]
    assert live_entry.kind == "notice"
    assert live_entry.details["severity"] == "warning"

    # The same event as a REPLAYED row (the message the harness journals), read
    # through the fold that has always carried the tier.
    replayed = fold_messages_to_entries(
        [
            Message(
                role="assistant",
                content=[TextContent(text="partial answer")],
                id="a1",
                stop_reason="length",
            )
        ]
    )
    replayed_notices = [e for e in replayed if e.kind == "notice"]
    assert replayed_notices, "the replay fold must also emit the notice row"
    assert live_entry.details["severity"] == replayed_notices[-1].details["severity"]

    # All three kinds map across, not just the one this PR made visible.
    for kind in ("info", "warning", "error"):
        fold.fold_event(NoticeEvent(text=f"note {kind}", kind=kind))
        assert fold.projection.transcript[-1].details["severity"] == kind


def test_projection_version_bumps_on_every_fold() -> None:
    fold = make_fold()
    v0 = fold.projection.version
    fold.fold_event(NoticeEvent(text="hi"))
    assert fold.projection.version > v0


def test_pending_queue_shows_front_and_counts() -> None:
    """A parallel tool batch opens several approvals at once. The fold must
    show the FRONT one and report the total, and clearing one by id must
    surface the next — not dismiss every sibling (the mobile hang report)."""
    fold = make_fold()
    a = PendingRequest(request_id="a", kind="approval", title="bash")
    b = PendingRequest(request_id="b", kind="approval", title="write")
    fold.push_pending(a)
    fold.push_pending(b)
    assert fold.projection.pending is a
    assert fold.projection.pending_count == 2

    # Answering the FRONT reveals the next, count decrements.
    fold.pop_pending("a")
    assert fold.projection.pending is b
    assert fold.projection.pending_count == 1

    # Answering an out-of-order id (the second card) is honoured too.
    fold.pop_pending("b")
    assert fold.projection.pending is None
    assert fold.projection.pending_count == 0


def test_pop_pending_out_of_order_keeps_the_other_card() -> None:
    """Concurrent gates settle in whatever order the user answers, not the
    order enqueued: popping the second must leave the first still showing."""
    fold = make_fold()
    fold.push_pending(PendingRequest(request_id="a", kind="approval", title="bash"))
    fold.push_pending(PendingRequest(request_id="b", kind="ask", title="which?"))
    fold.pop_pending("b")
    assert fold.projection.pending is not None
    assert fold.projection.pending.request_id == "a"
    assert fold.projection.pending_count == 1


def test_set_pending_still_replaces_for_the_tui_mirror() -> None:
    """The TUI-mirror handle uses set_pending: the terminal serializes its own
    approvals, so the phone mirrors exactly one card or none."""
    fold = make_fold()
    fold.push_pending(PendingRequest(request_id="a", kind="approval", title="bash"))
    fold.set_pending(PendingRequest(request_id="z", kind="ask", title="q"))
    assert fold.projection.pending_count == 1
    assert fold.projection.pending is not None
    assert fold.projection.pending.request_id == "z"
    fold.set_pending(None)
    assert fold.projection.pending is None
    assert fold.projection.pending_count == 0


def test_image_refs_are_index_and_mime_only() -> None:
    """User-turn attachments project as lightweight references (image-only
    index + mime), never bytes — the pixels are fetched lazily so a per-token
    repaint stays small. A text caption does not shift the index."""
    message = Message.user(
        "look at these",
        [
            ImageContent(data="AAAA", mime_type="image/png"),
            ImageContent(data="BBBB", mime_type="image/jpeg"),
        ],
    )
    refs = _image_refs(message)
    assert refs == [
        {"index": 0, "mime_type": "image/png"},
        {"index": 1, "mime_type": "image/jpeg"},
    ]
    # No base64 leaks into the reference.
    assert all("data" not in r for r in refs)


def test_history_fold_carries_image_refs_on_user_rows() -> None:
    fold = make_fold()
    history: list[AgentMessage] = [
        Message.user("with a shot", [ImageContent(data="AAAA", mime_type="image/png")]),
    ]
    fold.fold_history(history)
    user_rows = [e for e in fold.projection.transcript if e.kind == "user"]
    assert len(user_rows) == 1
    assert user_rows[0].images == [{"index": 0, "mime_type": "image/png"}]


def test_absorb_user_event_upgrades_echoed_row_with_image_refs() -> None:
    """A phone-sent prompt is echoed WITHOUT refs (the handle has no persisted
    id yet); the real MessageStartEvent then carries the attachments, and the
    fold must upgrade the echoed row in place so the sender sees thumbnails."""
    fold = make_fold()
    fold.note_user_message("with a shot")  # optimistic echo, no images
    echoed = fold.projection.transcript[-1]
    assert echoed.images == []

    message = Message.user("with a shot", [ImageContent(data="AAAA", mime_type="image/png")])
    added = fold.absorb_user_event(message)
    assert added is False  # de-duped, not a second row
    assert len([e for e in fold.projection.transcript if e.kind == "user"]) == 1
    upgraded = fold.projection.transcript[-1]
    assert upgraded.id == message.id
    assert upgraded.images == [{"index": 0, "mime_type": "image/png"}]


# --- issue #231: user echoes de-duped by id, not by a 3-entry tail window ----


def test_a_phone_steer_is_not_repainted_once_assistant_rows_push_it_out() -> None:
    """Issue #231, reproduced: the defect the tail window guaranteed.

    A phone steer is echoed optimistically, then the turn keeps running — the
    engine only drains the steering queue at a LATER tool boundary, so by the
    time the message's own ``MessageStartEvent`` arrives the echo is several
    assistant rows back. The three-entry scan could no longer see it and
    painted the steer a second time. The registry keys on the message id, so
    distance from the tail is irrelevant.
    """
    fold = make_fold()
    command_id = "cmd-steer-1"
    fold.note_user_message("use the other endpoint", steer=True, message_id=command_id)
    assert len([e for e in fold.projection.transcript if e.kind == "steer"]) == 1

    # The turn goes on: four assistant rows push the echo well past the window
    # the old scan looked at.
    for index in range(4):
        fold.fold_event(
            MessageStartEvent(message=Message.assistant(f"still working {index}")),
        )
    assert len(fold.projection.transcript) == 5

    # Only NOW is the steer drained and announced, carrying the id the handle
    # supplied as the message id.
    fold.absorb_user_event(Message.user("use the other endpoint", id=command_id))

    rows = [e for e in fold.projection.transcript if e.text == "use the other endpoint"]
    assert len(rows) == 1, "the drain repainted a steer already on the phone"
    assert rows[0].kind == "steer", "the echo's own row survives, not a fresh user row"


def test_absorb_user_event_returns_false_for_a_registered_echo() -> None:
    """The de-dupe contract the callers read: a registered echo is folded into
    the existing row, so the fold reports it did NOT add one."""
    fold = make_fold()
    fold.note_user_message("already on screen", steer=True, message_id="cmd-2")
    added = fold.absorb_user_event(Message.user("already on screen", id="cmd-2"))
    assert added is False
    assert len([e for e in fold.projection.transcript if e.text == "already on screen"]) == 1


def test_a_distinct_message_with_colliding_words_still_paints() -> None:
    """The mirror image of the same defect: a genuinely NEW message whose text
    matched a recent row was swallowed by the window. Different id, different
    message, so it must appear."""
    fold = make_fold()
    fold.note_user_message("continue", steer=True, message_id="cmd-3")
    fold.absorb_user_event(Message.user("continue", id="a-different-message"))
    rows = [e for e in fold.projection.transcript if e.text == "continue"]
    assert len(rows) == 2, "a distinct message must not be eaten by a word collision"


def test_a_registered_echo_row_is_not_consumed_by_a_colliding_neighbour() -> None:
    """The tail fallback (for handles with no id) must not spend a row that has
    an EXACT event coming: that row's own announcement would then find its
    entry gone and paint the duplicate this issue exists to remove."""
    fold = make_fold()
    fold.note_user_message("same words", steer=True, message_id="cmd-4")

    # An id-less announcement carrying the same words: not the registered
    # steer's, so it paints rather than consuming that row.
    fold.absorb_user_event(Message.user("same words", id="foreign"))
    assert len([e for e in fold.projection.transcript if e.text == "same words"]) == 2

    # The registered steer's own event still upgrades its row, adding nothing.
    fold.absorb_user_event(Message.user("same words", id="cmd-4"))
    assert len([e for e in fold.projection.transcript if e.text == "same words"]) == 2


def test_the_echoed_row_adopts_the_persisted_message_id() -> None:
    """The row is keyed by the command id until the real message arrives; from
    then on it must carry the message id, which is what a later history fold
    and the web client's list reconciliation agree on."""
    fold = make_fold()
    fold.note_user_message("key me", steer=True, message_id="cmd-5")
    assert fold.projection.transcript[-1].id == "cmd-5"
    fold.absorb_user_event(Message.user("key me", id="cmd-5"))
    assert fold.projection.transcript[-1].id == "cmd-5"


def test_a_legacy_handle_without_an_id_keeps_the_tail_dedup() -> None:
    """A handle that supplies no id (older/third-party) still de-dupes its own
    echo through the historical tail scan — the compatibility path."""
    fold = make_fold()
    fold.note_user_message("no id supplied", steer=True)
    added = fold.absorb_user_event(Message.user("no id supplied"))
    assert added is False
    assert len([e for e in fold.projection.transcript if e.text == "no id supplied"]) == 1


def test_legacy_echo_is_consumed_once_and_never_anchors_a_pending_steer() -> None:
    fold = make_fold()
    fold.absorb_user_event(Message.user("start", id="start"))
    fold.note_user_message("again", steer=True, message_id="exact")
    fold.note_user_message("again", steer=True)
    assert not fold.absorb_user_event(Message.user("again", id="exact"))
    assert fold.projection.steer_journal_order == {"exact": "start"}
    legacy = Message.user("again", id="legacy")
    assert not fold.absorb_user_event(legacy)
    assert not fold.absorb_user_event(legacy)  # redelivery
    assert fold.absorb_user_event(Message.user("again", id="fresh"))
    assert [(row.id, row.kind) for row in fold.projection.transcript] == [
        ("start", "user"),
        ("exact", "steer"),
        ("legacy", "steer"),
        ("fresh", "user"),
    ]


def test_legacy_echo_retired_on_tail_trim_and_history_rebuild(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("local_operator.mobile.projection.PROJECTION_TRANSCRIPT_LIMIT", 3)
    fold = make_fold()
    first = Message.user("inherited")
    fold.fold_history([first])
    fold.note_user_message("again", steer=True)
    fold.absorb_user_event(Message.user("next"))
    fold.absorb_user_event(Message.user("next again"))
    assert not fold._pending_user_echoes
    assert fold.absorb_user_event(Message.user("again"))

    fold.note_user_message("again")
    fold.fold_history([Message.user("again")])
    assert not fold._pending_user_echoes
    assert fold.absorb_user_event(Message.user("again"))


# --- a $skill payload paints the typed line on the LIVE fold too ----------------


def _skill_payload(text: str, *, body: str = "SKILL_BODY_MARKER") -> str:
    """A `$skill` payload in the shape ``skills.invoke.render_skill_block`` writes."""
    from local_operator.skills.invoke import render_skill_block

    return f"{text}\n\n{render_skill_block([('research', body)])}"


def test_a_live_skill_row_matches_the_replay_row() -> None:
    """The live fold must paint what replay paints for a ``$skill`` payload.

    A modern invocation persists as the typed line plus a tail
    ``<operator-skills>`` block (``skills.invoke.render_skill_block``). Replay
    has stripped that block since it shipped; the live paths painted the raw
    payload, so a TUI-typed invocation showed the whole SKILL.md body on an
    attached phone until the next full repaint — and a phone-sent steer echoed
    the same body (SKM-D2).
    """
    typed = "$research fix it"
    sent = _skill_payload(typed)

    from local_operator.mobile.projection import fold_messages_to_entries

    live = make_fold()
    assert live.absorb_user_event(Message.user(sent, id="skill-live-1")) is True
    replay = fold_messages_to_entries([Message.user(sent, id="skill-replay-1")])

    live_row = live.projection.transcript[-1]
    assert live_row.text == typed
    assert live_row.text == replay[0].text
    assert "SKILL_BODY_MARKER" not in live_row.text


def test_a_phone_steer_echo_strips_the_skill_block() -> None:
    """The queued steer row is registered before the payload comes back, so it
    must already read as the typed line: the echo is matched to the queued
    message by id and the envelope branch does not rewrite a plain row."""
    typed = "$research fix it"
    sent = _skill_payload(typed)

    fold = make_fold()
    fold.note_user_message(sent, steer=True, message_id="cmd-skill")
    assert fold.absorb_user_event(Message.user(sent, id="cmd-skill")) is False

    rows = [entry for entry in fold.projection.transcript if entry.kind == "steer"]
    assert len(rows) == 1
    assert rows[0].text == typed


def test_a_legacy_echo_reconciles_across_the_skill_block() -> None:
    """The id-less tail fallback compares the TYPED line on both sides: the
    echo row holds the stripped text while the event carries the payload, so a
    raw comparison would paint the skill body twice under two ids."""
    typed = "$research fix it"
    sent = _skill_payload(typed)

    fold = make_fold()
    fold.note_user_message(sent, steer=True)
    assert fold.absorb_user_event(Message.user(sent)) is False

    rows = [entry for entry in fold.projection.transcript if entry.kind in ("user", "steer")]
    assert len(rows) == 1
    assert rows[0].text == typed


def test_a_history_fold_clears_pending_echoes() -> None:
    """A wholesale rebuild replaces the rows the entries pointed at, so a
    surviving entry would reference a row no longer in the transcript."""
    fold = make_fold()
    fold.note_user_message("pending across the fold", steer=True, message_id="cmd-6")
    assert fold._pending_user_echoes
    fold.fold_history([Message.user("something else entirely")])
    assert fold._pending_user_echoes == {}


def test_a_promoted_compose_key_rekeys_the_phone_row_instead_of_appending() -> None:
    """The phone must show ONE row for a call whose id arrived late.

    ``_tool_row`` correlates by ``tool_call_id``. A provider that sends the
    name before the id makes the loop announce the row under ``compose:0`` and
    then promote it to the real id on one frame naming both. Without honouring
    that hand-off the lookup misses, a SECOND row is appended, and the
    placeholder row is left composing forever because every later start and end
    carries the real id.

    The entry's own ``id`` deliberately does not move: clients diff the
    transcript by row id, so re-identifying a row mid-turn would read as the
    row being replaced rather than updated.
    """
    fold = make_fold()
    fold.fold_event(AgentStartEvent(generation=1))
    fold.fold_event(
        ToolCallComposeEvent(tool_call_id="compose:0", tool_name="bash", argument_bytes=8)
    )
    tool_rows = [row for row in fold.projection.transcript if row.kind == "tool"]
    assert len(tool_rows) == 1
    original_row_id = tool_rows[0].id

    fold.fold_event(
        ToolCallComposeEvent(
            tool_call_id="real_0",
            tool_name="bash",
            argument_bytes=64,
            supersedes_tool_call_id="compose:0",
        )
    )
    tool_rows = [row for row in fold.projection.transcript if row.kind == "tool"]
    assert len(tool_rows) == 1
    assert tool_rows[0].id == original_row_id
    assert tool_rows[0].tool_call_id == "real_0"

    # The real start and end settle THAT row rather than opening another.
    fold.fold_event(ToolExecutionStartEvent(tool_call_id="real_0", tool_name="bash", args={}))
    fold.fold_event(
        ToolExecutionEndEvent(
            tool_call_id="real_0",
            tool_name="bash",
            result=ToolResult(
                tool_call_id="real_0", content=[TextContent(text="ok")], is_error=False
            ),
        )
    )
    tool_rows = [row for row in fold.projection.transcript if row.kind == "tool"]
    assert len(tool_rows) == 1
    assert tool_rows[0].tool_state == "done"


def test_a_compose_event_without_the_supersedes_field_is_unchanged() -> None:
    """An older runtime omits the field; the phone must behave as before."""
    fold = make_fold()
    fold.fold_event(AgentStartEvent(generation=1))
    fold.fold_event(ToolCallComposeEvent(tool_call_id="c1", tool_name="bash", argument_bytes=8))
    fold.fold_event(ToolCallComposeEvent(tool_call_id="c2", tool_name="bash", argument_bytes=8))
    tool_rows = [row for row in fold.projection.transcript if row.kind == "tool"]
    assert [row.tool_call_id for row in tool_rows] == ["c1", "c2"]


def test_a_repeated_supersession_does_not_disturb_an_already_rekeyed_row() -> None:
    """The hand-off is repeated on every later frame and must stay idempotent.

    The second and third promotions find no placeholder to move, so they take
    the ordinary path and update the row already keyed by the real id rather
    than appending another.
    """
    fold = make_fold()
    fold.fold_event(AgentStartEvent(generation=1))
    fold.fold_event(
        ToolCallComposeEvent(tool_call_id="compose:0", tool_name="bash", argument_bytes=5)
    )
    for size in (10, 20, 30):
        fold.fold_event(
            ToolCallComposeEvent(
                tool_call_id="real_0",
                tool_name="bash",
                argument_bytes=size,
                supersedes_tool_call_id="compose:0",
            )
        )
    tool_rows = [row for row in fold.projection.transcript if row.kind == "tool"]
    assert len(tool_rows) == 1
    assert tool_rows[0].tool_call_id == "real_0"
    assert tool_rows[0].details["argument_bytes"] == 30


def test_a_cut_off_turn_still_offers_the_phones_resume_affordance() -> None:
    """MAJOR-1: a cut-off must not read as "completed" on the phone.

    ``stop_reason`` is the wire fact ``composer.tsx`` gates
    ``interrupted — tap to resume`` on, and the taxonomy flip reports a cut-off
    as ``aborted=False, error=<notice>`` — so folding ``aborted`` alone told the
    phone the turn had FINISHED and silently removed the only recovery
    affordance for exactly the sessions the operator reports losing. A cut-off
    did not complete; it was cut off, which is what ``cut_off``/``cut_off_cause``
    states.
    """
    from local_operator.incidents import format_cut_off_notice, render_cut_off_reason

    fold = ProjectionFold(SessionProjection(session_id="cutoff-phone", pid=1))
    fold.fold_event(
        AgentEndEvent(
            generation=1,
            aborted=False,
            error=format_cut_off_notice("owner-lost"),
            cut_off=render_cut_off_reason("owner-lost"),
            cut_off_cause="owner-lost",
        )
    )
    assert fold.projection.streaming is False
    assert fold.projection.stop_reason == "aborted"

    # The control: a clean end still reads as a completion, or every finished
    # turn would offer a pointless resume.
    clean = ProjectionFold(SessionProjection(session_id="clean-phone", pid=1))
    clean.fold_event(AgentEndEvent(generation=1))
    assert clean.projection.stop_reason == "completed"


def test_a_terminal_dictation_frame_queues_the_phone_row_and_the_activity_line() -> None:
    """The phone is a consumer of the same frames, and it kept the same lie.

    A call queued behind a long sibling was rendered ``dictating <tool>`` on the
    phone for the sibling's whole run — the row AND the activity line above it —
    because the compose frame was the last thing that surface heard about the
    call. The producer now sends one more frame saying the dictation is over,
    and the phone has to read it as the TUI does: the row is ``queued`` (live,
    waiting, executing nothing) and the line says what the harness is waiting
    for rather than what the model finished writing.
    """
    fold = make_fold()
    fold.fold_event(AgentStartEvent(generation=1))
    fold.fold_event(
        ToolCallComposeEvent(tool_call_id="call_wake", tool_name="wake", argument_bytes=14)
    )
    row = [entry for entry in fold.projection.transcript if entry.kind == "tool"][0]
    assert row.tool_state == "composing"
    assert fold.projection.activity == "dictating wake"

    fold.fold_event(
        ToolCallComposeEvent(
            tool_call_id="call_wake",
            tool_name="wake",
            argument_bytes=14,
            dictation_complete=True,
        )
    )
    row = [entry for entry in fold.projection.transcript if entry.kind == "tool"][0]
    assert row.tool_state == "queued"
    assert len([entry for entry in fold.projection.transcript if entry.kind == "tool"]) == 1
    assert "waiting to run wake" in fold.projection.activity

    # ...and the call still becomes a running row, then a finished one. `queued`
    # is a state on the way, not a verdict.
    fold.fold_event(
        ToolExecutionStartEvent(tool_call_id="call_wake", tool_name="wake", args={"text": "30m"})
    )
    row = [entry for entry in fold.projection.transcript if entry.kind == "tool"][0]
    assert row.tool_state == "running"


def test_a_never_run_verdict_fails_the_phone_row_with_the_reason() -> None:
    """The phone has no retirement pass, so the verdict has to settle it there.

    A planning failure, a duplicate id or a steering skip leaves the row
    announcing the call with nothing else coming: no start, no end. The reason
    rides the terminal compose frame, and it is what the row must show — a row
    that merely stopped saying ``dictating`` would leave the phone unable to tell
    "queued" from "dead".
    """
    fold = make_fold()
    fold.fold_event(AgentStartEvent(generation=1))
    fold.fold_event(
        ToolCallComposeEvent(tool_call_id="call_x", tool_name="wake", argument_bytes=14)
    )
    fold.fold_event(
        ToolCallComposeEvent(
            tool_call_id="call_x",
            tool_name="wake",
            argument_bytes=14,
            dictation_complete=True,
            not_run_reason="Tool not found: wake",
        )
    )
    row = [entry for entry in fold.projection.transcript if entry.kind == "tool"][0]
    assert row.tool_state == "failed"
    assert row.error == "Tool not found: wake"
    assert row.summary == "Tool not found: wake"


def test_a_skipped_verdict_interrupts_the_phone_row_with_the_reason() -> None:
    """The same terminal frame that painted `failed` now paints the interruption.

    The frame carries `not_run_kind="skipped"` — the operator steered the turn
    away before this call ran — so the row takes the phone's interrupted tier
    (the state the retirement fold already uses for a call nothing settled)
    instead of the failure wash, while the harness's reason stays ON the row,
    one tap away, exactly as the planning-fault arm keeps it.
    """
    fold = make_fold()
    fold.fold_event(AgentStartEvent(generation=1))
    fold.fold_event(
        ToolCallComposeEvent(tool_call_id="call_x", tool_name="wake", argument_bytes=14)
    )
    fold.fold_event(
        ToolCallComposeEvent(
            tool_call_id="call_x",
            tool_name="wake",
            argument_bytes=14,
            dictation_complete=True,
            not_run_reason="Tool call skipped: interrupted by steering.",
            not_run_kind="skipped",
        )
    )
    row = [entry for entry in fold.projection.transcript if entry.kind == "tool"][0]
    assert row.tool_state == "interrupted"
    assert row.error == "Tool call skipped: interrupted by steering."
    assert row.summary == row.error


def test_a_verdict_for_a_call_that_already_started_is_not_applied() -> None:
    """The phone's own guard, matching the TUI's running registry.

    A relayed or replayed terminal frame can reach a surface after its call's
    start — a seed folded out of order, an attach re-reading the relay — and the
    verdict describes a row that has outgrown it. Without the guard the row of a
    call the user is watching execute was relabelled ``failed`` on the phone,
    and because the terminal frame also carries ``dictation_complete``, the next
    arm would have walked it back to ``queued``: two lies instead of one.
    """
    fold = make_fold()
    fold.fold_event(AgentStartEvent(generation=1))
    fold.fold_event(
        ToolCallComposeEvent(tool_call_id="call_x", tool_name="wake", argument_bytes=14)
    )
    fold.fold_event(
        ToolExecutionStartEvent(tool_call_id="call_x", tool_name="wake", args={"text": "30m"})
    )
    running = [entry for entry in fold.projection.transcript if entry.kind == "tool"][0]
    assert running.tool_state == "running"
    was_summary = running.summary

    fold.fold_event(
        ToolCallComposeEvent(
            tool_call_id="call_x",
            tool_name="wake",
            argument_bytes=14,
            dictation_complete=True,
            not_run_reason="Duplicate call id 'call_x' skipped",
        )
    )

    row = [entry for entry in fold.projection.transcript if entry.kind == "tool"][0]
    assert row.tool_state == "running", "a started call is not relabelled never-run"
    assert row.summary == was_summary
    assert row.error == ""


def test_late_frames_cannot_touch_a_settled_interrupted_row() -> None:
    """Review round 1, M1: `interrupted` is the fourth TERMINAL state.

    Three late-frame orders leaked while it was missing from the guard, and
    each is pinned here with the frame that walked it: a duplicate-id twin
    verdict re-reddened a user-stopped row (`failed`), a skipped verdict
    overwrote the abort receipt, and an older dictation frame walked a settled
    skipped row back to `composing`. Every row state in the tuple must survive
    the same frame classes the running-row test above covers — the phone's
    states are `running`/`done`/`failed`/`interrupted`, so the guard reads the
    same four.
    """
    fold = make_fold()
    fold.fold_event(AgentStartEvent(generation=1))
    fold.fold_event(
        ToolExecutionStartEvent(tool_call_id="c1", tool_name="bash", args={"command": "sleep 30"})
    )
    fold.fold_event(
        ToolExecutionEndEvent(
            tool_call_id="c1",
            tool_name="bash",
            result=ToolResult(
                tool_call_id="c1",
                tool_name="bash",
                is_error=True,
                content=[TextContent(text="aborted (stop): sleep 30")],
                details={"__fault": "aborted"},
                duration_s=2.4,
            ),
        )
    )
    row = [entry for entry in fold.projection.transcript if entry.kind == "tool"][0]
    assert row.tool_state == "interrupted"
    receipt = row.error
    assert "aborted (stop)" in receipt

    # (a) The twin-order the duplicate_id fault exists for: a late verdict for
    # a re-used id must not re-redden the stopped call.
    fold.fold_event(
        ToolCallComposeEvent(
            tool_call_id="c1",
            tool_name="bash",
            dictation_complete=True,
            not_run_reason="Duplicate call id 'c1' skipped.",
            not_run_kind="duplicate_id",
        )
    )
    assert row.tool_state == "interrupted", "a stopped row is not re-reddened by a late twin"
    assert row.error == receipt

    # (b) A late skipped verdict must not overwrite the abort receipt.
    fold.fold_event(
        ToolCallComposeEvent(
            tool_call_id="c1",
            tool_name="bash",
            dictation_complete=True,
            not_run_reason="Tool call skipped: interrupted by steering.",
            not_run_kind="skipped",
        )
    )
    assert row.tool_state == "interrupted"
    assert row.error == receipt, "the abort receipt is the row's, not the late frame's"

    # (c) A settled skipped row + an OLDER dictation frame: once it has a
    # verdict, the row cannot be walked back to `composing`.
    settle = make_fold()
    settle.fold_event(AgentStartEvent(generation=1))
    settle.fold_event(ToolCallComposeEvent(tool_call_id="c9", tool_name="wake", argument_bytes=14))
    settle.fold_event(
        ToolCallComposeEvent(
            tool_call_id="c9",
            tool_name="wake",
            argument_bytes=14,
            dictation_complete=True,
            not_run_reason="Tool call skipped: interrupted by steering.",
            not_run_kind="skipped",
        )
    )
    skipped = [entry for entry in settle.projection.transcript if entry.kind == "tool"][0]
    assert skipped.tool_state == "interrupted"
    was_summary = skipped.summary
    settle.fold_event(ToolCallComposeEvent(tool_call_id="c9", tool_name="wake", argument_bytes=14))
    assert skipped.tool_state == "interrupted", "a settled row is not walked back to composing"
    assert skipped.summary == was_summary


def test_a_duplicate_id_winner_clears_the_losers_failure_text() -> None:
    """The revive path drops the failure TEXT with the failure STATE.

    Two calls can share an id: the loser settles the row with the harness's
    reason and the winner then executes it through this same row. The renderer
    draws ``error`` as a red danger line inside the expansion for ANY state, so
    the phone kept ``Duplicate call id … skipped.`` over a call that had just
    succeeded — and ``hasDetails`` true because of it.
    """
    fold = make_fold()
    fold.fold_event(AgentStartEvent(generation=1))
    fold.fold_event(
        ToolCallComposeEvent(
            tool_call_id="call_dup",
            tool_name="wait",
            argument_bytes=20,
            dictation_complete=True,
            not_run_reason="Duplicate call id 'call_dup' skipped",
        )
    )
    failed = [entry for entry in fold.projection.transcript if entry.kind == "tool"][0]
    assert failed.tool_state == "failed" and failed.error

    fold.fold_event(
        ToolExecutionStartEvent(tool_call_id="call_dup", tool_name="wait", args={"text": "1"})
    )
    row = [entry for entry in fold.projection.transcript if entry.kind == "tool"][0]
    assert row.tool_state == "running"
    assert row.error == "", "the reason goes with the state it described"
    assert len([entry for entry in fold.projection.transcript if entry.kind == "tool"]) == 1


def test_the_new_compose_fields_absent_on_the_wire_change_nothing() -> None:
    """BACKWARD COMPATIBILITY: an older runtime omits both new fields.

    The phone's fold reads them off the model, so the older frame arrives with
    today's defaults and must take exactly today's path: a composing row whose
    activity line says the model is dictating. This is the control that says the
    new states are additive rather than a change of meaning.
    """
    fold = make_fold()
    fold.fold_event(AgentStartEvent(generation=1))
    fold.fold_event(
        ToolCallComposeEvent(tool_call_id="call_old", tool_name="bash", argument_bytes=8)
    )
    row = [entry for entry in fold.projection.transcript if entry.kind == "tool"][0]
    assert row.tool_state == "composing"
    assert fold.projection.activity == "dictating bash"


# --- the attach clock: a producer's start instant dates work already in flight
#
# The operator's report: a phone that attaches (or a runtime resumed) onto a
# session with work in flight restarted the elapsed timer from the moment of
# attach, counting up from `0s` — a live tool row and the working band above it
# both reading their own arrival as the work's start. The fold cannot derive
# either instant from the events it sees, because it never saw the event that
# began the work, so both come from the PRODUCER's folded state through
# `reconcile_clocks` (or from the `started_at_epoch` a start event states).
#
# These tests drive the real arithmetic on real clocks — a `time.time()`-based
# epoch 180s in the past, asserted against the age the projection publishes —
# rather than pinning a mocked constant, because the defect lives in the
# plumbing between the two clocks and not in a formula.


class _ClockSession:
    """A session publishing the folded instants an attach reads.

    Both are real protocol members (`session/protocol.py`), answered the way
    `Session` answers them: the phase with its zero in one call, and the
    live-call map with `None` for a call whose producer stated no epoch.
    """

    def __init__(
        self,
        phase: tuple[str, float | None] = ("", None),
        epochs: dict[str, float | None] | None = None,
    ) -> None:
        self._phase = phase
        self._epochs = dict(epochs or {})

    def activity_phase_clock(self) -> tuple[str, float | None]:
        return self._phase

    def live_tool_start_epochs(self) -> dict[str, float | None]:
        return dict(self._epochs)


def _attached(session: Any = None) -> ProjectionFold:
    """The fold a handle builds at attach: history, streaming, then the clocks.

    Every step mirrors the real path in order — `fold_history`, then
    `reconcile_streaming` (the flag a subscribing phone never witnessed), then
    `reconcile_clocks` — because the defect is in what an ATTACH-time fold
    lacks, and a fold built any other way would not reproduce it.
    """
    fold = make_fold()
    fold.fold_history(
        [
            Message.user("what is left on the tenant rollup?"),
            Message.assistant("Four rows. Let me check the table itself."),
        ]
    )
    fold.reconcile_streaming(True)
    if session is not None:
        fold.reconcile_clocks(session)
    return fold


def test_a_late_tool_start_is_dated_from_the_producers_epoch() -> None:
    """The reported band: an attach must not date a running call from itself.

    A start event that reaches a fold built at attach states the call's own
    start epoch, and BOTH readings the phone shows have to come off it — the
    working band's elapsed clock and the row's duration at its end. Measured
    before the fix: both read ~0s and counted up from the attach.
    """
    fold = _attached()
    started = time.time() - 180.0
    fold.fold_event(
        ToolExecutionStartEvent(
            tool_call_id="c1",
            tool_name="bash",
            args={"command": "psql -c 'select count(*) from tenants'"},
            intent="counting tenants",
            started_at_epoch=started,
        )
    )
    assert fold.projection.activity == "counting tenants"
    assert fold.projection.activity_started_s == pytest.approx(180.0, abs=2.0)

    fold.fold_event(
        ToolExecutionEndEvent(
            tool_call_id="c1",
            tool_name="bash",
            result=ToolResult(tool_call_id="c1", content=[TextContent(text="4")], duration_s=200.0),
        )
    )
    row = [entry for entry in fold.projection.transcript if entry.kind == "tool"][0]
    assert row.tool_state == "done"


def test_a_call_that_started_before_the_fold_existed_measures_its_real_duration() -> None:
    """The row's duration, when the fold never saw the call's start at all.

    `live_tool_start_epochs` is the producer's own map for calls in flight, so
    the fold seeds from it at attach; a call that began 180s before the phone
    attached reports 180s when it ends, rather than the time since the attach.
    The end event states no `duration_s` here on purpose: that is the path the
    measurement is on, and it is the one the defect corrupted.
    """
    started = time.time() - 180.0
    fold = _attached(_ClockSession(epochs={"c1": started}))
    fold.fold_event(
        ToolExecutionEndEvent(
            tool_call_id="c1",
            tool_name="bash",
            result=ToolResult(tool_call_id="c1", content=[TextContent(text="4")]),
        )
    )
    row = [entry for entry in fold.projection.transcript if entry.kind == "tool"][0]
    assert row.tool_state == "done"
    assert row.elapsed_s == pytest.approx(180.0, abs=2.0)


def test_a_tool_start_the_fold_never_watched_withholds_the_band() -> None:
    """Rule: never fabricate a start, on the band as well as the row (D7).

    A producer that states no `started_at_epoch` (an older runtime) leaves this
    fold with nothing to date a call it never watched begin: the start event
    arrives late, so the fold's own arrival is not the call's start. Publishing
    it as a KNOWN zero put `0s` counting from the phone's mount on the band while
    the call's own row withheld its duration in the same frame — two answers to
    one state on one screen, which is design round 3's D7. The band now withholds
    too, and the ROW keeps the reading it always had: a call with no epoch and no
    seed measures from this fold's observation of its start, which is the
    behaviour round 1 accepted and pinned.
    """
    fold = _attached(_ClockSession(epochs={"c1": None}))
    fold.fold_event(
        ToolExecutionStartEvent(tool_call_id="c2", tool_name="bash", args={}, intent="probing")
    )
    assert fold.projection.activity == "probing"
    assert fold.projection.activity_started_s is None

    fold.fold_event(
        ToolExecutionEndEvent(
            tool_call_id="c1",
            tool_name="bash",
            result=ToolResult(tool_call_id="c1", content=[TextContent(text="")]),
        )
    )
    row = [entry for entry in fold.projection.transcript if entry.kind == "tool"][0]
    assert row.elapsed_s == pytest.approx(0.0, abs=1.0), "a start with no epoch seeds no instant"


def test_a_tool_start_without_an_epoch_the_fold_watched_still_zeroes_the_band() -> None:
    """The other half of D7: a call the fold DID watch begin keeps its clock.

    No `started_at_epoch` and a live edge are different states, and only the
    second may publish a zero. Here the fold sees the model call begin and the
    tool start on its own stream, so the call's start IS the event it is folding
    and the band reads `0s` from that frame — `None` here would be the same
    over-refusal review round 2 found on the phase arms.
    """
    fold = make_fold()
    fold.reconcile_streaming(True)
    fold.fold_event(AgentStartEvent(generation=1))
    fold.fold_event(MessageStartEvent(message=Message.assistant()))
    fold.fold_event(
        ToolExecutionStartEvent(tool_call_id="c1", tool_name="bash", args={}, intent="probing")
    )
    assert fold.projection.activity == "probing"
    assert fold.projection.activity_started_s == pytest.approx(0.0, abs=1.0)


def test_a_call_already_in_flight_at_attach_is_settled_exactly_once() -> None:
    """A seeded entry is consumed by its own end event, like an observed one.

    The seed must not leave a second reading behind: the call's end pops the
    instant it was seeded with, so a later end event for the same id measures
    from its own start rather than from the stale seed. Driven with a real
    second call to prove the pop, not with an internal assertion about the map.
    """
    first = time.time() - 180.0
    fold = _attached(_ClockSession(epochs={"c1": first}))
    fold.fold_event(
        ToolExecutionEndEvent(
            tool_call_id="c1",
            tool_name="bash",
            result=ToolResult(tool_call_id="c1", content=[TextContent(text="done")]),
        )
    )
    fold.fold_event(
        ToolExecutionStartEvent(tool_call_id="c1", tool_name="bash", args={}, intent="again")
    )
    fold.fold_event(
        ToolExecutionEndEvent(
            tool_call_id="c1",
            tool_name="bash",
            result=ToolResult(tool_call_id="c1", content=[TextContent(text="done")]),
        )
    )
    row = [entry for entry in fold.projection.transcript if entry.kind == "tool"][0]
    assert row.elapsed_s == pytest.approx(0.0, abs=1.0), "the second call is dated by its own start"


def test_the_attach_phase_anchor_dates_a_phase_the_producer_holds() -> None:
    """The half with no tool call behind it, on the arm a real stream reaches.

    A phone that attaches mid-prose has no call to key an instant by, so the
    working line would count from the attach. The producer's folded phase
    instant dates it — and `responding` is where that lands in practice: the
    prose edge is the first non-empty delta of a model call and the producer
    zeroes it once, so a fold reading it at attach is reading the producer's own
    number. (QA round 1's M4-B is this cell driven over a real socket.)
    """
    fold = _attached(_ClockSession(phase=("responding", time.time() - 180.0)))
    fold.fold_event(MessageUpdateEvent(message=Message.assistant(), delta="Here "))
    assert fold.projection.activity == "responding"
    assert fold.projection.activity_started_s == pytest.approx(180.0, abs=2.0)

    # The same for the dictation phase: one zero per batch, held until the batch
    # starts, so a label that revises the sentence still counts from the batch.
    dictating = _attached(_ClockSession(phase=("composing", time.time() - 120.0)))
    dictating.fold_event(
        ToolCallComposeEvent(
            tool_call_id="c1", tool_name="bash", argument_bytes=40, intent="counting tenants"
        )
    )
    assert dictating.projection.activity == "counting tenants"
    assert dictating.projection.activity_started_s == pytest.approx(120.0, abs=2.0)


def test_a_thinking_label_never_adopts_the_attach_anchor() -> None:
    """A phase the producer RE-ZEROES is never dated by a stale instant.

    Every route this fold can take to a `thinking` label is an event at which
    the producer restamps the phase (`message_start`, `turn_end`,
    `tool_execution_end`, `agent_start`, and `message_end` for prose), so an
    instant folded before the attach describes a thinking phase that has already
    ended. Adopting it would pair one phase's zero with another phase's label —
    the pairing `activity_phase_clock` exists to prevent — and the honest answer
    there is the arrival instant, which is what the producer itself holds.

    This is the reviewer's round-1 minor 2 answered in code rather than in
    prose: the arm is not merely defensive, it is refused by rule, and the
    refusal is pinned here on the event that would otherwise be a false 180s.
    """
    fold = _attached(_ClockSession(phase=("thinking", time.time() - 180.0)))
    fold.fold_event(MessageStartEvent(message=Message.assistant()))
    assert fold.projection.activity == "thinking"
    # The refusal is a stale instant REFUSED, not a clock withheld: this event is
    # the phase's own edge (the producer restamps `thinking` here), so the fold
    # publishes a known zero — 0.0, not None — and the phone paints `0s` and
    # counts up from it.
    assert fold.projection.activity_started_s == pytest.approx(0.0, abs=1.0)
    assert fold.projection.activity_started_s is not None


def test_a_phase_mismatch_seeds_nothing() -> None:
    """Rule: the phase must MATCH, or the anchor is not used at all.

    The producer is mid-`thinking`; the fold is about to display a running
    call. Pairing one phase's zero with another phase's label would print a
    confident wrong age, so the mismatch adopts nothing and the clock starts
    where today's code starts it.
    """
    fold = _attached(_ClockSession(phase=("thinking", time.time() - 180.0)))
    fold.fold_event(
        ToolExecutionStartEvent(tool_call_id="c1", tool_name="bash", args={}, intent="probing")
    )
    assert fold.projection.activity == "probing"
    assert fold.projection.activity_started_s == pytest.approx(0.0, abs=1.0)


def test_a_running_phase_edge_never_dates_a_call() -> None:
    """D9: the running phase is dated by the call, not by the batch's edge.

    `activity_phase_started_at` for `running` is the start of the batch's FIRST
    call, so a batch that sheds a sibling (the first call finishes, a second
    still runs) would report the shed call's age under the survivor's label.
    The exclusion is why a start with no stated epoch keeps the arrival instant
    even while the producer is folded into the running phase.
    """
    fold = _attached(_ClockSession(phase=("running", time.time() - 180.0)))
    fold.fold_event(
        ToolExecutionStartEvent(tool_call_id="c2", tool_name="bash", args={}, intent="still going")
    )
    # No clock rather than the batch's: `running` is outside the adoptable set, so
    # an attach with no stated epoch leaves this label undatable — which is also
    # what the call's own row does in the same frame (design round 3, D7).
    assert fold.projection.activity_started_s is None


def test_the_attach_anchor_never_dates_the_next_turn() -> None:
    """A retired anchor is how one turn's attach cannot date the next turn's.

    The turn that was in flight at attach settles; the next turn's phases are
    observed live, so its prose counts from its own delta. Without the
    retirement the second turn would inherit the first turn's age.
    """
    fold = _attached(_ClockSession(phase=("responding", time.time() - 180.0)))
    fold.fold_event(MessageUpdateEvent(message=Message.assistant(), delta="Here "))
    assert fold.projection.activity_started_s == pytest.approx(180.0, abs=2.0)

    fold.fold_event(AgentEndEvent(generation=1))
    assert fold.projection.activity == ""
    fold.fold_event(AgentStartEvent(generation=2))
    fold.fold_event(MessageUpdateEvent(message=Message.assistant(), delta="Again "))
    assert fold.projection.activity == "responding"
    assert fold.projection.activity_started_s == pytest.approx(0.0, abs=1.0)


def test_every_live_call_in_the_producers_map_is_seeded() -> None:
    """The batch seed: a resumed batch presents SEVERAL live ids at once.

    The single-id tests leave the loop to inspection; a batch is the shape a
    resumed session actually reports, and each call needs its OWN instant — the
    older sibling's age under the newer call's end event is exactly the wrong
    number this path exists to avoid.
    """
    fold = _attached(_ClockSession(epochs={"a": time.time() - 180.0, "b": time.time() - 60.0}))
    for call_id in ("a", "b"):
        fold.fold_event(
            ToolExecutionEndEvent(
                tool_call_id=call_id,
                tool_name="bash",
                result=ToolResult(tool_call_id=call_id, content=[TextContent(text="ok")]),
            )
        )
    rows = {row.tool_call_id: row for row in fold.projection.transcript if row.kind == "tool"}
    assert rows["a"].elapsed_s == pytest.approx(180.0, abs=2.0)
    assert rows["b"].elapsed_s == pytest.approx(60.0, abs=2.0)


def test_an_unusable_phase_answer_is_read_as_cannot_say() -> None:
    """Rule: a probed read must survive a host that answers the WRONG SHAPE.

    The accessor is probed, so what comes back is whatever the host returned —
    `None`, a one-element tuple, a stand-in's own object. Unpacking that raises,
    and the call sits on the unattended attach path (`RuntimeServer._serve`
    ends the runtime on a raise; the app's rebind swallows it and leaves the
    bridge unsubscribed), so a facade with a badly-shaped accessor would cost
    the phone the session — a failure mode the pre-fix code could not have.
    Each shape must be read as "cannot say": no raise, nothing seeded, today's
    behaviour intact.
    """
    for answer in (None, ("only-one",), "responding", SimpleNamespace(phase="responding")):
        session = _ClockSession(epochs={"c1": time.time() - 180.0})
        session.activity_phase_clock = lambda answer=answer: answer  # type: ignore[assignment]
        fold = _attached(session)
        fold.fold_event(
            ToolExecutionStartEvent(tool_call_id="c2", tool_name="bash", args={}, intent="probe")
        )
        assert fold.projection.activity == "probe", answer
        # No instant AND no watched edge: a start the fold never saw begin is
        # published without a clock rather than with one counted from the attach
        # (design round 3, D7) — the same refusal the band owes any work it
        # cannot date.
        assert fold.projection.activity_started_s is None, answer

    # ...and the map half still seeds, so a bad PHASE answer is not a dead
    # accessor for the whole attach.
    session = _ClockSession(epochs={"c1": time.time() - 180.0})
    session.activity_phase_clock = lambda: None  # type: ignore[assignment]
    fold = _attached(session)
    fold.fold_event(
        ToolExecutionEndEvent(
            tool_call_id="c1",
            tool_name="bash",
            result=ToolResult(tool_call_id="c1", content=[TextContent(text="ok")]),
        )
    )
    row = [entry for entry in fold.projection.transcript if entry.kind == "tool"][0]
    assert row.elapsed_s == pytest.approx(180.0, abs=2.0)


def test_a_session_that_cannot_answer_seeds_nothing() -> None:
    """The probed read: a reduced facade must not raise on attach.

    An embedder, a test double or a legacy producer need not implement either
    accessor. Attaching to one must leave today's behaviour in place rather
    than faulting the fold on a phone subscribing mid-turn.
    """
    fold = _attached(SimpleNamespace())
    fold.fold_event(
        ToolExecutionStartEvent(tool_call_id="c1", tool_name="bash", args={}, intent="probing")
    )
    assert fold.projection.activity == "probing"
    # Without an accessor the fold cannot know whether this call began before it
    # arrived, so no clock is published (D7). "Nothing seeded" is not "seeded
    # with this fold's arrival": the latter is the fabricated start.
    assert fold.projection.activity_started_s is None


def test_the_phone_epoch_conversion_matches_the_tui_widgets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The second copy is a deliberate boundary, so pin the two equal.

    `tui/widgets/tool_card.monotonic_from_epoch` and this module's copy must
    divide, negate and clamp identically — a divergence would make one surface
    report an age the other does not for the same producer instant, silently.
    The TUI's helper cannot be imported by the phone (it lives in a Textual
    widget module, and the phone daemon must not pull the widget tree in to
    divide one number), so the coupling is a test: this table is the contract,
    and the import is inside the test body for the same reason the module's own
    Textual imports are call-time.

    Both clocks are frozen — the wall clock too, not just the monotonic one —
    because the two functions read `time.time()` themselves and two invocations
    a microsecond apart differ in the last digits: the assertion is about the
    ARITHMETIC, and only a frozen instant makes an inequality meaningful.
    """
    from local_operator.tui.widgets.tool_card import (
        monotonic_from_epoch as tui_monotonic_from_epoch,
    )

    now_epoch = time.time()
    epochs = [
        now_epoch,
        now_epoch - 0.4,
        now_epoch - 45.0,
        now_epoch - 180.0,
        now_epoch - 3_602_400.0,
        # a producer whose clock is AHEAD of ours: the clamp is the interesting
        # half of the arithmetic and the half a future refactor would drop
        now_epoch + 60.0,
        # the epoch itself, for the guard against a value that never was one
        0.0,
    ]
    frozen_clock = 1_000_000.0
    monkeypatch.setattr(time, "time", lambda: now_epoch)
    for epoch in epochs:
        assert monotonic_from_epoch(epoch, clock=lambda: frozen_clock) == tui_monotonic_from_epoch(
            epoch, clock=lambda: frozen_clock
        ), epoch


class _StubClock:
    """A `time` stand-in the test advances by hand.

    The band's arithmetic has to be DRIVEN, not slept through: a test that waits
    a real second to watch a counter tick costs the suite that second on every
    run, and the repo's epoch tests inject a clock for the same reason. Both
    entries the fold reads are here — `monotonic` for the age it publishes and
    `time` for the epochs the producer stated, plus `time_ns` for the notice ids
    the fold mints — because a stub that moved one without the other would make a
    stamped start and the fold's own arrival disagree by the test's whole drift.
    """

    def __init__(self) -> None:
        self._wall = time.time()
        self._monotonic = 5_000.0

    def advance(self, seconds: float) -> None:
        self._monotonic += seconds
        self._wall += seconds

    def time(self) -> float:
        return self._wall

    def time_ns(self) -> int:
        return int(self._wall * 1_000_000_000)

    def monotonic(self) -> float:
        return self._monotonic


def _freeze(monkeypatch: pytest.MonkeyPatch) -> _StubClock:
    """Point the projection module's `time` at a clock this test owns."""
    import local_operator.mobile.projection as projection_module

    clock = _StubClock()
    monkeypatch.setattr(projection_module, "time", clock)
    return clock


@pytest.mark.parametrize("tail", ["", "."])
def test_prose_ended_closes_only_the_current_span(
    monkeypatch: pytest.MonkeyPatch, tail: str
) -> None:
    clock = _freeze(monkeypatch)
    fold = make_fold()
    p = fold.projection
    fold.fold_event(AgentStartEvent(generation=1))
    message = Message.assistant()
    fold.fold_event(MessageStartEvent(message=message))
    fold.fold_event(MessageUpdateEvent(message=message, prose_ended=True))
    assert not p.transcript[-1].invocation_start
    fold.fold_event(MessageUpdateEvent(message=message, delta="First"))
    assert p.transcript[-1].invocation_start
    assert p.activity == "responding"
    clock.advance(12)
    fold.fold_event(MessageUpdateEvent(message=message, delta=tail, prose_ended=True))
    assert p.transcript[-1].text == "First" + tail
    assert not p.transcript[-1].final
    assert (p.activity, p.activity_started_s) == ("thinking", 0.0)
    clock.advance(5)
    fold.fold_event(MessageUpdateEvent(message=message, prose_ended=True))
    # The next relay repaint must still date from the original boundary.
    fold.redate_from_phase()
    assert (p.activity, p.activity_started_s) == ("thinking", 5.0)
    fold.fold_event(MessageUpdateEvent(message=message, delta=" Next"))
    assert p.transcript[-1].text == "First" + tail + " Next"
    assert (p.activity, p.activity_started_s) == ("responding", 0.0)


def test_prose_ended_rejects_stale_or_non_assistant_edges() -> None:
    fold = make_fold()
    fold.fold_event(AgentStartEvent(generation=1))
    old = Message.assistant()
    fold.fold_event(MessageStartEvent(message=old))
    fold.fold_event(MessageEndEvent(message=old))
    for ended in (True, False):
        fold.fold_event(MessageUpdateEvent(message=old, delta="late", prose_ended=ended))
        assert fold.projection.activity == "thinking"
    current = Message.assistant()
    fold.fold_event(MessageStartEvent(message=current))
    fold.fold_event(MessageUpdateEvent(message=current, delta="live"))
    stale = (
        old,
        Message.assistant(),
        Message.user("not prose", id=current.id),
        CustomMessage(custom_type="session_state", id=current.id, details={}),
    )
    for message in stale:
        fold.fold_event(MessageUpdateEvent(message=message, delta=".", prose_ended=True))
        assert fold.projection.activity == "responding"
    fold.fold_event(MessageUpdateEvent(message=current, prose_ended=True))
    for message in stale:
        fold.fold_event(MessageUpdateEvent(message=message, delta="oops"))
        assert fold.projection.activity == "thinking"
        assert fold.projection.transcript[-1].text == "live"


@pytest.mark.parametrize("intent", ["reading", "thinking", "responding"])
def test_prose_ended_never_uses_tool_intent_as_a_phase(intent: str) -> None:
    fold = make_fold()
    fold.fold_event(AgentStartEvent(generation=1))
    current = Message.assistant()
    fold.fold_event(MessageStartEvent(message=current))
    fold.fold_event(MessageUpdateEvent(message=current, delta="checking"))
    fold.fold_event(ToolCallComposeEvent(tool_call_id="t", tool_name="read", argument_bytes=1))
    fold.fold_event(MessageUpdateEvent(message=current, prose_ended=True))
    assert fold.projection.activity == "dictating read"
    fold.fold_event(
        ToolExecutionStartEvent(tool_call_id="t", tool_name="read", args={}, intent=intent)
    )
    fold.fold_event(MessageUpdateEvent(message=current, prose_ended=True))
    assert fold.projection.activity == intent
    fold.fold_event(MessageUpdateEvent(message=current, delta=" more"))
    assert fold.projection.activity == intent
    fold.fold_event(MessageEndEvent(message=current))
    assert fold.projection.activity == intent


def test_prose_ended_at_attach_follows_the_observed_reply_without_a_start() -> None:
    fold = _attached(_ClockSession(phase=("responding", time.time() - 30)))
    message = Message.assistant()
    fold.fold_event(MessageUpdateEvent(message=message, delta="joined"))
    fold.fold_event(MessageUpdateEvent(message=Message.assistant(), prose_ended=True))
    assert fold.projection.activity == "responding"
    fold.fold_event(MessageUpdateEvent(message=message, prose_ended=True))
    assert fold.projection.activity == "thinking"
    fold.fold_event(MessageUpdateEvent(message=Message.assistant(), delta="wrong reply"))
    assert fold.projection.activity == "thinking"
    fold.fold_event(MessageUpdateEvent(message=message, delta="more"))
    assert fold.projection.activity == "responding"


def test_prose_ended_as_first_attach_event_uses_only_the_live_reply() -> None:
    fold = _attached(_ClockSession(phase=("responding", time.time() - 30)))
    closed = Message.assistant(id=fold.projection.transcript[-1].id)
    fold.fold_event(MessageUpdateEvent(message=closed, delta="stale"))
    assert fold.projection.activity == ""
    current = Message.assistant()
    fold.fold_event(MessageUpdateEvent(message=current, delta=".", prose_ended=True))
    assert fold.projection.activity == "thinking"
    fold.fold_event(MessageUpdateEvent(message=current, delta="more"))
    assert fold.projection.activity == "responding"


def test_a_watched_phase_edge_publishes_a_known_zero_that_ticks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review round 2, MAJOR 1: a phase the phone WATCHED BEGIN keeps its clock.

    The band's gate is "does an instant exist", not "is the instant greater than
    zero". Every phase edge publishes 0.0, so a gate on the VALUE deleted the
    clock for the whole life of any phase this fold watched begin — the ordinary
    case, including the single running tool call the clock is most needed for.
    The two states are told apart here: a fold's OWN edges publish a known zero
    and count up from it, and
    `test_a_phase_joined_mid_flight_with_no_stated_instant_is_published_without_a_clock`
    below pins the refusal on the case it was meant for.
    """
    clock = _freeze(monkeypatch)
    fold = make_fold()
    fold.fold_event(AgentStartEvent(generation=1))
    assert fold.projection.activity == "thinking"
    assert fold.projection.activity_started_s == 0.0  # known, and not withheld

    # The producer restamps `thinking` at every message_start, so the label is
    # re-derived without moving its zero — and the number the phone reads now
    # describes the phase, not the event that repainted it.
    clock.advance(300)
    message = Message.assistant()
    fold.fold_event(MessageStartEvent(message=message))
    assert fold.projection.activity_started_s == 300.0

    # The prose edge is this fold's own edge, so it zeroes there too — and a
    # later delta of the SAME phase neither re-dates it nor withholds it: the
    # wire carries the phase's own zero, and the phone's 1 Hz tick runs it
    # forward between repaints (the component test pins that half). This is the
    # state the previous head rendered with no digits for the phase's whole
    # life.
    fold.fold_event(MessageUpdateEvent(message=message, delta="Here "))
    assert fold.projection.activity == "responding"
    assert fold.projection.activity_started_s == 0.0

    clock.advance(45)
    fold.fold_event(MessageUpdateEvent(message=message, delta=" more "))
    assert fold.projection.activity_started_s == 0.0
    assert fold.projection.activity_started_s is not None


def test_a_phase_joined_mid_flight_with_no_stated_instant_is_published_without_a_clock() -> None:
    """The attach case the withhold was FOR: no instant, so no digits.

    A producer that names the phase it is in but states no instant for it leaves
    the fold with nothing it can date the label from — that phase was already
    running when this fold arrived, and the event the fold is folding is the
    middle of it. `None` on the wire is that answer, and the phone renders it by
    withholding the digits while keeping the reserved cells. The alternative, the
    fold's own arrival instant, is the fabricated zero this path exists to
    remove.
    """
    for phase, event in (
        (
            "responding",
            MessageUpdateEvent(message=Message.assistant(), delta="mid-prose"),
        ),
        (
            "composing",
            ToolCallComposeEvent(
                tool_call_id="compose:0", tool_name="bash", argument_bytes=8, intent="counting rows"
            ),
        ),
    ):
        fold = _attached(_ClockSession(phase=(phase, None)))
        fold.fold_event(event)
        assert fold.projection.activity_started_s is None, phase


def test_the_queued_labels_carry_no_clock() -> None:
    """TUI parity for the one arm that has no instant at all.

    `frontend_state`'s own comment beside the phase constants is the rule: the
    TUI's working line passes no clock for a call waiting to run, "because there
    is no instant a 'waiting to run' age could honestly count from". Both
    terminal dictation frames are dated `queued` — a phase the producer never
    folds — and carry no number even on a fold that watched the whole batch
    begin, because an announcement is not a start.
    """
    fold = make_fold()
    fold.fold_event(AgentStartEvent(generation=1))
    fold.fold_event(
        ToolCallComposeEvent(
            tool_call_id="compose:0", tool_name="bash", argument_bytes=8, intent="counting"
        )
    )
    assert fold.projection.activity == "counting"

    fold.fold_event(
        ToolCallComposeEvent(
            tool_call_id="compose:0", tool_name="bash", argument_bytes=8, dictation_complete=True
        )
    )
    assert fold.projection.activity == "waiting to run bash"
    assert fold.projection.activity_started_s is None

    fold.fold_event(
        ToolCallComposeEvent(
            tool_call_id="compose:1",
            tool_name="grep",
            argument_bytes=4,
            not_run_reason="Duplicate call id: skipped",
        )
    )
    assert fold.projection.activity == "Duplicate call id: skipped"
    assert fold.projection.activity_started_s is None


def test_a_second_call_in_a_batch_keeps_the_batchs_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The clock belongs to the PHASE, which is the TUI's own rule.

    `WorkingBlock`'s clock moves when the phase moves, so a batch relabelling
    from its first call to its second keeps counting the batch rather than
    restarting — and the producer folds exactly ONE zero for a batch, so a fresh
    zero here would be a number that never existed anywhere. The fold tracks its
    own phase for this: only a phase change, a forced edge, or the first label
    may zero the clock.
    """
    clock = _freeze(monkeypatch)
    fold = make_fold()
    fold.fold_event(AgentStartEvent(generation=1))
    fold.fold_event(
        ToolExecutionStartEvent(tool_call_id="c1", tool_name="bash", args={}, intent="first")
    )
    assert fold.projection.activity_started_s == 0.0

    clock.advance(10)
    fold.fold_event(
        ToolExecutionStartEvent(tool_call_id="c2", tool_name="grep", args={}, intent="second")
    )
    assert fold.projection.activity == "second"
    assert fold.projection.activity_started_s == 10.0

    # A batch's later dictation announcement is the same phase and behaves the
    # same way: the producer does not restamp `composing` either.
    fold.fold_event(
        ToolExecutionEndEvent(
            tool_call_id="c1",
            tool_name="bash",
            result=ToolResult(tool_call_id="c1", content=[TextContent(text="ok")], is_error=False),
        )
    )
    assert fold.projection.activity == "thinking"
    assert fold.projection.activity_started_s == 0.0
    fold.fold_event(
        ToolCallComposeEvent(
            tool_call_id="compose:0", tool_name="read", argument_bytes=8, intent="reading"
        )
    )
    assert fold.projection.activity == "reading"
    fold.fold_event(
        ToolCallComposeEvent(
            tool_call_id="compose:1", tool_name="read", argument_bytes=8, intent="reading too"
        )
    )
    assert fold.projection.activity == "reading too"
    assert fold.projection.activity_started_s == 0.0

    # A PHASE change still zeroes it: the dictation gave way to the model call.
    clock.advance(7)
    fold.fold_event(MessageStartEvent(message=Message.assistant()))
    assert fold.projection.activity == "thinking"
    assert fold.projection.activity_started_s == 0.0


def test_a_late_live_call_map_answer_is_read_as_cannot_say() -> None:
    """Review round 2, MINOR 2: the map read is shape-checked, like the pair.

    Both attach-time reads are PROBED, so what comes back is whatever the host
    answered. The phase half was shape-checked in round 1; the live-call map was
    not, and `dict(answer or {})` raised on every shape that is not a mapping —
    on the same unattended path (`RuntimeServer._serve`), where a raise ends the
    runtime. A non-mapping answer means "cannot say", and the phase half of the
    same attach must still be read.
    """
    for answer in (None, 3.5, "ab", SimpleNamespace(tool_call_id="c1")):
        session = _ClockSession(phase=("responding", time.time() - 180.0))
        session.live_tool_start_epochs = lambda answer=answer: answer  # type: ignore[method-assign]
        fold = _attached(session)
        fold.fold_event(MessageUpdateEvent(message=Message.assistant(), delta="attaching "))
        assert fold.projection.activity == "responding", answer
        assert fold.projection.activity_started_s == pytest.approx(180.0, abs=2.0), answer

        # The map half seeds nothing, so a call this fold never saw start still
        # measures from the fold's own arrival at the end event (today's
        # behaviour) rather than raising before it gets there.
        fold.fold_event(
            ToolExecutionStartEvent(tool_call_id="c9", tool_name="bash", args={}, intent="probing")
        )
        fold.fold_event(
            ToolExecutionEndEvent(
                tool_call_id="c9",
                tool_name="bash",
                result=ToolResult(
                    tool_call_id="c9", content=[TextContent(text="ok")], is_error=False
                ),
            )
        )
        row = [entry for entry in fold.projection.transcript if entry.tool_call_id == "c9"][-1]
        assert row.elapsed_s == pytest.approx(0.0, abs=1.0), answer


def test_refreshing_the_band_age_redates_a_frozen_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review round 3, MAJOR 1: the age is re-dated when a frame is built.

    ``activity_started_s`` is written when the phase MOVES, and long phases are
    exactly the ones with no band event in them — prose streams deltas that do
    not re-enter the label's arm, and a running call has no arm at all. A frame
    built mid-phase therefore carried the age as of the last edge, so a viewer
    attaching then was served a stale number: at a known zero, `0s` counting from
    its own mount — the operator-reported defect, on the surface this PR exists
    for. Re-dating happens at the moment the number becomes an answer.
    """
    clock = _freeze(monkeypatch)
    fold = make_fold()
    fold.reconcile_streaming(True)
    fold.fold_event(AgentStartEvent(generation=1))
    message = Message.assistant()
    fold.fold_event(MessageStartEvent(message=message))
    fold.fold_event(MessageUpdateEvent(message=message, delta="Here "))
    assert fold.projection.activity == "responding"
    assert fold.projection.activity_started_s == 0.0

    # Five minutes of prose with no band event: the stored reading is stale, and
    # the refresh is what a viewer attaching now must be served instead.
    clock.advance(300)
    assert fold.projection.activity_started_s == 0.0, "the stored snapshot does not move on its own"
    fold.redate_from_phase()
    assert fold.projection.activity_started_s == 300.0

    # An UNKNOWN instant stays unknown through the same call, and a fold that
    # owns no instant writes nothing at all: `_set_activity` published the
    # absence, and this may neither turn it into a zero nor clear a value that
    # belongs to another fold sharing the projection object (review round 4,
    # BLOCKER 1).
    fold.fold_event(AgentEndEvent(generation=1))
    assert fold.projection.activity_started_s is None
    clock.advance(45)
    fold.redate_from_phase()
    assert fold.projection.activity_started_s is None


def test_the_wire_runs_the_age_forward_from_its_arrival_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The COPY's half of the same fix: the daemon between the runtime's frames.

    The daemon holds a deserialized projection — no fold, no producer instant —
    so it cannot recompute the age. What it can do is remember WHEN the reading
    arrived and run it forward on its own monotonic clock, which is the same
    one-shot discipline ``monotonic_from_epoch`` applies to a producer's epoch:
    only the interval already elapsed comes from the other process. Without it a
    phone attaching to a session whose runtime has been quiet for minutes is
    served the age from the last frame it sent.
    """
    import local_operator.mobile.daemon as daemon_module
    import local_operator.mobile.types as types_module

    clock = _StubClock()
    monkeypatch.setattr(types_module, "time", clock)
    record = SessionRecord(
        pid=1,
        kind="tui",
        session_id="s1",
        conversation_name="",
        cwd="",
        model_label="",
        control_port=0,
        control_key="",
    )
    ingested = _projection_from_json(
        {"session_id": "s1", "pid": 1, "activity": "responding", "activity_started_s": 0.0},
        record,
    )
    assert ingested.activity_started_s == 0.0
    clock.advance(90)
    frame = daemon_module._projection_frame(ingested)
    assert frame["activity_started_s"] == pytest.approx(90.0, abs=0.1)

    # A projection whose instant is UNKNOWN crosses unchanged: `None` is not a
    # zero, and nothing on this path may invent one.
    unknown = _projection_from_json(
        {"session_id": "s1", "pid": 1, "activity": "responding", "activity_started_s": None},
        record,
    )
    clock.advance(90)
    assert daemon_module._projection_frame(unknown)["activity_started_s"] is None

    # And a projection that never crossed a wire (a durable rebuild) has no
    # reference to run from: its value is left exactly as it was found.
    rebuilt = SessionProjection(
        session_id="s1", pid=1, activity="responding", activity_started_s=12.0
    )
    clock.advance(90)
    daemon_module._projection_frame(rebuilt)
    assert rebuilt.activity_started_s == 12.0


def test_a_roster_row_with_no_age_publishes_no_age() -> None:
    """Design round 3, D8: a child the roster cannot date has NO age, not zero.

    The drill-in renders ``SubagentRow.elapsed_s`` through the same
    ``WorkingLine`` gate as the band, so a plain float made one value mean both
    "the child began this instant" and "this roster has no age for it" — and the
    phone painted `0s` counting from the viewer's own mount where the TUI
    withholds the number (``transcript.py``: "the number is withheld rather than
    invented — ``clock=False``"). The wire now carries the absence, and a child
    whose row DOES have an age keeps it.
    """
    node = SimpleNamespace(
        job_id="c1",
        label="child",
        parent_job_id=None,
        session_id="s-child",
        prompt="audit the rollout",
        launch_message_id="m1",
        effort="high",
        agent_role="reviewer",
    )

    def lifecycle(age_s: float | None) -> SimpleNamespace:
        return SimpleNamespace(
            job_id="c1",
            label="child",
            status="running",
            age_s=age_s,
            result_text=None,
            error_text=None,
        )

    class Registry:
        """The members the roster fold reads, answering like the real one.

        ``roster_pass`` returns ``self`` because the fold now reads one pass;
        this fake IS the pass, so the same three members answer (see
        ``SubagentComms.roster_pass``).
        """

        def __init__(self, age_s: float | None) -> None:
            self._age = age_s

        def roster_pass(self) -> "Registry":
            return self

        def roster(self) -> list[Any]:
            return [lifecycle(self._age)]

        def lifecycles(self) -> dict[str, Any]:
            # The read the fold actually makes (``RosterPass.lifecycles``).
            return {"c1": lifecycle(self._age)}

        def nodes(self) -> list[Any]:
            return [node]

        def job(self, job_id: str) -> SimpleNamespace:
            return SimpleNamespace(agent_role="reviewer", model_label="", latest_details={})

    undated = make_fold()
    undated.set_subagent_details(Registry(None))
    assert undated.projection.subagents[0].elapsed_s is None

    dated = make_fold()
    dated.set_subagent_details(Registry(12.0))
    assert dated.projection.subagents[0].elapsed_s == pytest.approx(12.0)


def test_set_subagent_details_reads_ONE_pass_and_publishes_the_same_fields() -> None:
    """The fold must not walk the registry once per collection.

    ``set_subagent_details`` runs on EVERY root event (``serving._refresh_state``),
    and each walk is a synchronous read of a registry capped at 256 records, so
    three walks per event — one of which was quadratic underneath, see
    ``SubagentComms.RosterPass`` — was event-loop work paid on the turn's critical
    path. The spy pins the shape: exactly one ``roster_pass()`` and no calls to
    the single-walk methods at all.
    """

    class Jobs:
        def __init__(self) -> None:
            self.rows = {
                "running": SimpleNamespace(
                    status="running",
                    start_time=1_000.0,
                    agent_role="coder",
                    model_label="test/child",
                    latest_details={"progress": "reading"},
                    result_text=None,
                    error_text=None,
                ),
                "settled": SimpleNamespace(
                    status="completed",
                    start_time=900.0,
                    agent_role="reviewer",
                    model_label="test/child",
                    latest_details={},
                    result_text="review posted",
                    error_text=None,
                ),
            }

        def get(self, job_id: str) -> Any:
            return self.rows.get(job_id)

    class Spy(SubagentComms):
        """Counts the walks, so "one pass" is asserted rather than assumed."""

        def __init__(self, session: Any) -> None:
            super().__init__(session)
            self.calls: dict[str, int] = {"roster_pass": 0, "roster": 0, "nodes": 0, "job": 0}

        def roster_pass(self, now: Any = None) -> Any:
            self.calls["roster_pass"] += 1
            return super().roster_pass(now)

        def roster(self) -> Any:
            self.calls["roster"] += 1
            return super().roster()

        def nodes(self) -> Any:
            self.calls["nodes"] += 1
            return super().nodes()

        def job(self, job_id: str) -> Any:
            self.calls["job"] += 1
            return super().job(job_id)

    session = SimpleNamespace(jobs=Jobs())
    comms = Spy(cast(Session, cast(Any, session)))
    comms.record_launch("running", "runner", prompt="go and read")
    comms.record_launch("settled", "settler", prompt="review the diff")
    # A live child, so one row lands as running and the other as completed. The
    # cast is for the ``ChildSession`` protocol's shape, not for the value: the
    # fold only reads ``session_id`` off it.
    comms._records["running"].child = cast(Any, SimpleNamespace(session_id="child-session"))
    comms._records["settled"].outcome = "completed"

    fold = make_fold()
    # The two ``record_launch`` calls above resolve a job row through the public
    # ``job()``; the count below is about the FOLD, so it starts from here.
    comms.calls = dict.fromkeys(comms.calls, 0)

    fold.set_subagent_details(comms)

    assert comms.calls == {"roster_pass": 1, "roster": 0, "nodes": 0, "job": 0}, (
        "the fold must read one pass: a second walk here is per-event event-loop "
        f"work, and this one runs on every root event. Got {comms.calls}"
    )

    rows = {row.job_id: row for row in fold.projection.subagents}
    assert set(rows) == {"running", "settled"}
    assert rows["running"].label == "runner"
    assert rows["running"].status == "running"
    assert rows["running"].activity == "reading"
    assert rows["running"].prompt == "go and read"
    assert rows["running"].agent == "coder"
    assert rows["running"].model_label == "test/child"
    # The child's age comes off the pass's ``ChildInfo``, not the row's default.
    assert rows["running"].elapsed_s is not None
    assert rows["settled"].label == "settler"
    assert rows["settled"].status == "completed"
    assert rows["settled"].result_text == "review posted"
    assert rows["settled"].activity == ""
    # A second refresh must publish the same rows rather than falling back to
    # ``SubagentRow``'s running default for a settled child.
    fold.set_subagent_details(comms)
    again = {row.job_id: row for row in fold.projection.subagents}
    assert again["settled"].status == "completed"
    assert again["settled"].result_text == "review posted"


def test_the_projection_carries_the_pin_badge_for_a_fallen_back_child() -> None:
    """A pinned child's row on the phone says BOTH models.

    The wire carries the same string the TUI band paints (see
    ``jobs.model_fallback_badge``), composed where the row is built so every
    client that renders a child's model shows the substitution without its own
    copy of the rule, plus the boolean a client uses to MARK the row without
    parsing that string; a row whose job has no pin (or is back on it) keeps
    the bare effective label and ``model_fallback`` False, byte-identical to
    before.
    """

    class Jobs:
        def __init__(self) -> None:
            self.rows = {
                "pinned": SimpleNamespace(
                    status="running",
                    start_time=1_000.0,
                    agent_role="designer",
                    model_label="deepseek/deepseek-flash",
                    requested_model_label="anthropic/claude-sonnet-5-5",
                    latest_details={},
                    result_text=None,
                    error_text=None,
                ),
                "plain": SimpleNamespace(
                    status="running",
                    start_time=1_000.0,
                    agent_role="task",
                    model_label="test/model",
                    latest_details={},
                    result_text=None,
                    error_text=None,
                ),
            }

        def get(self, job_id: str) -> Any:
            return self.rows.get(job_id)

    session = SimpleNamespace(jobs=Jobs())
    comms = SubagentComms(cast(Session, cast(Any, session)))
    comms.record_launch("pinned", "designer-child", prompt="review the diff")
    comms.record_launch("plain", "plain-child", prompt="work")

    fold = make_fold()
    fold.set_subagent_details(comms)

    rows = {row.job_id: row for row in fold.projection.subagents}
    assert rows["pinned"].model_label == (
        "anthropic/claude-sonnet-5-5 → DeepSeek V4.1 Flash ⚠ fallback"
    )
    assert rows["pinned"].model_fallback is True
    assert rows["plain"].model_label == "test/model"
    # The boolean the phone's roster row paints its fallback line from: the
    # SAME comparison the badge string is composed from, so a client never
    # has to parse the badge's prose back out (and the two cannot disagree).
    assert rows["plain"].model_fallback is False


@pytest.mark.parametrize("size", [1, 7, 20, 50, 100])
@pytest.mark.parametrize("shape", ["siblings", "chain"])
def test_roster_job_snapshot_and_graph_counts_are_deterministic(size: int, shape: str) -> None:
    """Count real fold work without a timing threshold at representative shapes.

    The indexed manager snapshot makes the per-node job lookup O(1) after one
    O(N) pass. Peer and ancestor vectors remain intentionally complete because
    the phone's Agents sheet consumes them; the counts make their unavoidable
    quadratic wire representation explicit rather than pretending to remove it.
    """

    class CountingJobs:
        def __init__(self) -> None:
            self.rows: dict[str, Any] = {}
            self.snapshots = 0
            self.snapshot_rows = 0
            self.gets = 0

        def lookup_snapshot(self) -> dict[str, Any]:
            self.snapshots += 1
            self.snapshot_rows += len(self.rows)
            return dict(self.rows)

        def get(self, job_id: str) -> Any:
            self.gets += 1
            return self.rows.get(job_id)

    manager = CountingJobs()
    session = SimpleNamespace(jobs=manager)
    comms = SubagentComms(cast(Session, cast(Any, session)))
    for index in range(size):
        job_id = f"job-{index:03d}"
        parent_id = None if shape == "siblings" or index == 0 else f"job-{index - 1:03d}"
        manager.rows[job_id] = SimpleNamespace(
            status="running",
            start_time=1_000.0,
            agent_role="task",
            model_label="",
            latest_details={},
            result_text=None,
            error_text=None,
        )
        comms.record_launch(job_id, job_id, parent_job_id=parent_id)

    # Ignore launch-time lookups: the measured operation is one projection fold.
    manager.gets = 0
    manager.snapshots = 0
    manager.snapshot_rows = 0
    fold = make_fold()
    fold.set_subagent_details(comms)

    assert manager.snapshots == 1
    assert manager.snapshot_rows == size
    # Existing lifecycle/node derivations use three direct gets per record;
    # the indexed per-node resolution adds no N-by-N manager traversal.
    assert manager.gets == 3 * size
    assert len(fold.projection.subagents) == size
    if shape == "siblings":
        assert sum(len(row.peer_ids) for row in fold.projection.subagents) == size * (size - 1)
        assert sum(len(row.ancestor_ids) for row in fold.projection.subagents) == 0
    else:
        assert sum(len(row.peer_ids) for row in fold.projection.subagents) == 0
        assert sum(len(row.ancestor_ids) for row in fold.projection.subagents) == (
            size * (size - 1) // 2
        )


def test_roster_index_canonicalizes_attempt_alias_before_manager_lookup() -> None:
    """Resolve a stale attempt through the current id before probing managers."""
    current = SimpleNamespace(
        status="running",
        start_time=1_000.0,
        agent_role="root",
        model_label="",
        latest_details={},
        result_text=None,
        error_text=None,
    )
    later = SimpleNamespace(
        status="running",
        start_time=1_000.0,
        agent_role="child",
        model_label="",
        latest_details={},
        result_text=None,
        error_text=None,
    )

    class DuckJobs:
        """A legacy manager with only point lookup, as extension hosts may use."""

        def __init__(self, rows: dict[str, Any]) -> None:
            self.rows = rows

        def get(self, job_id: str) -> Any:
            return self.rows.get(job_id)

    class IndexedJobs(DuckJobs):
        def lookup_snapshot(self) -> dict[str, Any]:
            return dict(self.rows)

    root = DuckJobs({"current": current})
    # A stale alias row in a later manager must not shadow the canonical root
    # row; the legacy resolver looked up the canonical record id in both.
    child = IndexedJobs({"previous": later})
    comms = SubagentComms(cast(Session, cast(Any, SimpleNamespace(jobs=root))))
    comms.record_launch("current", "current")
    comms._aliases["previous"] = "current"
    comms._records["current"].child = cast(
        Any, SimpleNamespace(jobs=child, session_id="child-session")
    )

    read = comms.roster_pass()
    # The root has only the canonical row. The later child has a stale row that
    # would incorrectly win if the index probed the original alias first.
    assert read.job("previous") is current


def test_roster_index_probes_duck_typed_manager_once_for_missing_id() -> None:
    """An unindexed miss visits each extension manager once, not twice."""

    class DuckJobs:
        def __init__(self) -> None:
            self.calls = 0

        def get(self, job_id: str) -> Any:
            self.calls += 1
            return None

    class IndexedJobs:
        def __init__(self) -> None:
            self.rows: dict[str, Any] = {}

        def lookup_snapshot(self) -> dict[str, Any]:
            return dict(self.rows)

        def get(self, job_id: str) -> Any:
            # RosterPass separately derives each record's running bit from the
            # root manager; this lookup is not the fallback miss being measured.
            return self.rows.get(job_id)

    root = SimpleNamespace(jobs=IndexedJobs())
    fallback = DuckJobs()
    comms = SubagentComms(cast(Session, cast(Any, root)))
    comms.record_launch("known", "known")
    comms._records["known"].child = cast(
        Any, SimpleNamespace(jobs=fallback, session_id="fallback-session")
    )

    read = comms.roster_pass()
    fallback.calls = 0
    assert read.job("missing") is None
    assert fallback.calls == 1


def test_roster_index_falls_back_after_a_raising_optional_manager() -> None:
    """An extension manager failure remains isolated from later child ledgers."""
    child_job = SimpleNamespace(
        status="running",
        start_time=1_000.0,
        agent_role="child",
        model_label="",
        latest_details={},
        result_text=None,
        error_text=None,
    )

    class BrokenJobs:
        calls = 0

        def get(self, job_id: str) -> Any:
            self.calls += 1
            raise RuntimeError("optional host lookup failed")

    class IndexedJobs:
        def __init__(self, rows: dict[str, Any] | None = None) -> None:
            self.rows = rows or {}

        def lookup_snapshot(self) -> dict[str, Any]:
            return dict(self.rows)

        def get(self, job_id: str) -> Any:
            return self.rows.get(job_id)

    root = SimpleNamespace(jobs=IndexedJobs())
    broken = BrokenJobs()
    comms = SubagentComms(cast(Session, cast(Any, root)))
    comms.record_launch("first", "first")
    comms.record_launch("child", "child")
    comms._records["first"].child = cast(
        Any, SimpleNamespace(jobs=broken, session_id="broken-session")
    )
    comms._records["child"].child = cast(
        Any, SimpleNamespace(jobs=IndexedJobs({"child": child_job}), session_id="child-session")
    )
    broken.calls = 0

    assert comms.roster_pass().job("child") is child_job
    assert broken.calls == 1


def test_roster_index_agrees_with_get_and_the_ordered_resolver_on_a_swept_alias() -> None:
    """Snapshot, ``get()`` and the manager-ordered resolver must agree (R1-1).

    ``_sweep_due()`` drops an expired row but LEAVES the ``_aliases`` entry that
    pointed at it, and a later row may reuse the swept alias's key. ``get()``
    resolves aliases BEFORE direct row ids, so a direct row filed under that key
    is unreachable; the index the roster pass builds from ``lookup_snapshot()``
    must not resurrect it over the later manager's real row — the answer the
    historical manager-ordered resolver gives — or a node would be described
    from a row the sender's own ``get()`` cannot see.

    Three-way agreement is the assertion, because each leg can be "right" alone:
    the historical resolver, ``get()`` on the root manager, and the snapshot the
    index is merged from are read by three different callers.
    """

    def row(label: str) -> AsyncJob:
        # Same id as the key it is filed under, so the collision is between the
        # two MANAGERS (and the alias) rather than between a key and a row id.
        return AsyncJob(id="alias", type="task", status="running", start_time=1_000.0, label=label)

    root = AsyncJobManager()
    # The post-sweep state: the alias target is gone while the mapping and a
    # stale direct row under the same key both remain.
    root._aliases["alias"] = "already-swept-target"
    root._jobs["alias"] = row("stale-direct-alias-key")
    later = AsyncJobManager()
    later_row = row("later-manager-current-row")
    later._jobs["alias"] = later_row

    # Leg 1: the alias's absent target wins over the colliding direct row.
    assert root.get("alias") is None
    snapshot = root.lookup_snapshot()
    assert snapshot.get("alias") is root.get("alias")
    assert "alias" not in snapshot

    comms = SubagentComms(cast(Session, cast(Any, SimpleNamespace(jobs=root))))
    comms.record_launch("alias", "alias")
    comms._records["alias"].child = cast(
        Any, SimpleNamespace(jobs=later, session_id="later-session")
    )

    # Leg 2: ``comms.job`` IS the historical manager-ordered resolver (root
    # first, then each live child in insertion order) that the pass replaced.
    assert comms.job("alias") is later_row
    # Leg 3: the roster pass's indexed lookup must answer the same row.
    assert comms.roster_pass().job("alias") is later_row


def test_a_held_child_report_and_a_delivered_one_do_not_read_alike_on_the_phone() -> None:
    """Review round 2 MINOR-B / design D9 / UX U8, and round 3's MAJOR (D15).

    ``harness/rows.py::held_delivery_notice`` states the rule this decision lives
    by — "the phone and the TUI must agree on the words and the tier" — and Round 1
    added only the TUI branch, so on the phone a held row and a delivered one
    painted as identical ``notice``s.

    THE REPORT IS LONG ON PURPOSE, and that is this cell's own lesson from round 3.
    Its first fixture was 10 characters, so it passed while the real behaviour was
    broken: the phone composed report+marker and then capped the whole string, so
    the marker was the part cut away — intact to ~263 characters, gone beyond ~363,
    and at 400+ the held entry and its delivered twin were BYTE-IDENTICAL. The job
    summary cap is 2000 characters, so the realistic report is the losing one.
    Every length below is folded, and the marker must survive at all of them.
    """
    from local_operator.harness.jobs import JOB_RESULT_MESSAGE_TYPE
    from local_operator.harness.rows import HELD_DELIVERY_NOTICE
    from local_operator.harness.types import CustomMessage
    from local_operator.mobile.projection import fold_messages_to_entries

    marker = HELD_DELIVERY_NOTICE

    def row(job_id: str, report: str, *, held: bool) -> CustomMessage:
        details: dict[str, object] = {
            "job_id": job_id,
            "text": f"background job '{job_id}' completed:\n{report}",
        }
        if held:
            details["held"] = True
        return CustomMessage(
            custom_type=JOB_RESULT_MESSAGE_TYPE, attribution="user", details=details
        )

    # 10 chars (the old fixture), 300, 600 and the job summary's own 2000-char cap.
    for length in (10, 300, 600, 2000):
        report = "the qa pass finished; " + ("findings and their evidence. " * 80)
        report = report[:length]
        entries = fold_messages_to_entries(
            [row("qa-r2", report, held=True), row("rev-r6", report, held=False)]
        )
        (held,) = entries

        assert held.kind == "notice" and held.details["job_held"] is True
        assert (
            held.details.get("severity") == "warning"
        ), f"the held row takes the tier the shared decision gives it (len={length})"
        # The marker alone survives at every length, not the raw report or label.
        assert held.text == marker
        assert "label" not in held.details


def test_set_spend_context_assigns_every_field_and_never_skips_a_none() -> None:
    """The spend/context block is adopted EXACTLY — ``None`` included.

    ``None`` here is a READING ("money we cannot state", "no window known
    yet"), so this fold must not behave like ``set_state`` and skip it: a
    skipped ``None`` keeps a stale older value alive exactly when the truth is
    unknown — the confident lie the unknown/floor/partial discipline exists to
    refuse. The second half pins that overwrite.
    """
    fold = make_fold()
    fold.set_spend_context(
        cumulative_parent_cost=1.25,
        child_costs={"job-a": 0.5},
        subagent_cost=2.0,
        subagent_cost_knowledge="partial",
        cost_knowledge="exact",
        context_tokens=12_400,
        context_window=200_000,
        context_is_estimate=True,
        usage={"input_tokens": 9_000, "output_tokens": 100},
        spend_channels={"version": 1, "tracked": True, "total_micro": 961_000, "rows": []},
    )
    p = fold.projection
    assert p.cumulative_parent_cost == 1.25
    assert p.child_costs == {"job-a": 0.5}
    assert p.subagent_cost == 2.0
    assert p.subagent_cost_knowledge == "partial"
    assert p.cost_knowledge == "exact"
    assert p.context_tokens == 12_400
    assert p.context_window == 200_000
    assert p.context_is_estimate is True
    assert p.usage == {"input_tokens": 9_000, "output_tokens": 100}
    assert p.spend_channels == {
        "version": 1,
        "tracked": True,
        "total_micro": 961_000,
        "rows": [],
    }

    version = p.version
    fold.set_spend_context(
        cumulative_parent_cost=None,
        child_costs={},
        subagent_cost=None,
        subagent_cost_knowledge=None,
        cost_knowledge="unknown",
        context_tokens=None,
        context_window=None,
        context_is_estimate=None,
        usage={},
        spend_channels=None,
    )
    assert p.cumulative_parent_cost is None, "a None reading must overwrite, not skip"
    assert p.child_costs == {}
    assert p.subagent_cost is None and p.subagent_cost_knowledge is None
    assert p.cost_knowledge == "unknown"
    assert p.context_tokens is None and p.context_window is None
    assert p.context_is_estimate is None
    assert p.usage == {}
    assert p.spend_channels is None, (
        "a withdrawn channel object must overwrite too — a skip would keep a "
        "stale breakdown alive after the store stopped publishing one"
    )
    assert p.version > version


def test_a_supplement_beat_folds_keep_newest_per_anchor() -> None:
    """Turn supplements (memo §3.1 row 18; P5's sibling map): beats are
    self-replacing per anchor, so the fold keeps the NEWEST version and a replay
    cannot roll a reader back."""
    from local_operator.harness.types import SupplementProgressEvent

    fold = make_fold()
    fold.fold_event(SupplementProgressEvent(anchor="a1", job="j1", version=1, state="queued"))
    fold.fold_event(
        SupplementProgressEvent(
            anchor="a1",
            job="j1",
            version=2,
            state="running",
            stage="generating",
            elapsed_s=1.5,
        )
    )
    fold.fold_event(SupplementProgressEvent(anchor="a2", job="j2", version=1, state="decided"))
    # A replayed/late v1 beat after the v2 one: dropped, never a roll-back.
    fold.fold_event(SupplementProgressEvent(anchor="a1", job="j1", version=1, state="queued"))

    held = fold.projection.supplements
    assert set(held) == {"a1", "a2"}
    assert held["a1"]["version"] == 2
    assert held["a1"]["state"] == "running" and held["a1"]["stage"] == "generating"
    assert held["a2"]["state"] == "decided"


def _journal_row(anchor: str, version: int, **extra: Any) -> dict[str, Any]:
    return {
        "anchor": anchor,
        "job": f"job-{anchor}",
        "version": version,
        "state": "done",
        "files": [{"path": "out/shot.png", "name": "shot.png", "kind": "image"}],
        **extra,
    }


def _fold_with_tail(*ids: str) -> ProjectionFold:
    from local_operator.mobile.types import TranscriptEntry

    fold = make_fold()
    fold.projection.transcript = [TranscriptEntry(id=i, kind="assistant", text="a") for i in ids]
    return fold


def test_seeded_supplement_rows_fill_the_map_for_anchors_in_the_tail() -> None:
    """A resumed owner never saw the turn's beats; the journal's rows stand in for them.

    Only anchors that are rows of the tail are taken: a row for an old turn has no
    answer row on the phone and would ride every frame for nothing.
    """
    fold = _fold_with_tail("a1", "a2")
    version = fold.projection.version
    fold.fold_supplement_rows(
        [_journal_row("a1", 2), _journal_row("a2", 1), _journal_row("gone", 4)]
    )
    held = fold.projection.supplements
    assert set(held) == {"a1", "a2"}, "the anchor outside the tail is skipped"
    assert held["a1"]["version"] == 2 and held["a1"]["files"][0]["name"] == "shot.png"
    assert fold.projection.version > version
    assert fold.projection.to_json()["supplements"]["a1"]["job"] == "job-a1"


def test_a_seeded_row_never_replaces_a_live_beat_at_an_equal_or_higher_version() -> None:
    """Live beat wins ties; a strictly newer journal row is the only thing that replaces it."""
    from local_operator.harness.types import SupplementProgressEvent

    fold = _fold_with_tail("a1", "a2")
    fold.fold_event(
        SupplementProgressEvent(
            anchor="a1", job="live", version=3, state="running", stage="generating"
        )
    )
    fold.fold_event(SupplementProgressEvent(anchor="a2", job="live", version=1, state="queued"))
    fold.fold_supplement_rows(
        [
            _journal_row("a1", 3),  # tie: the live beat stays
            _journal_row("a2", 2),  # strictly newer: the journal row replaces the beat
        ]
    )
    held = fold.projection.supplements
    assert held["a1"]["job"] == "live" and held["a1"]["stage"] == "generating"
    assert held["a2"]["job"] == "job-a2" and held["a2"]["version"] == 2

    older = _fold_with_tail("a1")
    older.fold_event(SupplementProgressEvent(anchor="a1", job="live", version=5, state="queued"))
    before = older.projection.version
    older.fold_supplement_rows([_journal_row("a1", 4)])
    assert older.projection.supplements["a1"]["job"] == "live"
    assert older.projection.version == before, "a seed that changes nothing must not bump"


def test_seeding_no_rows_keeps_the_projection_wire_byte_identical() -> None:
    fold = _fold_with_tail("a1")
    before = json.dumps(fold.projection.to_json(), sort_keys=True)
    version = fold.projection.version
    fold.fold_supplement_rows([])
    fold.fold_supplement_rows([_journal_row("not-in-tail", 1)])
    assert json.dumps(fold.projection.to_json(), sort_keys=True) == before
    assert fold.projection.version == version
    assert "supplements" not in fold.projection.to_json()


def test_the_projection_wire_carries_the_supplement_map_loosely() -> None:
    """The map rides the projection as a sibling key: a payload WITHOUT it (an
    older runtime) rebuilds to the empty default, and one with it survives
    ``to_json``/``_projection_from_json`` byte-for-byte as data -- an old app
    build ignores the unknown key instead of tripping on an unknown row kind."""
    from local_operator.harness.types import SupplementProgressEvent

    fold = make_fold()
    fold.fold_event(
        SupplementProgressEvent(
            anchor="a1",
            job="j1",
            version=3,
            state="done",
            files=[
                {
                    "path": "reports/q3.md",
                    "name": "q3.md",
                    "kind": "markdown",
                    "size_bytes": 1,
                    "mtime": 1.0,
                    "why": "w",
                }
            ],
            components=[
                {
                    "attachment": "d" * 32,
                    "title": "t",
                    "source": "s",
                    "mime": "text/html",
                    "height_hint": 320,
                }
            ],
        )
    )
    wire = fold.projection.to_json()
    assert wire["supplements"]["a1"]["version"] == 3
    assert wire["supplements"]["a1"]["components"][0]["attachment"] == "d" * 32

    record = SessionRecord(
        pid=1,
        kind="tui",
        session_id="s1",
        conversation_name="",
        cwd="",
        model_label="",
        control_port=0,
        control_key="",
    )
    rebuilt = _projection_from_json(wire, record)
    assert rebuilt.supplements["a1"]["version"] == 3

    older = _projection_from_json({k: v for k, v in wire.items() if k != "supplements"}, record)
    assert older.supplements == {}


def test_bridge_rows_are_the_shared_decision_at_start_and_settle() -> None:
    """The phone's bridge summary is the TUI's words (`harness/bridge_copy.py`).

    The generic tail painted `op=channel_post channel_id=bcv_…`; the row now
    leads with the verb and the target, and the settle repaints it from the
    result's details on BOTH paths — the live fold and the history fold — so a
    watched call and its replay agree. The outcome word rides the line's end
    because the phone cell has no status cap.
    """
    args = {"op": "send", "to": "acc_7", "text": "ping"}
    assert _summarize_args("bridge", args) == "Sending to a teammate · ping"
    details = {"ok": True, "state": "sent", "destination_type": "peer_inbox"}
    settled = "Sent to a teammate · ping · not posted to a conversation"

    fold = make_fold()
    fold.fold_event(ToolExecutionStartEvent(tool_call_id="b1", tool_name="bridge", args=args))
    row = fold.projection.transcript[-1]
    assert row.summary == "Sending to a teammate · ping"
    fold.fold_event(
        ToolExecutionEndEvent(
            tool_call_id="b1",
            tool_name="bridge",
            result=ToolResult(
                tool_call_id="b1",
                tool_name="bridge",
                content=[TextContent(text="{}")],
                details=details,
            ),
        )
    )
    assert row.summary == settled

    from local_operator.mobile.projection import fold_messages_to_entries

    history: list[AgentMessage] = [
        Message(
            role="assistant",
            content=[TextContent(text="")],
            tool_calls=[ToolCall(id="b2", name="bridge", arguments=args)],
            stop_reason="toolUse",
        ),
        Message.tool_result(
            ToolResult(
                tool_call_id="b2",
                tool_name="bridge",
                content=[TextContent(text="{}")],
                details=details,
            )
        ),
    ]
    (entry,) = [e for e in fold_messages_to_entries(history) if e.kind == "tool"]
    assert entry.summary == settled

    refused = {"ok": False, "code": "not_permitted", "error": "writes are off"}
    fold.fold_event(
        ToolExecutionStartEvent(
            tool_call_id="b3",
            tool_name="bridge",
            args={"op": "channel_post", "channel_id": "bcv_b0044d9e1a2f", "body": "hi"},
        )
    )
    row = fold.projection.transcript[-1]
    assert "bcv_" not in row.summary
    fold.fold_event(
        ToolExecutionEndEvent(
            tool_call_id="b3",
            tool_name="bridge",
            result=ToolResult(
                tool_call_id="b3",
                tool_name="bridge",
                content=[TextContent(text="writes are off")],
                details=refused,
                is_error=True,
            ),
        )
    )
    assert row.tool_state == "failed"
    assert row.summary == "Couldn't post in a conversation · hi · refused · not_permitted"


# --- the Team Bridge row's facts ---------------------------------------------
#
# The phone renders a ``bridge`` row from ``details["bridge_row"]``, the shared
# ``harness/rows.py::bridge_row`` decision. These pin that the projection
# carries it on BOTH paint paths (live settle and history replay), that the
# outcome the phone must not paint as success arrives, and that no opaque
# Team Bridge id rides any field of it.

_BRIDGE_ID_PREFIXES = ("bcv_", "bcmsg_", "acc_", "ep_")


def _no_bridge_ids(value: Any) -> None:
    text = json.dumps(value)
    for prefix in _BRIDGE_ID_PREFIXES:
        assert prefix not in text, f"{prefix} leaked into bridge_row: {text}"


def _settle_bridge(args: dict[str, Any], details: dict[str, Any], *, error: bool = False) -> Any:
    fold = make_fold()
    fold.fold_event(ToolExecutionStartEvent(tool_call_id="b1", tool_name="bridge", args=args))
    fold.fold_event(
        ToolExecutionEndEvent(
            tool_call_id="b1",
            tool_name="bridge",
            result=ToolResult(
                tool_call_id="b1",
                content=[TextContent(text="ok")],
                details=details,
                is_error=error,
            ),
        )
    )
    return fold.projection.transcript[-1]


def test_bridge_peer_inbox_send_projects_inbox_only() -> None:
    row = _settle_bridge(
        {"op": "send", "recipient": "acc_01J9PRIYA", "body": "Can you take the cut?"},
        {
            "ok": True,
            "message_id": "bcmsg_01J9X",
            "state": "sent",
            "destination_type": "peer_inbox",
        },
    )
    facts = row.details["bridge_row"]
    assert facts["op"] == "send"
    assert facts["outcome"] == "inbox_only"
    _no_bridge_ids(facts)
    # The WORDS ride beside the tokens, rendered from the shared copy, so the
    # phone paints the TUI's strings and mints none of its own.
    copy = row.details["bridge_copy"]
    assert copy["outcome"] == "not posted to a conversation"
    assert copy["outcome_sentence"].startswith("Accepted into their inbox")
    _no_bridge_ids(copy)


def test_bridge_refusal_projects_refused_with_its_code() -> None:
    row = _settle_bridge(
        {
            "op": "channel_post",
            "endpoint_id": "ep_01J9",
            "conversation_id": "bcv_01J9",
            "body": "hi",
        },
        {"ok": False, "code": "not_member", "error": "not a member of bcv_01J9"},
        error=True,
    )
    facts = row.details["bridge_row"]
    assert (facts["outcome"], facts["code"]) == ("refused", "not_member")
    _no_bridge_ids(facts)
    assert row.details["bridge_copy"]["outcome"] == "refused · not_member"


def test_bridge_dm_target_is_a_label_never_an_id() -> None:
    row = _settle_bridge(
        {"op": "dm", "endpoint_id": "ep_01J9", "recipient": "acc_01J9PRIYA", "body": "hey"},
        {"ok": True, "content": "direct message to Priya Shah in bcv_01J9ABCDEF"},
    )
    facts = row.details["bridge_row"]
    assert facts["target"]["kind"] == "dm"
    assert facts["target"]["label"] == "Priya Shah"
    _no_bridge_ids(facts)
    assert row.details["bridge_copy"]["headline"] == "Direct message to Priya Shah"
    _no_bridge_ids(row.details["bridge_copy"])


def test_bridge_row_rides_the_replay_paint_too() -> None:
    """A reconnect must expand to what the live row did: history replay
    builds the details through the same function, so the facts agree."""
    args = {"op": "send", "recipient": "acc_01J9PRIYA", "body": "ping"}
    details = {"ok": True, "destination_type": "peer_inbox"}
    live = _settle_bridge(args, details)
    entries = fold_messages_to_entries(
        [
            Message.user("tell priya"),
            Message(
                role="assistant",
                content=[TextContent(text="")],
                tool_calls=[ToolCall(id="b1", name="bridge", arguments=args)],
            ),
            Message(
                role="tool",
                content=[TextContent(text="ok")],
                tool_call_id="b1",
                tool_name="bridge",
                provider_payload={"details": details},
            ),
        ]
    )
    replayed = next(e for e in entries if e.kind == "tool")
    assert replayed.details["bridge_row"] == live.details["bridge_row"]
    assert replayed.details["bridge_copy"] == live.details["bridge_copy"]
    assert replayed.details["bridge_row"]["outcome"] == "inbox_only"


def test_non_bridge_rows_carry_no_bridge_facts() -> None:
    fold = make_fold()
    fold.fold_event(
        ToolExecutionStartEvent(tool_call_id="t1", tool_name="bash", args={"command": "ls"})
    )
    fold.fold_event(
        ToolExecutionEndEvent(
            tool_call_id="t1",
            tool_name="bash",
            result=ToolResult(tool_call_id="t1", content=[TextContent(text="a")], details={}),
        )
    )
    assert "bridge_row" not in fold.projection.transcript[-1].details
    assert "bridge_copy" not in fold.projection.transcript[-1].details


def test_bridge_body_keeps_its_lines_for_the_markdown_render() -> None:
    """The phone renders the body as markdown; a flattened body loses lists
    and paragraphs. Other tools' args stay one-line compacted."""
    body = "**Heads up**\n\n- one\n- two"
    row = _settle_bridge({"op": "dm", "recipient": "acc_X", "body": body}, {"ok": True})
    assert row.details["args"]["body"] == body
    fold = make_fold()
    fold.fold_event(
        ToolExecutionStartEvent(tool_call_id="t9", tool_name="bash", args={"command": "a\nb"})
    )
    fold.fold_event(
        ToolExecutionEndEvent(
            tool_call_id="t9",
            tool_name="bash",
            result=ToolResult(tool_call_id="t9", content=[TextContent(text="")], details={}),
        )
    )
    assert fold.projection.transcript[-1].details["args"]["command"] == "a b"


def test_bridge_copy_scrubs_ids_from_every_field_including_the_error() -> None:
    """Review R3 / QA Q2: the outcome sentence interpolates the tool's raw
    ``error``, and real refusals name the conversation. Every copy field must be
    id-free on the WIRE, including ids whose tail carries ``_`` or ``-``."""
    row = _settle_bridge(
        {"op": "channel_post", "conversation_id": "bcv_Z", "body": "hi"},
        {
            "ok": False,
            "code": "not_member",
            "error": "you are not in bcv_Z (acc_remote_9) via ep_01J-ABC msg bcmsg_7",
        },
        error=True,
    )
    copy = row.details["bridge_copy"]
    # The core names the conversation in words where it can (#3203 R4); the
    # remaining ids are scrubbed here. Either way the sentence keeps its
    # refusal and code and carries no id.
    assert copy["outcome_sentence"].startswith("Refused: you are not in ")
    assert copy["outcome_sentence"].endswith("(not_member)")
    for value in copy.values():
        assert "remote_9" not in value and "-ABC" not in value
    _no_bridge_ids(copy)
    unconfirmed = _settle_bridge(
        {"op": "channel_post", "conversation_id": "bcv_Z", "body": "hi"},
        {"ok": False, "code": "post_failed", "error": "upstream 500 for bcv_QA0Z"},
        error=True,
    )
    assert unconfirmed.details["bridge_row"]["outcome"] == "unconfirmed"
    _no_bridge_ids(unconfirmed.details["bridge_copy"])


def test_bridge_peer_cycle_child_row_carries_the_same_facts() -> None:
    """Review R5: the peer-cycle child path is the third producer of a bridge
    row; it must carry the same tokens and copy as the live settle."""
    args = {"op": "send", "recipient": "acc_01J9PRIYA", "body": "ping"}
    details = {"ok": True, "destination_type": "peer_inbox"}
    live = _settle_bridge(args, details)
    child = _peer_cycle_child_row(
        {
            "tool_call_id": "b1",
            "tool_name": "bridge",
            "arguments": args,
            "result": {
                "tool_call_id": "b1",
                "tool_name": "bridge",
                "content": [{"type": "text", "text": "{}"}],
                "details": details,
            },
        }
    )
    assert child.details["bridge_row"] == live.details["bridge_row"]
    assert child.details["bridge_copy"] == live.details["bridge_copy"]
    assert child.details["bridge_copy"]["outcome"] == "not posted to a conversation"
    _no_bridge_ids(child.details["bridge_copy"])


def test_ephemeral_nested_eval_subcalls_live_visibility_and_retirement_match_replay() -> None:
    """Desktop #2347 parity: live nested ``eval`` sub-calls stay visible while
    the outer ``eval`` runs, retire automatically when the outer ``eval``
    settles, and leave zero live-vs-replay drift against
    ``fold_messages_to_entries``."""
    outer_id = "call_eval_1"
    nested_a = f"{outer_id}:{'a' * 32}"
    nested_b = f"{outer_id}:{'b' * 32}"

    fold = make_fold()
    fold.fold_event(AgentStartEvent(generation=1))
    user_msg = Message.user("Run analysis")
    fold.fold_event(MessageStartEvent(message=user_msg))
    fold.fold_event(MessageEndEvent(message=user_msg))

    outer_call = ToolCall(id=outer_id, name="eval", arguments={"code": "tool('read', path='a.py')"})
    asst_call_msg = Message.assistant(tool_calls=[outer_call])
    fold.fold_event(MessageStartEvent(message=asst_call_msg))
    fold.fold_event(MessageEndEvent(message=asst_call_msg))

    fold.fold_event(
        ToolExecutionStartEvent(tool_call_id=outer_id, tool_name="eval", args=outer_call.arguments)
    )
    fold.fold_event(
        ToolExecutionStartEvent(tool_call_id=nested_a, tool_name="read", args={"path": "a.py"})
    )
    fold.fold_event(
        ToolExecutionEndEvent(
            tool_call_id=nested_a,
            tool_name="read",
            result=ToolResult(
                tool_call_id=nested_a, tool_name="read", content=[TextContent(text="ok")]
            ),
        )
    )
    fold.fold_event(
        ToolExecutionStartEvent(tool_call_id=nested_b, tool_name="bash", args={"command": "ls"})
    )
    # While outer eval is running, both nested sub-calls are visible in live projection.
    live_tool_ids = [r.tool_call_id for r in fold.projection.transcript if r.kind == "tool"]
    assert live_tool_ids == [outer_id, nested_a, nested_b]

    fold.fold_event(
        ToolExecutionEndEvent(
            tool_call_id=nested_b,
            tool_name="bash",
            result=ToolResult(
                tool_call_id=nested_b, tool_name="bash", content=[TextContent(text="a.py")]
            ),
        )
    )
    outer_result = ToolResult(
        tool_call_id=outer_id, tool_name="eval", content=[TextContent(text="done")]
    )
    fold.fold_event(
        ToolExecutionEndEvent(tool_call_id=outer_id, tool_name="eval", result=outer_result)
    )
    answer_msg = Message.assistant("Analysis complete.")
    fold.fold_event(MessageStartEvent(message=answer_msg))
    fold.fold_event(MessageEndEvent(message=answer_msg))
    fold.fold_event(AgentEndEvent(generation=1))

    # Once outer eval settles, ephemeral nested rows are retired cleanly.
    settled_live_tools = [r.tool_call_id for r in fold.projection.transcript if r.kind == "tool"]
    assert settled_live_tools == [outer_id]

    # Durable replay through fold_messages_to_entries matches the exact tool rows.
    history: list[AgentMessage] = [
        user_msg,
        asst_call_msg,
        Message.tool_result(outer_result),
        answer_msg,
    ]
    replayed = fold_messages_to_entries(history)
    replayed_tools = [r.tool_call_id for r in replayed if r.kind == "tool"]
    assert settled_live_tools == replayed_tools


def test_ephemeral_nested_eval_subcalls_retire_on_abort_and_preserve_peer_cycle_detection() -> None:
    """Aborted turns retire orphaned nested eval rows and mark the abandoned
    outer tool interrupted, while peer-cycle live step_live_result and certified
    child restoration remain intact."""
    outer_id = "call_eval_abort"
    nested_id = f"{outer_id}:{'0123456789abcdef' * 2}"

    fold = make_fold()
    fold.fold_event(AgentStartEvent(generation=1))
    fold.fold_event(ToolExecutionStartEvent(tool_call_id=outer_id, tool_name="eval", args={}))
    fold.fold_event(ToolExecutionStartEvent(tool_call_id=nested_id, tool_name="read", args={}))
    assert [r.tool_call_id for r in fold.projection.transcript if r.kind == "tool"] == [
        outer_id,
        nested_id,
    ]

    # Cut-off turn ends without ToolExecutionEndEvent for either call.
    fold.fold_event(AgentEndEvent(generation=1, aborted=True))
    tools_after_abort = [r for r in fold.projection.transcript if r.kind == "tool"]
    assert [r.tool_call_id for r in tools_after_abort] == [outer_id]
    assert tools_after_abort[0].tool_state == "interrupted"

    # Peer-cycle detection with a wrapped nested send + quiet eval root still
    # steps live results and restores the certified child row cleanly.
    from local_operator.harness.types import QUIET_TURN_KEY, PeerMessageDeliveredEvent
    from tests.unit.session.test_peer_cycle_display_archive import make_cycle

    _, history, record = make_cycle(wrapped_send=True)
    peer_proj = SessionProjection(session_id=record["session_id"], pid=1)
    peer_fold = ProjectionFold(peer_proj)
    peer_fold.set_peer_cycle_source(
        {"records": [record]}, transcript=None, owner_epoch="owner-epoch"
    )
    peer_fold.fold_history(history)
    # Certified peer_cycle child row restored on fold_history survives a subsequent AgentEndEvent.
    certified_before = [
        r.tool_call_id for r in peer_proj.transcript if r.kind == "tool" and r.tool_name == "send"
    ]
    assert len(certified_before) == 1
    peer_fold.fold_event(AgentEndEvent(generation=1))
    certified_after = [
        r.tool_call_id for r in peer_proj.transcript if r.kind == "tool" and r.tool_name == "send"
    ]
    assert certified_after == certified_before

    # Direct live peer-cycle still closes through step_live_result even when
    # preceded by an ephemeral nested eval call in an unrelated turn.
    live_proj = SessionProjection(session_id="sess-live-peer", pid=1)
    live_fold = ProjectionFold(live_proj)
    live_fold.set_peer_cycle_source(None, transcript=None, owner_epoch="owner-epoch")
    live_fold.fold_event(AgentStartEvent(generation=1))
    live_fold.fold_event(
        PeerMessageDeliveredEvent(message_id="pm-1", body="hello", sender={"pid": 42})
    )
    send_call = ToolCall(id="call_send_1", name="send", arguments={"message": "ack"})
    quiet_call = ToolCall(id="call_quiet_1", name="no_reply", arguments={})
    live_fold.fold_event(MessageEndEvent(message=Message.assistant(tool_calls=[send_call])))
    live_fold.fold_event(
        ToolExecutionStartEvent(
            tool_call_id="call_send_1", tool_name="send", args={"message": "ack"}
        )
    )
    live_fold.fold_event(
        ToolExecutionEndEvent(
            tool_call_id="call_send_1",
            tool_name="send",
            result=ToolResult(
                tool_call_id="call_send_1",
                tool_name="send",
                content=[TextContent(text="sent")],
                details={},
            ),
        )
    )
    live_fold.fold_event(MessageEndEvent(message=Message.assistant(tool_calls=[quiet_call])))
    live_fold.fold_event(
        ToolExecutionStartEvent(tool_call_id="call_quiet_1", tool_name="no_reply", args={})
    )
    live_fold.fold_event(
        ToolExecutionEndEvent(
            tool_call_id="call_quiet_1",
            tool_name="no_reply",
            result=ToolResult(
                tool_call_id="call_quiet_1",
                tool_name="no_reply",
                content=[],
                details={QUIET_TURN_KEY: True},
            ),
        )
    )
    assert any("peer_cycle" in row.details for row in live_proj.transcript)


def test_user_action_waiting_notice_scoped_to_running_tool_and_retired_cleanly() -> None:
    """Desktop #2318 parity: ``attention='user_action'`` notices project only
    while their linked tool call is running, replace prior notices for the same
    call, and retire on tool end, drop, turn end, and history rebuild."""
    fold = make_fold()
    fold.fold_event(AgentStartEvent(generation=1))

    # Stale/unlinked user_action notices before the tool starts are dropped.
    fold.fold_event(
        NoticeEvent(text="Too early", kind="info", attention="user_action", tool_call_id="c1")
    )
    fold.fold_event(NoticeEvent(text="No call id", kind="info", attention="user_action"))
    assert [r for r in fold.projection.transcript if r.kind == "notice"] == []

    # Queued (not yet running) tool also refuses a waiting notice.
    fold.fold_event(
        ToolCallComposeEvent(
            tool_call_id="c1", tool_name="bash", argument_bytes=8, dictation_complete=True
        )
    )
    fold.fold_event(
        NoticeEvent(text="Still queued", kind="info", attention="user_action", tool_call_id="c1")
    )
    assert [r for r in fold.projection.transcript if r.kind == "notice"] == []

    # Running tool admits the waiting notice with typed details.
    fold.fold_event(ToolExecutionStartEvent(tool_call_id="c1", tool_name="bash", args={}))
    fold.fold_event(
        NoticeEvent(
            text="Sign in in your browser (step 1).",
            kind="info",
            attention="user_action",
            tool_call_id="c1",
        )
    )
    notices = [r for r in fold.projection.transcript if r.kind == "notice"]
    assert len(notices) == 1
    assert notices[0].text == "Sign in in your browser (step 1)."
    assert notices[0].details == {
        "severity": "info",
        "attention": "user_action",
        "tool_call_id": "c1",
    }

    # A second waiting notice for the same running tool replaces the first.
    fold.fold_event(
        NoticeEvent(
            text="Confirm access in your browser (step 2).",
            kind="info",
            attention="user_action",
            tool_call_id="c1",
        )
    )
    notices = [r for r in fold.projection.transcript if r.kind == "notice"]
    assert [n.text for n in notices] == ["Confirm access in your browser (step 2)."]

    # ToolExecutionEndEvent retires the linked notice immediately.
    fold.fold_event(
        ToolExecutionEndEvent(
            tool_call_id="c1",
            tool_name="bash",
            result=ToolResult(
                tool_call_id="c1", tool_name="bash", content=[TextContent(text="ok")]
            ),
        )
    )
    assert [r for r in fold.projection.transcript if r.kind == "notice"] == []

    # Late notice after the tool settled is dropped.
    fold.fold_event(
        NoticeEvent(text="Late notice", kind="info", attention="user_action", tool_call_id="c1")
    )
    assert [r for r in fold.projection.transcript if r.kind == "notice"] == []

    # _drop_tool_row (e.g. ask-gate divert or nested eval retirement) retires it too.
    fold.fold_event(ToolExecutionStartEvent(tool_call_id="c2", tool_name="bash", args={}))
    fold.fold_event(
        NoticeEvent(text="Wait on c2", kind="info", attention="user_action", tool_call_id="c2")
    )
    assert len([r for r in fold.projection.transcript if r.kind == "notice"]) == 1
    fold._drop_tool_row("c2")
    assert [r for r in fold.projection.transcript if r.kind == "notice"] == []

    # AgentEndEvent retires any remaining waiting notice on an aborted turn.
    fold.fold_event(ToolExecutionStartEvent(tool_call_id="c3", tool_name="bash", args={}))
    fold.fold_event(
        NoticeEvent(text="Wait on c3", kind="info", attention="user_action", tool_call_id="c3")
    )
    assert len([r for r in fold.projection.transcript if r.kind == "notice"]) == 1
    fold.fold_event(AgentEndEvent(generation=1, aborted=True))
    assert [r for r in fold.projection.transcript if r.kind == "notice"] == []


def test_agent_end_retires_abandoned_live_tool_rows_and_accepts_late_end() -> None:
    """Desktop #2337 parity: ``AgentEndEvent`` settles abandoned composing,
    queued, and running tool rows to ``interrupted`` (matching replay) while
    leaving settled rows untouched and still accepting a late real end."""
    fold = make_fold()
    fold.fold_event(AgentStartEvent(generation=1))
    fold.fold_event(ToolExecutionStartEvent(tool_call_id="done_c", tool_name="bash", args={}))
    fold.fold_event(
        ToolExecutionEndEvent(
            tool_call_id="done_c",
            tool_name="bash",
            result=ToolResult(
                tool_call_id="done_c", tool_name="bash", content=[TextContent(text="ok")]
            ),
        )
    )
    fold.fold_event(
        ToolCallComposeEvent(tool_call_id="comp_c", tool_name="read", argument_bytes=10)
    )
    fold.fold_event(
        ToolCallComposeEvent(
            tool_call_id="queue_c", tool_name="write", argument_bytes=12, dictation_complete=True
        )
    )
    fold.fold_event(
        ToolExecutionStartEvent(tool_call_id="run_c", tool_name="bash", args={"command": "echo hi"})
    )
    fold.fold_event(AgentEndEvent(generation=1, aborted=True))

    states = {r.tool_call_id: r.tool_state for r in fold.projection.transcript if r.kind == "tool"}
    assert states == {
        "done_c": "done",
        "comp_c": "interrupted",
        "queue_c": "interrupted",
        "run_c": "interrupted",
    }

    # A late real ToolExecutionEndEvent still settles with its true outcome and stashed args.
    fold.fold_event(
        ToolExecutionEndEvent(
            tool_call_id="run_c",
            tool_name="bash",
            result=ToolResult(
                tool_call_id="run_c", tool_name="bash", content=[TextContent(text="hi")]
            ),
            duration_s=1.2,
        )
    )
    run_row = next(r for r in fold.projection.transcript if r.tool_call_id == "run_c")
    assert run_row.tool_state == "done"
    assert run_row.elapsed_s == 1.2
    assert run_row.details.get("args") == {"command": "echo hi"}


def test_user_action_notice_advances_version_and_skips_bump_on_reject() -> None:
    """R1-M1: accepted ``attention='user_action'`` notices (both initial and
    replacement for a running tool) must fall through to ``_bump()`` so
    ``MobileDaemon._connect_phone`` pushes a repaint, while rejected notices
    (non-running tool, missing id, or blank text) leave ``version`` unchanged."""
    fold = make_fold()
    fold.fold_event(AgentStartEvent(generation=1))

    # Rejected: tool has not started yet, missing call id, or blank text.
    v_before = fold.projection.version
    fold.fold_event(
        NoticeEvent(text="Too early", kind="info", attention="user_action", tool_call_id="c1")
    )
    fold.fold_event(NoticeEvent(text="No call id", kind="info", attention="user_action"))
    fold.fold_event(
        NoticeEvent(text="   ", kind="info", attention="user_action", tool_call_id="c1")
    )
    assert fold.projection.version == v_before

    # Rejected: tool is queued, not yet running.
    fold.fold_event(
        ToolCallComposeEvent(
            tool_call_id="c1", tool_name="bash", argument_bytes=8, dictation_complete=True
        )
    )
    v_queued = fold.projection.version
    fold.fold_event(
        NoticeEvent(text="Still queued", kind="info", attention="user_action", tool_call_id="c1")
    )
    assert fold.projection.version == v_queued

    # Accepted initial notice for running tool increments version.
    fold.fold_event(ToolExecutionStartEvent(tool_call_id="c1", tool_name="bash", args={}))
    v_running = fold.projection.version
    fold.fold_event(
        NoticeEvent(
            text="Complete OAuth sign-in (step 1).",
            kind="info",
            attention="user_action",
            tool_call_id="c1",
        )
    )
    assert fold.projection.version == v_running + 1

    # Rejected blank-text notice for the running tool does not bump version or drop notice.
    fold.fold_event(
        NoticeEvent(text="  \n\t ", kind="info", attention="user_action", tool_call_id="c1")
    )
    assert fold.projection.version == v_running + 1
    assert [r.text for r in fold.projection.transcript if r.kind == "notice"] == [
        "Complete OAuth sign-in (step 1)."
    ]

    # Accepted replacement notice for the same running tool increments version again.
    fold.fold_event(
        NoticeEvent(
            text="Approve permissions in your browser (step 2).",
            kind="warning",
            attention="user_action",
            tool_call_id="c1",
        )
    )
    assert fold.projection.version == v_running + 2
    assert [r.text for r in fold.projection.transcript if r.kind == "notice"] == [
        "Approve permissions in your browser (step 2)."
    ]

    # Once the tool settles, a late notice is rejected without bumping version.
    fold.fold_event(
        ToolExecutionEndEvent(
            tool_call_id="c1",
            tool_name="bash",
            result=ToolResult(
                tool_call_id="c1", tool_name="bash", content=[TextContent(text="ok")]
            ),
        )
    )
    v_settled = fold.projection.version
    fold.fold_event(
        NoticeEvent(text="Too late", kind="info", attention="user_action", tool_call_id="c1")
    )
    assert fold.projection.version == v_settled


def test_agent_start_retires_lingering_transient_rows_when_agent_end_skipped() -> None:
    """R1-m2: ``AgentStartEvent`` retires lingering ``user_action`` notices and
    ephemeral nested ``eval`` sub-calls from turn 1 when ``AgentEndEvent`` was
    skipped before turn 2 starts (matching Desktop #2318)."""
    outer_id = "call_eval_t1"
    nested_id = f"{outer_id}:{'0123456789abcdef' * 2}"

    fold = make_fold()
    fold.fold_event(AgentStartEvent(generation=1))
    fold.fold_event(ToolExecutionStartEvent(tool_call_id=outer_id, tool_name="eval", args={}))
    fold.fold_event(ToolExecutionStartEvent(tool_call_id=nested_id, tool_name="read", args={}))
    fold.fold_event(ToolExecutionStartEvent(tool_call_id="c_auth", tool_name="bash", args={}))
    fold.fold_event(
        NoticeEvent(
            text="Approve login in browser.",
            kind="info",
            attention="user_action",
            tool_call_id="c_auth",
        )
    )

    assert [r.tool_call_id for r in fold.projection.transcript if r.kind == "tool"] == [
        outer_id,
        nested_id,
        "c_auth",
    ]
    assert [r.id for r in fold.projection.transcript if r.kind == "notice"] == ["nt-action-c_auth"]

    # Skip AgentEndEvent and begin turn 2 directly.
    fold.fold_event(AgentStartEvent(generation=2))

    assert [r for r in fold.projection.transcript if r.kind == "notice"] == []
    assert [r.tool_call_id for r in fold.projection.transcript if r.kind == "tool"] == [
        outer_id,
        "c_auth",
    ]
    assert fold._tool_action_notice_ids == {}
    assert fold._ephemeral_nested_calls == {}


def test_monitor_prompt_alert_details_match_across_live_replay_and_tier3() -> None:
    """Desktop #2354: producer-typed monitor_prompt alert kind (disabled/stalled/blind)
    and sanitized name survive live delivery, durable replay, and Tier-3 capping,
    while routine/unlisted monitor kinds never emit an alert kind."""
    from local_operator.mobile.projection import (
        cap_projection_frame,
        fold_messages_to_entries,
    )
    from local_operator.mobile.types import TranscriptEntry
    from local_operator.monitors.spec import MONITOR_PROMPT_MESSAGE_TYPE

    for kind in ("disabled", "stalled", "blind"):
        raw_details = {
            "kind": kind,
            "name": "CI\x1b[31m watch\nline2",
            "text": f"Watch {kind}",
            "notify": True,
        }
        msg = CustomMessage(
            id=f"m-{kind}", custom_type=MONITOR_PROMPT_MESSAGE_TYPE, details=raw_details
        )
        (replayed,) = fold_messages_to_entries([msg])
        live = make_fold()
        live.note_nonpeer_delivery(
            raw_details["text"],
            message_id=msg.id,
            custom_type=MONITOR_PROMPT_MESSAGE_TYPE,
            display_details=raw_details,
        )
        (live_row,) = live.projection.transcript
        assert replayed.custom_type == live_row.custom_type == MONITOR_PROMPT_MESSAGE_TYPE
        assert replayed.details == {"kind": kind, "name": "CI watch line2"}
        assert live_row.details["kind"] == kind
        assert live_row.details["name"] == "CI watch line2"

        # Tier-3 frame pressure keeps alert kind + name while shedding unrelated expand payloads.
        proj = SessionProjection(
            session_id="s1",
            pid=1,
            transcript=[
                live_row,
                TranscriptEntry(id="big-tool", kind="tool", details={"output": "x" * 30_000}),
            ],
        )
        frame, degraded = cap_projection_frame(proj, cap_bytes=12_000)
        assert degraded
        assert frame["transcript"][0]["details"] == {"kind": kind, "name": "CI watch line2"}
        assert frame["transcript"][1]["details"] == {}

    # Unlisted/routine kind (e.g. "restored") must NOT emit alert `kind` in live, replay, or Tier 3.
    routine_details = {"kind": "restored", "name": "CI watch", "text": "Monitor restored"}
    routine_msg = CustomMessage(
        id="m-restored", custom_type=MONITOR_PROMPT_MESSAGE_TYPE, details=routine_details
    )
    (routine_replayed,) = fold_messages_to_entries([routine_msg])
    assert routine_replayed.details == {"name": "CI watch"}

    live_routine = make_fold()
    live_routine.note_nonpeer_delivery(
        routine_details["text"],
        message_id=routine_msg.id,
        custom_type=MONITOR_PROMPT_MESSAGE_TYPE,
        display_details=routine_details,
    )
    (live_routine_row,) = live_routine.projection.transcript
    assert "kind" not in live_routine_row.details
    assert live_routine_row.details["name"] == "CI watch"

    # Even if an unlisted kind were injected directly into a projection entry, Tier 3 strips it.
    poisoned = SessionProjection(
        session_id="s1",
        pid=1,
        transcript=[
            TranscriptEntry(
                id="m-poison",
                kind="notice",
                text="restored",
                custom_type=MONITOR_PROMPT_MESSAGE_TYPE,
                details={"kind": "restored", "name": "CI watch", "extra": "drop-me"},
            ),
            TranscriptEntry(id="big", kind="tool", details={"output": "x" * 30_000}),
        ],
    )
    frame, degraded = cap_projection_frame(poisoned, cap_bytes=12_000)
    assert degraded
    assert frame["transcript"][0]["details"] == {"name": "CI watch"}

    # Unhashable / non-string details.kind must never raise TypeError across
    # replay, live delivery, or Tier-3 frame capping, and must not preserve "kind".
    for idx, bad_kind in enumerate((["disabled"], {"a": 1}, 123, None)):
        bad_details: dict[str, Any] = {"kind": bad_kind, "name": "CI watch", "text": "x"}
        bad_msg = CustomMessage(
            id=f"m-bad-kind-{idx}", custom_type=MONITOR_PROMPT_MESSAGE_TYPE, details=bad_details
        )
        (bad_replayed,) = fold_messages_to_entries([bad_msg])
        assert "kind" not in bad_replayed.details
        assert bad_replayed.details == {"name": "CI watch"}

        bad_live = make_fold()
        bad_live.note_nonpeer_delivery(
            "x",
            message_id=bad_msg.id,
            custom_type=MONITOR_PROMPT_MESSAGE_TYPE,
            display_details=bad_details,
        )
        (bad_live_row,) = bad_live.projection.transcript
        assert "kind" not in bad_live_row.details

        bad_proj = SessionProjection(
            session_id="s1",
            pid=1,
            transcript=[
                TranscriptEntry(
                    id=f"m-tier3-bad-{idx}",
                    kind="notice",
                    text="x",
                    custom_type=MONITOR_PROMPT_MESSAGE_TYPE,
                    details={"kind": bad_kind, "name": "CI watch", "extra": "drop-me"},
                ),
                TranscriptEntry(id="big", kind="tool", details={"output": "x" * 30_000}),
            ],
        )
        bad_frame, bad_degraded = cap_projection_frame(bad_proj, cap_bytes=12_000)
        assert bad_degraded
        assert bad_frame["transcript"][0]["details"] == {"name": "CI watch"}

    # Legacy entries with empty custom_type and details.custom_kind preserve bounded
    # monitor alert and video job_result keys AND retain custom_kind across Tier 3.
    legacy_proj = SessionProjection(
        session_id="s1",
        pid=1,
        transcript=[
            TranscriptEntry(
                id="m-legacy-alert",
                kind="notice",
                text="Watch disabled",
                custom_type="",
                details={
                    "custom_kind": MONITOR_PROMPT_MESSAGE_TYPE,
                    "kind": "disabled",
                    "name": "CI watch",
                    "extra": "drop-me",
                },
            ),
            TranscriptEntry(
                id="jr-legacy-vid",
                kind="notice",
                text="",
                custom_type="",
                details={
                    "custom_kind": "job_result",
                    "job": "vid_legacy",
                    "job_id": "obs_legacy",
                    "content_type": "video/mp4",
                    "media_result": True,
                    "material": "video",
                    "signed_url": "https://secret.example/drop",
                },
            ),
            TranscriptEntry(
                id="m-legacy-bad-kind",
                kind="notice",
                text="ignored",
                custom_type="",
                details={"custom_kind": ["job_result"], "extra": "drop-me"},
            ),
            TranscriptEntry(id="big", kind="tool", details={"output": "x" * 30_000}),
        ],
    )
    legacy_frame, legacy_degraded = cap_projection_frame(legacy_proj, cap_bytes=12_000)
    assert legacy_degraded
    assert legacy_frame["transcript"][0]["details"] == {
        "custom_kind": MONITOR_PROMPT_MESSAGE_TYPE,
        "kind": "disabled",
        "name": "CI watch",
    }
    assert legacy_frame["transcript"][1]["details"] == {
        "custom_kind": "job_result",
        "job": "vid_legacy",
        "job_id": "obs_legacy",
        "content_type": "video/mp4",
        "media_result": True,
        "material": "video",
    }
    assert legacy_frame["transcript"][2]["details"] == {}


def test_detached_media_tool_details_and_video_status_allowlist_across_live_replay_tier3() -> None:
    """Desktop #2357: generate_video, generate_music, and video_status preserve
    bounded job/status facts across live updates/settle, durable replay, and
    Tier-3 capping while stripping signed URLs, provider payloads, and faults."""
    from local_operator.mobile.projection import (
        cap_projection_frame,
        fold_messages_to_entries,
    )
    from local_operator.mobile.types import TranscriptEntry

    digest = "0123456789abcdef0123456789abcdef"

    # 1. generate_video queued registration + estimated_cost_usd + skipped fault
    gv_call = ToolCall(id="c-gv", name="generate_video", arguments={"prompt": "ocean waves"})
    gv_details = {
        "stage": "queued",
        "job_id": "vid_job_1",
        "estimated_cost_usd": 0.45,
        "provider_url": "https://example.invalid/provider",
    }
    gv_assistant = Message.assistant(tool_calls=[gv_call])
    gv_result = Message.tool_result(
        ToolResult(
            tool_call_id="c-gv",
            content=[TextContent(text="Queued video")],
            details=gv_details,
        )
    )
    replayed_gv = [
        e for e in fold_messages_to_entries([gv_assistant, gv_result]) if e.kind == "tool"
    ][0]
    assert replayed_gv.details["stage"] == "queued"
    assert replayed_gv.details["job_id"] == "vid_job_1"
    assert replayed_gv.details["estimated_cost_usd"] == 0.45
    assert "provider_url" not in replayed_gv.details

    live_gv = make_fold()
    live_gv.fold_event(
        ToolExecutionStartEvent(
            tool_call_id="c-gv", tool_name="generate_video", args={"prompt": "ocean waves"}
        )
    )
    live_gv.fold_event(
        ToolExecutionUpdateEvent(
            tool_call_id="c-gv",
            tool_name="generate_video",
            partial_result=AgentToolUpdate(
                content=[TextContent(text="Submitting")],
                details={"stage": "queued", "job_id": "vid_job_1", "estimated_cost_usd": 0.45},
            ),
        )
    )
    assert live_gv.projection.transcript[-1].details["job_id"] == "vid_job_1"
    assert live_gv.projection.transcript[-1].details["estimated_cost_usd"] == 0.45
    live_gv.fold_event(
        ToolExecutionEndEvent(
            tool_call_id="c-gv",
            tool_name="generate_video",
            result=ToolResult(
                tool_call_id="c-gv",
                content=[TextContent(text="Queued video")],
                details=gv_details,
            ),
        )
    )
    assert live_gv.projection.transcript[-1].details == replayed_gv.details

    # Skipped generate_video keeps only __fault="skipped" (never stale queued stage/job_id).
    gv_skip_call = ToolCall(id="c-gv-skip", name="generate_video", arguments={"prompt": "skip"})
    gv_skip_res = Message.tool_result(
        ToolResult(
            tool_call_id="c-gv-skip",
            content=[TextContent(text="Skipped")],
            details={"__fault": "skipped", "stage": "queued", "job_id": "stale"},
        )
    )
    replayed_skip = [
        e
        for e in fold_messages_to_entries(
            [Message.assistant(tool_calls=[gv_skip_call]), gv_skip_res]
        )
        if e.kind == "tool"
    ][0]
    assert replayed_skip.details["__fault"] == "skipped"
    assert "stage" not in replayed_skip.details
    assert "job_id" not in replayed_skip.details

    # Non-"skipped" truthy __fault (aborted, denied, non-string True) on generate_video /
    # generate_image must never strip __fault while forwarding queued stage/job_id.
    for tool_nm, fault_val in (
        ("generate_video", "aborted"),
        ("generate_video", "denied"),
        ("generate_video", True),
        ("generate_image", "gate_failed"),
    ):
        f_call = ToolCall(id=f"c-f-{tool_nm}-{fault_val}", name=tool_nm, arguments={})
        f_res = Message.tool_result(
            ToolResult(
                tool_call_id=f_call.id,
                content=[TextContent(text="Faulted")],
                details={"__fault": fault_val, "stage": "queued", "job_id": "stale_vid"},
            )
        )
        replayed_fault = [
            e
            for e in fold_messages_to_entries([Message.assistant(tool_calls=[f_call]), f_res])
            if e.kind == "tool"
        ][0]
        assert "stage" not in replayed_fault.details
        assert "job_id" not in replayed_fault.details
        if isinstance(fault_val, str):
            assert replayed_fault.details["__fault"] == fault_val
        else:
            assert "__fault" not in replayed_fault.details

    # 2. generate_music / modify_music keep material="music" + job_id ONLY when a
    #    progress-contract discriminator is present (matching Desktop progressDetailsFrom).
    gm_call = ToolCall(id="c-gm", name="generate_music", arguments={"prompt": "ambient"})
    gm_res = Message.tool_result(
        ToolResult(
            tool_call_id="c-gm",
            content=[TextContent(text="Queued music")],
            details={"material": "music", "job_id": "mus_1", "stage": "queued"},
        )
    )
    replayed_gm = [
        e
        for e in fold_messages_to_entries([Message.assistant(tool_calls=[gm_call]), gm_res])
        if e.kind == "tool"
    ][0]
    assert replayed_gm.details["material"] == "music"
    assert replayed_gm.details["job_id"] == "mus_1"
    assert replayed_gm.details["stage"] == "queued"

    # Numeric non-bool total + item satisfies the discriminator gate too.
    gm_num_call = ToolCall(id="c-gm-num", name="modify_music", arguments={"prompt": "remix"})
    gm_num_res = Message.tool_result(
        ToolResult(
            tool_call_id="c-gm-num",
            content=[TextContent(text="Queued remix")],
            details={"material": "music", "job_id": "mus_num", "total": 2, "item": 1},
        )
    )
    replayed_gm_num = [
        e
        for e in fold_messages_to_entries([Message.assistant(tool_calls=[gm_num_call]), gm_num_res])
        if e.kind == "tool"
    ][0]
    assert replayed_gm_num.details["material"] == "music"
    assert replayed_gm_num.details["job_id"] == "mus_num"

    # Without a progress discriminator (or with bool total/item), music tool drops job_id/material.
    for idx, bad_music_details in enumerate(
        (
            {"material": "music", "job_id": "mus_no_disc"},
            {"material": "music", "job_id": "mus_bool", "total": True, "item": 1},
        )
    ):
        m_call = ToolCall(id=f"c-gm-bad-{idx}", name="generate_music", arguments={})
        m_res = Message.tool_result(
            ToolResult(
                tool_call_id=m_call.id,
                content=[TextContent(text="Done")],
                details=bad_music_details,
            )
        )
        replayed_m_bad = [
            e
            for e in fold_messages_to_entries([Message.assistant(tool_calls=[m_call]), m_res])
            if e.kind == "tool"
        ][0]
        assert "material" not in replayed_m_bad.details
        assert "job_id" not in replayed_m_bad.details

    # 3. video_status allowlist: completed, direct poll, running (with watcher),
    #    and rejection of signed URLs / arbitrary logs / __fault / non-video material.
    vs_call = ToolCall(id="c-vs", name="video_status", arguments={"job_id": "vid_job_1"})
    vs_res = Message.tool_result(
        ToolResult(
            tool_call_id="c-vs",
            content=[TextContent(text="Completed")],
            details={
                "job_id": "vid_job_1",
                "state": "completed",
                "content_type": "video/mp4",
                "digest": digest,
                "duration_s": 6.0,
                "cost_usd": 0.42,
                "billing_basis": "billed",
                "signed_url": "https://example.invalid/clip.mp4",
                "provider_payload": {"raw": "payload"},
                "log_lines": ["should-not-leak"],
            },
        )
    )
    replayed_vs = [
        e
        for e in fold_messages_to_entries([Message.assistant(tool_calls=[vs_call]), vs_res])
        if e.kind == "tool"
    ][0]
    assert replayed_vs.details["job_id"] == "vid_job_1"
    assert replayed_vs.details["state"] == "completed"
    assert replayed_vs.details["content_type"] == "video/mp4"
    assert replayed_vs.details["digest"] == digest
    assert replayed_vs.details["duration_s"] == 6.0
    assert replayed_vs.details["cost_usd"] == 0.42
    assert replayed_vs.details["billing_basis"] == "billed"
    assert "signed_url" not in replayed_vs.details
    assert "provider_payload" not in replayed_vs.details
    assert "log_lines" not in replayed_vs.details

    # Direct cold poll (no state/job_id, uses job) normalizes to state="completed" + job_id.
    vs_direct_call = ToolCall(id="c-vs-d", name="video_status", arguments={})
    vs_direct_res = Message.tool_result(
        ToolResult(
            tool_call_id="c-vs-d",
            content=[TextContent(text="Done")],
            details={"job": "vid_direct", "content_type": "video/webm", "digests": [digest]},
        )
    )
    replayed_vs_direct = [
        e
        for e in fold_messages_to_entries(
            [Message.assistant(tool_calls=[vs_direct_call]), vs_direct_res]
        )
        if e.kind == "tool"
    ][0]
    assert replayed_vs_direct.details["job_id"] == "vid_direct"
    assert replayed_vs_direct.details["state"] == "completed"
    assert replayed_vs_direct.details["content_type"] == "video/webm"
    assert replayed_vs_direct.details["digest"] == digest

    # Running video_status keeps distinct watcher_job_id; faulted/non-video yields none.
    vs_run_call = ToolCall(id="c-vs-r", name="video_status", arguments={})
    vs_run_res = Message.tool_result(
        ToolResult(
            tool_call_id="c-vs-r",
            content=[TextContent(text="Running")],
            details={
                "job_id": "vid_r",
                "state": "running",
                "watcher_job_id": "watch_1",
                "signed_url": "https://example.invalid/running",
            },
        )
    )
    replayed_vs_run = [
        e
        for e in fold_messages_to_entries([Message.assistant(tool_calls=[vs_run_call]), vs_run_res])
        if e.kind == "tool"
    ][0]
    assert replayed_vs_run.details["job_id"] == "vid_r"
    assert replayed_vs_run.details["state"] == "running"
    assert replayed_vs_run.details["watcher_job_id"] == "watch_1"
    assert "signed_url" not in replayed_vs_run.details

    vs_bad_call = ToolCall(id="c-vs-b", name="video_status", arguments={})
    vs_bad_res = Message.tool_result(
        ToolResult(
            tool_call_id="c-vs-b",
            content=[TextContent(text="Fault")],
            details={
                "job_id": "vid_bad",
                "state": "completed",
                "content_type": "video/mp4",
                "__fault": "aborted",
            },
        )
    )
    replayed_vs_bad = [
        e
        for e in fold_messages_to_entries([Message.assistant(tool_calls=[vs_bad_call]), vs_bad_res])
        if e.kind == "tool"
    ][0]
    assert "job_id" not in replayed_vs_bad.details
    assert "state" not in replayed_vs_bad.details

    # Explicit material=None on video_status is rejected (matching JS material !== undefined).
    vs_null_call = ToolCall(id="c-vs-null", name="video_status", arguments={})
    vs_null_res = Message.tool_result(
        ToolResult(
            tool_call_id="c-vs-null",
            content=[TextContent(text="Done")],
            details={
                "job_id": "vid_null",
                "state": "completed",
                "content_type": "video/mp4",
                "material": None,
            },
        )
    )
    replayed_vs_null = [
        e
        for e in fold_messages_to_entries(
            [Message.assistant(tool_calls=[vs_null_call]), vs_null_res]
        )
        if e.kind == "tool"
    ][0]
    assert "job_id" not in replayed_vs_null.details
    assert "state" not in replayed_vs_null.details

    # 4. Tier-3 cap preserves only bounded condense keys on detached media tools and
    #    still sheds ordinary tools to {}.
    proj = SessionProjection(
        session_id="s1",
        pid=1,
        transcript=[
            replayed_gv,
            replayed_skip,
            replayed_gm,
            replayed_vs,
            TranscriptEntry(
                id="plain-bash",
                kind="tool",
                tool_name="bash",
                details={"output": "x" * 30_000, "job_id": "ignored"},
            ),
        ],
    )
    frame, degraded = cap_projection_frame(proj, cap_bytes=12_000)
    assert degraded
    by_id = {row["id"]: row for row in frame["transcript"]}
    assert by_id[replayed_gv.id]["details"] == {"stage": "queued", "job_id": "vid_job_1"}
    assert by_id[replayed_skip.id]["details"] == {"__fault": "skipped"}
    assert by_id[replayed_gm.id]["details"] == {
        "material": "music",
        "job_id": "mus_1",
        "stage": "queued",
    }
    assert by_id[replayed_vs.id]["details"] == {
        "job_id": "vid_job_1",
        "state": "completed",
        "content_type": "video/mp4",
    }
    assert by_id["plain-bash"]["details"] == {}


def test_phone_wake_notice_keeps_identity_and_shows_the_skip_note_then_the_message() -> None:
    """Review round 1, D1: a note placed before the envelope made the phone's 400-char
    notice start with 181 chars of model-facing markup and truncate the user's words.
    The REAL delivered text (envelope first) must fold to identity + note + message."""
    from local_operator.harness.types import CustomMessage
    from local_operator.harness.wake import (
        WAKE_PROMPT_MESSAGE_TYPE,
        DueWake,
        WakeSchedule,
        format_wake_delivery_text,
        render_wake_skip_text,
        wake_skip_paragraph,
    )

    schedule = WakeSchedule(
        id="w1", message="check the deploy", next_due_at=1, every_ms=86_400_000, created_at=1
    )
    text = render_wake_skip_text(
        format_wake_delivery_text(DueWake(schedule=schedule, occurrence=1)),
        previous_count=0,
        total_count=2,
    )
    history: list[Any] = [
        CustomMessage(
            custom_type=WAKE_PROMPT_MESSAGE_TYPE,
            details={"text": text, "wake_id": "w1", "occurrence": 1, "skipped_occurrences": 2},
        )
    ]
    (row,) = fold_messages_to_entries(history)
    assert row.kind == "notice"
    assert row.text == f"w1 (1, every 1d) — {wake_skip_paragraph(2)} check the deploy"
    assert len(row.text) < 400
    assert "cancel with wake(" not in row.text
    assert "(alarm)" not in row.text
    assert row.details == {"notice_kind": "wake", "wake_headline_chars": len("w1 (1, every 1d)")}
