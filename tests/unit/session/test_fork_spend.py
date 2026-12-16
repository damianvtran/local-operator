"""The prompt prefix is shared. A purchased provider call belongs to one session."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import pytest

from local_operator.fork import fork_session
from local_operator.harness.types import (
    Message,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    TextContent,
    Usage,
)
from local_operator.research_evidence import RECEIPT_TYPE, AuxiliaryUsageReceipt
from local_operator.session.attached import AttachedSession
from local_operator.session.frontend_state import (
    FRONTEND_CHECKPOINT_CUSTOM_TYPE,
    CostKnowledge,
)
from local_operator.session.session import Session
from local_operator.session.side_conversations import SideSnapshot
from local_operator.session.spend import SESSION_SPEND_CUSTOM_TYPE, SessionSpend
from local_operator.session.transcript import (
    CHANNEL_SPEND_CUSTOM_TYPE,
    ENTRY_MESSAGE,
    Transcript,
    TranscriptEntry,
)

from .test_channel_spend_session import search_record
from .test_session import ScriptedStream, echo_tool
from .test_spend_ledger import MODEL, receipt

PARENT = "aaaabbbb0001"


def owner(root: Path, sid: str, *charges: Usage) -> Session:
    stream = ScriptedStream(
        [
            [StreamTextDelta(delta="answer"), StreamEndEvent(stop_reason="stop", usage=charge)]
            for charge in charges
        ]
    )
    return Session(
        model=MODEL,
        stream_fn=stream,
        tools=[],
        transcript=Transcript(root / "sessions" / sid),
        system_blocks_provider=lambda: [],
    )


async def settle(session: Session) -> None:
    # A price correction may schedule persistence; await the actual writers.
    await asyncio.gather(*session._spend_tasks, *session._channel_tasks)
    if session._spend_persist_task is not None:
        await session._spend_persist_task


async def cold(root: Path, sid: str, *, deferred: bool) -> AttachedSession:
    async def never() -> None:
        pytest.fail("a cold read must not start a provider")

    return await AttachedSession.cold(
        sid,
        config_dir=root,
        cwd=str(root),
        takeover_factory=never,
        initial_model=MODEL,
        deferred_history=deferred,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["fork", "cut", "btw"])
async def test_branch_bills_full_new_calls_once_across_resume(tmp_path: Path, kind: str) -> None:
    from local_operator.tui.widgets.session_panel import SessionDiagnostics

    parent = owner(tmp_path, PARENT, receipt("openrouter", "x", 3.0, 4000))
    await parent.prompt("shared question")
    await settle(parent)
    cut = parent.history()[-1].id
    if kind == "cut":
        await parent.transcript.append_message(Message.user("outside cut"))
    parent._frontend_state_store.mutate(active_duration_s=57.5)
    await parent._frontend_state_store.checkpoint(parent.transcript)
    path = parent.transcript.directory / "transcript.jsonl"
    original = path.read_bytes()
    child, _, _ = await parent.transcript.fork_snapshot(
        through_entry_id=cut if kind == "cut" else None,
        side=SideSnapshot(require_approval=False) if kind == "btw" else None,
    )
    for deferred in (True, True, False):
        viewer = await cold(tmp_path, child, deferred=deferred)
        assert viewer.restored_spend() is viewer.restored_usage() is None
        await viewer.hydrate_deferred_history()
        assert viewer.history()[-1].text == "answer"
        assert viewer.restored_spend() is viewer.restored_usage() is None
        assert SessionDiagnostics.capture(viewer).spend_micro is None
        assert viewer.frontend_state.cumulative_parent_cost is None
        assert viewer.frontend_state.active_duration_s == 0
        await viewer.dispose()

    first = receipt("openrouter", "x", 0.125, 5000)
    first.cache_read_tokens = 3000
    first.cache_write_tokens = 700
    branch = owner(tmp_path, child, first)
    # A refresh or ledger rebuild must not be needed to clear the parent's charges.
    frame = branch.frontend_state
    assert frame.session_id == child != PARENT
    assert frame.context_tokens == 4000
    assert frame.last_usage is None
    assert frame.cumulative_parent_cost is None
    assert frame.active_duration_s == 0
    store = branch._frontend_state_store
    store.refresh_restored_usage(branch)
    store.refresh_from_session(branch)
    await branch._rebuild_spend()
    assert (branch.spend.micro, branch.spend.calls) == (0, 0)
    assert branch.restored_usage() is None
    assert store.state.context_tokens == 4000
    assert store.state.active_duration_s == 0
    assert store.state.cumulative_parent_cost is None
    await branch.prompt("new question")
    await settle(branch)
    stream = branch._stream_fn
    assert isinstance(stream, ScriptedStream)
    sent = "\n".join(row.text for row in stream.requests[0].messages)
    assert "shared question" in sent and "answer" in sent and "new question" in sent
    assert "outside cut" not in sent
    assert (branch.spend.micro, branch.spend.calls) == (125_000, 1)
    assert branch.spend.knowledge() is CostKnowledge.EXACT
    assert store.state.last_usage is not None
    assert (
        store.state.last_usage.cache_read_tokens,
        store.state.last_usage.cache_write_tokens,
    ) == (3000, 700)
    duration = store.state.active_duration_s
    await branch.dispose()  # Headless close must not merge the larger parent's totals back.
    resumed = owner(tmp_path, child, receipt("openrouter", "x", 0.01))
    assert (resumed.spend.micro, resumed.spend.calls) == (125_000, 1)
    assert resumed.frontend_state.active_duration_s == duration
    assert resumed.frontend_state.cumulative_parent_cost == 0.125
    await resumed.prompt("another")
    await settle(resumed)
    assert (resumed.spend.micro, resumed.spend.calls) == (135_000, 2)
    await resumed.dispose()
    viewer = await cold(tmp_path, child, deferred=True)
    assert viewer.frontend_state.cumulative_parent_cost == 0.135
    restored = viewer.restored_spend()
    assert restored is not None and restored.calls == 2
    await viewer.dispose()
    nested = owner(tmp_path, fork_session(tmp_path, child))
    assert (nested.spend.micro, nested.spend.calls) == (0, 0)
    assert nested.frontend_state.active_duration_s == 0
    assert nested.frontend_state.cumulative_parent_cost is None
    assert path.read_bytes() == original
    assert (parent.spend.micro, parent.spend.calls) == (3_000_000, 1)
    await nested.dispose()
    await parent.dispose()


@pytest.mark.asyncio
async def test_unmetered_tool_turn_cannot_readopt_an_inherited_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("local_operator.analytics.record_tool_call", lambda *args: None)
    parent = owner(tmp_path, PARENT, receipt("openrouter", "x", 8.75, 4500))
    await parent.prompt("shared")
    await settle(parent)
    child = fork_session(tmp_path, PARENT)
    await parent.dispose()
    executed: list[str] = []
    branch = Session(
        model=MODEL,
        stream_fn=ScriptedStream(
            [
                [
                    StreamToolCallDelta(index=0, id="c1", name="echo", argument_delta="{}"),
                    StreamEndEvent(stop_reason="toolUse"),
                ],
                [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")],
            ]
        ),
        tools=[echo_tool(executed)],
        transcript=Transcript(tmp_path / "sessions" / child),
        system_blocks_provider=lambda: [],
    )
    branch.refresh_frontend_usage()
    await branch.prompt("echo")
    await settle(branch)
    assert executed == ["echo"]
    assert branch.restored_usage() is branch.frontend_state.last_usage is None
    assert (branch.spend.micro, branch.spend.calls) == (0, 0)
    await branch.dispose()
    resumed = owner(tmp_path, child, receipt("openrouter", "x", 0.003))
    await resumed.prompt("first metered request")
    await settle(resumed)
    await resumed.dispose()
    reopened = owner(tmp_path, child)
    assert (reopened.spend.micro, reopened.spend.calls) == (3000, 1)
    await reopened.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", [False, True])
async def test_inherited_channel_marker_prevents_duplicate_search(
    tmp_path: Path, legacy: bool
) -> None:
    from local_operator.resume import ORIGIN_FORK, mark_session_origin

    parent = owner(tmp_path, PARENT, receipt("openrouter", "x", 8.75))
    await parent.prompt("shared")
    await settle(parent)
    assert parent.transcript.channel_spend_tracked()
    child = fork_session(tmp_path, PARENT)
    await parent.dispose()
    directory = tmp_path / "sessions" / child
    # Pre-upgrade forks reused the copied marker. A native record and the
    # web_search result are two views of ONE purchase, with unrelated IDs.
    if legacy:
        mark_session_origin(directory, ORIGIN_FORK, parent=PARENT, forked_at=time.time())
    journal = Transcript(directory)
    await journal.append_message(Message.assistant("local", usage=receipt("openrouter", "x", 0.05)))
    await journal.append_message(
        Message(
            role="tool",
            tool_call_id="c1",
            tool_name="web_search",
            provider_payload={"details": {"provider": "tavily", "search_cost": {"usd": 0.01}}},
        )
    )
    await journal.append_custom(
        CHANNEL_SPEND_CUSTOM_TYPE,
        search_record("search:one", session_id=child, amount_micro=10_000).to_details(),
    )
    journal.close()
    for _ in range(2):
        resumed = owner(tmp_path, child)
        assert resumed.channels.total_known_micro() == 10_000
        resumed.refresh_frontend_usage()
        await settle(resumed)
        assert resumed.channels.total_known_micro() == 10_000
        channels = resumed.frontend_state.spend_channels
        assert channels is not None and channels.total_micro == 60_000
        await resumed.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("side", [False, True])
async def test_branch_owns_receipts_by_writer_not_clock(tmp_path: Path, side: bool) -> None:
    parent = Transcript(tmp_path / "sessions" / PARENT)
    old = Message.assistant("imported", usage=receipt(MODEL.provider, MODEL.model_id, 8.75, 4500))
    await parent.append_imported(
        [TranscriptEntry(old.id, time.time() + 3600, ENTRY_MESSAGE)], messages={old.id: old}
    )
    child, _, _ = await parent.fork_snapshot(
        side=SideSnapshot(require_approval=False) if side else None,
    )
    parent.close()
    for deferred in (True, True, False):
        viewer = await cold(tmp_path, child, deferred=deferred)
        assert viewer.frontend_state.context_tokens == 4500
        assert viewer.restored_usage() is viewer.frontend_state.cumulative_parent_cost is None
        await viewer.dispose()
    branch = owner(tmp_path, child)
    await branch._rebuild_spend()
    assert (branch.spend.micro, branch.spend.calls) == (0, 0)
    assert branch.restored_usage() is None
    # The reverse skew is just as important: a local receipt dated before
    # the cut is still ours, including after it becomes a prefix skeleton.
    local = Message.assistant("local", usage=receipt(MODEL.provider, MODEL.model_id, 0.003, 5300))
    await branch.transcript.append_imported(
        [TranscriptEntry(local.id, 1.0, ENTRY_MESSAGE)], messages={local.id: local}
    )
    await branch.dispose()
    # Older builds reject unknown Message fields. The writer must stay in
    # the envelope, and only the child may carry this branch's stamp.
    path = tmp_path / "sessions" / child / "transcript.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert next(row for row in rows if row["id"] == old.id).get("spend_session_id") is None
    written = next(row for row in rows if row["id"] == local.id)
    assert written["spend_session_id"] == child and "spend_session_id" not in written["payload"]
    for deferred in (True, True, False):
        viewer = await cold(tmp_path, child, deferred=deferred)
        assert viewer.frontend_state.cumulative_parent_cost == 0.003
        await viewer.dispose()
    journal = Transcript(tmp_path / "sessions" / child)
    kept = await journal.append_message(Message.user("kept"))
    await journal.append_compaction("summary", kept.id, 10)
    journal.close()
    resumed = owner(tmp_path, child, receipt("openrouter", "x", 0.005))
    await resumed.prompt("new")
    await settle(resumed)
    await resumed.dispose()
    reopened = owner(tmp_path, child)
    assert (reopened.spend.micro, reopened.spend.calls) == (8000, 2)
    await reopened.dispose()


@pytest.mark.asyncio
async def test_rewriting_tool_results_preserves_the_original_owner(tmp_path: Path) -> None:
    def result(name: str, text: str) -> Message:
        return Message(
            role="tool",
            tool_call_id=name,
            tool_name="web_search",
            content=[TextContent(text=text)],
            provider_payload={"details": {"provider": name, "search_cost": {"usd": 0.01}}},
        )

    parent = Transcript(tmp_path / "sessions" / PARENT)
    old = await parent.append_message(result("old", "large" * 1000))
    parent.close()
    child = fork_session(tmp_path, PARENT)
    directory = tmp_path / "sessions" / child
    journal = Transcript(directory)
    new = await journal.append_message(result("new", "large" * 1000))
    for entry, name in ((old, "old"), (new, "new")):
        await journal.append_prune(entry.id, "folded", replacement=result(name, "folded"))
    assert await journal.compact_file(min_reclaim_bytes=0) > 0
    journal.close()
    reopened = Transcript(directory)
    assert [row["provider"] for row in reopened.search_spend_rows()] == ["new"]
    reopened.close()


@pytest.mark.asyncio
async def test_no_checkpoint_keeps_occupancy_but_cannot_seed_a_charge(tmp_path: Path) -> None:
    journal = Transcript(tmp_path / "sessions" / PARENT)
    await journal.append_message(Message.user("shared"))
    await journal.append_message(
        Message.assistant("hi", usage=receipt(MODEL.provider, MODEL.model_id, 2.0, 8100))
    )
    journal.close()
    child = fork_session(tmp_path, PARENT)
    branch = owner(tmp_path, child)
    assert branch.frontend_state.context_tokens == 8100
    assert branch.frontend_state.last_usage is None
    assert branch.restored_usage() is None
    assert branch.spend.micro == 0
    # Exercise a cold metadata miss as well as an on-disk hit and eager replay.
    for deferred in (True, True, False):
        viewer = await cold(tmp_path, child, deferred=deferred)
        assert viewer.frontend_state.context_tokens == 8100
        assert viewer.frontend_state.last_usage is None
        assert viewer.frontend_state.cumulative_parent_cost is None
        await viewer.dispose()
    await branch.transcript.append_message(
        Message.assistant("local", usage=receipt(MODEL.provider, MODEL.model_id, 0.3, 9200))
    )
    await branch.dispose()
    viewer = await cold(tmp_path, child, deferred=True)
    assert viewer.frontend_state.context_tokens == 9200
    assert viewer.frontend_state.cumulative_parent_cost == 0.3
    assert viewer.frontend_state.cost_knowledge is CostKnowledge.FLOOR
    await viewer.dispose()


async def append_extras(journal: Transcript, name: str, amount: float) -> None:
    await journal.append_message(
        Message(
            role="tool",
            tool_call_id=name,
            tool_name="web_search",
            provider_payload={"details": {"provider": name, "search_cost": {"usd": amount}}},
        )
    )
    await journal.append_custom(
        RECEIPT_TYPE,
        AuxiliaryUsageReceipt(
            request_id=name,
            tool_call_id=name,
            purpose="research",
            usage=receipt("openrouter", "x", amount),
            outcome="ok",
        ).model_dump(mode="json"),
    )


@pytest.mark.asyncio
async def test_legacy_fork_rebuild_uses_only_local_receipts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.sdk import auxiliary_usage

    monkeypatch.setattr("local_operator.analytics.enqueue_channel_record", lambda record: None)
    parent = owner(tmp_path, PARENT)
    await parent.transcript.append_message(Message.user("shared"))
    await parent.transcript.append_message(
        Message.assistant("shared", usage=receipt("openrouter", "x", 7.0))
    )
    await append_extras(parent.transcript, "old", 0.1)
    parent.record_channel_spend(search_record("parent"))
    await settle(parent)
    child = fork_session(tmp_path, PARENT)
    branch = owner(tmp_path, child)
    assert not branch.channels_started and branch.channels_tracked
    assert not branch.restored_search_spend() and not branch.channels.total_known_micro()
    assert not await auxiliary_usage(branch)
    assert (branch.spend.micro, branch.spend.calls) == (0, 0)
    kept = await branch.transcript.append_message(
        Message.assistant("mine", usage=receipt("openrouter", "x", 0.2))
    )
    await branch.transcript.append_compaction("summary", kept.id, 0)
    await append_extras(branch.transcript, "new", 0.03)
    branch.record_channel_spend(search_record("child", amount_micro=500))
    await settle(branch)
    # An older build wrote this AFTER the fork, but had already counted the
    # parent. No amount of timestamp filtering on aggregate rows can fix it.
    await branch.transcript.append_custom(
        SESSION_SPEND_CUSTOM_TYPE,
        SessionSpend(micro=7_330_000, calls=4, priced_calls=4).to_details(),
    )
    await branch.transcript.append_custom(
        FRONTEND_CHECKPOINT_CUSTOM_TYPE,
        {"state": {"session_id": child, "epoch": "old", "cumulative_parent_cost": 7.33}},
    )
    await branch.dispose()
    resumed = owner(tmp_path, child)
    assert resumed.frontend_state.cumulative_parent_cost is None
    assert [r["provider"] for r in resumed.restored_search_spend()] == ["new"]
    assert [r["provider"] for r in resumed.transcript.channel_backfill_rows()] == ["new"]
    assert [r.request_id for r in await auxiliary_usage(resumed)] == ["new"]
    assert resumed.channels.total_known_micro() == 500
    await resumed._rebuild_spend()
    assert (resumed.spend.micro, resumed.spend.calls) == (230_000, 2)
    assert resumed.frontend_state.cumulative_parent_cost == 0.23
    await resumed.dispose()
    reopened = owner(tmp_path, child)
    assert (reopened.spend.micro, reopened.spend.calls) == (230_000, 2)
    assert reopened.frontend_state.cumulative_parent_cost == 0.23
    await reopened.dispose()
    await parent.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", [True, 10**400, float("inf"), -1])
async def test_invalid_legacy_cut_cannot_break_owner_or_viewer(
    tmp_path: Path, invalid: object
) -> None:
    from local_operator.resume import ORIGIN_FORK, mark_session_origin

    directory = tmp_path / "sessions" / PARENT
    journal = Transcript(directory)
    await journal.append_message(Message.assistant("old", usage=receipt("openrouter", "x", 1.5)))
    await journal.append_custom(
        SESSION_SPEND_CUSTOM_TYPE,
        SessionSpend(micro=1_500_000, calls=1, priced_calls=1).to_details(),
    )
    journal.close()
    mark_session_origin(directory, ORIGIN_FORK, parent="other-node", forked_at=invalid)
    reopened = owner(tmp_path, PARENT)
    assert reopened.transcript.spend_boundary is None
    assert reopened.spend.micro == 1_500_000
    viewer = await cold(tmp_path, PARENT, deferred=True)
    await viewer.hydrate_deferred_history()
    restored = viewer.restored_spend()
    assert restored is not None and restored.micro == 1_500_000
    await viewer.dispose()
    await reopened.dispose()


@pytest.mark.asyncio
async def test_move_without_a_real_fork_cut_keeps_ledger(tmp_path: Path) -> None:
    from local_operator.resume import ORIGIN_FORK, mark_session_origin

    directory = tmp_path / "sessions" / PARENT
    transcript = Transcript(directory)
    await transcript.append_message(Message.assistant("hi", usage=receipt("openrouter", "x", 1.0)))
    await transcript.append_custom(
        SESSION_SPEND_CUSTOM_TYPE,
        SessionSpend(micro=2_000_000, calls=2, priced_calls=2).to_details(),
    )
    transcript.close()
    mark_session_origin(directory, ORIGIN_FORK, parent="other-node")
    moved = owner(tmp_path, PARENT)
    assert (moved.spend.micro, moved.spend.calls) == (2_000_000, 2)
    assert moved.restored_usage() is not None
    await moved.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("adopt", [False, True])
async def test_first_live_turn_cannot_overtake_legacy_branch_recovery(
    tmp_path: Path, adopt: bool
) -> None:
    from local_operator.tui.app import _read_stored_frontend_state

    parent = Transcript(tmp_path / "sessions" / PARENT)
    await parent.append_message(Message.assistant("old", usage=receipt("openrouter", "x", 5.0)))
    parent.close()
    child = fork_session(tmp_path, PARENT)
    journal = Transcript(tmp_path / "sessions" / child)
    for value in (0.2, 0.03):
        await journal.append_message(
            Message.assistant("local", usage=receipt("openrouter", "x", value))
        )
    await journal.append_custom(
        FRONTEND_CHECKPOINT_CUSTOM_TYPE,
        {"state": {"session_id": child, "epoch": "old", "cumulative_parent_cost": 5.23}},
    )
    journal.close()
    preview = _read_stored_frontend_state(journal.directory, child)
    branch = owner(tmp_path, child, receipt("openrouter", "x", 0.01))
    # Headless hosts have no adoption seam. Interactive ones may already have
    # scheduled the same rebuild; there must not be a second scan or charge.
    if adopt:
        branch.refresh_frontend_usage()
    await branch.prompt("new")
    await settle(branch)
    await branch.dispose()
    assert (branch.spend.micro, branch.spend.calls) == (240_000, 3)
    assert preview is not None and preview.cumulative_parent_cost is None
    preview = _read_stored_frontend_state(journal.directory, child)
    assert preview is not None and preview.cumulative_parent_cost == 0.24
