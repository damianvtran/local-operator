"""Channel spend at the session seam: ingest, journal, marker, backfill, publish.

These are the design §7 claims that only an assembled ``Session`` can answer:
the transcript round-trip, the idempotent backfill (run twice, assert
identical), the one-time start marker, and the published ``spend_channels``
object reaching the frontend state.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from local_operator.harness.types import Message, ModelSpec, Usage
from local_operator.session.channel_spend import (
    CHANNEL_SPEND_CUSTOM_TYPE,
    PENDING_OWNER_APPEND,
    PENDING_OWNER_APPEND_REASON,
    ChannelSpendRecord,
    write_pending_record,
)
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript

MODEL = ModelSpec(
    provider="deepseek",
    model_id="deepseek-chat",
    display_name="DeepSeek Chat",
    context_window=64_000,
)


async def _no_stream(*_args: Any, **_kwargs: Any) -> AsyncIterator[Any]:
    """A stream_fn-shaped async generator that must never be pulled."""
    raise AssertionError("no stream expected")
    yield  # pragma: no cover — unreachable; makes this an async generator


def published(store: Any) -> Any:
    """The store's published channel object, asserted present (test shorthand)."""
    payload = store.state.spend_channels
    assert payload is not None, "this host must publish the object"
    return payload


def make_session(root: Path, **kwargs: Any) -> Session:
    """A real Session over ``root/<session_name>``.

    ``session_name`` is a parameter because a session's id IS its transcript
    directory's name: two sessions built as ``<a>/sess`` and ``<b>/sess`` would
    share the id "sess", which the child-relay guard (correctly) reads as a
    self-relay.
    """
    root.mkdir(parents=True, exist_ok=True)
    name = str(kwargs.pop("session_name", "sess"))
    return Session(
        model=kwargs.pop("model", MODEL),
        stream_fn=_no_stream,
        tools=[],
        transcript=Transcript(root / name),
        system_blocks_provider=lambda: [],
        **kwargs,
    )


async def _settle(session: Session) -> None:
    """Wait for the session's channel appends to finish (bounded, structural)."""
    for _ in range(400):
        if not session._channel_tasks:
            return
        await asyncio.sleep(0.005)
    raise AssertionError("channel appends never settled")


def search_record(record_id: str = "search:one", **kwargs: Any) -> ChannelSpendRecord:
    return ChannelSpendRecord(
        record_id=record_id,
        channel=kwargs.pop("channel", "search"),
        provider=kwargs.pop("provider", "tavily"),
        units=kwargs.pop("units", 1),
        unit=kwargs.pop("unit", "searches"),
        amount_micro=kwargs.pop("amount_micro", 8000),
        billing_basis=kwargs.pop("billing_basis", "estimated"),
        cost_source=kwargs.pop("cost_source", "catalogue"),
        price_version=kwargs.pop("price_version", "client-search-table-2026-09"),
        **kwargs,
    )


def test_record_folds_journals_marker_and_publishes(tmp_path: Path) -> None:
    """One ingest: fold, journal row + start marker, published object."""

    async def main() -> None:
        session = make_session(tmp_path)
        session.record_channel_spend(search_record())
        await _settle(session)

        transcript = session._transcript
        rows = transcript.channel_spend_rows()
        assert [row["record_id"] for row in rows] == ["search:one"]
        assert rows[0]["session_id"] == session.session_id, "the SESSION stamps identity"
        assert transcript.channel_spend_tracked() is True, "the marker was written first"
        assert session.channels.total_known_micro() == 8000

        channels_obj = published(session._frontend_state_store)
        assert channels_obj.total_micro == 8000
        assert channels_obj.tracked is True
        assert channels_obj.knowledge == "exact"

    asyncio.run(main())


def test_a_replayed_record_changes_nothing(tmp_path: Path) -> None:
    """Idempotence: the same record twice is one row, one total."""

    async def main() -> None:
        session = make_session(tmp_path)
        for _ in range(3):
            session.record_channel_spend(search_record())
        await _settle(session)
        assert len(session._transcript.channel_spend_rows()) == 1
        assert session.channels.total_known_micro() == 8000
        # ... and no second marker, either.
        markers = [
            entry
            for entry in session._transcript.entries()
            if entry.payload.get("custom_type") == CHANNEL_SPEND_CUSTOM_TYPE
            and isinstance(entry.payload.get("details"), dict)
            and entry.payload["details"].get("kind") == "start"
        ]
        assert len(markers) == 1

    asyncio.run(main())


def test_a_rev_upgrade_wins_the_fold_and_appends_a_second_row(tmp_path: Path) -> None:
    async def main() -> None:
        session = make_session(tmp_path)
        session.record_channel_spend(
            search_record(record_id="image:x", channel="image", unit="images")
        )
        session.record_channel_spend(
            search_record(
                record_id="image:x",
                channel="image",
                unit="images",
                amount_micro=53000,
                billing_basis="billed",
                rev=1,
            )
        )
        await _settle(session)
        held = session.channels.get("image:x")
        assert held is not None and held.amount_micro == 53000
        assert len(session._transcript.channel_spend_rows()) == 2, "each revision is its own row"

    asyncio.run(main())


def test_resume_folds_the_journal_and_keeps_tracked(tmp_path: Path) -> None:
    async def main() -> None:
        first = make_session(tmp_path)
        first.record_channel_spend(search_record())
        await _settle(first)

        resumed = make_session(tmp_path)
        assert resumed.channels.total_known_micro() == 8000
        assert resumed.channels_started is True

    asyncio.run(main())


def test_backfill_recovers_legacy_rows_without_a_marker_and_is_idempotent(
    tmp_path: Path,
) -> None:
    """Run it twice: identical fold, identical journal — the §7 claim."""
    directory = tmp_path / "sess"
    transcript = Transcript(directory)

    async def seed() -> None:
        await transcript.append_message(
            Message(
                role="tool",
                tool_call_id="c1",
                tool_name="web_search",
                provider_payload={
                    "details": {
                        "provider": "tavily",
                        "search_cost": {"usd": 0.008, "basis": "published per-search rate"},
                    }
                },
            )
        )
        await transcript.append_message(
            Message(
                role="tool",
                tool_call_id="c2",
                tool_name="generate_image",
                provider_payload={
                    "details": {
                        "provider": "radient",
                        "model": "gpt-image-2",
                        "generation_id": "req_7f3a",
                        "cost_usd": 0.053,
                    }
                },
            )
        )

    asyncio.run(seed())

    async def main() -> None:
        session = make_session(tmp_path)
        assert session.channels_started is False, "a legacy journal has no marker"
        session.rebuild_channels_if_needed()
        await _settle(session)
        entry_ids = [entry.id for entry in session._transcript.entries() if entry.type == "message"]
        ids = sorted(session.channels._records)
        # One legacy search row (keyed by its tool entry) and one image row
        # (keyed by the provider's generation id, which is the stable identity).
        assert ids == sorted(["image:req_7f3a", f"legacy:{entry_ids[0]}"]), ids
        assert session.channels.total_known_micro() == 8_000 + 53_000
        rows_after_first = len(session._transcript.channel_spend_rows())

        # Second run: the gate has fired once per process, so a second process
        # (which is what the design's "run twice" means) must also change
        # nothing. Simulate it by re-running the worker directly.
        await session._rebuild_channels()
        await _settle(session)
        assert sorted(session.channels._records) == ids
        assert len(session._transcript.channel_spend_rows()) == rows_after_first
        assert session.channels_started is False, "backfill never claims tracking"
        channels_obj = published(session._frontend_state_store)
        assert channels_obj.tracked is False
        assert (
            channels_obj.knowledge == "partial"
        ), "recovered history is partial: rows exist without the tracking marker"

    asyncio.run(main())


def test_ingest_reaches_analytics_through_the_recorder(tmp_path: Path) -> None:
    """The whole chain in one test: fold -> queue -> writer thread -> SQLite."""
    import sqlite3

    from local_operator.analytics import recorder as recorder_module
    from local_operator.analytics.store import AnalyticsStore

    async def main() -> None:
        db = tmp_path / "analytics.db"
        recorder = recorder_module.reset_recorder_for_test(AnalyticsStore(db_path=db))
        try:
            session = make_session(tmp_path)
            session.record_channel_spend(search_record())
            await _settle(session)
            recorder.flush_for_test()
            conn = sqlite3.connect(db)
            rows = conn.execute(
                "SELECT record_id, channel, amount_micro, session_id, billing_basis "
                "FROM channel_calls"
            ).fetchall()
            assert len(rows) == 1, rows
            record_id, channel, amount, session_id, basis = rows[0]
            assert record_id == "search:one"
            assert channel == "search" and amount == 8000
            assert session_id == session.session_id
            assert basis == "estimated"
        finally:
            recorder_module.reset_recorder_for_test()

    asyncio.run(main())


def test_cost_channels_capability_key_is_advertised() -> None:
    """The UI's gate: an old backend has no key, this one advertises 1."""
    from local_operator.server.features import feature_flags

    assert feature_flags()["cost_channels"] == 1


# -- round-1 remediation: origin semantics, publishing, relay -----------------


def test_fresh_session_is_tracked_from_creation(tmp_path: Path) -> None:
    """M2: a NEW session on this build is tracked before any channel event.

    The old marker-on-first-record rule left every fresh conversation reading
    "channels not tracked" until its first search or image — a false alarm on
    the exact sessions that have nothing to declare.
    """

    async def main() -> None:
        session = make_session(tmp_path)
        assert session._channels_origin == "fresh"
        assert session.channels_tracked is True
        assert published(session._frontend_state_store).tracked is True

    asyncio.run(main())


def test_fresh_session_writes_its_marker_with_the_first_message(tmp_path: Path) -> None:
    """M-1: the marker rides the first REAL append, never adopt or construction.

    The adopt-seam version materialised a ``defer_materialise`` transcript — an
    immediate quit left ``transcript.jsonl`` behind, reddening tui-e2e
    ``test_a_cold_routed_team_command_is_not_retired_by_an_immediate_quit`` —
    so the marker is lazy now: a fresh, never-appended session stays empty on
    disk, and one whose first durable non-bookkeeping append is a message gets
    its marker in the same breath (a resumed chat-only session must still read
    "tracked", which is the state review round 1's M2 asked for).
    """

    async def main() -> None:
        session = make_session(tmp_path)
        session.rebuild_channels_if_needed()
        await _settle(session)
        assert session.channels_started is False, "adopt must not write the marker"
        assert session._transcript.channel_spend_tracked() is False
        await session._persist_new_messages([Message.user("hi")])
        await _settle(session)
        assert session.channels_started is True
        assert session._transcript.channel_spend_tracked() is True
        session.rebuild_channels_if_needed()
        await _settle(session)
        markers = [
            entry
            for entry in session._transcript.entries()
            if entry.payload.get("custom_type") == CHANNEL_SPEND_CUSTOM_TYPE
            and isinstance(entry.payload.get("details"), dict)
            and entry.payload["details"].get("kind") == "start"
        ]
        assert len(markers) == 1, "the marker is one-time"

    asyncio.run(main())


def test_identity_and_bookkeeping_rows_do_not_make_a_session_legacy(tmp_path: Path) -> None:
    """M-5: Aida's bootstrapped first session is FRESH, not legacy forever.

    ``aida/bootstrap._create_session_dir`` writes ``conversation_name`` and
    ``aida_session`` rows before the ``Session`` exists, and a resumed session
    of ANY kind carries spend records and checkpoints. The first classification
    rule (\"no entries at all\") read every one of those as pre-feature
    history; records ABOUT the session are not work in it.
    """
    directory = tmp_path / "sess"
    transcript = Transcript(directory)

    async def seed() -> None:
        await transcript.append_custom("conversation_name", {"name": "A new chat"})
        await transcript.append_custom("aida_session", {"v": 1})

    asyncio.run(seed())

    async def main() -> None:
        session = make_session(tmp_path)
        assert session._channels_origin == "fresh"
        assert session.channels_tracked is True

    asyncio.run(main())


def test_grandchild_channel_spend_reaches_the_root_total(tmp_path: Path) -> None:
    """m4: the relay is TRANSITIVE — a leaf's record reaches the root, once.

    Round 2 measured the relay stopping at one hop: a grandchild's record
    reached its parent but never the root (leaf 8000 -> mid children 8000 ->
    root 0). Forwarding is one hop up per absorb, so the chain carries it.
    """

    async def main() -> None:
        root = make_session(tmp_path / "r", session_name="root")
        mid = make_session(
            tmp_path / "m",
            session_name="mid",
            parent_session=root,
            parent_session_id=str(root.session_id),
        )
        leaf = make_session(
            tmp_path / "l",
            session_name="leaf",
            parent_session=mid,
            parent_session_id=str(mid.session_id),
        )
        leaf.record_channel_spend(search_record(record_id="search:leaf"))
        await _settle(leaf)
        await _settle(mid)
        await _settle(root)

        assert published(mid._frontend_state_store).children.total_micro == 8000
        assert (
            published(root._frontend_state_store).children.total_micro == 8000
        ), "the root must see the leaf's record, not only the middle hop"
        # Idempotent: a replayed absorb changes nothing anywhere.
        mid._absorb_child_channel_spend(leaf.channels.rows()[0])
        assert published(root._frontend_state_store).children.total_micro == 8000

    asyncio.run(main())


def test_a_resumed_parent_degrades_its_children_block_with_a_reason(tmp_path: Path) -> None:
    """m4/Q9: children from an earlier process are not re-readable — say so.

    The relay is live-only, so a parent reopened over a checkpoint that carries
    child rows can no longer account for those children's channel spend (QA
    round 2, Q9: total dropped 71000 -> 18000 while ``knowledge`` stayed
    ``exact``). The block now degrades to ``partial`` with a wire-visible
    reason; the full journal re-scan is deferred in the PR thread.
    """
    from local_operator.session.frontend_state import FRONTEND_CHECKPOINT_CUSTOM_TYPE

    directory = tmp_path / "sess"
    transcript = Transcript(directory)

    async def seed() -> None:
        await transcript.append_custom(
            FRONTEND_CHECKPOINT_CUSTOM_TYPE,
            {"checkpoint_id": "c1", "state": {"jobs": [{"id": "job-1"}]}},
        )

    asyncio.run(seed())

    async def main() -> None:
        session = make_session(tmp_path)
        assert session._child_channels_predate_process is True
        session.refresh_frontend_usage()
        obj = published(session._frontend_state_store)
        assert obj.children.knowledge == "partial"
        assert "earlier processes" in (obj.children.reason or "")
        # ... and a session with NO child rows keeps its exact block.
        other = make_session(tmp_path / "clean", session_name="clean2")
        assert other._child_channels_predate_process is False

    asyncio.run(main())


def test_legacy_journal_stays_untracked_after_a_live_record(tmp_path: Path) -> None:
    """M2: recording does not forgive history — tracked stays false, partial stays.

    The old live-record path wrote the marker on ANY unmarked journal, so one
    new search flipped a backfilled legacy session to ``tracked/exact`` and
    silently forgave the image row whose cost was never recorded.
    """
    directory = tmp_path / "sess"
    transcript = Transcript(directory)

    async def seed() -> None:
        await transcript.append_message(
            Message(
                role="tool",
                tool_call_id="c1",
                tool_name="generate_image",
                provider_payload={
                    "details": {
                        "provider": "radient",
                        "model": "gpt-image-2",
                        "generation_id": "req_legacy",
                        "cost_usd": 0.053,
                    }
                },
            )
        )

    asyncio.run(seed())

    async def main() -> None:
        session = make_session(tmp_path)
        assert session._channels_origin == "legacy"
        assert session.channels_tracked is False
        session.rebuild_channels_if_needed()
        await _settle(session)
        session.record_channel_spend(search_record(record_id="search:live"))
        await _settle(session)
        assert session.channels_tracked is False, "a live record must not flip legacy history"
        channels_obj = published(session._frontend_state_store)
        assert channels_obj.tracked is False
        assert channels_obj.knowledge == "partial"
        assert (
            session._transcript.channel_spend_tracked() is False
        ), "no marker may claim history this build never watched"

    asyncio.run(main())


def test_spend_writers_republish_the_channel_object(tmp_path: Path) -> None:
    """M1's probe, at the session seam: the published total follows the writers.

    The band reads ONLY the published object, so a writer that moves inference
    money without republishing leaves the band behind by exactly that delta —
    round 1 measured the re-price and the aside accrual doing exactly that
    (``cumulative_parent_cost=3.0`` beside ``spend_channels.total_micro=8000``).
    """

    async def main() -> None:
        session = make_session(tmp_path)
        store = session._frontend_state_store
        session.record_channel_spend(search_record())
        await _settle(session)
        assert published(store).total_micro == 8000

        # The aside/detached-call writer: a provider call accrued outside the
        # agent event stream.
        usage = Usage(
            provider="deepseek",
            model_id="deepseek-chat",
            input_tokens=100,
            output_tokens=20,
            context_tokens=100,
            usd_cost=2.5,
        )
        store.accrue_usage(session, usage)
        # ``cumulative_parent_cost`` stays inference-only by contract; the
        # PUBLISHED total is the one that must include both halves.
        assert store.state.cumulative_parent_cost == 2.5
        assert (
            published(store).total_micro == 2_508_000
        ), "the published object must follow the accrual"

        # The re-price writer, through the adopt seam's early arm (a session
        # with no restored usage still republishes the fold's object).
        session.spend.accrue(500_000, {"provider": "deepseek", "model_id": "deepseek-chat"})
        store.refresh_restored_usage(session)
        assert (
            published(store).total_micro == 3_008_000
        ), "the published object must follow the re-price"

    asyncio.run(main())


def test_child_channel_spend_reaches_the_parent_total_once(tmp_path: Path) -> None:
    """Q2/Q3: a live child's record lands in the parent's children block, once."""

    async def main() -> None:
        parent = make_session(tmp_path / "p")
        child = make_session(
            tmp_path / "c",
            session_name="child",
            parent_session=parent,
            parent_session_id=str(parent.session_id),
        )
        child.record_channel_spend(search_record(record_id="search:kid"))
        await _settle(child)
        await _settle(parent)

        assert child.channels.total_known_micro() == 8000
        rows = child._transcript.channel_spend_rows()
        assert rows[0]["parent_session_id"] == str(
            parent.session_id
        ), "the child's own journal carries the parent link"

        state = parent._frontend_state_store.state
        assert state.spend_channels is not None
        assert published(parent._frontend_state_store).children.total_micro == 8000
        assert published(parent._frontend_state_store).total_micro == 8000
        assert [
            row.channel for row in published(parent._frontend_state_store).rows
        ] == [], "a child's record is not the parent's own row"

        # The breakdown places the relayed money exactly once, on BOTH
        # partitions (design §4.5): this parent has no inference and no own
        # records, so by_agent is the subagents entry alone and by_source's
        # search entry carries the relayed record — each summing to the same
        # total, never to each other's.
        breakdown = published(parent._frontend_state_store).breakdown
        assert breakdown is not None
        agents = {entry.id: entry for entry in breakdown.by_agent}
        assert set(agents) == {"subagents"}, "no own spend: the child is the whole story"
        assert agents["subagents"].amount_micro == 8000
        assert agents["subagents"].knowledge == "exact"
        sources = {entry.id: entry for entry in breakdown.by_source}
        assert set(sources) == {"search"}
        assert sources["search"].amount_micro == 8000
        total = published(parent._frontend_state_store).total_micro
        assert sum(entry.amount_micro or 0 for entry in breakdown.by_agent) == total
        assert sum(entry.amount_micro or 0 for entry in breakdown.by_source) == total
        vocabulary = published(parent._frontend_state_store).vocabulary
        assert vocabulary is not None
        assert set(vocabulary.channels) == {"search"}, "ids cover rows and breakdown"
        assert set(vocabulary.bases) == {"estimated"}

        # Replaying the same child record changes nothing (record_id dedup).
        parent._absorb_child_channel_spend(child.channels.rows()[0])
        assert published(parent._frontend_state_store).children.total_micro == 8000
        assert published(parent._frontend_state_store).breakdown is not None
        assert (
            sum(
                entry.amount_micro or 0
                for entry in published(parent._frontend_state_store).breakdown.by_agent
            )
            == 8000
        ), "a replayed relay must not double the breakdown either"

    asyncio.run(main())


def test_headless_checkpoint_restore_publishes_the_fold(tmp_path: Path) -> None:
    """Q1: a headless resume rebuilds ``spend_channels`` from the fold.

    The checkpoint is written at turn end; a settle landing after it is in the
    journal and the fold but not in the checkpointed object, and publishing the
    stale copy made a daemon-shaped resume disagree with the live owner.
    """
    from local_operator.session.frontend_state import FrontendStateStore

    async def main() -> None:
        session = make_session(tmp_path)
        session.record_channel_spend(search_record())
        await _settle(session)
        session.accrue_spend(10_000, {"provider": "openrouter", "model_id": "x"})
        session.refresh_frontend_usage()
        store = session._frontend_state_store
        await store.checkpoint(session._transcript)
        assert published(store).total_micro == 18_000

        # ... and the settle lands AFTER the checkpoint.
        session.record_channel_spend(
            search_record(record_id="search:one", amount_micro=15_000, rev=1)
        )
        await _settle(session)
        assert published(store).total_micro == 25_000

        resumed = FrontendStateStore.from_checkpoint(session)
        assert (
            published(resumed).total_micro == 25_000
        ), "the restored object must come from the fold, not the checkpoint"

    asyncio.run(main())


def test_backfill_ignores_non_image_rows_that_report_a_cost(tmp_path: Path) -> None:
    """MINOR 2: only a ``generate_image`` row may become an image record."""
    directory = tmp_path / "sess"
    transcript = Transcript(directory)

    async def seed() -> None:
        await transcript.append_message(
            Message(
                role="tool",
                tool_call_id="c9",
                tool_name="classify",
                provider_payload={"details": {"provider": "openrouter", "cost_usd": 0.01}},
            )
        )

    asyncio.run(seed())
    rows = Transcript(directory).channel_backfill_rows()
    assert rows == [], "a non-image tool's per-call cost is not an image record"


def test_pending_voice_records_mark_the_published_object(tmp_path: Path) -> None:
    """The §4.2 fallback at the session seam: mark, do not fold, retire by fold.

    A route-emitted voice record exists in the session's sidecar but not in the
    fold (the daemon could not append it). The published object must carry the
    ``pending_owner_append`` state — and must NOT add the money to the total
    (surfaces never disagree) — while a record the fold actually holds retires
    the marker, because the fold's own ``record_id`` set is the exclusion rule.
    """

    async def scenario() -> None:
        root = tmp_path
        session = make_session(root)
        directory = session.transcript.directory
        directory.mkdir(parents=True, exist_ok=True)
        record = ChannelSpendRecord(
            record_id="tts:route-1",
            channel="tts",
            provider="elevenlabs",
            model="eleven_flash_v2_5",
            units=25,
            unit="chars",
            amount_micro=1000,
            billing_basis="billed",
            cost_source="server_reported",
        )
        assert write_pending_record(directory, record) is True  # what the route does

        session._publish_channel_spend()
        payload = published(session._frontend_state_store)
        assert payload.pending == {
            "voice": PENDING_OWNER_APPEND,
            "calls": 1,
            "reason": PENDING_OWNER_APPEND_REASON,
        }
        assert payload.total_micro == 0, "the pending money is NOT in the total"

        # Once the fold holds the same record id, the marker is excluded —
        # which is what retires it when a future owner-append lands.
        session.record_channel_spend(record)
        await _settle(session)
        after = published(session._frontend_state_store)
        assert after.pending is None
        assert after.total_micro == 1000

    asyncio.run(scenario())


def test_idle_composer_owner_journals_only_its_stt_once(tmp_path: Path, monkeypatch) -> None:
    """No prompt or frontend refresh after a take; the owner must still publish."""
    from types import SimpleNamespace

    from local_operator.session.channel_spend import PENDING_SIDECAR_NAME
    from local_operator.session.runtime import process

    async def scenario() -> None:
        session = make_session(tmp_path)
        directory = session.transcript.directory
        directory.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr("local_operator.analytics.enqueue_channel_record", lambda record: None)
        stop = asyncio.Event()
        arrived = asyncio.Event()
        store = session._frontend_state_store
        watch = session.subscribe_frontend(lambda _: arrived.set())
        monkeypatch.setattr(process, "LIVE_INBOX_POLL_S", 0.01)
        watcher = asyncio.create_task(
            process._watch_live_inbox(SimpleNamespace(_session=session), stop)
        )
        charge = ChannelSpendRecord(
            record_id="stt:voice",
            channel="stt",
            session_id=session.session_id,
            provider="elevenlabs",
            model="scribe_v2",
            units=5,
            unit="seconds",
            amount_micro=306,
            billing_basis="billed",
            funding="usage_based",
            cost_source="server_reported",
        )
        try:
            with (directory / PENDING_SIDECAR_NAME).open("ab") as sidecar:
                sidecar.write(b"broken\n")
            # Older markers cannot be priced. A copied foreign record must
            # not be silently re-stamped by this runtime's journal ingest.
            for channel in ("tts", "stt"):
                legacy = ChannelSpendRecord(record_id=f"{channel}:old", channel=channel)
                assert write_pending_record(directory, legacy)
            foreign = ChannelSpendRecord(record_id="stt:x", session_id="other", channel="stt")
            assert write_pending_record(directory, foreign, handoff=True)
            for _ in range(2):
                assert write_pending_record(directory, charge, handoff=True)
            async with asyncio.timeout(5):
                while published(store).total_micro != 306:
                    await arrived.wait()
                    arrived.clear()
            await _settle(session)
            assert published(store).by_funding == {"usage_based": 306}
            assert published(store).pending["calls"] == 3
            assert len(session.transcript.channel_spend_rows()) == 1
        finally:
            stop.set()
            await watcher
            watch.unsubscribe()
            session.transcript.close()
        resumed = make_session(tmp_path)
        await resumed.ingest_stt_handoffs()
        await _settle(resumed)
        assert resumed.channels.total_known_micro() == 306
        assert len(resumed.transcript.channel_spend_rows()) == 1
        resumed.transcript.close()

    asyncio.run(scenario())


def test_idle_stt_survives_cold_open_without_checkpointing_duplicate_reads(
    tmp_path: Path, monkeypatch
) -> None:
    from tests.unit.session.test_closing_checkpoint import checkpoint_rows
    from tests.unit.session.test_ownerless_read import _cold_viewer

    async def scenario() -> None:
        monkeypatch.setattr("local_operator.analytics.enqueue_channel_record", lambda record: None)
        root = tmp_path / "sessions"
        original = make_session(root)
        directory = original.transcript.directory
        original.record_channel_spend(search_record(amount_micro=948))
        await _settle(original)
        await original._frontend_state_store.checkpoint(original.transcript)
        original.transcript.close()

        # No turn (or UI) in this runtime. A cold desktop open reads the
        # checkpoint, unlike a resumed owner which can fold journal rows.
        idle = make_session(root)
        charge = search_record(
            "stt:idle", channel="stt", session_id=idle.session_id, amount_micro=342
        )
        assert write_pending_record(directory, charge, handoff=True)
        await idle.ingest_stt_handoffs()
        await _settle(idle)
        await idle.dispose()
        viewer = await _cold_viewer(tmp_path, session_id=idle.session_id)
        try:
            channels = viewer.frontend_state.spend_channels
            assert channels is not None and channels.total_micro == 1290
        finally:
            await viewer.dispose()
        assert len(checkpoint_rows(directory)) == 2

        # The sidecar is append-only. Replaying the same bytes isn't work.
        reader = make_session(root)
        await reader.ingest_stt_handoffs()
        await reader.dispose()
        assert len(checkpoint_rows(directory)) == 2

    asyncio.run(scenario())


def test_spend_channels_copy_is_the_wire_shape_bounded_and_fresh(tmp_path: Path) -> None:
    """PR-2: the phone's read — serialised, capped, fresh; None when unpublished.

    The sibling of ``spend_context_copy``: the projection's per-event refresh
    reads the object through this seam rather than ``state`` (which deep-copies
    the whole state) or ``read_field`` (whose allow-list is scalars only). Four
    properties, in the order the failure modes matter: a fresh dict (mutating
    the copy must not touch the store's state), the SAME ``mode="json"``
    serialisation the desktop sync frame ships (one shape for both surfaces),
    the shared row cap (13 named rows group into the cap's ``other`` row — the
    sum survives, the list does not grow), and ``None`` — not ``{}`` — when the
    store publishes nothing, so the projection's field stays off the wire.
    """
    from local_operator.session.frontend_state import (
        SPEND_CHANNEL_ROW_CAP,
        CostKnowledge,
        FrontendSessionState,
        FrontendSpendChannelRow,
        FrontendSpendChannels,
        FrontendStateStore,
    )

    empty = FrontendStateStore(FrontendSessionState(session_id="s1", epoch="test-epoch"))
    assert empty.spend_channels_copy() is None, "absence is None, never an empty object"

    rows = [
        FrontendSpendChannelRow(
            channel="image",
            provider=f"p{index}",
            amount_micro=1_000,
            knowledge=CostKnowledge.EXACT,
            basis=["estimated"],
        )
        for index in range(SPEND_CHANNEL_ROW_CAP + 1)
    ]
    store = FrontendStateStore(
        FrontendSessionState(
            session_id="s1",
            epoch="test-epoch",
            spend_channels=FrontendSpendChannels(
                tracked=True,
                total_micro=13_000,
                knowledge=CostKnowledge.EXACT,
                rows=rows,
            ),
        )
    )

    copy = store.spend_channels_copy()
    assert copy is not None
    assert (copy["version"], copy["tracked"], copy["total_micro"]) == (1, True, 13_000)
    assert len(copy["rows"]) == SPEND_CHANNEL_ROW_CAP + 1, "the cap groups, never drops"
    assert copy["rows"][-1]["channel"] == "other"
    grouped = sum(
        row["amount_micro"] for row in copy["rows"] if isinstance(row.get("amount_micro"), int)
    )
    assert grouped == 13_000, "the grouped remainder keeps the table's money whole"

    copy["total_micro"] = 0
    copy["rows"].clear()
    assert store.state.spend_channels is not None
    assert store.state.spend_channels.total_micro == 13_000, "the copy is the caller's"
    assert len(store.state.spend_channels.rows) == SPEND_CHANNEL_ROW_CAP + 1
