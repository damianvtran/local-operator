"""Receipt membership, cross-process durability and passive-read invariants."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sqlite3
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from local_operator.session.attention import AttentionStore, conversation_identity
from local_operator.session.transcript import Transcript


def _provisional_anchor(token: str) -> str:
    """The provisional shape, spelled out rather than imported from the product.

    DELIBERATE DUPLICATION. Importing `provisional_anchor` here made these tests
    fail against pre-fix code with `ImportError` — which proves only that the
    symbol is new, not that the behaviour changed, and would fail identically
    against a tree where supersession was implemented WRONGLY (QA round 1, Q2).
    Writing the literal makes every assertion below discriminate on behaviour.
    `test_the_provisional_shape_is_what_the_product_actually_writes` pins this
    against the product's own writer so the duplication cannot drift silently.
    """
    return f"completion-{token}"


def test_the_provisional_shape_is_what_the_product_actually_writes() -> None:
    """Anchor the test-local literal to the product, so it cannot rot.

    This is the ONE test allowed to import the helper, and it is a shape
    assertion rather than a behaviour one: if the product ever changes the
    provisional anchor format, this fails loudly instead of letting the
    duplicated literal above quietly stop matching anything.
    """
    from local_operator.session.attention import provisional_anchor

    token = str(uuid.uuid4())
    assert provisional_anchor(token) == _provisional_anchor(token)


def test_delayed_duplicate_and_foreign_acknowledgements(tmp_path: Path) -> None:
    path = tmp_path / "attention.db"
    store = AttentionStore(path)
    a, b = str(uuid.uuid4()), str(uuid.uuid4())
    store.publish("session/a", a, "message-a", "complete")
    store.publish("session/a", b, "message-b", "error")
    # The stale receipt is REFUSED, not answered with a state it cannot change.
    # `unseen` is computed against the NEWEST sequence, so a 200 for `a` here
    # would claim success for a conversation the caller has left unread -- and
    # that is exactly what both shipped clients latched on, forever.
    # The refusal TYPE is read by name rather than imported: the name is what
    # the surfaces key on (`detail.code` / the mobile `code`), and a name check
    # keeps this module importable against a pre-fix tree, so the assertion that
    # fails there is about BEHAVIOUR (no refusal, or a moved receipt) rather
    # than about a symbol having been added.
    with pytest.raises(ValueError) as refused:
        store.acknowledge("session/a", a)
    assert type(refused.value).__name__ == "SupersededCompletionToken", refused.value
    assert store.state("session/a")["revision"] == [2, 0]
    assert store.acknowledge("session/a", b)["unseen"] is False
    revision = store.state("session/a")["revision"]
    # Reordered duplicate delivery of the old receipt still converges: the
    # conversation is already read, so there is nothing left to move and nothing
    # to refuse. This is the case a buffered phone receipt arrives as.
    assert AttentionStore(path).acknowledge("session/a", a)["revision"] == revision
    with pytest.raises(ValueError) as unknown:
        store.acknowledge("session/b", b)
    # A foreign token is a DIFFERENT refusal from a stale one: "this is not mine"
    # and "mine has moved on" send the caller to opposite next steps, so the type
    # has to discriminate even though both are 409 on the wire.
    assert type(unknown.value).__name__ != "SupersededCompletionToken", unknown.value
    with pytest.raises(ValueError):
        store.publish("session/b", b, "message-b", "error")
    assert store.state("session/a")["revision"] == revision


def test_a_superseded_token_is_refused_without_touching_the_receipt(tmp_path: Path) -> None:
    """The operator's shape: an acknowledged EARLIER outcome, then a new result.

    Reproduces `session/8f0f9c54c057` from the live store: the acknowledgement
    that pinned the receipt to the older (error) completion, then the completed
    turn that made the conversation unread again. The refused acknowledgement
    must leave the receipt exactly where it was -- the defect was a 200 that
    moved nothing while the caller believed it had read the result.
    """
    path = tmp_path / "attention.db"
    store = AttentionStore(path)
    error_token, complete_token = str(uuid.uuid4()), str(uuid.uuid4())
    store.publish("session/a", error_token, f"completion-{error_token}", "error")
    assert store.acknowledge("session/a", error_token)["revision"] == [1, 1]
    store.publish("session/a", complete_token, "final-assistant-message", "complete")
    before = store.state("session/a")

    with pytest.raises(ValueError):
        store.acknowledge("session/a", error_token)

    after = store.state("session/a")
    assert after == before, "a refused acknowledgement changed the stored state"
    assert after["unseen"] is True and after["revision"] == [2, 1]
    # And the honest acknowledgement -- the conversation's CURRENT token -- does
    # clear it, which is the whole of the fix: a 2xx means read.
    cleared = store.acknowledge("session/a", complete_token)
    assert cleared["unseen"] is False and cleared["revision"] == [2, 2]


def test_an_absent_store_is_an_unknown_token_not_a_refusal_to_supersede(tmp_path: Path) -> None:
    """No store on disk must not create one, and must not claim supersession.

    An empty or missing database has nothing to supersede, so the caller hears
    the same "unknown completion token" it hears for any other token that cannot
    be looked up. Creating the file here would also make a read-only question
    write storage, which the read paths deliberately never do.
    """
    path = tmp_path / "attention.db"
    store = AttentionStore(path)
    with pytest.raises(ValueError) as unknown:
        store.acknowledge("session/a", str(uuid.uuid4()))
    assert type(unknown.value).__name__ == "ValueError"
    assert not path.exists()


def test_an_acknowledgement_racing_a_newer_publish_never_claims_a_read(tmp_path: Path) -> None:
    """The race the refusal exists for, on the store's own write lock.

    A caller holds the token it rendered; a publish can land between that read
    and the acknowledgement. Either order is correct -- the receipt moves and the
    newer completion stays unseen, or the acknowledgement is refused -- but
    NEVER "accepted while the conversation reads as unread", which is the state
    that made a client certain it had read something it had not.
    """
    path = tmp_path / "attention.db"
    store = AttentionStore(path)
    current, newer = str(uuid.uuid4()), str(uuid.uuid4())
    store.publish("session/a", current, "message-a", "complete")

    def race() -> None:
        for _ in range(40):
            try:
                store.acknowledge("session/a", current)
            except ValueError:
                return

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(race),
            pool.submit(store.publish, "session/a", newer, "message-b", "complete"),
        ]
        for future in futures:
            future.result()

    state = store.state("session/a")
    assert state["completion_token"] == newer, "the newer completion was lost"
    assert state["revision"][0] == 2
    assert state["unseen"] is True, "an acknowledgement of the older token left it read"
    assert store.acknowledge("session/a", newer)["unseen"] is False


def test_concurrent_clients_converge_without_lost_receipts(tmp_path: Path) -> None:
    path = tmp_path / "attention.db"
    store = AttentionStore(path)
    tokens = [str(uuid.uuid4()) for _ in range(20)]
    for token in tokens:
        store.publish("session/a", token, token, "complete")

    def acknowledge(token: str) -> dict[str, Any] | None:
        """One client's attempt with the token it holds, stale or not.

        A refusal is an ANSWER here, not a failure: only the conversation's
        current completion -- or any token once the conversation is read -- can
        be acknowledged, and a client holding an older token is told so instead
        of being handed a state that reads as a successful read.
        """
        try:
            return AttentionStore(path).acknowledge("session/a", token)
        except ValueError as refused:
            assert type(refused).__name__ == "SupersededCompletionToken", refused
            return None

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(acknowledge, reversed(tokens)))
    for token, state in zip(reversed(tokens), results):
        if state is None:
            continue
        if state["unseen"]:
            # Recorded against its own token and nothing further: the receipt
            # moved to exactly the sequence the client named.
            assert state["revision"][1] == tokens.index(token) + 1
        else:
            # Accepted while already read: the only way a state can read as
            # `unseen: false` is for the watermark to cover the CURRENT token.
            assert state["revision"][1] == len(tokens)
    # The CURRENT token's acknowledgement is never refused -- it is either the
    # completion being asked about or the conversation is already read -- so the
    # writers converge on read no matter how they interleaved.
    assert not AttentionStore(path).state("session/a")["unseen"]
    # Replaying the journal after owner restart cannot mint a second completion.
    store.publish("session/a", tokens[-1], tokens[-1], "complete")
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT count(*) FROM completions").fetchone()[0] == 20


def test_reads_do_not_create_or_mutate_storage(tmp_path: Path) -> None:
    path = tmp_path / "attention.db"
    store = AttentionStore(path)
    assert not store.state("session/a")["unseen"]
    assert not path.exists()
    token = str(uuid.uuid4())
    store.publish("session/a", token, "result", "interrupted")
    before = path.stat().st_mtime_ns
    state = store.state("session/a")
    assert state["unseen"]
    assert path.stat().st_mtime_ns == before
    assert path.stat().st_mode & 0o777 == 0o600


@pytest.mark.asyncio
async def test_real_turn_publishes_after_durability_and_survives_resume(tmp_path: Path) -> None:
    from local_operator.harness.types import StreamEndEvent, StreamTextDelta
    from tests.unit.session.test_session import ScriptedStream, make_session

    session = make_session(
        tmp_path,
        ScriptedStream(
            [[StreamTextDelta(delta="Finished result"), StreamEndEvent(stop_reason="stop")]]
        ),
    )
    try:
        await session.prompt("Work")
        state = await session.refresh_attention()
        assert state["unseen"] is True
        assert session._transcript.has_entry(state["anchor_id"])
        await session.acknowledge_attention(state["completion_token"])
        token = state["completion_token"]
    finally:
        await session.dispose()
    resumed = make_session(tmp_path, ScriptedStream([]))
    try:
        state = await resumed.refresh_attention()
        assert state["completion_token"] == token
        assert state["unseen"] is False
    finally:
        await resumed.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["error", "interrupted"])
async def test_empty_failed_turn_has_durable_viewable_outcome(tmp_path: Path, kind: str) -> None:
    from local_operator.harness.types import AgentEndEvent
    from tests.unit.session.test_session import ScriptedStream, make_session

    session = make_session(tmp_path, ScriptedStream([]))
    try:
        session._attention_outcome = AgentEndEvent(
            messages=[],
            error="Fixture failure" if kind == "error" else None,
            aborted=kind == "interrupted",
        )
        await session._publish_attention_outcome()
        state = await session.refresh_attention()
        assert state["kind"] == kind
        assert state["anchor_id"].startswith("completion-")
        assert state["unseen"]
    finally:
        await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("seen", [None, "before", "after"])
async def test_legacy_bootstrap_preserves_determinable_seen_state(
    tmp_path: Path, seen: str | None
) -> None:
    import json

    from local_operator.harness.types import Message, TextContent
    from local_operator.session.attention import bootstrap_transcript
    from local_operator.session.transcript import Transcript

    directory = tmp_path / "sessions" / "legacy"
    transcript = Transcript(directory)
    result = Message(role="assistant", content=[TextContent(text="Historical result")])
    await transcript.append_message(result)
    timestamp = transcript.entries()[-1].ts
    if seen:
        (tmp_path / "mobile-seen.json").write_text(
            json.dumps({"sessions": {"legacy": timestamp + (1 if seen == "after" else -1)}})
        )
    store = AttentionStore(tmp_path / "attention.db")
    bootstrap_transcript(transcript, store)
    state = store.state("session/legacy")
    assert state["completion_token"]
    assert state["unseen"] is (seen == "before")
    store.acknowledge("session/legacy", state["completion_token"])
    bootstrap_transcript(transcript, AttentionStore(store.path))
    assert not store.state("session/legacy")["unseen"]
    newer = str(uuid.uuid4())
    store.publish("session/legacy", newer, "new-result", "complete")
    bootstrap_transcript(transcript, store)
    assert store.state("session/legacy")["completion_token"] == newer
    assert store.state("session/legacy")["unseen"]


@pytest.mark.asyncio
async def test_crash_and_fork_journal_identity(tmp_path: Path) -> None:
    from local_operator.harness.types import Message, TextContent
    from local_operator.session.attention import (
        ATTENTION_CUSTOM_TYPE,
        bootstrap_transcript,
    )
    from local_operator.session.transcript import Transcript

    store = AttentionStore(tmp_path / "attention.db")
    owner = Transcript(tmp_path / "sessions" / "owner")
    token = str(uuid.uuid4())
    await owner.append_custom(
        "attention_started", {"conversation_id": "session/owner", "token": token}
    )
    await owner.append_message(
        Message(role="assistant", content=[TextContent(text="durable result")])
    )
    bootstrap_transcript(owner, store)
    # An in-flight run whose owner is GONE and whose record left no evidence is
    # an ERROR naming the uncertainty, not an interruption: the taxonomy's
    # default flipped because a cut-off we cannot explain is not a stop. This
    # assertion read ``interrupted`` before the cut-off work, and the cause
    # assertion read ``runtime-killed`` before a later round made the
    # no-evidence branch stop naming a mechanism it cannot observe.
    crashed = store.state("session/owner")
    assert crashed["kind"] == "error"
    assert crashed["cause"] == ""
    assert "the cause could not be determined" in crashed["reason"]
    assert crashed["unseen"]
    store.acknowledge("session/owner", token)
    bootstrap_transcript(owner, store)
    assert not store.state("session/owner")["unseen"]
    fork = Transcript(tmp_path / "sessions" / "fork")
    message = Message(role="assistant", content=[TextContent(text="inherited result")])
    await fork.append_message(message)
    await fork.append_custom(
        ATTENTION_CUSTOM_TYPE,
        {"conversation_id": "session/owner", "token": token, "anchor": "old", "kind": "complete"},
    )
    bootstrap_transcript(fork, store)
    assert store.state("session/fork")["completion_token"] != token
    assert not store.state("session/fork")["unseen"]


@pytest.mark.parametrize(
    "damage", ["corrupt_bytes", "partial_schema", "missing_receipts", "dropped_schema"]
)
def test_existing_database_damage_is_not_an_empty_read_state(tmp_path: Path, damage: str) -> None:
    path = tmp_path / "attention.db"
    store = AttentionStore(path)
    if damage == "corrupt_bytes":
        path.write_bytes(b"this is not a SQLite database")
    elif damage == "missing_receipts":
        store.publish("session/a", str(uuid.uuid4()), "result", "complete")
        with sqlite3.connect(path) as conn:
            conn.execute("DROP TABLE receipts")
    else:
        with sqlite3.connect(path) as conn:
            conn.execute("CREATE TABLE completions(sequence INTEGER)")
            if damage == "dropped_schema":
                conn.execute("DROP TABLE completions")
    before = path.read_bytes()
    with pytest.raises(sqlite3.DatabaseError):
        store.state_many(["session/a"])
    with pytest.raises(sqlite3.DatabaseError):
        store.revision()
    with pytest.raises(sqlite3.DatabaseError):
        store.publish("session/a", str(uuid.uuid4()), "result", "complete")
    assert path.read_bytes() == before


def test_agent_profiles_cannot_alias_session_conversations(tmp_path: Path) -> None:
    assert conversation_identity(tmp_path / "agents" / "same") == "agent/same"
    assert conversation_identity(tmp_path / "sessions" / "same") == "session/same"


def test_delivery_claim_is_exactly_once_across_racing_processes(tmp_path: Path) -> None:
    """Eleven frontends see one completion; exactly one of them may announce it.

    The whole reason `deliveries` exists. Every running TUI polls attention for
    every session, so without arbitration the operator's eleven sessions would
    each fire a banner for one background completion.
    """
    path = tmp_path / "attention.db"
    store = AttentionStore(path)
    token = str(uuid.uuid4())
    store.publish("session/a", token, "result", "complete")
    # A separate AttentionStore per worker, which is what a separate PROCESS
    # gets: no shared connection, no shared cache, only the file.
    with ThreadPoolExecutor(max_workers=11) as pool:
        claims = list(
            pool.map(
                lambda _: AttentionStore(path).claim_delivery("session/a", token, "test"),
                range(11),
            )
        )
    assert claims.count(True) == 1
    # An observer starting later inherits the watermark rather than re-firing.
    assert AttentionStore(path).claim_delivery("session/a", token, "test") is False


def test_delivering_never_acknowledges(tmp_path: Path) -> None:
    """Routing a notification must not mark a session read (SESSION_SIDEBAR.md)."""
    path = tmp_path / "attention.db"
    store = AttentionStore(path)
    token = str(uuid.uuid4())
    store.publish("session/a", token, "result", "complete")
    before = store.state("session/a")
    assert store.claim_delivery("session/a", token, "test") is True
    after = store.state("session/a")
    assert after["unseen"] is True
    assert after["revision"] == before["revision"]
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT count(*) FROM receipts").fetchone()[0] == 0


def test_a_newer_completion_is_claimable_after_an_older_one_was_delivered(
    tmp_path: Path,
) -> None:
    """The watermark is per-sequence, not per-conversation: new work still notifies."""
    path = tmp_path / "attention.db"
    store = AttentionStore(path)
    first, second = str(uuid.uuid4()), str(uuid.uuid4())
    store.publish("session/a", first, "one", "complete")
    assert store.claim_delivery("session/a", first, "test") is True
    assert store.claim_delivery("session/a", first, "test") is False
    store.publish("session/a", second, "two", "complete")
    assert store.claim_delivery("session/a", second, "test") is True


def test_an_unknown_token_is_never_invented_into_the_watermark(tmp_path: Path) -> None:
    path = tmp_path / "attention.db"
    store = AttentionStore(path)
    store.publish("session/a", str(uuid.uuid4()), "result", "complete")
    assert store.claim_delivery("session/a", str(uuid.uuid4()), "test") is False
    assert store.claim_delivery("session/missing", str(uuid.uuid4()), "test") is False
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT count(*) FROM deliveries").fetchone()[0] == 0


def test_claiming_does_not_create_the_store(tmp_path: Path) -> None:
    """Arbitration is a read of published work; it cannot be what publishes it."""
    path = tmp_path / "attention.db"
    assert AttentionStore(path).claim_delivery("session/a", str(uuid.uuid4()), "test") is False
    assert not path.exists()


def test_a_released_claim_reopens_exactly_that_event(tmp_path: Path) -> None:
    """A backend that delivered nothing hands the claim back, not a silent hole."""
    path = tmp_path / "attention.db"
    store = AttentionStore(path)
    first, second = str(uuid.uuid4()), str(uuid.uuid4())
    store.publish("session/a", first, "one", "complete")
    store.publish("session/a", second, "two", "complete")
    assert store.claim_delivery("session/a", second, "test") is True
    assert store.release_delivery("session/a", second) is True
    # Re-claimable, because the rollback returned the watermark to the state
    # before this claim...
    assert store.claim_delivery("session/a", second, "test") is True
    # ...and the OLDER completion stays delivered rather than being re-armed.
    assert store.claim_delivery("session/a", first, "test") is False
    # A stale release cannot clobber a newer claim by another observer.
    assert store.release_delivery("session/a", first) is False


def test_upgrading_an_established_store_baselines_instead_of_flooding(tmp_path: Path) -> None:
    """The no-flood rule, at the exact seam an upgrade crosses.

    A database written before `deliveries` existed carries a backlog of unseen
    completions. The first observer to open it must inherit them as already
    delivered, or every one of them fires a banner at once.
    """
    path = tmp_path / "attention.db"
    store = AttentionStore(path)
    tokens = [str(uuid.uuid4()) for _ in range(8)]
    for index, token in enumerate(tokens):
        store.publish(f"session/{index}", token, f"result-{index}", "complete")
    # Reproduce a pre-feature database exactly: the table simply is not there.
    with sqlite3.connect(path) as conn:
        conn.execute("DROP TABLE deliveries")
    assert all(AttentionStore(path).state(f"session/{i}")["unseen"] for i in range(8))
    upgraded = AttentionStore(path)
    # Zero claims on first contact — the point of the whole test.
    assert not any(
        upgraded.claim_delivery(f"session/{index}", token, "test")
        for index, token in enumerate(tokens)
    )
    # The backlog is still UNREAD; only its notifications are considered spent.
    assert all(upgraded.state(f"session/{i}")["unseen"] for i in range(8))
    # And work published after the upgrade still notifies.
    fresh = str(uuid.uuid4())
    upgraded.publish("session/0", fresh, "new", "complete")
    assert upgraded.claim_delivery("session/0", fresh, "test") is True


def test_a_missing_deliveries_table_is_not_read_as_corruption(tmp_path: Path) -> None:
    """The migration hazard, pinned: an old database must stay fully usable.

    `_uninitialized` treats missing tables in an established database as
    corruption. Adding `deliveries` to that probe would make every database
    written by an earlier release read as corrupt, so the probe deliberately
    does not mention it — this test fails the moment someone "tidies" it.
    """
    path = tmp_path / "attention.db"
    store = AttentionStore(path)
    token = str(uuid.uuid4())
    store.publish("session/a", token, "result", "complete")
    with sqlite3.connect(path) as conn:
        conn.execute("DROP TABLE deliveries")
    reopened = AttentionStore(path)
    assert reopened.state("session/a")["unseen"] is True
    assert reopened.revision()[0] > 0
    assert reopened.acknowledge("session/a", token)["unseen"] is False
    # The two ORIGINAL tables are still corruption when absent.
    with sqlite3.connect(path) as conn:
        conn.execute("DROP TABLE receipts")
    with pytest.raises(sqlite3.DatabaseError):
        AttentionStore(path).publish("session/a", str(uuid.uuid4()), "result", "complete")


@pytest.mark.asyncio
async def test_a_completed_turn_supersedes_its_own_interrupted_marker(tmp_path: Path) -> None:
    """The permanent-brick regression: a session that could never be opened again.

    The operator lost a 65 MB, 14,905-entry conversation to this. A turn writes
    `attention_started` with token T; anything that bootstraps while that turn
    is still in flight publishes the provisional `(completion-T, interrupted)`
    marker. The turn then finishes and journals the SAME T with its real anchor
    and kind `complete`, so the next open published a second outcome for T,
    `publish` called it a conflict, and the raise propagated out of
    `Session.__init__` — killing the runtime process on EVERY spawn attempt.
    Not a timeout and not corruption: the normal turn lifecycle, unopenable
    forever. A long-running session is the one that gets hit, because it has
    the most turns and the widest window to be observed mid-turn.
    """
    from local_operator.harness.types import Message, TextContent
    from local_operator.session.attention import (
        ATTENTION_CUSTOM_TYPE,
        bootstrap_transcript,
    )
    from local_operator.session.transcript import Transcript

    directory = tmp_path / "sessions" / "long-running"
    transcript = Transcript(directory)
    identity = conversation_identity(directory)
    token = str(uuid.uuid4())
    await transcript.append_custom(
        "attention_started", {"conversation_id": identity, "token": token}
    )
    await transcript.append_message(
        Message(role="assistant", content=[TextContent(text="the finished answer")])
    )
    anchor = transcript.entries()[-1].id
    await transcript.append_custom(
        ATTENTION_CUSTOM_TYPE,
        {"conversation_id": identity, "token": token, "anchor": anchor, "kind": "complete"},
    )

    store = AttentionStore(tmp_path / "attention.db")
    # What a bootstrap observing the turn in flight leaves behind.
    store.publish(identity, token, _provisional_anchor(token), "interrupted")
    assert store.state(identity)["kind"] == "interrupted"

    # SELF-HEALING: an already-poisoned store reconciles on next load, with no
    # manual SQL. Users bricked by an older release are repaired by opening.
    bootstrap_transcript(transcript, AttentionStore(store.path))
    state = store.state(identity)
    assert state["kind"] == "complete"
    assert state["anchor_id"] == anchor
    assert state["completion_token"] == token
    # Corrected in place, never minted: a second row would re-fire a
    # notification for a result the human may already have read.
    with sqlite3.connect(store.path) as conn:
        assert conn.execute("SELECT count(*) FROM completions").fetchone()[0] == 1
    # Still idempotent once healed.
    bootstrap_transcript(transcript, AttentionStore(store.path))
    assert store.state(identity)["anchor_id"] == anchor


def test_supersession_never_relaxes_the_cross_conversation_refusal(tmp_path: Path) -> None:
    """The integrity property the conflict check exists for, unchanged.

    A forked transcript carries its parent's journal, so a token presented
    under a DIFFERENT conversation must stay an error however provisional the
    stored record looks. Nor may an authoritative record be dragged back to a
    synthetic anchor by a late bootstrap racing a finished turn.
    """
    store = AttentionStore(tmp_path / "attention.db")
    token = str(uuid.uuid4())
    store.publish("session/owner", token, _provisional_anchor(token), "interrupted")
    # Same provisional shape, different conversation: still a hard error.
    with pytest.raises(ValueError):
        store.publish("session/fork", token, "message-1", "complete")
    assert store.state("session/fork")["completion_token"] is None
    assert store.state("session/owner")["kind"] == "interrupted"

    store.publish("session/owner", token, "message-1", "complete")
    # No downgrade: a real outcome is not replaced by a provisional one.
    with pytest.raises(ValueError):
        store.publish("session/owner", token, _provisional_anchor(token), "interrupted")
    assert store.state("session/owner")["anchor_id"] == "message-1"
    # Nor by a different real outcome under the same token.
    with pytest.raises(ValueError):
        store.publish("session/owner", token, "message-2", "complete")


def test_superseding_does_not_resurrect_an_acknowledged_turn_as_unread(
    tmp_path: Path,
) -> None:
    """Correcting a record is not a new completion.

    `sequence` is the receipt watermark, so healing must update in place. A new
    row would sort above the acknowledgement and re-announce a result the human
    has already read — the exact flood `_BASELINE_DELIVERIES` exists to prevent.
    """
    store = AttentionStore(tmp_path / "attention.db")
    token = str(uuid.uuid4())
    store.publish("session/a", token, _provisional_anchor(token), "interrupted")
    before = store.state("session/a")["revision"][0]
    store.acknowledge("session/a", token)
    assert store.state("session/a")["unseen"] is False
    # Somebody already announced this run, per the no-flood rule.
    assert store.claim_delivery("session/a", token, "test") is True

    store.publish("session/a", token, "message-1", "complete")
    healed = store.state("session/a")
    assert healed["kind"] == "complete"
    assert healed["revision"][0] == before
    assert healed["unseen"] is False
    # And the delivery watermark is likewise not rewound into a second toast.
    assert store.claim_delivery("session/a", token, "test") is False


@pytest.mark.asyncio
async def test_a_failing_attention_bootstrap_cannot_stop_a_session_from_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Attention bookkeeping is an observability nicety; boot outranks it.

    The severity of the brick came from `Session.__init__` calling the
    bootstrap unguarded: a raise there kills the runtime process before it can
    serve, on every attach, so no retry ever helps. Whatever else goes wrong in
    attention, the conversation must still open.
    """
    import local_operator.session.attention as attention_module
    from tests.unit.session.test_session import ScriptedStream, make_session

    calls: list[str] = []

    def exploding(transcript, store=None):  # type: ignore[no-untyped-def]
        calls.append(transcript.directory.name)
        raise RuntimeError("attention store is unreachable")

    monkeypatch.setattr(attention_module, "bootstrap_transcript", exploding)
    session = make_session(tmp_path, ScriptedStream([]))
    try:
        assert calls, "the guard must not skip the import, only survive it"
        # The session is fully constructed and usable.
        assert session._transcript.directory.name == "sess"
        assert session.session_id
    finally:
        await session.dispose()


def test_bootstrap_swallows_and_logs_a_broken_conversation(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """One poisoned session may not take the mobile daemon's other 99 with it.

    The daemon sweeps up to 100 session directories in one loop, so the guard
    lives in `bootstrap_transcript` itself rather than only at its callers. The
    failure is logged with the conversation and the exception: swallowed is not
    the same as invisible.
    """
    import logging

    from local_operator.session.attention import bootstrap_transcript

    class Unreadable:
        directory = tmp_path / "sessions" / "broken"

        def latest_custom(self, _type: str) -> dict[str, object]:
            raise OSError("transcript is unreadable")

    with caplog.at_level(logging.WARNING, logger="local_operator.session.attention"):
        bootstrap_transcript(Unreadable(), AttentionStore(tmp_path / "attention.db"))
    assert "broken" in caplog.text
    assert "transcript is unreadable" in caplog.text


@pytest.mark.asyncio
async def test_a_broken_attention_import_cannot_stop_a_session_from_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The path the OUTER guard uniquely exists for: the import itself failing.

    `test_a_failing_attention_bootstrap_cannot_stop_a_session_from_loading`
    monkeypatches `bootstrap_transcript`, so it exercises a failure the INNER
    guard in `attention.py` would have absorbed anyway — it proves the pair
    works, not that the outer half is load-bearing (review round 1, minor-4).
    The outer guard's own coverage is the `from ... import bootstrap_transcript`
    STATEMENT raising: a circular import, a half-installed package, a broken
    .pyc. There is no inner guard to fall back on there, because the module
    holding it never loads, and an unguarded ImportError would brick boot
    exactly as the original defect did.

    Simulated by making the import machinery itself raise for that one module,
    which is what a genuinely broken install looks like from inside `__init__`.
    """
    import builtins

    from tests.unit.session.test_session import ScriptedStream, make_session

    real_import = builtins.__import__
    attempted: list[str] = []

    def broken_import(  # type: ignore[no-untyped-def]
        name, globals=None, locals=None, fromlist=(), level=0
    ):
        if name == "local_operator.session.attention" and "bootstrap_transcript" in (
            fromlist or ()
        ):
            attempted.append(name)
            raise ImportError("cannot import name 'bootstrap_transcript'")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", broken_import)
    session = make_session(tmp_path, ScriptedStream([]))
    monkeypatch.setattr(builtins, "__import__", real_import)
    try:
        assert attempted, "the import must actually have been attempted and failed"
        # Boot survived an ImportError with no inner guard available.
        assert session._transcript.directory.name == "sess"
        assert session.session_id
    finally:
        await session.dispose()


def test_a_heal_moves_the_change_detector_without_moving_the_watermark(
    tmp_path: Path,
) -> None:
    """A supersede must be DETECTABLE, or the phone keeps serving the stale row.

    `revision()` is the store's cheap change detector and two consumers gate on
    it: the desktop bridge skips `refresh_attention` when it is unchanged, and
    the TUI's background notifier skips its catalog scan. An in-place UPDATE
    moves neither `MAX(sequence)` nor `SUM(acknowledged)`, so a healed record
    reached neither of them — a phone could show "Interrupted" for a turn that
    completed successfully until some unrelated session happened to publish
    (review round 1, major-1).

    The two properties are in tension only if they share a counter, so they do
    not: `sequence` stays pinned (no resurrected unread, no re-fired toast) and
    a third term moves. This test pins BOTH halves — the fix is wrong if either
    the revision fails to move or the watermark does move.
    """
    store = AttentionStore(tmp_path / "attention.db")
    token = str(uuid.uuid4())
    store.publish("session/a", token, _provisional_anchor(token), "interrupted")
    store.acknowledge("session/a", token)
    # Announced already, so a re-claim after the heal would be a SECOND toast
    # for one turn — the flood the pinned sequence exists to prevent.
    assert store.claim_delivery("session/a", token, "test") is True
    before = store.revision()
    sequence_before = store.state("session/a")["revision"][0]

    store.publish("session/a", token, "message-real", "complete")

    after = store.revision()
    assert after != before, "a heal must be visible to the change detector"
    # The watermark terms specifically must NOT be what moved.
    assert after[0] == before[0]
    assert after[1] == before[1]
    assert store.state("session/a")["revision"][0] == sequence_before
    assert store.state("session/a")["unseen"] is False
    assert store.claim_delivery("session/a", token, "test") is False
    # Read cross-process, since the consumers gating on this are other processes.
    assert AttentionStore(store.path).revision() == after


def test_a_mismatched_provisional_anchor_cannot_supersede(tmp_path: Path) -> None:
    """An incoming anchor belonging to ANOTHER token is not a heal.

    `_supersedes_provisional` checked the STORED anchor's shape but nothing
    checked the incoming one, so a publish for T carrying `completion-<U>`
    superseded successfully and left a row wearing an anchor matching no token:
    unviewable, and permanently unhealable, because no later real outcome could
    supersede a record whose stored anchor is no longer `completion-<T>` — a
    one-way trip into a dead state (review round 1, minor-2).
    """
    store = AttentionStore(tmp_path / "attention.db")
    token, other = str(uuid.uuid4()), str(uuid.uuid4())
    store.publish("session/a", token, _provisional_anchor(token), "interrupted")

    with pytest.raises(ValueError):
        store.publish("session/a", token, _provisional_anchor(other), "complete")

    # Refused, and — the point of the finding — still healable afterwards.
    with sqlite3.connect(store.path) as conn:
        stored = conn.execute("SELECT anchor FROM completions WHERE token=?", (token,)).fetchone()
    assert stored[0] == _provisional_anchor(token)
    store.publish("session/a", token, "message-real", "complete")
    assert store.state("session/a")["kind"] == "complete"
    assert store.state("session/a")["anchor_id"] == "message-real"


def test_the_desktop_is_just_another_claimant_with_no_special_path(tmp_path: Path) -> None:
    """A desktop claim and a TUI claim for one completion produce ONE winner.

    The desktop app reaches this primitive through `DesktopSessions.
    claim_notification`, which passes `backend="desktop"`. The `backend` column
    is diagnostics only — no decision may read it, because a claim that
    consulted anything beyond the monotonic sequence would stop being
    clock-free and two observers with disagreeing clocks would both deliver —
    so the important property is that naming a new backend buys no privilege
    whatsoever.

    That matters because the two surfaces are genuinely concurrent in the real
    configuration this feature ships into: with the desktop window unfocused, a
    session's `live_state` is `idle`, which makes BOTH a TUI observer and the
    desktop eligible for the same completion. Exactly one banner is the
    contract; which one wins is deliberately unspecified.
    """
    path = tmp_path / "attention.db"
    store = AttentionStore(path)
    token = str(uuid.uuid4())
    store.publish("session/a", token, "result", "complete")

    # Separate stores, as two separate PROCESSES would hold: no shared
    # connection, no shared cache, only the file.
    with ThreadPoolExecutor(max_workers=2) as pool:
        claims = list(
            pool.map(
                lambda backend: AttentionStore(path).claim_delivery("session/a", token, backend),
                ("desktop", "cmux"),
            )
        )
    assert claims.count(True) == 1, "two surfaces both announced one completion"

    # Whoever lost stays locked out, in either order, and a late third surface
    # inherits the watermark rather than re-firing.
    assert AttentionStore(path).claim_delivery("session/a", token, "desktop") is False
    assert AttentionStore(path).claim_delivery("session/a", token, "detached") is False

    # And the claim did not touch the READ watermark on any of those paths:
    # the sidebar's mark belongs to a human opening the conversation.
    assert store.state("session/a")["unseen"] is True

    # A NEWER completion is a fresh arbitration, so a delivered conversation is
    # not permanently silenced on either surface.
    newer = str(uuid.uuid4())
    store.publish("session/a", newer, "result-2", "complete")
    assert AttentionStore(path).claim_delivery("session/a", newer, "desktop") is True
    assert AttentionStore(path).claim_delivery("session/a", newer, "cmux") is False


# -- the cut-off taxonomy's restore path (design §3.4/§8.1 tests 2-6) ---------


def _record_json(session_id: str, pid: int) -> dict[str, Any]:
    """One discovery record naming ``session_id``, in the shape the runtime writes."""
    return {
        "pid": pid,
        "kind": "daemon",
        "session_id": session_id,
        "conversation_name": session_id,
        "cwd": "/tmp",
        "model_label": "test/mock",
        "control_port": 1,
        "control_key": "k",
        "version": "1.2.3",
        "source_ref": "abcdef0",
    }


def _seed_started(root: Path, session_id: str) -> str:
    """An ``attention_started`` with no outcome, as a killed runtime leaves it."""
    directory = root / "sessions" / session_id
    directory.mkdir(parents=True, exist_ok=True)
    token = str(uuid.uuid4())
    transcript = Transcript(directory)
    asyncio.run(
        transcript.append_custom(
            "attention_started", {"conversation_id": f"session/{session_id}", "token": token}
        )
    )
    return token


def _write_record(root: Path, session_id: str, pid: int) -> None:
    run = root / "run" / "mobile"
    run.mkdir(parents=True, exist_ok=True)
    (run / f"{pid}.json").write_text(json.dumps(_record_json(session_id, pid)), encoding="utf-8")


def test_an_orphaned_run_without_evidence_is_an_error_with_a_named_uncertainty(
    tmp_path: Path,
) -> None:
    """Design test 1: no live owner, no record, no stop marker.

    The kind is still ``error`` — a cut-off nobody can explain is not a stop —
    but the CAUSE is left empty and the sentence is the honest one. It used to
    report ``runtime-killed`` with ``(the cause could not be determined)``
    appended, which every surface that trims a parenthetical (the sidebar's
    ``_error_label``) turned into a positive claim about a mechanism nobody
    observed (design/UX review round 1, D3/U3).
    """
    from local_operator.incidents import CUT_OFF_UNKNOWN
    from local_operator.session.attention import bootstrap_transcript
    from local_operator.session.transcript import Transcript

    session_id = "orphan1"
    token = _seed_started(tmp_path, session_id)
    store = AttentionStore(tmp_path / "attention.db")
    result = bootstrap_transcript(Transcript(tmp_path / "sessions" / session_id), store)
    assert result is not None
    kind, cause, reason, returned = result
    assert (kind, cause, returned) == ("error", "", token)
    assert reason == CUT_OFF_UNKNOWN
    state = store.state(f"session/{session_id}")
    assert state["kind"] == "error"
    assert state["cause"] == ""
    assert state["reason"] == CUT_OFF_UNKNOWN
    assert state["unseen"] is True
    # The sentence and the token must agree with each other, since the inverse
    # (`cause_from_reason`) is what the live surfaces use to name a cause.
    from local_operator.incidents import cause_from_reason

    assert cause_from_reason(reason) == ""


def test_a_live_owner_stops_the_import_from_publishing_anything(tmp_path: Path) -> None:
    """Design test 2 — the false-alarm guard, and the load-bearing part of this PR.

    A daemon sweep (or a resume) that runs mid-turn must publish NOTHING: a
    provisional ``error`` written for a healthy run would be believed by every
    surface and hidden by the busy-suppression, which is the worst combination.
    A FOREIGN live pid is the case; our own must NOT count, or a successor
    runtime could never classify its predecessor's orphaned run.
    """
    import subprocess
    import sys

    from local_operator.session.attention import bootstrap_transcript
    from local_operator.session.transcript import Transcript

    session_id = "live1"
    _seed_started(tmp_path, session_id)
    foreign = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        _write_record(tmp_path, session_id, foreign.pid)
        store = AttentionStore(tmp_path / "attention.db")
        result = bootstrap_transcript(Transcript(tmp_path / "sessions" / session_id), store)
        assert result is None
        assert store.state(f"session/{session_id}")["kind"] is None
    finally:
        foreign.kill()
        foreign.wait(timeout=10)


def test_our_own_record_does_not_block_the_classification(tmp_path: Path) -> None:
    """A successor publishes its own record BEFORE it builds its Session."""
    from local_operator.session.attention import bootstrap_transcript
    from local_operator.session.transcript import Transcript

    session_id = "successor1"
    _seed_started(tmp_path, session_id)
    _write_record(tmp_path, session_id, os.getpid())
    store = AttentionStore(tmp_path / "attention.db")
    result = bootstrap_transcript(Transcript(tmp_path / "sessions" / session_id), store)
    assert result is not None, "a runtime must be able to classify its predecessor's run"


def test_a_dead_record_names_the_runtime_that_died(tmp_path: Path) -> None:
    """Design test 3: the record's build, pid and start time ride the detail.

    AND THE DETAIL OPENS BY SAYING NOBODY WAS NAMED (QA round 1, Q4/Q5). The
    bracket on this rung carries the DEAD runtime's own identity, while every
    other ``runtime-killed`` reason on the same arm carries an ACTOR in the same
    place (``… pruned by lop install prune, killer pid N``) — so a reader who has
    seen one of those reads a bare pid here as the party that acted. The word the
    other rung uses for the gap leads the parenthetical, and the victim's facts
    follow it.
    """
    from local_operator.incidents import KILL_UNATTRIBUTED
    from local_operator.session.attention import bootstrap_transcript
    from local_operator.session.transcript import Transcript

    session_id = "dead1"
    _seed_started(tmp_path, session_id)
    dead_pid = 2**22 + 7
    _write_record(tmp_path, session_id, dead_pid)
    store = AttentionStore(tmp_path / "attention.db")
    result = bootstrap_transcript(Transcript(tmp_path / "sessions" / session_id), store)
    assert result is not None
    kind, cause, reason, _token = result
    assert (kind, cause) == ("error", "runtime-killed")
    assert f"pid {dead_pid}" in reason
    assert "1.2.3@abcdef0" in reason
    # The gap is stated BEFORE the victim's facts, so the pid cannot be misread as
    # an actor; the victim is still fully named behind it.
    marker = reason.index("(")
    assert reason[marker:].startswith(f"({KILL_UNATTRIBUTED},"), reason
    assert f"pid {dead_pid}" in reason[marker:], reason


def test_the_started_at_is_one_token_so_a_wrap_cannot_split_it() -> None:
    """Design round 3, D7: the date and the time are ONE value, not two.

    Measured on the real `NoticeBlock` at 60 columns (56 content cells): with a
    PLAIN space the wrap landed between the date and the time —
    `… started 2026-09-12` / `05:15:53)`, a 9-cell orphan line under a timestamp
    the reader then has to reassemble. The non-breaking space carries the value
    whole, and the row count is 4/3/2/2 at 60/80/100/120 either way.

    The record is a stub because this is a RENDERING rule about one field: the
    two classification tests above own which facts reach the reason, and the
    sweep of real `NoticeBlock` renders is in the round-3 evidence.
    """
    from local_operator.session.attention import _record_detail

    class _Record:
        version = "0.54.15"
        source_ref = ""
        pid = 97342
        started_at = time.mktime(time.strptime("2026-09-12 05:15:53", "%Y-%m-%d %H:%M:%S"))

    detail = _record_detail(_Record())
    assert "pid 97342" in detail, detail
    assert "started 2026-09-12\u00a005:15:53" in detail, detail
    # The exact boundary the wrap split on: no PLAIN space may separate a date
    # from a time anywhere in the detail.
    assert not re.search(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", detail), detail


def test_a_reaped_death_survives_the_sweep_that_reaped_it(tmp_path: Path) -> None:
    """The sweep reaps by MOVING, so the evidence outlives the sweep.

    ``registry.scan`` used to unlink a stale record as it reported it, and it IS
    the mobile daemon's discovery loop — so a sweep that ran before the
    classification destroyed the answer before anyone asked the question, and
    the same death read as "the cause could not be determined" purely because of
    the order two reads happened in (INCIDENT 2026-09-13, session
    ``5e109d459222``). Three properties together are the fix: the record is
    moved to ``reaped/`` rather than deleted, the classifier reads both
    directories, and the sidecar stays invisible to discovery (a reaped record
    must never come back as a session). The handed-in ``reaped_owner`` still
    works — it is now belt-and-braces rather than the only road to an answer.

    The live-owner gate is deliberately not under test here: it runs before the
    classification and is pinned by the tests above.
    """
    from local_operator.session.attention import bootstrap_transcript
    from local_operator.session.runtime import registry
    from local_operator.session.transcript import Transcript

    handed_id, swept_id = "reaped1", "reaped2"
    _seed_started(tmp_path, handed_id)
    _seed_started(tmp_path, swept_id)
    dead_pid = 2**22 + 11
    _write_record(tmp_path, handed_id, dead_pid)
    _write_record(tmp_path, swept_id, dead_pid + 1)

    scanned = registry.scan(tmp_path)
    by_session = {record.session_id: record for record, _state in scanned}
    assert {state for _record, state in scanned} == {"stale"}
    for pid in (dead_pid, dead_pid + 1):
        assert not (tmp_path / "run" / "mobile" / f"{pid}.json").exists()
        assert (tmp_path / "run" / "mobile" / registry.REAPED_DIRNAME / f"{pid}.json").exists()
    # Invisible to discovery: the sidecar is evidence, never a second listing.
    assert registry.scan(tmp_path) == []

    handed = bootstrap_transcript(
        Transcript(tmp_path / "sessions" / handed_id),
        AttentionStore(tmp_path / "handed.db"),
        reaped_owner=by_session[handed_id],
    )
    assert handed is not None
    assert (handed[0], handed[1]) == ("error", "runtime-killed"), handed
    assert f"pid {dead_pid}" in handed[2], handed[2]

    # The half the incident turned on: nothing handed in, record long since
    # swept, and the death is STILL named — which is what makes a second scan
    # harmless rather than destructive.
    swept = bootstrap_transcript(
        Transcript(tmp_path / "sessions" / swept_id),
        AttentionStore(tmp_path / "swept.db"),
    )
    assert swept is not None
    assert (swept[0], swept[1]) == ("error", "runtime-killed"), swept
    assert f"pid {dead_pid + 1}" in swept[2], swept[2]


def _write_stop_marker(
    root: Path, session_id: str, *, rung: str = "sigkill", **overrides: Any
) -> None:
    """The marker ``control._write_stop_marker`` stages, without the ladder."""
    from local_operator.session.runtime import registry

    payload: dict[str, Any] = {
        "session_id": session_id,
        "pid": 2**22 + 21,
        "started_at": 1_760_000_000.0,
        "at": time.time(),
        "rung": rung,
        "deliberate": True,
        "killer": {"pid": 61123, "argv0": "lop", "command": "control.stop_session"},
        "build": "0.54.39@dec7933",
    }
    payload.update(overrides)
    registry.write_stop_marker(root / "sessions" / session_id, payload)


def test_one_evidence_subset_reads_as_exactly_one_verdict(tmp_path: Path) -> None:
    """The four evidence shapes, table driven: one event, one verdict.

    This is the incident's whole complaint — the same death reaching the
    operator as ``runtime-killed``, as no cause at all, and as ``owner-lost`` —
    reduced to the classifier's own inputs. Each row is one run's leavings and
    the ONE line it must produce; the first row is the rung that had no voice
    before (a runtime SIGKILLed while frozen records nothing, so only the killer
    could attest to it).
    """
    from local_operator.session.attention import bootstrap_transcript
    from local_operator.session.transcript import Transcript

    marker_id = "killmarker"
    _seed_started(tmp_path, marker_id)
    _write_stop_marker(tmp_path, marker_id)

    wake_id = "wakemark"
    _seed_started(tmp_path, wake_id)
    from local_operator.wakes import store as wake_store

    wake_store.write_entry(
        tmp_path,
        wake_id,
        cwd="/tmp",
        schedules=[{"id": "w1", "message": "m", "every_ms": 60000, "next_due_at": 1}],
        preserve={"stopped_at": int(time.time() * 1000)},
    )

    record_id = "deadrecord"
    _seed_started(tmp_path, record_id)
    _write_record(tmp_path, record_id, 2**22 + 31)

    none_id = "noevidence"
    _seed_started(tmp_path, none_id)

    expected = {
        marker_id: ("interrupted", "user-stop"),
        wake_id: ("interrupted", "user-stop"),
        record_id: ("error", "runtime-killed"),
        none_id: ("error", ""),
    }
    for session_id, want in expected.items():
        result = bootstrap_transcript(
            Transcript(tmp_path / "sessions" / session_id),
            AttentionStore(tmp_path / f"{session_id}.db"),
        )
        assert result is not None, session_id
        assert (result[0], result[1]) == want, (session_id, result)

    # The rung-3 marker names HOW and WHO, which is what makes a deliberate
    # stop tell itself apart from the mystery it used to read as.
    result = bootstrap_transcript(
        Transcript(tmp_path / "sessions" / marker_id),
        AttentionStore(tmp_path / "killmarker-again.db"),
    )
    assert result is not None
    # The rung in the RECEIPT's noun (``killed``, what ``_stopped_line`` prints
    # for this rung) rather than the kernel's, and the pid LABELLED because the
    # error row one below carries an unlabelled pid that names the runtime that
    # died (design round 1, D2).
    assert "killed by" in result[2], result[2]
    assert "SIGKILL" not in result[2], result[2]
    assert "control.stop_session" in result[2], result[2]
    assert "killer pid 61123" in result[2], result[2]


def test_a_marker_from_an_earlier_run_does_not_label_a_later_death(tmp_path: Path) -> None:
    """The stale-marker guard: the one misreading a marker could introduce.

    A session is stopped deliberately (marker, sigkill), reopened, runs again,
    and THAT runtime dies involuntarily. The old marker is still on disk; if the
    classifier trusted it by session alone, a crash would be reported as the
    user's own stop. The marker is keyed to a RUN — pid and start time — so this
    one goes quiet and the dead record answers instead.
    """
    from local_operator.session.attention import bootstrap_transcript
    from local_operator.session.transcript import Transcript

    session_id = "stale"
    _seed_started(tmp_path, session_id)
    # The marker names the PREVIOUS run's pid; the record on disk names this one.
    _write_stop_marker(tmp_path, session_id, pid=2**22 + 41)
    _write_record(tmp_path, session_id, 2**22 + 42)

    result = bootstrap_transcript(
        Transcript(tmp_path / "sessions" / session_id),
        AttentionStore(tmp_path / "stale.db"),
    )
    assert result is not None
    assert (result[0], result[1]) == ("error", "runtime-killed"), result
    assert f"pid {2**22 + 42}" in result[2], result[2]


def test_a_marker_that_predates_the_run_is_not_a_verdict_when_no_record_survives(
    tmp_path: Path,
) -> None:
    """Q-1: the run key outlives the RECORD, not just the record's presence.

    The rung-3 shape has no record at all — the ladder that stages the marker is
    the one that unpublishes the record (``control._recover_record``), and a
    sweep can move it on to the reaped sidecar's retention bound. The guard
    above compares pid and start time, so with nothing to compare against it
    used to pass UNCONDITIONALLY, and a marker left by an EARLIER deliberate
    stop of the same session then narrated a later involuntary death as
    ``interrupted``/``user-stop`` — naming the earlier run's killer. That is a
    wrong verdict in the direction that HIDES a crash.

    Both halves are here because the fix must not cost the attribution it
    exists for: the stale marker falls through to the no-evidence rung, and a
    marker staged DURING this run still classifies as the deliberate stop it
    is. The bound is the marker's own ``at`` against the in-flight
    ``attention_started`` entry's timestamp.
    """
    from local_operator.session.attention import bootstrap_transcript
    from local_operator.session.transcript import Transcript

    stale_id = "stalepruned"
    _seed_started(tmp_path, stale_id)
    # An earlier run's marker: the stamp, the pid and the start time all belong
    # to a stop that happened before this run began.
    _write_stop_marker(
        tmp_path,
        stale_id,
        pid=2**22 + 51,
        started_at=time.time() - 2_000.0,
        at=time.time() - 900.0,
    )
    stale = bootstrap_transcript(
        Transcript(tmp_path / "sessions" / stale_id),
        AttentionStore(tmp_path / "stalepruned.db"),
    )
    assert stale is not None
    assert (stale[0], stale[1]) == ("error", ""), stale
    assert "killer pid 61123" not in stale[2], stale[2]

    fresh_id = "freshmarker"
    _seed_started(tmp_path, fresh_id)
    _write_stop_marker(tmp_path, fresh_id)
    fresh = bootstrap_transcript(
        Transcript(tmp_path / "sessions" / fresh_id),
        AttentionStore(tmp_path / "freshmarker.db"),
    )
    assert fresh is not None
    assert (fresh[0], fresh[1]) == ("interrupted", "user-stop"), fresh
    assert "killer pid 61123" in fresh[2], fresh[2]


def test_an_involuntary_marker_attributes_the_kill_and_never_reads_as_a_user_stop(
    tmp_path: Path,
) -> None:
    """The operator's requirement, in one verdict: a harness act NAMES ITSELF.

    On 2026-09-18 25 runtimes on this machine vanished within 13 seconds and no
    artifact named an actor, because the only markers that existed were the ones
    the stop ladder writes for a stop a person asked for. Every path that can take
    a runtime's install tree away now stages the same marker with
    ``deliberate: false`` before it acts, and this is the reader half: the death
    renders as ``runtime-killed`` (not ``user-stop``, and not the shrug), with the
    mechanism and the killer in the reason.
    """
    from local_operator.session.attention import bootstrap_transcript
    from local_operator.session.transcript import Transcript

    session_id = "involuntary1"
    _seed_started(tmp_path, session_id)
    _write_stop_marker(
        tmp_path,
        session_id,
        rung="",
        deliberate=False,
        actor="lop install prune",
        mechanism="generation-prune",
        killer={"pid": 61123, "argv0": "lop", "command": "lop install prune"},
    )

    result = bootstrap_transcript(
        Transcript(tmp_path / "sessions" / session_id),
        AttentionStore(tmp_path / "involuntary.db"),
    )
    assert result is not None
    kind, cause, reason = result[0], result[1], result[2]
    # NOT a user stop, and not the no-answer rung either: the act was recorded.
    assert (kind, cause) == ("error", "runtime-killed"), result
    assert kind != "interrupted"
    assert cause != "user-stop"
    assert "its install generation was pruned" in reason, reason
    assert "by lop install prune" in reason, reason
    assert "killer pid 61123" in reason, reason
    # The sentence still carries the discriminator the deliberate row needs.
    assert "no stop was asked for" in reason, reason


def test_an_involuntary_marker_with_no_actor_reads_unattributed(tmp_path: Path) -> None:
    """A marker that names an act but nobody is still a RECORDED death.

    ``unattributed`` is the word because it is what the operator's requirement
    asks the artifact to be able to say: "none of these had a recorded actor" is a
    fact an investigation can act on, where "the cause could not be determined" is
    the shape that made three incidents read as one mystery.

    The marker's own ``killer.argv0``/``command`` is the fallback the deliberate arm
    already uses (a marker always knows which process staged it), so this shape needs
    a marker that names NEITHER an actor nor a staging process — which is what a
    hand-written or truncated marker looks like. It must degrade to the honest word
    rather than to a blank or to a raw token.
    """
    from local_operator.incidents import KILL_UNATTRIBUTED
    from local_operator.session.attention import bootstrap_transcript
    from local_operator.session.transcript import Transcript

    session_id = "involuntary2"
    _seed_started(tmp_path, session_id)
    _write_stop_marker(
        tmp_path, session_id, rung="", deliberate=False, mechanism="unknown-act", killer={}
    )

    result = bootstrap_transcript(
        Transcript(tmp_path / "sessions" / session_id),
        AttentionStore(tmp_path / "involuntary2.db"),
    )
    assert result is not None
    assert (result[0], result[1]) == ("error", "runtime-killed"), result
    assert KILL_UNATTRIBUTED in result[2], result[2]
    # A mechanism this build cannot name must not leak its raw token either.
    assert "unknown-act" not in result[2], result[2]


def test_an_involuntary_marker_that_names_only_its_process_still_names_it(
    tmp_path: Path,
) -> None:
    """The fallback the deliberate arm has, asked of this one: pid AND process name.

    A prune or an in-place install stamps the front end's own name into the marker,
    and a reader hours later has a pid that has long since exited — so the name has
    to reach the sentence, or the attribution is a number nobody can look up.
    """
    from local_operator.session.attention import bootstrap_transcript
    from local_operator.session.transcript import Transcript

    session_id = "involuntary3"
    _seed_started(tmp_path, session_id)
    _write_stop_marker(
        tmp_path,
        session_id,
        rung="",
        deliberate=False,
        mechanism="in-place-install",
        killer={"pid": 61123, "argv0": "lop", "command": "lop update"},
    )

    result = bootstrap_transcript(
        Transcript(tmp_path / "sessions" / session_id),
        AttentionStore(tmp_path / "involuntary3.db"),
    )
    assert result is not None
    assert (result[0], result[1]) == ("error", "runtime-killed"), result
    assert "its install was being replaced in place by lop update" in result[2], result[2]
    assert "killer pid 61123" in result[2], result[2]


def test_a_stale_involuntary_marker_is_refused_like_any_other(tmp_path: Path) -> None:
    """The run key is what stops an old act narrating a new death.

    The involuntary arm reads the SAME ``_stop_marker_covers_run`` guard as the
    deliberate one — the schema and the run key are identical, only ``deliberate``
    and the attribution fields differ — so a marker from an earlier run of this
    session must fall through exactly as it does for a deliberate stop, rather
    than blaming a fresh death on a prune that happened hours ago.
    """
    from local_operator.session.attention import bootstrap_transcript
    from local_operator.session.transcript import Transcript

    session_id = "staleinvoluntary"
    _seed_started(tmp_path, session_id)
    _write_stop_marker(
        tmp_path,
        session_id,
        rung="",
        deliberate=False,
        actor="lop install prune",
        mechanism="generation-prune",
        pid=2**22 + 61,
        started_at=time.time() - 2_000.0,
        at=time.time() - 900.0,
    )

    result = bootstrap_transcript(
        Transcript(tmp_path / "sessions" / session_id),
        AttentionStore(tmp_path / "staleinvoluntary.db"),
    )
    assert result is not None
    assert (result[0], result[1]) == ("error", ""), result
    assert "killer pid 61123" not in result[2], result[2]


def test_a_marker_predating_the_deliberate_flag_keeps_its_old_reading(
    tmp_path: Path,
) -> None:
    """The involuntary arm must not swallow a marker written before the flag existed.

    A marker with no ``deliberate`` field is a deliberate stop from an older build;
    the arm matches ``deliberate is False`` EXACTLY rather than testing falsiness,
    so history keeps the verdict the build that wrote it produced instead of being
    re-labelled as a harness kill by a newer reader.
    """
    from local_operator.session.attention import bootstrap_transcript
    from local_operator.session.transcript import Transcript

    session_id = "legacymarker"
    _seed_started(tmp_path, session_id)
    _write_stop_marker(tmp_path, session_id)
    marker_path = tmp_path / "sessions" / session_id / "runtime-stop.json"
    payload = json.loads(marker_path.read_text(encoding="utf-8"))
    payload.pop("deliberate")
    marker_path.write_text(json.dumps(payload), encoding="utf-8")

    result = bootstrap_transcript(
        Transcript(tmp_path / "sessions" / session_id),
        AttentionStore(tmp_path / "legacymarker.db"),
    )
    assert result is not None
    # Not the deliberate verdict (the flag that says so is absent) and not the new
    # involuntary one either: the OLD reading, which for this shape (a marker that
    # cannot say which act it was, no surviving record, no open row) is the
    # no-evidence sentence rather than a cause.
    assert (result[0], result[1]) == ("error", ""), result
    assert "its install generation was pruned" not in result[2], result[2]
    assert "user-stop" not in result[2], result[2]


def test_an_open_row_with_no_marker_says_it_is_unattributed(tmp_path: Path) -> None:
    """The rung that carried the wave: a turn dies, nobody recorded an act.

    This is the arm the 2026-09-18 victims' successors landed on, and the
    difference it now makes is the difference between "the turn was cut off and the
    cause could not be determined" and "this run died and NO actor was recorded" —
    the second can be aggregated, quoted and investigated.
    """
    from local_operator.incidents import KILL_UNATTRIBUTED
    from local_operator.session.attention import bootstrap_transcript
    from local_operator.session.runtime import journal
    from local_operator.session.transcript import Transcript

    session_id = "rowonly"
    _seed_started(tmp_path, session_id)
    directory = tmp_path / "sessions" / session_id
    # A turn in flight whose writer is gone: the row is the only evidence left.
    journal.TurnJournal(directory, session_id, None).open_turn(command_id="cmd-1")
    row = json.loads((directory / "turn-journal.json").read_text(encoding="utf-8"))
    row["pid"] = 2**22 + 77
    (directory / "turn-journal.json").write_text(json.dumps(row), encoding="utf-8")

    result = bootstrap_transcript(Transcript(directory), AttentionStore(tmp_path / "rowonly.db"))
    assert result is not None
    assert (result[0], result[1]) == ("error", "runtime-killed"), result
    assert KILL_UNATTRIBUTED in result[2], result[2]
    assert f"pid {2**22 + 77}" in result[2], result[2]


@pytest.mark.parametrize("offset", [-1.0, -0.5, -0.001, 0.0, 0.001])
def test_stop_marker_event_order_has_no_process_identity_tolerance(
    tmp_path: Path, offset: float
) -> None:
    """An earlier stop cannot explain a new turn, even a millisecond later.

    These are distinct events with fractional writer timestamps, not rounded
    copies of a process identity. Exercise the real import and persisted row:
    checking only the comparison would miss stale attribution surviving in the
    SQLite outcome after the classifier's return value changed.
    """
    from local_operator.incidents import CUT_OFF_UNKNOWN
    from local_operator.session.attention import bootstrap_transcript

    session_id = "markerboundary"
    token = _seed_started(tmp_path, session_id)
    transcript = Transcript(tmp_path / "sessions" / session_id)
    started_at = transcript.entries()[-1].ts
    _write_stop_marker(tmp_path, session_id, at=started_at + offset)
    assert not (tmp_path / "run").exists(), "this case must have no surviving run record"
    store = AttentionStore(tmp_path / "attention.db")
    result = bootstrap_transcript(transcript, store)
    assert result is not None
    kind, cause, reason, returned = result
    assert returned == token
    expected = ("error", "") if offset < 0 else ("interrupted", "user-stop")
    assert (kind, cause) == expected, result
    if offset < 0:
        assert reason == CUT_OFF_UNKNOWN
        assert "killer pid 61123" not in reason
        assert "control.stop_session" not in reason
    else:
        assert "killer pid 61123" in reason
        assert "control.stop_session" in reason
    with sqlite3.connect(store.path) as connection:
        row = connection.execute(
            "SELECT kind, cause, reason FROM completions WHERE conversation = ?",
            (f"session/{session_id}",),
        ).fetchone()
    assert row == (kind, cause, reason)


@pytest.mark.asyncio
async def test_a_witnessed_deliberate_stop_is_written_as_an_interruption(
    tmp_path: Path,
) -> None:
    """NIT-2: the witnessed writer consults the taxonomy's deliberate half.

    It wrote ``error`` for whatever cause the viewer passed while the daemon's
    frame fill and the narration guard both route through
    ``is_deliberate_cause``. Nothing in production reached it — every current
    caller passes ``owner-lost`` or a cut-off sentence — so this is the
    asymmetry being closed rather than a live defect, and the pair below pins
    BOTH halves: an involuntary cause stays an error, a deliberate one becomes
    the interruption its own vocabulary names.
    """
    import subprocess

    from local_operator.harness.types import Message, TextContent
    from local_operator.incidents import render_cut_off_reason
    from local_operator.session.attention import bootstrap_transcript
    from local_operator.session.runtime.types import RUN_DIRNAME, SessionRecord
    from local_operator.session.transcript import Transcript

    owner = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for index, (cause, expected) in enumerate(
            (("owner-lost", "error"), ("user-stop", "interrupted"))
        ):
            session_id = f"witness{index}"
            transcript = Transcript(tmp_path / "sessions" / session_id)
            token = str(uuid.uuid4())
            await transcript.append_custom(
                "attention_started", {"conversation_id": f"session/{session_id}", "token": token}
            )
            run = tmp_path / RUN_DIRNAME
            run.mkdir(parents=True, exist_ok=True)
            (run / f"{owner.pid}.json").write_text(
                json.dumps(
                    SessionRecord(
                        pid=owner.pid,
                        kind="tui",
                        session_id=session_id,
                        conversation_name=session_id,
                        cwd=str(transcript.directory),
                        model_label="m",
                        control_port=1,
                        control_key="k",
                        protocol=5,
                        capabilities=["tui_state_v1"],
                    ).to_json()
                ),
                encoding="utf-8",
            )
            store = AttentionStore(tmp_path / f"witness{index}.db")
            published = bootstrap_transcript(
                transcript,
                store,
                witnessed_cut_off=(cause, render_cut_off_reason(cause)),
            )
            assert published is not None
            assert published[0] == expected, published
            assert store.state(f"session/{session_id}")["kind"] == expected
            # ...and the live owner still supersedes it, whichever kind it was.
            await transcript.append_message(
                Message(role="assistant", content=[TextContent(text="done")])
            )
    finally:
        owner.kill()
        owner.wait(timeout=10)


def test_a_recorded_stop_marker_keeps_an_interruption(tmp_path: Path) -> None:
    """Design test 4: positive evidence of a deliberate act, honoured after death."""
    from local_operator.session.attention import bootstrap_transcript
    from local_operator.session.transcript import Transcript
    from local_operator.wakes.store import write_entry

    session_id = "stopped1"
    _seed_started(tmp_path, session_id)
    schedule = {"id": "w1", "message": "later", "next_due_at": 1, "created_at": 1}
    write_entry(
        tmp_path,
        session_id,
        cwd=str(tmp_path),
        schedules=[schedule],
        preserve={"stopped_at": 12345},
    )
    store = AttentionStore(tmp_path / "attention.db")
    result = bootstrap_transcript(Transcript(tmp_path / "sessions" / session_id), store)
    assert result is not None
    kind, cause, reason, _token = result
    assert (kind, cause) == ("interrupted", "user-stop")
    assert "stopped by the user" in reason
    assert store.state(f"session/{session_id}")["kind"] == "interrupted"


@pytest.mark.asyncio
@pytest.mark.parametrize("read_first", [False, True])
async def test_authoritative_failure_repairs_same_kind_once(
    tmp_path: Path, read_first: bool
) -> None:
    from local_operator.providers.failover import ProviderError
    from local_operator.session.attention import bootstrap_transcript
    from tests.unit.session.test_session import make_session

    store = AttentionStore()
    identity = conversation_identity(tmp_path / "sess")
    provisional = {}

    async def fail(request, signal):
        # Bootstrap after attention_started, before the provider's verdict.
        bootstrap_transcript(Transcript(tmp_path / "sess"), store)
        provisional.update(store.state(identity))
        if read_first:
            store.acknowledge(identity, provisional["completion_token"])
        raise ProviderError(400, "real failure")
        yield  # pragma: no cover - async generator protocol

    session = make_session(tmp_path, fail)
    try:
        await session.prompt("please check")
        state = store.state(identity)
        assert provisional["kind"] == state["kind"] == "error"
        assert provisional["human_unread"] is None
        assert provisional["completion_token"] == state["completion_token"]
        assert state["revision"] == [1, int(read_first)] and state["unseen"] is not read_first
        assert "real failure" in state["reason"]
        if read_first:
            assert state["human_unread"] is None
        else:
            assert state["human_unread"]["at_ms"] > 0
        bootstrap_transcript(Transcript(tmp_path / "sess"), store)
        assert store.state(identity) == state
        assert store.revision()[2] == 1
        assert store.superseded_since(0) == [{"sequence": 1, "conversation": identity}]
    finally:
        await session.dispose()


def test_a_provisional_error_is_still_superseded_by_the_real_completion(
    tmp_path: Path,
) -> None:
    """Design test 5: the anchor, not the kind, is the replaceable signal.

    Requiring ``stored_kind == "interrupted"`` here would brick exactly the
    session the store's own docstring describes: the provisional record is now
    published as an ``error``, and the same token's real ``complete`` must still
    heal it.
    """
    store = AttentionStore(tmp_path / "attention.db")
    token = str(uuid.uuid4())
    store.publish("session/a", token, _provisional_anchor(token), "error", reason="boom")
    assert store.state("session/a")["kind"] == "error"
    store.publish("session/a", token, "the-real-entry", "complete")
    state = store.state("session/a")
    assert state["kind"] == "complete"
    assert state["anchor_id"] == "the-real-entry"


def test_reason_and_cause_round_trip_and_an_old_database_migrates(
    tmp_path: Path,
) -> None:
    """Design test 6: the additive columns, plus the pre-change schema."""
    path = tmp_path / "attention.db"
    store = AttentionStore(path)
    token = str(uuid.uuid4())
    store.publish(
        "session/a",
        token,
        "anchor",
        "error",
        reason="the runtime went away",
        cause="runtime-killed",
    )
    state = store.state("session/a")
    assert state["reason"] == "the runtime went away"
    assert state["cause"] == "runtime-killed"
    assert store.state_many(["session/a"])["session/a"]["reason"] == "the runtime went away"

    # An OLD database: the pre-taxonomy schema, with a row already in it.
    old = tmp_path / "old.db"
    with sqlite3.connect(old) as conn:
        conn.execute(
            "CREATE TABLE completions (sequence INTEGER PRIMARY KEY AUTOINCREMENT, "
            "conversation TEXT NOT NULL, token TEXT NOT NULL UNIQUE, anchor TEXT NOT NULL, "
            "kind TEXT NOT NULL)"
        )
        conn.execute(
            "CREATE TABLE receipts (conversation TEXT PRIMARY KEY, acknowledged INTEGER NOT NULL)"
        )
        old_token = str(uuid.uuid4())
        conn.execute(
            "INSERT INTO completions(conversation,token,anchor,kind) VALUES(?,?,?,?)",
            ("session/old", old_token, "anchor", "interrupted"),
        )
    migrated = AttentionStore(old)
    old_state = migrated.state("session/old")
    assert old_state["kind"] == "interrupted"
    assert old_state["reason"] == ""
    assert old_state["cause"] == ""
    # A READ did not migrate it: the read-only path must never alter a schema.
    with sqlite3.connect(old) as conn:
        columns = {str(row[1]) for row in conn.execute("PRAGMA table_info(completions)")}
    assert "reason" not in columns
    # A WRITE migrates it, additively, and the new fields then round-trip.
    new_token = str(uuid.uuid4())
    migrated.publish("session/old", new_token, "anchor2", "error", reason="r", cause="c")
    assert migrated.state("session/old")["cause"] == "c"
    with sqlite3.connect(old) as conn:
        columns = {str(row[1]) for row in conn.execute("PRAGMA table_info(completions)")}
    assert {"reason", "cause"} <= columns


def _pre_0107_store(path: Path) -> None:
    """A database as 0.106 left it: reason/cause/notify, but no origin/needs_user.

    Every other table is the one the current store creates, so the ONLY thing
    this database lacks is the two ADR 0009 routing columns. That is the shape
    of every real install that ran any release before 0.107.0.
    """
    from local_operator.session.attention import (
        _CREATE_DELIVERIES,
        _CREATE_MUTATIONS,
        _CREATE_SUPERSEDE_LOG,
    )

    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(
            "CREATE TABLE completions ("
            "sequence INTEGER PRIMARY KEY AUTOINCREMENT, "
            "conversation TEXT NOT NULL, token TEXT NOT NULL UNIQUE, "
            "anchor TEXT NOT NULL, kind TEXT NOT NULL, "
            "reason TEXT NOT NULL DEFAULT '', cause TEXT NOT NULL DEFAULT '', "
            "notify INTEGER NOT NULL DEFAULT 1)"
        )
        conn.execute("CREATE INDEX completion_conversation ON completions(conversation, sequence)")
        conn.execute(
            "CREATE TABLE receipts ("
            "conversation TEXT PRIMARY KEY, acknowledged INTEGER NOT NULL)"
        )
        conn.execute(_CREATE_DELIVERIES)
        conn.execute(_CREATE_MUTATIONS)
        conn.execute(_CREATE_SUPERSEDE_LOG)


def _completion_columns(path: Path) -> set[str]:
    with closing(sqlite3.connect(path)) as conn:
        return {str(row[1]) for row in conn.execute("PRAGMA table_info(completions)")}


def test_a_pre_0107_database_gains_origin_and_needs_user_on_the_first_write(
    tmp_path: Path,
) -> None:
    """Regression: the upgrade gate ignored origin/needs_user, so no write ever worked.

    A database with reason/cause/notify was judged CURRENT, the ALTERs never ran,
    and every completion INSERT failed with "table completions has no column named
    origin" -- so no unread completion ever reached the store.
    """
    path = tmp_path / "attention.db"
    _pre_0107_store(path)
    assert not {"origin", "needs_user"} & _completion_columns(path)

    store = AttentionStore(path)
    token = str(uuid.uuid4())
    store.publish("session/a", token, "anchor", "complete", origin="mobile", needs_user=True)

    assert {"origin", "needs_user"} <= _completion_columns(path)
    state = store.state("session/a")
    assert state["completion_token"] == token
    assert state["unseen"] is True
    assert state["origin"] == "mobile"
    assert state["needs_user"] is True


def test_the_upgrade_gate_is_false_for_a_current_database_and_true_for_each_gap(
    tmp_path: Path,
) -> None:
    """A current store is not re-migrated; a store missing ANY additive column is."""
    from local_operator.session.attention import _ADDITIVE_COMPLETION_COLUMNS

    def settled(path: Path) -> None:
        # A brand-new store is created WITHOUT `supersede_log` and gains it on
        # its next open, so settle it with a second write before asking the gate.
        store = AttentionStore(path)
        store.publish("session/a", str(uuid.uuid4()), "anchor", "complete")
        store.publish("session/a", str(uuid.uuid4()), "anchor", "complete")

    current = tmp_path / "current.db"
    settled(current)
    with closing(sqlite3.connect(current)) as conn:
        assert AttentionStore._additive_migrations_pending(conn) is False

    # Fresh-create DDL and the shared list cannot drift: whatever a new store
    # creates is exactly what the gate demands.
    assert {name for name, _ in _ADDITIVE_COMPLETION_COLUMNS} <= _completion_columns(current)

    for name, _ in _ADDITIVE_COMPLETION_COLUMNS:
        gap = tmp_path / f"gap-{name}.db"
        settled(gap)
        with closing(sqlite3.connect(gap)) as conn, conn:
            if name == "human_at_ms":
                # Model the pre-field schema: SQLite won't drop a column
                # referenced by a partial index that shipped alongside it.
                conn.execute("DROP INDEX completion_human")
            conn.execute(f"ALTER TABLE completions DROP COLUMN {name}")
        with closing(sqlite3.connect(gap)) as conn:
            assert AttentionStore._additive_migrations_pending(conn) is True, name


@pytest.mark.asyncio
async def test_a_witnessed_cut_off_reaches_the_row_the_daemon_cannot_classify(
    tmp_path: Path,
) -> None:
    """MINOR-2: the live-but-silent give-up must land the row the terminal names.

    The classifier's in-flight arm publishes nothing while a record on disk
    points at a pid that is still alive (or unverifiable) — it cannot tell a dead
    owner behind a RECYCLED pid from a healthy run. So a viewer that ended the
    turn with a named ``owner-lost`` verdict in the terminal left the sidebar row
    reading ``Working``/``Recent``, un-errored, while its own screen said the
    run was cut off.

    ``witnessed_cut_off`` is the one caller allowed past that guard, and this
    test pins the two properties that make it safe: the record it writes is
    PROVISIONAL (so the live owner's real outcome replaces it rather than
    competing with it), and a bootstrap WITHOUT it still publishes nothing.
    """
    import subprocess

    from local_operator.harness.types import Message, TextContent
    from local_operator.incidents import render_cut_off_reason
    from local_operator.session.attention import (
        bootstrap_transcript,
        provisional_anchor,
    )
    from local_operator.session.runtime.types import RUN_DIRNAME, SessionRecord
    from local_operator.session.transcript import Transcript

    store = AttentionStore(tmp_path / "attention.db")
    transcript = Transcript(tmp_path / "sessions" / "witnessed")
    token = str(uuid.uuid4())
    await transcript.append_custom(
        "attention_started", {"conversation_id": "session/witnessed", "token": token}
    )
    # A record pointing at a LIVE pid that is not this process: the shape a
    # recycled pid produces, and the one the classifier must refuse to judge.
    owner = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        run = tmp_path / RUN_DIRNAME
        run.mkdir(parents=True, exist_ok=True)
        (run / f"{owner.pid}.json").write_text(
            json.dumps(
                SessionRecord(
                    pid=owner.pid,
                    kind="tui",
                    session_id="witnessed",
                    conversation_name="witnessed",
                    cwd=str(transcript.directory),
                    model_label="m",
                    control_port=1,
                    control_key="k",
                    protocol=5,
                    capabilities=["tui_state_v1"],
                ).to_json()
            ),
            encoding="utf-8",
        )

        # Without the witness: nothing, exactly as before.
        assert bootstrap_transcript(transcript, store) is None
        assert store.state("session/witnessed")["completion_token"] is None

        # With it: the viewer's own verdict, written provisionally.
        reason = render_cut_off_reason("owner-lost")
        published = bootstrap_transcript(
            transcript, store, witnessed_cut_off=("owner-lost", reason)
        )
        assert published == ("error", "owner-lost", reason, token)
        state = store.state("session/witnessed")
        assert state["kind"] == "error", state
        assert state["cause"] == "owner-lost", state
        assert state["reason"] == reason, state
        assert state["anchor_id"] == provisional_anchor(token), state
        assert state["unseen"] is True, state

        # ...and the live owner's REAL outcome supersedes it rather than being
        # refused: same token, real anchor, the turn it actually had.
        result = Message(role="assistant", content=[TextContent(text="done")])
        await transcript.append_message(result)
        store.publish(
            "session/witnessed",
            token,
            str(result.id),
            "complete",
            reason="",
        )
        healed = store.state("session/witnessed")
        assert healed["kind"] == "complete", healed
        assert healed["anchor_id"] == str(result.id), healed
    finally:
        owner.kill()
        owner.wait(timeout=10)


# ---------------------------------------------------------------------------
# `acknowledge_many`: the bulk half, and the rules a sweep would break
#
# The operation exists because a gesture means "these" (a sidebar's clear-all,
# the TUI's `/notifications read`), so every test here is about the boundary
# between acknowledging what a surface ENUMERATED and sweeping what it did not.
# ---------------------------------------------------------------------------


def _bulk_store(tmp_path: Path) -> AttentionStore:
    """A store with one conversation published, plus its token."""
    store = AttentionStore(tmp_path / "attention.db")
    store.publish("session/a", str(uuid.uuid4()), "anchor-a", "complete")
    return store


def test_a_bulk_receipt_reports_a_verdict_per_item_in_input_order(tmp_path: Path) -> None:
    store = AttentionStore(tmp_path / "attention.db")
    token = str(uuid.uuid4())
    store.publish("session/a", token, "anchor-a", "complete")

    results = store.acknowledge_many(
        [
            ("session/a", token),
            ("session/b", str(uuid.uuid4())),
            ("session/c", token),
        ]
    )

    assert [result["status"] for result in results] == ["read", "unknown", "unknown"]
    assert [result["conversation_id"] for result in results] == [
        "session/a",
        "session/b",
        "session/c",
    ]
    # Only a `read` item carries a state, and it is the store's own post-write
    # state -- the same dict the list route publishes for that row.
    assert results[0]["state"]["unseen"] is False
    assert results[0]["state"]["completion_token"] == token
    assert results[1]["state"] is None and results[2]["state"] is None
    assert store.state("session/a")["unseen"] is False


def test_a_superseded_item_in_a_batch_leaves_that_conversation_unread(tmp_path: Path) -> None:
    """R1 at the store layer: the batch is token-bound, so a newer completion wins.

    The conversation completed twice between the caller's render and its click.
    The token it holds is real and no longer current, so nothing is written and
    no state is returned -- the caller must re-read the token that is current.
    """
    store = AttentionStore(tmp_path / "attention.db")
    observed = str(uuid.uuid4())
    store.publish("session/a", observed, "anchor-1", "complete")
    newer = str(uuid.uuid4())
    store.publish("session/a", newer, "anchor-2", "complete")
    settled = str(uuid.uuid4())
    store.publish("session/b", settled, "anchor-b", "complete")

    results = store.acknowledge_many([("session/a", observed), ("session/b", settled)])

    assert [result["status"] for result in results] == ["superseded", "read"]
    assert results[0]["state"] is None
    state = store.state("session/a")
    assert state["unseen"] is True and state["completion_token"] == newer
    assert state["revision"][1] == 0, "a refused receipt must not move the watermark"


def test_a_bulk_receipt_touches_no_delivery_no_mutation_and_no_completion(tmp_path: Path) -> None:
    """R2 and the no-flood rule: reading is not notifying, and not a heal."""
    store = AttentionStore(tmp_path / "attention.db")
    token = str(uuid.uuid4())
    store.publish("session/a", token, "anchor-a", "complete")
    assert store.claim_delivery("session/a", token, "tui") is True
    superseded = str(uuid.uuid4())
    store.publish("session/b", superseded, "anchor-b", "error")
    store.acknowledge("session/b", superseded)
    store.publish("session/b", str(uuid.uuid4()), "anchor-b2", "complete")

    with sqlite3.connect(tmp_path / "attention.db") as conn:
        before = {
            table: conn.execute(f"SELECT * FROM {table} ORDER BY 1").fetchall()
            for table in ("deliveries", "mutations", "supersede_log", "completions")
        }
    revision = store.revision()

    results = store.acknowledge_many([("session/a", token), ("session/b", superseded)])
    assert [result["status"] for result in results] == ["read", "superseded"]

    with sqlite3.connect(tmp_path / "attention.db") as conn:
        after = {
            table: conn.execute(f"SELECT * FROM {table} ORDER BY 1").fetchall()
            for table in ("deliveries", "mutations", "supersede_log", "completions")
        }
    assert after == before, "a read must not notify, heal, or publish anything"
    # `deliveries` in particular: an already-delivered banner stays delivered.
    assert after["deliveries"], "the delivery claim under test was never written"
    # term 3 is the supersede counter, and MAX(sequence) is the publish clock.
    assert store.revision()[0] == revision[0]


def test_a_failed_bulk_batch_writes_nothing_at_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R4: one transaction, so an observer sees all of the batch or none of it.

    The failure is injected INSIDE the batch, after the first receipt has already
    been written in the transaction -- which is precisely the state a per-item
    transaction would have committed. The whole batch must roll back and the
    store must be left exactly as it was.

    THE CALL COUNT CHANGED WITH THE RETRY WRAP, and this is the shape that
    replaced the old one: a mid-batch "database is locked" IS contention, so
    the batch is re-run on a second attempt -- from the FIRST item, because a
    retried write is re-run as a fresh transaction, never resumed -- which dies
    the same way and exhausts the budget as the classified deferral. The
    transaction boundary, which is this test's subject, is unchanged: nothing
    from either attempt is visible afterwards.
    """
    from local_operator.session import attention as attention_module

    store = AttentionStore(tmp_path / "attention.db")
    tokens = {}
    for name in ("a", "b", "c"):
        tokens[name] = str(uuid.uuid4())
        store.publish(f"session/{name}", tokens[name], f"anchor-{name}", "complete")
    before = store.revision()
    original = AttentionStore._state
    calls: list[str] = []

    def exploding_state(conn: sqlite3.Connection, conversation: str) -> dict[str, Any]:
        calls.append(conversation)
        if len(calls) > 1:
            raise sqlite3.OperationalError("database is locked")
        return original(conn, conversation)

    monkeypatch.setattr(AttentionStore, "_state", staticmethod(exploding_state))
    with pytest.raises(attention_module.AttentionWriteDeferred):
        store.acknowledge_many([(f"session/{name}", tokens[name]) for name in ("a", "b", "c")])
    monkeypatch.setattr(AttentionStore, "_state", original)

    assert calls == ["session/a", "session/b", "session/a"], (
        "attempt 1 fails INSIDE its batch (item b raised), and the retry re-enters "
        "at the batch's first item -- receipt a is written in neither attempt"
    )
    assert store.revision() == before
    for name in ("a", "b", "c"):
        assert store.state(f"session/{name}")["unseen"] is True, name


def test_a_bulk_receipt_is_idempotent_and_a_rerun_moves_no_revision(tmp_path: Path) -> None:
    store = _bulk_store(tmp_path)
    token = store.state("session/a")["completion_token"]
    first = store.acknowledge_many([("session/a", token)])
    assert first[0]["status"] == "read"
    revision = store.revision()

    again = store.acknowledge_many([("session/a", token)])
    # Already read is still `read` -- a delayed or duplicate receipt converges --
    # and it moves nothing, which is what makes a re-run free.
    assert again[0]["status"] == "read" and again[0]["state"]["unseen"] is False
    assert store.revision() == revision


def test_a_bulk_receipt_against_a_missing_store_creates_nothing(tmp_path: Path) -> None:
    """An arbitration read must not materialise the database it could not find."""
    store = AttentionStore(tmp_path / "nested" / "attention.db")
    results = store.acknowledge_many([("session/a", str(uuid.uuid4()))])

    assert [result["status"] for result in results] == ["unknown"]
    assert results[0]["state"] is None
    assert not store.path.exists()
    assert not store.path.parent.exists()
    assert store.acknowledge_many([]) == []


def test_duplicate_items_in_one_batch_are_evaluated_in_order(tmp_path: Path) -> None:
    """No dedupe, one policy site: the second item is judged against the first's write."""
    store = AttentionStore(tmp_path / "attention.db")
    older = str(uuid.uuid4())
    store.publish("session/a", older, "anchor-1", "complete")
    newer = str(uuid.uuid4())
    store.publish("session/a", newer, "anchor-2", "complete")

    stale_first = store.acknowledge_many([("session/a", older), ("session/a", newer)])
    assert [result["status"] for result in stale_first] == ["superseded", "read"]
    assert store.state("session/a")["unseen"] is False

    # The other order, on a fresh conversation: the stale token is judged AFTER
    # the conversation became read, which is the already-read arm of the rule --
    # so it is `read`, not `superseded`, and it moves nothing.
    stale = str(uuid.uuid4())
    current = str(uuid.uuid4())
    store.publish("session/b", stale, "anchor-b1", "complete")
    store.publish("session/b", current, "anchor-b2", "complete")
    fresh_first = store.acknowledge_many([("session/b", current), ("session/b", stale)])
    assert [result["status"] for result in fresh_first] == ["read", "read"]
    assert fresh_first[1]["state"]["unseen"] is False


def _batch_call_sites(symbol: str) -> dict[str, list[str]]:
    """Every reference to `symbol`, as ``{file: [outermost def, ...]}``.

    A REFERENCE rather than a call, deliberately: the TUI hands the bound method
    to `asyncio.to_thread` instead of calling it, and a matcher that only saw
    `Call` nodes would have reported that tree as having no batch write in it at
    all -- the exact blind spot a reader of this test would trust it for.

    Source-level on purpose: R9 is a claim about WHO may reach the batch write,
    and the way a claim like that rots is a new caller in a poll or a blur
    handler -- a shape no behavioural test can enumerate, because the test would
    have to know the timer in advance. Read from the syntax tree rather than from
    a grep, so a mention in a comment, a docstring or a string cannot satisfy it.

    Attributed to the OUTERMOST enclosing def, which is the fact that matters
    here: "the desktop route's worker hop" and "the TUI command" are the answers
    R9 wants, while an inner helper's name would say nothing about which surface
    reached the write.
    """
    import ast
    import unicodedata

    import local_operator

    root = Path(local_operator.__file__).parent
    sites: dict[str, list[str]] = {}
    for path in sorted(root.rglob("*.py")):
        source = path.read_text()
        # Sound PEP 3131 prefilter: an ``ast.Attribute`` with ``attr == symbol``
        # cannot exist unless ``symbol`` appears in the NFKC-normalized source.
        if symbol not in source and (
            source.isascii()
            or unicodedata.is_normalized("NFKC", source)
            or symbol not in unicodedata.normalize("NFKC", source)
        ):
            continue
        tree = ast.parse(source, str(path))
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute) and node.attr == symbol
        ]
        if not calls:
            continue
        parents: dict[int, ast.AST] = {}
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                parents[id(child)] = node
        owners: list[str] = []
        for call in calls:
            names: list[str] = []
            node = parents.get(id(call))
            while node is not None:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    names.append(node.name)
                node = parents.get(id(node))
            owners.append(names[-1] if names else "<module>")
        sites[path.relative_to(root).as_posix()] = owners
    return sites


def test_only_a_user_gesture_can_reach_the_batch_operation() -> None:
    """R9: no timer, poll or focus hook may acknowledge anything in bulk.

    A surface that clears marks without being asked is the hazard this whole
    design exists to prevent -- a receipt that moved by itself is a result nobody
    read. The batch operation is therefore reachable from exactly three callers:
    the desktop facade's worker hop (whose own only caller is the HTTP route a
    user's click reaches), the TUI command the user TYPES, and the phone's own
    mark-all tap -- the mobile daemon's bulk route (``POST /api/attention/seen``),
    which only the client's `mark all as read` control reaches. All three are
    gestures; R9 forbids the callers that are NOT (timers, polls, focus hooks),
    and it forbids them by NAME rather than by a wildcard.

    THE MOBILE SITE READS ``build_app``, and that is the AST's honest answer
    rather than a route name: every mobile handler is a nested def inside the
    app factory, so the outermost enclosing def for a call made there is the
    factory itself. That name says less than the other two, and the guard still
    bites there: the map's VALUES are lists, so a second caller inside the
    factory lands as ``["build_app", "build_app"]`` and reddens the equality
    below -- measured by injecting a nested poll that reaches the batch write.
    The entry must therefore be added deliberately; nothing renames it into
    place.

    Driven off the syntax tree, so a call added from `_poll_completion_attention`
    or from a window-blur handler fails here BY NAME, rather than passing because
    the test only knew the old callers.
    """
    import local_operator

    definition = Path(local_operator.__file__).parent / "session" / "attention.py"
    assert "def acknowledge_many(" in definition.read_text(), (
        "the batch operation was renamed or removed; this test's expectations " "describe nothing"
    )
    assert _batch_call_sites("acknowledge_many") == {
        "mobile/daemon.py": ["build_app"],
        "server/utils/desktop_sessions.py": ["acknowledge_attention_many"],
        "tui/app.py": ["_notifications_receipt"],
    }
    assert _batch_call_sites("acknowledge_attention_many") == {
        "server/routes/desktop_sessions.py": ["seen_many"],
    }


# ---------------------------------------------------------------------------
# The republish LADDER, from the boot side and from the journal's side.
#
# `test_attention_lock_contention.py` drives the ladder a deferred PUBLISH arms,
# against a real held lock. The three arms here are the rest of the rule: the boot
# restore arms the same ladder, a marker the product wrote as ineligible is never
# republished, and a rung publishes the journal's LATEST marker rather than the
# token its deferral was about.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_deferred_boot_restore_arms_the_same_ladder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The boot path defers into the ladder, not into a boot that already happened.

    A session starting on a machine whose store is held used to consume its
    one-shot import and set `_attention_restored` whether or not the publish
    landed, so the journalled outcome was left to the NEXT boot -- and a session
    that finishes and idles never boots again. The one-shot stays one-shot (the
    flag is still what makes this a boot import rather than a per-tick retry);
    what changed is that a deferred one now arms the retry.
    """
    from local_operator.paths import config_dir
    from tests.unit.session.test_attention_lock_contention import (
        _HeldWriteLock,
        _shrink_the_budget,
        _shrink_the_ladder,
        _wait_for_store,
    )
    from tests.unit.session.test_session import ScriptedStream, make_session

    _shrink_the_budget(monkeypatch)
    _shrink_the_ladder(monkeypatch, 1.0, 1.0)
    session = make_session(tmp_path, ScriptedStream([]))
    try:
        identity = conversation_identity(session._transcript.directory)
        token = str(uuid.uuid4())
        # The product's own journal shape, appended the way the turn does.
        await session._transcript.append_custom(
            "completion_attention",
            {
                "conversation_id": identity,
                "token": token,
                "anchor": "anchor-from-the-journal",
                "kind": "complete",
                "cause": "",
                "reason": "",
            },
        )
        path = config_dir() / "attention.db"
        AttentionStore(path).publish(identity, str(uuid.uuid4()), "anchor-earlier", "complete")
        holder = _HeldWriteLock(path)
        try:
            with caplog.at_level(logging.WARNING, logger="local_operator.session.session"):
                await session.refresh_attention()
            assert session._attention_restored, "the boot import stays one-shot"
            assert session._attention_republish_due, "a deferred restore must arm the ladder"
            assert "is deferred" in caplog.text, caplog.text
        finally:
            holder.release()
            holder.close()

        state = await _wait_for_store(path, identity, token)
        assert state["anchor_id"] == "anchor-from-the-journal"
        assert state["unseen"] is True
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_an_ineligible_marker_is_never_republished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`eligible: False` is the product saying a turn has nothing to show.

    It is written instead of a completion (a complete turn with no assistant text
    and no delegated child), so republishing one would mint a store row for a turn
    with no result behind it -- a checkmark over nothing. The ladder's answer must
    be "satisfied", and it must cost no store access to say so.
    """
    from local_operator.paths import config_dir
    from tests.unit.session.test_session import ScriptedStream, make_session

    session = make_session(tmp_path, ScriptedStream([]))
    try:
        identity = conversation_identity(session._transcript.directory)
        await session._transcript.append_custom(
            "completion_attention",
            {"conversation_id": identity, "token": str(uuid.uuid4()), "eligible": False},
        )
        attempts: list[tuple[Any, ...]] = []
        monkeypatch.setattr(
            AttentionStore, "publish", lambda *args, **kwargs: attempts.append(args)
        )
        # What a deferral would have left armed.
        session._attention_republish_due = True
        assert await session._republish_journalled_outcome() is True
        assert attempts == [], "an ineligible marker is satisfied, not deferred"
        assert not session._attention_republish_due, "and the latch clears either way"
        path = config_dir() / "attention.db"
        assert AttentionStore(path).state(identity)["completion_token"] is None
        assert not path.exists(), "a satisfied ladder must not even create the store"
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_the_ladder_publishes_the_journals_latest_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rung publishes what the transcript holds NOW, never a token it was armed for.

    The deferral here is turn A's, and turn B journals its own marker before any
    rung fires -- which is what a second turn finishing inside the ladder's window
    does. Publishing A would be a REVIVE: an older completion taking a FRESH
    sequence (so `claim_delivery` would notify about a result the human already
    saw) and sitting on top of B's row, hiding the newer result. Reading the journal
    per rung is what makes that unrepresentable, so this asserts on the rows.
    """
    from local_operator.harness.types import AgentEndEvent
    from local_operator.paths import config_dir
    from tests.unit.session.test_attention_lock_contention import (
        _HeldWriteLock,
        _shrink_the_budget,
        _shrink_the_ladder,
    )
    from tests.unit.session.test_session import ScriptedStream, make_session

    _shrink_the_budget(monkeypatch)
    # Parked rungs: nothing fires until the rung is driven by hand below, so the
    # journal's state at that moment is what the rung acts on.
    _shrink_the_ladder(monkeypatch, 30.0, 30.0)
    session = make_session(tmp_path, ScriptedStream([]))
    try:
        path = config_dir() / "attention.db"
        store = AttentionStore(path)
        identity = "session/sess"
        store.publish(identity, str(uuid.uuid4()), "anchor-earlier", "complete")
        holder = _HeldWriteLock(path)
        try:
            session._attention_outcome = AgentEndEvent(messages=[], error="First failure")
            await session._publish_attention_outcome()
            stale = session._transcript.latest_custom("completion_attention")
            assert stale is not None and session._attention_republish_due
            newest = {
                "conversation_id": identity,
                "token": str(uuid.uuid4()),
                "anchor": "anchor-from-turn-b",
                "kind": "complete",
                "cause": "",
                "reason": "",
            }
            await session._transcript.append_custom("completion_attention", newest)
        finally:
            holder.release()
            holder.close()

        await session._run_attention_republish(0, 0.0)
        state = store.state(identity)
        assert state["completion_token"] == newest["token"]
        assert state["anchor_id"] == "anchor-from-turn-b"
        with closing(sqlite3.connect(path)) as conn:
            rows = conn.execute(
                "SELECT COUNT(*) FROM completions WHERE token=?", (stale["token"],)
            ).fetchone()[0]
        assert rows == 0, "the superseded deferral's token must never be published"
    finally:
        await session.dispose()


# -- the signal-receipt rung (``runtime-signal.json``): the runtime's own word about a SIGTERM --


def _write_receipt(root: Path, session_id: str, pid: int, *, sanction: str = "none", **entry: Any):
    from local_operator.session.runtime import registry

    signal_entry: dict[str, Any] = {
        "name": "SIGTERM",
        "number": 15,
        "at": time.time(),
        "in_flight": True,
        "action": "drain",
        "sender": {"state": "unavailable", "reason": "no-siginfo", "could_be": "same-uid-or-root"},
        "stop_marker": None,
        "sanction": sanction,
    }
    signal_entry.update(entry)
    registry.write_signal_receipt(
        root / "sessions" / session_id,
        {
            "v": 1,
            "kind": "runtime",
            "session_id": session_id,
            "pid": pid,
            "started_at": None,
            "signals": [signal_entry],
            "count": 1,
            "receiver": {},
            "platform": "darwin",
        },
    )


def test_an_unsanctioned_signal_receipt_tells_the_signal_story(tmp_path: Path) -> None:
    from local_operator.session.attention import bootstrap_transcript

    session_id = "sigrcpt1"
    _seed_started(tmp_path, session_id)
    pid = 2**22 + 51
    _write_record(tmp_path, session_id, pid)
    _write_receipt(tmp_path, session_id, pid)
    result = bootstrap_transcript(
        Transcript(tmp_path / "sessions" / session_id), AttentionStore(tmp_path / "a.db")
    )
    assert result is not None
    assert (result[0], result[1]) == ("error", "runtime-shutdown"), result
    assert "SIGTERM received" in result[2], result[2]
    assert "nobody asked for a stop" in result[2], result[2]
    assert "unidentified sender" in result[2], result[2]


def test_a_receipt_for_another_run_is_refused(tmp_path: Path) -> None:
    from local_operator.session.attention import bootstrap_transcript

    session_id = "sigrcpt2"
    _seed_started(tmp_path, session_id)
    _write_record(tmp_path, session_id, 2**22 + 61)
    _write_receipt(tmp_path, session_id, 2**22 + 99)  # an EARLIER run's signal
    result = bootstrap_transcript(
        Transcript(tmp_path / "sessions" / session_id), AttentionStore(tmp_path / "b.db")
    )
    assert result is not None
    assert (result[0], result[1]) == ("error", "runtime-killed"), result
    assert "SIGTERM received" not in result[2]


def test_a_covering_marker_outranks_the_receipt(tmp_path: Path) -> None:
    from local_operator.session.attention import bootstrap_transcript

    session_id = "sigrcpt3"
    _seed_started(tmp_path, session_id)
    pid = 2**22 + 71
    _write_record(tmp_path, session_id, pid)
    _write_stop_marker(tmp_path, session_id, pid=pid, started_at=None, rung="sigterm")
    _write_receipt(tmp_path, session_id, pid, sanction="marker")
    result = bootstrap_transcript(
        Transcript(tmp_path / "sessions" / session_id), AttentionStore(tmp_path / "c.db")
    )
    assert result is not None
    assert (result[0], result[1]) == ("interrupted", "user-stop"), result


def test_a_corroborated_deliberate_stop_outranks_an_unattributed_receipt(tmp_path: Path) -> None:
    """The wake index's own ``stopped_at`` must beat a receipt (agent review round 1, MINOR 2).

    A ladder stop whose marker WRITE failed (``_write_stop_marker`` swallows the
    ``OSError``) but whose ``_park_wakes`` stamp landed leaves exactly this pair: a
    receipt saying "a signal arrived that no marker explained" and a durable stop
    stamp saying the session was stopped. The corroboration is the stronger evidence
    — it is a record of a stop, where the receipt is only a record of a signal — so
    the row must stay ``interrupted``/``user-stop``. Ordering the receipt above it
    was this rung's own regression.
    """
    from local_operator.session.attention import bootstrap_transcript
    from local_operator.wakes import store as wake_store

    session_id = "stoppedrcpt"
    _seed_started(tmp_path, session_id)
    _write_record(tmp_path, session_id, 2**22 + 77)
    _write_receipt(tmp_path, session_id, 2**22 + 77)
    wake_store.write_entry(
        tmp_path,
        session_id,
        cwd="/tmp",
        schedules=[{"id": "w1", "message": "m", "every_ms": 60000, "next_due_at": 1}],
        preserve={"stopped_at": int(time.time() * 1000)},
    )
    result = bootstrap_transcript(
        Transcript(tmp_path / "sessions" / session_id), AttentionStore(tmp_path / "d.db")
    )
    assert result is not None
    assert (result[0], result[1]) == ("interrupted", "user-stop"), result
    assert "SIGTERM received" not in result[2], result[2]


# ---------------------------------------------------------------------------
# Incremental delta-invalidation for AttentionStore._SNAPSHOT_CACHE
# ---------------------------------------------------------------------------


def _spy_states_on_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> list[list[str]]:
    queried: list[list[str]] = []
    real_states_on = AttentionStore._states_on

    def spy(
        conn: sqlite3.Connection, identities: list[str], **kwargs: Any
    ) -> dict[str, dict[str, Any]]:
        if not kwargs.get("current_schema"):
            queried.append(list(identities))
        return real_states_on(conn, identities, **kwargs)

    monkeypatch.setattr(AttentionStore, "_states_on", staticmethod(spy))
    return queried


def test_snapshot_cache_incremental_publish_queries_only_dirty_conversation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Publishing 1 completion on a 200-conversation store re-queries ONLY that
    1 conversation (and first completion on a cached ``None`` sentinel re-queries
    ONLY that sentinel)."""
    from local_operator.session.attention import close_read_cache

    db_path = tmp_path / "attention.db"
    store = AttentionStore(db_path)
    try:
        all_ids = [f"conv/{i:03d}" for i in range(200)]
        tokens: dict[str, str] = {}
        for cid in all_ids:
            tok = str(uuid.uuid4())
            tokens[cid] = tok
            store.publish(cid, tok, f"anc-{cid}", "complete")

        queried = _spy_states_on_batches(monkeypatch)
        query_set = [*all_ids, "conv/missing"]

        initial = store.state_many(query_set)
        assert len(queried) == 1 and len(queried[0]) == 201
        assert initial["conv/missing"]["unseen"] is False

        # Publish 1 new completion on conv/042 -> ONLY conv/042 is queried.
        new_tok = str(uuid.uuid4())
        store.publish("conv/042", new_tok, "anc-042-v2", "complete", human_at_ms=1_700_000_001_000)
        after_one = store.state_many(query_set)
        assert queried[-1] == ["conv/042"]
        assert after_one["conv/042"]["completion_token"] == new_tok
        assert after_one["conv/042"]["anchor_id"] == "anc-042-v2"
        assert after_one["conv/042"]["human_unread"] is not None
        assert after_one["conv/000"]["completion_token"] == tokens["conv/000"]
        assert after_one["conv/199"]["completion_token"] == tokens["conv/199"]

        # First completion on previously-cached None sentinel conv/missing -> ONLY conv/missing.
        missing_tok = str(uuid.uuid4())
        store.publish("conv/missing", missing_tok, "anc-missing", "complete")
        after_missing = store.state_many(query_set)
        assert queried[-1] == ["conv/missing"]
        assert after_missing["conv/missing"]["unseen"] is True
        assert after_missing["conv/missing"]["completion_token"] == missing_tok
    finally:
        store.close()
        close_read_cache(db_path)


def test_snapshot_cache_incremental_supersede_evicts_only_healed_conversation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An in-place provisional supersede heal evicts ONLY the healed conversation
    via ``supersede_log`` instead of flushing all cached sessions."""
    from local_operator.session.attention import close_read_cache, provisional_anchor

    db_path = tmp_path / "attention.db"
    store = AttentionStore(db_path)
    try:
        all_ids = [f"conv/{i:02d}" for i in range(50)]
        healed_tok = str(uuid.uuid4())
        for cid in all_ids:
            if cid == "conv/17":
                store.publish(cid, healed_tok, provisional_anchor(healed_tok), "complete")
            else:
                store.publish(cid, str(uuid.uuid4()), f"anc-{cid}", "complete")

        queried = _spy_states_on_batches(monkeypatch)
        warm = store.state_many(all_ids)
        assert len(queried) == 1 and len(queried[0]) == 50
        assert warm["conv/17"]["anchor_id"] == provisional_anchor(healed_tok)

        # Supersede conv/17 in place -> moves mutations.supersedes + supersede_log only.
        store.publish("conv/17", healed_tok, "real-anchor-17", "complete")
        after_heal = store.state_many(all_ids)
        assert queried[-1] == ["conv/17"]
        assert after_heal["conv/17"]["anchor_id"] == "real-anchor-17"
        assert after_heal["conv/00"]["anchor_id"] == "anc-conv/00"
        assert after_heal["conv/49"]["anchor_id"] == "anc-conv/49"
    finally:
        store.close()
        close_read_cache(db_path)


def test_snapshot_cache_supersede_log_overflow_falls_back_to_full_flush(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """More than ``_SUPERSEDE_LOG_RETENTION`` (256) supersedes between reads
    falls back cleanly to a full flush (zero stale reads), then resumes
    incremental invalidation on subsequent supersedes."""
    from local_operator.session.attention import (
        _SUPERSEDE_LOG_RETENTION,
        close_read_cache,
        provisional_anchor,
    )

    db_path = tmp_path / "attention.db"
    store = AttentionStore(db_path)
    try:
        all_ids = [f"conv/{i:02d}" for i in range(30)]
        prov_tokens: list[tuple[str, str]] = []
        # Seed 30 conversations, with > 256 provisional tokens across them.
        for idx in range(_SUPERSEDE_LOG_RETENTION + 6):
            cid = all_ids[idx % len(all_ids)]
            tok = str(uuid.uuid4())
            prov_tokens.append((cid, tok))
            store.publish(cid, tok, provisional_anchor(tok), "complete")

        queried = _spy_states_on_batches(monkeypatch)
        _ = store.state_many(all_ids)
        assert len(queried) == 1 and len(queried[0]) == 30

        # Perform _SUPERSEDE_LOG_RETENTION + 5 supersedes (exceeding 256 retention).
        for idx in range(_SUPERSEDE_LOG_RETENTION + 5):
            cid, tok = prov_tokens[idx]
            store.publish(cid, tok, f"healed-{idx}", "complete")

        after_overflow = store.state_many(all_ids)
        # Must full-flush all 30 identities (never silently miss pruned entries).
        assert len(queried) == 2 and len(queried[-1]) == 30
        last_cid, _ = prov_tokens[_SUPERSEDE_LOG_RETENTION + 4]
        assert after_overflow[last_cid]["anchor_id"] == f"healed-{_SUPERSEDE_LOG_RETENTION + 4}"

        # Next single supersede resumes incremental 1-identity invalidation.
        extra_cid, extra_tok = prov_tokens[_SUPERSEDE_LOG_RETENTION + 5]
        store.publish(extra_cid, extra_tok, "healed-after-reset", "complete")
        after_one_more = store.state_many(all_ids)
        assert queried[-1] == [extra_cid]
        assert after_one_more[extra_cid]["anchor_id"] == "healed-after-reset"
    finally:
        store.close()
        close_read_cache(db_path)


def test_snapshot_cache_incremental_acknowledge_in_process_and_external(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both in-process ``acknowledge()`` and external SQLite ``receipts`` updates
    evict ONLY the acknowledged conversation; external receipt deletion (sum_ack
    decrease) triggers a safe full flush."""
    from local_operator.session.attention import close_read_cache

    db_path = tmp_path / "attention.db"
    store = AttentionStore(db_path)
    try:
        all_ids = [f"conv/{i:02d}" for i in range(50)]
        tokens: dict[str, str] = {}
        for cid in all_ids:
            tok = str(uuid.uuid4())
            tokens[cid] = tok
            store.publish(cid, tok, f"anc-{cid}", "complete")

        queried = _spy_states_on_batches(monkeypatch)
        warm = store.state_many(all_ids)
        assert len(queried) == 1 and len(queried[0]) == 50
        assert warm["conv/05"]["unseen"] is True
        assert warm["conv/12"]["unseen"] is True

        # 1. In-process acknowledge -> only conv/05 is re-queried.
        store.acknowledge("conv/05", tokens["conv/05"])
        after_inproc = store.state_many(all_ids)
        assert queried[-1] == ["conv/05"]
        assert after_inproc["conv/05"]["unseen"] is False
        assert after_inproc["conv/12"]["unseen"] is True

        # 2. External SQLite receipts upsert for conv/12 -> only conv/12 is re-queried.
        seq_12 = warm["conv/12"]["revision"][0]
        with closing(sqlite3.connect(str(db_path))) as ext:
            ext.execute(
                "INSERT INTO receipts(conversation, acknowledged) VALUES(?, ?) "
                "ON CONFLICT(conversation) DO UPDATE SET acknowledged = excluded.acknowledged",
                ("conv/12", seq_12),
            )
            ext.commit()
        after_ext = store.state_many(all_ids)
        assert queried[-1] == ["conv/12"]
        assert after_ext["conv/12"]["unseen"] is False
        assert after_ext["conv/05"]["unseen"] is False
        assert after_ext["conv/00"]["unseen"] is True

        # 3. External receipt deletion lowers sum_ack -> safe full flush restores unseen=True.
        with closing(sqlite3.connect(str(db_path))) as ext:
            ext.execute("DELETE FROM receipts WHERE conversation = ?", ("conv/05",))
            ext.commit()
        after_del = store.state_many(all_ids)
        assert len(queried[-1]) == 50
        assert after_del["conv/05"]["unseen"] is True
        assert after_del["conv/12"]["unseen"] is False
    finally:
        store.close()
        close_read_cache(db_path)


def test_snapshot_cache_compaction_preserves_cached_heads_with_zero_flush(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``compact_completions()`` preserves latest and latest human-unread heads
    and keeps cached ``state_many`` hits valid with zero full flush."""
    from local_operator.session.attention import close_read_cache

    db_path = tmp_path / "attention.db"
    store = AttentionStore(db_path)
    try:
        all_ids = [f"conv/{i:02d}" for i in range(30)]
        for cid in all_ids:
            # Older human completion, superseded background completions, and latest completion.
            store.publish(cid, str(uuid.uuid4()), f"h1-{cid}", "complete", human_at_ms=1000)
            store.publish(cid, str(uuid.uuid4()), f"bg1-{cid}", "complete", human_at_ms=0)
            store.publish(cid, str(uuid.uuid4()), f"h2-{cid}", "complete", human_at_ms=2000)
            store.publish(cid, str(uuid.uuid4()), f"bg2-{cid}", "complete", human_at_ms=0)

        queried = _spy_states_on_batches(monkeypatch)
        before = store.state_many(all_ids)
        assert len(queried) == 1 and len(queried[0]) == 30

        deleted = store.compact_completions(keep_tail_sequences=5)
        assert deleted > 0

        # Zero _states_on queries after compaction!
        after_cached = store.state_many(all_ids)
        assert len(queried) == 1
        assert after_cached == before

        # Cross-check against a cold uncached read after compaction: bit-identical!
        close_read_cache(db_path)
        after_cold = store.state_many(all_ids)
        assert after_cold == before
    finally:
        store.close()
        close_read_cache(db_path)


def test_snapshot_cache_invalidates_on_same_inode_rebuild_and_read_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Triple defense against Linux ext4/tmpfs inode reuse on unlink+recreate:
    1) RO read ``sqlite3.Error`` drops the cached snapshot entry;
    2) ``_connect()`` fresh ``_create_schema`` drops any prior cached entry;
    3) ``head_token`` mismatch detects silent external same-inode rebuilds even
       when ``(inode_pair, schema_version, revision)`` collide identically."""
    from local_operator.session import attention as attn_mod
    from local_operator.session.attention import close_read_cache

    db_path = tmp_path / "attention.db"
    path_key = os.path.abspath(os.fspath(db_path))
    store = AttentionStore(db_path)
    # Simulate Linux ext4/tmpfs reusing the exact same (st_dev, st_ino) after unlink+recreate.
    monkeypatch.setattr(AttentionStore, "_stat_inode_pair", lambda self: (1, 1))
    try:
        tok_1 = str(uuid.uuid4())
        store.publish("conv/a", tok_1, "anc-1", "complete")
        s1 = store.state_many(["conv/a"])
        assert s1["conv/a"]["completion_token"] == tok_1
        assert path_key in attn_mod._SNAPSHOT_CACHE

        # Defense 1: DB error during RO read drops cached entry before re-raising.
        with closing(sqlite3.connect(str(db_path))) as bad:
            bad.execute("DROP TABLE completions")
            bad.commit()
        with pytest.raises(sqlite3.Error):
            store.state_many(["conv/a"])
        assert path_key not in attn_mod._SNAPSHOT_CACHE

        # Re-seed and warm cache at revision (1, 0, 0) on same constant inode (1, 1).
        for suffix in ("", "-wal", "-shm"):
            Path(f"{db_path}{suffix}").unlink(missing_ok=True)
        tok_2 = str(uuid.uuid4())
        store.publish("conv/a", tok_2, "anc-2", "complete")
        s2 = store.state_many(["conv/a"])
        assert s2["conv/a"]["completion_token"] == tok_2
        assert path_key in attn_mod._SNAPSHOT_CACHE

        # Defense 2: Unlink + recreate via AttentionStore._connect() drops cache immediately
        # even with identical (inode_pair, schema_version, revision == (1, 0, 0)).
        for suffix in ("", "-wal", "-shm"):
            Path(f"{db_path}{suffix}").unlink(missing_ok=True)
        tok_3 = str(uuid.uuid4())
        store.publish("conv/a", tok_3, "anc-3", "complete")
        s3 = store.state_many(["conv/a"])
        assert s3["conv/a"]["completion_token"] == tok_3

        # Defense 3: Silent external raw SQLite rebuild (NO read error, NO AttentionStore._connect!)
        # colliding on (inode_pair=(1,1), schema_version, revision=(1,0,0)).
        schema_sql_rows = []
        with closing(sqlite3.connect(str(db_path))) as src:
            schema_sql_rows = [
                row[0]
                for row in src.execute(
                    "SELECT sql FROM sqlite_master "
                    "WHERE sql IS NOT NULL AND name != 'sqlite_sequence' ORDER BY rowid"
                ).fetchall()
            ]
        for suffix in ("", "-wal", "-shm"):
            Path(f"{db_path}{suffix}").unlink(missing_ok=True)
        tok_4 = str(uuid.uuid4())
        with closing(sqlite3.connect(str(db_path))) as ext:
            for stmt in schema_sql_rows:
                ext.execute(stmt)
            ext.execute(
                "INSERT INTO completions(conversation, token, anchor, kind) "
                "VALUES ('conv/a', ?, 'anc-4', 'complete')",
                (tok_4,),
            )
            ext.commit()
        s4 = store.state_many(["conv/a"])
        assert s4["conv/a"]["completion_token"] == tok_4
        assert s4["conv/a"]["anchor_id"] == "anc-4"

        # Defense 3b: Silent external rebuild colliding on max_seq=1 with higher sum_ack=1.
        for suffix in ("", "-wal", "-shm"):
            Path(f"{db_path}{suffix}").unlink(missing_ok=True)
        tok_5 = str(uuid.uuid4())
        with closing(sqlite3.connect(str(db_path))) as ext:
            for stmt in schema_sql_rows:
                ext.execute(stmt)
            ext.execute(
                "INSERT INTO completions(conversation, token, anchor, kind) "
                "VALUES ('conv/a', ?, 'anc-5', 'complete')",
                (tok_5,),
            )
            ext.execute("INSERT INTO receipts(conversation, acknowledged) VALUES ('conv/a', 1)")
            ext.commit()
        s5 = store.state_many(["conv/a"])
        assert s5["conv/a"]["completion_token"] == tok_5
        assert s5["conv/a"]["unseen"] is False
    finally:
        store.close()
        close_read_cache(db_path)
