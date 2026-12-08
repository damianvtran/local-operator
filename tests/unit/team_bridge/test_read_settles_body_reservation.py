"""A pending body reservation is settled when its message was read in-session.

One mention used to bill two turns. A card that reaches a session mid-turn is read
by THAT turn (``channel_thread`` / ``channel_history``, then a reply); the body
follow-up queued behind the turn then served the same, already answered message
again in a turn of its own. The reservation is now retired as ``read_in_session``
the moment a read returns the screened body, and ONLY for that exact row.

Real store, real tool path (``execute_bridge`` over a fake hub); nothing mocked
except the hub and the fence gates every neighbouring tool test opens.

Pinned here:

* T1  a read with a non-null body retires the row; no second turn can claim it;
* T2  an unread row stays pending and is served exactly once;
* T3  a null (unadmitted) body settles nothing;
* T4  the exact (owner, conversation, message, session, generation) only, and
      only after the card was posted, and only for the screened text;
* T5  both race orders: a live claim wins (no-op), a settle wins (nothing to claim);
* T6  negative control: without the settle call T1's row stays pending.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, cast

import pytest

from local_operator.team_bridge import host as host_mod
from local_operator.team_bridge import tool as tool_mod
from local_operator.team_bridge.client import TeamBridgeClient
from local_operator.team_bridge.pending_turn import PendingTurn
from local_operator.team_bridge.store import (
    BODY_TERMINAL_CODES,
    OwnerReceipt,
    Store,
    state_db_path,
)
from local_operator.team_bridge.tool import BridgeRuntime, body_digest, execute_bridge
from tests.unit.team_bridge.test_channel_own_body_readback import (
    CONV,
    TENANT,
    THEM,
    FakeHub,
)
from tests.unit.team_bridge.test_channel_tool import _owner

SESSION = "sess_1"
OTHER_CONV = "bcv_other999"
FINGERPRINT = "aa11" * 16
CLAIM = "-".join(("turn", "claim", "a"))


@pytest.fixture(autouse=True)
def _gates_open(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(host_mod, "owner_fence_refusal", lambda runtime: None)
    monkeypatch.setattr(host_mod, "outbound_tool_fence", lambda runtime: None)
    monkeypatch.setattr(host_mod, "admission_refusal", lambda runtime, *, is_read=False: None)


def _store(root: Path) -> Store:
    store = Store(root)
    store.commit_enrollment(
        _owner(), OwnerReceipt("bridge_consent_v1", "ref-1"), cos_session_id=SESSION
    )
    return store


def _runtime(hub: FakeHub, root: Path, session: str = SESSION) -> BridgeRuntime:
    return BridgeRuntime(
        client=cast(TeamBridgeClient, hub),
        config_dir=root,
        tenant_id=TENANT,
        owner=_owner(),
        session_id=session,
    )


def _admit(
    hub: FakeHub,
    store: Store,
    text: str,
    *,
    seq: int,
    designated: str = SESSION,
    conversation: str = CONV,
    card: bool = True,
    admitted: bool = True,
    digest: str | None = None,
    routed: str | None = None,
) -> str:
    """One admitted message: hub row, reservation, and (by default) its posted card."""

    message_id = hub.add(THEM, text)
    if admitted:
        hub.admitted.add(message_id)
    assert store.record_body_reservation(
        _owner(),
        conversation_id=conversation,
        message_id=message_id,
        conversation_seq=seq,
        mention=True,
        body_sha256=digest or body_digest(text),
        screening_fingerprint=FINGERPRINT,
        policy_epoch=3,
        consent_version="bridge_consent_v1",
        designated_session=designated,
        now=time.time(),
        routed_session=routed,
    )
    if card:
        assert store.mark_body_card_posted(_owner(), conversation, message_id, now=time.time())
    return message_id


def _row(store: Store, message_id: str, conversation: str = CONV) -> dict[str, Any]:
    row = store.body_reservation(_owner(), conversation, message_id)
    assert row is not None
    return row


def _pending(store: Store, session: str = SESSION) -> dict[str, Any] | None:
    return store.pending_body_reservation_for(_owner(), session)


async def _read(runtime: BridgeRuntime, op: str, message_id: str) -> dict[str, Any]:
    args: dict[str, Any] = {"op": op, "channel_id": CONV}
    args.update({"limit": 20} if op == "channel_history" else {"thread_root_id": message_id})
    outcome = await execute_bridge(runtime, args)
    assert outcome["ok"] is True, outcome
    return cast(dict[str, Any], json.loads(outcome["content"].split("\n\n", 1)[1]))


def _claim(store: Store, message_id: str, *, ttl: float = 300, now: float | None = None) -> bool:
    return store.claim_body_reservation(
        _owner(),
        conversation_id=CONV,
        message_id=message_id,
        claim_token=CLAIM,
        turn_token="turn-a",
        now=time.time() if now is None else now,
        ttl=ttl,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("op", ["channel_thread", "channel_history"])
async def test_t1_reading_the_body_retires_the_card_reservation(tmp_path: Path, op: str) -> None:
    hub, store = FakeHub(), _store(tmp_path)
    message = _admit(hub, store, "please review the Q3 plan", seq=1)
    assert _pending(store) is not None  # the card is out and the body is owed

    await _read(_runtime(hub, tmp_path), op, message)

    row = _row(store, message)
    assert (row["state"], row["terminal_code"]) == ("retired", "read_in_session")
    assert row["claim_token"] is None and row["completed_entry_id"] is None
    assert _pending(store) is None  # nothing left for a follow-up turn to open
    assert "read_in_session" in BODY_TERMINAL_CODES
    assert _claim(store, message) is False  # and nothing can claim it by hand either


@pytest.mark.asyncio
async def test_t2_an_unread_card_still_gets_exactly_one_body_turn(tmp_path: Path) -> None:
    hub, store = FakeHub(), _store(tmp_path)
    read_msg = _admit(hub, store, "read in the busy turn", seq=1)
    unread = _admit(hub, store, "card seen, body never read", seq=2)
    # A page that returns ONLY the first message's body (the second stays on the
    # hub's next page): reading one row must leave the other owed.
    hub.rows = hub.rows[:1]

    await _read(_runtime(hub, tmp_path), "channel_history", read_msg)

    assert _row(store, read_msg)["terminal_code"] == "read_in_session"
    pending = _pending(store)
    assert pending is not None and pending["message_id"] == unread
    # The existing behaviour is untouched: one claim, one completion, then nothing.
    assert _claim(store, unread)
    assert _claim(store, unread) is False
    assert store.complete_body_reservation(
        _owner(),
        conversation_id=CONV,
        message_id=unread,
        claim_token=CLAIM,
        entry_id="entry_1",
        now=time.time(),
    )
    assert _row(store, unread)["state"] == "completed"
    assert _pending(store) is None


@pytest.mark.asyncio
async def test_t3_a_null_body_settles_nothing(tmp_path: Path) -> None:
    hub, store = FakeHub(), _store(tmp_path)
    message = _admit(hub, store, "held back by the hub", seq=1, admitted=False)

    page = await _read(_runtime(hub, tmp_path), "channel_history", message)

    assert page["messages"][0]["body"] is None
    row = _row(store, message)
    assert (row["state"], row["terminal_code"]) == ("pending", None)
    assert _pending(store) is not None


@pytest.mark.asyncio
async def test_t4_only_the_exact_row_is_settled(tmp_path: Path) -> None:
    hub, store = FakeHub(), _store(tmp_path)
    read_msg = _admit(hub, store, "read me", seq=1)
    sibling = _admit(hub, store, "same conversation, not read", seq=2, admitted=False)
    other_session = _admit(hub, store, "someone else's row", seq=3, designated="sess_other")
    routed_away = _admit(hub, store, "routed to a task session", seq=4, routed="sess_task")
    no_card = _admit(hub, store, "card not out yet", seq=5, card=False)
    altered = _admit(hub, store, "text differs from screened", seq=6, digest="f" * 64)
    other_conv = _admit(hub, store, "other conversation", seq=7, conversation=OTHER_CONV)
    old_generation = _admit(hub, store, "an older generation", seq=8)
    with sqlite3.connect(state_db_path(store.config_dir)) as conn:
        conn.execute(
            "UPDATE body_reservations SET enrollment_generation = 0 WHERE message_id = ?",
            (old_generation,),
        )
    # Everything but ``sibling`` is returned non-null by the hub, so only the
    # row's OWN predicates keep the others pending.
    for message_id in (other_session, routed_away, no_card, altered, other_conv, old_generation):
        hub.admitted.add(message_id)

    await _read(_runtime(hub, tmp_path), "channel_history", read_msg)

    assert _row(store, read_msg)["terminal_code"] == "read_in_session"
    for untouched, conversation in (
        (sibling, CONV),
        (other_session, CONV),
        (routed_away, CONV),
        (no_card, CONV),
        (altered, CONV),
        (other_conv, OTHER_CONV),
        (old_generation, CONV),
    ):
        row = _row(store, untouched, conversation)
        assert (row["state"], row["terminal_code"]) == ("pending", None), untouched
    # The other session's and the routed-away row are still served to THEIR session.
    assert _pending(store, "sess_other") is not None
    assert _pending(store, "sess_task") is not None


@pytest.mark.asyncio
async def test_t4b_a_routed_session_settles_the_row_it_serves(tmp_path: Path) -> None:
    hub, store = FakeHub(), _store(tmp_path)
    message = _admit(hub, store, "routed to the task session", seq=1, routed="sess_task")

    await _read(_runtime(hub, tmp_path, "sess_task"), "channel_history", message)

    assert _row(store, message)["terminal_code"] == "read_in_session"


@pytest.mark.asyncio
async def test_t5_a_live_claim_wins_and_the_read_is_a_no_op(tmp_path: Path) -> None:
    hub, store = FakeHub(), _store(tmp_path)
    message = _admit(hub, store, "body turn claimed first", seq=1)
    assert _claim(store, message)

    await _read(_runtime(hub, tmp_path), "channel_history", message)

    row = _row(store, message)
    assert (row["state"], row["claim_token"]) == ("claimed", CLAIM)
    assert store.complete_body_reservation(
        _owner(),
        conversation_id=CONV,
        message_id=message,
        claim_token=CLAIM,
        entry_id="entry_1",
        now=time.time(),
    )
    assert _row(store, message)["state"] == "completed"


@pytest.mark.asyncio
async def test_t5_an_expired_claim_is_settled_like_a_pending_row(tmp_path: Path) -> None:
    hub, store = FakeHub(), _store(tmp_path)
    message = _admit(hub, store, "the claiming turn died", seq=1)
    assert _claim(store, message, ttl=1, now=time.time() - 3600)

    await _read(_runtime(hub, tmp_path), "channel_history", message)

    assert _row(store, message)["terminal_code"] == "read_in_session"


@pytest.mark.asyncio
async def test_t5_a_settle_that_wins_leaves_the_body_turn_nothing_to_claim(tmp_path: Path) -> None:
    hub, store = FakeHub(), _store(tmp_path)
    message = _admit(hub, store, "settled before the body turn", seq=1)
    row_before = _pending(store)
    assert row_before is not None  # the body turn had already SELECTED this row

    await _read(_runtime(hub, tmp_path), "channel_history", message)

    # Its claim CAS now fails cleanly (no error, no double serve) ...
    assert _claim(store, message) is False
    assert _row(store, message)["terminal_code"] == "read_in_session"
    # ... and the real turn-opening path opens nothing.
    from local_operator.team_bridge.request_body import BodyBudget

    async def fetch(_conversation: str, _message: str) -> None:
        raise AssertionError("no body may be fetched for a settled row")

    turn = PendingTurn(_owner(), SESSION, config_dir=tmp_path)
    assert (
        await turn.open(
            budget=BodyBudget(available_bytes=100_000, measured_from="test budget"), fetch=fetch
        )
        is False
    )
    # A second read is idempotent.
    await _read(_runtime(hub, tmp_path), "channel_history", message)
    assert _row(store, message)["terminal_code"] == "read_in_session"


@pytest.mark.asyncio
async def test_t6_negative_control_without_the_settle_call_the_row_stays_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def removed(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(tool_mod, "_settle_read_bodies", removed)
    hub, store = FakeHub(), _store(tmp_path)
    message = _admit(hub, store, "the original double-turn", seq=1)

    await _read(_runtime(hub, tmp_path), "channel_thread", message)

    # This is exactly the pre-fix behaviour T1 rejects: the answered message is
    # still owed a body turn.
    assert _row(store, message)["state"] == "pending"
    assert _pending(store) is not None


@pytest.mark.asyncio
async def test_a_store_that_cannot_settle_never_fails_the_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_args: Any, **_kwargs: Any) -> list[str]:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(Store, "settle_read_body_reservations", broken)
    hub, store = FakeHub(), _store(tmp_path)
    message = _admit(hub, store, "locked store", seq=1)

    page = await _read(_runtime(hub, tmp_path), "channel_history", message)

    assert page["messages"][0]["body"] == "locked store"
    assert _row(store, message)["state"] == "pending"  # a second turn is the safe failure
