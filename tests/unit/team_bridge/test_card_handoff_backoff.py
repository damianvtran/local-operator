"""Retry timing of owed Bridge cards: one silent session must not hold up the others.

The connector awaits hand-offs one at a time in its only loop, and a session that
does not answer blocks an attempt for about 32 s. The store is real (a disposable
file); ``deliver`` is a stub, because only the schedule is under test here.
"""

from __future__ import annotations

import asyncio

import pytest

from local_operator.team_bridge.connector import coalesce
from local_operator.team_bridge.store import Store, StoreRefused
from tests.unit.team_bridge import test_card_handoff_idempotency as cards
from tests.unit.team_bridge import test_conversation_delivery as rig

SLOW, FAST = "sess_slow", "sess_fast"


@pytest.fixture
def bench(tmp_path):
    owner = rig._owner("a", 1)
    config_dir = tmp_path / "a"
    config_dir.mkdir()
    rig._enroll(config_dir, owner, "sess_a")
    coalescer = coalesce.WakeCoalescer(window_s=3.0)
    silent = {SLOW}
    sent: list[tuple[str, str]] = []

    def put(name: str, session: str, *, now: float, seq: int = 1, thread: str | None = None, **kw):
        metadata = cards._metadata(f"bcmsg_{name}", seq)
        metadata = coalesce.replace(metadata, thread_root_id=thread)
        coalescer.enqueue(
            owner,
            metadata,
            ref_key=f"ref-{name}",
            session_id=session,
            config_dir=config_dir,
            now=now,
            **kw,
        )

    async def deliver(_owner, metadata, *, session_id, config_dir):
        sent.append((session_id, metadata.message_id.removeprefix("bcmsg_")))
        if session_id in silent:
            raise StoreRefused("card_unconfirmed")
        return "ok"

    def flush(now: float) -> list[tuple[str, str]]:
        sent.clear()
        asyncio.run(coalescer.flush_due(deliver=deliver, now=now))
        return list(sent)

    return coalescer, put, flush, silent, (owner, config_dir)


def test_a_silent_recipient_is_retried_on_a_doubling_capped_schedule(bench):
    coalescer, put, flush, silent, _store = bench
    put("aaaaaaaa", SLOW, now=1000.0)
    now, waits = 1000.0, []
    for _ in range(8):
        assert flush(now) == [(SLOW, "aaaaaaaa")]
        wait = coalescer.seconds_until_due(now=now)
        assert wait is not None
        waits.append(round(wait))
        assert flush(now + wait - 1) == [], "nothing is tried inside the wait"
        now += wait + 1
    assert waits == [30, 60, 120, 240, 300, 300, 300, 300]
    # At the cap the card is still owed and still sent; the first answer ends it.
    silent.clear()
    assert flush(now) == [(SLOW, "aaaaaaaa")]
    assert coalescer.pending_keys() == [] and coalescer._unresponsive == {}


def test_a_silent_recipient_costs_other_recipients_at_most_one_attempt(bench):
    _coalescer, put, flush, _silent, _store = bench
    put("aaaaaaaa", SLOW, now=1000.0, thread="t1")
    put("bbbbbbbb", SLOW, now=1000.0, thread="t2")
    # First contact: the second card for the same session is not tried in this pass.
    assert flush(1000.0) == [(SLOW, "aaaaaaaa")]
    # A new card for it waits too, and another session's card goes out at once.
    put("cccccccc", SLOW, now=1001.0, thread="t3", dwell_s=0)
    put("dddddddd", FAST, now=1001.0)
    assert flush(1001.0) == [(FAST, "dddddddd")]
    # When the wait is over, the answering session is served first.
    put("eeeeeeee", FAST, now=1100.0)
    sent = flush(1100.0)
    assert sent[0] == (FAST, "eeeeeeee")
    assert [session for session, _ in sent].count(SLOW) == 1


def test_a_mention_does_not_cancel_the_wait(bench):
    _coalescer, put, flush, _silent, _store = bench
    put("aaaaaaaa", SLOW, now=1000.0)
    assert flush(1000.0)
    put("bbbbbbbb", SLOW, now=1002.0, seq=2, dwell_s=0)
    assert flush(1005.0) == []


def test_an_answer_releases_every_waiting_card_of_that_recipient(bench):
    _coalescer, put, flush, silent, _store = bench
    put("aaaaaaaa", SLOW, now=1000.0, thread="t1")
    flush(1000.0)
    put("bbbbbbbb", SLOW, now=1001.0, thread="t2")
    silent.clear()
    assert sorted(flush(1031.0)) == [(SLOW, "aaaaaaaa"), (SLOW, "bbbbbbbb")]


def test_the_crash_hold_follows_the_wait_so_a_restart_still_finds_the_card(bench):
    coalescer, put, flush, _silent, (owner, config_dir) = bench
    put("aaaaaaaa", SLOW, now=1000.0)
    flush(1000.0)
    holds = Store(config_dir).due_screening_holds(owner, now=10_000.0, limit=10)
    assert [(row["message_id"], row["hold_code"]) for row in holds] == [
        ("ref-aaaaaaaa", coalesce.HOLD_WAKE_COALESCING)
    ]
    ready = 1000.0 + (coalescer.seconds_until_due(now=1000.0) or 0.0)
    assert Store(config_dir).due_screening_holds(owner, now=ready, limit=10) == []


def test_a_group_that_grew_while_waiting_never_names_too_many_messages(bench):
    coalescer, _put, _flush, _silent, (owner, config_dir) = bench
    ids = [f"bcmsg_{n:08x}" for n in range(1, 26)]
    cards._reserve(owner, config_dir, ids)
    items = [
        coalesce._Pending(metadata=cards._metadata(mid, seq), ref_key=mid, mention=False)
        for seq, mid in enumerate(ids, start=1)
    ]
    group = coalesce._Group(
        owner=owner, config_dir=config_dir, session_id="sess_a", due_at=0.0, items=items
    )
    parts = coalesce._handoff_partitions(group)
    assert [len(part) for part in parts] == [20, 5]
    assert [item.ref_key for part in parts for item in part] == ids
