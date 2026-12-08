"""Operator report 2026-12-08: a person's short reply sat in ``awaiting_review`` for hours.

A ``model_hold`` on a HUMAN sender's conversation message had three silent exits:
``raise_notice`` returned ``badge_only`` for every review code, the 60-minute
alert deferred review holds to a daily rollup, and nothing carried the sender's
class to either. The fix is one per-message notice for the PERSON class
(``hold_release.person_notice_class``) with the 60-minute count as the fallback,
while agent and unknown senders keep the 2026-11-10 flood rule (badge-only, daily
rollup; ``test_review_held.py`` pins that and must stay green unchanged).

CONTENT LAW and the signed-release contract are pinned here too: the notice names
no body, sender or code, and ``sender_kind`` never reaches a signed payload.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from functools import partial
from threading import Barrier, Event
from typing import Any

import pytest

from local_operator.notifications.store import NotificationStore
from local_operator.team_bridge import hold_release as hr
from local_operator.team_bridge.store import state_db_path
from tests.unit.team_bridge.test_hold_release import (  # noqa: F401 — ``rig`` is a fixture
    BODY,
    CONVERSATION_ID,
    DOUBT,
    MESSAGE_ID,
    NEW_WORK,
    Policy,
    Runner,
    _decide,
    _item,
    _screen,
    _spine,
    rig,
)

SENDER = "acc_sender"


@pytest.fixture(autouse=True)
def _fresh_process_state():
    """Module state that outlives a test: the banner windows and the retire guard."""

    hr._last_banner.clear()
    hr._retired_endpoints.clear()
    yield
    hr._last_banner.clear()
    hr._retired_endpoints.clear()


def _from(kind: str, *, account: str = SENDER, message_id: str = MESSAGE_ID, body: str = BODY):
    """An item whose HUB-STORED participant is ``account``/``kind``."""

    item = _item(body=body, message_id=message_id, sender=account)
    item["message"]["sender"] = {"account_id": account, "kind": kind}
    return item


def _held(config_dir, owner, kind: str, *, message_id: str = MESSAGE_ID):
    out = _screen(config_dir, owner, Runner(DOUBT), item=_from(kind, message_id=message_id))
    assert out.hold_code == "model_hold"
    return out


def _raise(store, owner, config_dir, message_id: str = MESSAGE_ID, **kw: Any) -> str:
    return hr.raise_notice(
        store, owner, config_dir=config_dir, session_id="s1", message_id=message_id, **kw
    )


def _rows(config_dir, message_id: str = MESSAGE_ID) -> list[dict[str, Any]]:
    return NotificationStore(config_dir).find_by_key(hr.notice_key("bep_recv", message_id))


def _all_rows(config_dir) -> list[dict[str, Any]]:
    from tests.unit.team_bridge.test_review_held import _all_notifications

    return _all_notifications(config_dir)


def _sql(config_dir, statement: str, params: tuple[Any, ...] = ()) -> None:
    with closing(sqlite3.connect(state_db_path(config_dir))) as conn, conn:
        conn.execute(statement, params)


def _direct(
    store,
    owner,
    message_id: str,
    *,
    code: str = "model_hold",
    kind: str = "human",
    sender: str = SENDER,
    now: float | None = None,
):
    """A decision row written straight through the store (no screener), for cap tests."""

    return store.record_work_scope_decision(
        owner,
        message_id,
        conversation_id=CONVERSATION_ID,
        body_sha256="b" * 64,
        envelope_digest="e" * 64,
        screener_provider="anthropic",
        screener_model="claude-sonnet-5-5",
        template_sha256="t" * 64,
        prompt_version="bridge-screen-v2",
        categories=("new_work_request",) if code == hr.WORK_SCOPE_HOLD else (),
        policy_epoch=1,
        sender_digest=hr.sender_digest(sender),
        now=time.time() if now is None else now,
        screener_verdict="bounce" if code == hr.WORK_SCOPE_HOLD else "hold",
        screener_hop=0,
        screener_preferred=True,
        hold_code=code,
        sender_kind=kind,
    )


# --- the notice -----------------------------------------------------------------


def test_human_sender_model_hold_raises_one_keyed_notice(rig) -> None:  # noqa: F811
    config_dir, store, owner = rig
    _held(config_dir, owner, "human")
    decision = store.work_scope_decision(owner, MESSAGE_ID)
    assert decision is not None and decision["sender_kind"] == "human"
    assert hr.person_notice_class(decision)

    assert _raise(store, owner, config_dir) == "raised"
    [row] = _rows(config_dir)
    assert row["priority"] == "high" and row["dismissed"] is False
    # The review copy, not the work-scope "may be asking for new work" line.
    from local_operator.i18n.keys import cli_team_bridge_hold as k
    from local_operator.i18n.text import tr

    t = tr("cli.team_bridge_hold")
    assert row["body_md"] == t(k.review_body())
    assert row["body_md"] != t(k.held_body())
    assert store.work_scope_decision(owner, MESSAGE_ID)["notified_at"] is not None


def test_person_notice_redrive_is_unchanged_not_a_second_row(rig) -> None:  # noqa: F811
    from local_operator.team_bridge.connector import conversation as conv

    config_dir, store, owner = rig
    _held(config_dir, owner, "human")
    for _ in range(3):
        asyncio.run(
            conv._notify_work_scope_hold(
                store, owner, config_dir, "s1", MESSAGE_ID, code="model_hold"
            )
        )
    assert _raise(store, owner, config_dir) == "unchanged"
    [row] = _rows(config_dir)
    assert row["revision"] == 1  # no update, no second unread receipt
    assert len(_all_rows(config_dir)) == 1


def _person_spine(config_dir, owner, monkeypatch, *, policy=None):
    runner = Runner(DOUBT)
    server, wakes, run = _spine(monkeypatch, config_dir, owner, runner, policy=policy)
    stored = server.body_response
    server.body_response = lambda: {**stored(), "sender_account_id": SENDER}
    return runner, wakes, run


def _notice_clock(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(hr, "raise_notice", partial(hr.raise_notice, monotonic=lambda: clock[0]))
    return clock


@pytest.mark.parametrize("designation", ["s1", "s2"], ids=["same-session", "new-session"])
@pytest.mark.parametrize("initial_priority", ["high", "normal"])
def test_notice_once_after_stale_decision_replacement(
    rig, monkeypatch, designation, initial_priority  # noqa: F811
) -> None:
    config_dir, store, owner = rig
    policy = Policy()
    runner, wakes, run = _person_spine(config_dir, owner, monkeypatch, policy=policy)
    clock = _notice_clock(monkeypatch)
    if initial_priority == "normal":
        # A preceding banner from this sender suppresses only the first attempt.
        hr._banner_priority(owner.endpoint_id, hr.sender_digest(SENDER), clock[0])

    assert run()["code"] == "model_hold"
    [first] = _rows(config_dir)
    assert first["priority"] == initial_priority
    notifications = NotificationStore(config_dir)
    notifications.apply("read", ids=[(first["id"], first["revision"])])
    [original] = _rows(config_dir)
    before = store.work_scope_decision(owner, MESSAGE_ID)
    assert before["policy_epoch"] == 1 and before["notified_at"] is not None

    _publish_revision(store, owner, policy)
    store.update_designated_session(owner, designation)
    clock[0] += 1 if initial_priority == "high" else hr.BANNER_WINDOW_S + 1
    assert run()["code"] == "model_hold"
    after = store.work_scope_decision(owner, MESSAGE_ID)
    assert runner.calls == 2 and wakes == []
    assert after["policy_epoch"] == 2 and after["notified_at"] is not None
    assert store.standing_work_scope_notices(owner) == 1
    assert _rows(config_dir) == [original]
    assert notifications.list_items(state="unread")[0] == []
    assert notifications.undelivered() == []


@pytest.fixture
def long_message_id(monkeypatch):
    from tests.unit.team_bridge import test_conversation_delivery as wire
    from tests.unit.team_bridge import test_hold_release as fixtures

    message_id = "bcmsg_" + "m" * 64
    owner = fixtures._owner
    monkeypatch.setattr(fixtures, "_owner", lambda: replace(owner(), endpoint_id="bep_" + "e" * 40))
    monkeypatch.setattr(fixtures, "MESSAGE_ID", message_id)
    monkeypatch.setattr(wire, "MESSAGE_ID", message_id)
    return message_id


@pytest.mark.parametrize("designation", ["s1", "s2"], ids=["same-session", "new-session"])
def test_person_notice_survives_work_scope_rescreen_and_settles_only_canonical(
    long_message_id, rig, monkeypatch, designation  # noqa: F811
) -> None:
    config_dir, store, owner = rig
    policy = Policy()
    runner, wakes, run = _person_spine(config_dir, owner, monkeypatch, policy=policy)
    notifications = NotificationStore(config_dir)
    message_id = long_message_id
    canonical = hr.notice_key(owner.endpoint_id, message_id, person=True)
    ordinary = hr.notice_key(owner.endpoint_id, message_id)
    assert canonical != ordinary
    assert run()["code"] == "model_hold"
    [first] = notifications.find_by_key(canonical)
    notifications.apply("read", ids=[(first["id"], first["revision"])])
    original = notifications.get(first["id"])
    assert original is not None
    assert original["read"] and notifications.undelivered() == []

    _publish_revision(store, owner, policy)
    runner.reply = NEW_WORK
    store.update_designated_session(owner, designation)
    assert run()["code"] == hr.WORK_SCOPE_HOLD
    after = store.work_scope_decision(owner, message_id)
    assert after["hold_code"] == hr.WORK_SCOPE_HOLD and after["policy_epoch"] == 2
    assert after["notified_at"] is not None and runner.calls == 2
    redriven = notifications.list_items(state="all")[0]
    pending = notifications.undelivered()

    # The old truncated key cannot identify this message; a different exact key
    # also must not be touched by settling the current work-scope hold.
    legacy = notifications.notify("s0", key=ordinary, title="Legacy fixture")
    other = notifications.notify(
        "s0",
        key=hr.notice_key(owner.endpoint_id, message_id[:-1] + "n", person=True),
        title="Other message fixture",
    )
    _decide(config_dir, owner, "discard", message_id=message_id)
    assert store.owner_release(owner, message_id)["word"] == "discard"
    assert run()["action"] == "rejected" and wakes == []
    settled = notifications.get(first["id"])
    assert settled is not None
    assert (len(redriven), settled["dismissed_via"]) == (1, hr.HOLD_RESOLVED_VIA)
    assert redriven == [original] and pending == []
    assert settled["revision"] == first["revision"]
    legacy_item = notifications.get(legacy.item_id)
    assert legacy_item is not None
    assert not legacy_item["dismissed"]
    other_item = notifications.get(other.item_id)
    assert other_item is not None
    assert not other_item["dismissed"]
    assert store.standing_work_scope_notices(owner) == 0


def _publish_revision(store, owner, policy):
    policy.admission_revision = "rev-2"
    assert (
        store.publish_screening_policy(
            owner,
            version=policy.screening_version,
            template_sha256=policy.template_sha256,
            default_model=policy.default_model,
            revision=policy.admission_revision,
            expected_epoch=1,
        )
        == 2
    )


@pytest.mark.parametrize("first_writer", ["person", "ordinary"])
def test_pending_person_notice_races_the_work_scope_rescreen(
    long_message_id, rig, monkeypatch, first_writer  # noqa: F811
) -> None:
    from local_operator.notifications.store import KEY_MAX

    config_dir, store, owner = rig
    policy = Policy()
    runner, wakes, run = _person_spine(config_dir, owner, monkeypatch, policy=policy)
    with monkeypatch.context() as failing:
        failing.setattr(NotificationStore, "_write", _refuse_stamp)
        assert run()["code"] == "model_hold"
    assert NotificationStore(config_dir).list_items(state="all")[0] == []

    person_paused, work_started, resume = Event(), Event(), Event()
    notify_once = NotificationStore.notify_once

    def pause_person():
        person_paused.set()
        assert resume.wait(timeout=5)

    def interleave(self, *args, **kwargs):
        if kwargs["ordinary_key"] is not None:
            work_started.set()
        elif first_writer == "ordinary":
            # The person attempt has read the old class, but has not locked the inbox.
            pause_person()
        else:
            priority = kwargs["priority"]

            def in_transaction():
                pause_person()
                return priority()

            kwargs["priority"] = in_transaction
        return notify_once(self, *args, **kwargs)

    monkeypatch.setattr(NotificationStore, "notify_once", interleave)
    with ThreadPoolExecutor(max_workers=2) as pool:
        person = pool.submit(_raise, store, owner, config_dir, long_message_id)
        try:
            assert person_paused.wait(timeout=5)
            _publish_revision(store, owner, policy)
            runner.reply = NEW_WORK
            store.update_designated_session(owner, "s2")
            work = pool.submit(run)
            assert work_started.wait(timeout=5)
            if first_writer == "ordinary":
                assert work.result(timeout=5)["code"] == hr.WORK_SCOPE_HOLD
        finally:
            resume.set()
        assert person.result(timeout=5) == ("raised" if first_writer == "person" else "ineligible")
        assert work.result(timeout=5)["code"] == hr.WORK_SCOPE_HOLD

    notifications = NotificationStore(config_dir)
    canonical = hr.notice_key(owner.endpoint_id, long_message_id, person=True)
    ordinary = hr.notice_key(owner.endpoint_id, long_message_id)[:KEY_MAX]
    [row] = notifications.list_items(state="all")[0]
    assert row["revision"] == 1 and wakes == []
    assert (row["key"], row["session_id"]) == (
        (canonical, "s1") if first_writer == "person" else (ordinary, "s2")
    )
    assert notifications.has_notify_once_receipt(canonical) == (first_writer == "person")
    assert store.standing_work_scope_notices(owner) == 1


def _refuse_stamp(*_args, **_kwargs):
    raise sqlite3.OperationalError("synthetic stamp failure")


@pytest.mark.parametrize("designation", ["s1", "s2"], ids=["same-session", "new-session"])
def test_notice_once_when_decision_stamp_fails(rig, monkeypatch, designation) -> None:  # noqa: F811
    config_dir, store, owner = rig
    _runner, _wakes, run = _person_spine(config_dir, owner, monkeypatch)
    clock = _notice_clock(monkeypatch)

    with monkeypatch.context() as failing:
        failing.setattr(type(store), "mark_work_scope_notified", _refuse_stamp)
        assert run()["code"] == "model_hold"
    [original] = _rows(config_dir)
    assert store.work_scope_decision(owner, MESSAGE_ID)["notified_at"] is None
    store.update_designated_session(owner, designation)
    clock[0] += 1  # a retry would now compute normal instead of high
    assert run()["code"] == "model_hold"
    assert store.work_scope_decision(owner, MESSAGE_ID)["notified_at"] is not None
    assert _rows(config_dir) == [original]


def test_notice_retries_after_a_prewrite_failure(rig, monkeypatch) -> None:  # noqa: F811
    config_dir, store, owner = rig
    _runner, _wakes, run = _person_spine(config_dir, owner, monkeypatch)

    def refuse_write(*_args, **_kwargs):
        raise sqlite3.OperationalError("synthetic pre-write failure")

    with monkeypatch.context() as failing:
        failing.setattr(NotificationStore, "_write", refuse_write)
        assert run()["code"] == "model_hold"
    assert _rows(config_dir) == []
    assert store.work_scope_decision(owner, MESSAGE_ID)["notified_at"] is None
    assert run()["code"] == "model_hold"
    [row] = _rows(config_dir)
    assert row["revision"] == 1
    assert store.work_scope_decision(owner, MESSAGE_ID)["notified_at"] is not None


@pytest.mark.parametrize("lifecycle", ["deleted", "dismissed", "pruned", "deleted-and-rescreened"])
def test_nonstanding_person_receipt_does_not_spend_a_cap_slot(
    rig, monkeypatch, lifecycle  # noqa: F811
) -> None:
    from local_operator.notifications.store import DISMISSED_TTL_MS, now_ms

    config_dir, store, owner = rig
    policy = Policy()
    runner, wakes, run = _person_spine(config_dir, owner, monkeypatch, policy=policy)
    notifications = NotificationStore(config_dir)
    with monkeypatch.context() as failing:
        failing.setattr(type(store), "mark_work_scope_notified", _refuse_stamp)
        assert run()["code"] == "model_hold"
    [first] = _rows(config_dir)
    assert store.work_scope_decision(owner, MESSAGE_ID)["notified_at"] is None

    if lifecycle.startswith("deleted"):
        assert notifications.delete_session("s1") == 1
    else:
        notifications.apply("dismiss", ids=[(first["id"], first["revision"])], via="explicit")
        if lifecycle == "pruned":
            notifications.notify(
                "s0", title="Prune fixture", now=now_ms() + DISMISSED_TTL_MS + 3600000
            )
    original = _rows(config_dir)
    assert [row["dismissed_via"] for row in original] == (
        ["explicit"] if lifecycle == "dismissed" else []
    )

    cap = hr.STANDING_NOTICE_CAP
    for i in range(cap):
        message_id = f"bcmsg_filling{i}"
        _direct(store, owner, message_id, code=hr.WORK_SCOPE_HOLD, sender=f"acc_filling{i}")
        assert _raise(store, owner, config_dir, message_id) == "raised"

    def live_count():
        return sum(
            not row["dismissed"] and row["key"].startswith("team-bridge-held:")
            for row in notifications.list_items(state="all")[0]
        )

    current_code = "model_hold"
    if lifecycle == "deleted-and-rescreened":
        _publish_revision(store, owner, policy)
        runner.reply = NEW_WORK
        current_code = hr.WORK_SCOPE_HOLD
    store.update_designated_session(owner, "s2")
    assert run()["code"] == current_code
    decision = store.work_scope_decision(owner, MESSAGE_ID)
    assert decision["notified_at"] is not None and decision["eligible"] == 1
    assert _rows(config_dir) == original and wakes == []
    at_cap = (live_count(), store.standing_work_scope_notices(owner))
    assert not notifications.find_by_key(hr.overflow_key(owner.endpoint_id))
    hr.clear_notice(
        store,
        owner,
        config_dir=config_dir,
        session_id="s1",
        message_id="bcmsg_filling0",
        word="discard",
    )
    freed = (live_count(), store.standing_work_scope_notices(owner))
    _direct(store, owner, "bcmsg_nextwork", code=hr.WORK_SCOPE_HOLD, sender="acc_fresh")
    next_work = _raise(store, owner, config_dir, "bcmsg_nextwork")
    assert (at_cap, freed, next_work) == ((cap, cap), (cap - 1, cap - 1), "raised")
    assert live_count() == store.standing_work_scope_notices(owner) == cap
    assert decision["cleared_at"] is not None
    assert store.long_holds_readonly(owner, older_than_s=3600, now=time.time() + 7200)["count"] == 0

    # An acknowledged, non-standing notice is not a settled hold.
    _decide(config_dir, owner, "discard")
    assert run()["action"] == "rejected" and wakes == []
    assert _rows(config_dir) == original


@pytest.mark.parametrize("word", ["deliver", "discard"])
def test_receipt_recovery_stamps_rollback_together_and_preserve_hold_card(
    rig, monkeypatch, word  # noqa: F811
) -> None:
    from local_operator.server.utils.desktop_team_bridge_holds import list_holds

    config_dir, store, owner = rig
    _runner, wakes, run = _person_spine(config_dir, owner, monkeypatch)
    with monkeypatch.context() as failing:
        failing.setattr(type(store), "mark_work_scope_notified", _refuse_stamp)
        assert run()["code"] == "model_hold"
    notifications = NotificationStore(config_dir)
    assert notifications.delete_session("s1") == 1
    original = store.work_scope_decision(owner, MESSAGE_ID)
    assert original["notified_at"] is None and original["cleared_at"] is None
    before = list_holds(config_dir, owner)
    [card] = before["items"]
    assert card["can_deliver"] and card["can_discard"] and card["actionable"]

    _sql(
        config_dir,
        "CREATE TRIGGER refuse_nonstanding_stamp BEFORE UPDATE OF cleared_at "
        "ON work_scope_decisions WHEN NEW.cleared_at IS NOT NULL "
        "BEGIN SELECT RAISE(ABORT, 'synthetic stamp rollback'); END",
    )
    store.update_designated_session(owner, "s2")
    assert run()["code"] == "model_hold"
    assert store.work_scope_decision(owner, MESSAGE_ID) == original
    assert list_holds(config_dir, owner) == before
    assert _rows(config_dir) == []
    _sql(config_dir, "DROP TRIGGER refuse_nonstanding_stamp")
    assert run()["code"] == "model_hold"
    recovered = store.work_scope_decision(owner, MESSAGE_ID)
    assert recovered["notified_at"] == recovered["cleared_at"] is not None
    assert {**recovered, "notified_at": None, "cleared_at": None} == original
    assert list_holds(config_dir, owner) == before
    assert _rows(config_dir) == [] and notifications.undelivered() == []

    _decide(config_dir, owner, word)
    assert run()["action"] == ("delivered" if word == "deliver" else "rejected")
    assert len(wakes) == (1 if word == "deliver" else 0)
    assert _rows(config_dir) == []


def test_notice_once_adopts_a_dismissed_preupgrade_item_at_cap(
    rig, monkeypatch  # noqa: F811
) -> None:
    config_dir, store, owner = rig
    _held(config_dir, owner, "human")
    notifications = NotificationStore(config_dir)
    previous = notifications.notify(
        "s0", key=hr.notice_key(owner.endpoint_id, MESSAGE_ID), title="Existing notice"
    )
    notifications.apply("dismiss", ids=[(previous.item_id, previous.revision)])
    [original] = _rows(config_dir)
    assert original["dismissed"]

    monkeypatch.setattr(hr, "STANDING_NOTICE_CAP", 1)
    mid = "bcmsg_fillingcap"
    _direct(store, owner, mid, code=hr.WORK_SCOPE_HOLD)
    assert _raise(store, owner, config_dir, mid) == "raised"
    assert store.standing_work_scope_notices(owner) == hr.STANDING_NOTICE_CAP
    assert _raise(store, owner, config_dir) == "unchanged"
    assert _rows(config_dir) == [original]
    assert not notifications.find_by_key(hr.overflow_key(owner.endpoint_id))
    recovered = store.work_scope_decision(owner, MESSAGE_ID)
    assert recovered["notified_at"] is not None and recovered["cleared_at"] is not None
    assert store.standing_work_scope_notices(owner) == hr.STANDING_NOTICE_CAP


def test_notice_retries_if_receipt_write_rolls_back_item(rig, monkeypatch) -> None:  # noqa: F811
    config_dir, store, owner = rig
    _runner, _wakes, run = _person_spine(config_dir, owner, monkeypatch)
    notifications = NotificationStore(config_dir)
    notifications.notify("s0", title="Unrelated fixture")  # initialize the real schema
    with closing(sqlite3.connect(notifications.path)) as conn, conn:
        conn.execute(
            "CREATE TRIGGER synthetic_receipt_failure BEFORE INSERT ON meta "
            "WHEN NEW.k GLOB 'notify_once:*' "
            "BEGIN SELECT RAISE(ABORT, 'synthetic receipt failure'); END"
        )
    assert run()["code"] == "model_hold"
    assert _rows(config_dir) == []
    assert store.work_scope_decision(owner, MESSAGE_ID)["notified_at"] is None

    with closing(sqlite3.connect(notifications.path)) as conn, conn:
        conn.execute("DROP TRIGGER synthetic_receipt_failure")
    assert run()["code"] == "model_hold"
    [row] = _rows(config_dir)
    assert row["revision"] == 1
    assert store.work_scope_decision(owner, MESSAGE_ID)["notified_at"] is not None


def test_overlong_person_notice_keys_do_not_merge_distinct_messages() -> None:
    from local_operator.notifications.store import KEY_MAX

    endpoint = "bep_" + "e" * 124
    first, second = "bcmsg_first", "bcmsg_second"
    assert hr.notice_key(endpoint, first)[:KEY_MAX] == hr.notice_key(endpoint, second)[:KEY_MAX]
    keys = [hr.notice_key(endpoint, mid, person=True) for mid in (first, second)]
    assert all(key.startswith("team-bridge-held:") and len(key) <= KEY_MAX for key in keys)
    assert keys[0] != keys[1]


def test_notice_once_when_two_designations_race(rig, monkeypatch) -> None:  # noqa: F811
    from local_operator.team_bridge.connector import conversation as conv

    config_dir, store, owner = rig
    _held(config_dir, owner, "human")
    barrier = Barrier(2, timeout=5)
    standing = store.standing_work_scope_notices

    def simultaneous_count(o):
        count = standing(o)
        barrier.wait()
        return count

    monkeypatch.setattr(store, "standing_work_scope_notices", simultaneous_count)

    def redrive(session_id):
        asyncio.run(
            conv._notify_work_scope_hold(
                store, owner, config_dir, session_id, MESSAGE_ID, code="model_hold"
            )
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(redrive, ["s1", "s2"]))
    [row] = _rows(config_dir)
    assert row["revision"] == 1
    assert store.work_scope_decision(owner, MESSAGE_ID)["notified_at"] is not None


@pytest.mark.parametrize("kind", ["agent", ""], ids=["agent", "unknown"])
def test_agent_and_unknown_sender_review_holds_stay_badge_only(rig, kind) -> None:  # noqa: F811
    config_dir, store, owner = rig
    _held(config_dir, owner, kind)
    assert not hr.person_notice_class(store.work_scope_decision(owner, MESSAGE_ID))
    assert _raise(store, owner, config_dir) == "badge_only"
    assert _all_rows(config_dir) == []
    assert store.work_scope_decision(owner, MESSAGE_ID)["notified_at"] is None


def test_a_legacy_row_with_no_sender_kind_stays_badge_only(rig) -> None:  # noqa: F811
    config_dir, store, owner = rig
    _held(config_dir, owner, "human")
    _sql(config_dir, "UPDATE work_scope_decisions SET sender_kind = NULL")
    assert _raise(store, owner, config_dir) == "badge_only"
    assert _all_rows(config_dir) == []


def test_write_once_conflict_from_a_human_stays_badge_only(rig) -> None:  # noqa: F811
    """Its Discard settles locally, never through ``clear_notice``: a notice would be stranded."""

    config_dir, store, owner = rig
    row = _direct(store, owner, MESSAGE_ID, code=hr.WRITE_ONCE_CONFLICT_HOLD, kind="human")
    assert row["sender_kind"] == "human"
    assert not hr.person_notice_class(row)
    assert hr.WRITE_ONCE_CONFLICT_HOLD not in hr.PERSON_NOTICE_HOLD_CODES
    assert _raise(store, owner, config_dir) == "badge_only"
    assert _all_rows(config_dir) == []


def test_sender_kind_is_stored_only_when_it_is_a_known_class(rig) -> None:  # noqa: F811
    _config_dir, store, owner = rig
    assert _direct(store, owner, "bcmsg_k0000001", kind="human")["sender_kind"] == "human"
    assert _direct(store, owner, "bcmsg_k0000002", kind="agent")["sender_kind"] == "agent"
    assert _direct(store, owner, "bcmsg_k0000003", kind="")["sender_kind"] is None
    assert _direct(store, owner, "bcmsg_k0000004", kind="admin")["sender_kind"] is None


# --- shared cap, overflow and banner ----------------------------------------------


def test_person_notice_shares_cap_and_overflow_with_work_scope(rig) -> None:  # noqa: F811
    config_dir, store, owner = rig
    cap = hr.STANDING_NOTICE_CAP
    # One work-scope notice and ``cap - 1`` person notices fill the shared cap.
    ids = [f"bcmsg_cap{i:05d}" for i in range(cap + 2)]
    _direct(store, owner, ids[0], code=hr.WORK_SCOPE_HOLD, kind="human", sender="acc_ws")
    assert _raise(store, owner, config_dir, ids[0]) == "raised"
    for i, mid in enumerate(ids[1:cap]):
        _direct(store, owner, mid, sender=f"acc_p{i}")
        assert _raise(store, owner, config_dir, mid) == "raised"
    assert store.standing_work_scope_notices(owner) == cap

    # The next person-class hold overflows into the SHARED row instead of a new item.
    _direct(store, owner, ids[cap], sender="acc_over1")
    _direct(store, owner, ids[cap + 1], sender="acc_over2")
    assert store.unnotified_work_scope_holds(owner) == 2  # person rows count as waiting
    assert _raise(store, owner, config_dir, ids[cap]) == "overflow"
    assert _raise(store, owner, config_dir, ids[cap + 1]) == "overflow"
    assert _rows(config_dir, ids[cap]) == []
    [overflow] = NotificationStore(config_dir).find_by_key(hr.overflow_key("bep_recv"))
    assert overflow["dismissed"] is False
    # Both stay unnotified, so the 60-minute alert still counts them.
    for mid in ids[cap:]:
        assert store.work_scope_decision(owner, mid)["notified_at"] is None


def test_agent_review_holds_do_not_inflate_the_overflow_count(rig) -> None:  # noqa: F811
    _config_dir, store, owner = rig
    _direct(store, owner, "bcmsg_agent001", kind="agent")
    _direct(store, owner, "bcmsg_unknown01", kind="")
    _direct(store, owner, "bcmsg_conflict01", code=hr.WRITE_ONCE_CONFLICT_HOLD, kind="human")
    assert store.unnotified_work_scope_holds(owner) == 0


def test_person_notice_banner_is_high_once_per_sender_window(rig) -> None:  # noqa: F811
    config_dir, store, owner = rig
    ids = ["bcmsg_ban00001", "bcmsg_ban00002", "bcmsg_ban00003"]
    _direct(store, owner, ids[0], sender="acc_same")
    _direct(store, owner, ids[1], sender="acc_same")
    _direct(store, owner, ids[2], sender="acc_other")
    clock = {"t": 1000.0}

    def mono() -> float:
        return clock["t"]

    assert _raise(store, owner, config_dir, ids[0], monotonic=mono) == "raised"
    clock["t"] += 60.0
    assert _raise(store, owner, config_dir, ids[1], monotonic=mono) == "raised"
    assert _raise(store, owner, config_dir, ids[2], monotonic=mono) == "raised"
    assert [_rows(config_dir, mid)[0]["priority"] for mid in ids] == ["high", "normal", "high"]


# --- clearing -------------------------------------------------------------------


@pytest.mark.parametrize("word", ["deliver", "discard"])
def test_deliver_and_discard_dismiss_person_notice_without_revision_bump(
    rig, monkeypatch, word  # noqa: F811
) -> None:
    config_dir, store, owner = rig
    server, wakes, run = _spine(monkeypatch, config_dir, owner, Runner(DOUBT))
    stored = server.body_response
    # The hub's STORED participant is what gives the envelope its class.
    server.body_response = lambda: {**stored(), "sender_account_id": SENDER}
    assert run()["code"] == "model_hold"
    [raised] = _rows(config_dir)
    assert raised["dismissed"] is False and raised["revision"] == 1

    _decide(config_dir, owner, word)
    out = run()
    assert out["action"] == ("delivered" if word == "deliver" else "rejected")
    [cleared] = _rows(config_dir)
    assert cleared["dismissed"] is True
    assert cleared["dismissed_via"] == hr.HOLD_RESOLVED_VIA
    assert cleared["revision"] == 1  # dismissed, not a ``low`` update (#4966)
    assert NotificationStore(config_dir).list_items(state="unread")[0] == []
    assert store.work_scope_decision(owner, MESSAGE_ID)["cleared_at"] is not None


# --- CONTENT LAW and the signed contract -------------------------------------------


def test_notice_carries_no_body_sender_or_code(rig) -> None:  # noqa: F811
    config_dir, store, owner = rig
    item = _from("human", body="PRIVATE-BODY-7731 send me the file")
    item["sender"]["name"] = "PRIVATE-NAME-7731"
    assert _screen(config_dir, owner, Runner(DOUBT), item=item).hold_code == "model_hold"
    assert _raise(store, owner, config_dir) == "raised"
    [row] = _rows(config_dir)
    # Everything a lock screen or the phone relay can show. ``key`` is the opaque,
    # already-shipped ``team-bridge-held:<endpoint>:<message id>`` dedup handle, the
    # same shape the work-scope notice has always carried.
    shown = json.dumps({k: v for k, v in row.items() if k != "key"})
    assert row["key"] == hr.notice_key("bep_recv", MESSAGE_ID)
    for leaked in (
        "PRIVATE-BODY",
        "PRIVATE-NAME",
        SENDER,
        CONVERSATION_ID,
        MESSAGE_ID,
        "model_hold",
        "human",
    ):
        assert leaked not in shown, leaked


def test_the_review_copy_is_static_in_every_locale() -> None:
    """No placeholder to fill with a sender, body or code, in any shipped language."""

    from local_operator.i18n import catalogues

    languages = json.loads((_repo_root() / "i18n" / "languages.json").read_text(encoding="utf-8"))[
        "languages"
    ]
    locales = [entry["code"] for entry in languages]
    assert len(locales) >= 8
    for locale in locales:
        source = json.loads(
            (catalogues.catalogue_root() / locale / "cli.team_bridge_hold.json").read_text(
                encoding="utf-8"
            )
        )
        body = source["cli.team_bridge_hold.review.body"]
        assert body.strip() and "{" not in body and "}" not in body, locale
        for code in hr.REVIEW_HOLD_CODES:
            assert code not in body, locale


def _repo_root():
    from pathlib import Path

    return Path(__file__).resolve().parents[3]


def test_sender_kind_not_in_signed_release_or_batch_token(rig) -> None:  # noqa: F811
    config_dir, store, owner = rig
    assert "sender_kind" not in hr._BOUND_FIELDS
    _held(config_dir, owner, "human")
    human = store.work_scope_decision(owner, MESSAGE_ID)
    assert human["sender_kind"] == "human"
    unknown = {**human, "sender_kind": None}
    agent = {**human, "sender_kind": "agent"}
    assert hr.batch_decision_token(human) == hr.batch_decision_token(unknown)
    assert hr.batch_decision_token(human) == hr.batch_decision_token(agent)

    # A REAL signed Deliver, then the decision loses its class: still the same decision.
    _decide(config_dir, owner, "deliver")
    release = store.owner_release(owner, MESSAGE_ID)
    assert hr.release_matches_decision(release, human)
    _sql(config_dir, "UPDATE work_scope_decisions SET sender_kind = NULL")
    assert hr.release_matches_decision(release, store.work_scope_decision(owner, MESSAGE_ID))
    assert "sender_kind" not in release


# --- the once-per-process pass --------------------------------------------------------


def _legacy_notice(config_dir, store, owner, message_id: str) -> None:
    from tests.unit.team_bridge.test_review_held import _legacy_review_notice

    _legacy_review_notice(config_dir, store, owner, message_id, priority="normal")


def test_retire_pass_keeps_person_notices_and_retires_legacy_rows(rig) -> None:  # noqa: F811
    config_dir, store, owner = rig
    _held(config_dir, owner, "human")  # the current class
    assert _raise(store, owner, config_dir) == "raised"
    legacy = "bcmsg_legacy001"
    _held(config_dir, owner, "agent", message_id=legacy)  # the 2026-11-09 notice: kind NULL/agent
    _legacy_notice(config_dir, store, owner, legacy)

    counts = hr.retire_review_notices(store, owner, config_dir=config_dir)
    assert counts["dismissed"] == 1 and counts["cleared"] == 1
    [kept] = _rows(config_dir)
    assert kept["dismissed"] is False  # a current notice is NOT legacy
    assert store.work_scope_decision(owner, MESSAGE_ID)["cleared_at"] is None
    [retired] = _rows(config_dir, legacy)
    assert retired["dismissed_via"] == hr.REVIEW_NOTICE_RETIRED_VIA
    # And the full once-per-process pass leaves the person notice standing too.
    assert hr.retire_review_notices_once(owner, config_dir) == "ok"
    assert _rows(config_dir)[0]["dismissed"] is False


def test_backfill_sets_human_only_from_attempts_and_skips_notified_rows(rig) -> None:  # noqa: F811
    config_dir, store, owner = rig
    _held(config_dir, owner, "human", message_id="bcmsg_bf000001")
    _held(config_dir, owner, "agent", message_id="bcmsg_bf000002")
    _held(config_dir, owner, "human", message_id="bcmsg_bf000003")  # already noticed
    _held(config_dir, owner, "human", message_id="bcmsg_bf000004")  # no attempt evidence
    assert _raise(store, owner, config_dir, "bcmsg_bf000003") == "raised"
    _sql(config_dir, "UPDATE work_scope_decisions SET sender_kind = NULL")
    _sql(config_dir, "DELETE FROM screening_attempts WHERE message_id = 'bcmsg_bf000004'")
    # The notified row keeps its NULL: the invariant is that a notified row is
    # only ever a new-class one, so the backfill may not turn a legacy one into it.
    assert store.backfill_review_sender_kind(owner) == 1
    kinds = {d["message_id"]: d["sender_kind"] for d in store.work_scope_decisions(owner)}
    assert kinds == {
        "bcmsg_bf000001": "human",
        "bcmsg_bf000002": None,
        "bcmsg_bf000003": None,
        "bcmsg_bf000004": None,
    }
    assert store.backfill_review_sender_kind(owner) == 0  # idempotent


def test_backfill_raises_no_per_message_notice(rig) -> None:  # noqa: F811
    config_dir, store, owner = rig
    _held(config_dir, owner, "human")
    _sql(config_dir, "UPDATE work_scope_decisions SET sender_kind = NULL")
    assert hr.retire_review_notices_once(owner, config_dir) == "ok"
    assert store.work_scope_decision(owner, MESSAGE_ID)["sender_kind"] == "human"
    assert _all_rows(config_dir) == []  # the 2026-11-10 burst is not recreated
    assert store.work_scope_decision(owner, MESSAGE_ID)["notified_at"] is None
    # It enters the keyed 60-minute count instead.
    assert (
        store.long_holds_readonly(owner, older_than_s=3600.0, now=time.time() + 7200)["count"] == 1
    )


def test_stale_person_notice_dismissed_when_hold_is_gone(rig) -> None:  # noqa: F811
    config_dir, store, owner = rig
    _held(config_dir, owner, "human", message_id="bcmsg_stale001")
    _held(config_dir, owner, "human", message_id="bcmsg_live0001")
    assert _raise(store, owner, config_dir, "bcmsg_stale001") == "raised"
    assert _raise(store, owner, config_dir, "bcmsg_live0001") == "raised"
    _sql(config_dir, "DELETE FROM screening_holds WHERE message_id LIKE '%bcmsg_stale001%'")

    assert hr.dismiss_stale_person_notices(store, owner, config_dir=config_dir) == 1
    [stale] = _rows(config_dir, "bcmsg_stale001")
    assert stale["dismissed"] is True and stale["dismissed_via"] == hr.HOLD_RESOLVED_VIA
    assert stale["revision"] == 1
    assert store.work_scope_decision(owner, "bcmsg_stale001")["cleared_at"] is not None
    [live] = _rows(config_dir, "bcmsg_live0001")
    assert live["dismissed"] is False
    assert store.work_scope_decision(owner, "bcmsg_live0001")["cleared_at"] is None
    assert hr.dismiss_stale_person_notices(store, owner, config_dir=config_dir) == 0
