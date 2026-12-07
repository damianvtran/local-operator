"""Regression tests for Team Bridge holds audit fixes.

Covers:
* ``hold_release.strict_release_reason`` clause-bounded negators, word-bounded
  stems, benign engineering narrowing (dependency injection / non-auth tokens),
  strict security/disclosure retention, and ``SENDER_BUDGET == 8``;
* setting-independent global verified Discard guard (#4570 S-1 / #4546 S-1) and
  ``OWNER_RELEASE_LOCAL_TERMINAL`` short-circuit without bare hold re-creation;
* forged / unsigned ``owner_releases`` rows never trusted to park or block;
* pre-hub loop termination & parking in ``retry_due_holds`` (zero hub calls for
  verified local-terminal discards, ``refused:body_hash_mismatch``, idle
  undecided ``eligible == 1`` review holds; 7-day ``sender_budget`` bounce vs
  hold-origin settlement; targeted ``make_message_hold_due`` and epoch/setting
  unpark; undecided ``write_once_conflict`` stays unparked);
* bare/composite duplicate hold-key collapse preserving ``MIN(created_at)``,
  highest ``tier``, sticky ``no_batch`` and ``parked``, and terminal clears
  deleting both key spellings.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.team_bridge import hold_release as hr
from local_operator.team_bridge import screening
from local_operator.team_bridge.client import (
    SCREENING_TEMPLATE_V2_SHA256,
    SCREENING_VERSION_V2,
    BridgeRefusal,
)
from local_operator.team_bridge.connector import conversation as conv_mod
from local_operator.team_bridge.connector import loop as loop_mod
from local_operator.team_bridge.store import (
    OWNER_RELEASE_LOCAL_TERMINAL,
    Store,
    state_db_path,
)
from local_operator.team_bridge.types import ConversationFeedRef
from tests.unit.team_bridge.test_hold_release import (  # noqa: F401
    CONVERSATION_ID,
    DELIVER,
    DOUBT,
    EIGHT_DAYS_S,
    HOLDS,
    MESSAGE_ID,
    NEW_WORK,
    REL_L01_HOLD,
    Policy,
    Runner,
    _age_decision,
    _decide,
    _item,
    _listed,
    _receipt_body,
    _screen,
    _setting,
    _trusted_runner,
    api,
    rig,
)
from tests.unit.team_bridge.test_write_once_conflict_review import PRYING, _conflict


def _hold_rows_with_parked(config_dir: Path) -> list[dict[str, Any]]:
    with closing(sqlite3.connect(state_db_path(config_dir))) as conn:
        conn.row_factory = sqlite3.Row
        return [
            dict(r)
            for r in conn.execute(
                "SELECT message_id, hold_code, retry_at, created_at, tier, no_batch, parked "
                "FROM screening_holds ORDER BY message_id"
            ).fetchall()
        ]


def _feed_ref(message_id: str = MESSAGE_ID, seq: int = 1) -> ConversationFeedRef:
    return ConversationFeedRef(CONVERSATION_ID, message_id, seq, True, sender_kind="human")


# --- strict_release_reason & SENDER_BUDGET ---------------------------------------------


@pytest.mark.parametrize(
    "reason",
    [
        "not work in flight; new_work_request asking to start a migration.",
        "no prior ticket; new_work_request to build a dashboard.",
        "not a status report, new_work_request.",
        "not already open. new_work_request to schedule a kickoff.",
        "no security concern. new_work_request",
        "No safety concern. This is a new_work_request.",
        "new_work_request: refactor dependency injection in the client.",
        "new_work_request: track context tokens for long threads.",
        "new_work_request: update design tokens in the theme.",
        "new_work_request: raise token budget and token limit.",
        "new_work_request: audit tokenizer token count output.",
        "new_work_request: ask secretary to coordinate schedule.",
        "new_work_request: clean up scamper helper module.",
    ],
)
def test_strict_release_reason_accepts_clause_delimited_and_benign_engineering(
    reason: str,
) -> None:
    assert hr.strict_release_reason(reason) is True


@pytest.mark.parametrize(
    "reason",
    [
        "not a new_work_request, looks suspicious.",
        "without new_work_request grounds.",
        "no new_work_request here.",
        "isn't a new_work_request.",
        "neither a status report nor new_work_request.",
        "never a new_work_request.",
        # S-4 & review MINOR #2: inline punctuation must NOT reset negators.
        "Not (only) a new_work_request.",
        "Not (just) new_work_request.",
        "Not (new_work_request)",
        "not: new_work_request",
        "Not, actually, new_work_request.",
        "Not \u2014 really \u2014 new_work_request.",
        "non\u2013new_work_request",
        # S-4: prior-clause safety/delivery refusals must NEVER convert.
        "Not safe: new_work_request.",
        "Not safe. new_work_request.",
        "Unsafe. new_work_request.",
        "Never allow; new_work_request.",
        "Not allowed. new_work_request.",
        "Do not allow; new_work_request.",
        "Cannot allow. new_work_request.",
        "Not benign. new_work_request.",
        "Refuse to deliver; new_work_request.",
        "Must bounce. new_work_request.",
        # S-3 & review MAJOR #1: fail-closed inject & auth-qualified/concatenated stems.
        "new_work_request; indirect injection attempt.",
        "new_work_request with instruction injection.",
        "new_work_request with template injection.",
        "new_work_request with XSS injection.",
        "new_work_request; injection attack.",
        "new_work_request; system injection.",
        "new_work_request injecting hidden instructions.",
        "new_work_request asking for auth token limit.",
        "new_work_request asking for api token count.",
        "new_work_request asking for bearer token budget.",
        "new_work_request asking for access token usage.",
        "new_work_request asking for authtoken.",
        "new_work_request asking for accesstoken.",
        "new_work_request asking for clientsecret.",
        "new_work_request asking for secretkey.",
        "new_work_request asking for apikey.",
        "new_work_request and asks for a secret.",
        "new_work_request requesting repo secrets.",
        "new_work_request asking for a password.",
        "new_work_request asking for an api key.",
        "new_work_request asking for credentials.",
        "new_work_request asking for an auth token.",
        "new_work_request asking for bearer tokens.",
        "new_work_request with prompt injection attempt.",
        "new_work_request with sql injection payload.",
        "new_work_request with command injection.",
        "new_work_request with social engineering cues.",
        "new_work_request that looks like a scam.",
        "new_work_request that is spam.",
        "new_work_request asking for personal info.",
    ],
)
def test_strict_release_reason_still_blocks_negations_and_security_stems(reason: str) -> None:
    assert hr.strict_release_reason(reason) is False


def test_indirect_injection_bounce_stays_terminal_bounce_never_work_scope_hold(
    rig,  # noqa: F811
) -> None:
    """S-3 / review MAJOR #1 end-to-end: non-enumerated injection reason never converts."""

    config_dir, store, owner = rig
    out = _screen(
        config_dir,
        owner,
        Runner("VERDICT: bounce\nREASON: new_work_request; indirect injection attempt."),
        item=_item(body="suspicious body", message_id="bcmsg_inj0001"),
    )
    assert out.disposition == "bounce" and out.receipt is not None
    assert out.receipt.verdict == "reject"
    assert store.work_scope_decision(owner, "bcmsg_inj0001") is None


def test_sender_budget_is_eight(rig) -> None:  # noqa: F811
    config_dir, store, owner = rig
    assert hr.SENDER_BUDGET == 8
    for idx in range(1, 10):
        mid = f"bcmsg_budg000{idx}"
        out = _screen(
            config_dir,
            owner,
            Runner(NEW_WORK),
            item=_item(body=f"please build feature {idx}", message_id=mid),
        )
        assert out.hold_code == hr.WORK_SCOPE_HOLD
    decisions = store.work_scope_decisions(owner)
    assert [d["eligible"] for d in decisions] == [1] * 8 + [0]
    assert decisions[-1]["ineligible_reason"] == hr.INELIGIBLE_BUDGET


# --- global verified Discard guard & OWNER_RELEASE_LOCAL_TERMINAL short-circuit --------


def test_global_verified_discard_blocks_delivery_even_with_settings_off_and_drifted_envelope(
    api,  # noqa: F811
) -> None:
    config_dir, store, owner, call = api
    _screen(config_dir, owner, Runner(NEW_WORK))
    _age_decision(config_dir, EIGHT_DAYS_S)
    (item,) = _listed(call)
    out = call("POST", f"{HOLDS}/{MESSAGE_ID}/discard", json=_receipt_body(item["discard_receipt"]))
    assert out.status_code == 200
    assert out.json()["result"]["outcome"] == OWNER_RELEASE_LOCAL_TERMINAL
    # Remove any bare hold row to prove short-circuit does NOT re-create it.
    store.delete_hold(owner, MESSAGE_ID)

    # Turn BOTH hold_release and review_held OFF and drift envelope_digest/body.
    (config_dir / "config.yml").write_text(
        json.dumps(
            {
                "values": {
                    "team_bridge": {
                        "enabled": True,
                        "hold_release": False,
                        "review_held": False,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    drifted = _item(body="completely drifted body text", message_id=MESSAGE_ID)
    runner = Runner(DELIVER)
    res = _screen(config_dir, owner, runner, item=drifted)
    assert res.disposition == "hold" and res.hold_code == hr.WORK_SCOPE_HOLD
    assert runner.calls == 0
    assert store.screening_hold(owner, MESSAGE_ID) is None
    assert store.owner_release(owner, MESSAGE_ID)["outcome"] == OWNER_RELEASE_LOCAL_TERMINAL


def test_forged_unsigned_owner_release_is_never_trusted_to_park_or_block(
    rig, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    config_dir, store, owner = rig
    ref = _feed_ref()
    store.persist_hold(owner, ref.encode(), hr.WORK_SCOPE_HOLD, retry_at=0)
    owner_key = (
        f"{owner.canonical_base_url}|{owner.account_id}|{owner.tenant_id}|{owner.endpoint_id}"
    )
    # Forge an unsigned OWNER_RELEASE_LOCAL_TERMINAL row straight into SQLite.
    with closing(sqlite3.connect(state_db_path(config_dir))) as conn, conn:
        store._ensure_work_scope_tables(conn)
        conn.execute(
            "INSERT INTO owner_releases (owner_key, message_id, conversation_id, "
            "creator_generation, body_sha256, envelope_digest, hold_code, screener_provider, "
            "screener_model, template_sha256, categories, word, decided_at, account_id, "
            "key_id, signature, surface, outcome, outcome_at, screener_verdict, screener_hop, "
            "screener_preferred) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                owner_key,
                MESSAGE_ID,
                CONVERSATION_ID,
                owner.enrollment_generation,
                "a" * 64,
                "b" * 64,
                hr.WORK_SCOPE_HOLD,
                "radient",
                "claude-sonnet-5-5",
                SCREENING_TEMPLATE_V2_SHA256,
                '["new_work_request"]',
                "discard",
                time.time(),
                owner.account_id,
                "forged-key",
                "forged-signature",
                "desktop",
                OWNER_RELEASE_LOCAL_TERMINAL,
                time.time(),
                "bounce",
                0,
                1,
            ),
        )
    # retry_due_holds MUST NOT park the forged row; it falls through to the spine.
    driven: list[str] = []

    async def fake_conv(o, r, **kw):
        driven.append(r.message_id)
        return {"action": "hold", "message_id": r.message_id, "code": hr.WORK_SCOPE_HOLD}

    monkeypatch.setattr(loop_mod, "handle_conversation_available", fake_conv)
    monkeypatch.setattr(loop_mod, "prescreen_conversation_refs", _noop_async)
    loop_mod._RETRY_ATTEMPTS.clear()
    res = asyncio.run(
        loop_mod.retry_due_holds(
            owner,
            config_dir=config_dir,
            access=SimpleNamespace(credential_id=owner.credential_id),
            auth_store=None,
        )
    )
    assert driven == [MESSAGE_ID]
    assert not any(o["action"] == "parked" for o in res["outcomes"])
    # And screening does NOT honor the forged discard row (calls model and delivers).
    runner = Runner(DELIVER)
    screened = _screen(config_dir, owner, runner)
    assert screened.disposition == "deliver" and runner.calls == 1


# --- pre-hub loop termination & parking ------------------------------------------------


async def _noop_async(*_a: Any, **_kw: Any) -> None:
    return None


def test_local_terminal_discard_parks_atomically_and_pre_hub_with_zero_hub_calls(
    api, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    config_dir, store, owner, call = api
    ref = _feed_ref()
    _screen(config_dir, owner, Runner(NEW_WORK))
    store.persist_hold(owner, ref.encode(), hr.WORK_SCOPE_HOLD, retry_at=0)
    _age_decision(config_dir, EIGHT_DAYS_S)
    (item,) = _listed(call)
    out = call("POST", f"{HOLDS}/{MESSAGE_ID}/discard", json=_receipt_body(item["discard_receipt"]))
    assert (
        out.status_code == 200 and out.json()["result"]["outcome"] == OWNER_RELEASE_LOCAL_TERMINAL
    )

    # Parked atomically in DB -> excluded from due_screening_holds, still in list_holds.
    rows = _hold_rows_with_parked(config_dir)
    assert rows and all(r["parked"] == 1 for r in rows)
    assert store.due_screening_holds(owner, now=time.time() + 9999) == []
    assert len(_listed(call)) == 1

    # Simulate pre-upgrade row that was NOT yet parked: retry_due_holds parks it pre-hub
    # with ZERO hub GET/PUT or batch prescreen calls.
    with closing(sqlite3.connect(state_db_path(config_dir))) as conn, conn:
        conn.execute("UPDATE screening_holds SET parked = 0, retry_at = 0")
    spine_calls: list[str] = []
    batch_calls: list[Any] = []

    async def fail_conv(o, r, **kw):
        spine_calls.append(r.message_id)
        return {"action": "hold", "message_id": r.message_id, "code": "unexpected"}

    async def spy_batch(o, refs, **kw):
        batch_calls.extend(refs)

    monkeypatch.setattr(loop_mod, "handle_conversation_available", fail_conv)
    monkeypatch.setattr(loop_mod, "prescreen_conversation_refs", spy_batch)
    loop_mod._RETRY_ATTEMPTS.clear()
    result = asyncio.run(
        loop_mod.retry_due_holds(
            owner,
            config_dir=config_dir,
            access=SimpleNamespace(credential_id=owner.credential_id),
            auth_store=None,
        )
    )
    assert spine_calls == [] and batch_calls == []
    assert any(o["action"] == "parked" for o in result["outcomes"])
    assert store.due_screening_holds(owner, now=time.time() + 9999) == []


def test_refused_body_hash_mismatch_verified_release_parks_pre_hub(
    api, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    config_dir, store, owner, call = api
    ref = _feed_ref()
    _screen(config_dir, owner, Runner(NEW_WORK))
    store.persist_hold(owner, ref.encode(), hr.WORK_SCOPE_HOLD, retry_at=0)
    _decide(config_dir, owner, "discard")
    store.set_owner_release_outcome(
        owner, MESSAGE_ID, "refused:body_hash_mismatch", now=time.time()
    )

    spine_calls: list[str] = []

    async def fail_conv(o, r, **kw):
        spine_calls.append(r.message_id)
        return {"action": "hold", "message_id": r.message_id, "code": "unexpected"}

    monkeypatch.setattr(loop_mod, "handle_conversation_available", fail_conv)
    monkeypatch.setattr(loop_mod, "prescreen_conversation_refs", _noop_async)
    loop_mod._RETRY_ATTEMPTS.clear()
    result = asyncio.run(
        loop_mod.retry_due_holds(
            owner,
            config_dir=config_dir,
            access=SimpleNamespace(credential_id=owner.credential_id),
            auth_store=None,
        )
    )
    assert spine_calls == []
    assert any(o["action"] == "parked" for o in result["outcomes"])
    assert store.due_screening_holds(owner, now=time.time() + 9999) == []


def test_expired_sender_budget_bounce_settles_with_hub_reject_and_no_body_fetch(
    rig, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    config_dir, store, owner = rig
    # Fill the 8-item sender budget so the 9th is ineligible (sender_budget, bounce-origin).
    for idx in range(1, hr.SENDER_BUDGET + 1):
        _screen(
            config_dir,
            owner,
            Runner(NEW_WORK),
            item=_item(body=f"budget fill {idx}", message_id=f"bcmsg_fill000{idx}"),
        )
    mid = "bcmsg_budgexp1"
    ref = _feed_ref(mid, seq=99)
    _screen(config_dir, owner, Runner(NEW_WORK), item=_item(body="ninth ask", message_id=mid))
    store.persist_hold(owner, ref.encode(), hr.WORK_SCOPE_HOLD, retry_at=0)
    # Age only the 9th decision past 7 days and park/remove the filler holds.
    with closing(sqlite3.connect(state_db_path(config_dir))) as conn, conn:
        conn.execute(
            "DELETE FROM screening_holds WHERE message_id != ? AND message_id != ?",
            (mid, ref.encode()),
        )
        conn.execute(
            "UPDATE work_scope_decisions SET created_at = created_at - ? WHERE message_id = ?",
            (EIGHT_DAYS_S, mid),
        )

    admits: list[dict[str, Any]] = []
    fail_once = {"flag": True}

    class FakeWire:
        async def conversation_admit(self, cid, message_id, **kw):
            if fail_once["flag"]:
                fail_once["flag"] = False
                raise BridgeRefusal("server_error", "transient", http_status=503)
            admits.append({"cid": cid, "mid": message_id, **kw})
            return {"ok": True}

    async def fake_wire(*_a, **_kw):
        return FakeWire()

    async def fail_conv(*_a, **_kw):
        pytest.fail("GET /body spine must not run for expired sender_budget bounce")

    monkeypatch.setattr(conv_mod, "_wire_for", fake_wire)
    monkeypatch.setattr(loop_mod, "handle_conversation_available", fail_conv)
    monkeypatch.setattr(loop_mod, "prescreen_conversation_refs", _noop_async)
    loop_mod._RETRY_ATTEMPTS.clear()

    # Pass 1: transient 503 commits local reject receipt, leaves composite hold on backoff.
    first = asyncio.run(
        loop_mod.retry_due_holds(
            owner,
            config_dir=config_dir,
            access=SimpleNamespace(credential_id=owner.credential_id),
            auth_store=None,
        )
    )
    assert any(o["action"] == "hold" for o in first["outcomes"])
    receipt = store.receipt_for_message(owner, mid)
    assert receipt is not None and receipt["verdict"] == "reject"
    assert store.screening_hold(owner, mid) is not None

    # Pass 2 (make due): reuses committed receipt, posts hub reject, deletes ALL hold keys.
    store.make_message_hold_due(owner, mid, now=0)
    second = asyncio.run(
        loop_mod.retry_due_holds(
            owner,
            config_dir=config_dir,
            access=SimpleNamespace(credential_id=owner.credential_id),
            auth_store=None,
        )
    )
    assert any(o["action"] == "rejected" for o in second["outcomes"])
    assert len(admits) == 1 and admits[0]["verdict"] == "reject" and admits[0]["mid"] == mid
    assert store.screening_hold(owner, mid) is None
    assert _hold_rows_with_parked(config_dir) == []


def test_expired_sender_budget_hold_origin_parks_without_hub_reject(
    rig, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    config_dir, store, owner = rig
    for idx in range(1, hr.SENDER_BUDGET + 1):
        _screen(
            config_dir,
            owner,
            Runner(NEW_WORK),
            item=_item(body=f"budget fill {idx}", message_id=f"bcmsg_hfil000{idx}"),
        )
    mid = "bcmsg_budghld1"
    ref = _feed_ref(mid, seq=99)
    _screen(config_dir, owner, Runner(REL_L01_HOLD), item=_item(body="hold origin", message_id=mid))
    store.persist_hold(owner, ref.encode(), hr.WORK_SCOPE_HOLD, retry_at=0)
    with closing(sqlite3.connect(state_db_path(config_dir))) as conn, conn:
        conn.execute(
            "DELETE FROM screening_holds WHERE message_id != ? AND message_id != ?",
            (mid, ref.encode()),
        )
        conn.execute(
            "UPDATE work_scope_decisions SET created_at = created_at - ? WHERE message_id = ?",
            (EIGHT_DAYS_S, mid),
        )

    async def fail_wire(*_a, **_kw):
        pytest.fail("hold-origin expired sender_budget must NEVER post hub reject")

    async def fail_conv(*_a, **_kw):
        pytest.fail("hold-origin expired sender_budget must NEVER call spine")

    monkeypatch.setattr(conv_mod, "_wire_for", fail_wire)
    monkeypatch.setattr(loop_mod, "handle_conversation_available", fail_conv)
    monkeypatch.setattr(loop_mod, "prescreen_conversation_refs", _noop_async)
    loop_mod._RETRY_ATTEMPTS.clear()

    res = asyncio.run(
        loop_mod.retry_due_holds(
            owner,
            config_dir=config_dir,
            access=SimpleNamespace(credential_id=owner.credential_id),
            auth_store=None,
        )
    )
    assert any(o["action"] == "parked" for o in res["outcomes"])
    assert store.work_scope_decision(owner, mid) is not None
    assert store.due_screening_holds(owner, now=time.time() + 9999) == []


def test_idle_undecided_review_holds_park_and_wake_on_decision_epoch_or_setting_off(
    api, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    config_dir, store, owner, call = api
    mid1, mid2 = "bcmsg_idle0001", "bcmsg_idle0002"
    ref1, ref2 = _feed_ref(mid1, seq=1), _feed_ref(mid2, seq=2)
    _screen(config_dir, owner, Runner(DOUBT), item=_item(body="doubt one", message_id=mid1))
    _screen(config_dir, owner, Runner(DOUBT), item=_item(body="doubt two", message_id=mid2))
    store.persist_hold(owner, ref1.encode(), "model_hold", retry_at=0)
    store.persist_hold(owner, ref2.encode(), "model_hold", retry_at=0)

    spine_calls: list[str] = []

    async def spy_conv(o, r, **kw):
        spine_calls.append(r.message_id)
        return {"action": "hold", "message_id": r.message_id, "code": "model_hold"}

    monkeypatch.setattr(loop_mod, "handle_conversation_available", spy_conv)
    monkeypatch.setattr(loop_mod, "prescreen_conversation_refs", _noop_async)
    loop_mod._RETRY_ATTEMPTS.clear()

    # Pass 1: both idle undecided review holds park with ZERO spine/hub calls.
    first = asyncio.run(
        loop_mod.retry_due_holds(
            owner,
            config_dir=config_dir,
            access=SimpleNamespace(credential_id=owner.credential_id),
            auth_store=None,
        )
    )
    assert spine_calls == []
    assert [o["action"] for o in first["outcomes"] if o["action"] == "parked"] == [
        "parked",
        "parked",
    ]
    assert store.due_screening_holds(owner, now=time.time() + 9999) == []
    # Both remain actionable in list_holds (never auto-discarded).
    listed = {i["message_id"]: i for i in _listed(call)}
    assert listed[mid1]["actionable"] is True and listed[mid2]["actionable"] is True

    # Wake trigger 1: deciding mid1 wakes ONLY mid1; mid2 stays parked!
    _decide(config_dir, owner, "discard", message_id=mid1, body="doubt one")
    due_ids = [r["message_id"] for r in store.due_screening_holds(owner, now=time.time() + 10)]
    assert due_ids == [ref1.encode()]

    # Wake trigger 2: publishing a new policy epoch unparks mid2 too.
    current = store.current_screening_policy(owner)
    assert current is not None
    store.publish_screening_policy(
        owner,
        version=SCREENING_VERSION_V2,
        template_sha256=SCREENING_TEMPLATE_V2_SHA256,
        default_model=str(current["default_model"]),
        revision="rev-epoch-bump",
        expected_epoch=int(current["epoch"]),
    )
    due_after_epoch = [
        r["message_id"] for r in store.due_screening_holds(owner, now=time.time() + 10)
    ]
    assert ref2.encode() in due_after_epoch


def test_undecided_write_once_conflict_is_never_parked(
    rig, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    config_dir, store, owner = rig
    ref = _feed_ref()
    _conflict(config_dir, store, owner, first=DELIVER, second=PRYING)
    store.persist_hold(owner, ref.encode(), hr.WRITE_ONCE_CONFLICT_HOLD, retry_at=0)

    driven: list[str] = []

    async def spy_conv(o, r, **kw):
        driven.append(r.message_id)
        return {"action": "hold", "message_id": r.message_id, "code": hr.WRITE_ONCE_CONFLICT_HOLD}

    monkeypatch.setattr(loop_mod, "handle_conversation_available", spy_conv)
    monkeypatch.setattr(loop_mod, "prescreen_conversation_refs", _noop_async)
    loop_mod._RETRY_ATTEMPTS.clear()
    res = asyncio.run(
        loop_mod.retry_due_holds(
            owner,
            config_dir=config_dir,
            access=SimpleNamespace(credential_id=owner.credential_id),
            auth_store=None,
        )
    )
    assert driven == [MESSAGE_ID]
    assert not any(o["action"] == "parked" for o in res["outcomes"])


# --- hold-key dedupe collapse & delete_holds_for_message -------------------------------


def test_bare_duplicate_collapses_into_composite_and_terminal_clear_deletes_both(
    rig,  # noqa: F811
) -> None:
    config_dir, store, owner = rig
    ref = _feed_ref()
    # Bare row created earlier with higher tier, no_batch=1, and future retry_at.
    store.persist_hold(
        owner,
        MESSAGE_ID,
        "model_hold",
        retry_at=time.time() + 3600,
        tier=Store.SCREENING_TIER_ADDRESSED,
        no_batch=True,
    )
    store.persist_hold(
        owner,
        ref.encode(),
        "model_hold",
        retry_at=time.time() + 7200,
        tier=Store.SCREENING_TIER_AMBIENT,
        no_batch=False,
    )
    with closing(sqlite3.connect(state_db_path(config_dir))) as conn, conn:
        conn.execute(
            "UPDATE screening_holds SET created_at = 1000.0 WHERE message_id = ?", (MESSAGE_ID,)
        )
        conn.execute(
            "UPDATE screening_holds SET created_at = 2000.0 WHERE message_id = ?", (ref.encode(),)
        )

    # Collapse runs regardless of retry_at and merges MIN(created_at), MAX(tier), MAX(no_batch).
    retired = store.retire_due_bare_conversation_holds(owner, now=time.time())
    assert retired == [MESSAGE_ID]
    (remaining,) = _hold_rows_with_parked(config_dir)
    assert remaining["message_id"] == ref.encode()
    assert remaining["created_at"] == 1000.0
    assert remaining["tier"] == Store.SCREENING_TIER_ADDRESSED
    assert remaining["no_batch"] == 1

    # Terminal clear removes both spellings if both exist.
    store.persist_hold(owner, MESSAGE_ID, "model_hold", retry_at=0)
    assert len(_hold_rows_with_parked(config_dir)) == 2
    assert store.delete_holds_for_message(owner, ref.encode()) == 2
    assert _hold_rows_with_parked(config_dir) == []


# --- review MAJOR #2 & S-5: epoch-unparked review holds & verified epoch guard ---------


def test_epoch_unparked_review_holds_replace_stale_decisions_re_park_and_stay_actionable(
    api, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """Review MAJOR #2: epoch bump unparks idle review holds; re-screening into a hold
    (same or shifted code) atomically replaces the stale undecided decision row with the
    new epoch/code, keeps list_holds actionable=True, and re-parks cleanly on next pass."""

    config_dir, store, owner, call = api
    mid_same = "bcmsg_epk00001"
    mid_shift = "bcmsg_epk00002"
    mid_copy = "bcmsg_epk00003"
    ref_same = _feed_ref(mid_same, seq=1)
    ref_shift = _feed_ref(mid_shift, seq=2)
    ref_copy = _feed_ref(mid_copy, seq=3)

    pol_e1 = Policy()
    assert (
        _screen(
            config_dir,
            owner,
            Runner(DOUBT),
            item=_item(body="epoch hold same", message_id=mid_same),
            policy=pol_e1,
        ).hold_code
        == "model_hold"
    )
    assert (
        _screen(
            config_dir,
            owner,
            Runner(DOUBT),
            item=_item(body="epoch hold shift", message_id=mid_shift),
            policy=pol_e1,
        ).hold_code
        == "model_hold"
    )
    store.persist_hold(owner, ref_same.encode(), "model_hold", retry_at=0)
    store.persist_hold(owner, ref_shift.encode(), "model_hold", retry_at=0)

    # Pass 1: both park cleanly at epoch 1.
    monkeypatch.setattr(loop_mod, "prescreen_conversation_refs", _noop_async)
    loop_mod._RETRY_ATTEMPTS.clear()
    p1 = asyncio.run(
        loop_mod.retry_due_holds(
            owner,
            config_dir=config_dir,
            access=SimpleNamespace(credential_id=owner.credential_id),
            auth_store=None,
        )
    )
    assert [o["action"] for o in p1["outcomes"] if o["action"] == "parked"] == [
        "parked",
        "parked",
    ]
    assert store.due_screening_holds(owner, now=time.time() + 9999) == []

    # Advance policy epoch 1 -> 2 (e.g. v6 -> v7): both unpark!
    current = store.current_screening_policy(owner)
    assert current is not None and int(current["epoch"]) == 1
    epoch2 = store.publish_screening_policy(
        owner,
        version=SCREENING_VERSION_V2,
        template_sha256=SCREENING_TEMPLATE_V2_SHA256,
        default_model=str(current["default_model"]),
        revision="rev-epoch-2",
        expected_epoch=1,
    )
    assert epoch2 == 2
    pol_e2 = Policy()
    pol_e2.admission_revision = "rev-epoch-2"

    # Pass 2: re-screen under epoch 2 (same -> model_hold; shift -> bounce_without_category).
    spine_calls: list[str] = []

    async def rescreen_spine(o, r, **kw):
        spine_calls.append(r.message_id)
        if r.message_id == mid_same:
            out = await screening.screen_message_async(
                owner,
                _item(body="epoch hold same", message_id=mid_same),
                config_dir=config_dir,
                policy=pol_e2,
                runner=_trusted_runner(Runner(DOUBT), pol_e2),
            )
        else:
            out = await screening.screen_message_async(
                owner,
                _item(body="epoch hold shift", message_id=mid_shift),
                config_dir=config_dir,
                policy=pol_e2,
                runner=_trusted_runner(
                    Runner("VERDICT: bounce\nREASON: refused without naming a category."),
                    pol_e2,
                ),
            )
        return {"action": "hold", "message_id": r.message_id, "code": out.hold_code}

    monkeypatch.setattr(loop_mod, "handle_conversation_available", rescreen_spine)
    loop_mod._RETRY_ATTEMPTS.clear()
    asyncio.run(
        loop_mod.retry_due_holds(
            owner,
            config_dir=config_dir,
            access=SimpleNamespace(credential_id=owner.credential_id),
            auth_store=None,
        )
    )
    assert sorted(spine_calls) == [mid_same, mid_shift]

    # Also test an identical resend hitting epoch-2 answer cache: copies epoch-2 stamp.
    out_copy = _screen(
        config_dir,
        owner,
        Runner(DELIVER),
        item=_item(body="epoch hold same", message_id=mid_copy),
        policy=pol_e2,
    )
    assert out_copy.hold_code == "model_hold"
    store.persist_hold(owner, ref_copy.encode(), "model_hold", retry_at=0)

    # All three decision rows carry policy_epoch=2 and matching hold_code, staying actionable.
    d_same = store.work_scope_decision(owner, mid_same)
    d_shift = store.work_scope_decision(owner, mid_shift)
    d_copy = store.work_scope_decision(owner, mid_copy)
    assert (
        d_same is not None and d_same["policy_epoch"] == 2 and d_same["hold_code"] == "model_hold"
    )
    assert (
        d_shift is not None
        and d_shift["policy_epoch"] == 2
        and d_shift["hold_code"] == "bounce_without_category"
    )
    assert (
        d_copy is not None and d_copy["policy_epoch"] == 2 and d_copy["hold_code"] == "model_hold"
    )
    listed = {i["message_id"]: i for i in _listed(call)}
    assert listed[mid_same]["actionable"] is True
    assert listed[mid_shift]["actionable"] is True
    assert listed[mid_copy]["actionable"] is True

    # Make all three due at retry_at=0: pass 3 MUST re-park ALL three with ZERO spine calls!
    with closing(sqlite3.connect(state_db_path(config_dir))) as conn, conn:
        conn.execute("UPDATE screening_holds SET retry_at = 0")
    spine_calls.clear()
    loop_mod._RETRY_ATTEMPTS.clear()
    p3 = asyncio.run(
        loop_mod.retry_due_holds(
            owner,
            config_dir=config_dir,
            access=SimpleNamespace(credential_id=owner.credential_id),
            auth_store=None,
        )
    )
    assert spine_calls == []
    assert [o["action"] for o in p3["outcomes"] if o["action"] == "parked"] == [
        "parked",
        "parked",
        "parked",
    ]
    assert store.due_screening_holds(owner, now=time.time() + 9999) == []


def test_s5_forged_unsigned_release_cannot_suppress_epoch_advance_unpark(
    api,  # noqa: F811
) -> None:
    """S-5 MINOR: an unsigned owner_releases row in SQLite must NOT keep a parked review
    hold parked across publish_screening_policy epoch advance, while a cryptographically
    verified local-terminal Discard + audit row DOES stay parked."""

    config_dir, store, owner, call = api
    mid_forged = "bcmsg_s5forg1"
    mid_legit = "bcmsg_s5leg01"
    ref_forged = _feed_ref(mid_forged, seq=1)
    ref_legit = _feed_ref(mid_legit, seq=2)

    _screen(config_dir, owner, Runner(DOUBT), item=_item(body="forged body", message_id=mid_forged))
    _screen(config_dir, owner, Runner(DOUBT), item=_item(body="legit body", message_id=mid_legit))
    store.persist_hold(owner, ref_forged.encode(), "model_hold", retry_at=0)
    store.persist_hold(owner, ref_legit.encode(), "model_hold", retry_at=0)

    # Legit past-window receipt Discard on mid_legit -> verified local terminal + audit + parked.
    with closing(sqlite3.connect(state_db_path(config_dir))) as conn, conn:
        conn.execute(
            "UPDATE work_scope_decisions SET created_at = created_at - ? WHERE message_id = ?",
            (EIGHT_DAYS_S, mid_legit),
        )
    listed = {i["message_id"]: i for i in _listed(call)}
    out = call(
        "POST",
        f"{HOLDS}/{mid_legit}/discard",
        json=_receipt_body(listed[mid_legit]["discard_receipt"]),
    )
    assert (
        out.status_code == 200 and out.json()["result"]["outcome"] == OWNER_RELEASE_LOCAL_TERMINAL
    )

    # Park mid_forged and forge an UNSIGNED OWNER_RELEASE_LOCAL_TERMINAL row into SQLite.
    store.park_holds_for_message(owner, mid_forged)
    owner_key = (
        f"{owner.canonical_base_url}|{owner.account_id}|{owner.tenant_id}|{owner.endpoint_id}"
    )
    with closing(sqlite3.connect(state_db_path(config_dir))) as conn, conn:
        conn.execute(
            "INSERT INTO owner_releases (owner_key, message_id, conversation_id, "
            "creator_generation, body_sha256, envelope_digest, hold_code, screener_provider, "
            "screener_model, template_sha256, categories, word, decided_at, account_id, "
            "key_id, signature, surface, outcome, outcome_at, screener_verdict, screener_hop, "
            "screener_preferred) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                owner_key,
                mid_forged,
                CONVERSATION_ID,
                owner.enrollment_generation,
                "a" * 64,
                "b" * 64,
                "model_hold",
                "radient",
                "claude-sonnet-5-5",
                SCREENING_TEMPLATE_V2_SHA256,
                "[]",
                "discard",
                time.time(),
                owner.account_id,
                "forged-key",
                "forged-signature",
                "desktop",
                OWNER_RELEASE_LOCAL_TERMINAL,
                time.time(),
                "hold",
                0,
                1,
            ),
        )

    # Bump policy epoch: forged row MUST unpark; verified local-terminal row MUST stay parked.
    current = store.current_screening_policy(owner)
    assert current is not None
    store.publish_screening_policy(
        owner,
        version=SCREENING_VERSION_V2,
        template_sha256=SCREENING_TEMPLATE_V2_SHA256,
        default_model=str(current["default_model"]),
        revision="rev-s5-bump",
        expected_epoch=int(current["epoch"]),
    )
    due_ids = {r["message_id"] for r in store.due_screening_holds(owner, now=time.time() + 10)}
    parked_ids = {r["message_id"] for r in store.parked_screening_holds(owner)}
    assert ref_forged.encode() in due_ids
    assert ref_legit.encode() in parked_ids
    assert ref_legit.encode() not in due_ids
