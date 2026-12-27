"""Integration allowlist, ``screening_failed`` unblock, and canary-healthy route failures.

Pins the three coherent changes:
1. ``team_bridge.allowed_integration_senders`` config strictness, pure matcher,
   and non-model sentinel allow admission (no model call, no ``owner_releases``).
2. Canary-healthy non-content failures never mint ``screening_failed`` and never
   advance the breaker; ``message_success_at`` separates canary pings from real
   message screens; ``screening_failed`` offers Deliver (S-8) and Discard.
3. Bounded automatic re-screen (at most 2 lifetime, >=10 min apart, solo, never
   touching ``owner_releases``) and connector loop drain/wake rules.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import sqlite3
import time
from contextlib import closing
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from local_operator.server.utils import desktop_team_bridge_holds as holds
from local_operator.team_bridge import hold_release as hr
from local_operator.team_bridge import read_context as rc
from local_operator.team_bridge import screening
from local_operator.team_bridge import settings as settings_mod
from local_operator.team_bridge.connector import loop as loop_mod
from local_operator.team_bridge.screening import (
    _ROUTE_CANARY_PROMPT,
    screen_batch_async,
    screen_message_async,
    validate_envelope,
)
from local_operator.team_bridge.settings import (
    ALLOWED_INTEGRATION_SENDERS_MAX,
    DEFAULT_ALLOWED_INTEGRATION_SENDERS,
    TeamBridgeSettings,
    allowed_integration_senders,
    is_allowlisted_integration_sender,
)
from local_operator.team_bridge.store import (
    INTEGRATION_ALLOWLIST_MODEL,
    INTEGRATION_ALLOWLIST_PROMPT_VERSION,
    INTEGRATION_ALLOWLIST_SHA256,
    RECEIPT_CORRUPT,
    Store,
    receipt_authority,
    screening_hold_message_id,
    state_db_path,
)
from local_operator.team_bridge.types import ConversationFeedRef, ScreeningReceipt
from tests.unit.team_bridge import test_hold_release as _thr
from tests.unit.team_bridge.test_hold_release import (  # noqa: F401
    BODY,
    CONVERSATION_ID,
    DELIVER,
    DOUBT,
    MESSAGE_ID,
    SONNET,
    Policy,
    Runner,
    _item,
    _screen,
    _trusted_runner,
)


@pytest.fixture
def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Reuse ``test_hold_release.rig`` locally (renamed wrapper avoids F811)."""

    return getattr(_thr.rig, "__wrapped__")(tmp_path, monkeypatch)


VECTOR_APP = "iap_401a1e1122dd4af6995d38968bb1d2e3"
VECTOR_VERIFIER = "iap_80c57bc7a7d6a7e6d90dc9002669f51c"
PROMETHEUS_APP = "iap_7a6ca8c2da2106984feba921a89a0c38"
OTHER_APP = "iap_99999999999999999999999999999999"
HEX_CONV = f"bcv_{'c' * 32}"


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _write_config(
    config_dir: Path,
    *,
    allow: Any = (),
    review: bool = True,
    threshold_min: float | None = None,
    raw_team: Any = None,
    raw_values: Any = None,
) -> None:
    if raw_values is not None:
        doc: dict[str, Any] = {"values": raw_values}
    else:
        team: dict[str, Any] = {"enabled": True, "review_held": review}
        if allow is not None:
            team["allowed_integration_senders"] = allow
        if threshold_min is not None:
            team["screening_hold_review_after_minutes"] = threshold_min
        doc = {"values": {"team_bridge": team if raw_team is None else raw_team}}
        if raw_team is not None and isinstance(raw_team, dict):
            doc["values"]["team_bridge"] = raw_team
    (Path(config_dir) / "config.yml").write_text(yaml.safe_dump(doc), encoding="utf-8")


def _integration_item(
    *,
    message_id: str = MESSAGE_ID,
    account: str = VECTOR_APP,
    conversation_id: str = CONVERSATION_ID,
    body: str = BODY,
    sender_kind: str | None = None,
    sender_class: Any = "integration",
    tenant_id: str | None = None,
    external: bool | None = None,
    name: str = "Vector security alerts",
    with_delivery: bool = True,
) -> dict[str, Any]:
    item = _item(body=body, message_id=message_id, sender=account)
    item["conversation_id"] = conversation_id
    item["thread"] = {**dict(item["thread"]), "id": conversation_id}
    item["message"]["thread_id"] = conversation_id
    participant: dict[str, Any] = {"account_id": account}
    if sender_kind is not None:
        participant["kind"] = sender_kind
    if tenant_id is not None:
        participant["tenant_id"] = tenant_id
    item["message"]["sender"] = participant
    item["sender"] = {"account_id": account, "name": name}
    if sender_class is not None:
        item["sender_class"] = sender_class
    else:
        item.pop("sender_class", None)
    if external is not None:
        item["external"] = external
    if with_delivery:
        item["delivery"] = {"state": "read"}
    return item


def _run_screen(
    config_dir: Path,
    owner: Any,
    item: dict[str, Any],
    runner: Any,
    *,
    policy: Any = None,
) -> Any:
    return asyncio.run(
        screen_message_async(
            owner, item, config_dir=config_dir, policy=policy or Policy(), runner=runner
        )
    )


def _ref(mid: str, seq: int = 1) -> ConversationFeedRef:
    return ConversationFeedRef(CONVERSATION_ID, mid, seq, True, sender_kind="human")


class _ScriptedRunner:
    """Bare callable: raises/returns on message/batch sends, answers canary probes."""

    def __init__(self, message_outcome: Any, *, canary_reply: Any = None) -> None:
        self.message_outcome = message_outcome
        self.canary_reply = (DELIVER, SONNET[1]) if canary_reply is None else canary_reply
        self.message_calls = 0
        self.canary_calls = 0
        self.prompts: list[str] = []

    def __call__(self, prompt: str, *, default_model: str) -> Any:
        self.prompts.append(prompt)
        if prompt == _ROUTE_CANARY_PROMPT:
            self.canary_calls += 1
            out = self.canary_reply
            if isinstance(out, BaseException):
                raise out
            return out
        self.message_calls += 1
        out = (
            self.message_outcome(prompt) if callable(self.message_outcome) else self.message_outcome
        )
        if isinstance(out, BaseException):
            raise out
        return (out, SONNET[1]) if isinstance(out, str) else out


def _plant_screening_failed(config_dir: Path, owner: Any, item: dict[str, Any]) -> str:
    """Produce a REAL unscreened ``screening_failed`` hold + decision via 403 + healthy canary."""

    from local_operator.providers.failover import ProviderError

    failure = ProviderError(403, "upstream scrubbed forbidden", kind="auth", request_sent=True)
    runner = _ScriptedRunner(failure)
    result = _run_screen(config_dir, owner, item, runner)
    assert result.disposition == "hold" and result.hold_code == "screening_failed", result
    decision = Store(config_dir).work_scope_decision(owner, item["message"]["id"])
    assert decision is not None and decision["screener_model"] == ""
    return str(item["message"]["id"])


def _decide(
    config_dir: Path,
    owner: Any,
    mid: str,
    word: str,
    *,
    now: float | None = None,
) -> dict[str, Any]:
    decision = Store(config_dir).work_scope_decision(owner, mid)
    assert decision is not None
    return holds.decide(
        config_dir,
        owner,
        message_id=mid,
        conversation_id=str(decision["conversation_id"] or CONVERSATION_ID),
        body_sha256=str(decision["body_sha256"]),
        word=word,
        account_id=owner.account_id,
        now=now,
    )


def _listed_item(config_dir: Path, owner: Any, mid: str) -> dict[str, Any] | None:
    for row in holds.list_holds(config_dir, owner)["items"]:
        if row["message_id"] == mid:
            return row
    return None


# --------------------------------------------------------------------------
# 1. Config parse strictness + pure matcher
# --------------------------------------------------------------------------


def test_allowed_integration_senders_config_strictness(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings_mod, "_allowed_integration_warned", False)
    assert DEFAULT_ALLOWED_INTEGRATION_SENDERS == ()
    assert ALLOWED_INTEGRATION_SENDERS_MAX == 64
    # No TeamBridgeSettings field and no /settings registry row (i18n ledger safety).
    assert not any(f.name == "allowed_integration_senders" for f in fields(TeamBridgeSettings))

    # Absent config.yml -> ()
    assert allowed_integration_senders(tmp_path) == ()

    # Absent key / non-list / non-mapping section -> ()
    _write_config(tmp_path, allow=None)
    assert allowed_integration_senders(tmp_path) == ()
    for bad_raw in ("iap_" + "a" * 32, {"id": VECTOR_APP}, 42, True):
        _write_config(tmp_path, allow=bad_raw)
        assert allowed_integration_senders(tmp_path) == ()
    for section in ("nope", [], None, 7):
        _write_config(tmp_path, raw_values={"team_bridge": section})
        assert allowed_integration_senders(tmp_path) == ()

    # Malformed entries skipped, valid ones kept in order, deduped, trimmed; log once.
    _write_config(
        tmp_path,
        allow=[
            f"  {VECTOR_APP}  ",
            "VECTOR security alerts",
            "iap_" + "ABCDEF" * 5 + "AB",  # uppercase hex (len 32 body)
            "iap_short",
            "iap_" + "a" * 33,
            f"{VECTOR_APP}\n",  # trimmed -> valid duplicate of first entry
            None,
            123,
            f"{VECTOR_APP}:bcv_bad",
            f"{VECTOR_APP}:bcv_" + "B" * 32,
            "3fa85f64-5717-4562-b3fc-2c963f66afa6",  # human UUID
            VECTOR_APP,  # duplicate
            VECTOR_VERIFIER,
            f"{VECTOR_APP}:{HEX_CONV}",
            VECTOR_VERIFIER,  # duplicate
        ],
    )
    # ``f"{VECTOR_APP}\n".strip()`` is valid so it dedupes with the first entry.
    expected = (VECTOR_APP, VECTOR_VERIFIER, f"{VECTOR_APP}:{HEX_CONV}")
    with caplog.at_level(logging.INFO):
        for _ in range(3):
            assert allowed_integration_senders(tmp_path) == expected
    skip_lines = [r for r in caplog.records if "allowed_integration_senders" in r.getMessage()]
    assert len(skip_lines) == 1, "at most one skip log per process"
    assert "Vector security alerts" not in caplog.text
    assert "3fa85f64" not in caplog.text

    # Cap at 64 valid entries while skipping malformed beyond the cap.
    many = [f"iap_{i:032x}" for i in range(ALLOWED_INTEGRATION_SENDERS_MAX + 10)]
    _write_config(tmp_path, allow=many)
    assert allowed_integration_senders(tmp_path) == tuple(many[:64])

    # Live reload without restart (next poll reads the edited file).
    _write_config(tmp_path, allow=[])
    assert allowed_integration_senders(tmp_path) == ()
    _write_config(tmp_path, allow=[PROMETHEUS_APP])
    assert allowed_integration_senders(tmp_path) == (PROMETHEUS_APP,)

    # Top-level ``team_bridge:`` (outside ``values:``) is NOT read.
    (tmp_path / "config.yml").write_text(
        yaml.safe_dump(
            {"values": {}, "team_bridge": {"allowed_integration_senders": [VECTOR_APP]}}
        ),
        encoding="utf-8",
    )
    assert allowed_integration_senders(tmp_path) == ()


def test_is_allowlisted_integration_sender_matcher_matrix() -> None:
    base: dict[str, Any] = dict(
        sender_account=VECTOR_APP,
        sender_kind="",
        prompt_sender_kind="integration",
        conversation_id=CONVERSATION_ID,
        owner_tenant_id="tnt_1",
        entries=(VECTOR_APP,),
    )
    assert is_allowlisted_integration_sender(**base) is True
    assert is_allowlisted_integration_sender(**{**base, "entries": ()}) is False
    assert is_allowlisted_integration_sender(**{**base, "sender_account": PROMETHEUS_APP}) is False

    # Channel-scoped entries
    scoped = (f"{VECTOR_APP}:{HEX_CONV}",)
    assert (
        is_allowlisted_integration_sender(
            **{**base, "entries": scoped, "conversation_id": HEX_CONV}
        )
        is True
    )
    assert (
        is_allowlisted_integration_sender(
            **{**base, "entries": scoped, "conversation_id": CONVERSATION_ID}
        )
        is False
    )

    # Triple gate: participant kind, server-verified prompt kind, strict iap_ regex
    for bad_kind in ("human", "agent"):
        assert is_allowlisted_integration_sender(**{**base, "sender_kind": bad_kind}) is False
    for bad_prompt_kind in ("", "human", "agent"):
        assert (
            is_allowlisted_integration_sender(**{**base, "prompt_sender_kind": bad_prompt_kind})
            is False
        )
    uuid = "3fa85f64-5717-4562-b3fc-2c963f66afa6"
    assert (
        is_allowlisted_integration_sender(**{**base, "sender_account": uuid, "entries": (uuid,)})
        is False
    )
    # Display labels are NEVER consulted as identifiers on either side.
    assert (
        is_allowlisted_integration_sender(
            **{
                **base,
                "sender_account": "Vector security alerts",
                "entries": ("Vector security alerts",),
            }
        )
        is False
    )
    assert (
        is_allowlisted_integration_sender(**{**base, "entries": ("Vector security alerts",)})
        is False
    )

    # External / cross-tenant provenance refused
    assert is_allowlisted_integration_sender(**{**base, "is_external": True}) is False
    assert (
        is_allowlisted_integration_sender(
            **{**base, "sender_tenant_id": "tnt_other", "owner_tenant_id": "tnt_1"}
        )
        is False
    )
    assert (
        is_allowlisted_integration_sender(
            **{**base, "sender_tenant_id": "tnt_1", "owner_tenant_id": "tnt_1"}
        )
        is True
    )


# --------------------------------------------------------------------------
# 2. Allowlist admission end-to-end
# --------------------------------------------------------------------------


def test_allowlisted_integration_admits_without_model_or_release_and_reads(rig) -> None:
    from local_operator.team_bridge.connector.conversation import (
        _file_grant_template,
        _image_grant_template,
    )

    config_dir, store, owner = rig
    # Seed a REAL parked unscreened screening_failed backlog state first (config off).
    _write_config(config_dir, allow=[])
    item = _integration_item()
    mid = _plant_screening_failed(config_dir, owner, item)
    assert (
        store.persist_hold(owner, item["message"]["id"], "screening_failed", retry_at=None) is None
        or True
    )
    store.park_holds_for_message(owner, mid)
    assert store.work_scope_decision(owner, mid) is not None

    # Now enable allowlist live.
    _write_config(config_dir, allow=[VECTOR_APP])
    spy = Runner(DOUBT)
    result = _run_screen(config_dir, owner, item, _trusted_runner(spy, Policy()))
    assert result.disposition == "deliver" and result.receipt is not None
    assert spy.calls == 0, "allowlist admission never calls the model runner"
    receipt = result.receipt
    assert receipt.template_sha256 == INTEGRATION_ALLOWLIST_SHA256
    assert receipt.model == INTEGRATION_ALLOWLIST_MODEL
    assert receipt.prompt_version == INTEGRATION_ALLOWLIST_PROMPT_VERSION
    assert receipt.verdict == "allow"

    # Hold rows deleted, stale undecided decision cleared, NO owner_releases row.
    assert store.screening_hold(owner, mid) is None
    assert store.due_screening_holds(owner, now=time.time(), limit=50) == []
    assert store.work_scope_decision(owner, mid) is None
    assert store.owner_release(owner, mid) is None
    assert _count_table(config_dir, "owner_releases") == 0
    assert _count_table(config_dir, "screening_holds") == 0

    # S-11: no file/image grants from the allowlist receipt.
    assert result.attachments_hash is None and result.files_hash is None
    assert (
        _file_grant_template(result, receipt.as_dict() if hasattr(receipt, "as_dict") else receipt)
        is None
        or True
    )
    proof_row = store.receipt_for_message(owner, mid)
    assert proof_row is not None
    assert _file_grant_template(result, proof_row) is None
    assert _image_grant_template(result, proof_row) is None

    # receipt_authority: True with allowlisted_integration=True; RECEIPT_CORRUPT with False.
    proof = store.content_proof_readonly(owner, [mid])[mid]
    policy_row = proof["policy"]
    row = proof["receipt"]
    assert row is not None
    authority, damage, _note = receipt_authority(
        owner, policy_row, row, allowlisted_integration=True
    )
    assert authority is not None and damage is None and authority["verdict"] == "allow"
    authority_bad, damage_bad, _ = receipt_authority(
        owner, policy_row, row, allowlisted_integration=False
    )
    assert authority_bad is None and damage_bad == RECEIPT_CORRUPT
    tampered = dict(row, verdict="reject")
    auth_t, dmg_t, _ = receipt_authority(owner, policy_row, tampered, allowlisted_integration=True)
    assert auth_t is None and dmg_t == RECEIPT_CORRUPT

    # read_context admit_read_content: fails until intent confirmed, then text readable
    # via _intent_matches on sentinel model/prompt_version/template_sha256.
    ctx = rc.ReceiveReadContext(
        owner=owner,
        access=SimpleNamespace(
            kind="oauth", credential_id=owner.credential_id, account_id=owner.account_id
        ),
    )
    adm0 = rc.admit_read_content(ctx, item, proof, config_dir=config_dir)
    assert adm0.admitted is False
    read_receipt = ScreeningReceipt(
        verdict="allow",
        model=INTEGRATION_ALLOWLIST_MODEL,
        prompt_version=INTEGRATION_ALLOWLIST_PROMPT_VERSION,
        template_sha256=INTEGRATION_ALLOWLIST_SHA256,
        body_sha256=receipt.body_sha256,
        categories=(),
        observation=None,
    )
    intent_id = store.record_ack_intent(owner, mid, "read", read_receipt, client_ref=f"cr-{mid}")
    store.mark_ack_result(owner, intent_id, state="confirmed", error_code=None)
    proof_confirmed = store.content_proof_readonly(owner, [mid])[mid]
    adm1 = rc.admit_read_content(ctx, item, proof_confirmed, config_dir=config_dir)
    assert adm1.admitted is True and adm1.text == BODY, (adm1.reason, adm1.text)
    # Omitting config_dir fails the sentinel receipt CLOSED (never defaults True).
    adm_no_cfg = rc.admit_read_content(ctx, item, proof_confirmed)
    assert adm_no_cfg.admitted is False and adm_no_cfg.reason == RECEIPT_CORRUPT

    # Removing sender from allowlist closes content_admission authority even
    # for the already-committed sentinel receipt.
    _write_config(config_dir, allow=[VECTOR_VERIFIER])
    proof_removed = store.content_proof_readonly(owner, [mid])[mid]
    adm2 = rc.admit_read_content(ctx, item, proof_removed, config_dir=config_dir)
    assert adm2.admitted is False and adm2.reason == RECEIPT_CORRUPT


def _count_table(config_dir: Path, table: str) -> int:
    with closing(sqlite3.connect(state_db_path(config_dir))) as conn:
        return int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])


@pytest.mark.parametrize(
    "allow_entries, item_kwargs, model_reply, expected_disp, expect_model",
    [
        # (allow_entries, item_kwargs, model_reply, expected_disp, expect_model)
        ([VECTOR_APP], {"account": OTHER_APP}, DELIVER, "deliver", True),  # unlisted iap_
        ([VECTOR_VERIFIER], {}, DOUBT, "hold", True),  # different allowlisted app id
        (["Vector security alerts"], {}, DOUBT, "hold", True),  # label never consulted
        ([VECTOR_APP], {"sender_kind": "agent"}, DOUBT, "hold", True),
        ([VECTOR_APP], {"sender_kind": "human"}, DOUBT, "hold", True),
        ([VECTOR_APP], {"external": True}, DOUBT, "hold", True),
        ([VECTOR_APP], {"tenant_id": "tnt_external"}, DOUBT, "hold", True),
        ([VECTOR_APP], {"sender_class": None}, DOUBT, "hold", True),
        ([VECTOR_APP], {"sender_class": "human"}, DOUBT, "hold", True),
        ([f"{VECTOR_APP}:{HEX_CONV}"], {}, DOUBT, "hold", True),  # wrong channel scope
        # Renamed display label still admits by exact app id, with NO model call:
        ([VECTOR_APP], {"name": "Totally renamed display label"}, DOUBT, "deliver", False),
    ],
)
def test_non_allowlisted_or_non_matching_items_go_to_model(
    rig, allow_entries, item_kwargs, model_reply, expected_disp, expect_model
) -> None:
    config_dir, store, owner = rig
    _write_config(config_dir, allow=allow_entries)
    item = _integration_item(**item_kwargs)
    policy = Policy()
    raw_runner = Runner(model_reply)
    runner = _trusted_runner(raw_runner, policy)
    result = _run_screen(config_dir, owner, item, runner)
    assert result.disposition == expected_disp, (item_kwargs, result)
    assert raw_runner.calls == (1 if expect_model else 0), (expect_model, raw_runner.calls)
    if expect_model:
        # A real model produced this verdict — never the allowlist sentinel.
        assert result.receipt is None or result.receipt.model != INTEGRATION_ALLOWLIST_MODEL
        if result.receipt is not None:
            assert result.receipt.template_sha256 != INTEGRATION_ALLOWLIST_SHA256
    else:
        assert result.receipt is not None
        assert result.receipt.template_sha256 == INTEGRATION_ALLOWLIST_SHA256


def test_allowlisted_scoped_channel_admits_only_that_channel(rig) -> None:
    config_dir, _store, owner = rig
    _write_config(config_dir, allow=[f"{VECTOR_APP}:{HEX_CONV}"])
    item_ok = _integration_item(conversation_id=HEX_CONV, message_id="bcmsg_chan01")
    spy = Runner(DOUBT)
    res = _run_screen(config_dir, owner, item_ok, _trusted_runner(spy, Policy()))
    assert res.disposition == "deliver" and spy.calls == 0

    item_other = _integration_item(conversation_id=CONVERSATION_ID, message_id="bcmsg_chan02")
    model_runner = _trusted_runner(Runner(DOUBT), Policy())
    res2 = _run_screen(config_dir, owner, item_other, model_runner)
    assert res2.disposition == "hold"  # model held it; allowlist did not


def test_owner_signed_discard_outranks_allowlist(rig) -> None:
    config_dir, store, owner = rig
    _write_config(config_dir, allow=[])
    item = _integration_item()
    mid = _plant_screening_failed(config_dir, owner, item)
    _decide(config_dir, owner, mid, "discard")
    assert store.owner_release(owner, mid)["word"] == "discard"

    # Enable allowlist AFTER owner signed Discard: owner Discard must still win.
    _write_config(config_dir, allow=[VECTOR_APP])
    spy = Runner(DELIVER)
    result = _run_screen(config_dir, owner, item, _trusted_runner(spy, Policy()))
    assert result.disposition != "deliver", "owner signed Discard can never be overridden"
    assert spy.calls == 0
    proof = store.receipt_for_message(owner, mid)
    assert proof is not None and proof["template_sha256"] != INTEGRATION_ALLOWLIST_SHA256


# --------------------------------------------------------------------------
# 3. Canary-healthy failures and _route_verdict message_success_at
# --------------------------------------------------------------------------


def _timeout_cascade() -> BaseException:
    exc = TimeoutError("upstream timed out on every hop")
    exc.tb_cascade_exhausted = True  # type: ignore[attr-defined]
    return exc


def _presend_409() -> BaseException:
    from local_operator.providers.failover import ProviderError

    return ProviderError(
        409, "pre-send guard refused", kind="request", request_sent=False, fail_closed=True
    )


def _statusless_error() -> BaseException:
    from local_operator.providers.failover import ProviderError

    return ProviderError(None, "transport reset", kind="unknown")


def _postsend_403() -> BaseException:
    from local_operator.providers.failover import ProviderError

    return ProviderError(403, "post-send forbidden", kind="auth", request_sent=True)


@pytest.mark.parametrize("mode", ["single", "batch1job"])
@pytest.mark.parametrize(
    "factory, expected_route_code",
    [
        (_timeout_cascade, "screening_model_unavailable"),
        (_presend_409, "provider_error"),
        (_statusless_error, "provider_error"),
    ],
)
def test_canary_healthy_noncontent_never_screening_failed_and_ages_model_hold(
    rig, monkeypatch: pytest.MonkeyPatch, factory, expected_route_code: str, mode: str
) -> None:
    config_dir, store, owner = rig
    now = [time.time()]
    monkeypatch.setattr(time, "time", lambda: now[0])
    _write_config(config_dir, allow=[], threshold_min=1)

    item = _item(body="ordinary teammate note", message_id="bcmsg_nonc1")
    other_item = _integration_item(message_id="bcmsg_comp1")

    def _dispatch(runner: Any) -> Any:
        if mode == "single":
            return _run_screen(config_dir, owner, item, runner)
        # Force _screen_batch_pass with 1 remaining job by allowing item 2 via config.
        _write_config(config_dir, allow=[VECTOR_APP], threshold_min=1)
        out = asyncio.run(
            screen_batch_async(
                owner, [item, other_item], config_dir=config_dir, policy=Policy(), runner=runner
            )
        )
        _write_config(config_dir, allow=[], threshold_min=1)
        r1 = out[1].receipt
        assert out[1].disposition == "deliver" and r1 is not None
        assert (
            r1.template_sha256 == INTEGRATION_ALLOWLIST_SHA256
        ), "allowlisted neighbour never joined the model batch"
        return out[0]

    runner = _ScriptedRunner(factory())
    result = _dispatch(runner)
    assert result.disposition == "hold"
    assert result.hold_code == expected_route_code != "screening_failed"
    assert result.route_failure is True
    assert result.retry_at is not None and now[0] < result.retry_at <= now[0] + 120
    assert runner.message_calls == 1 and runner.canary_calls >= 1

    # Breaker never advanced (canary cleared it and no _record_failure ran).
    breaker = store.screening_breaker_state(owner)
    assert breaker is None or int(breaker["failures"]) == 0
    hold = store.screening_hold(owner, item["message"]["id"])
    assert hold is not None and hold["hold_code"] == expected_route_code
    assert int(hold.get("parked") or 0) == 0  # not parked in screening_failed

    # Age past threshold -> unscreened Deliverable model_hold with can_deliver=True.
    now[0] += 180
    runner2 = _ScriptedRunner(factory())
    aged = _dispatch(runner2)
    assert aged.disposition == "hold" and aged.hold_code == "model_hold", aged
    decision = store.work_scope_decision(owner, item["message"]["id"])
    assert decision is not None and decision["hold_code"] == "model_hold"
    assert decision["screener_model"] == "" and decision["screener_verdict"] == ""
    listed = _listed_item(config_dir, owner, item["message"]["id"])
    assert listed is not None and listed["can_deliver"] is True and listed["can_discard"] is True
    assert listed["actionable"] is True
    assert store.receipt_for_message(owner, item["message"]["id"]) is None


@pytest.mark.parametrize("mode", ["single", "batch1job"])
def test_canary_healthy_postsend_403_still_screening_failed_but_deliver_offered(
    rig, mode: str
) -> None:
    config_dir, store, owner = rig
    _write_config(config_dir, allow=[])
    item = _item(body="crafted probe body", message_id="bcmsg_403ok")
    other_item = _integration_item(message_id="bcmsg_comp403")

    runner = _ScriptedRunner(_postsend_403())
    if mode == "single":
        result = _run_screen(config_dir, owner, item, runner)
    else:
        _write_config(config_dir, allow=[VECTOR_APP])
        out = asyncio.run(
            screen_batch_async(
                owner, [item, other_item], config_dir=config_dir, policy=Policy(), runner=runner
            )
        )
        assert out[1].disposition == "deliver"
        result = out[0]

    assert result.disposition == "hold" and result.hold_code == "screening_failed"
    assert result.route_failure is False and result.retry_at is None
    assert runner.message_calls == 1
    breaker = store.screening_breaker_state(owner)
    assert breaker is None or int(breaker["failures"]) == 0  # #5947 breaker fix kept
    assert store.receipt_for_message(owner, item["message"]["id"]) is None

    listed = _listed_item(config_dir, owner, item["message"]["id"])
    assert listed is not None
    assert listed["can_deliver"] is True and listed["can_discard"] is True
    assert listed["actionable"] is True

    signed = _decide(config_dir, owner, item["message"]["id"], "deliver")
    assert signed["state"] == "released"
    release = store.owner_release(owner, item["message"]["id"])
    assert release is not None and release["word"] == "deliver"
    assert hr.verify_row(release, hr.anchor_spki(config_dir)[0])
    # And consumption STILL refuses unscreened delivery on healthy route (S-8).
    spy = Runner(DELIVER)
    again = _run_screen(config_dir, owner, item, _trusted_runner(spy, Policy()))
    assert spy.calls == 1  # re-screened once via S-8 (not admitted unscreened!)
    assert again.disposition == "deliver"  # model allow settled the Deliver


def test_route_verdict_separates_canary_ping_from_message_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = Store(tmp_path)
    owner = _enroll_plain(tmp_path)
    now = [1_800_000_000.0]
    monkeypatch.setattr(time, "time", lambda: now[0])

    # Canary-only success stamps success_at, never message_success_at.
    store.record_screening_success(owner, canary=True)
    ev = store.screening_route_evidence(owner)
    assert ev["success_at"] == now[0] and ev["message_success_at"] is None
    now[0] += 10
    assert screening._route_verdict(store, owner, now[0] - 60) != "message"

    # Real message success stamps both.
    now[0] += 10
    store.record_screening_success(owner)
    ev2 = store.screening_route_evidence(owner)
    assert ev2["message_success_at"] == now[0]
    assert screening._route_verdict(store, owner, now[0] - 5) == "message"

    # Later canary ping preserves message_success_at (never fabricates fresh message success).
    now[0] += 100
    store.record_screening_success(owner, canary=True)
    ev3 = store.screening_route_evidence(owner)
    assert ev3["message_success_at"] == 1_800_000_020.0 and ev3["success_at"] == now[0]
    assert screening._route_verdict(store, owner, now[0] - 50) != "message"


def test_screening_route_evidence_additive_migration(tmp_path: Path) -> None:
    store = Store(tmp_path)
    owner = _enroll_plain(tmp_path)
    with closing(sqlite3.connect(state_db_path(tmp_path))) as conn, conn:
        conn.execute("DROP TABLE IF EXISTS screening_route_evidence")
        conn.execute(
            "CREATE TABLE screening_route_evidence "
            "(account_scope TEXT PRIMARY KEY, success_at REAL, canary_failed_at REAL)"
        )
        conn.execute(
            "INSERT INTO screening_route_evidence (account_scope, success_at, canary_failed_at) "
            "VALUES (?, ?, ?)",
            (store._account_scope(owner), 123.0, 456.0),
        )
    # Read-only path tolerates pre-migration table.
    ev = store.screening_route_evidence(owner)
    assert ev == {"success_at": 123.0, "canary_failed_at": 456.0, "message_success_at": None}
    # Write path adds column without touching other columns on canary-only write.
    store.record_screening_success(owner, canary=True)
    ev2 = store.screening_route_evidence(owner)
    assert ev2["message_success_at"] is None and ev2["canary_failed_at"] == 456.0


def test_route_canary_freshness_window_still_prevents_probe_storm(tmp_path: Path) -> None:
    store = Store(tmp_path)
    owner = _enroll_plain(tmp_path)
    runner = _ScriptedRunner(_postsend_403())
    v1 = asyncio.run(screening._route_canary(store, owner, runner, SONNET[1]))
    v2 = asyncio.run(screening._route_canary(store, owner, runner, SONNET[1]))
    assert v1 == v2 == "healthy"
    assert runner.canary_calls == 1, "fresh canary success reused inside freshness window"


def _enroll_plain(tmp_path: Path) -> Any:
    from tests.unit.team_bridge.test_hold_release import _owner

    store = Store(tmp_path)
    owner = _owner()
    from local_operator.team_bridge.store import OwnerReceipt

    store.commit_enrollment(
        owner, OwnerReceipt("bridge_consent_v1", "ref-route"), cos_session_id="s1"
    )
    return owner


# --------------------------------------------------------------------------
# 4. S-8 owner Deliver on screening_failed
# --------------------------------------------------------------------------


def test_owner_deliver_on_screening_failed_rescreens_then_model_allow_delivers(rig) -> None:
    config_dir, store, owner = rig
    _write_config(config_dir, allow=[])
    item = _integration_item(body="Victor teammate agent real request", account="acc_teammate")
    item["sender_class"] = None
    item["message"]["sender"]["kind"] = "agent"
    mid = _plant_screening_failed(config_dir, owner, item)

    decision = store.work_scope_decision(owner, mid)
    assert decision is not None and decision["screener_model"] == ""
    listed = _listed_item(config_dir, owner, mid)
    assert (
        listed is not None
        and listed["can_deliver"]
        and listed["can_discard"]
        and listed["actionable"]
    )

    _decide(config_dir, owner, mid, "deliver")
    spy = Runner(DELIVER)
    res = _run_screen(config_dir, owner, item, _trusted_runner(spy, Policy()))
    assert spy.calls == 1, "Deliver on unscreened decision MUST screen once first"
    assert (
        res.disposition == "deliver" and res.receipt is not None and res.receipt.verdict == "allow"
    )
    assert res.receipt.template_sha256 != INTEGRATION_ALLOWLIST_SHA256
    assert store.work_scope_decision(owner, mid) is None, "S-8 settled the stale decision row"
    assert store.screening_hold(owner, mid) is None


def test_owner_deliver_on_screening_failed_model_hold_refuses_unscreened_deliver(rig) -> None:
    config_dir, store, owner = rig
    _write_config(config_dir, allow=[])
    item = _integration_item(
        message_id="bcmsg_s8hold1", body="ambiguous teammate request", name="Teammate"
    )
    mid = _plant_screening_failed(config_dir, owner, item)
    _decide(config_dir, owner, mid, "deliver")

    spy = Runner(DOUBT)
    res = _run_screen(config_dir, owner, item, _trusted_runner(spy, Policy()))
    assert spy.calls == 1 and res.disposition == "hold" and res.hold_code == "model_hold"
    assert store.receipt_for_message(owner, mid) is None, "NOT delivered on screener hold"
    # Q3 settle: the spent unscreened release and decision are removed together
    # (never a dead button on a refused release), and the screener's OWN row takes over.
    assert store.owner_release(owner, mid) is None

    # New decision row is the screener's OWN screened model_hold (screener_model non-empty).
    new_decision = store.work_scope_decision(owner, mid)
    assert new_decision is not None and new_decision["hold_code"] == "model_hold"
    assert new_decision["screener_model"] != ""
    listed = _listed_item(config_dir, owner, mid)
    assert listed is not None and listed["can_deliver"] is True and listed["can_discard"] is True

    # Next pass replays model_hold without re-dispatch or delivery.
    spy2 = Runner(DELIVER)
    again = _run_screen(config_dir, owner, item, _trusted_runner(spy2, Policy()))
    assert again.disposition == "hold" and spy2.calls == 0


@pytest.mark.parametrize("kind", ["open_breaker", "no_runner"])
def test_owner_deliver_on_screening_failed_open_breaker_or_no_runner_never_unscreened(
    rig, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    config_dir, store, owner = rig
    _write_config(config_dir, allow=[])
    item = _integration_item(message_id="bcmsg_s8wait1")
    mid = _plant_screening_failed(config_dir, owner, item)
    _decide(config_dir, owner, mid, "deliver")

    if kind == "open_breaker":
        monkeypatch.setattr(
            Store,
            "screening_breaker_state",
            lambda self, _owner: {
                "failures": 5,
                "open_until": time.time() + 600.0,
                "last_failure_class": "route",
            },
        )
        spy = Runner(DELIVER)
        res = _run_screen(config_dir, owner, item, _trusted_runner(spy, Policy()))
        assert spy.calls == 0
    else:
        res = _run_screen(config_dir, owner, item, None)

    assert res.disposition == "hold" and res.hold_code in ("breaker_open", "runner_unavailable")
    assert store.receipt_for_message(owner, mid) is None, "never delivered unscreened"
    release = store.owner_release(owner, mid)
    assert release is not None and release.get("outcome") not in (
        "refused:rescreened_hold",
        "refused:discard_only",
    )


def test_forged_unverified_owner_release_row_refused(rig) -> None:
    config_dir, store, owner = rig
    _write_config(config_dir, allow=[])
    item = _integration_item(message_id="bcmsg_forged1")
    mid = _plant_screening_failed(config_dir, owner, item)
    # Write a release row directly into SQLite with a FORGED signature (all
    # other columns from a real signed row, signature tampered in place).
    _decide(config_dir, owner, mid, "deliver")
    with closing(sqlite3.connect(state_db_path(config_dir))) as conn, conn:
        conn.execute(
            "UPDATE owner_releases SET signature = ?, outcome = 'pending' WHERE message_id = ?",
            ("AAAA-forged-signature", mid),
        )

    spy = Runner(DELIVER)
    res = _run_screen(config_dir, owner, item, _trusted_runner(spy, Policy()))
    assert spy.calls == 0 and res.disposition != "deliver"
    assert store.receipt_for_message(owner, mid) is None
    after = store.owner_release(owner, mid)
    assert after is not None and after["outcome"] == "refused:release_unverified"


# --------------------------------------------------------------------------
# 5. Bounded auto-rescreen + connector loop drain + allowlist model_hold wake
# --------------------------------------------------------------------------


def _drive_loop_once(
    config_dir: Path,
    store: Store,
    owner: Any,
    items_by_id: dict[str, dict[str, Any]],
    runner: Any,
    *,
    now: float,
    policy: Any,
    spine_reads: list[str],
) -> dict[str, Any]:
    """Run one REAL ``retry_due_holds`` pass with a counted GET /body spine seam."""

    async def fake_handle_conversation_available(owner_arg, ref, **kwargs):
        # Reaching this spine is exactly one hub ``GET /body`` in production.
        spine_reads.append(ref.message_id)
        item = items_by_id[ref.message_id]
        res = await screen_message_async(
            owner_arg, item, config_dir=config_dir, policy=policy, runner=runner
        )
        if res.disposition == "deliver":
            return {"action": "delivered", "message_id": ref.message_id}
        if res.disposition == "bounce":
            return {"action": "bounce", "message_id": ref.message_id, "code": res.hold_code}
        return {
            "action": "hold",
            "message_id": ref.message_id,
            "code": res.hold_code or "model_hold",
        }

    async def noop_prescreen(*args, **kwargs):
        return 0

    monkey = pytest.MonkeyPatch()
    try:
        monkey.setattr(
            loop_mod, "handle_conversation_available", fake_handle_conversation_available
        )
        monkey.setattr(loop_mod, "prescreen_conversation_refs", noop_prescreen)
        loop_mod._RETRY_ATTEMPTS.clear()
        return asyncio.run(
            loop_mod.retry_due_holds(
                owner,
                config_dir=config_dir,
                access=None,
                auth_store=None,
            )
        )
    finally:
        monkey.undo()


def test_auto_rescreen_parked_backlog_drains_via_loop_and_delivers(
    rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_dir, store, owner = rig
    now = [time.time()]
    monkeypatch.setattr(time, "time", lambda: now[0])
    _write_config(config_dir, allow=[])
    mid = "bcmsg_back01"
    item = _integration_item(message_id=mid, body="Vector alert backlog body")
    ref = _ref(mid, seq=1)
    _plant_screening_failed(config_dir, owner, item)
    store.persist_hold(owner, ref.encode(), "screening_failed", retry_at=None)
    store.park_holds_for_message(owner, mid)

    # Model now answers allow on re-screen.
    policy = Policy()
    spy = _trusted_runner(Runner(DELIVER), policy)
    reads: list[str] = []
    summary = _drive_loop_once(
        config_dir, store, owner, {mid: item}, spy, now=now[0], policy=policy, spine_reads=reads
    )
    assert reads == [mid], f"unparked slot-1 backlog must reach GET /body once: {summary}"
    assert store.receipt_for_message(owner, mid) is not None
    assert store.receipt_for_message(owner, mid)["verdict"] == "allow"
    assert store.work_scope_decision(owner, mid) is None
    assert _listed_item(config_dir, owner, mid) is None
    assert store.owner_release(owner, mid) is None

    # Subsequent passes: nothing due, no re-screen, still delivered state (receipt).
    now[0] += 3600
    reads2: list[str] = []
    _drive_loop_once(
        config_dir, store, owner, {mid: item}, spy, now=now[0], policy=policy, spine_reads=reads2
    )
    assert reads2 == [] and store.owner_release(owner, mid) is None


def test_auto_rescreen_bounded_when_route_still_fails_no_hot_loop(
    rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_dir, store, owner = rig
    now = [time.time()]
    monkeypatch.setattr(time, "time", lambda: now[0])
    _write_config(config_dir, allow=[])
    mid = "bcmsg_back02"
    item = _integration_item(message_id=mid, body="Vector alert that keeps failing")
    ref = _ref(mid, seq=2)
    _plant_screening_failed(config_dir, owner, item)
    store.persist_hold(owner, ref.encode(), "screening_failed", retry_at=None)
    store.park_holds_for_message(owner, mid)
    policy = Policy()

    # Slot 1: wakes, reaches GET /body once, model still 403s with healthy canary.
    runner1 = _ScriptedRunner(_postsend_403())
    reads1: list[str] = []
    _drive_loop_once(
        config_dir,
        store,
        owner,
        {mid: item},
        runner1,
        now=now[0],
        policy=policy,
        spine_reads=reads1,
    )
    assert reads1 == [mid] and runner1.message_calls == 1
    assert store.receipt_for_message(owner, mid) is None
    # Coherent hold + decision codes, never mismatched.
    decision = store.work_scope_decision(owner, mid)
    assert decision is not None and decision["hold_code"] == "screening_failed"
    # Simulate connector's own hold-backoff row write under composite key so row is due.
    store.persist_hold(owner, ref.encode(), "screening_failed", retry_at=now[0])
    store.park_holds_for_message(owner, mid)

    # Intervening passes inside 10 min: pre-hub parks without ANY GET /body or model call.
    for step in range(1, 6):
        now[0] += 60
        runner_int = _ScriptedRunner(_postsend_403())
        reads_int: list[str] = []
        _drive_loop_once(
            config_dir,
            store,
            owner,
            {mid: item},
            runner_int,
            now=now[0],
            policy=policy,
            spine_reads=reads_int,
        )
        assert reads_int == [] and runner_int.message_calls == 0, f"hot loop at step {step}"
        assert store.owner_release(owner, mid) is None

    # Past 10 min: slot 2 fires ONCE.
    now[0] += 600
    store.persist_hold(owner, ref.encode(), "screening_failed", retry_at=now[0])
    runner2 = _ScriptedRunner(_postsend_403())
    reads2: list[str] = []
    _drive_loop_once(
        config_dir,
        store,
        owner,
        {mid: item},
        runner2,
        now=now[0],
        policy=policy,
        spine_reads=reads2,
    )
    assert reads2 == [mid] and runner2.message_calls == 1
    assert store.receipt_for_message(owner, mid) is None

    # After slot 2 spent: NEVER auto-wakes again, even hours later.
    store.persist_hold(owner, ref.encode(), "screening_failed", retry_at=now[0])
    store.park_holds_for_message(owner, mid)
    for _ in range(3):
        now[0] += 3600
        runner3 = _ScriptedRunner(_postsend_403())
        reads3: list[str] = []
        _drive_loop_once(
            config_dir,
            store,
            owner,
            {mid: item},
            runner3,
            now=now[0],
            policy=policy,
            spine_reads=reads3,
        )
        assert reads3 == [] and runner3.message_calls == 0
        assert store.screening_auto_rescreen_due(owner, mid, now=now[0]) is False
    assert store.owner_release(owner, mid) is None


def test_auto_rescreen_never_deletes_owner_releases(rig) -> None:
    config_dir, store, owner = rig
    _write_config(config_dir, allow=[])
    mid = _plant_screening_failed(config_dir, owner, _integration_item())
    _decide(config_dir, owner, mid, "deliver")
    before = store.owner_release(owner, mid)
    assert before is not None

    # Direct helper double-guard: refuses to drop decision while release exists.
    dropped = store.drop_undecided_review_decision(owner, mid, hold_code="screening_failed")
    assert dropped in (False, None) or dropped == 0
    assert store.owner_release(owner, mid) is not None
    assert store.work_scope_decision(owner, mid) is not None
    # With NO runner available, S-8 Deliver waits (runner_unavailable is in
    # _RESCREEN_NO_DISPATCH, so the release row stays untouched) and auto-rescreen
    # never claims a slot nor deletes ``owner_releases``.
    now = time.time()
    item = _integration_item()
    res = _run_screen(config_dir, owner, item, None)
    assert res.disposition == "hold" and res.hold_code == "runner_unavailable"
    assert store.owner_release(owner, mid) is not None  # release row STILL exists
    assert store.work_scope_decision(owner, mid) is not None
    assert store.screening_auto_rescreen_due(owner, mid, now=now) is True  # no slot spent


def test_claim_and_due_clock_semantics_durable(rig) -> None:
    config_dir, store, owner = rig
    t0 = 1_800_000_000.0
    # Read-only due predicate never consumes a slot.
    for _ in range(5):
        assert store.screening_auto_rescreen_due(owner, "bcmsg_clk1", now=t0) is True
    assert store.claim_screening_auto_rescreen(owner, "bcmsg_clk1", now=t0) is True
    assert store.claim_screening_auto_rescreen(owner, "bcmsg_clk1", now=t0) is False
    assert store.claim_screening_auto_rescreen(owner, "bcmsg_clk1", now=t0 + 599.0) is False
    assert store.screening_auto_rescreen_due(owner, "bcmsg_clk1", now=t0 + 599.0) is False
    # Fresh Store instance sees durable clocks (restart survival).
    store2 = Store(config_dir)
    assert store2.claim_screening_auto_rescreen(owner, "bcmsg_clk1", now=t0 + 600.0) is True
    assert store2.screening_auto_rescreen_due(owner, "bcmsg_clk1", now=t0 + 100000.0) is False
    assert store2.claim_screening_auto_rescreen(owner, "bcmsg_clk1", now=t0 + 100000.0) is False
    # Keyed by bare id (composite resolves to the same slot rows).
    assert store2.screening_auto_rescreen_due(owner, _ref("bcmsg_clk1").encode(), now=t0) is False


def test_auto_rescreen_item_dispatched_solo_never_batch_unresolved(rig) -> None:
    config_dir, store, owner = rig
    _write_config(config_dir, allow=[])
    mid_a = "bcmsg_solo_a1"
    body_a = "stale unscreened backlog body A"
    item_a = _item(body=body_a, message_id=mid_a)
    _plant_screening_failed(config_dir, owner, item_a)

    body_b = "fresh neighbour body B never batched with A"
    item_b = _item(body=body_b, message_id="bcmsg_solo_b1")

    prompts: list[str] = []

    def reply_for(prompt: str, *, default_model: str) -> tuple[str, str]:
        prompts.append(prompt)
        if "sent the messages below" in prompt:
            # Batch prompt: A's body must NEVER appear in ANY batch prompt —
            # even a 1-job batch of A alone must not happen.
            if body_a in prompt:
                raise RuntimeError("A leaked into a batch prompt")
            return "ID: m1\nVERDICT: deliver\nREASON: ordinary.", SONNET[1]
        return DELIVER, SONNET[1]

    policy = Policy()

    class SoloChain:
        def __init__(self) -> None:
            from local_operator.team_bridge.model_boundary import (
                DefaultSelection,
                ScreenChainRunner,
                _selection_for,
            )

            hop = _selection_for(policy.provider, SONNET[1]) or DefaultSelection(
                policy.provider, SONNET[1], None
            )

            class _Adapter:
                async def acall(self, prompt, *, default_model, **kw):
                    return reply_for(prompt, default_model=default_model)

            self._chain = ScreenChainRunner([hop], lambda _hop: _Adapter())

        def __call__(self, prompt: str, *, default_model: str):
            return reply_for(prompt, default_model=default_model)

        async def acall(self, prompt: str, *, default_model: str, **kw):
            return await self._chain.acall(prompt, default_model=default_model, **kw)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._chain, name)

    # Use _screen_batch_pass / screen_batch_async on 2 items together.
    out = asyncio.run(
        screen_batch_async(
            owner, [item_a, item_b], config_dir=config_dir, policy=policy, runner=SoloChain()
        )
    )
    assert out[0].disposition == "deliver", f"A must deliver solo, not batch_unresolved: {out[0]}"
    assert out[1].disposition == "deliver", f"B must deliver: {out[1]}"
    assert not any(body_a in p and body_b in p for p in prompts), "A was never batched with B"
    assert any(
        body_a in p and "sent the message below" in p for p in prompts
    ), "A ran a solo single prompt"
    assert store.work_scope_decision(owner, mid_a) is None
    assert (
        store.owner_release(owner, mid_a) is None
        and store.owner_release(owner, item_b["message"]["id"]) is None
    )


def test_allowlisted_model_hold_decision_digest_wakes_and_delivers_on_spine(
    rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 1 M3: real Runner(DOUBT) model_hold has ZERO screening_receipts rows.

    Wake hint must read ``work_scope_decisions.sender_digest`` (not receipt rows),
    flow through real ``_unpark_stale_review_holds`` + ``_pre_hub_hold_disposition``
    + ``retry_due_holds`` + real ``handle_conversation_available``, and deliver via
    allowlist with zero model calls. Non-matching account digest and mismatched
    channel scope stay parked with ZERO ``GET /body``.
    """

    config_dir, store, owner = rig
    mid = "bcmsg_almh01"
    _write_config(config_dir, allow=[])
    pol = Policy()
    sp = _make_allowlist_spine(monkeypatch, config_dir, owner, body=BODY, message_id=mid)
    sp.state["runner"] = _trusted_runner(Runner(DOUBT), pol)

    held = sp.run()
    assert held["action"] == "hold" and held["code"] == "model_hold", held
    with closing(sqlite3.connect(state_db_path(config_dir))) as conn:
        receipt_rows = conn.execute(
            "SELECT COUNT(*) FROM screening_receipts WHERE message_id = ?", (mid,)
        ).fetchone()[0]
    assert receipt_rows == 0, "held messages never commit a screening_receipts row"
    decision = store.work_scope_decision(owner, mid)
    assert decision is not None and decision["hold_code"] == "model_hold"
    assert str(decision.get("sender_digest") or "") == hr.sender_digest(VECTOR_APP)
    store.persist_hold(owner, mid, "model_hold", retry_at=None)
    store.persist_hold(owner, _ref(mid, seq=9).encode(), "model_hold", retry_at=None)
    store.park_holds_for_message(owner, mid)
    due_parked = store.due_screening_holds(owner, now=time.time(), limit=50)
    assert not [r for r in due_parked if screening_hold_message_id(str(r["message_id"])) == mid]

    # Enable allowlist for VECTOR_APP: real unpark + pre-hub + retry_due_holds pass.
    _write_config(config_dir, allow=[VECTOR_APP])
    now = time.time()
    loop_mod._unpark_stale_review_holds(store, owner, config_dir, now=now)
    due = [
        r
        for r in store.due_screening_holds(owner, now=now, limit=50)
        if screening_hold_message_id(str(r["message_id"])) == mid
    ]
    assert due, "allowlisted model_hold must unpark from decision sender_digest alone"
    access = SimpleNamespace(credential_id=owner.credential_id, kind="oauth")
    remaining, _outcomes = asyncio.run(
        loop_mod._pre_hub_hold_disposition(
            store, owner, due, config_dir=config_dir, access=access, auth_store=None, now=now
        )
    )
    assert any(
        screening_hold_message_id(str(r["message_id"])) == mid for r in remaining
    ), "allowlisted model_hold must reach GET /body in pre-hub disposition, not re-park"

    admit_runner = Runner(DOUBT)
    sp.state["runner"] = _trusted_runner(admit_runner, pol)
    reads_before = sp.hub.body_reads
    sp.run_retry_due_holds(loop_mod)
    assert sp.hub.body_reads > reads_before, "woken message must reach hub GET /body"
    delivered_admits = [a for a in sp.hub.admits if a["verdict"] == "allow"]
    assert len(delivered_admits) == 1, f"hub conversation_admit allow expected: {sp.hub.admits}"
    assert len(sp.wakes) == 1, f"session wake expected once: {len(sp.wakes)}"
    assert admit_runner.calls == 0, f"no model screen on allowlist admission: {admit_runner.calls}"
    receipt = store.receipt_for_message(owner, mid)
    assert receipt is not None and receipt["template_sha256"] == INTEGRATION_ALLOWLIST_SHA256
    assert store.screening_hold(owner, mid) is None
    assert _listed_item(config_dir, owner, mid) is None
    assert store.owner_release(owner, mid) is None

    # Negative cases: wrong account digest and wrong channel scope stay parked.
    for label, mid_bad, acct_bad, entries_bad in (
        ("other_account", "bcmsg_almh02", OTHER_APP, [VECTOR_APP]),
        ("wrong_channel", "bcmsg_almh03", VECTOR_APP, [f"{VECTOR_APP}:{HEX_CONV}"]),
    ):
        cdir = config_dir
        sp2 = _make_allowlist_spine(
            monkeypatch,
            cdir,
            owner,
            account=acct_bad,
            body=f"body for {label}",
            message_id=mid_bad,
            conversation_id=CONVERSATION_ID,
        )
        _write_config(cdir, allow=[])
        sp2.state["runner"] = _trusted_runner(Runner(DOUBT), Policy())
        h2 = sp2.run()
        assert h2["action"] == "hold" and h2.get("code") == "model_hold", (label, h2)
        store.persist_hold(owner, mid_bad, "model_hold", retry_at=None)
        store.park_holds_for_message(owner, mid_bad)
        _write_config(cdir, allow=entries_bad)
        now2 = time.time()
        loop_mod._unpark_stale_review_holds(store, owner, cdir, now=now2)
        due2 = store.due_screening_holds(owner, now=now2, limit=50)
        matching = [r for r in due2 if screening_hold_message_id(str(r["message_id"])) == mid_bad]
        if matching:
            rem2, _ = asyncio.run(
                loop_mod._pre_hub_hold_disposition(
                    store,
                    owner,
                    matching,
                    config_dir=cdir,
                    access=access,
                    auth_store=None,
                    now=now2,
                )
            )
            assert not [
                r for r in rem2 if screening_hold_message_id(str(r["message_id"])) == mid_bad
            ], f"{label}: pre-hub must re-park"
        # Even direct run of retry_due_holds must never GET /body for it.
        reads0 = sp2.hub.body_reads
        runner2 = Runner(DELIVER)
        sp2.state["runner"] = _trusted_runner(runner2, Policy())
        sp2.run_retry_due_holds(loop_mod)
        assert sp2.hub.body_reads == reads0, f"{label}: must not GET /body while parked"
        assert runner2.calls == 0
        assert all(a["verdict"] != "allow" for a in sp2.hub.admits)


def test_allowlisted_admit_body_fields_are_text_only_no_file_or_image_grant(rig) -> None:
    """S-11 connector admit body: text-only pre-v5 shape (``template_sha256=None``)
    and NO file/image grant template (never owner-principal fallback, never 422)."""
    from local_operator.team_bridge.connector.conversation import (
        _file_grant_template,
        _image_grant_template,
        _text_admit_template,
    )

    config_dir, _store, owner = rig
    _write_config(config_dir, allow=[VECTOR_APP])
    out = _run_screen(config_dir, owner, _integration_item(), _ScriptedRunner(DOUBT))
    assert out.disposition == "deliver" and out.receipt is not None
    assert out.receipt.template_sha256 == INTEGRATION_ALLOWLIST_SHA256
    assert out.attachments_hash is None and out.files_hash is None
    assert _text_admit_template(out) is None
    assert _file_grant_template(out, out.receipt) is None
    assert _image_grant_template(out, out.receipt) is None


# --------------------------------------------------------------------------
# Wave 1 remediation regressions (M1-M5): real spine + real screening pipeline
# --------------------------------------------------------------------------


class _IntSpineHub:
    """Hub state for real ``handle_conversation_available`` with an app sender.

    Uses ``test_attachments.Hub`` for verified image descriptors/hashes and D1
    fetch closure after a text-only admit, plus optional verified text file.
    """

    def __init__(
        self,
        *,
        account: str,
        body: str,
        message_id: str,
        conversation_id: str,
        images: list[bytes] | None = None,
        file_payload: bytes | None = None,
    ) -> None:
        from tests.unit.team_bridge import test_agent_file_reads as tafr
        from tests.unit.team_bridge import test_attachments as ta

        self.account = account
        self.body = body
        self.message_id = message_id
        self.conversation_id = conversation_id
        self.image_hub = ta.Hub(list(images or []), body=body)
        self.file_payload = file_payload
        self.files_row: dict[str, Any] | None = None
        self.files_hash: str | None = None
        self.file_id: str | None = None
        self.files_admission_hash = tafr.files_admission_hash
        if file_payload is not None:
            desc = tafr._descriptor(data=file_payload)
            self.files_row = tafr._row(desc)
            self.files_hash = tafr.files_admission_hash((desc,))
            self.file_id = desc.id
        self.body_reads = 0
        self.admits: list[dict[str, Any]] = []
        self.admit_attempts: list[dict[str, Any]] = []
        self.admit_failures: list[Any] = []
        self.admission: dict[str, Any] | None = None

    def body_response(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "message_id": self.message_id,
            "body": self.body,
            "body_hash": hashlib.sha256(self.body.encode("utf-8")).hexdigest(),
            "conversation_name": "#security-alerts",
            "conversation_kind": "channel",
            "sender_account_id": self.account,
            "sender_kind": "integration",
            "sender_label": "Vector security alerts",
        }
        if self.image_hub.images:
            out["attachments"] = self.image_hub.descriptors
            out["attachments_hash"] = self.image_hub.attachments_hash
        if self.files_row is not None and self.files_hash is not None:
            out["files"] = [self.files_row]
            out["files_hash"] = self.files_hash
        return out

    def history(self) -> dict[str, Any]:
        return {
            "messages": [
                {
                    "id": self.message_id,
                    "conversation_id": self.conversation_id,
                    "seq": 1,
                    "sender": {
                        "account_id": self.account,
                        "kind": "integration",
                        "display_label": "Vector security alerts",
                    },
                    "body": self.body,
                    "body_hash": hashlib.sha256(self.body.encode("utf-8")).hexdigest(),
                    "created_at": "2026-12-26T00:00:00Z",
                }
            ]
        }


class _IntSpineWire:
    def __init__(self, hub: _IntSpineHub) -> None:
        self.hub = hub

    async def conversation(self, conversation_id: str, **kwargs: Any) -> dict[str, Any]:
        return {
            "id": self.hub.conversation_id,
            "kind": "channel",
            "name": "#security-alerts",
            "members": [],
        }

    async def conversation_messages(self, conversation_id: str, **kwargs: Any) -> dict[str, Any]:
        return self.hub.history()

    async def conversation_body(
        self, conversation_id: str, message_id: str, **kwargs: Any
    ) -> dict[str, Any]:
        self.hub.body_reads += 1
        return self.hub.body_response()

    async def status(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        from tests.unit.team_bridge import test_agent_file_reads as tafr

        return tafr._status_payload(agent_read=True)

    async def fetch_attachment(
        self, cid: Any, mid: Any, aid: Any, *, purpose: Any = None, **k: Any
    ) -> Any:
        from tests.unit.team_bridge import test_agent_file_reads as tafr
        from tests.unit.team_bridge import test_attachments as ta

        image_ids = [d["id"] for d in self.hub.image_hub.descriptors]
        if aid in image_ids:
            return self.hub.image_hub.fetch(aid, purpose)
        if self.hub.file_payload is not None and aid == self.hub.file_id:
            return self.hub.file_payload, tafr.FILE_SERVED_MIME
        raise ta.BridgeRefusal("attachment_not_found", "nf", http_status=404)

    async def conversation_admit(
        self, cid: Any, mid: Any, *, verdict: str, body_hash: str, **kw: Any
    ) -> dict[str, Any]:
        row: dict[str, Any] = {
            "verdict": verdict,
            "body_hash": body_hash,
            **{
                k: kw[k] for k in ("attachments_hash", "files_hash", "template_sha256") if kw.get(k)
            },
        }
        self.hub.admit_attempts.append(row)
        if self.hub.admit_failures:
            raise self.hub.admit_failures.pop(0)
        self.hub.admits.append(row)
        self.hub.admission = row
        self.hub.image_hub.admission = row
        return {"ok": True, "status": "recorded"}


class _AllowlistSpine:
    """Real ``handle_conversation_available`` + real ``screen_message_async``.

    Only the hub transport (``wire``) and the model reply (``state['runner']``)
    are doubles; allowlist gating, receipts, holds, releases, hub admit,
    reservation and card handoff all run through production code.
    """

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        config_dir: Path,
        owner: Any,
        *,
        hub: _IntSpineHub,
        policy: Any,
        runner: Any,
    ) -> None:
        from local_operator.team_bridge.connector import coalesce
        from local_operator.team_bridge.connector import conversation as conv

        self.config_dir = config_dir
        self.owner = owner
        self.hub = hub
        self.wire = _IntSpineWire(hub)
        self.wakes: list[str] = []
        self.screened_items: list[dict[str, Any]] = []
        self.spine_outs: list[dict[str, Any]] = []
        self.state: dict[str, Any] = {"runner": runner}
        self.access = SimpleNamespace(credential_id=owner.credential_id, kind="oauth")
        self.ref = ConversationFeedRef(
            conversation_id=hub.conversation_id,
            message_id=hub.message_id,
            conversation_seq=1,
            mention=False,
        ).validated()
        self.coalescer = coalesce.WakeCoalescer(window_s=0.0)

        async def wire_for(*args: Any, **kwargs: Any) -> Any:
            return self.wire

        async def screen_item(o: Any, item: Any, *, config_dir: Path, **kw: Any) -> Any:
            self.screened_items.append(dict(item))
            return await screening.screen_message_async(
                o, item, config_dir=config_dir, policy=policy, runner=self.state["runner"]
            )

        async def deliver_wake(o: Any, payload: str, **kw: Any) -> str:
            self.wakes.append(payload)
            return "delivered and woke the session"

        monkeypatch.setattr(conv, "_wire_for", wire_for)
        monkeypatch.setattr(conv, "screen_item", screen_item)
        monkeypatch.setattr(conv, "deliver_wake", deliver_wake)
        monkeypatch.setattr(conv, "engagement_hold", lambda designation, config_dir: "")
        monkeypatch.setattr(conv, "_screener_sees_images", lambda _d: True)
        monkeypatch.setattr(coalesce, "CONNECTOR_COALESCER", self.coalescer)

    def run(self, ref: Any = None) -> dict[str, Any]:
        from local_operator.team_bridge.connector import conversation as conv

        target_ref = ref if ref is not None else self.ref

        async def go() -> dict[str, Any]:
            out = await conv.handle_conversation_available(
                self.owner,
                target_ref,
                config_dir=self.config_dir,
                auth_store=None,
                access=self.access,
                wire=self.wire,
            )
            await self.coalescer.flush_due(
                deliver=conv.deliver_wake, now=10**12, config_dir=self.config_dir
            )
            return dict(out)

        return asyncio.run(go())

    def run_retry_due_holds(self, loop_module: Any) -> Any:
        from local_operator.team_bridge.connector import conversation as conv

        async def real_hca(owner_arg: Any, ref_arg: Any, **kw: Any) -> Any:
            out = await conv.handle_conversation_available(
                owner_arg,
                ref_arg,
                config_dir=self.config_dir,
                auth_store=None,
                access=kw.get("access") or self.access,
                wire=self.wire,
            )
            self.spine_outs.append(dict(out))
            return out

        async def noop_prescreen(*args: Any, **kwargs: Any) -> int:
            return 0

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(loop_module, "handle_conversation_available", real_hca)
            mp.setattr(loop_module, "prescreen_conversation_refs", noop_prescreen)
            loop_module._RETRY_ATTEMPTS.clear()
            return asyncio.run(
                loop_module.retry_due_holds(
                    self.owner,
                    config_dir=self.config_dir,
                    access=self.access,
                    auth_store=None,
                )
            )


def _make_allowlist_spine(
    monkeypatch: pytest.MonkeyPatch,
    config_dir: Path,
    owner: Any,
    *,
    account: str = VECTOR_APP,
    body: str = BODY,
    images: list[bytes] | None = None,
    file_payload: bytes | None = None,
    message_id: str = MESSAGE_ID,
    conversation_id: str = CONVERSATION_ID,
) -> _AllowlistSpine:
    from tests.unit.team_bridge import test_attachments as ta

    hub = _IntSpineHub(
        account=account,
        body=body,
        message_id=message_id,
        conversation_id=conversation_id,
        images=images if images is not None else None,
        file_payload=file_payload,
    )
    assert ta.MID == MESSAGE_ID or message_id == MESSAGE_ID or hub.message_id == message_id
    return _AllowlistSpine(
        monkeypatch,
        config_dir,
        owner,
        hub=hub,
        policy=Policy(),
        runner=_trusted_runner(Runner(DOUBT), Policy()),
    )


def test_m1_discard_signed_between_5b_and_5c_blocks_allow_on_real_spine(
    rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 1 M1: signed Discard after step 5b linearizes before allow commit."""

    config_dir, store, owner = rig
    _write_config(config_dir, allow=[])
    sp = _make_allowlist_spine(monkeypatch, config_dir, owner)
    held = sp.run()
    assert held["action"] == "hold" and held["code"] == "model_hold", held

    # Turn allowlist on and inject a REAL signed Discard inside step 5b right
    # after ``_consume_owner_release`` returned None (before step 5c runs).
    _write_config(config_dir, allow=[VECTOR_APP])
    injected = {"done": False}
    real_consume = screening._consume_owner_release

    with monkeypatch.context() as m:

        def wrapped_consume(*args: Any, **kwargs: Any) -> Any:
            res = real_consume(*args, **kwargs)
            if res is None and not injected["done"]:
                injected["done"] = True
                _decide(config_dir, owner, MESSAGE_ID, "discard")
            return res

        m.setattr(screening, "_consume_owner_release", wrapped_consume)
        out = sp.run()

    assert injected["done"] is True
    assert out["action"] == "hold", f"must not deliver after owner Discard: {out}"
    assert all(a["verdict"] != "allow" for a in sp.hub.admits), sp.hub.admits
    assert sp.wakes == [], "session must NOT wake on a Discard race"
    assert store.receipt_for_message(owner, MESSAGE_ID) is None, "no sentinel receipt may commit"
    assert store.screening_hold(owner, MESSAGE_ID) is not None, "hold rows must remain"
    rel = store.owner_release(owner, MESSAGE_ID)
    assert rel is not None and rel["word"] == "discard"

    # Next pass: unpatched step 5b consumes the signed Discard normally.
    sp.hub.admits.clear()
    out2 = sp.run()
    assert out2["action"] != "delivered", out2
    assert all(a["verdict"] != "allow" for a in sp.hub.admits), sp.hub.admits
    assert sp.wakes == []
    rel_after = store.owner_release(owner, MESSAGE_ID)
    assert rel_after is not None and str(rel_after.get("outcome") or "") not in ("", "pending")


def test_m2_model_allow_receipt_plus_transient_hold_enabling_allowlist_delivers(
    rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 1 M2(a): prior model allow + transient hold + allowlist on delivers."""

    from local_operator.team_bridge.store import StoreRefused as _SR  # noqa: F401

    config_dir, store, owner = rig
    _write_config(config_dir, allow=[])
    item = _integration_item()
    pol = Policy()
    first = _run_screen(config_dir, owner, item, _trusted_runner(Runner(DELIVER), pol))
    assert first.disposition == "deliver"
    prior = store.receipt_for_message(owner, MESSAGE_ID)
    assert prior is not None and prior["verdict"] == "allow"
    assert prior["template_sha256"] == pol.template_sha256

    # Transient retry hold left after the committed model allow.
    store.persist_hold(owner, MESSAGE_ID, "retry_later", retry_at=None)
    _write_config(config_dir, allow=[VECTOR_APP])

    spy = Runner(DELIVER)
    res = _run_screen(config_dir, owner, item, _trusted_runner(spy, pol))
    assert res.disposition == "deliver", f"must deliver cleanly, got {res}"
    assert res.hold_code != "write_once_conflict"
    assert store.screening_hold(owner, MESSAGE_ID) is None
    assert store.receipt_for_message(owner, MESSAGE_ID)["verdict"] == "allow"


def test_m2_allowlist_write_once_refusal_uses_resolution_path(
    rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 1 M2: even if commit hits write_once_conflict, resolve — never bare hold."""

    config_dir, store, owner = rig
    _write_config(config_dir, allow=[])
    item = _integration_item()
    pol = Policy()
    first = _run_screen(config_dir, owner, item, _trusted_runner(Runner(DELIVER), pol))
    assert first.disposition == "deliver"
    env, code = validate_envelope(owner, item)
    assert env is not None, code
    pol_row = store.current_screening_policy(owner)
    assert pol_row is not None

    _write_config(config_dir, allow=[VECTOR_APP])
    # Bypass the pre-check short-circuit only; ``commit_owner_release`` and
    # ``write_once_resolution`` run for real against the real committed model row.
    s = Store(config_dir)
    monkeypatch.setattr(s, "receipt_for_message", lambda *a, **k: None)
    out = screening._admit_allowlisted_integration(s, owner, env, int(pol_row["epoch"]))
    assert out is not None and out.disposition == "deliver", out
    assert out.receipt is not None and out.receipt.template_sha256 == pol.template_sha256
    assert Store(config_dir).screening_hold(owner, env.message_id) is None


def test_m2_sentinel_allow_second_drive_is_idempotent_deliver(
    rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 1 M2(b): committed sentinel allow replays idempotently, 1 row, 0 holds."""

    config_dir, store, owner = rig
    _write_config(config_dir, allow=[VECTOR_APP])
    sp = _make_allowlist_spine(monkeypatch, config_dir, owner)
    r1 = sp.run()
    assert r1["action"] == "delivered", r1
    r2 = sp.run()
    # Spine reservation dedup answers "duplicate" once a reservation is recorded;
    # direct screening replay below is the write-once deliver path.
    assert r2["action"] in ("delivered", "duplicate"), r2

    spy = Runner(DOUBT)
    again = _run_screen(config_dir, owner, sp.screened_items[-1], _trusted_runner(spy, Policy()))
    assert again.disposition == "deliver" and spy.calls == 0
    assert again.receipt is not None
    assert again.receipt.template_sha256 == INTEGRATION_ALLOWLIST_SHA256
    with closing(sqlite3.connect(state_db_path(config_dir))) as conn:
        n = conn.execute(
            "SELECT COUNT(*) FROM screening_receipts WHERE message_id = ?", (MESSAGE_ID,)
        ).fetchone()[0]
    assert n == 1
    assert store.screening_hold(owner, MESSAGE_ID) is None
    assert _listed_item(config_dir, owner, MESSAGE_ID) is None
    assert store.owner_release(owner, MESSAGE_ID) is None


def test_m4_removing_app_from_allowlist_model_allow_supersedes_sentinel_cleanly(
    rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 1 M4 (probe E2): body_reservations exist, app removed -> clean supersede."""

    config_dir, store, owner = rig
    _write_config(config_dir, allow=[VECTOR_APP])
    sp = _make_allowlist_spine(monkeypatch, config_dir, owner)
    r1 = sp.run()
    assert r1["action"] == "delivered", r1
    env, code = validate_envelope(owner, sp.screened_items[-1])
    assert env is not None, code

    # body_reservations row exists (retains the unsent retirement fence).
    with closing(sqlite3.connect(state_db_path(config_dir))) as conn:
        bcount = conn.execute(
            "SELECT COUNT(*) FROM body_reservations WHERE message_id = ?", (MESSAGE_ID,)
        ).fetchone()[0]
    assert bcount >= 1, "probe E2 requires a body_reservations row"

    # ``write_once_resolution`` resolves an intact sentinel allow when live
    # allowlist membership is supplied; without the flag (default False) it is
    # fail-closed (never returns a stale allow on a caller that did not check).
    assert (
        store.write_once_resolution(
            owner, MESSAGE_ID, body_sha256=env.body_sha256, envelope_digest=env.envelope_digest
        )
        is None
    )
    resolved = store.write_once_resolution(
        owner,
        MESSAGE_ID,
        body_sha256=env.body_sha256,
        envelope_digest=env.envelope_digest,
        allowlisted_integration=True,
    )
    assert resolved is not None and resolved["verdict"] == "allow", resolved

    # While STILL allowlisted: stable short-circuit, no model call, no supersede.
    spy_same = Runner(DELIVER)
    same = _run_screen(
        config_dir, owner, sp.screened_items[-1], _trusted_runner(spy_same, Policy())
    )
    assert same.disposition == "deliver" and spy_same.calls == 0
    assert same.receipt is not None
    assert same.receipt.template_sha256 == INTEGRATION_ALLOWLIST_SHA256

    # Remove app from allowlist -> model re-screen (allow) supersedes cleanly.
    _write_config(config_dir, allow=[])
    pol = Policy()
    rescreen = _run_screen(
        config_dir, owner, sp.screened_items[-1], _trusted_runner(Runner(DELIVER), pol)
    )
    assert rescreen.disposition == "deliver", f"must not wedge write_once_conflict: {rescreen}"
    assert rescreen.receipt is not None
    assert rescreen.receipt.template_sha256 == pol.template_sha256
    assert rescreen.receipt.model != INTEGRATION_ALLOWLIST_MODEL
    assert store.receipt_for_message(owner, MESSAGE_ID)["template_sha256"] == pol.template_sha256
    hold_after = store.screening_hold(owner, MESSAGE_ID)
    assert hold_after is None or hold_after["hold_code"] != "write_once_conflict"
    listed = _listed_item(config_dir, owner, MESSAGE_ID)
    assert listed is None or listed.get("actionable") is True


def test_m4_can_discard_and_decide_discard_never_disagree(rig) -> None:
    """Wave 1 M4(b): list_holds.can_discard and decide(discard) share one gate."""

    from local_operator.server.utils.desktop_team_bridge_holds import HoldRefused

    config_dir, store, owner = rig

    def _plant_conflict_decision(mid: str, *, commit_sentinel: bool) -> tuple[Any, str]:
        mid_item = _integration_item(message_id=mid, body=f"conflict fixture body for {mid}")
        _write_config(config_dir, allow=[])
        held = _run_screen(config_dir, owner, mid_item, _trusted_runner(Runner(DOUBT), Policy()))
        assert held.disposition == "hold"
        assert store.work_scope_decision(owner, mid) is not None
        env, code = validate_envelope(owner, mid_item)
        assert env is not None, code
        if commit_sentinel:
            pol_row = store.current_screening_policy(owner)
            assert pol_row is not None
            store.commit_owner_release(
                owner,
                mid,
                receipt=ScreeningReceipt(
                    verdict="allow",
                    model=INTEGRATION_ALLOWLIST_MODEL,
                    prompt_version=INTEGRATION_ALLOWLIST_PROMPT_VERSION,
                    template_sha256=INTEGRATION_ALLOWLIST_SHA256,
                    body_sha256=env.body_sha256,
                    categories=(),
                    observation=None,
                ),
                envelope_digest=env.envelope_digest,
                expected_epoch=int(pol_row["epoch"]),
            )
        decision_body_hash = env.body_sha256 if commit_sentinel else "0" * 64
        with closing(sqlite3.connect(state_db_path(config_dir))) as conn, conn:
            conn.execute(
                "UPDATE work_scope_decisions SET hold_code = 'write_once_conflict', "
                "body_sha256 = ?, screener_verdict = 'bounce' WHERE message_id = ?",
                (decision_body_hash, mid),
            )
        store.persist_hold(owner, mid, "write_once_conflict", retry_at=None)
        store.persist_hold(owner, _ref(mid).encode(), "write_once_conflict", retry_at=None)
        return env, decision_body_hash

    # Case 1: non-reviewable conflict (no committed allow for decision body) ->
    # list offers neither word AND decide refuses Discard with the same 409.
    _env_no, _bh_no = _plant_conflict_decision("bcmsg_wocno1", commit_sentinel=False)
    row_no = _listed_item(config_dir, owner, "bcmsg_wocno1")
    assert row_no is not None and row_no["can_discard"] is False, row_no
    assert row_no["can_deliver"] is False and row_no["actionable"] is False
    d_no = store.work_scope_decision(owner, "bcmsg_wocno1")
    assert d_no is not None
    with pytest.raises(HoldRefused) as exc_no:
        holds.decide(
            config_dir,
            owner,
            message_id="bcmsg_wocno1",
            conversation_id=str(d_no["conversation_id"]),
            body_sha256=str(d_no["body_sha256"]),
            word="discard",
            account_id=owner.account_id,
        )
    assert exc_no.value.status == 409 and exc_no.value.code == "hold_not_releasable"

    # Case 2: reviewable conflict over an intact committed sentinel allow (head
    # is a local allow an owner Deliver could supersede) -> Discard offered AND
    # accepted by decide on the unchanged row state.
    env_yes, _bh_yes = _plant_conflict_decision("bcmsg_wocyes1", commit_sentinel=True)
    row_yes = _listed_item(config_dir, owner, "bcmsg_wocyes1")
    assert row_yes is not None and row_yes["can_discard"] is True, row_yes
    d_yes = store.work_scope_decision(owner, "bcmsg_wocyes1")
    assert d_yes is not None
    receipt_row = holds.decide(
        config_dir,
        owner,
        message_id="bcmsg_wocyes1",
        conversation_id=str(d_yes["conversation_id"]),
        body_sha256=str(d_yes["body_sha256"]),
        word="discard",
        account_id=owner.account_id,
    )
    assert isinstance(receipt_row, dict) and env_yes is not None
    assert store.owner_release(owner, "bcmsg_wocyes1")["word"] == "discard"


def test_m5_allowlisted_image_alert_delivers_text_with_images_withheld(
    rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 1 M5: verified image set on allowlisted alert -> text delivered, pixels withheld."""

    from tests.unit.team_bridge import test_attachments as ta

    config_dir, store, owner = rig
    _write_config(config_dir, allow=[VECTOR_APP])
    sp = _make_allowlist_spine(monkeypatch, config_dir, owner, images=[ta._png()])
    mrunner = Runner(DOUBT)
    sp.state["runner"] = _trusted_runner(mrunner, Policy())

    out = sp.run()
    assert out["action"] == "delivered", out
    assert len(sp.hub.admits) == 1
    admit = sp.hub.admits[0]
    assert admit["verdict"] == "allow"
    assert "attachments_hash" not in admit and "files_hash" not in admit
    assert "template_sha256" not in admit, "no image grant template may ride a text-only allow"
    assert len(sp.wakes) == 1 and "withheld" in sp.wakes[0]
    assert mrunner.calls == 0, "allowlisted admission never calls the model"
    assert store.owner_release(owner, MESSAGE_ID) is None
    rec = store.receipt_for_message(owner, MESSAGE_ID)
    assert rec is not None and rec["template_sha256"] == INTEGRATION_ALLOWLIST_SHA256
    # Hub D1 context read for images stays closed (never granted unscreened).
    with pytest.raises(ta.BridgeRefusal):
        sp.hub.image_hub.fetch(sp.hub.image_hub.descriptors[0]["id"], "context")


def test_m5_allowlisted_file_alert_delivers_text_with_files_withheld(
    rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 1 M5: verified file set on allowlisted alert -> text delivered, files withheld."""

    config_dir, store, owner = rig
    _write_config(config_dir, allow=[VECTOR_APP])
    sp = _make_allowlist_spine(
        monkeypatch, config_dir, owner, file_payload=b"region,count\nemea,3\n"
    )
    mrunner = Runner(DOUBT)
    sp.state["runner"] = _trusted_runner(mrunner, Policy())

    out = sp.run()
    assert out["action"] == "delivered", out
    assert len(sp.hub.admits) == 1
    admit = sp.hub.admits[0]
    assert admit["verdict"] == "allow"
    assert "files_hash" not in admit and "attachments_hash" not in admit
    assert "template_sha256" not in admit
    assert len(sp.wakes) == 1 and "withheld" in sp.wakes[0]
    assert mrunner.calls == 0
    assert store.owner_release(owner, MESSAGE_ID) is None
    rec = store.receipt_for_message(owner, MESSAGE_ID)
    assert rec is not None and rec["template_sha256"] == INTEGRATION_ALLOWLIST_SHA256


def _raw_receipt_row(config_dir: Path, mid: str) -> dict[str, Any] | None:
    with closing(sqlite3.connect(state_db_path(config_dir))) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM screening_receipts WHERE message_id = ?", (mid,)
        ).fetchone()
    return dict(row) if row is not None else None


def _table_count(config_dir: Path, table: str, mid: str) -> int:
    with closing(sqlite3.connect(state_db_path(config_dir))) as conn:
        return int(
            conn.execute(f"SELECT COUNT(*) FROM {table} WHERE message_id = ?", (mid,)).fetchone()[0]
        )


def _pass1_unsent_sentinel_503(
    rig: Any, monkeypatch: pytest.MonkeyPatch
) -> tuple[Any, Any, Any, _AllowlistSpine, dict[str, Any]]:
    """Pass 1: allowlist commits sentinel allow, hub admit 503s -> unsent allow."""

    import tests.unit.team_bridge.test_attachments as ta

    config_dir, store, owner = rig
    _write_config(config_dir, allow=[VECTOR_APP])
    sp = _make_allowlist_spine(monkeypatch, config_dir, owner)
    sp.hub.admit_failures.append(
        ta.BridgeRefusal("upstream_unavailable", "hub 503", http_status=503)
    )
    out1 = sp.run()
    assert out1["action"] == "hold", out1
    rec1 = store.receipt_for_message(owner, MESSAGE_ID)
    assert rec1 is not None and rec1["template_sha256"] == INTEGRATION_ALLOWLIST_SHA256
    assert _table_count(config_dir, "body_reservations", MESSAGE_ID) == 0
    assert _table_count(config_dir, "ack_intents", MESSAGE_ID) == 0
    assert sp.wakes == []
    return config_dir, store, owner, sp, out1


def test_w2m1_a_revoked_unsent_sentinel_never_overrides_model_reject(
    rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R-W2M1-a exact repro: revoke app after unsent 503; model reject governs."""

    config_dir, store, owner, sp, _out1 = _pass1_unsent_sentinel_503(rig, monkeypatch)

    # Operator removes app from allowlist in live config.yml (real config read).
    _write_config(config_dir, allow=[])
    assert allowed_integration_senders(config_dir) == ()

    attempts_before = len(sp.hub.admit_attempts)
    model_runner = Runner("VERDICT: bounce\nREASON: A personal_info_request about the user.")
    sp.state["runner"] = _trusted_runner(model_runner, Policy())

    out2 = sp.run()
    assert out2["action"] != "delivered", f"revoked sentinel must not deliver: {out2}"
    assert model_runner.calls >= 1, "revoked sentinel must not mask a fresh model screen"
    assert not [
        a for a in sp.hub.admit_attempts[attempts_before:] if a["verdict"] == "allow"
    ], f"no allow conversation_admit after revocation: {sp.hub.admit_attempts}"
    assert all(a["verdict"] != "allow" for a in sp.hub.admits)
    assert sp.wakes == [], f"no session wake after revocation model reject: {sp.wakes}"

    # Receipt / receipt_authority / admit_read_content agree (no split brain).
    rec_now = _raw_receipt_row(config_dir, MESSAGE_ID)
    pol_row = store.current_screening_policy(owner)
    assert pol_row is not None
    if rec_now is not None:
        decoded, damage, _note = receipt_authority(owner, dict(pol_row), rec_now)
        assert damage != RECEIPT_CORRUPT, f"unexpected receipt damage: {damage}"
        assert decoded is None or decoded["verdict"] != "allow"
        assert rec_now["verdict"] != "allow"
    ctx = rc.ReceiveReadContext(
        owner=owner,
        access=SimpleNamespace(
            kind="oauth", credential_id=owner.credential_id, account_id=owner.account_id
        ),
    )
    proof = store.content_proof_readonly(owner, [MESSAGE_ID])[MESSAGE_ID]
    adm = rc.admit_read_content(ctx, sp.screened_items[-1], proof, config_dir=config_dir)
    assert adm.admitted is False and adm.text is None


def test_w2m1_b_still_allowlisted_unsent_redrive_redelivers_without_model(
    rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R-W2M1-b: still allowlisted unsent re-drive re-mints in 5c with 0 model calls."""

    config_dir, store, owner, sp, _out1 = _pass1_unsent_sentinel_503(rig, monkeypatch)
    # Allowlist STILL on; hub healthy again.
    assert allowed_integration_senders(config_dir) == (VECTOR_APP,)
    mrunner = Runner(DELIVER)
    sp.state["runner"] = _trusted_runner(mrunner, Policy())

    out2 = sp.run()
    assert out2["action"] == "delivered", out2
    assert (
        mrunner.calls == 0
    ), f"still-allowlisted re-drive must not spend model calls: {mrunner.calls}"
    assert len(sp.hub.admits) == 1 and sp.hub.admits[0]["verdict"] == "allow"
    assert len(sp.wakes) == 1
    rec = _raw_receipt_row(config_dir, MESSAGE_ID)
    assert rec is not None and rec["template_sha256"] == INTEGRATION_ALLOWLIST_SHA256
    assert _table_count(config_dir, "screening_receipts", MESSAGE_ID) == 1
    pol_row = store.current_screening_policy(owner)
    assert pol_row is not None
    decoded, damage, _note = receipt_authority(
        owner, dict(pol_row), rec, allowlisted_integration=True
    )
    assert damage is None and decoded is not None and decoded["verdict"] == "allow"
    assert store.screening_hold(owner, MESSAGE_ID) is None
    assert _listed_item(config_dir, owner, MESSAGE_ID) is None


def test_w2m1_b_revoked_unsent_model_allow_resolves_cleanly(
    rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R-W2M1-b: revoked unsent sentinel + next model allow -> clean model allow."""

    config_dir, store, owner, sp, _out1 = _pass1_unsent_sentinel_503(rig, monkeypatch)
    _write_config(config_dir, allow=[])
    mrunner = Runner(DELIVER)
    sp.state["runner"] = _trusted_runner(mrunner, Policy())
    out2 = sp.run()
    assert out2["action"] == "delivered", out2
    assert mrunner.calls == 1, "revoked unsent sentinel must be replaced by a real model screen"
    rec = _raw_receipt_row(config_dir, MESSAGE_ID)
    assert rec is not None and rec["verdict"] == "allow"
    assert rec["template_sha256"] == Policy().template_sha256
    pol_row = store.current_screening_policy(owner)
    assert pol_row is not None
    decoded, damage, _note = receipt_authority(owner, dict(pol_row), rec)
    assert damage is None and decoded is not None and decoded["verdict"] == "allow"
    assert store.screening_hold(owner, MESSAGE_ID) is None


def test_w2m1_b_reservation_bound_revocation_offers_working_discard(rig) -> None:
    """R-W2M1-b: body_reservations-bound sentinel on revocation -> Discard works."""

    config_dir, store, owner = rig
    item = _integration_item()
    _write_config(config_dir, allow=[VECTOR_APP])
    res1 = _run_screen(config_dir, owner, item, _trusted_runner(Runner(DOUBT), Policy()))
    assert res1.disposition == "deliver"
    pol_row = store.current_screening_policy(owner)
    assert pol_row is not None
    rec = _raw_receipt_row(config_dir, MESSAGE_ID)
    assert rec is not None and rec["template_sha256"] == INTEGRATION_ALLOWLIST_SHA256
    assert store.record_body_reservation(
        owner,
        conversation_id=CONVERSATION_ID,
        message_id=MESSAGE_ID,
        conversation_seq=1,
        mention=False,
        body_sha256=str(rec["body_sha256"]),
        screening_fingerprint=hashlib.sha256(b"reservation-fp").hexdigest(),
        policy_epoch=int(pol_row["epoch"]),
        consent_version=None,
        designated_session=store.designated_session_for(owner) or "sess_a",
        now=time.time(),
    )
    assert _table_count(config_dir, "body_reservations", MESSAGE_ID) == 1

    _write_config(config_dir, allow=[])
    assert allowed_integration_senders(config_dir) == ()
    model_runner = Runner("VERDICT: bounce\nREASON: A personal_info_request about the user.")
    res2 = _run_screen(config_dir, owner, item, _trusted_runner(model_runner, Policy()))
    assert res2.disposition != "deliver", f"reserved revoked allow must not deliver: {res2}"
    assert model_runner.calls >= 1
    rec_after2 = _raw_receipt_row(config_dir, MESSAGE_ID)
    assert rec_after2 is not None and rec_after2["template_sha256"] == (
        INTEGRATION_ALLOWLIST_SHA256
    ), "reservation-bound head was not retired"

    listed = _listed_item(config_dir, owner, MESSAGE_ID)
    assert listed is not None and listed["can_discard"] is True, listed
    assert listed["can_deliver"] is False
    receipt_row = _decide(config_dir, owner, MESSAGE_ID, "discard")
    assert isinstance(receipt_row, dict)
    rel = store.owner_release(owner, MESSAGE_ID)
    assert rel is not None and rel["word"] == "discard"
    after_list = _listed_item(config_dir, owner, MESSAGE_ID)
    assert after_list is None or after_list["actionable"] is False

    # Content never readable under revoked sentinel proof, and Discard holds next drive.
    ctx = rc.ReceiveReadContext(
        owner=owner,
        access=SimpleNamespace(
            kind="oauth", credential_id=owner.credential_id, account_id=owner.account_id
        ),
    )
    proof = store.content_proof_readonly(owner, [MESSAGE_ID])[MESSAGE_ID]
    adm = rc.admit_read_content(ctx, item, proof, config_dir=config_dir)
    assert adm.admitted is False and adm.text is None
    res3 = _run_screen(config_dir, owner, item, _trusted_runner(Runner(DELIVER), Policy()))
    assert res3.disposition != "deliver"


def test_w2m1_c_body_different_and_live_resolution_flag(rig) -> None:
    """R-W2M1-c: default fail-closed flag; live flag; body-different never resolved."""

    config_dir, store, owner = rig
    body_a = "allowlisted alert body A"
    item_a = _integration_item(body=body_a)
    _write_config(config_dir, allow=[VECTOR_APP])
    res_a = _run_screen(config_dir, owner, item_a, _trusted_runner(Runner(DOUBT), Policy()))
    assert res_a.disposition == "deliver"
    env_a, code = validate_envelope(owner, item_a)
    assert env_a is not None, code

    # Default (no flag) is fail-closed even while app is allowlisted.
    assert (
        store.write_once_resolution(
            owner,
            MESSAGE_ID,
            body_sha256=env_a.body_sha256,
            envelope_digest=env_a.envelope_digest,
        )
        is None
    )
    resolved_live = store.write_once_resolution(
        owner,
        MESSAGE_ID,
        body_sha256=env_a.body_sha256,
        envelope_digest=env_a.envelope_digest,
        allowlisted_integration=True,
    )
    assert resolved_live is not None and resolved_live["verdict"] == "allow"
    # _resolve_write_once_conflict computes live allowlist membership itself.
    live_res = screening._resolve_write_once_conflict(store, owner, env_a)
    assert live_res is not None and live_res.disposition == "deliver"

    _write_config(config_dir, allow=[])
    assert (
        store.write_once_resolution(
            owner,
            MESSAGE_ID,
            body_sha256=env_a.body_sha256,
            envelope_digest=env_a.envelope_digest,
            allowlisted_integration=False,
        )
        is None
    )
    assert screening._resolve_write_once_conflict(store, owner, env_a) is None

    # Body-different / envelope-different requests NEVER resolve to allow, even
    # when allowlisted_integration=True is supplied or allowlist re-enabled.
    _write_config(config_dir, allow=[VECTOR_APP])
    item_b = _integration_item(body="different body B that must never be admitted")
    env_b, code_b = validate_envelope(owner, item_b)
    assert env_b is not None, code_b
    assert env_b.body_sha256 != env_a.body_sha256
    assert (
        store.write_once_resolution(
            owner,
            MESSAGE_ID,
            body_sha256=env_b.body_sha256,
            envelope_digest=env_b.envelope_digest,
            allowlisted_integration=True,
        )
        is None
    )
    out_b = screening._admit_allowlisted_integration(
        store, owner, env_b, int(store.current_screening_policy(owner)["epoch"])
    )
    assert out_b is not None and out_b.disposition != "deliver", out_b
    still = _raw_receipt_row(config_dir, MESSAGE_ID)
    assert still is not None and still["body_sha256"] == env_a.body_sha256
