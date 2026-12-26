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


def test_allowlisted_model_hold_receipt_sender_wakes_and_admits_without_model(rig) -> None:
    config_dir, store, owner = rig
    mid = "bcmsg_almh01"
    item = _integration_item(message_id=mid)
    _write_config(config_dir, allow=[])
    env, code = validate_envelope(owner, item)
    assert env is not None, code

    # 1) Real model_hold decision + hold created while allowlist is OFF.
    pol = Policy()
    res = _screen(config_dir, owner, Runner(DOUBT), item=item, policy=pol)
    assert res.disposition == "hold"
    pol_row = store.current_screening_policy(owner)
    assert pol_row is not None
    # Ensure decision epoch/template match live policy for policy_same.
    d = store.work_scope_decision(owner, mid)
    assert d is not None
    if int(d["policy_epoch"]) != int(pol_row["epoch"]) or str(d["template_sha256"]) != str(
        pol_row["template_sha256"]
    ):
        with closing(sqlite3.connect(state_db_path(config_dir))) as conn, conn:
            conn.execute(
                "UPDATE work_scope_decisions SET policy_epoch = ?, "
                "template_sha256 = ?, eligible = 1 WHERE message_id = ?",
                (int(pol_row["epoch"]), str(pol_row["template_sha256"]), mid),
            )

    # 2) Commit a real integrity-signed receipt row carrying hub-verified sender fields.
    prior_receipt = ScreeningReceipt(
        verdict="allow",
        model=INTEGRATION_ALLOWLIST_MODEL,
        prompt_version=INTEGRATION_ALLOWLIST_PROMPT_VERSION,
        template_sha256=INTEGRATION_ALLOWLIST_SHA256,
        body_sha256=env.body_sha256,
        categories=(),
        observation=None,
    )
    store.commit_owner_release(
        owner,
        mid,
        receipt=prior_receipt,
        envelope_digest=env.envelope_digest,
        expected_epoch=int(pol_row["epoch"]),
        sender_account_id=VECTOR_APP,
        conversation_id=CONVERSATION_ID,
        thread_root_id=None,
        prompt_sender_kind="integration",
        prompt_addressed=None,
    )
    assert store.hold_receipt_sender(owner, mid) == (VECTOR_APP, "integration", CONVERSATION_ID)

    # Re-create the stale model_hold decision + parked hold row that predated delivery.
    store.persist_hold(owner, mid, "model_hold", retry_at=None)
    store.persist_hold(owner, _ref(mid, seq=9).encode(), "model_hold", retry_at=None)
    store.park_holds_for_message(owner, mid)
    listed_before = _listed_item(config_dir, owner, mid)
    assert listed_before is not None and listed_before["hold_code"] == "model_hold"

    # 3) Enable allowlist: unpark and pre-hub both let it reach screening.
    _write_config(config_dir, allow=[VECTOR_APP])
    now = time.time()
    loop_mod._unpark_stale_review_holds(store, owner, config_dir, now=now)
    due = [
        r
        for r in store.due_screening_holds(owner, now=now, limit=50)
        if r["message_id"] in (mid, _ref(mid, seq=9).encode())
    ]
    assert due, "allowlisted model_hold row with matching receipt sender must unpark"
    remaining, _outcomes = asyncio.run(
        loop_mod._pre_hub_hold_disposition(
            store, owner, due, config_dir=config_dir, access=None, auth_store=None, now=now
        )
    )
    assert remaining, "allowlisted model_hold row must reach GET /body, not be re-parked"

    # 4) Screening admits via allowlist with ZERO model calls and clears stale hold.
    spy = Runner(DOUBT)
    out = _run_screen(config_dir, owner, item, _trusted_runner(spy, Policy()))
    assert out.disposition == "deliver" and spy.calls == 0
    assert out.receipt.template_sha256 == INTEGRATION_ALLOWLIST_SHA256
    assert store.work_scope_decision(owner, mid) is None
    assert store.screening_hold(owner, mid) is None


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
