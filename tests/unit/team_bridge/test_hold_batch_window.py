"""Bulk batch release and single Deliver/Discard over the shared 15-minute Touch ID window.

Real ECDSA P-256 keys stand in for the Secure Enclave main anchor key and the
non-presence window key (same seam pattern as ``test_presence_window.py``):
signatures, ``WindowGrant`` tokens and ``batch-v1:`` manifests are cryptographically
real and checked by the real ``verify_signature`` / ``hr.verify_row`` code, with
``main_messages`` counting main-key Touch ID gestures (one per gesture). Only the
OS/hardware boundary and `sys.platform` are synthetic. All DB/config state lives in
the per-test ``tmp_path`` from ``rig``/``api``.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
import time
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
import yaml
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from local_operator.operator import keychain
from local_operator.operator import sign as sign_mod
from local_operator.operator import trust
from local_operator.operator.verify import (
    PRESENCE_WINDOW_S,
    RELEASE_DOMAIN,
    WINDOW_DOMAIN,
    WindowGrant,
    key_id_for,
    read_window_grant,
    verify_signature,
)
from local_operator.server.features import (
    feature_flags,
    live_feature_flags,
    static_feature_flags,
)
from local_operator.server.utils import desktop_team_bridge_holds as holds
from local_operator.team_bridge import hold_release as hr
from local_operator.team_bridge.connector import runtime_record as rr
from local_operator.team_bridge.store import (
    OWNER_RELEASE_LOCAL_TERMINAL,
    Store,
    StoreRefused,
    state_db_path,
)
from tests.unit.team_bridge import test_hold_release as _thr
from tests.unit.team_bridge.test_hold_release import (
    BODY,
    CONVERSATION_ID,
    DELIVER,
    MESSAGE_ID,
    NEW_WORK,
    PRYING,
    Policy,
    Runner,
    _age_decision,
    _count,
    _screen,
    _setting,
)
from tests.unit.team_bridge.test_holds_triage_release_path import _live
from tests.unit.team_bridge.test_write_once_conflict_review import _conflict

BATCH_PATH = "/v1/desktop/team-bridge/holds/batch"
HOLDS_PATH = "/v1/desktop/team-bridge/holds"
TOKEN_PREFIX = hr._DECISION_TOKEN_PREFIX
_REAL_TIME = time.time

# Re-export the shared fixtures under explicit pytest names via private function
# names: test parameters named `api`/`rig` then never trigger flake8 F811
# (redefinition of an imported module-level fixture symbol).


@pytest.fixture(name="rig")
def _rig_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    return getattr(_thr.rig, "__wrapped__")(tmp_path, monkeypatch)


@pytest.fixture(name="api")
def _api_fixture(rig: Any, monkeypatch: pytest.MonkeyPatch):
    return getattr(_thr.api, "__wrapped__")(rig, monkeypatch)


def _spki(private: Any) -> bytes:
    return private.public_key().public_bytes(Encoding.X962, PublicFormat.UncompressedPoint)


def _der_sign(private: Any, message: bytes) -> bytes:
    return private.sign(message, ec.ECDSA(hashes.SHA256()))


class _ECSigner(keychain.Signer):
    """In-memory ECDSA signer behind ``keychain.Signer`` recording every sign call."""

    def __init__(
        self,
        private: Any,
        spki: bytes,
        *,
        backend: str,
        presence: bool,
        calls: list[bytes],
        before_sign: Any = None,
        fail: bool = False,
    ) -> None:
        super().__init__(
            keychain.KeyHandle(
                backend=backend, key_id=key_id_for(spki), spki=spki, presence=presence
            )
        )
        self._private = private
        self._calls = calls
        self._before_sign = before_sign
        self._fail = fail

    def sign(self, message: bytes, *, timeout: float | None = None) -> bytes:
        if self._before_sign is not None:
            self._before_sign(message)
        if self._fail:
            raise keychain.KeyBackendError("simulated user cancellation", status=-25300)
        self._calls.append(message)
        return _der_sign(self._private, message)


class _SeEnv:
    """Controllable SE main + window keys and clock driving ``operator.sign`` seams."""

    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.root = root
        self.anchor_private = ec.generate_private_key(ec.SECP256R1())
        self.anchor_spki = _spki(self.anchor_private)
        self.anchor_key_id = key_id_for(self.anchor_spki)
        self.window_private = ec.generate_private_key(ec.SECP256R1())
        self.window_spki = _spki(self.window_private)
        self.window_key_id = key_id_for(self.window_spki)
        self.rogue_private = ec.generate_private_key(ec.SECP256R1())
        self.rogue_spki = _spki(self.rogue_private)
        self.clock = {"now": 1_800_000_000.4}
        self.main_messages: list[bytes] = []
        self.window_messages: list[bytes] = []
        self.main_before_sign: Any = None
        self.main_fail = False
        self.ensure_calls = 0

        anchor_obj = trust.OperatorAnchor(
            key_id=self.anchor_key_id,
            spki=self.anchor_spki,
            backend=keychain.SECURE_ENCLAVE,
            presence=True,
            label="se-test-anchor",
            created_at=int(self.clock["now"]),
        )
        anchor_load = trust.AnchorLoad(
            anchor=anchor_obj,
            path=root / "anchor.json",
            root_owned=True,
            reason="test injected",
            exists=True,
        )

        # Preserve rig's team_bridge settings while enabling the default 900s window.
        cfg_path = root / "config.yml"
        doc = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        doc["values"]["operator"] = {"presence_window_s": 900}
        cfg_path.write_text(yaml.safe_dump(doc), encoding="utf-8")

        monkeypatch.setattr(sys, "platform", "darwin")
        monkeypatch.setattr(trust, "load_anchor", lambda uid=None: anchor_load)
        monkeypatch.setattr(
            sign_mod,
            "_window_se_anchor",
            lambda *, config_root, backend_name: (anchor_obj, "secure-enclave"),
        )

        env = self

        def fake_load_signer(
            *, config_root: Path, backend_name: str | None = None
        ) -> keychain.Signer:
            def hook(message: bytes) -> None:
                if env.main_before_sign is not None:
                    env.main_before_sign(message)

            return _ECSigner(
                env.anchor_private,
                env.anchor_spki,
                backend=keychain.SECURE_ENCLAVE,
                presence=True,
                calls=env.main_messages,
                before_sign=hook,
                fail=env.main_fail,
            )

        def fake_ensure_window_key() -> keychain.KeyHandle:
            env.ensure_calls += 1
            return keychain.KeyHandle(
                backend=keychain.SECURE_ENCLAVE,
                key_id=env.window_key_id,
                spki=env.window_spki,
                presence=False,
            )

        def fake_window_signer(spki: bytes) -> keychain.Signer:
            assert spki == env.window_spki
            return _ECSigner(
                env.window_private,
                env.window_spki,
                backend=keychain.SECURE_ENCLAVE,
                presence=False,
                calls=env.window_messages,
            )

        monkeypatch.setattr(sign_mod, "load_signer", fake_load_signer)
        monkeypatch.setattr(sign_mod, "_ensure_window_key", fake_ensure_window_key)
        monkeypatch.setattr(sign_mod, "_window_signer", fake_window_signer)
        monkeypatch.setattr(time, "time", lambda: env.clock["now"])

    def grant_for(self, token: str) -> WindowGrant:
        parsed = read_window_grant(token)
        assert parsed is not None
        return parsed[0]

    def member_window_cert(self, store: Store, owner: Any, message_id: str) -> str:
        row = store.owner_release(owner, message_id)
        assert row is not None
        cert = row.get("batch_window_cert")
        assert isinstance(cert, str) and cert
        return cert

    def set_presence_window_s(self, window_s: int) -> None:
        cfg_path = self.root / "config.yml"
        doc = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        doc.setdefault("values", {}).setdefault("operator", {})["presence_window_s"] = window_s
        cfg_path.write_text(yaml.safe_dump(doc), encoding="utf-8")


@pytest.fixture()
def se_api(api, monkeypatch):
    """Real router + real store + real ECDSA SE window seams; no real config touched."""

    root, store, owner, call = api
    env = _SeEnv(root, monkeypatch)
    return root, store, owner, call, env


def _raw_item(i: int) -> dict[str, Any]:
    mid = f"bcmsg_{i:08x}"
    text = f"{BODY} #{i}"
    sender = f"acc_sender_{i}"
    return {
        "message": {
            "id": mid,
            "thread_id": CONVERSATION_ID,
            "tenant_id": "tnt_1",
            "type": "note",
            "body": {"text": text},
            "body_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "recipient": {"account_id": "acc_recv", "endpoint_id": "bep_recv"},
        },
        "sender": {"account_id": sender, "name": "Victor"},
        "thread": {"id": CONVERSATION_ID, "tenant_id": "tnt_1"},
        "allocation": {"tier": 3, "sender_account_id": sender},
    }


def _seed_holds(
    root: Path,
    owner: Any,
    count: int,
    *,
    start: int = 0,
    reply: str = NEW_WORK,
) -> dict[str, str]:
    """Seed ``count`` work-scope holds from distinct senders (per-sender budget safe)."""

    store = Store(root)
    policy = _live(store, owner) if store.current_screening_policy(owner) is not None else Policy()
    bodies: dict[str, str] = {}
    for i in range(start, start + count):
        item = _raw_item(i)
        mid = item["message"]["id"]
        out = _screen(root, owner, Runner(reply), item=item, policy=policy)
        assert out.hold_code == hr.WORK_SCOPE_HOLD, (out.disposition, out.hold_code)
        bodies[mid] = item["message"]["body_hash"]
    return bodies


def _listed_items(call, owner: Any) -> list[dict[str, Any]]:
    response = call("GET", HOLDS_PATH, params={"expected_account_id": owner.account_id})
    assert response.status_code == 200, response.text
    return response.json()["result"]["items"]


def _frozen_items(
    listed: list[dict[str, Any]],
    store: Store,
    owner: Any,
    *,
    receipt_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    receipt_ids = receipt_ids or set()
    frozen: list[dict[str, Any]] = []
    for item in listed:
        mid = item["message_id"]
        row: dict[str, Any] = {
            "message_id": mid,
            "conversation_id": item["conversation_id"],
            "decision_token": item["decision_token"],
        }
        if mid in receipt_ids:
            assert item["discard_receipt"] is not None
            row["hold_receipt"] = item["discard_receipt"]
        else:
            decision = store.work_scope_decision(owner, mid)
            assert decision is not None
            row["body_sha256"] = decision["body_sha256"]
        frozen.append(row)
    return frozen


def _batch_body(
    owner: Any, items: list[dict[str, Any]], *, word: str = "discard"
) -> dict[str, Any]:
    return {"expected_account_id": owner.account_id, "word": word, "items": items}


# ---------------------------------------------------------------------------
# 1–4. Happy paths: ONE Touch ID cold, 0 warm, shared with approvals, scale, expiry
# ---------------------------------------------------------------------------


def test_cold_batch_dismiss_16_checks_touch_id_once(se_api) -> None:
    root, store, owner, call, env = se_api
    bodies = _seed_holds(root, owner, 20)
    # Age four decisions past the Deliver window so they are Discard-only
    # (`can_discard=True, can_deliver=False`) alongside ordinary items.
    expired_ids = sorted(bodies)[:4]
    for mid in expired_ids:
        _age_decision(root, hr.DELIVER_WINDOW_S + 3600, message_id=mid)
    all_ids = sorted(bodies)
    first_16 = all_ids[:16]

    listed = {i["message_id"]: i for i in _listed_items(call, owner)}
    for mid in expired_ids:
        assert listed[mid]["can_discard"] is True and listed[mid]["can_deliver"] is False
        assert listed[mid]["decision_token"] is not None

    # Real pre-gesture notice agrees with cold vs warm state on this shared window.
    assert sign_mod.window_prompt_notice(purpose="decide", config_root=root) != ""

    selected_listed = [listed[mid] for mid in reversed(first_16)]  # unsorted on wire
    frozen = _frozen_items(selected_listed, store, owner)
    # Mix one receipt-bound Discard in-window into the body-bound batch (legal on discard).
    frozen[-1].pop("body_sha256")
    frozen[-1]["hold_receipt"] = listed[frozen[-1]["message_id"]]["discard_receipt"]

    response = call("POST", BATCH_PATH, json=_batch_body(owner, frozen, word="discard"))
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "private, no-store"
    result = response.json()["result"]

    assert len(env.main_messages) == 1  # ONE main-key Touch ID gesture
    assert env.main_messages[0].startswith(WINDOW_DOMAIN)
    assert len(env.window_messages) == 1  # ONE window-key signature over the manifest
    assert env.window_messages[0].startswith(hr.BATCH_RELEASE_DOMAIN)

    batch_id = result["batch_id"]
    assert isinstance(batch_id, str) and len(batch_id) == 64
    receipts = result["receipts"]
    assert len(receipts) == 16
    assert [r["message_id"] for r in receipts] == sorted(first_16)
    assert all(r["state"] == "discarded" for r in receipts)

    wcert = env.member_window_cert(store, owner, first_16[0])
    assert env.grant_for(wcert).payload() == env.main_messages[0]
    spki, _ = hr.anchor_spki(root)
    assert spki == env.anchor_spki
    for mid in first_16:
        row = store.owner_release(owner, mid)
        assert row is not None
        assert hr.is_batch_release(row) and row["signature"] == hr.BATCH_REF_PREFIX + batch_id
        assert row["key_id"] == env.window_key_id
        assert hr.verify_row(row, spki) is True
        decision = store.work_scope_decision(owner, mid)
        assert decision is not None and hr.release_matches_decision(row, decision) is True

    after = _listed_items(call, owner)
    by_id = {i["message_id"]: i for i in after}
    for mid in first_16:
        assert by_id[mid]["actionable"] is False
        assert by_id[mid]["decision_token"] is None
    for mid in all_ids[16:]:
        assert by_id[mid]["actionable"] is True

    # Window is now warm: the pre-gesture notice agrees (no further Touch ID needed).
    assert sign_mod.window_prompt_notice(purpose="decide", config_root=root) == ""

    # Local-terminal member (expired + receipt-bound): settled locally with audit.
    local_mid = expired_ids[0]
    local_row = store.owner_release(owner, local_mid)
    assert local_row is not None and local_row["outcome"] == OWNER_RELEASE_LOCAL_TERMINAL
    assert store.owner_release_local_terminal(owner, local_mid) is not None
    still_held = _screen(root, owner, Runner(NEW_WORK), item=_item_for(local_mid))
    assert still_held.receipt is None and still_held.hold_code == hr.WORK_SCOPE_HOLD

    # The real connector consumer settles an ordinary pending window-delegated
    # batch Discard via an owner-release reject receipt.
    target = next(mid for mid in first_16 if mid not in expired_ids)
    assert store.owner_release(owner, target)["outcome"] == "pending"
    consumed = _screen(root, owner, Runner(NEW_WORK), item=_item_for(target))
    assert consumed.receipt is not None
    assert consumed.receipt.template_sha256 == hr.OWNER_RELEASE_SHA256
    assert consumed.receipt.verdict == "reject"


def _item_for(mid: str, _body_sha: str | None = None) -> dict[str, Any]:
    """Reconstruct the exact original item (body text, envelope digest, sender)."""

    return _raw_item(int(mid[len("bcmsg_") :], 16))


def test_second_consecutive_batch_rides_warm_window_zero_prompts(se_api) -> None:
    root, store, owner, call, env = se_api
    bodies = _seed_holds(root, owner, 32)
    listed = _listed_items(call, owner)
    first_ids = sorted(bodies)[:16]
    second_ids = sorted(bodies)[16:]

    r1 = call(
        "POST",
        BATCH_PATH,
        json=_batch_body(owner, _frozen_items(listed[:16], store, owner)),
    )
    assert r1.status_code == 200, r1.text
    assert len(env.main_messages) == 1 and len(env.window_messages) == 1

    # 30s later (inside window) a completely different selection costs 0 Touch IDs.
    env.clock["now"] += 30.0
    listed2 = [i for i in _listed_items(call, owner) if i["message_id"] in set(second_ids)]
    assert len(listed2) == 16
    r2 = call(
        "POST",
        BATCH_PATH,
        json=_batch_body(owner, _frozen_items(listed2, store, owner)),
    )
    assert r2.status_code == 200, r2.text
    assert len(env.main_messages) == 1  # STILL one Touch ID total
    assert len(env.window_messages) == 2  # second manifest signed by window key only

    spki, _ = hr.anchor_spki(root)
    for mid in first_ids + second_ids:
        row = store.owner_release(owner, mid)
        assert row is not None and hr.verify_row(row, spki)
    # Both batches share the SAME fixed grant (window does not slide on use).
    assert store.owner_release(owner, first_ids[0])["batch_window_cert"] == (
        store.owner_release(owner, second_ids[0])["batch_window_cert"]
    )


def test_window_prewarmed_by_approval_sign_challenge_needs_zero_touch_id(se_api) -> None:
    root, store, owner, call, env = se_api
    _seed_holds(root, owner, 16)

    approval = sign_mod.sign_challenge(
        challenge="ab" * 32,
        purpose="approve",
        config_root=root,
        session_id="sess-1",
        request_id="card-1",
    )
    assert approval.window_cert and len(env.main_messages) == 1

    listed = _listed_items(call, owner)
    response = call(
        "POST",
        BATCH_PATH,
        json=_batch_body(owner, _frozen_items(listed, store, owner)),
    )
    assert response.status_code == 200, response.text
    assert len(env.main_messages) == 1  # pre-warmed approval grant reused: 0 new Touch ID
    # Window key signed the approval challenge AND our batch manifest (2 window signs).
    assert len(env.window_messages) == 2
    assert env.window_messages[-1].startswith(hr.BATCH_RELEASE_DOMAIN)
    row = store.owner_release(owner, listed[0]["message_id"])
    assert row is not None and row["batch_window_cert"] == approval.window_cert
    assert hr.verify_row(row, env.anchor_spki)


def test_100_items_one_call_and_101_refused_before_prompt(se_api) -> None:
    root, store, owner, call, env = se_api
    _seed_holds(root, owner, 101)
    listed = _listed_items(call, owner)
    assert len(listed) == 101
    assert all(i["decision_token"] for i in listed)

    too_many = _frozen_items(listed, store, owner)
    bad = call("POST", BATCH_PATH, json=_batch_body(owner, too_many))
    assert bad.status_code == 422
    assert bad.json()["detail"]["code"] == "invalid_request"
    assert env.main_messages == [] and env.window_messages == []
    assert _count(root, "owner_releases") == 0 and _count(root, "owner_release_batches") == 0

    ok = call("POST", BATCH_PATH, json=_batch_body(owner, too_many[:100]))
    assert ok.status_code == 200, ok.text
    assert len(ok.json()["result"]["receipts"]) == 100
    assert len(env.main_messages) == 1 and len(env.window_messages) == 1
    assert _count(root, "owner_releases") == 100 and _count(root, "owner_release_batches") == 1
    spki, _ = hr.anchor_spki(root)
    for item in too_many[:100]:
        row = store.owner_release(owner, item["message_id"])
        assert row is not None and hr.verify_row(row, spki)


def test_window_expiry_prompts_again_and_deferred_consume_after_expiry_verifies(se_api) -> None:
    root, store, owner, call, env = se_api
    _seed_holds(root, owner, 48, start=100)

    def take_batch(ids: list[str]) -> dict[str, Any]:
        listed = [i for i in _listed_items(call, owner) if i["message_id"] in set(ids)]
        resp = call(
            "POST", BATCH_PATH, json=_batch_body(owner, _frozen_items(listed, store, owner))
        )
        assert resp.status_code == 200, resp.text
        return resp.json()["result"]

    ids1 = [f"bcmsg_{i:08x}" for i in range(100, 108)]
    ids2 = [f"bcmsg_{i:08x}" for i in range(108, 116)]
    ids3 = [f"bcmsg_{i:08x}" for i in range(116, 124)]
    ids4 = [f"bcmsg_{i:08x}" for i in range(124, 132)]
    assert len(set(ids1 + ids2 + ids3 + ids4)) == 32

    r1 = take_batch(ids1)
    assert len(env.main_messages) == 1
    row1 = store.owner_release(owner, ids1[0])
    cert1 = row1["batch_window_cert"]
    grant1 = env.grant_for(cert1)
    assert grant1.not_after - grant1.issued_at == 900

    # Advance 5 minutes: fixed window not extended, 0 prompts.
    env.clock["now"] += 5 * 60
    take_batch(ids2)
    assert len(env.main_messages) == 1

    # Advance past not_after (minute 20): next Dismiss-all must check Touch ID again.
    env.clock["now"] = float(grant1.not_after + 5)
    # Pre-expiry signatures STILL verify after the window closed (async consume).
    for mid in ids1 + ids2:
        row = store.owner_release(owner, mid)
        assert row is not None and hr.verify_row(row, env.anchor_spki) is True

    r3 = take_batch(ids3)
    assert len(env.main_messages) == 2  # fresh Touch ID for new window
    assert len(env.window_messages) == 3
    assert r3["batch_id"] != r1["batch_id"]
    cert3 = store.owner_release(owner, ids3[0])["batch_window_cert"]
    grant3 = env.grant_for(cert3)
    assert grant3.issued_at > grant1.issued_at and grant3.not_after > grant1.not_after
    assert cert3 != cert1
    for mid in ids3:
        row = store.owner_release(owner, mid)
        assert row is not None and hr.verify_row(row, env.anchor_spki)

    # Warm within grant3's 15-minute window still rides grant3 (0 new prompts).
    r4 = take_batch(ids4)
    assert len(r4["receipts"]) == 8 and len(env.main_messages) == 2

    # Real connector consume of an OLD batch signed inside its window still settles
    # at minute 30 — after grant1.not_after.
    env.clock["now"] = float(grant1.not_after + 900)
    item = _item_for(ids1[0])
    consumed = _screen(root, owner, Runner(NEW_WORK), item=item)
    assert consumed.receipt is not None
    assert consumed.receipt.template_sha256 == hr.OWNER_RELEASE_SHA256
    assert consumed.receipt.verdict == "reject"


def test_decided_at_is_post_grant_with_zero_slack_and_exact_boundaries(se_api) -> None:
    """``decided_at`` is read AFTER the grant is minted, so 0-slack bounds hold exactly."""

    root, store, owner, call, env = se_api
    _seed_holds(root, owner, 3)
    listed = _listed_items(call, owner)
    resp = call("POST", BATCH_PATH, json=_batch_body(owner, _frozen_items(listed, store, owner)))
    assert resp.status_code == 200, resp.text
    for item in listed:
        row = store.owner_release(owner, item["message_id"])
        assert row is not None
        grant = env.grant_for(row["batch_window_cert"])
        decided_at = float(row["decided_at"])
        assert float(grant.issued_at) <= decided_at <= float(grant.not_after)
        assert hr.verify_row(row, env.anchor_spki) is True

    # Exact inclusive boundaries pass with 0 slack on verify_row itself.
    member = store.owner_release(owner, listed[0]["message_id"])
    assert member is not None
    grant = env.grant_for(member["batch_window_cert"])
    for edge in (float(grant.issued_at), float(grant.not_after)):
        assert (
            hr.verify_row(_resign_member_for_test(env, member, decided_at=edge), env.anchor_spki)
            is True
        )


def test_real_sleep_2_3s_between_prepare_and_sign_still_commits_200(se_api, monkeypatch) -> None:
    """Reviewer repro (a): real 2.3s wall sleep after ``prepare_batch`` before signing."""

    root, store, owner, call, env = se_api
    _seed_holds(root, owner, 3)
    listed = _listed_items(call, owner)
    frozen = _frozen_items(listed, store, owner)
    # Use the real wall clock for grant issuance and ``decided_at`` (real sleep).
    monkeypatch.setattr(time, "time", _REAL_TIME)

    orig_prepare = holds.prepare_batch

    def prepare_then_sleep(*args: Any, **kwargs: Any) -> Any:
        prepared = orig_prepare(*args, **kwargs)
        assert isinstance(prepared, holds.PreparedBatch)
        pre_sleep_t = time.time()
        time.sleep(2.3)
        assert time.time() - pre_sleep_t >= 2.2
        return prepared

    monkeypatch.setattr(holds, "prepare_batch", prepare_then_sleep)
    resp = call("POST", BATCH_PATH, json=_batch_body(owner, frozen))
    assert resp.status_code == 200, resp.text
    assert len(resp.json()["result"]["receipts"]) == 3
    assert len(env.main_messages) == 1  # ONE main-key Touch ID for WindowGrant
    assert len(env.window_messages) == 1  # ONE window-key signature for manifest
    for item in frozen:
        row = store.owner_release(owner, item["message_id"])
        assert row is not None
        grant = env.grant_for(row["batch_window_cert"])
        assert float(grant.issued_at) <= float(row["decided_at"]) <= float(grant.not_after)
        assert hr.verify_row(row, env.anchor_spki) is True


def test_pre_mint_lock_delay_over_1s_crossing_second_boundary_still_verifies(
    se_api, monkeypatch
) -> None:
    """Delay >1s before mint's ``now = int(time.time())`` cannot push ``decided_at`` behind."""

    root, store, owner, call, env = se_api
    _seed_holds(root, owner, 3)
    listed = _listed_items(call, owner)
    frozen = _frozen_items(listed, store, owner)
    orig_ensure_key = sign_mod._ensure_window_key
    calls = 0

    def slow_ensure_window_key():
        nonlocal calls
        calls += 1
        # Advance 2.35s BEFORE ``_resolve_window_token`` reads ``issued_at``.
        env.clock["now"] = float(int(env.clock["now"])) + 2.35
        return orig_ensure_key()

    monkeypatch.setattr(sign_mod, "_ensure_window_key", slow_ensure_window_key)
    resp = call("POST", BATCH_PATH, json=_batch_body(owner, frozen))
    assert calls == 1 and resp.status_code == 200, resp.text
    for item in frozen:
        row = store.owner_release(owner, item["message_id"])
        assert row is not None
        grant = env.grant_for(row["batch_window_cert"])
        assert float(row["decided_at"]) >= float(grant.issued_at)
        assert hr.verify_row(row, env.anchor_spki) is True


@pytest.mark.parametrize("advance_s", [5.0, 15.0])
def test_concurrent_approval_warms_shared_window_after_prepare_rides_it(
    se_api, monkeypatch, advance_s
):
    """Reviewer repro (b): concurrent ``sign_challenge(purpose='approve')`` warms window
    5s/15s after batch validation — batch rides THAT grant with 0 extra main signs."""

    root, store, owner, call, env = se_api
    _seed_holds(root, owner, 5)
    frozen = _frozen_items(_listed_items(call, owner), store, owner)
    t0 = env.clock["now"]
    orig_ensure = sign_mod.ensure_window_grant
    warmed = False

    approval_token: list[str] = []

    def concurrent_warm_then_ensure(**kwargs: Any):
        nonlocal warmed
        if not warmed:
            warmed = True
            # Concurrent session approval warms shared presence-window.json at t0+advance_s.
            env.clock["now"] = t0 + advance_s
            approved = sign_mod.sign_challenge(
                challenge="c" * 32,
                purpose="approve",
                request_id="card-1",
                config_root=root,
            )
            assert approved.window_cert and len(env.main_messages) == 1
            approval_token.append(approved.window_cert)
        return orig_ensure(**kwargs)

    monkeypatch.setattr(sign_mod, "ensure_window_grant", concurrent_warm_then_ensure)
    resp = call("POST", BATCH_PATH, json=_batch_body(owner, frozen))
    assert warmed and resp.status_code == 200, resp.text
    assert len(env.main_messages) == 1  # ONLY the approval's Touch ID — 0 extra for batch
    # 2 window-key signs total: 1 for approval's challenge + 1 for batch manifest.
    assert len(env.window_messages) == 2
    assert env.window_messages[-1].startswith(hr.BATCH_RELEASE_DOMAIN)
    for item in frozen:
        row = store.owner_release(owner, item["message_id"])
        assert row is not None
        assert row["batch_window_cert"] == approval_token[0]  # rode the approval's grant
        assert float(row["decided_at"]) >= t0 + advance_s
        assert hr.verify_row(row, env.anchor_spki) is True


# ---------------------------------------------------------------------------
# 5. Forgery & tamper negatives on verify_row and store commit
# ---------------------------------------------------------------------------


def _resign_member_for_test(
    env: _SeEnv,
    member: dict[str, Any],
    *,
    decided_at: float | None = None,
    body_sha256: str | None = None,
    window_private: Any = None,
) -> dict[str, Any]:
    """Rebuild a member row + matching manifest signed by chosen window key."""

    rows_manifest = json.loads(member["batch_manifest"])
    new_rows: list[dict[str, Any]] = []
    entries: list[list[str]] = []
    for entry in rows_manifest:
        new_row = dict(member)
        if decided_at is not None:
            new_row["decided_at"] = decided_at
        if body_sha256 is not None and entry[0] == member["message_id"]:
            new_row["body_sha256"] = body_sha256
        # Keep every field consistent for payload digest computation:
        if entry[0] == member["message_id"]:
            digest_row = {**new_row}
            if body_sha256 is not None:
                digest_row["body_sha256"] = body_sha256
        else:
            digest_row = new_row
        digest = hashlib.sha256(hr.payload_for_row(digest_row)).hexdigest()
        entries.append([entry[0], entry[1], entry[2], entry[3], digest, entry[5]])
        new_rows.append(new_row)
    entries.sort(key=lambda e: e[0])
    manifest = json.dumps(entries, separators=(",", ":"))
    row = next(r for r in new_rows if r["message_id"] == member["message_id"])
    batch_payload = hr.batch_payload(
        row["owner_key"], row["creator_generation"], row["account_id"], row["word"], manifest
    )
    row["batch_manifest"] = manifest
    row["batch_signature"] = _der_sign(window_private or env.window_private, batch_payload).hex()
    return row


def test_verify_row_rejects_forgery_tamper_and_bad_grants(se_api) -> None:
    root, store, owner, call, env = se_api
    _seed_holds(root, owner, 3)
    listed = _listed_items(call, owner)
    assert (
        call(
            "POST", BATCH_PATH, json=_batch_body(owner, _frozen_items(listed, store, owner))
        ).status_code
        == 200
    )
    member = store.owner_release(owner, listed[0]["message_id"])
    assert member is not None and hr.verify_row(member, env.anchor_spki) is True

    spki = env.anchor_spki
    grant = env.grant_for(member["batch_window_cert"])
    payload = hr.batch_payload(
        member["owner_key"],
        member["creator_generation"],
        member["account_id"],
        member["word"],
        member["batch_manifest"],
    )
    assert verify_signature(
        spki=grant.spki, message=payload, signature=bytes.fromhex(member["batch_signature"])
    )

    # 1. window_cert signed by attacker's key (not anchor).
    attacker_grant = WindowGrant(
        anchor_key_id=env.anchor_key_id,
        spki=grant.spki,
        issued_at=grant.issued_at,
        not_after=grant.not_after,
    )
    forged_cert = attacker_grant.encode(
        signature=_der_sign(env.rogue_private, attacker_grant.payload())
    )
    assert hr.verify_row({**member, "batch_window_cert": forged_cert}, spki) is False

    # 2. window_cert delegates a DIFFERENT window key while row signed by original.
    other_grant = WindowGrant(
        anchor_key_id=env.anchor_key_id,
        spki=env.rogue_spki,
        issued_at=grant.issued_at,
        not_after=grant.not_after,
    )
    other_token = other_grant.encode(signature=_der_sign(env.anchor_private, other_grant.payload()))
    assert hr.verify_row({**member, "batch_window_cert": other_token}, spki) is False

    # 3. batch_signature from a different key than window_cert's grant.spki.
    assert (
        hr.verify_row(
            {**member, "batch_signature": _der_sign(env.rogue_private, payload).hex()}, spki
        )
        is False
    )

    # 4. decided_at outside [issued_at, not_after] — even with matching manifest digest
    #    and valid window signature — is refused by the window bound itself.
    # 0-slack: even issued_at - 0.5s or issued_at - 0.001s (signed by the REAL window
    # key with a matching manifest digest) must fail.
    for bad_time in (
        float(grant.issued_at - 30),
        float(grant.issued_at - 0.5),
        float(grant.issued_at - 0.001),
        float(grant.not_after + 0.001),
        float(grant.not_after + 10),
    ):
        forged_row = _resign_member_for_test(env, member, decided_at=bad_time)
        assert hr.verify_row(forged_row, spki) is False

    # 5. decided_at altered without manifest rebuild fails payload digest check.
    assert hr.verify_row({**member, "decided_at": float(member["decided_at"]) + 1.0}, spki) is False
    for nonfinite in (float("nan"), float("inf")):
        assert hr.verify_row({**member, "decided_at": nonfinite}, spki) is False

    # 6. TTL <= 0 or > PRESENCE_WINDOW_S refused even when anchor-signed.
    for ttl in (0, -5, PRESENCE_WINDOW_S + 1):
        bad_ttl_grant = WindowGrant(
            anchor_key_id=env.anchor_key_id,
            spki=env.window_spki,
            issued_at=grant.issued_at,
            not_after=grant.issued_at + ttl,
        )
        token = bad_ttl_grant.encode(
            signature=_der_sign(env.anchor_private, bad_ttl_grant.payload())
        )
        assert hr.verify_row({**member, "batch_window_cert": token}, spki) is False

    # 7. key_id mismatch with wspki (and with anchor on wcert branch) refused.
    assert hr.verify_row({**member, "key_id": key_id_for(env.anchor_spki)}, spki) is False

    # 8. Manifest tampering: member body hash, decision token, non-canonical spacing.
    entries = json.loads(member["batch_manifest"])
    tampered_hash = [list(e) for e in entries]
    tampered_hash[0][3] = "f" * 64
    spaced = json.dumps(entries)  # default separators include spaces
    assert spaced != member["batch_manifest"]
    for bad_manifest in (
        json.dumps(tampered_hash, separators=(",", ":")),
        json.dumps(entries + [list(entries[0])], separators=(",", ":")),
        spaced,
        "not json",
    ):
        assert hr.verify_row({**member, "batch_manifest": bad_manifest}, spki) is False

    # 9. Wrong anchor spki passed by caller, non-string window_cert, garbage bytes.
    assert hr.verify_row(member, env.rogue_spki) is False
    for bad_cert in (123, b"bytes", ["x"], {"token": "x"}, 1.5):
        assert hr.verify_row({**member, "batch_window_cert": bad_cert}, spki) is False

    # 10. Store refuses commit with forged/unverifiable batch_signature and writes ZERO.
    # Use fresh uncommitted holds (all `listed` above were already batch-committed).
    _seed_holds(root, owner, 2, start=900)
    fresh_listed = [i for i in _listed_items(call, owner) if i["actionable"]]
    ids = [i["message_id"] for i in fresh_listed]
    assert len(ids) == 2
    prepared = holds.prepare_batch(
        root,
        owner,
        word="discard",
        account_id=owner.account_id,
        items=_frozen_items(fresh_listed, store, owner),
    )
    assert isinstance(prepared, holds.PreparedBatch)
    forged_rows = [
        (
            {
                **row,
                "signature": hr.BATCH_REF_PREFIX + prepared.batch_id,
                "key_id": env.window_key_id,
            },
            snap,
            sk,
            ha,
            lr,
        )
        for row, snap, sk, ha, lr in prepared.selected
    ]
    with pytest.raises(StoreRefused):
        store.record_owner_release_batch(
            owner,
            batch_id=prepared.batch_id,
            manifest=prepared.manifest,
            signature="ab" * 64,
            batch_window_cert="",
            selected=forged_rows,
            policy_epoch=prepared.policy_epoch,
        )
    for mid in ids:
        assert store.owner_release(owner, mid) is None


# ---------------------------------------------------------------------------
# 6–7. Pre-sign input/state/auth/readiness negatives: 0 prompts, 0 new rows
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case",
    [
        "zero_items",
        "too_many",
        "duplicate_id",
        "missing_token",
        "malformed_token",
        "wrong_token",
        "stale_token",
        "wrong_body_hash",
        "both_proofs",
        "neither_proof",
        "receipt_on_deliver",
        "extra_all_item",
        "extra_all_top",
        "query_param",
        "scope_param",
        "bad_word",
        "unknown_message",
        "non_conversation_message",
        "already_decided_opposite",
        "partial_overlap_same_word",
        "wrong_account",
        "unauthenticated",
    ],
)
def test_pre_sign_negatives_never_prompt_or_partial_write(se_api, case: str) -> None:
    root, store, owner, call, env = se_api
    _seed_holds(root, owner, 4)
    listed = _listed_items(call, owner)
    frozen = _frozen_items(listed, store, owner)
    items = [dict(frozen[0]), dict(frozen[1])]
    word = "discard"
    params: dict[str, Any] | None = None
    auth = True
    top_extra: dict[str, Any] = {}

    expected_status = 422
    expected_code = "invalid_request"

    if case == "zero_items":
        items = []
    elif case == "too_many":
        items = [dict(items[0], message_id=f"bcmsg_{i:08x}") for i in range(200, 301)]
    elif case == "duplicate_id":
        items = [dict(items[0]), dict(items[0])]
    elif case == "missing_token":
        items[0].pop("decision_token")
    elif case == "malformed_token":
        items[0]["decision_token"] = TOKEN_PREFIX + "zzzz"
        expected_status, expected_code = 422, "invalid_request"
    elif case == "wrong_token":
        items[0]["decision_token"] = TOKEN_PREFIX + "0" * 64
        expected_status, expected_code = 409, "snapshot_stale"
    elif case == "stale_token":
        # Re-drive replaces the decision row AFTER the list was read (created_at
        # is in batch_decision_token but NOT in body_sha256 — pure token fence!).
        with store._connect() as conn:
            conn.execute(
                "UPDATE work_scope_decisions SET created_at = created_at + 1 WHERE message_id = ?",
                (items[0]["message_id"],),
            )
        expected_status, expected_code = 409, "snapshot_stale"
    elif case == "wrong_body_hash":
        items[0]["body_sha256"] = "0" * 64
        expected_status, expected_code = 409, "snapshot_stale"
    elif case == "both_proofs":
        items[0]["hold_receipt"] = "1" * 64
    elif case == "neither_proof":
        items[0].pop("body_sha256")
    elif case == "receipt_on_deliver":
        word = "deliver"
        items[0]["hold_receipt"] = items[0].pop("body_sha256")
    elif case == "extra_all_item":
        items[0]["all"] = True
    elif case == "extra_all_top":
        top_extra = {"all": True}
    elif case == "query_param":
        params = {"foo": "1"}
    elif case == "scope_param":
        params = {"scope": "account"}
    elif case == "bad_word":
        word = "delete"
    elif case == "unknown_message":
        items = [dict(items[0], message_id="bcmsg_deadbeef", conversation_id=CONVERSATION_ID)]
        # Token grammar stays valid so this reaches hold lookup.
        expected_status, expected_code = 409, "hold_not_releasable"
    elif case == "non_conversation_message":
        items[0]["message_id"] = "bmsg_legacy1"
    elif case == "already_decided_opposite":
        holds.decide(
            root,
            owner,
            message_id=items[0]["message_id"],
            conversation_id=items[0]["conversation_id"],
            body_sha256=items[0]["body_sha256"],
            word="deliver",
            account_id=owner.account_id,
        )
        # Batch discard over an item already Delivered.
        expected_status, expected_code = 409, "already_decided"
    elif case == "partial_overlap_same_word":
        # 3 items in batch, 1 already discarded by v1: strict all-or-nothing overlap.
        pre = _frozen_items(listed, store, owner)[:3]
        items = pre
        holds.decide(
            root,
            owner,
            message_id=pre[0]["message_id"],
            conversation_id=pre[0]["conversation_id"],
            body_sha256=pre[0]["body_sha256"],
            word="discard",
            account_id=owner.account_id,
        )
        expected_status, expected_code = 409, "already_decided"
    elif case == "wrong_account":
        body = {**_batch_body(owner, items, word=word), "expected_account_id": "acc_other"}
        before_releases = _count(root, "owner_releases")
        main_before, win_before = len(env.main_messages), len(env.window_messages)
        response = call("POST", BATCH_PATH, params=params, auth=auth, json={**body, **top_extra})
        assert response.status_code >= 400 and response.status_code < 500, response.text
        assert len(env.main_messages) == main_before and len(env.window_messages) == win_before
        assert _count(root, "owner_releases") == before_releases
        assert _count(root, "owner_release_batches") == 0
        return
    elif case == "unauthenticated":
        auth = False
        expected_status, expected_code = 401, ""

    before_releases = _count(root, "owner_releases")
    before_batches = _count(root, "owner_release_batches")
    main_before, win_before = len(env.main_messages), len(env.window_messages)
    body = {**_batch_body(owner, items, word=word), **top_extra}
    response = call("POST", BATCH_PATH, params=params, auth=auth, json=body)
    assert response.status_code == expected_status, f"{case}: {response.text}"
    if expected_code:
        assert response.json()["detail"]["code"] == expected_code, response.text
    assert len(env.main_messages) == main_before and len(env.window_messages) == win_before, case
    assert _count(root, "owner_releases") == before_releases, case
    assert _count(root, "owner_release_batches") == before_batches, case
    if case in ("already_decided_opposite", "partial_overlap_same_word"):
        # The pre-decided single item is now a 1-item batch proof on this window
        # host; batch members stayed untouched.
        assert before_releases == 1
        assert before_batches == 1
        for untouched in items[1:]:
            assert store.owner_release(owner, untouched["message_id"]) is None


def test_hold_release_off_refuses_before_prompt(se_api) -> None:
    root, store, owner, call, env = se_api
    _seed_holds(root, owner, 2)
    items = _frozen_items(_listed_items(call, owner), store, owner)
    _setting(root, False)  # disables team_bridge.hold_release (work_scope class)
    response = call("POST", BATCH_PATH, json=_batch_body(owner, items))
    assert response.status_code == 409 and response.json()["detail"]["code"] == "hold_release_off"
    assert env.main_messages == [] and env.window_messages == []
    assert _count(root, "owner_releases") == 0


@pytest.mark.parametrize("size", [1, 4])
def test_release_preflight_and_targeted_wakes_have_constant_open_count(
    se_api, monkeypatch, size
) -> None:
    root, store, owner, call, env = se_api
    ids = sorted(_seed_holds(root, owner, size + 1))
    for mid in ids:
        assert store.park_holds_for_message(owner, mid) > 0
    listed = {i["message_id"]: i for i in _listed_items(call, owner)}
    frozen = _frozen_items([listed[mid] for mid in ids[:-1]], store, owner)
    opens = []
    connect = sqlite3.connect

    def counted(database, *args, **kwargs):
        if state_db_path(root).name in str(database):
            opens.append(str(database))
        return connect(database, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", counted)
    prepared = holds.prepare_batch(
        root, owner, word="deliver", account_id=owner.account_id, items=frozen
    )
    assert isinstance(prepared, holds.PreparedBatch)
    # One read handle plus the policy accessor, never three opens per member.
    assert len(opens) <= 2
    signed = holds.sign_prepared_batch(root, owner, prepared)
    assert len(env.main_messages) == 1
    opens.clear()
    result = holds.commit_batch(root, owner, *signed)
    assert len(opens) == 1  # the same transaction publishes releases and wakes
    assert len(result["receipts"]) == size
    assert all(r["outcome"] == "pending" for r in result["receipts"])
    due = store.due_screening_holds(owner, now=time.time())
    assert {r["message_id"] for r in due} == set(ids[:-1])


def test_batch_deliver_and_expired_deliver_refusals(se_api) -> None:
    root, store, owner, call, env = se_api
    bodies = _seed_holds(root, owner, 2)
    listed = {i["message_id"]: i for i in _listed_items(call, owner)}
    ids = sorted(bodies)
    old_id = ids[0]
    _age_decision(root, hr.DELIVER_WINDOW_S + 60, message_id=old_id)
    listed = {i["message_id"]: i for i in _listed_items(call, owner)}

    # Deliver on an expired-Deliver item refuses deliver_expired before prompt,
    # even though Dismiss on it is allowed.
    old_item = dict(listed[old_id])
    frozen_old = _frozen_items([old_item], store, owner)
    r_del = call("POST", BATCH_PATH, json=_batch_body(owner, frozen_old, word="deliver"))
    assert r_del.status_code == 409 and r_del.json()["detail"]["code"] == "deliver_expired"

    # Batch Deliver on two fresh in-window items works and rides the same window.
    fresh_items = _frozen_items([listed[ids[1]]], store, owner)
    r_ok = call("POST", BATCH_PATH, json=_batch_body(owner, fresh_items, word="deliver"))
    assert r_ok.status_code == 200, r_ok.text
    assert r_ok.json()["result"]["receipts"][0]["state"] == "released"
    assert len(env.main_messages) == 1
    row = store.owner_release(owner, ids[1])
    assert row is not None and row["word"] == "deliver" and hr.verify_row(row, env.anchor_spki)


def test_readiness_gate_live_connector_version_and_feature_flag(se_api, monkeypatch) -> None:
    root, store, owner, call, env = se_api
    _seed_holds(root, owner, 3)
    items = _frozen_items(_listed_items(call, owner), store, owner)

    # 1. No record → ready True, live flag advertised, static stays 1.
    assert not rr.record_path(root).exists()
    assert hr.batch_writer_ready(root) is True
    assert static_feature_flags()["team_bridge_hold_release"] == 1
    assert "team_bridge_hold_batch_release" not in static_feature_flags()
    assert live_feature_flags().get("team_bridge_hold_batch_release") == 1
    assert feature_flags().get("team_bridge_hold_batch_release") == 1

    def write_record(version: Any, *, include_version: bool = True) -> None:
        rec: dict[str, Any] = {"pid": 4242, "started_at": 1.0, "singleton": "held"}
        if include_version:
            rec["version"] = version
        path = rr.record_path(root)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rec), encoding="utf-8")

    # 2. Proven live legacy connector 0.118.0 → not ready, flag omitted, 409 state_unavailable
    #    with 0 prompts and 0 rows — even if manual hold_release_batch: true is set!
    cfg_path = root / "config.yml"
    cfg_doc = yaml.safe_load(cfg_path.read_text()) or {}
    cfg_doc["values"]["team_bridge"]["hold_release_batch"] = True
    cfg_path.write_text(json.dumps(cfg_doc))

    monkeypatch.setattr(rr, "_receiver_alive", lambda pid, path: True)
    # Pre-releases like 0.118.26rc1 sort BEFORE 0.118.26 and must be refused.
    for bad_version in (
        "0.118.0",
        "0.118.25",
        "0.118.26rc1",
        "0.118.26.dev1",
        "0.118.26a1",
        "",
        "garbage",
        None,
    ):
        write_record(bad_version)
        assert hr.batch_writer_ready(root) is False
        assert "team_bridge_hold_batch_release" not in live_feature_flags()
        assert "team_bridge_hold_batch_release" not in feature_flags()
    write_record(None, include_version=False)
    assert hr.batch_writer_ready(root) is False

    write_record("0.118.0")
    resp = call("POST", BATCH_PATH, json=_batch_body(owner, items))
    assert resp.status_code == 409 and resp.json()["detail"]["code"] == "state_unavailable"
    assert env.main_messages == [] and env.window_messages == []
    assert _count(root, "owner_releases") == 0 and _count(root, "owner_release_batches") == 0

    # 3. Reader-floor and newer clean releases on a live receiver → ready.
    for good_version in ("0.118.26", "0.118.27", "0.134.7"):
        write_record(good_version)
        assert hr.batch_writer_ready(root) is True
        assert live_feature_flags().get("team_bridge_hold_batch_release") == 1

    # 4. Dead / unproven receiver with old version → ready (no legacy process running).
    write_record("0.118.0")
    monkeypatch.setattr(rr, "_receiver_alive", lambda pid, path: False)
    assert hr.batch_writer_ready(root) is True
    monkeypatch.setattr(rr, "_receiver_alive", lambda pid, path: None)
    assert hr.batch_writer_ready(root) is True

    # 4b. EXISTING-but-corrupt record file → False (matches docstring); deleting it → True.
    rec_path = rr.record_path(root)
    for raw in ("{broken json", "[1, 2, 3]", "{}", '{"pid": "not-an-int"}'):
        rec_path.write_text(raw, encoding="utf-8")
        assert hr.batch_writer_ready(root) is False, raw
    rec_path.unlink()
    assert not rec_path.exists() and hr.batch_writer_ready(root) is True

    # 5. batch_writer_ready itself raising is swallowed by live_feature_flags.
    monkeypatch.setattr(
        hr, "batch_writer_ready", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("io"))
    )
    assert "team_bridge_hold_batch_release" not in live_feature_flags()


# ---------------------------------------------------------------------------
# 8. Atomicity, mid-sign races, exact committed retry and overlap
# ---------------------------------------------------------------------------


def test_exact_committed_retry_and_reordered_retry_never_prompt_again(se_api) -> None:
    root, store, owner, call, env = se_api
    _seed_holds(root, owner, 4)
    items = _frozen_items(_listed_items(call, owner), store, owner)
    body = _batch_body(owner, items)

    first = call("POST", BATCH_PATH, json=body)
    assert first.status_code == 200, first.text
    assert len(env.main_messages) == 1

    # Identical retry and reordered retry both return the exact same committed
    # receipts without signing (and still work AFTER the window has expired!).
    grant = env.grant_for(env.member_window_cert(store, owner, items[0]["message_id"]))
    env.clock["now"] = float(grant.not_after + 600)

    again = call("POST", BATCH_PATH, json=body)
    assert again.status_code == 200 and again.json()["result"] == first.json()["result"]
    reordered = call("POST", BATCH_PATH, json={**body, "items": list(reversed(items))})
    assert reordered.status_code == 200
    assert reordered.json()["result"] == first.json()["result"]
    assert len(env.main_messages) == 1 and len(env.window_messages) == 1

    # Subset of the committed batch (different batch_id) or flipped word → overlap
    # refusal WITHOUT prompting again.
    subset = call("POST", BATCH_PATH, json=_batch_body(owner, items[:1]))
    assert subset.status_code == 409 and subset.json()["detail"]["code"] == "already_decided"
    flipped = call("POST", BATCH_PATH, json=_batch_body(owner, items, word="deliver"))
    assert flipped.status_code == 409 and flipped.json()["detail"]["code"] == "already_decided"
    assert len(env.main_messages) == 1 and len(env.window_messages) == 1


def test_corrupt_committed_batch_rows_refuse_retry_state_unavailable(se_api) -> None:
    root, store, owner, call, env = se_api
    _seed_holds(root, owner, 2)
    items = _frozen_items(_listed_items(call, owner), store, owner)
    assert call("POST", BATCH_PATH, json=_batch_body(owner, items)).status_code == 200

    with store._connect() as conn:
        conn.execute(
            "UPDATE owner_releases SET body_sha256 = ? WHERE message_id = ?",
            ("0" * 64, items[0]["message_id"]),
        )
    retry = call("POST", BATCH_PATH, json=_batch_body(owner, items))
    assert retry.status_code == 409 and retry.json()["detail"]["code"] == "state_unavailable"
    assert len(env.main_messages) == 1


@pytest.mark.parametrize("mode", ["store_refused", "raw_error"])
def test_injected_member_insert_failure_rolls_back_everything(
    se_api, monkeypatch, mode: str
) -> None:
    root, store, owner, call, env = se_api
    # Include local-terminal items (aged receipt-bound) so rollback covers local audit
    # rows, parked holds AND the batch proof row together with owner_releases.
    _seed_holds(root, owner, 4)
    all_ids = sorted(f"bcmsg_{i:08x}" for i in range(4))
    aged_id = all_ids[-1]
    _age_decision(root, hr.DELIVER_WINDOW_S + 10, message_id=aged_id)
    listed = _listed_items(call, owner)
    items = _frozen_items(listed, store, owner, receipt_ids={aged_id})

    real_insert = Store._insert_owner_release
    calls = {"n": 0}

    def failing_insert(self, conn, o, row, *, outcome, outcome_at):
        calls["n"] += 1
        if calls["n"] == 3:
            if mode == "raw_error":
                raise RuntimeError("simulated sqlite crash on member 3")
            raise StoreRefused("busy", "simulated lock failure on member 3")
        return real_insert(self, conn, o, row, outcome=outcome, outcome_at=outcome_at)

    monkeypatch.setattr(Store, "_insert_owner_release", failing_insert)
    body = _batch_body(owner, items)
    if mode == "raw_error":
        with pytest.raises(RuntimeError, match="simulated sqlite crash"):
            call("POST", BATCH_PATH, json=body)
    else:
        response = call("POST", BATCH_PATH, json=body)
        assert response.status_code in (409, 422), response.text

    monkeypatch.setattr(Store, "_insert_owner_release", real_insert)
    assert _count(root, "owner_release_batches") == 0
    assert _count(root, "owner_releases") == 0
    assert _count(root, "owner_release_local_terminals") == 0
    for mid in all_ids:
        assert store.owner_release(owner, mid) is None
    assert store.owner_release_local_terminal(owner, aged_id) is None
    with closing(sqlite3.connect(state_db_path(root))) as conn, conn:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(screening_holds)")}
        parked = (
            conn.execute(
                "SELECT COUNT(*) FROM screening_holds WHERE COALESCE(parked, 0) = 1"
            ).fetchone()[0]
            if "parked" in cols
            else 0
        )
    assert int(parked) == 0


@pytest.mark.parametrize("change", ["mutate_decision", "owner_generation"])
def test_concurrent_mutation_during_touch_id_aborts_commit_zero_rows(se_api, change: str) -> None:
    root, store, owner, call, env = se_api
    _seed_holds(root, owner, 4)
    items = _frozen_items(_listed_items(call, owner), store, owner)
    target_mid = items[-1]["message_id"]

    def mutate_during_prompt(message: bytes) -> None:
        assert message.startswith(WINDOW_DOMAIN)
        if change == "mutate_decision":
            # A connector re-drive replaces the decision row while Touch ID sheet is open.
            with store._connect() as conn:
                conn.execute("DELETE FROM work_scope_decisions WHERE message_id = ?", (target_mid,))
            store.record_work_scope_decision(
                owner,
                target_mid,
                conversation_id=CONVERSATION_ID,
                body_sha256=hashlib.sha256(f"{BODY} #0".encode()).hexdigest(),
                envelope_digest=items[-1]["decision_token"][13:],
                screener_provider="anthropic",
                screener_model="claude-sonnet-5-5",
                template_sha256="0" * 64,
                prompt_version="v2",
                categories=["new_work_request"],
                policy_epoch=1,
                sender_digest=hr.sender_digest("acc_sender_new"),
                now=time.time() + 50,
                screener_verdict="bounce",
                screener_hop=0,
                screener_preferred=True,
            )
        else:
            with store._connect() as conn:
                conn.execute(
                    "UPDATE enrollments SET enrollment_generation = enrollment_generation + 1"
                )

    env.main_before_sign = mutate_during_prompt
    response = call("POST", BATCH_PATH, json=_batch_body(owner, items))
    assert response.status_code == 409, response.text
    assert response.json()["detail"]["code"] in ("snapshot_stale", "hold_not_releasable")
    assert len(env.main_messages) == 1
    assert _count(root, "owner_release_batches") == 0
    assert _count(root, "owner_releases") == 0


# ---------------------------------------------------------------------------
# 9. Mixed Discard kinds, local-terminal settlements & Discard-only members
# ---------------------------------------------------------------------------


def test_mixed_discard_kinds_local_terminal_and_discard_only_members(se_api) -> None:
    root, store, owner, call, env = se_api
    # MESSAGE_ID is reserved for a write_once_conflict local-terminal Discard.
    _conflict(root, store, owner, first=DELIVER, second=PRYING)
    bodies = _seed_holds(root, owner, 3, start=500)
    mids = sorted(bodies)
    aged_body_id, aged_receipt_id, fresh_body_id = mids[0], mids[1], mids[2]
    # Age two items past Deliver window: can_discard True, can_deliver False.
    _age_decision(root, hr.DELIVER_WINDOW_S + 120, message_id=aged_body_id)
    _age_decision(root, hr.DELIVER_WINDOW_S + 120, message_id=aged_receipt_id)

    listed = {i["message_id"]: i for i in _listed_items(call, owner)}
    conflict_item = listed[MESSAGE_ID]
    # write_once_conflict is Discard-only here (second pass bounced): token exposed!
    assert conflict_item["can_discard"] is True and conflict_item["can_deliver"] is False
    assert conflict_item["decision_token"] is not None
    assert (
        listed[aged_body_id]["can_deliver"] is False and listed[aged_body_id]["can_discard"] is True
    )
    # Discard-only decisions keep the DB `eligible` flag truthy (verified finding):
    for mid in (MESSAGE_ID, aged_body_id, aged_receipt_id):
        decision = store.work_scope_decision(owner, mid)
        assert decision is not None and decision["eligible"] == 1
        assert hr.batch_decision_token(decision) == listed[mid]["decision_token"]

    chosen = [
        listed[aged_body_id],
        listed[fresh_body_id],
        conflict_item,
        listed[aged_receipt_id],
    ]
    receipt_ids = {aged_receipt_id, MESSAGE_ID}
    frozen = _frozen_items(chosen, store, owner, receipt_ids=receipt_ids)
    # Also give aged_body_id a receipt binding (past-window receipt → local terminal)
    # while fresh_body_id keeps body_sha256 (body-bound → pending for connector).
    frozen = [
        next(dict(x) for x in frozen if x["message_id"] == mid)
        for mid in (fresh_body_id, aged_receipt_id, MESSAGE_ID, aged_body_id)
    ]
    frozen_for_fresh = dict(frozen[0])
    assert "body_sha256" in frozen_for_fresh and "hold_receipt" not in frozen_for_fresh

    response = call("POST", BATCH_PATH, json=_batch_body(owner, frozen, word="discard"))
    assert response.status_code == 200, response.text
    assert len(env.main_messages) == 1 and len(env.window_messages) == 1

    receipts = response.json()["result"]["receipts"]
    assert [r["message_id"] for r in receipts] == sorted(
        [fresh_body_id, aged_receipt_id, MESSAGE_ID, aged_body_id]
    )
    by_mid = {r["message_id"]: r for r in receipts}
    assert by_mid[fresh_body_id]["outcome"] == "pending"
    for mid in (aged_receipt_id, MESSAGE_ID):
        assert by_mid[mid]["outcome"] == OWNER_RELEASE_LOCAL_TERMINAL
        audit = store.owner_release_local_terminal(owner, mid)
        assert audit is not None and audit["outcome"] == OWNER_RELEASE_LOCAL_TERMINAL

    assert store.owner_release_local_terminal(owner, aged_receipt_id)["reason"] == (
        "hub_unconfirmed_after_deliver_window"
    )
    assert store.owner_release_local_terminal(owner, MESSAGE_ID)["reason"] == (
        "write_once_conflict_committed_allow"
    )

    spki, _ = hr.anchor_spki(root)
    for mid in (fresh_body_id, aged_receipt_id, MESSAGE_ID):
        row = store.owner_release(owner, mid)
        assert row is not None and hr.verify_row(row, spki) and hr.is_batch_release(row)
        decision = store.work_scope_decision(owner, mid)
        assert decision is not None and hr.release_matches_decision(row, decision)

    with closing(sqlite3.connect(state_db_path(root))) as conn, conn:
        parked_rows = dict(
            conn.execute("SELECT message_id, COALESCE(parked, 0) FROM screening_holds").fetchall()
        )
    # Local-terminal holds are parked; body-bound Discard is left unparked for connector.
    assert parked_rows.get(aged_receipt_id) == 1
    assert parked_rows.get(fresh_body_id) in (0, None)


def test_write_once_conflict_body_bound_discard_also_settles_locally_in_batch(se_api) -> None:
    root, store, owner, call, env = se_api
    _conflict(root, store, owner, first=DELIVER, second=PRYING)
    listed = _listed_items(call, owner)
    (item,) = [i for i in listed if i["message_id"] == MESSAGE_ID]
    # Body-sha256 binding (NOT receipt) on write_once_conflict still settles locally.
    frozen = _frozen_items([item], store, owner)
    response = call("POST", BATCH_PATH, json=_batch_body(owner, frozen))
    assert response.status_code == 200, response.text
    row = store.owner_release(owner, MESSAGE_ID)
    assert row is not None and row["outcome"] == OWNER_RELEASE_LOCAL_TERMINAL
    assert hr.verify_row(row, env.anchor_spki)


# ---------------------------------------------------------------------------
# 10. window_s=0 and non-SE / file-only fallbacks (direct main-key signature)
# ---------------------------------------------------------------------------


def test_window_s_zero_disables_warm_window_and_signs_with_main_key_directly(se_api) -> None:
    root, store, owner, call, env = se_api
    _seed_holds(root, owner, 4, start=700)
    ids = sorted(f"bcmsg_{i:08x}" for i in range(700, 704))
    listed = _listed_items(call, owner)

    # First batch mints a warm window token (1 main-key Touch ID for the grant).
    first = _frozen_items([i for i in listed if i["message_id"] in set(ids[:2])], store, owner)
    assert call("POST", BATCH_PATH, json=_batch_body(owner, first)).status_code == 200
    warm_main_count = len(env.main_messages)
    assert warm_main_count == 1

    # Now set presence_window_s=0 while warm token is still cached: next batch must
    # NOT use the warm token or window key — it signs manifest with MAIN key directly.
    env.set_presence_window_s(0)
    second = _frozen_items([i for i in listed if i["message_id"] in set(ids[2:])], store, owner)
    resp = call("POST", BATCH_PATH, json=_batch_body(owner, second))
    assert resp.status_code == 200, resp.text
    assert len(env.window_messages) == 1  # unchanged: window key NOT used!
    assert len(env.main_messages) == 2  # one direct main-key signature on manifest
    assert env.main_messages[-1].startswith(hr.BATCH_RELEASE_DOMAIN)

    for item in second:
        row = store.owner_release(owner, item["message_id"])
        assert row is not None
        assert row["batch_window_cert"] == ""  # stored '' in proof row
        assert row["key_id"] == key_id_for(env.anchor_spki)
        assert hr.verify_row(row, env.anchor_spki) is True
        assert verify_signature(
            spki=env.anchor_spki,
            message=hr.batch_payload(
                row["owner_key"],
                row["creator_generation"],
                row["account_id"],
                row["word"],
                row["batch_manifest"],
            ),
            signature=bytes.fromhex(row["batch_signature"]),
        )


def test_non_se_file_only_backend_uses_direct_main_key_signature_without_prompt(
    api, monkeypatch
) -> None:
    """Real file-only operator key from `rig` (staged anchor; `_window_se_anchor` None)."""

    root, store, owner, call = api
    assert hr.key_protection(root) == "file_only"
    spki, key_id = hr.anchor_spki(root)
    assert spki is not None

    _seed_holds(root, owner, 5)
    listed = _listed_items(call, owner)
    frozen = _frozen_items(listed, store, owner)
    window_calls = []
    orig_sign = hr.sign_batch_release

    def spy_sign(config_dir, message, **kwargs: Any):
        out = orig_sign(config_dir, message, **kwargs)
        window_calls.append(out[2])
        return out

    monkeypatch.setattr(hr, "sign_batch_release", spy_sign)
    response = call("POST", BATCH_PATH, json=_batch_body(owner, frozen))
    assert response.status_code == 200, response.text
    assert window_calls == [""]

    with store._connect() as conn:
        certs = [
            r[0]
            for r in conn.execute("SELECT batch_window_cert FROM owner_release_batches").fetchall()
        ]
    assert certs == [""]
    for item in frozen:
        row = store.owner_release(owner, item["message_id"])
        assert row is not None and hr.is_batch_release(row)
        assert row["key_id"] == key_id
        assert hr.verify_row(row, spki) is True


def test_sign_windowed_message_non_se_fallback_signs_exact_bytes(tmp_path, monkeypatch) -> None:
    """Non-SE fallback signs `message` verbatim with the main key and `window_cert == ''`."""

    pair_private = ec.generate_private_key(ec.SECP256R1())
    pair_spki = _spki(pair_private)
    calls: list[bytes] = []
    signer = _ECSigner(pair_private, pair_spki, backend="file-only", presence=False, calls=calls)
    monkeypatch.setattr(sign_mod, "_window_se_anchor", lambda *, config_root, backend_name: None)
    monkeypatch.setattr(sign_mod, "load_signer", lambda *, config_root, backend_name=None: signer)

    result = sign_mod.sign_windowed_message(
        message=b"exact-batch-payload-bytes", config_root=tmp_path, purpose="decide"
    )
    assert result.window_cert == "" and result.key_id == key_id_for(pair_spki)
    assert calls == [b"exact-batch-payload-bytes"]
    assert verify_signature(
        spki=pair_spki,
        message=b"exact-batch-payload-bytes",
        signature=bytes.fromhex(result.sig),
    )


# ---------------------------------------------------------------------------
# 11. Signing-unavailable closed mapping and model_hold review batch members
# ---------------------------------------------------------------------------


def test_signing_cancel_maps_closed_reason_without_leak_and_zero_rows(se_api) -> None:
    root, store, owner, call, env = se_api
    _seed_holds(root, owner, 3)
    items = _frozen_items(_listed_items(call, owner), store, owner)
    env.main_fail = True
    response = call("POST", BATCH_PATH, json=_batch_body(owner, items))
    assert response.status_code == 409, response.text
    assert response.json()["detail"]["code"] == "release_signing_unavailable"
    assert "simulated user cancellation" not in response.text
    assert str(root) not in response.text
    assert len(env.main_messages) == 0 and len(env.window_messages) == 0
    assert _count(root, "owner_release_batches") == 0 and _count(root, "owner_releases") == 0


def test_sign_batch_release_no_anchor_and_mid_sign_anchor_swap_refused(se_api, monkeypatch) -> None:
    root, _store, _owner, _call, env = se_api

    monkeypatch.setattr(hr, "anchor_spki", lambda _c: (None, ""))
    with pytest.raises(hr.ReleaseSigningUnavailable) as no_anchor:
        hr.sign_batch_release(root, b"payload")
    assert no_anchor.value.reason == "no_anchor"
    assert env.main_messages == []

    # Anchor changes mid-sign: refused closed as backend_unavailable, never trusted.
    calls = iter(
        [(env.anchor_spki, env.anchor_key_id), (env.rogue_spki, key_id_for(env.rogue_spki))]
    )
    monkeypatch.setattr(hr, "anchor_spki", lambda _c: next(calls))
    with pytest.raises(hr.ReleaseSigningUnavailable) as swapped:
        hr.sign_batch_release(root, b"payload")
    assert swapped.value.reason == "backend_unavailable"
    assert hr.RELEASE_SIGNING_REASONS >= {"no_anchor", "backend_unavailable"}


def test_model_hold_review_discard_batch_and_verified_release_reader(se_api) -> None:
    from local_operator.team_bridge.store import _owner_key
    from tests.unit.team_bridge.test_hold_release import DOUBT

    root, store, owner, call, env = se_api
    assert hr.review_enabled(root) is True
    # One work-scope hold + two model_hold review holds in ONE batch Discard.
    _seed_holds(root, owner, 1, start=800)
    mh_ids = [f"bcmsg_{i:08x}" for i in (801, 802)]
    for i, mid in zip((801, 802), mh_ids):
        out = _screen(root, owner, Runner(DOUBT), item=_raw_item(i))
        assert out.disposition == "hold" and out.hold_code == "model_hold"
        decision = store.work_scope_decision(owner, mid)
        assert decision is not None and decision["hold_code"] == "model_hold"
        assert int(decision["eligible"]) == 1  # review rows are eligible=1 unless budget-capped

    listed = _listed_items(call, owner)
    by_id = {i["message_id"]: i for i in listed}
    for mid in mh_ids:
        assert by_id[mid]["can_discard"] is True and by_id[mid]["decision_token"] is not None

    items = _frozen_items(listed, store, owner)
    response = call("POST", BATCH_PATH, json=_batch_body(owner, items))
    assert response.status_code == 200, response.text
    assert len(env.main_messages) == 1 and len(env.window_messages) == 1

    spki = env.anchor_spki
    key = _owner_key(owner)
    with store._connect() as conn:
        for mid in sorted(by_id):
            row = store.owner_release(owner, mid)
            decision = store.work_scope_decision(owner, mid)
            assert row is not None and decision is not None
            assert hr.verify_row(row, spki) and hr.release_matches_decision(row, decision)
            # Store's internal verified-release helper also attaches window proof.
            internal = store._verified_release(conn, key, mid)
            assert internal is not None and internal["verified"] is True
            assert internal["batch_window_cert"] == row["batch_window_cert"]


# ---------------------------------------------------------------------------
# 11. Wave-1 m2 remediation: mid-write SQLite OperationalError -> typed 409, 0 rows
# ---------------------------------------------------------------------------


def test_sqlite_operational_error_rolls_back_and_returns_409_state_unavailable(
    se_api, monkeypatch
) -> None:
    """Reviewer m2: ``OperationalError`` (e.g. lock/SQLITE_IOERR mid-write) must never 500."""

    root, store, owner, call, env = se_api
    _seed_holds(root, owner, 6)
    frozen = _frozen_items(_listed_items(call, owner), store, owner)

    real_insert = store.__class__._insert_owner_release
    seen = 0

    def failing_insert(self: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal seen
        seen += 1
        if seen == 4:
            raise sqlite3.OperationalError("database is locked (simulated SQLITE_BUSY)")
        return real_insert(self, *args, **kwargs)

    monkeypatch.setattr(store.__class__, "_insert_owner_release", failing_insert)
    resp = call("POST", BATCH_PATH, json=_batch_body(owner, frozen))
    assert seen == 4
    assert resp.status_code == 409, resp.text
    assert resp.json()["detail"]["code"] == "state_unavailable"

    # Whole transaction rolled back: zero member rows, zero batch proof rows, zero audits.
    assert _count(root, "owner_releases") == 0
    assert _count(root, "owner_release_batches") == 0
    assert _count(root, "owner_release_local_terminals") == 0
    for item in frozen:
        assert store.owner_release(owner, item["message_id"]) is None

    # And the very next click after the transient SQLite error succeeds cleanly.
    resp2 = call("POST", BATCH_PATH, json=_batch_body(owner, frozen))
    assert resp2.status_code == 200, resp2.text
    assert len(resp2.json()["result"]["receipts"]) == 6


def test_purged_window_key_on_sign_re_mints_cold_and_commits_verified_batch(
    se_api, monkeypatch
) -> None:
    """Window key unusable AFTER ``ensure_window_grant`` resolves token: re-mint under lock."""

    root, store, owner, call, env = se_api
    _seed_holds(root, owner, 3)
    frozen = _frozen_items(_listed_items(call, owner), store, owner)

    # Simulate a REAL purge: window key fails on every sign until re-ensured cold.
    orig_sign_with_window = sign_mod._sign_with_window_key
    orig_ensure_key = sign_mod._ensure_window_key
    purged = {"flag": True}

    def sign_if_not_purged(wspki: bytes, message: bytes, token: str) -> Any:
        if purged["flag"]:
            raise keychain.KeyBackendError("simulated purged window key")
        return orig_sign_with_window(wspki, message, token)

    def re_ensure_key() -> Any:
        purged["flag"] = False
        return orig_ensure_key()

    # Pre-seed warm grant cache (no window signing), then purge the window key.
    first_grant = sign_mod.ensure_window_grant(config_root=root, purpose="decide")
    assert first_grant is not None
    monkeypatch.setattr(sign_mod, "_sign_with_window_key", sign_if_not_purged)
    monkeypatch.setattr(sign_mod, "_ensure_window_key", re_ensure_key)

    resp = call("POST", BATCH_PATH, json=_batch_body(owner, frozen))
    assert resp.status_code == 200, resp.text
    # Initial grant mint (1) + cold re-mint after window-key purge (1) = 2 main signs.
    assert len(env.main_messages) == 2
    for item in frozen:
        row = store.owner_release(owner, item["message_id"])
        assert row is not None and hr.verify_row(row, env.anchor_spki) is True
        assert row["batch_window_cert"] != first_grant[0]  # fresh window_cert from re-mint


# ---------------------------------------------------------------------------
# 12. Single held-message Deliver/Discard rides the SAME shared window proof
# ---------------------------------------------------------------------------


def _single_path(mid: str, word: str) -> str:
    return f"{HOLDS_PATH}/{mid}/{word}"


def _single_body(owner: Any, frozen: dict[str, Any]) -> dict[str, Any]:
    body: dict[str, Any] = {
        "expected_account_id": owner.account_id,
        "conversation_id": frozen["conversation_id"],
    }
    if "hold_receipt" in frozen:
        body["hold_receipt"] = frozen["hold_receipt"]
    else:
        body["body_sha256"] = frozen["body_sha256"]
    return body


def _single_frozen(call: Any, store: Store, owner: Any) -> dict[str, dict[str, Any]]:
    listed = _listed_items(call, owner)
    return {item["message_id"]: item for item in _frozen_items(listed, store, owner)}


_SINGLE_RECEIPT_KEYS = {
    "message_id",
    "state",
    "decided_at",
    "key_id",
    "record_digest",
    "outcome",
}


def test_single_deliver_and_discard_ride_shared_window_zero_extra_touch_id(se_api) -> None:
    root, store, owner, call, env = se_api
    bodies = _seed_holds(root, owner, 5)
    ids = sorted(bodies)
    frozen = _single_frozen(call, store, owner)

    # Cold single Deliver: ONE main-key Touch ID mints the shared WindowGrant;
    # the row is a normal 1-item batch-v1 proof signed by the window key.
    first = call("POST", _single_path(ids[0], "deliver"), json=_single_body(owner, frozen[ids[0]]))
    assert first.status_code == 200, first.text
    receipt = first.json()["result"]
    assert set(receipt) == _SINGLE_RECEIPT_KEYS
    assert receipt["message_id"] == ids[0] and receipt["state"] == "released"
    assert receipt["outcome"] == "pending" and receipt["key_id"] == env.window_key_id
    assert len(env.main_messages) == 1 and env.main_messages[0].startswith(WINDOW_DOMAIN)
    assert len(env.window_messages) == 1
    assert env.window_messages[0].startswith(hr.BATCH_RELEASE_DOMAIN)

    row = store.owner_release(owner, ids[0])
    assert row is not None and hr.is_batch_release(row)
    assert row["key_id"] == env.window_key_id
    assert hr.verify_row(row, env.anchor_spki) is True
    grant = env.grant_for(row["batch_window_cert"])
    assert float(grant.issued_at) <= float(row["decided_at"]) <= float(grant.not_after)
    decision = store.work_scope_decision(owner, ids[0])
    assert decision is not None and hr.release_matches_decision(row, decision)

    # Connector-side tamper negatives on the single-produced row all fail closed.
    assert hr.verify_row({**row, "key_id": env.anchor_key_id}, env.anchor_spki) is False
    out_of_grant = {**row, "decided_at": float(grant.not_after) + 1}
    assert hr.verify_row(out_of_grant, env.anchor_spki) is False
    for edge in (float(grant.issued_at) - 0.5, float(grant.not_after) + 0.5):
        resigned = _resign_member_for_test(env, row, decided_at=edge)
        assert hr.verify_row(resigned, env.anchor_spki) is False
    assert hr.verify_row({**row, "body_sha256": "0" * 64}, env.anchor_spki) is False

    # Subsequent singles inside the fixed 15-minute window: ZERO extra Touch ID.
    env.clock["now"] += 60.0
    second = call("POST", _single_path(ids[1], "discard"), json=_single_body(owner, frozen[ids[1]]))
    assert second.status_code == 200, second.text
    assert second.json()["result"]["state"] == "discarded"
    env.clock["now"] += 120.0
    third = call("POST", _single_path(ids[2], "deliver"), json=_single_body(owner, frozen[ids[2]]))
    assert third.status_code == 200, third.text
    assert len(env.main_messages) == 1  # still ONE main-key Touch ID total
    assert len(env.window_messages) == 3  # one window-key signature per decision
    for mid in ids[:3]:
        settled = store.owner_release(owner, mid)
        assert settled is not None and hr.is_batch_release(settled)
        assert settled["batch_window_cert"] == row["batch_window_cert"]
        assert hr.verify_row(settled, env.anchor_spki) is True

    # A batch inside the same window rides the SAME grant: still ONE Touch ID.
    remaining = [i for i in _listed_items(call, owner) if i["message_id"] in set(ids[3:])]
    batch_resp = call(
        "POST", BATCH_PATH, json=_batch_body(owner, _frozen_items(remaining, store, owner))
    )
    assert batch_resp.status_code == 200, batch_resp.text
    assert len(env.main_messages) == 1
    assert len(env.window_messages) == 4
    assert _count(root, "owner_release_batches") == 4
    after = {i["message_id"]: i for i in _listed_items(call, owner)}
    assert all(after[mid]["actionable"] is False for mid in ids)


def test_single_window_expiry_prompts_once_and_reopens_fresh_window(se_api) -> None:
    root, store, owner, call, env = se_api
    bodies = _seed_holds(root, owner, 4)
    ids = sorted(bodies)
    frozen = _single_frozen(call, store, owner)

    r1 = call("POST", _single_path(ids[0], "discard"), json=_single_body(owner, frozen[ids[0]]))
    assert r1.status_code == 200, r1.text
    assert len(env.main_messages) == 1 and len(env.window_messages) == 1
    row1 = store.owner_release(owner, ids[0])
    assert row1 is not None
    grant1 = env.grant_for(row1["batch_window_cert"])
    assert grant1.not_after - grant1.issued_at == 900

    # Minute 14: same fixed window, zero prompts.
    env.clock["now"] = float(grant1.not_after - 60)
    r2 = call("POST", _single_path(ids[1], "discard"), json=_single_body(owner, frozen[ids[1]]))
    assert r2.status_code == 200, r2.text
    assert len(env.main_messages) == 1

    # Past expiry: the next single prompts ONCE and opens a fresh fixed window.
    env.clock["now"] = float(grant1.not_after + 5)
    r3 = call("POST", _single_path(ids[2], "discard"), json=_single_body(owner, frozen[ids[2]]))
    assert r3.status_code == 200, r3.text
    assert len(env.main_messages) == 2 and len(env.window_messages) == 3
    row3 = store.owner_release(owner, ids[2])
    assert row3 is not None
    grant2 = env.grant_for(row3["batch_window_cert"])
    assert grant2.issued_at > grant1.issued_at and grant2.not_after > grant1.not_after
    assert row3["batch_window_cert"] != row1["batch_window_cert"]
    assert hr.verify_row(row1, env.anchor_spki) is True  # pre-expiry row still verifies
    assert hr.verify_row(row3, env.anchor_spki) is True

    # Warm inside the fresh window: zero prompts, rides grant2.
    env.clock["now"] = float(grant1.not_after + 15)
    r4 = call("POST", _single_path(ids[3], "discard"), json=_single_body(owner, frozen[ids[3]]))
    assert r4.status_code == 200, r4.text
    assert len(env.main_messages) == 2 and len(env.window_messages) == 4
    row4 = store.owner_release(owner, ids[3])
    assert row4 is not None and row4["batch_window_cert"] == row3["batch_window_cert"]


def test_single_release_and_approval_share_one_window_both_directions(se_api) -> None:
    root, store, owner, call, env = se_api
    bodies = _seed_holds(root, owner, 2)
    ids = sorted(bodies)
    frozen = _single_frozen(call, store, owner)

    # Approval warms the shared window first...
    approval = sign_mod.sign_challenge(
        challenge="ab" * 32,
        purpose="approve",
        config_root=root,
        session_id="sess-1",
        request_id="card-1",
    )
    assert approval.window_cert and len(env.main_messages) == 1

    # ...and the single rides it with ZERO Touch ID.
    resp = call("POST", _single_path(ids[0], "deliver"), json=_single_body(owner, frozen[ids[0]]))
    assert resp.status_code == 200, resp.text
    assert len(env.main_messages) == 1
    assert len(env.window_messages) == 2  # approval challenge + single manifest
    row = store.owner_release(owner, ids[0])
    assert row is not None and row["batch_window_cert"] == approval.window_cert
    assert hr.verify_row(row, env.anchor_spki) is True

    # Converse: a fresh window minted by a single warms approvals too.
    env.clock["now"] = float(env.grant_for(approval.window_cert).not_after + 5)
    resp2 = call("POST", _single_path(ids[1], "deliver"), json=_single_body(owner, frozen[ids[1]]))
    assert resp2.status_code == 200, resp2.text
    assert len(env.main_messages) == 2
    assert len(env.window_messages) == 3
    approval2 = sign_mod.sign_challenge(
        challenge="cd" * 32,
        purpose="approve",
        config_root=root,
        session_id="sess-1",
        request_id="card-2",
    )
    assert approval2.window_cert and len(env.main_messages) == 2  # 0 new Touch ID
    assert len(env.window_messages) == 4
    second_row = store.owner_release(owner, ids[1])
    assert second_row is not None and approval2.window_cert == second_row["batch_window_cert"]


def test_single_window_path_preserves_refusal_codes_despite_idempotency(se_api) -> None:
    root, store, owner, call, env = se_api
    bodies = _seed_holds(root, owner, 2)
    ids = sorted(bodies)
    frozen = _single_frozen(call, store, owner)

    # Wrong binding: refused BEFORE any prompt or window mint.
    bad = call(
        "POST",
        _single_path(ids[0], "deliver"),
        json={**_single_body(owner, frozen[ids[0]]), "body_sha256": "0" * 64},
    )
    assert bad.status_code == 409 and bad.json()["detail"]["code"] == "snapshot_stale"
    assert env.main_messages == [] and env.window_messages == []
    assert _count(root, "owner_releases") == 0 and _count(root, "owner_release_batches") == 0

    # Cold single: 1 Touch ID, 1 row.
    first = call("POST", _single_path(ids[0], "deliver"), json=_single_body(owner, frozen[ids[0]]))
    assert first.status_code == 200, first.text
    assert len(env.main_messages) == 1 and len(env.window_messages) == 1

    # Same word again: exact same receipt, ZERO new signatures (idempotent).
    again = call("POST", _single_path(ids[0], "deliver"), json=_single_body(owner, frozen[ids[0]]))
    assert again.status_code == 200 and again.json()["result"] == first.json()["result"]
    assert len(env.main_messages) == 1 and len(env.window_messages) == 1

    # Other word: closed already_decided, still zero new signatures.
    flipped = call(
        "POST", _single_path(ids[0], "discard"), json=_single_body(owner, frozen[ids[0]])
    )
    assert flipped.status_code == 409 and flipped.json()["detail"]["code"] == "already_decided"
    assert len(env.main_messages) == 1 and len(env.window_messages) == 1

    # Closed grammar refusal still answers 422 invalid_request before any signer.
    legacy = call(
        "POST",
        _single_path("bmsg_legacy1", "deliver"),
        json=_single_body(owner, frozen[ids[1]]),
    )
    assert legacy.status_code == 422
    assert legacy.json()["detail"]["code"] == "invalid_request"

    # Disabled hold release refuses hold_release_off with zero signing.
    _setting(root, False)
    off = call("POST", _single_path(ids[1], "deliver"), json=_single_body(owner, frozen[ids[1]]))
    assert off.status_code == 409 and off.json()["detail"]["code"] == "hold_release_off"
    assert len(env.main_messages) == 1 and len(env.window_messages) == 1
    assert _count(root, "owner_releases") == 1


@pytest.mark.parametrize("case", ["window_s_zero", "non_window_host", "old_live_connector"])
def test_single_keeps_legacy_v1_row_when_window_unavailable_or_old_connector(
    se_api, monkeypatch, case: str
) -> None:
    root, store, owner, call, env = se_api
    bodies = _seed_holds(root, owner, 2)
    ids = sorted(bodies)
    frozen = _single_frozen(call, store, owner)
    if case == "window_s_zero":
        env.set_presence_window_s(0)
    elif case == "non_window_host":
        # Simulates non-darwin / non-SE / file-only: the window probe is None.
        monkeypatch.setattr(
            sign_mod, "_window_se_anchor", lambda *, config_root, backend_name: None
        )
    else:
        rec_path = rr.record_path(root)
        rec_path.parent.mkdir(parents=True, exist_ok=True)
        rec_path.write_text(
            json.dumps(
                {"pid": 4242, "started_at": 1.0, "singleton": "held", "version": "0.118.25"}
            ),
            encoding="utf-8",
        )
        monkeypatch.setattr(rr, "_receiver_alive", lambda pid, path: True)
        assert hr.batch_writer_ready(root) is False

    resp = call("POST", _single_path(ids[0], "deliver"), json=_single_body(owner, frozen[ids[0]]))
    assert resp.status_code == 200, resp.text
    assert set(resp.json()["result"]) == _SINGLE_RECEIPT_KEYS
    row = store.owner_release(owner, ids[0])
    assert row is not None
    # Unchanged legacy v1 row: plain signature, main anchor key id, no batch proof.
    assert not hr.is_batch_release(row) and "batch_manifest" not in row
    assert row["key_id"] == env.anchor_key_id
    assert hr.verify_row(row, env.anchor_spki) is True
    assert len(env.main_messages) == 1
    assert env.main_messages[0] == hr.payload_for_row(row)
    assert env.main_messages[0].startswith(RELEASE_DOMAIN)
    assert env.window_messages == []
    assert _count(root, "owner_release_batches") == 0


def test_single_window_local_terminal_and_real_connector_consume(se_api) -> None:
    root, store, owner, call, env = se_api
    bodies = _seed_holds(root, owner, 2, start=920)
    ids = sorted(bodies)
    aged, pending = ids
    _age_decision(root, hr.DELIVER_WINDOW_S + 120, message_id=aged)
    listed = {i["message_id"]: i for i in _listed_items(call, owner)}
    assert listed[aged]["can_discard"] is True and listed[aged]["can_deliver"] is False
    receipt_frozen = _frozen_items([listed[aged]], store, owner, receipt_ids={aged})[0]

    local = call("POST", _single_path(aged, "discard"), json=_single_body(owner, receipt_frozen))
    assert local.status_code == 200, local.text
    assert local.json()["result"]["state"] == "discarded"
    assert local.json()["result"]["outcome"] == OWNER_RELEASE_LOCAL_TERMINAL
    audit = store.owner_release_local_terminal(owner, aged)
    assert audit is not None and audit["outcome"] == OWNER_RELEASE_LOCAL_TERMINAL
    assert audit["reason"] == "hub_unconfirmed_after_deliver_window"
    assert _count(root, "owner_release_local_terminals") == 1
    with closing(sqlite3.connect(state_db_path(root))) as conn, conn:
        parked = conn.execute(
            "SELECT COALESCE(parked, 0) FROM screening_holds WHERE message_id = ?", (aged,)
        ).fetchone()[0]
    assert parked == 1

    # A second single (body-bound Discard) in the same window: 0 extra Touch ID;
    # the real connector spine consumes its window-delegated batch-v1 proof.
    pending_frozen = _frozen_items([listed[pending]], store, owner)[0]
    second = call(
        "POST", _single_path(pending, "discard"), json=_single_body(owner, pending_frozen)
    )
    assert second.status_code == 200, second.text
    assert len(env.main_messages) == 1 and len(env.window_messages) == 2
    for mid in (aged, pending):
        row = store.owner_release(owner, mid)
        assert row is not None and hr.is_batch_release(row)
        assert hr.verify_row(row, env.anchor_spki) is True
        decision = store.work_scope_decision(owner, mid)
        assert decision is not None and hr.release_matches_decision(row, decision)
    consumed = _screen(root, owner, Runner(NEW_WORK), item=_item_for(pending))
    assert consumed.receipt is not None
    assert consumed.receipt.template_sha256 == hr.OWNER_RELEASE_SHA256
    assert consumed.receipt.verdict == "reject"
