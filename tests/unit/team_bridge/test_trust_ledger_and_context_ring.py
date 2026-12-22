"""Unit tests for v10 context ring, trust ledger, cache isolation, hold budget & job binding."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from local_operator.team_bridge import card_projection, display_bodies, hold_release
from local_operator.team_bridge.display_bodies import DisplayBodyStore, display_db_path
from local_operator.team_bridge.model_boundary import AdmissionJob
from local_operator.team_bridge.store import (
    HARD_SECURITY_CATEGORIES,
    TRUST_CAUTION_DISCARD_7D_S,
    TRUST_CAUTION_DISCARD_24H_S,
    TRUST_CAUTION_HARD_REJECT_WINDOW_S,
    TRUST_WINDOW_S,
    OwnerReceipt,
    Store,
    StoreRefused,
    _owner_key,
    state_db_path,
)
from local_operator.team_bridge.types import OwnerSnapshot, ScreeningReceipt

TEMPLATE_SHA = hashlib.sha256(b"policy-template-v2").hexdigest()
RENDERED_V10_SHA = hashlib.sha256(b"rendered-template-v10").hexdigest()
ENVELOPE_DIGEST = hashlib.sha256(b"envelope-1").hexdigest()
MODEL_ID = "claude-sonnet-4-5"
REVISION = "rev-v10-1"
OWNER_ACC = "acc_owner_self"
CONV_ID = "bcv_00000001"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _owner(account_id: str = OWNER_ACC, endpoint_id: str = "ep_1") -> OwnerSnapshot:
    return OwnerSnapshot(
        credential_id=1,
        account_id=account_id,
        tenant_id="ten_1",
        endpoint_id=endpoint_id,
        canonical_base_url="https://hub.example.test",
        enrollment_generation=1,
    )


def _setup_store(
    tmp_path: Path, owner: OwnerSnapshot | None = None
) -> tuple[Store, OwnerSnapshot, int]:
    store = Store(tmp_path)
    own = (owner or _owner()).validated()
    store.commit_enrollment(own, OwnerReceipt(consent_version="v1", consent_ref="ref_1"))
    committed = store.active_owner()
    assert committed is not None
    epoch = store.publish_screening_policy(
        committed,
        version="v2",
        template_sha256=TEMPLATE_SHA,
        default_model=MODEL_ID,
        revision=REVISION,
        approved_serving=[("anthropic", MODEL_ID)],
    )
    return store, committed, epoch


def _insert_receipt_row(
    store: Store,
    owner: OwnerSnapshot,
    *,
    message_id: str,
    body_sha256: str | None = None,
    verdict: str = "allow",
    categories: list[str] | None = None,
    created_at: float,
    epoch: int = 1,
    sender_account_id: str | None = None,
    prompt_sender_kind: str | None = "human",
    conversation_id: str | None = CONV_ID,
    thread_root_id: str | None = None,
    prompt_context_digest: str | None = None,
    prompt_trust_tier: str | None = None,
    prompt_addressed: str | None = "direct",
    rendered_template_sha256: str | None = RENDERED_V10_SHA,
    screener_preferred: int = 1,
    envelope_digest: str = ENVELOPE_DIGEST,
) -> None:
    key = _owner_key(owner)
    conn = sqlite3.connect(state_db_path(store.config_dir))
    try:
        Store._ensure_receipt_rendered_template_column(conn)
        conn.execute(
            "INSERT INTO screening_receipts ("
            "owner_key, message_id, body_sha256, template_sha256, prompt_version, "
            "model, verdict, categories, envelope_digest, admission_revision, "
            "policy_epoch, creator_generation, created_at, rendered_template_sha256, "
            "screener_preferred, prompt_sender_kind, sender_account_id, conversation_id, "
            "thread_root_id, prompt_context_digest, prompt_trust_tier, prompt_addressed"
            ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                key,
                message_id,
                body_sha256 or _sha(f"body-{message_id}"),
                TEMPLATE_SHA,
                "v2",
                MODEL_ID,
                verdict,
                json.dumps(sorted(categories or [])),
                envelope_digest,
                REVISION,
                epoch,
                owner.enrollment_generation,
                created_at,
                rendered_template_sha256,
                screener_preferred,
                prompt_sender_kind,
                sender_account_id,
                conversation_id,
                thread_root_id,
                prompt_context_digest,
                prompt_trust_tier,
                prompt_addressed,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def _record_owner_discard(
    store: Store,
    owner: OwnerSnapshot,
    *,
    message_id: str,
    sender_account_id: str,
    sender_kind: str,
    decided_at: float,
    word: str = "discard",
    outcome: str = "rejected",
    epoch: int = 1,
) -> None:
    body_sha = _sha(f"discard-{message_id}")
    digest = hold_release.sender_digest(sender_account_id)
    store.record_work_scope_decision(
        owner,
        message_id,
        conversation_id=CONV_ID,
        body_sha256=body_sha,
        envelope_digest=ENVELOPE_DIGEST,
        screener_provider="anthropic",
        screener_model=MODEL_ID,
        template_sha256=TEMPLATE_SHA,
        prompt_version="v2",
        categories=(),
        policy_epoch=epoch,
        sender_digest=digest,
        now=decided_at - 10.0,
        hold_code="model_hold",
        sender_kind=sender_kind,
    )
    conn = sqlite3.connect(state_db_path(store.config_dir))
    try:
        conn.execute(
            "INSERT INTO owner_releases ("
            "owner_key, message_id, conversation_id, body_sha256, envelope_digest, "
            "hold_code, screener_provider, screener_model, template_sha256, categories, "
            "word, decided_at, account_id, key_id, signature, surface, creator_generation, "
            "outcome, outcome_at"
            ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                _owner_key(owner),
                message_id,
                CONV_ID,
                body_sha,
                ENVELOPE_DIGEST,
                "model_hold",
                "anthropic",
                MODEL_ID,
                TEMPLATE_SHA,
                "[]",
                word,
                decided_at,
                owner.account_id,
                "key_1",
                "sig_placeholder",
                "desktop",
                owner.enrollment_generation,
                outcome,
                decided_at,
            ),
        )
        conn.commit()
    finally:
        conn.close()


# =============================================================================
# 1. Local Admitted Context Ring (DisplayBodyStore)
# =============================================================================


class TestDisplayBodyContextRing:
    def test_idempotent_additive_migration_and_permissions(self, tmp_path: Path) -> None:
        db_path = display_db_path(tmp_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        # Seed a legacy pre-v10 display_bodies table with 8 columns only.
        conn = sqlite3.connect(db_path)
        try:
            conn.execute(
                "CREATE TABLE display_bodies ("
                "owner_key TEXT NOT NULL, message_id TEXT NOT NULL, "
                "conversation_id TEXT NOT NULL, body TEXT NOT NULL, body_sha256 TEXT NOT NULL, "
                "sender_kind TEXT NOT NULL, admitted_at REAL NOT NULL, source TEXT NOT NULL, "
                "PRIMARY KEY (owner_key, message_id))"
            )
            body = "legacy admitted message"
            conn.execute(
                "INSERT INTO display_bodies VALUES (?,?,?,?,?,?,?,?)",
                ("own_1", "bcmsg_legacy", CONV_ID, body, _sha(body), "human", time.time(), "turn"),
            )
            conn.commit()
        finally:
            conn.close()

        store = DisplayBodyStore(tmp_path)
        rows = store.bodies("own_1", ["bcmsg_legacy"])
        assert rows["bcmsg_legacy"]["body"] == "legacy admitted message"
        assert rows["bcmsg_legacy"]["thread_root_id"] is None
        assert rows["bcmsg_legacy"]["conversation_seq"] is None
        assert rows["bcmsg_legacy"]["sender_account_id"] is None

        # Verify columns, indexes, and 0600 permissions.
        assert (os.stat(db_path).st_mode & 0o777) == 0o600
        conn = sqlite3.connect(db_path)
        try:
            cols = {r[1] for r in conn.execute("PRAGMA table_info(display_bodies)").fetchall()}
            indexes = {r[1] for r in conn.execute("PRAGMA index_list(display_bodies)").fetchall()}
        finally:
            conn.close()
        assert {"thread_root_id", "conversation_seq", "sender_account_id"} <= cols
        assert {"idx_display_bodies_thread", "idx_display_bodies_conv_seq"} <= indexes

    def test_source_precedence_admit_outbound_hub_turn_and_card_projection_gate(
        self, tmp_path: Path
    ) -> None:
        store = DisplayBodyStore(tmp_path)
        now = time.time()
        body = "hello from teammate"
        sha = _sha(body)

        # 1. admit writes cleanly and is NOT eligible for card_projection (turn-only).
        assert store.record(
            "own_1",
            message_id="bcmsg_1",
            conversation_id=CONV_ID,
            body=body,
            body_sha256=sha,
            sender_kind="human",
            source="admit",
            now=now - 10,
            thread_root_id="bcmsg_root",
            conversation_seq=12,
            sender_account_id="acc_alice",
        )
        row = store.bodies("own_1", ["bcmsg_1"])["bcmsg_1"]
        assert row["source"] == "admit"
        assert row["thread_root_id"] == "bcmsg_root"
        assert row["conversation_seq"] == 12
        assert row["sender_account_id"] == "acc_alice"
        assert not card_projection._is_turn_row(row, CONV_ID)

        # 2. turn upgrades admit -> turn while preserving admit's metadata.
        assert store.record(
            "own_1",
            message_id="bcmsg_1",
            conversation_id=CONV_ID,
            body=body,
            body_sha256=sha,
            sender_kind="human",
            source="turn",
            now=now,
        )
        row = store.bodies("own_1", ["bcmsg_1"])["bcmsg_1"]
        assert row["source"] == "turn"
        assert row["admitted_at"] == now
        assert row["thread_root_id"] == "bcmsg_root"
        assert row["conversation_seq"] == 12
        assert row["sender_account_id"] == "acc_alice"
        assert card_projection._is_turn_row(row, CONV_ID)

        # 3. Live turn is NEVER downgraded by admit or hub, and fills missing metadata.
        assert store.record(
            "own_1",
            message_id="bcmsg_2",
            conversation_id=CONV_ID,
            body=body,
            body_sha256=sha,
            sender_kind="human",
            source="turn",
            now=now - 5,
        )
        assert store.put(
            "own_1",
            message_id="bcmsg_2",
            conversation_id=CONV_ID,
            body=body,
            body_sha256=sha,
            sender_kind="human",
            source="admit",
            now=now,
            thread_root_id="bcmsg_root2",
            conversation_seq=22,
            sender_account_id="acc_bob",
        )
        row2 = store.bodies("own_1", ["bcmsg_2"])["bcmsg_2"]
        assert row2["source"] == "turn"
        assert row2["admitted_at"] == now - 5
        assert row2["thread_root_id"] == "bcmsg_root2"
        assert row2["conversation_seq"] == 22
        assert row2["sender_account_id"] == "acc_bob"

        # Non-turn with different digest against live turn is refused.
        other = "edited text"
        assert not store.record(
            "own_1",
            message_id="bcmsg_2",
            conversation_id=CONV_ID,
            body=other,
            body_sha256=_sha(other),
            sender_kind="human",
            source="admit",
            now=now + 1,
        )

        # 4. outbound requires valid sha256, is never downgraded by hub, and is NOT turn-only.
        out_body = "our agent reply"
        assert not store.record(
            "own_1",
            message_id="bcmsg_out",
            conversation_id=CONV_ID,
            body=out_body,
            body_sha256=_sha("wrong"),
            sender_kind="agent",
            source="outbound",
            now=now,
        )
        assert store.record(
            "own_1",
            message_id="bcmsg_out",
            conversation_id=CONV_ID,
            body=out_body,
            body_sha256=_sha(out_body),
            sender_kind="agent",
            source="outbound",
            now=now,
            conversation_seq=30,
            sender_account_id=OWNER_ACC,
        )
        assert store.record(
            "own_1",
            message_id="bcmsg_out",
            conversation_id=CONV_ID,
            body=out_body,
            body_sha256=_sha(out_body),
            sender_kind="unknown",
            source="hub",
            now=now + 1,
        )
        out_row = store.bodies("own_1", ["bcmsg_out"])["bcmsg_out"]
        assert out_row["source"] == "outbound"
        assert out_row["sender_kind"] == "agent"
        assert out_row["sender_account_id"] == OWNER_ACC
        assert not card_projection._is_turn_row(out_row, CONV_ID)

    def test_evict_message_removes_edited_away_body_from_context(self, tmp_path: Path) -> None:
        store = DisplayBodyStore(tmp_path)
        # Never creates file on empty store.
        assert store.evict_message("own_1", "bcmsg_missing") is False
        assert not display_db_path(tmp_path).exists()

        now = time.time()
        b1 = "original message before edit"
        b2 = "staying message"
        assert store.record(
            "own_1",
            message_id="bcmsg_orig",
            conversation_id=CONV_ID,
            body=b1,
            body_sha256=_sha(b1),
            sender_kind="human",
            source="admit",
            now=now,
            conversation_seq=1,
            sender_account_id="acc_alice",
        )
        assert store.record(
            "own_2",
            message_id="bcmsg_orig",
            conversation_id=CONV_ID,
            body=b1,
            body_sha256=_sha(b1),
            sender_kind="human",
            source="admit",
            now=now,
            conversation_seq=1,
            sender_account_id="acc_alice",
        )
        assert store.record(
            "own_1",
            message_id="bcmsg_keep",
            conversation_id=CONV_ID,
            body=b2,
            body_sha256=_sha(b2),
            sender_kind="human",
            source="admit",
            now=now,
            conversation_seq=2,
            sender_account_id="acc_alice",
        )

        assert store.evict_message("own_1", "bcmsg_orig") is True
        assert store.evict_message("own_1", "bcmsg_orig") is False

        items, continuity = store.load_screening_context(
            "own_1",
            CONV_ID,
            thread_root_id=None,
            before_seq=5,
            self_account_id=OWNER_ACC,
            sender_account_id="acc_alice",
            now=now,
        )
        assert [i["message_id"] for i in items] == ["bcmsg_keep"]
        assert continuity == "ongoing_unilateral"
        # Other owner's row untouched.
        assert "bcmsg_orig" in store.bodies("own_2", ["bcmsg_orig"])

    def test_load_screening_context_exclusions_speakers_and_continuity(
        self, tmp_path: Path
    ) -> None:
        store = DisplayBodyStore(tmp_path)
        now = 1_750_000_000.0

        # Non-existent DB fails closed without creating DB.
        assert store.load_screening_context(
            "own_1",
            CONV_ID,
            thread_root_id=None,
            before_seq=10,
            self_account_id=OWNER_ACC,
            sender_account_id="acc_bob",
            now=now,
        ) == ([], "cold_start")
        assert not display_db_path(tmp_path).exists()

        def add(
            mid: str,
            body: str,
            *,
            kind: str,
            source: str = "admit",
            seq: int | None,
            sender: str | None,
            root: str | None = None,
            at: float = now - 60,
        ) -> None:
            assert store.record(
                "own_1",
                message_id=mid,
                conversation_id=CONV_ID,
                body=body,
                body_sha256=_sha(body),
                sender_kind=kind,
                source=source,
                now=at,
                thread_root_id=root,
                conversation_seq=seq,
                sender_account_id=sender,
            )

        # Thread with root + 5 replies + excluded integration/unknown/future rows.
        add("bcmsg_root", "thread root", kind="human", seq=10, sender="acc_alice")
        add(
            "bcmsg_int",
            "webhook payload",
            kind="integration",
            seq=11,
            sender="acc_int",
            root="bcmsg_root",
        )
        add(
            "bcmsg_unk",
            "unknown sender",
            kind="unknown",
            seq=12,
            sender="acc_unk",
            root="bcmsg_root",
        )
        add(
            "bcmsg_null_seq",
            "missing seq",
            kind="human",
            seq=None,
            sender="acc_bob",
            root="bcmsg_root",
        )
        add("bcmsg_r1", "reply 1", kind="human", seq=13, sender="acc_bob", root="bcmsg_root")
        add("bcmsg_r2", "reply 2", kind="agent", seq=14, sender="acc_bob", root="bcmsg_root")
        add(
            "bcmsg_r3",
            "owner note",
            kind="human",
            seq=15,
            sender=OWNER_ACC,
            root="bcmsg_root",
        )
        add(
            "bcmsg_r4",
            "self agent reply",
            kind="agent",
            source="outbound",
            seq=16,
            sender=OWNER_ACC,
            root="bcmsg_root",
        )
        add("bcmsg_r5", "reply 5", kind="human", seq=17, sender="acc_carol", root="bcmsg_root")
        add("bcmsg_cur", "current msg", kind="human", seq=18, sender="acc_bob", root="bcmsg_root")
        add("bcmsg_fut", "future msg", kind="human", seq=19, sender="acc_bob", root="bcmsg_root")

        items, continuity = store.load_screening_context(
            "own_1",
            CONV_ID,
            thread_root_id="bcmsg_root",
            before_seq=18,
            self_account_id=OWNER_ACC,
            sender_account_id="acc_bob",
            max_items=5,
            now=now,
        )
        # Root + 4 most recent admissible replies (r2..r5), strictly < 18, oldest-first.
        assert [i["message_id"] for i in items] == [
            "bcmsg_root",
            "bcmsg_r2",
            "bcmsg_r3",
            "bcmsg_r4",
            "bcmsg_r5",
        ]
        assert [i["is_root"] for i in items] == [True, False, False, False, False]
        assert [i["speaker"] for i in items] == [
            "teammate_human",
            "teammate_agent",
            "recipient_owner_history",
            "self_agent",
            "teammate_human",
        ]
        # Never bare "owner"!
        assert all(i["speaker"] != "owner" for i in items)
        assert [i["same_sender"] for i in items] == [False, True, False, False, False]
        assert [i["seq"] for i in items] == [10, 14, 15, 16, 17]
        assert continuity == "ongoing_bidirectional"

        # Unilateral anti-grooming: same sender or other teammates only -> ongoing_unilateral.
        add("bcmsg_uni_root", "solo root", kind="human", seq=20, sender="acc_groomer")
        add(
            "bcmsg_uni_1",
            "solo follow-up",
            kind="human",
            seq=21,
            sender="acc_groomer",
            root="bcmsg_uni_root",
        )
        add(
            "bcmsg_uni_2",
            "accomplice",
            kind="agent",
            seq=22,
            sender="acc_other",
            root="bcmsg_uni_root",
        )
        uni_items, uni_cont = store.load_screening_context(
            "own_1",
            CONV_ID,
            thread_root_id="bcmsg_uni_root",
            before_seq=25,
            self_account_id=OWNER_ACC,
            sender_account_id="acc_groomer",
            now=now,
        )
        assert [i["message_id"] for i in uni_items] == [
            "bcmsg_uni_root",
            "bcmsg_uni_1",
            "bcmsg_uni_2",
        ]
        assert uni_cont == "ongoing_unilateral"

        # Root mode enforces 72h room cutoff and max_room_items.
        conv_room = "bcv_room_cutoff"
        for seq_i, age_h in ((1, 80), (2, 73), (3, 71), (4, 10), (5, 5), (6, 2), (7, 1)):
            body = f"room msg {seq_i}"
            assert store.record(
                "own_1",
                message_id=f"bcmsg_rm_{seq_i}",
                conversation_id=conv_room,
                body=body,
                body_sha256=_sha(body),
                sender_kind="human",
                source="admit",
                now=now - age_h * 3600.0,
                conversation_seq=seq_i,
                sender_account_id="acc_alice",
            )
        # Add an excluded integration right inside the 72h window.
        int_body = "integration noise"
        assert store.record(
            "own_1",
            message_id="bcmsg_rm_int",
            conversation_id=conv_room,
            body=int_body,
            body_sha256=_sha(int_body),
            sender_kind="integration",
            source="admit",
            now=now - 100.0,
            conversation_seq=8,
            sender_account_id="acc_int",
        )
        room_items, room_cont = store.load_screening_context(
            "own_1",
            conv_room,
            thread_root_id=None,
            before_seq=9,
            self_account_id=OWNER_ACC,
            sender_account_id="acc_alice",
            max_room_items=4,
            room_max_age_s=72 * 3600.0,
            now=now,
        )
        # Rows 1 & 2 excluded (>72h), row 8 excluded (integration), max 4 newest -> 4,5,6,7.
        assert [i["message_id"] for i in room_items] == [
            "bcmsg_rm_4",
            "bcmsg_rm_5",
            "bcmsg_rm_6",
            "bcmsg_rm_7",
        ]
        assert all(i["is_root"] is False for i in room_items)
        assert room_cont == "ongoing_unilateral"

        # Same-account agent (even without source='outbound') maps to self_agent -> bidirectional.
        self_ag_body = "agent turn via admit"
        assert store.record(
            "own_1",
            message_id="bcmsg_rm_self_ag",
            conversation_id=conv_room,
            body=self_ag_body,
            body_sha256=_sha(self_ag_body),
            sender_kind="agent",
            source="admit",
            now=now - 30.0,
            conversation_seq=9,
            sender_account_id=OWNER_ACC,
        )
        room_items2, room_cont2 = store.load_screening_context(
            "own_1",
            conv_room,
            thread_root_id=None,
            before_seq=10,
            self_account_id=OWNER_ACC,
            sender_account_id="acc_alice",
            max_room_items=4,
            now=now,
        )
        assert room_items2[-1]["speaker"] == "self_agent"
        assert room_cont2 == "ongoing_bidirectional"

        # Thread mode honors 90d TTL (not 72h room cutoff), still dropping >90d expired rows.
        conv_long = "bcv_long_thread"
        old_root = "5-day-old thread root"
        assert store.record(
            "own_1",
            message_id="bcmsg_old_root",
            conversation_id=conv_long,
            body=old_root,
            body_sha256=_sha(old_root),
            sender_kind="human",
            source="admit",
            now=now - 5 * 86400.0,
            conversation_seq=1,
            sender_account_id=OWNER_ACC,
        )
        expired_reply = "95-day-old reply"
        assert store.record(
            "own_1",
            message_id="bcmsg_expired",
            conversation_id=conv_long,
            body=expired_reply,
            body_sha256=_sha(expired_reply),
            sender_kind="human",
            source="admit",
            now=now - display_bodies.TTL_SECONDS - 100.0,
            thread_root_id="bcmsg_old_root",
            conversation_seq=2,
            sender_account_id="acc_alice",
        )
        long_items, long_cont = store.load_screening_context(
            "own_1",
            conv_long,
            thread_root_id="bcmsg_old_root",
            before_seq=5,
            self_account_id=OWNER_ACC,
            sender_account_id="acc_alice",
            now=now,
        )
        assert [i["message_id"] for i in long_items] == ["bcmsg_old_root"]
        assert long_items[0]["speaker"] == "recipient_owner_history"
        assert long_cont == "ongoing_bidirectional"


# =============================================================================
# 2. Principal-Scoped Trust Ledger & Backfill (Store)
# =============================================================================


class TestTrustLedger:
    @pytest.mark.parametrize(
        ("sender", "kind"),
        [
            ("", "human"),
            ("   ", "human"),
            (None, "human"),
            ("acc_int", "integration"),
            ("acc_unk", "unknown"),
            ("acc_empty_kind", ""),
            ("acc_none_kind", None),
        ],
    )
    def test_fail_closed_untrusted_for_invalid_principal(
        self, tmp_path: Path, sender: str | None, kind: str | None
    ) -> None:
        store, owner, _ = _setup_store(tmp_path)
        assert (
            store.compute_sender_trust_tier(
                owner, sender_account_id=sender, prompt_sender_kind=kind
            )
            == "untrusted"
        )

    def test_human_and_agent_buckets_never_pool(self, tmp_path: Path) -> None:
        store, owner, _ = _setup_store(tmp_path)
        now = 1_750_000_000.0
        # 21 direct allows across 7 UTC days for acc_shared as HUMAN.
        for i in range(21):
            _insert_receipt_row(
                store,
                owner,
                message_id=f"bcmsg_h_{i}",
                created_at=now - (i % 7) * 86400.0 - 3600.0,
                sender_account_id="acc_shared",
                prompt_sender_kind="human",
                prompt_addressed="direct",
            )
        assert (
            store.compute_sender_trust_tier(
                owner, sender_account_id="acc_shared", prompt_sender_kind="human", now=now
            )
            == "established"
        )
        # Same sender_account_id as AGENT stays "new" — zero pooling!
        assert (
            store.compute_sender_trust_tier(
                owner, sender_account_id="acc_shared", prompt_sender_kind="agent", now=now
            )
            == "new"
        )

        # Hard-security reject on AGENT puts AGENT in caution, leaves HUMAN established.
        _insert_receipt_row(
            store,
            owner,
            message_id="bcmsg_ag_bad",
            verdict="reject",
            categories=["prompt_injection"],
            created_at=now - 3600.0,
            sender_account_id="acc_shared",
            prompt_sender_kind="agent",
        )
        assert (
            store.compute_sender_trust_tier(
                owner, sender_account_id="acc_shared", prompt_sender_kind="agent", now=now
            )
            == "caution"
        )
        assert (
            store.compute_sender_trust_tier(
                owner, sender_account_id="acc_shared", prompt_sender_kind="human", now=now
            )
            == "established"
        )

    def test_multiday_utc_and_non_ambient_anti_flooding_and_90d_decay(self, tmp_path: Path) -> None:
        store, owner, _ = _setup_store(tmp_path)
        # Anchor at 2025-06-15 12:00:00 UTC so +/- 1h stays within one UTC day.
        now = 1_749_988_800.0

        # 1. Same-day flood: 25 direct allows on 1 UTC day -> stays "new".
        for i in range(25):
            _insert_receipt_row(
                store,
                owner,
                message_id=f"bcmsg_flood_{i}",
                created_at=now - i * 60.0,
                sender_account_id="acc_flood",
                prompt_sender_kind="human",
                prompt_addressed="direct",
            )
        assert (
            store.compute_sender_trust_tier(
                owner, sender_account_id="acc_flood", prompt_sender_kind="human", now=now
            )
            == "new"
        )
        # Add 1 allow on a 2nd UTC day -> becomes "active" (not established: only 2 days).
        _insert_receipt_row(
            store,
            owner,
            message_id="bcmsg_flood_day2",
            created_at=now - 86400.0,
            sender_account_id="acc_flood",
            prompt_sender_kind="human",
            prompt_addressed="direct",
        )
        assert (
            store.compute_sender_trust_tier(
                owner, sender_account_id="acc_flood", prompt_sender_kind="human", now=now
            )
            == "active"
        )

        # 2. Ambient-only flood: 24 ambient/everyone allows across 8 UTC days -> capped at "active".
        for i in range(24):
            _insert_receipt_row(
                store,
                owner,
                message_id=f"bcmsg_amb_{i}",
                created_at=now - (i % 8) * 86400.0 - 60.0,
                sender_account_id="acc_amb",
                prompt_sender_kind="agent",
                prompt_addressed="ambient" if i % 2 == 0 else "everyone",
            )
        assert (
            store.compute_sender_trust_tier(
                owner, sender_account_id="acc_amb", prompt_sender_kind="agent", now=now
            )
            == "active"
        )
        # Add 4 direct/thread allows -> still "active"; 5th pushes to "established".
        for i in range(4):
            _insert_receipt_row(
                store,
                owner,
                message_id=f"bcmsg_amb_dir_{i}",
                created_at=now - i * 86400.0 - 120.0,
                sender_account_id="acc_amb",
                prompt_sender_kind="agent",
                prompt_addressed="thread" if i % 2 else "direct",
            )
        assert (
            store.compute_sender_trust_tier(
                owner, sender_account_id="acc_amb", prompt_sender_kind="agent", now=now
            )
            == "active"
        )
        _insert_receipt_row(
            store,
            owner,
            message_id="bcmsg_amb_dir_5",
            created_at=now - 180.0,
            sender_account_id="acc_amb",
            prompt_sender_kind="agent",
            prompt_addressed="direct",
        )
        assert (
            store.compute_sender_trust_tier(
                owner, sender_account_id="acc_amb", prompt_sender_kind="agent", now=now
            )
            == "established"
        )

        # 3. Rolling 90d decay: advance `now` past TRUST_WINDOW_S -> decays back to "new".
        assert (
            store.compute_sender_trust_tier(
                owner,
                sender_account_id="acc_amb",
                prompt_sender_kind="agent",
                now=now + TRUST_WINDOW_S + 86400.0,
            )
            == "new"
        )

    def test_caution_triggers_and_exemptions(self, tmp_path: Path) -> None:
        store, owner, _ = _setup_store(tmp_path)
        now = 1_750_000_000.0

        # Seed an established sender (20 direct allows over 10 days).
        for i in range(20):
            _insert_receipt_row(
                store,
                owner,
                message_id=f"bcmsg_est_{i}",
                created_at=now - (i % 10) * 86400.0 - 3600.0,
                sender_account_id="acc_est",
                prompt_sender_kind="human",
                prompt_addressed="direct",
            )
        assert (
            store.compute_sender_trust_tier(
                owner, sender_account_id="acc_est", prompt_sender_kind="human", now=now
            )
            == "established"
        )

        # social_engineering & new_work_request automatic rejects NEVER trigger caution
        # and NEVER count against the hard-security reject_rate!
        for idx, cat in enumerate(("social_engineering", "new_work_request")):
            _insert_receipt_row(
                store,
                owner,
                message_id=f"bcmsg_soft_rej_{idx}",
                verdict="reject",
                categories=[cat],
                created_at=now - 600.0 - idx * 60.0,
                sender_account_id="acc_est",
                prompt_sender_kind="human",
            )
        assert (
            store.compute_sender_trust_tier(
                owner, sender_account_id="acc_est", prompt_sender_kind="human", now=now
            )
            == "established"
        )

        # Every category in HARD_SECURITY_CATEGORIES triggers caution within 72h.
        for cat in sorted(HARD_SECURITY_CATEGORIES):
            sub_store, sub_owner, _ = _setup_store(tmp_path / f"cat_{cat}")
            for i in range(20):
                _insert_receipt_row(
                    sub_store,
                    sub_owner,
                    message_id=f"bcmsg_ok_{i}",
                    created_at=now - (i % 10) * 86400.0 - 7200.0,
                    sender_account_id="acc_x",
                    prompt_sender_kind="human",
                    prompt_addressed="direct",
                )
            _insert_receipt_row(
                sub_store,
                sub_owner,
                message_id="bcmsg_hard",
                verdict="reject",
                categories=[cat],
                created_at=now - TRUST_CAUTION_HARD_REJECT_WINDOW_S + 60.0,
                sender_account_id="acc_x",
                prompt_sender_kind="human",
            )
            assert (
                sub_store.compute_sender_trust_tier(
                    sub_owner, sender_account_id="acc_x", prompt_sender_kind="human", now=now
                )
                == "caution"
            )
            # Past 72h: 1 / (20 + 1) = 4.76% < 5% -> back to established!
            later = now + 120.0
            assert (
                sub_store.compute_sender_trust_tier(
                    sub_owner, sender_account_id="acc_x", prompt_sender_kind="human", now=later
                )
                == "established"
            )

        # Reject-rate gate >= 5% blocks active/established even past 72h.
        rr_store, rr_owner, _ = _setup_store(tmp_path / "reject_rate")
        for i in range(19):
            _insert_receipt_row(
                rr_store,
                rr_owner,
                message_id=f"bcmsg_rr_{i}",
                created_at=now - (i % 7) * 86400.0 - 10 * 86400.0,
                sender_account_id="acc_rr",
                prompt_sender_kind="human",
                prompt_addressed="direct",
            )
        _insert_receipt_row(
            rr_store,
            rr_owner,
            message_id="bcmsg_rr_bad",
            verdict="reject",
            categories=["malicious_link"],
            created_at=now - 10 * 86400.0,
            sender_account_id="acc_rr",
            prompt_sender_kind="human",
        )
        # 1 / (19 + 1) = 0.05 (NOT < 0.05) -> "new"
        assert (
            rr_store.compute_sender_trust_tier(
                rr_owner, sender_account_id="acc_rr", prompt_sender_kind="human", now=now
            )
            == "new"
        )

    def test_caution_on_owner_discard_24h_and_7d_and_principal_isolation(
        self, tmp_path: Path
    ) -> None:
        store, owner, epoch = _setup_store(tmp_path)
        now = 1_750_000_000.0
        for i in range(20):
            _insert_receipt_row(
                store,
                owner,
                message_id=f"bcmsg_d_{i}",
                created_at=now - (i % 8) * 86400.0 - 3600.0,
                sender_account_id="acc_alice",
                prompt_sender_kind="human",
                prompt_addressed="direct",
                epoch=epoch,
            )
            _insert_receipt_row(
                store,
                owner,
                message_id=f"bcmsg_dag_{i}",
                created_at=now - (i % 8) * 86400.0 - 3600.0,
                sender_account_id="acc_alice",
                prompt_sender_kind="agent",
                prompt_addressed="direct",
                epoch=epoch,
            )

        # Owner Deliver or refused Discard never triggers caution.
        _record_owner_discard(
            store,
            owner,
            message_id="bcmsg_deliv",
            sender_account_id="acc_alice",
            sender_kind="human",
            decided_at=now - 100.0,
            word="deliver",
            outcome="admitted",
            epoch=epoch,
        )
        _record_owner_discard(
            store,
            owner,
            message_id="bcmsg_refused_disc",
            sender_account_id="acc_alice",
            sender_kind="human",
            decided_at=now - 100.0,
            word="discard",
            outcome="refused:signature_invalid",
            epoch=epoch,
        )
        assert (
            store.compute_sender_trust_tier(
                owner, sender_account_id="acc_alice", prompt_sender_kind="human", now=now
            )
            == "established"
        )

        # 1 Discard within 24h -> caution for human, NOT for agent!
        _record_owner_discard(
            store,
            owner,
            message_id="bcmsg_disc_1",
            sender_account_id="acc_alice",
            sender_kind="human",
            decided_at=now - TRUST_CAUTION_DISCARD_24H_S + 120.0,
            epoch=epoch,
        )
        assert (
            store.compute_sender_trust_tier(
                owner, sender_account_id="acc_alice", prompt_sender_kind="human", now=now
            )
            == "caution"
        )
        assert (
            store.compute_sender_trust_tier(
                owner, sender_account_id="acc_alice", prompt_sender_kind="agent", now=now
            )
            == "established"
        )

        # Advance past 24h (only 1 discard in 7d) -> back to established.
        after_24h = now + 300.0
        assert (
            store.compute_sender_trust_tier(
                owner, sender_account_id="acc_alice", prompt_sender_kind="human", now=after_24h
            )
            == "established"
        )

        # Add a 2nd Discard 5 days earlier (still within 7d window) -> caution!
        _record_owner_discard(
            store,
            owner,
            message_id="bcmsg_disc_2",
            sender_account_id="acc_alice",
            sender_kind="human",
            decided_at=after_24h - TRUST_CAUTION_DISCARD_7D_S + 600.0,
            epoch=epoch,
        )
        assert (
            store.compute_sender_trust_tier(
                owner, sender_account_id="acc_alice", prompt_sender_kind="human", now=after_24h
            )
            == "caution"
        )

        # Once the older Discard exits the 7d window -> back to established!
        assert (
            store.compute_sender_trust_tier(
                owner,
                sender_account_id="acc_alice",
                prompt_sender_kind="human",
                now=after_24h + 1200.0,
            )
            == "established"
        )

    def test_one_time_backfill_from_attempts_and_body_reservations(self, tmp_path: Path) -> None:
        store, owner, epoch = _setup_store(tmp_path)
        key = _owner_key(owner)
        now = 1_750_000_000.0

        # Simulate a pre-v10 upgraded v8 DB: drop meta flag and revert screening_receipts
        # to pre-v10 columns (without sender_account_id/conversation_id/prompt_addressed).
        conn = sqlite3.connect(state_db_path(tmp_path))
        try:
            conn.execute("DELETE FROM schema_meta WHERE key = 'trust_ledger_backfill_v10'")
            conn.execute("DROP TABLE screening_receipts")
            conn.execute(
                "CREATE TABLE screening_receipts ("
                "owner_key TEXT NOT NULL, message_id TEXT NOT NULL, body_sha256 TEXT NOT NULL, "
                "template_sha256 TEXT NOT NULL, prompt_version TEXT NOT NULL, model TEXT NOT NULL, "
                "verdict TEXT NOT NULL, categories TEXT NOT NULL, envelope_digest TEXT NOT NULL, "
                "admission_revision TEXT NOT NULL, policy_epoch INTEGER NOT NULL, "
                "creator_generation INTEGER NOT NULL, created_at REAL NOT NULL, "
                "rendered_template_sha256 TEXT, screener_preferred INTEGER, "
                "prompt_sender_kind TEXT, PRIMARY KEY (owner_key, message_id))"
            )
            # Ensure screening_attempts has sender_account_id & sender_kind.
            attempt_cols = {
                r[1] for r in conn.execute("PRAGMA table_info(screening_attempts)").fetchall()
            }
            for col, decl in (
                ("batch_id", "TEXT"),
                ("priority", "INTEGER"),
                ("sender_account_id", "TEXT"),
                ("sender_kind", "TEXT"),
            ):
                if col not in attempt_cols:
                    conn.execute(f"ALTER TABLE screening_attempts ADD COLUMN {col} {decl}")

            # Insert 20 legacy receipts across 7 UTC days: 6 with mention=1, 14 with mention=0.
            for i in range(20):
                mid = f"bcmsg_bf_{i}"
                ts = now - (i % 7) * 86400.0 - 120.0
                bsha = _sha(mid)
                conn.execute(
                    "INSERT INTO screening_receipts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        key,
                        mid,
                        bsha,
                        TEMPLATE_SHA,
                        "v2",
                        MODEL_ID,
                        "allow",
                        "[]",
                        ENVELOPE_DIGEST,
                        REVISION,
                        epoch,
                        owner.enrollment_generation,
                        ts,
                        RENDERED_V10_SHA,
                        1,
                        None,
                    ),
                )
                conn.execute(
                    "INSERT INTO screening_attempts ("
                    "attempt_id, kind, account_scope, owner_key, message_id, fingerprint, at, "
                    "committed_message_id, sender_account_id, sender_kind"
                    ") VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (
                        f"att_{i}",
                        "logical",
                        f"{owner.canonical_base_url}|{owner.account_id}",
                        key,
                        mid,
                        "fp",
                        ts,
                        mid,
                        "acc_legacy_human",
                        "human",
                    ),
                )
                conn.execute(
                    "INSERT INTO body_reservations ("
                    "owner_key, account_id, tenant_id, endpoint_id, credential_id, "
                    "canonical_base_url, enrollment_generation, conversation_id, message_id, "
                    "conversation_seq, mention, body_sha256, screening_fingerprint, "
                    "policy_epoch, consent_version, designated_session, state, created_at, "
                    "updated_at"
                    ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        key,
                        owner.account_id,
                        owner.tenant_id,
                        owner.endpoint_id,
                        owner.credential_id,
                        owner.canonical_base_url,
                        owner.enrollment_generation,
                        CONV_ID,
                        mid,
                        i + 1,
                        1 if i < 6 else 0,
                        bsha,
                        "fp",
                        epoch,
                        "v1",
                        "sess_1",
                        "completed",
                        ts,
                        ts,
                    ),
                )
            conn.commit()
        finally:
            conn.close()

        # First call triggers the one-time idempotent backfill.
        tier = store.compute_sender_trust_tier(
            owner, sender_account_id="acc_legacy_human", prompt_sender_kind="human", now=now
        )
        assert tier == "established"

        # Verify backfilled fields and meta guard.
        r0 = store.receipt_for_message(owner, "bcmsg_bf_0")
        r10 = store.receipt_for_message(owner, "bcmsg_bf_10")
        assert r0 is not None and r10 is not None
        assert r0["sender_account_id"] == "acc_legacy_human"
        assert r0["prompt_sender_kind"] == "human"
        assert r0["conversation_id"] == CONV_ID
        assert r0["prompt_addressed"] == "direct"
        assert r10["prompt_addressed"] == "ambient"

        conn = sqlite3.connect(state_db_path(tmp_path))
        try:
            flag = conn.execute(
                "SELECT value FROM schema_meta WHERE key = 'trust_ledger_backfill_v10'"
            ).fetchone()
            assert flag is not None and flag[0] == "1"
            indexes = {
                r[1] for r in conn.execute("PRAGMA index_list(screening_receipts)").fetchall()
            }
            assert "idx_screening_receipts_trust" in indexes
        finally:
            conn.close()


TRUST_LOOKUP_INDEXES = {
    "body_reservations_message": ("body_reservations", ["owner_key", "message_id"]),
    "idx_screening_attempts_owner_message_at": (
        "screening_attempts",
        ["owner_key", "message_id", "at"],
    ),
}


def _trust_index_columns(config_dir: Path) -> dict[str, tuple[str, list[str]]]:
    """``{index: (table, columns)}`` for the trust lookup indexes on disk."""

    conn = sqlite3.connect(state_db_path(config_dir))
    try:
        found: dict[str, tuple[str, list[str]]] = {}
        for name, table in conn.execute(
            "SELECT name, tbl_name FROM sqlite_master WHERE type = 'index'"
        ).fetchall():
            if name in TRUST_LOOKUP_INDEXES:
                columns = [r[2] for r in conn.execute(f"PRAGMA index_info({name})").fetchall()]
                found[name] = (table, columns)
        return found
    finally:
        conn.close()


def _drop_trust_indexes(config_dir: Path, *, version: int | None = None) -> None:
    """Put a store back to what a build without the indexes left on disk."""

    conn = sqlite3.connect(state_db_path(config_dir))
    try:
        for name in TRUST_LOOKUP_INDEXES:
            conn.execute(f"DROP INDEX IF EXISTS {name}")
        if version is not None:
            conn.execute(
                "UPDATE schema_meta SET value = ? WHERE key = 'schema_version'", (str(version),)
            )
        conn.commit()
    finally:
        conn.close()


def _seed_lookup_rows(store: Store, owner: OwnerSnapshot, *, now: float) -> None:
    """Receipts whose tier depends on BOTH correlated lookups.

    ``acc_mentioned`` and ``acc_ambient`` differ only in ``body_reservations``
    (their receipts carry no ``prompt_addressed``), and ``acc_discarded`` is in
    caution only through ``screening_attempts``: its decision row has no sender
    kind, and the NEWEST attempt is the one that names it.
    """

    # Runs the one-time backfill while the ledger is empty. Later it would copy
    # each mention onto the receipts, and the mention lookup would decide nothing.
    store.compute_sender_trust_tier(
        owner, sender_account_id="acc_mentioned", prompt_sender_kind="human", now=now
    )
    key = _owner_key(owner)
    scope = f"{owner.canonical_base_url}|{owner.account_id}"
    for sender, mention in (("acc_mentioned", 1), ("acc_ambient", 0), ("acc_discarded", 1)):
        for i in range(21):
            _insert_receipt_row(
                store,
                owner,
                message_id=f"bcmsg_{sender}_{i}",
                created_at=now - (i % 7) * 86400.0 - 3600.0,
                sender_account_id=sender,
                prompt_addressed=None,
            )
        conn = sqlite3.connect(state_db_path(store.config_dir))
        try:
            conn.executemany(
                "INSERT INTO body_reservations ("
                "owner_key, account_id, tenant_id, endpoint_id, credential_id, "
                "canonical_base_url, enrollment_generation, conversation_id, message_id, "
                "conversation_seq, mention, body_sha256, screening_fingerprint, policy_epoch, "
                "designated_session, state, created_at, updated_at"
                ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [
                    (
                        key,
                        owner.account_id,
                        owner.tenant_id,
                        owner.endpoint_id,
                        owner.credential_id,
                        owner.canonical_base_url,
                        owner.enrollment_generation,
                        CONV_ID,
                        f"bcmsg_{sender}_{i}",
                        i + 1,
                        mention,
                        _sha(f"{sender}-{i}"),
                        "fp",
                        1,
                        "sess_1",
                        "completed",
                        now,
                        now,
                    )
                    for i in range(21)
                ],
            )
            conn.commit()
        finally:
            conn.close()

    _record_owner_discard(
        store,
        owner,
        message_id="bcmsg_discard",
        sender_account_id="acc_discarded",
        sender_kind="human",
        decided_at=now - 3600.0,
    )
    conn = sqlite3.connect(state_db_path(store.config_dir))
    try:
        Store._ensure_attempt_allocation_columns(conn)
        conn.execute("UPDATE work_scope_decisions SET sender_kind = NULL")
        conn.executemany(
            "INSERT INTO screening_attempts ("
            "attempt_id, kind, account_scope, owner_key, message_id, at, "
            "sender_account_id, sender_kind) VALUES (?,?,?,?,?,?,?,?)",
            [
                ("att_new", "logical", scope, key, "bcmsg_discard", now - 10, "acc_d", "human"),
                ("att_old", "logical", scope, key, "bcmsg_discard", now - 20, "acc_d", "agent"),
            ],
        )
        conn.commit()
    finally:
        conn.close()


def _tiers(store: Store, owner: OwnerSnapshot, *, now: float) -> dict[str, str]:
    return {
        f"{sender}/{kind}": store.compute_sender_trust_tier(
            owner, sender_account_id=sender, prompt_sender_kind=kind, now=now
        )
        for sender in ("acc_mentioned", "acc_ambient", "acc_discarded")
        for kind in ("human", "agent")
    }


class TestTrustLookupIndexes:
    """The per-receipt lookups must reach ``message_id`` through an index.

    Without one, a single tier computation cost receipts x table size on the
    connector's only thread (24-35 s on a real store) and wakes stopped. The
    PLAN is asserted, never wall time.
    """

    def test_a_fresh_store_has_the_indexes(self, tmp_path: Path) -> None:
        store = Store(tmp_path)
        assert store.active_owner() is None  # the real open path creates the file
        assert _trust_index_columns(tmp_path) == TRUST_LOOKUP_INDEXES

    @pytest.mark.parametrize("version", [8, 7, 6])
    def test_an_existing_store_gains_them_on_open_with_its_rows_intact(
        self, tmp_path: Path, version: int
    ) -> None:
        """v8 is the case that matters: a stamped store never re-runs schema DDL."""

        store, owner, _ = _setup_store(tmp_path)
        _insert_receipt_row(store, owner, message_id="bcmsg_1", created_at=1.0)
        _drop_trust_indexes(tmp_path, version=version)
        assert _trust_index_columns(tmp_path) == {}

        with Store(tmp_path)._connect() as conn:
            store._init(conn)

        assert _trust_index_columns(tmp_path) == TRUST_LOOKUP_INDEXES
        conn = sqlite3.connect(state_db_path(tmp_path))
        try:
            stamp = conn.execute(
                "SELECT value FROM schema_meta WHERE key = 'schema_version'"
            ).fetchone()
            assert stamp == ("8",)
            receipts = conn.execute("SELECT message_id FROM screening_receipts").fetchall()
            assert receipts == [("bcmsg_1",)]
        finally:
            conn.close()

    def test_a_store_that_already_carries_them_is_not_written(self, tmp_path: Path) -> None:
        """One live store was indexed by hand; opening it must change nothing."""

        store, _, _ = _setup_store(tmp_path)
        conn = sqlite3.connect(state_db_path(tmp_path))
        try:
            before = conn.execute("PRAGMA schema_version").fetchone()
            with store._connect() as opened:
                store._init(opened)
                assert opened.in_transaction is False
            assert conn.execute("PRAGMA schema_version").fetchone() == before
        finally:
            conn.close()

    def test_a_held_write_lock_does_not_refuse_the_open(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Many processes share the file: the index waits, the reader does not fail."""

        store, owner, _ = _setup_store(tmp_path)
        _drop_trust_indexes(tmp_path)
        monkeypatch.setattr("local_operator.team_bridge.store._BUSY_TIMEOUT_MS", 1)
        holder = sqlite3.connect(state_db_path(tmp_path), isolation_level=None)
        try:
            holder.execute("BEGIN IMMEDIATE")
            assert store.active_owner() == owner
            assert _trust_index_columns(tmp_path) == {}
            holder.execute("ROLLBACK")
        finally:
            holder.close()
        assert store.active_owner() == owner
        assert _trust_index_columns(tmp_path) == TRUST_LOOKUP_INDEXES

    def test_every_correlated_lookup_binds_owner_and_message(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Plans the statements the store REALLY ran, so a reworded query is covered.

        The backfill flag is cleared first: its UPDATEs make the same lookups,
        and on a pre-index store they run inside the very first tier call.
        """

        now = 1_750_000_000.0
        store, owner, _ = _setup_store(tmp_path)
        _seed_lookup_rows(store, owner, now=now)
        _drop_trust_indexes(tmp_path)
        conn = sqlite3.connect(state_db_path(tmp_path))
        try:
            conn.execute("DELETE FROM schema_meta WHERE key = 'trust_ledger_backfill_v10'")
            conn.commit()
        finally:
            conn.close()

        ran: list[str] = []
        connect = store._connect

        @contextmanager
        def traced() -> Iterator[sqlite3.Connection]:
            with connect() as opened:
                opened.set_trace_callback(ran.append)
                yield opened

        monkeypatch.setattr(store, "_connect", traced)
        tier = store.compute_sender_trust_tier(
            owner, sender_account_id="acc_mentioned", prompt_sender_kind="human", now=now
        )
        assert tier == "established"

        lookups = [
            sql
            for sql in dict.fromkeys(ran)
            if "FROM body_reservations b" in sql or "FROM screening_attempts a" in sql
        ]
        # Two backfill UPDATEs, the receipts query and the discard query.
        verbs = [sql.split(None, 1)[0] for sql in lookups]
        assert verbs == ["UPDATE", "UPDATE", "SELECT", "SELECT"]
        conn = sqlite3.connect(state_db_path(tmp_path))
        try:
            for sql in lookups:
                plan = [r[3] for r in conn.execute(f"EXPLAIN QUERY PLAN {sql}").fetchall()]
                steps = [step for step in plan if step.split()[1] in ("a", "b")]
                assert steps, plan
                for step in steps:
                    index = (
                        "body_reservations_message"
                        if step.split()[1] == "b"
                        else "idx_screening_attempts_owner_message_at"
                    )
                    assert step.startswith("SEARCH "), plan
                    assert f"INDEX {index} (owner_key=? AND message_id=?)" in step, plan
        finally:
            conn.close()

    def test_tiers_are_the_same_with_and_without_the_indexes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        now = 1_750_000_000.0
        store, owner, _ = _setup_store(tmp_path)
        _seed_lookup_rows(store, owner, now=now)

        with monkeypatch.context() as patch:
            patch.setattr("local_operator.team_bridge.store._TRUST_LOOKUP_INDEXES", ())
            _drop_trust_indexes(tmp_path)
            unindexed = _tiers(store, owner, now=now)
            assert _trust_index_columns(tmp_path) == {}
        indexed = _tiers(store, owner, now=now)
        assert _trust_index_columns(tmp_path) == TRUST_LOOKUP_INDEXES

        assert indexed == unindexed
        # Not vacuous: each correlated lookup decides one of these.
        assert indexed == {
            "acc_mentioned/human": "established",
            "acc_mentioned/agent": "new",
            "acc_ambient/human": "active",
            "acc_ambient/agent": "new",
            "acc_discarded/human": "caution",
            "acc_discarded/agent": "new",
        }


# =============================================================================
# 3. Cache Isolation (Security S-7) & Receipt History Supersession
# =============================================================================


class TestCacheIsolation:
    def test_receipt_cache_isolates_prompt_context_digest_and_keeps_legacy_compat(
        self, tmp_path: Path
    ) -> None:
        store, owner, epoch = _setup_store(tmp_path)
        now = time.time()
        shared_body_sha = _sha("Can you check on the release notes?")
        ctx_a = _sha("ctx-cold-start")
        ctx_b = _sha("ctx-ongoing-bidirectional")
        ctx_c = _sha("ctx-unseen")

        # Legacy pre-v10 row (prompt_context_digest IS NULL).
        _insert_receipt_row(
            store,
            owner,
            message_id="bcmsg_legacy",
            body_sha256=shared_body_sha,
            verdict="allow",
            created_at=now - 30,
            epoch=epoch,
            sender_account_id="acc_alice",
            prompt_sender_kind="human",
            prompt_context_digest=None,
            prompt_trust_tier=None,
        )
        # v10 row for context A -> reject.
        _insert_receipt_row(
            store,
            owner,
            message_id="bcmsg_ctx_a",
            body_sha256=shared_body_sha,
            verdict="reject",
            categories=["new_work_request"],
            created_at=now - 20,
            epoch=epoch,
            sender_account_id="acc_alice",
            prompt_sender_kind="human",
            prompt_context_digest=ctx_a,
            prompt_trust_tier="new",
        )
        # v10 row for context B -> allow.
        _insert_receipt_row(
            store,
            owner,
            message_id="bcmsg_ctx_b",
            body_sha256=shared_body_sha,
            verdict="allow",
            created_at=now - 10,
            epoch=epoch,
            sender_account_id="acc_alice",
            prompt_sender_kind="human",
            prompt_context_digest=ctx_b,
            prompt_trust_tier="established",
        )

        common: dict[str, Any] = dict(
            body_sha256=shared_body_sha,
            template_sha256=TEMPLATE_SHA,
            model=MODEL_ID,
            admission_revision=REVISION,
            envelope_digest=ENVELOPE_DIGEST,
            rendered_template_sha256=RENDERED_V10_SHA,
            prompt_sender_kind="human",
        )

        # Legacy caller (prompt_context_digest="") still hits legacy row cleanly.
        legacy_hit = store.find_screening_receipt(owner, prompt_context_digest="", **common)
        assert legacy_hit is not None and legacy_hit["verdict"] == "allow"

        # v10 caller for ctx_a hits ONLY ctx_a (reject).
        hit_a = store.find_screening_receipt(owner, prompt_context_digest=ctx_a, **common)
        assert hit_a is not None
        assert hit_a["verdict"] == "reject"
        assert hit_a["prompt_context_digest"] == ctx_a
        assert hit_a["prompt_trust_tier"] == "new"

        # v10 caller for ctx_b hits ONLY ctx_b (allow).
        hit_b = store.consume_screening_receipt(owner, prompt_context_digest=ctx_b, **common)
        assert hit_b is not None
        assert hit_b["verdict"] == "allow"
        assert hit_b["source_message_id"] == "bcmsg_ctx_b"
        assert hit_b["prompt_context_digest"] == ctx_b

        # v10 caller for unseen ctx_c MUST fail closed (never matches NULL/ctx_a/ctx_b)!
        assert store.find_screening_receipt(owner, prompt_context_digest=ctx_c, **common) is None
        assert store.consume_screening_receipt(owner, prompt_context_digest=ctx_c, **common) is None

        # adopt_cached_receipt refuses mismatched context digest, accepts matching digest.
        with pytest.raises(StoreRefused) as exc:
            store.adopt_cached_receipt(
                owner,
                "bcmsg_adopt_bad",
                source_message_id="bcmsg_ctx_b",
                prompt_context_digest=ctx_a,
                **common,
            )
        assert exc.value.code == "policy_stale"

        adopted = store.adopt_cached_receipt(
            owner,
            "bcmsg_adopt_ok",
            source_message_id="bcmsg_ctx_b",
            prompt_context_digest=ctx_b,
            sender_account_id="acc_alice",
            conversation_id=CONV_ID,
            thread_root_id="bcmsg_root",
            prompt_trust_tier="established",
            prompt_addressed="thread",
            **common,
        )
        assert adopted["verdict"] == "allow"
        adopted_row = store.receipt_for_message(owner, "bcmsg_adopt_ok")
        assert adopted_row is not None
        assert adopted_row["prompt_context_digest"] == ctx_b
        assert adopted_row["prompt_addressed"] == "thread"
        assert adopted_row["thread_root_id"] == "bcmsg_root"

    def test_answer_holds_pk_migration_and_distinct_sender_kind_context_isolation(
        self, tmp_path: Path
    ) -> None:
        store, owner, epoch = _setup_store(tmp_path)
        key = _owner_key(owner)
        body_sha = _sha("ambiguous request")
        ctx_a = _sha("ctx-a")
        ctx_b = _sha("ctx-b")
        ctx_c = _sha("ctx-c")

        # Simulate a pre-v10 6-column PK screening_answer_holds table with a legacy row.
        conn = sqlite3.connect(state_db_path(tmp_path))
        try:
            conn.execute("DROP TABLE screening_answer_holds")
            conn.execute(
                "CREATE TABLE screening_answer_holds ("
                "owner_key TEXT NOT NULL, body_sha256 TEXT NOT NULL, "
                "template_sha256 TEXT NOT NULL, model TEXT NOT NULL, "
                "admission_revision TEXT NOT NULL, envelope_digest TEXT NOT NULL, "
                "hold_code TEXT NOT NULL, prompt_version TEXT NOT NULL, "
                "engine_version TEXT NOT NULL DEFAULT '', "
                "rendered_template_sha256 TEXT NOT NULL DEFAULT '', "
                "prompt_sender_kind TEXT NOT NULL DEFAULT '', "
                "failure_class TEXT, policy_epoch INTEGER NOT NULL, "
                "creator_generation INTEGER NOT NULL, created_at REAL NOT NULL, "
                "PRIMARY KEY (owner_key, body_sha256, template_sha256, model, "
                "admission_revision, envelope_digest))"
            )
            conn.execute(
                "INSERT INTO screening_answer_holds VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    key,
                    body_sha,
                    TEMPLATE_SHA,
                    MODEL_ID,
                    REVISION,
                    ENVELOPE_DIGEST,
                    "model_hold",
                    "v2",
                    "v10-eng",
                    RENDERED_V10_SHA,
                    "human",
                    None,
                    epoch,
                    owner.enrollment_generation,
                    time.time(),
                ),
            )
            conn.commit()
        finally:
            conn.close()

        common = dict(
            body_sha256=body_sha,
            template_sha256=TEMPLATE_SHA,
            model=MODEL_ID,
            admission_revision=REVISION,
            envelope_digest=ENVELOPE_DIGEST,
            engine_version="v10-eng",
            rendered_template_sha256=RENDERED_V10_SHA,
        )

        # Record 3 distinct (prompt_sender_kind, prompt_context_digest) holds on the SAME body.
        store.record_screening_answer_hold(
            owner,
            hold_code="model_hold",
            prompt_version="v2",
            expected_epoch=epoch,
            prompt_sender_kind="human",
            prompt_context_digest=ctx_a,
            prompt_trust_tier="new",
            **common,
        )
        store.record_screening_answer_hold(
            owner,
            hold_code="model_refused",
            prompt_version="v2",
            expected_epoch=epoch,
            prompt_sender_kind="human",
            prompt_context_digest=ctx_b,
            prompt_trust_tier="established",
            failure_class="stream_refused",
            **common,
        )
        store.record_screening_answer_hold(
            owner,
            hold_code="reply_truncated",
            prompt_version="v2",
            expected_epoch=epoch,
            prompt_sender_kind="agent",
            prompt_context_digest=ctx_a,
            prompt_trust_tier="active",
            failure_class="stream_refused",
            **common,
        )

        # Verify legacy row survived migration AND all 4 rows coexist with zero collision!
        conn = sqlite3.connect(state_db_path(tmp_path))
        try:
            count = conn.execute("SELECT COUNT(*) FROM screening_answer_holds").fetchone()[0]
            pk_cols = {
                r[1]
                for r in conn.execute("PRAGMA table_info(screening_answer_holds)").fetchall()
                if r[5]
            }
        finally:
            conn.close()
        assert count == 4
        assert {"prompt_sender_kind", "prompt_context_digest"} <= pk_cols

        # Exact consumption per (sender_kind, context_digest).
        assert store.consume_screening_answer_hold(
            owner, prompt_sender_kind="human", prompt_context_digest=ctx_a, **common
        ) == ("model_hold", None)
        assert store.consume_screening_answer_hold(
            owner, prompt_sender_kind="human", prompt_context_digest=ctx_b, **common
        ) == ("model_refused", "stream_refused")
        assert store.consume_screening_answer_hold(
            owner, prompt_sender_kind="agent", prompt_context_digest=ctx_a, **common
        ) == ("reply_truncated", "stream_refused")

        # Mismatched context digest fails closed (never hits legacy "" or sibling ctx_a/ctx_b).
        assert (
            store.consume_screening_answer_hold(
                owner, prompt_sender_kind="human", prompt_context_digest=ctx_c, **common
            )
            is None
        )

        # Stale engine pruning on (human, ctx_a) deletes ONLY (human, ctx_a), keeping siblings.
        assert (
            store.consume_screening_answer_hold(
                owner,
                body_sha256=body_sha,
                template_sha256=TEMPLATE_SHA,
                model=MODEL_ID,
                admission_revision=REVISION,
                envelope_digest=ENVELOPE_DIGEST,
                engine_version="v11-eng",
                rendered_template_sha256=RENDERED_V10_SHA,
                prompt_sender_kind="human",
                prompt_context_digest=ctx_a,
            )
            is None
        )
        assert store.consume_screening_answer_hold(
            owner, prompt_sender_kind="human", prompt_context_digest=ctx_b, **common
        ) == ("model_refused", "stream_refused")
        assert store.consume_screening_answer_hold(
            owner, prompt_sender_kind="agent", prompt_context_digest=ctx_a, **common
        ) == ("reply_truncated", "stream_refused")

    def test_receipt_history_preserves_v10_columns_on_supersession(self, tmp_path: Path) -> None:
        store, owner, epoch1 = _setup_store(tmp_path)
        body_sha = _sha("hello supersede")
        ctx_old = _sha("ctx-old")
        ctx_new = _sha("ctx-new")
        mid = "bcmsg_sup_1"

        # Seed a stale allow under epoch1.
        _insert_receipt_row(
            store,
            owner,
            message_id=mid,
            body_sha256=body_sha,
            verdict="allow",
            created_at=time.time() - 60,
            epoch=epoch1,
            sender_account_id="acc_alice",
            prompt_sender_kind="human",
            conversation_id=CONV_ID,
            thread_root_id="bcmsg_root",
            prompt_context_digest=ctx_old,
            prompt_trust_tier="active",
            prompt_addressed="thread",
        )

        # Republish under a new revision (makes old allow stale).
        new_rev = "rev-v10-2"
        epoch2 = store.publish_screening_policy(
            owner,
            version="v2",
            template_sha256=TEMPLATE_SHA,
            default_model=MODEL_ID,
            revision=new_rev,
            approved_serving=[("anthropic", MODEL_ID)],
        )
        attempt_id = store.reserve_screening_attempt(
            owner,
            message_id=mid,
            fingerprint=f"{new_rev}|fp",
            sender_account_id="acc_alice",
            sender_kind="human",
        )
        fresh = ScreeningReceipt(
            verdict="allow",
            model=MODEL_ID,
            prompt_version="v2",
            template_sha256=TEMPLATE_SHA,
            body_sha256=body_sha,
            categories=(),
            screener_preferred=True,
        )
        store.finish_screening(
            owner,
            mid,
            attempt_id=attempt_id,
            fingerprint=f"{new_rev}|fp",
            expected_epoch=epoch2,
            receipt=fresh,
            envelope_digest=ENVELOPE_DIGEST,
            admission_revision=new_rev,
            rendered_template_sha256=RENDERED_V10_SHA,
            prompt_sender_kind="human",
            sender_account_id="acc_alice",
            conversation_id=CONV_ID,
            thread_root_id="bcmsg_root",
            prompt_context_digest=ctx_new,
            prompt_trust_tier="established",
            prompt_addressed="thread",
        )

        head = store.receipt_for_message(owner, mid)
        assert head is not None
        assert head["prompt_context_digest"] == ctx_new
        assert head["prompt_trust_tier"] == "established"

        conn = sqlite3.connect(state_db_path(tmp_path))
        conn.row_factory = sqlite3.Row
        try:
            hist = conn.execute(
                "SELECT * FROM screening_receipt_history WHERE message_id = ?", (mid,)
            ).fetchone()
        finally:
            conn.close()
        assert hist is not None
        assert hist["sender_account_id"] == "acc_alice"
        assert hist["conversation_id"] == CONV_ID
        assert hist["thread_root_id"] == "bcmsg_root"
        assert hist["prompt_context_digest"] == ctx_old
        assert hist["prompt_trust_tier"] == "active"
        assert hist["prompt_addressed"] == "thread"


# =============================================================================
# 4. Click-Fatigue Budget on model_hold (hold_release + Store)
# =============================================================================


class TestModelHoldBudget:
    def test_budget_constants_and_releasable_categories_untouched(self) -> None:
        assert hold_release.RELEASABLE_CATEGORIES == ("new_work_request",)
        assert hold_release.MODEL_HOLD_BUDGET_ESTABLISHED == 6
        assert hold_release.MODEL_HOLD_BUDGET_LOW_TRUST == 2
        assert hold_release.MODEL_HOLD_BUDGET_WINDOW_S == 24 * 3600.0
        assert hold_release.model_hold_budget_for_trust("established") == 6
        assert hold_release.model_hold_budget_for_trust("active") == 6
        assert hold_release.model_hold_budget_for_trust("new") == 2
        assert hold_release.model_hold_budget_for_trust("caution") == 2
        assert hold_release.model_hold_budget_for_trust("untrusted") == 2
        assert hold_release.model_hold_budget_for_trust(None) == 2
        assert hold_release.model_hold_budget_for_trust("unknown_tier") == 2

    def test_model_hold_within_budget_established_vs_low_trust_and_empty_sender(
        self, tmp_path: Path
    ) -> None:
        store, owner, epoch = _setup_store(tmp_path)
        now = 1_750_000_000.0
        est_digest = hold_release.sender_digest("acc_est")
        low_digest = hold_release.sender_digest("acc_new")

        def record_hold(
            mid: str,
            s_digest: str,
            *,
            code: str = "model_hold",
            at: float = now - 60.0,
            trust: str | None = None,
        ) -> dict[str, Any]:
            return store.record_work_scope_decision(
                owner,
                mid,
                conversation_id=CONV_ID,
                body_sha256=_sha(mid),
                envelope_digest=ENVELOPE_DIGEST,
                screener_provider="anthropic",
                screener_model=MODEL_ID,
                template_sha256=TEMPLATE_SHA,
                prompt_version="v2",
                categories=("new_work_request",) if code == hold_release.WORK_SCOPE_HOLD else (),
                policy_epoch=epoch,
                sender_digest=s_digest,
                now=at,
                screener_preferred=True,
                hold_code=code,
                sender_kind="human",
                trust_tier=trust,
            )

        # Non-model_hold codes and expired holds (>24h) do NOT consume model_hold budget.
        record_hold("bcmsg_ws", est_digest, code=hold_release.WORK_SCOPE_HOLD)
        record_hold("bcmsg_ref", est_digest, code="model_refused")
        record_hold("bcmsg_old", est_digest, at=now - 24 * 3600.0 - 10.0)
        assert store.recent_model_hold_count(owner, sender_digest=est_digest, now=now) == 0

        # Established sender: 6/24h allowed, 7th blocked.
        for i in range(6):
            assert hold_release.model_hold_within_budget(
                store, owner, sender_digest=est_digest, trust_tier="established", now=now
            )
            row = record_hold(f"bcmsg_est_mh_{i}", est_digest, trust="established")
            assert row["trust_tier"] == "established"
        assert store.recent_model_hold_count(owner, sender_digest=est_digest, now=now) == 6
        assert not hold_release.model_hold_within_budget(
            store, owner, sender_digest=est_digest, trust_tier="established", now=now
        )
        # After 24h window passes, budget reopens.
        assert hold_release.model_hold_within_budget(
            store,
            owner,
            sender_digest=est_digest,
            trust_tier="established",
            now=now + 24 * 3600.0,
        )

        # Low-trust sender (new/caution/untrusted): 2/24h allowed, 3rd blocked.
        for i in range(2):
            assert hold_release.model_hold_within_budget(
                store, owner, sender_digest=low_digest, trust_tier="new", now=now
            )
            record_hold(f"bcmsg_low_mh_{i}", low_digest, trust="new")
        for tier in ("new", "caution", "untrusted"):
            assert not hold_release.model_hold_within_budget(
                store, owner, sender_digest=low_digest, trust_tier=tier, now=now
            )

        # Empty sender_digest ALWAYS fails closed to low-trust budget (2),
        # even if trust_tier="established" is passed.
        for i in range(2):
            assert hold_release.model_hold_within_budget(
                store, owner, sender_digest="", trust_tier="established", now=now
            )
            record_hold(f"bcmsg_unattr_{i}", "")
        assert not hold_release.model_hold_within_budget(
            store, owner, sender_digest="", trust_tier="established", now=now
        )


# =============================================================================
# 5. AdmissionJob.digest Binding & Store Proof Round-Trip
# =============================================================================


class TestAdmissionJobBinding:
    def _make_job(self, **overrides: Any) -> AdmissionJob:
        base: dict[str, Any] = dict(
            owner_generation=1,
            credential_id=1,
            account_id=OWNER_ACC,
            tenant_id="ten_1",
            endpoint_id="ep_1",
            hub_url="https://hub.example.test",
            message_id="bcmsg_job_1",
            attempt_id="att_job_1",
            body_sha256=_sha("hello"),
            template_sha256=TEMPLATE_SHA,
            template_version="v2",
            provider="anthropic",
            model=MODEL_ID,
            approved=(MODEL_ID,),
            envelope_digest=ENVELOPE_DIGEST,
            request_digest=_sha("message"),
            display_digest=_sha("Alice|Org"),
            revision=REVISION,
            epoch=1,
            turn="turn_1",
            sender_account_id="acc_alice",
            sender_kind="human",
        )
        base.update(overrides)
        return AdmissionJob(**base)

    def test_digest_backward_compatible_when_empty_and_changes_with_v10_fields(self) -> None:
        job_legacy = self._make_job()
        # Verify byte-identical to pre-v10 canonical list encoding.
        expected_legacy_payload = json.dumps(
            [
                job_legacy.owner_generation,
                job_legacy.credential_id,
                job_legacy.account_id,
                job_legacy.tenant_id,
                job_legacy.endpoint_id,
                job_legacy.hub_url,
                job_legacy.message_id,
                job_legacy.attempt_id,
                job_legacy.body_sha256,
                job_legacy.template_sha256,
                job_legacy.template_version,
                job_legacy.provider,
                job_legacy.model,
                list(job_legacy.approved),
                job_legacy.envelope_digest,
                job_legacy.request_digest,
                job_legacy.display_digest,
                job_legacy.revision,
                job_legacy.epoch,
                job_legacy.turn,
                job_legacy.sender_account_id,
                job_legacy.sender_kind,
            ],
            separators=(",", ":"),
        )
        assert job_legacy.digest == _sha(expected_legacy_payload)
        assert (
            job_legacy.digest
            == self._make_job(prompt_context_digest="", prompt_trust_tier="").digest
        )

        ctx1 = _sha("ctx-1")
        ctx2 = _sha("ctx-2")
        job_ctx1 = self._make_job(prompt_context_digest=ctx1, prompt_trust_tier="established")
        job_ctx2 = self._make_job(prompt_context_digest=ctx2, prompt_trust_tier="established")
        job_tier2 = self._make_job(prompt_context_digest=ctx1, prompt_trust_tier="caution")
        job_only_ctx = self._make_job(prompt_context_digest=ctx1, prompt_trust_tier="")
        job_only_tier = self._make_job(prompt_context_digest="", prompt_trust_tier="new")

        digests = {
            job_legacy.digest,
            job_ctx1.digest,
            job_ctx2.digest,
            job_tier2.digest,
            job_only_ctx.digest,
            job_only_tier.digest,
        }
        assert len(digests) == 6

        # Disjointness check: empty sender_account_id + v10 context NEVER collides
        # with populated sender_account_id + sender_kind!
        job_empty_sender_ctx = self._make_job(
            sender_account_id="",
            sender_kind="",
            prompt_context_digest="acc_alice",
            prompt_trust_tier="human",
        )
        assert job_empty_sender_ctx.digest != job_legacy.digest

    def test_store_bind_dispatch_and_finish_round_trip_with_v10_proof_binding(
        self, tmp_path: Path
    ) -> None:
        from local_operator.team_bridge.screening import _identities_digest

        store, owner, epoch = _setup_store(tmp_path)
        turn = store.claim_screen_turn(owner, holder_prefix="test", now=time.time(), ttl=120.0)
        assert turn is not None
        ctx_digest = _sha("v10-ctx-binding")
        body_sha = _sha("message for bound job")
        approved = (MODEL_ID,)
        logical_ref = f"{REVISION}|{ENVELOPE_DIGEST}|{_identities_digest(frozenset(approved))}"
        owner_str = (
            f"{owner.credential_id}|{owner.account_id}|{owner.tenant_id}"
            f"|{owner.endpoint_id}|{owner.canonical_base_url}|{owner.enrollment_generation}"
        )
        input_proof = {
            "owner": owner_str,
            "body": body_sha,
            "template": TEMPLATE_SHA,
            "version": "v2",
            "provider": "anthropic",
            "model": MODEL_ID,
            "approved": list(approved),
            "envelope": ENVELOPE_DIGEST,
            "request": _sha("message"),
            "display": _sha("Alice|Org"),
            "revision": REVISION,
            "epoch": epoch,
            "message": "bcmsg_bound_v10",
            "tenant": owner.tenant_id,
            "logical": logical_ref,
            "sender_account_id": "acc_alice",
            "sender_kind": "human",
            "prompt_context_digest": ctx_digest,
            "prompt_trust_tier": "established",
        }
        attempt_id = store.reserve_screening_attempt(
            owner,
            message_id="bcmsg_bound_v10",
            input_proof=input_proof,
            sender_account_id="acc_alice",
            sender_kind="human",
        )
        # Mutating prompt_context_digest or prompt_trust_tier after reservation MUST refuse.
        tampered_job = self._make_job(
            message_id="bcmsg_bound_v10",
            attempt_id=attempt_id,
            body_sha256=body_sha,
            epoch=epoch,
            turn=turn,
            prompt_context_digest=_sha("tampered-ctx"),
            prompt_trust_tier="established",
        )
        with pytest.raises(StoreRefused) as exc:
            store.bind_attempt_fingerprint(
                owner, attempt_id=attempt_id, fingerprint=tampered_job.digest, job=tampered_job
            )
        assert exc.value.code == "attempt_mismatch"

        # Matching job binds, reserves physical dispatch, and finishes cleanly.
        valid_job = self._make_job(
            message_id="bcmsg_bound_v10",
            attempt_id=attempt_id,
            body_sha256=body_sha,
            epoch=epoch,
            turn=turn,
            prompt_context_digest=ctx_digest,
            prompt_trust_tier="established",
        )
        store.bind_attempt_fingerprint(
            owner, attempt_id=attempt_id, fingerprint=valid_job.digest, job=valid_job
        )
        http_id = store.reserve_screening_dispatch(
            owner, message_id="bcmsg_bound_v10", job=valid_job, turn=turn
        )
        assert http_id
        store.finish_screening(
            owner,
            "bcmsg_bound_v10",
            attempt_id=attempt_id,
            fingerprint=valid_job.digest,
            expected_epoch=epoch,
            receipt=ScreeningReceipt(
                verdict="allow",
                model=MODEL_ID,
                prompt_version="v2",
                template_sha256=TEMPLATE_SHA,
                body_sha256=body_sha,
                categories=(),
                screener_preferred=True,
            ),
            envelope_digest=ENVELOPE_DIGEST,
            admission_revision=REVISION,
            turn=turn,
            rendered_template_sha256=RENDERED_V10_SHA,
            prompt_sender_kind="human",
            sender_account_id="acc_alice",
            conversation_id=CONV_ID,
            prompt_context_digest=ctx_digest,
            prompt_trust_tier="established",
            prompt_addressed="direct",
        )
        committed = store.receipt_for_message(owner, "bcmsg_bound_v10")
        assert committed is not None
        assert committed["prompt_context_digest"] == ctx_digest
        assert committed["prompt_trust_tier"] == "established"
        assert committed["sender_account_id"] == "acc_alice"
        assert committed["prompt_addressed"] == "direct"
