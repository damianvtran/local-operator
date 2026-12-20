"""Guard invitations follow the local OAuth row, not a tenant or display email."""

from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, Never
from unittest.mock import Mock

import pytest

from local_operator.guard import consent, consent_op, install_key, work_runtime
from local_operator.hub_org import eligibility as el
from local_operator.network import approvals
from local_operator.network.credentials import desktop_approval
from local_operator.providers.auth_store import AuthStore
from local_operator.server.utils import desktop_guard
from tests.unit.guard.test_guard_consent import TENANT, _membership, _offer
from tests.unit.guard.test_guard_consent_desktop import FILE_ONLY, _counted, _http, _row
from tests.unit.network.test_approvals_store import _make_key
from tests.unit.network.test_approvals_store import root as approvals_root

root = approvals_root


@pytest.fixture
def member(root: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(install_key.BACKEND_ENV, "file")
    monkeypatch.setattr(desktop_approval, "assurance", lambda: FILE_ONLY)
    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")
    monkeypatch.setenv("RADIENT_API_BASE_URL", "http://127.0.0.1:1/v1")
    try:
        _login(root, "a")
        yield lambda account: _login(root, account)
    finally:
        el.reset_memo()


def _login(root: Path, account: str | None) -> None:
    """Install a disposable OAuth generation and its verified Team snapshot."""
    store = AuthStore(db_path=root / "auth.db", config_dir=root)
    try:
        store.delete_credentials_for_provider("radient")
        if account is None:
            return
        store.upsert_credential(
            "radient",
            {
                "type": "oauth",
                "access": f"synthetic-{account}",
                "account_id": account,
                "email": "same@example.invalid",
                "expires": int(time.time() * 1000) + 3_600_000,
            },
        )
        _refresh(root, account)
    finally:
        store.close()


def _refresh(root: Path, account: str, *, active: bool = True) -> None:
    class Client:
        def list_memberships(self):
            return [_membership("active")] if active else []

    with el.refresh_lock(root) as held:
        assert held
        assert el.refresh_memberships_locked(
            root, boundary="test", selected=(Client(), account), admit=lambda: True
        )


class _ReadOnly:
    """Status discovery must never make a consent decision for the user."""

    def guard_grant(self, envelope: Mapping[str, Any]) -> Never:
        pytest.fail("unexpected grant during discovery")

    def guard_revoke(self, tenant_id: str, *, namespace_epoch: int | None = None) -> Never:
        pytest.fail("unexpected revoke during discovery")


def _queue(root: Path):
    class Status(_ReadOnly):
        def guard_status(self, *args, **kwargs):
            return {"status": "consent_required", "namespace_epoch": 2, "prompt": _offer()}

    (result,) = consent.check_point(root, boundary="test", transport_factory=Status)
    assert result.row is not None
    return result.row


@pytest.mark.asyncio
@pytest.mark.parametrize("next_login", [None, "b", "a"])
async def test_old_card_hidden_and_refused_before_signing(root, member, monkeypatch, next_login):
    _make_key(root)
    first = _queue(root)
    assert first.approval_id
    calls = _counted(monkeypatch)
    async with _http(root, monkeypatch) as client:
        typed = (await _row(client, first.approval_id))["typed_approval"]
        member(next_login)
        assert approvals.list_records(root=root) == []
        view = desktop_guard.status(root, can_answer=True, listed=set())
        assert not view.get("prompt_account_bound") and not view.get("orgs")
        if next_login == "a":
            other = _queue(root)
            assert other.approval_id != first.approval_id and other.digest != first.digest
        path = f"/v1/desktop/approvals/{first.approval_id}"
        for action, body in (
            ("deny", None),
            (
                "approve-operation",
                {
                    "operation": "guard_consent",
                    "request_digest": typed["request_digest"],
                    "disclosure_digest": typed["disclosure_digest"],
                },
            ),
        ):
            response = await client.post(f"{path}/{action}", json=body)
            assert response.status_code == 409, response.text
    assert calls["signer"] == 0 and not install_key.key_file(root).exists()
    assert consent.GuardConsentHost(root).sticky(TENANT) is None


def test_pending_without_key_and_legacy_revalidation(root, member):
    first = _queue(root)
    status = desktop_guard.status(root, can_answer=True, listed=set())
    assert status["prompt_account_bound"] is True
    assert status["orgs"][0]["prompt"]["approval_id"] is None
    host = consent.GuardConsentHost(root)
    with closing(sqlite3.connect(host.store.path, isolation_level=None)) as conn:
        conn.execute("ALTER TABLE prompts DROP COLUMN account_binding")
    assert host.pending() == []
    assert not desktop_guard.status(root, can_answer=True, listed=set()).get("orgs")
    with pytest.raises(consent.GuardConsentRefused):
        host.decline(TENANT, first.collection_rev, surface="cli", expected_digest=first.digest)
    assert _queue(root).account_binding
    assert not install_key.key_file(root).exists()


def test_identity_changes_during_claim_prevent_key_creation(root, member):
    first = _queue(root)
    host = consent.GuardConsentHost(root, transport=Mock(spec=consent.GuardTransport))
    result = host.accept(
        TENANT,
        first.collection_rev,
        capability=True,
        signature=None,
        source="tui",
        expected_digest=first.digest,
        after_claim=lambda: member("b"),
    )
    assert result.status == "failed" and result.code == "guard_signed_out"
    assert not install_key.key_file(root).exists()
    assert host.pending() == [] and host.consent(TENANT) is None


def test_org_off_withdraws_only_the_pending_offer(root, member):
    class Disabled(_ReadOnly):
        def guard_status(self, *args, **kwargs):
            return {"status": "org_off", "namespace_epoch": 2}

    _queue(root)
    assert not consent.check_point(root, boundary="test", transport_factory=Disabled)
    host = consent.GuardConsentHost(root)
    assert host.pending() == [] and host.sticky(TENANT) is None
    assert not install_key.key_file(root).exists()


def test_switch_during_status_cannot_reassign_offer(root, member):
    class RacingStatus(_ReadOnly):
        def guard_status(self, *args, **kwargs):
            member("b")
            return {"status": "consent_required", "namespace_epoch": 2, "prompt": _offer()}

    assert consent.check_point(root, boundary="test", transport_factory=RacingStatus) == []
    assert not consent.guard_consent_path(root).exists()


def test_membership_gap_requires_new_offer_but_refresh_keeps_card(root, member, monkeypatch):
    monkeypatch.setattr(consent_op, "file_mirror", lambda _, row, **kw: f"ap_card-{row.mirror_seq}")
    monkeypatch.setattr(consent_op, "mirror_state", lambda *_: "requested")
    monkeypatch.setattr(consent_op, "settle_mirror", lambda *_: None)
    first = _queue(root)
    _refresh(root, "a")
    assert _queue(root) == first and first.approval_id
    _refresh(root, "a", active=False)
    assert not consent.GuardConsentHost(root).pending()
    _refresh(root, "a")
    # Even if the next status GET fails, the prior offer cannot come back.
    assert not desktop_guard.status(root, can_answer=True, listed=set()).get("prompt_account_bound")
    assert not consent.GuardConsentHost(root).pending()
    new = _queue(root)
    assert new.approval_id != first.approval_id and new.digest != first.digest


def _inert_mirror(root, *, widened, legacy=False):
    host = consent.GuardConsentHost(root, mirror=False)
    wire = _offer(reason="widened", added_scopes=["task_time"]) if widened else _offer()
    offer = consent.ConsentOffer.from_wire(wire)
    row = host.offer(offer).row
    assert row is not None
    # A pre-existing synthetic mirror, no signing, key or decision path.
    row = replace(
        row, approval_id="ap_old-card", account_binding=None if legacy else row.account_binding
    )
    with closing(host.store.connect()) as conn:
        conn.execute("UPDATE prompts SET approval_id = ?", (row.approval_id,))
        if legacy:
            conn.execute("ALTER TABLE prompts DROP COLUMN account_binding")
    mirror = {
        "kind": consent_op.OP,
        "approval_id": row.approval_id,
        "request_id": consent_op._request_id(row),
        "state": approvals.STATE_DENIED,
        "requested_by": {"surface": "guard-host"},
        "machine": {"key_id": "fixture", "spki_fp": "fixture"},
        "what": {
            "anchor": {"key_id": "fixture", "spki_fp": "fixture"},
            consent_op.OP: consent_op._payload(row),
        },
    }
    return host, offer, row, mirror


@pytest.mark.parametrize("transition", ["upgrade", "relogin", "quarantine"])
@pytest.mark.parametrize("widened", [True, False])
def test_persisted_refusal_survives_replacement(root, member, monkeypatch, transition, widened):
    host, offer, row, mirror = _inert_mirror(root, widened=widened, legacy=transition == "upgrade")
    if transition == "relogin":
        member("a")
    if transition != "quarantine":
        assert not host.pending()
    monkeypatch.setattr(approvals, "_load_raw", lambda *a, **kw: mirror)
    for field, wrong in (
        ("approval_id", "another-card"),
        ("request_id", "another-request"),
        ("state", approvals.STATE_REQUESTED),
        ("what", {**mirror["what"], consent_op.OP: consent_op._payload(replace(row, reason="x"))}),
    ):
        with monkeypatch.context() as patch:
            patch.setitem(mirror, field, wrong)
            host.fold_desktop_answers()
            assert host.sticky(TENANT) is None and not host.declined_scopes(TENANT)
    if transition == "quarantine":
        assert row.account_binding
        host._quarantine_prompt(TENANT, row.account_binding)
    outcome = host.offer(offer)
    assert outcome.status == ("suppressed_declined_scopes" if widened else "suppressed_sticky")
    assert host.sticky(TENANT) == (None if widened else "declined")
    assert host.declined_scopes(TENANT) == ({"task_time"} if widened else set())
    assert not host.pending()


@pytest.mark.parametrize("transition", ["quarantine", "replace", "supersede"])
@pytest.mark.parametrize("winner", ["refusal", "retirement", "unreadable", "unrelated"])
def test_mirror_retirement_precedes_unlink(root, member, monkeypatch, transition, winner):
    host, offer, row, refused = _inert_mirror(root, widened=transition == "replace")
    requested = dict(refused, state=approvals.STATE_REQUESTED, audit=[])
    locked = []
    record_lock = approvals._record_lock

    @contextmanager
    def observe(approval_id, root):
        with record_lock(approval_id, root):
            # The desktop reader must still see the original link while the
            # record is arbitrated, not a replacement or a quarantined row.
            locked.append(host.prompt(TENANT, row.collection_rev))
            yield

    def snapshot(*args, **kwargs):
        # Inert before/after snapshots only. No actual answers, keys or routes.
        if not locked:
            return requested.copy()
        if winner == "unreadable":
            raise OSError("unreadable mirror")
        if winner == "unrelated":
            return dict(requested, request_id="unrelated")
        return refused.copy() if winner == "refusal" else requested.copy()

    written = Mock()
    monkeypatch.setattr(approvals, "_record_lock", observe)
    monkeypatch.setattr(approvals, "_load_raw", snapshot)
    monkeypatch.setattr(approvals, "_write_record", written)
    monkeypatch.setattr(approvals, "_audit", Mock())
    assert host.offer(offer).status == "duplicate"
    assert not locked and host.pending() == [row]
    replacement = (
        replace(offer, collection_rev=2)
        if transition == "supersede"
        else replace(offer, revocation_gen=1)
    )

    def apply():
        if transition == "quarantine":
            assert row.account_binding
            host._quarantine_prompt(TENANT, row.account_binding)
        else:
            host.offer(replacement)

    if winner in {"unreadable", "unrelated"}:
        with pytest.raises((OSError, approvals.MeshRefusal)):
            apply()
        assert host.pending() == [row]
        written.assert_not_called()
        return
    apply()
    assert locked == [row]
    if winner == "refusal":
        written.assert_not_called()
        assert host.offer(replacement).status == (
            "suppressed_declined_scopes" if row.widening else "suppressed_sticky"
        )
        assert not host.pending()
    else:
        written.assert_called_once()
        assert written.call_args.args[0]["state"] == approvals.STATE_WITHDRAWN
        assert not host.sticky(TENANT) and not host.declined_scopes(TENANT)
        if transition == "quarantine":
            assert not host.pending()
        else:
            (current,) = host.pending()
            assert (
                current.digest != row.digest
                and current.collection_rev == replacement.collection_rev
            )


@pytest.mark.parametrize(
    "switch_at", ["trace", "optional_get", "namespace_writer", "fallback_writer"]
)
@pytest.mark.parametrize("next_login", ["a", "b"])
def test_optional_recovery_cannot_rebind_or_reset_after_switch(
    root, member, monkeypatch, switch_at, next_login
):
    _queue(root)
    host = consent.GuardConsentHost(root)
    with closing(host.store.connect()) as conn:
        conn.execute("INSERT INTO consents VALUES (?, 1, '[]', 1, 'live')", (TENANT,))
        conn.execute(
            "INSERT INTO guard_active_grants VALUES (?, 2, ?, 'original', 1)",
            (TENANT, consent.OFFER_WORK_SAFETY_V1),
        )
        conn.execute(
            "INSERT INTO guard_optional_declined (tenant, namespace_epoch, card_key, state, at)"
            " VALUES (?, 2, ?, 'withdraw_pending', 1)",
            (TENANT, consent.OFFER_WORK_SAFETY_V1),
        )

    class Stale(Exception):
        code = "guard_binding_stale"
        status_code = 409

    class Client(_ReadOnly):
        reads = 0
        sends = 0

        def guard_ingest_traces(self, envelope):
            self.sends += 1
            if switch_at == "trace":
                member(next_login)
            raise Stale()

        def guard_status(self, *args, **kwargs):
            self.reads += 1
            if switch_at == "optional_get":
                member(next_login)
            if switch_at == "fallback_writer":
                raise OSError("offline")
            return {"status": "sharing", "namespace_epoch": 3}

    client = Client()
    uploader = work_runtime.WorkV2Uploader(root, transport_factory=lambda: (client, "a"))
    # No keys or ingest endpoint: isolate the real flush/recovery loop after
    # preparation, substituting a pre-built inert trace and a stale reply.
    monkeypatch.setattr(work_runtime.GuardV2Queue, "exists", lambda _: True)
    monkeypatch.setattr(
        work_runtime, "read_observability_enrichment", lambda *_, on_status=None: False
    )
    monkeypatch.setattr(uploader, "_prepare_event_chunk", lambda **kw: {"status": "empty"})
    trace = {"work_safety_v1": {"grant_gen": "original"}}
    chunk = {
        "status": "ready",
        "namespace_epoch": 2,
        "rows": [],
        "envelope": {"payload": {"traces": [trace]}},
    }
    monkeypatch.setattr(uploader, "_prepare_trace_chunk", lambda **kw: chunk)
    if switch_at.endswith("_writer"):
        # A second writer (e.g. delayed mirror filing) spans the GET and the
        # last pre-reservation login check. Switch only when SQLite sees BEGIN.
        waiting = threading.Event()
        connect = consent.GuardConsentStore.connect

        def watched(store):
            conn = connect(store)
            conn.set_trace_callback(
                lambda sql: waiting.set() if client.reads and sql == "BEGIN IMMEDIATE" else None
            )
            return conn

        with ThreadPoolExecutor(max_workers=1) as pool, closing(host.store.connect()) as writer:
            writer.execute("BEGIN IMMEDIATE")
            monkeypatch.setattr(consent.GuardConsentStore, "connect", watched)
            future = pool.submit(uploader.flush_destination, "a", TENANT, "fixture")
            assert waiting.wait(5)
            member(next_login)
            writer.execute("ROLLBACK")
            report = future.result()
    else:
        report = uploader.flush_destination("a", TENANT, "fixture")
    assert report.skipped == "account_mismatch" and client.sends == 1
    assert client.reads == (0 if switch_at == "trace" else 1)
    assert host.observed_namespace_epoch() == 2
    assert not host.namespace_reset_pending()
    with closing(host.store.connect()) as conn:
        assert conn.execute("SELECT state FROM consents").fetchone()[0] == "live"
        assert conn.execute("SELECT grant_gen FROM guard_active_grants").fetchone()[0] == "original"
        state = conn.execute("SELECT state FROM guard_optional_declined").fetchone()
        assert state[0] == "withdraw_pending"
