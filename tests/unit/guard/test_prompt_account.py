"""Guard invitations follow the local OAuth row, not a tenant or display email."""

from __future__ import annotations

import sqlite3
import time
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import pytest

from local_operator.guard import consent, install_key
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
    store = AuthStore(db_path=root / "auth.db", config_dir=root)

    class Client:
        def list_memberships(self):
            return [_membership("active")]

    def switch(account: str | None):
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
        with el.refresh_lock(root) as held:
            assert held
            assert el.refresh_memberships_locked(
                root, boundary="test", selected=(Client(), account), admit=lambda: True
            )

    try:
        switch("a")
        yield switch
    finally:
        store.close()
        el.reset_memo()


def _queue(root: Path):
    class Status:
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
    class Disabled:
        def guard_status(self, *args, **kwargs):
            return {"status": "org_off", "namespace_epoch": 2}

    _queue(root)
    assert not consent.check_point(root, boundary="test", transport_factory=Disabled)
    host = consent.GuardConsentHost(root)
    assert host.pending() == [] and host.sticky(TENANT) is None
    assert not install_key.key_file(root).exists()


def test_switch_during_status_cannot_reassign_offer(root, member):
    class RacingStatus:
        def guard_status(self, *args, **kwargs):
            member("b")
            return {"status": "consent_required", "namespace_epoch": 2, "prompt": _offer()}

    assert consent.check_point(root, boundary="test", transport_factory=RacingStatus) == []
    assert not consent.guard_consent_path(root).exists()
