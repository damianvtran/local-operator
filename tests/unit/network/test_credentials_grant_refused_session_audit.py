"""Audit attribution for owner-side credential grant refusals.

``grant()`` parses ``for_session`` before it authorises anything. Refusals used
to lose that value on the way through ``_refuse``: the requester's session was
on ``credential.report`` and ``credential.grant``, but absent from
``credential.grant_refused``. These tests pin the audit-only attribution and
keep non-grant ``_refuse`` callers' row shape unchanged.
"""

from __future__ import annotations

import time
from typing import Any

import pytest

from local_operator.network import audit as audit_mod
from local_operator.network.credentials import owner as owner_mod
from local_operator.network.credentials import placement as placement_mod
from local_operator.network.credentials.types import (
    PEER_BROKER_OP,
    credential_key_for_mcp,
)
from local_operator.providers.auth_store import AuthStore
from tests.unit.network.test_credentials_owner import (  # noqa: F401
    BORROWER_DEVICE,
    BORROWER_TWO,
    OWNER_DEVICE,
    STUB_PROVIDER,
    _ask_grant,
    _Link,
    idp,
    stub_provider,
)

OWNER = "d_" + "1" * 32
BORROWER = "d_" + "2" * 32
NETWORK = "n_" + "3" * 24
MCP_URL = "https://mcp.example.test/mcp"


@pytest.fixture()
def owner(tmp_path: Any, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> Any:
    """An owner device with an expired provider row, its own auth db and audit log."""
    _stub_provider = request.getfixturevalue("stub_provider")
    root = tmp_path / "owner"
    root.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    auth = AuthStore(config_dir=root)
    auth.upsert_credential(
        _stub_provider,
        {
            "access": "access-0",
            "expires": int(time.time() * 1000) - 60_000,
            "refresh": "refresh-0",
            "email": "owner@example.test",
        },
    )
    document = placement_mod.PlacementDocument("n_owner", root=root, written_by=OWNER_DEVICE)
    document.declare(
        STUB_PROVIDER,
        owner_device=OWNER_DEVICE,
        owner_device_name="owner-laptop",
        provider=STUB_PROVIDER,
        identity_label="owner@example.test",
        by=OWNER_DEVICE,
    )
    document.grant(STUB_PROVIDER, BORROWER_DEVICE, scope="session", by=OWNER_DEVICE)
    document.grant(STUB_PROVIDER, BORROWER_TWO, scope="session", by=OWNER_DEVICE)
    document.save()
    audit = audit_mod.AuditLog(root=root)
    broker = owner_mod.MeshCredentialBroker(
        root=root,
        self_device=OWNER_DEVICE,
        self_device_name="owner-laptop",
        network_id="n_owner",
        auth_store=auth,
        audit=audit,
    )
    try:
        yield type(
            "Owner",
            (),
            {
                "root": root,
                "auth": auth,
                "broker": broker,
                "document": document,
                "audit": audit,
            },
        )
    finally:
        broker.close()
        audit.close()
        auth.close()


def _mcp_broker(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Build the expired-MCP owner fixture used by the grant() refusal path."""
    root = tmp_path / "mcp-owner"
    root.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))

    async def no_endpoints(_url: str) -> None:
        return None

    monkeypatch.setattr("local_operator.mcp.auth.discover_oauth_endpoints", no_endpoints)
    auth = AuthStore(config_dir=root)
    key = credential_key_for_mcp(MCP_URL)
    auth.upsert_credential(
        "mcp-oauth",
        {
            "tokens": {
                "access_token": "-".join(("syn", "grant", "access")),
                "refresh_token": "-".join(("syn", "grant", "refresh")),
                "token_type": "Bearer",
                "expires_in": 3600,
            },
            "tokens_obtained_at": time.time() - 7200,
            "project_id": MCP_URL,
        },
    )
    document = placement_mod.PlacementDocument(NETWORK, root=root, written_by=OWNER)
    document.declare(
        key,
        owner_device=OWNER,
        owner_device_name="owner-laptop",
        provider="mcp-oauth",
        kind="mcp-rotating",
        identity_label=MCP_URL,
        by=OWNER,
    )
    document.grant(key, BORROWER, scope="session", by=OWNER)
    document.save()
    audit = audit_mod.AuditLog(root=root)
    broker = owner_mod.MeshCredentialBroker(
        root=root,
        self_device=OWNER,
        self_device_name="owner-laptop",
        network_id=NETWORK,
        auth_store=auth,
        audit=audit,
    )

    def cleanup() -> None:
        broker.close()
        audit.close()
        auth.close()

    return (
        type(
            "McpOwner",
            (),
            {"root": root, "auth": auth, "broker": broker, "audit": audit, "key": key},
        ),
        cleanup,
    )


def _last(rows: list[dict[str, Any]], event: str) -> dict[str, Any]:
    matches = [row for row in rows if row.get("event") == event]
    assert matches, (event, rows)
    return matches[-1]


def test_mcp_interactive_required_grant_audit_records_requesting_session(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real grant() refusal carries the session on both report and refusal rows."""
    mcp_owner, cleanup = _mcp_broker(tmp_path, monkeypatch)
    try:
        session = "sess-mcp-refusal-1"
        link = type(
            "Link",
            (),
            {"device_id": BORROWER, "network_id": NETWORK, "epoch": 1},
        )()
        frame = {
            "op": PEER_BROKER_OP,
            "req": 1,
            "kind": "grant",
            "key": mcp_owner.key,
            "provider": "mcp-oauth",
            "from_device": BORROWER,
            "from_device_name": BORROWER[-4:],
            "for_session": session,
            "model_id": "stub-model",
            "force_refresh": False,
        }
        reply = mcp_owner.broker.on_broker(link, frame)
        assert reply["op"] == "ack", reply
        assert reply["detail"]["code"] == "interactive_required", reply

        mcp_owner.audit.flush()
        rows = mcp_owner.audit.tail(200)
        report = _last(rows, "credential.report")
        refused = _last(rows, "credential.grant_refused")
        assert report.get("session_id") == session, report
        assert refused.get("session_id") == session, refused
        assert refused["detail"]["code"] == "interactive_required"
        assert refused["detail"]["sub"] == BORROWER
    finally:
        cleanup()


def test_not_a_holder_grant_refusal_audit_records_requesting_session(owner: Any) -> None:
    """The other grant() refusal path (not_a_holder) also names the session."""
    session = "sess-refused-2"
    stranger = "d_" + "9" * 32
    detail = _ask_grant(owner, stranger, session=session)
    assert detail["code"] == "not_a_holder", detail

    owner.audit.flush()
    refused = _last(owner.audit.tail(200), "credential.grant_refused")
    assert refused.get("session_id") == session, refused
    assert refused["detail"]["code"] == "not_a_holder"
    assert refused["detail"]["sub"] == stranger


def test_grant_audit_keeps_requesting_session_id(owner: Any) -> None:
    """A successful grant already attributes the session; keep it unchanged."""
    session = "sess-grant-3"
    detail = _ask_grant(owner, BORROWER_DEVICE, session=session)
    assert detail["kind"] == "grant", detail

    owner.audit.flush()
    grant = _last(owner.audit.tail(200), "credential.grant")
    assert grant.get("session_id") == session, grant


def test_non_grant_refusal_without_session_keeps_existing_audit_shape(owner: Any) -> None:
    """Callers outside grant() do not gain a session_id field."""
    link = _Link(BORROWER_DEVICE)
    owner.broker.refresh_take(link, {"key": STUB_PROVIDER, "provider": STUB_PROVIDER})

    owner.audit.flush()
    refused = _last(owner.audit.tail(200), "credential.grant_refused")
    assert "session_id" not in refused, refused
    assert refused["detail"]["sub"] == BORROWER_DEVICE
