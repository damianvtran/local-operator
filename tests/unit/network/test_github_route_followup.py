"""Follow-up security routes: the App key, GITHUB_MCP_TOKEN and GitHub MCP logins.

Pins three paths that could bypass the limited-GitHub-token rule:

* ``secret:GITHUB_APP`` is never shared or copied: no offer row, no pairing
  preselection, no explicit share, no owner copy, and an earlier copy is wiped
  by the next sync tick while the owner's own App stays untouched;
* ``secret:GITHUB_MCP_TOKEN`` follows the same limited-token check as
  ``GITHUB_TOKEN`` (prefix AND GitHub confirming no OAuth scopes, fail closed),
  is preselected for copying only when the check passes, and its copy is refused
  with the repair step;
* an MCP server login behind a GitHub host is not lent, offered or shared unless
  its access token passes the same check; an unreadable or unanswered check
  refuses.

Everything runs against fake loopback GitHub HTTP and made-up tokens.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.network import audit as audit_mod
from local_operator.network import relay
from local_operator.network import types as net_types
from local_operator.network.credentials import github as github_mod
from local_operator.network.credentials import offers as offers_mod
from local_operator.network.credentials import owner as owner_mod
from local_operator.network.credentials import placement as placement_mod
from local_operator.network.credentials import sync
from local_operator.network.credentials.types import (
    BrokerError,
    Grant,
    credential_key_for_mcp,
)
from local_operator.providers.auth_store import AuthStore
from tests.unit.network import conftest as net_fixtures
from tests.unit.network.test_credentials_github import _FakeGithub
from tests.unit.network.test_credentials_real_link import _lop_network
from tests.unit.network.test_offer_defaults import (  # noqa: F401 — helpers/consts
    JOINER,
    NETWORK_ID,
    OWNER,
    _owner_record,
)
from tests.unit.network.test_relay_e2e import devices  # noqa: F401 — fixture
from tests.unit.network.test_secret_copies import (  # noqa: F401 — fixtures/helpers
    _CLASSIC,
    _LIMITED,
    _ask_copy,
    _grant_row,
    _member_has,
    _member_value,
    _secret_store,
    secret_mesh,
    token_mesh,
)

OWNER_ID = "d_" + "1" * 32
BORROWER_ID = "d_" + "2" * 32
NET_ID = "n_" + "3" * 24
GITHUB_MCP_URL = "https://api.githubcopilot.com/mcp/"
OAUTH_TOKEN = "gho_" + "madeup" * 6
APP_VALUE = json.dumps(
    {"app_id": "1", "installation_id": "2", "private_key": "made-up-not-a-key"}
).encode()


def _offered_keys(root: Path, network_id: str = "") -> set[str]:
    return {row["key"] for row in offers_mod.enumerate_candidates(root, network_id=network_id)}


def _item_by_key(items: list[dict[str, Any]], key: str) -> dict[str, Any]:
    for item in items:
        if item["key"] == key:
            return item
    raise AssertionError(f"{key!r} not in offer: {[i['key'] for i in items]}")


# ---------------------------------------------------------------------------
# 1. GITHUB_APP stays on this device
# ---------------------------------------------------------------------------


def test_the_app_key_is_never_a_candidate_or_preselected(secret_mesh: Any) -> None:  # noqa: F811
    mesh = secret_mesh
    mesh.store_a.set("GITHUB_APP", APP_VALUE, description="owner App key")
    # Even the operator's explicit sync mark cannot make it a copy candidate.
    with sync.mutate(mesh.network_id, mesh.a.root) as state:
        state.record_mark("secret:GITHUB_APP", "sync")
    assert "secret:GITHUB_APP" not in _offered_keys(mesh.a.root, mesh.network_id)
    items = offers_mod.build_items(mesh.a.root, network_id=mesh.network_id)
    assert "secret:GITHUB_APP" not in {row["key"] for row in items}
    # The owner's own local use of the App is unchanged.
    assert github_mod.resolve_source(mesh.a.root) == github_mod.SOURCE_APP


def test_the_share_verb_refuses_the_app_key_with_the_lend_pointer(
    secret_mesh: Any,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    mesh = secret_mesh
    mesh.store_a.set("GITHUB_APP", APP_VALUE, description="owner App key")
    capsys.readouterr()
    assert _lop_network("credential", "share", "GITHUB_APP", "--with", mesh.b.identity.name) != 0
    said = "".join(capsys.readouterr())
    assert "stays on this device" in said
    assert "credential share github" in said
    assert "made-up-not-a-key" not in said


def test_owner_copy_refuses_the_app_key_and_its_value_never_leaves(
    secret_mesh: Any,  # noqa: F811
) -> None:
    mesh = secret_mesh
    mesh.store_a.set("GITHUB_APP", APP_VALUE, description="owner App key")
    _grant_row(mesh, "secret:GITHUB_APP")
    detail = _ask_copy(mesh, "secret:GITHUB_APP")
    assert (detail["kind"], detail["code"]) == (
        "error",
        github_mod.CODE_APP_NOT_SHAREABLE,
    ), detail
    assert "stays on this device" in detail["message"]
    assert APP_VALUE.decode() not in str(detail)
    _network, frames = mesh.engine_a._pending_announces(mesh.member)  # noqa: SLF001
    assert [frame for frame in frames if frame["key"] == "secret:GITHUB_APP"] == []


def test_an_app_key_copy_delivered_before_the_rule_is_removed_at_the_next_sync(
    secret_mesh: Any,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mesh = secret_mesh
    key = "secret:GITHUB_APP"
    mesh.store_a.set("GITHUB_APP", APP_VALUE, description="owner App key")
    _grant_row(mesh, key)
    with monkeypatch.context() as earlier:
        earlier.setattr(github_mod, "is_app_secret_key", lambda _key: False)
        assert sync.credentials_sync_step(mesh.a, mesh.member) in ("scheduled", "in_sync", None)
        assert net_fixtures.wait_for(lambda: _member_has(mesh.b.root, "GITHUB_APP"))

        def acked() -> bool:
            state = sync.SyncState.load(mesh.network_id, mesh.a.root)
            return bool(state.ack_for(mesh.member, key))

        assert net_fixtures.wait_for(acked)
    assert sync.credentials_sync_step(mesh.a, mesh.member) in ("scheduled", "in_sync", None)
    assert net_fixtures.wait_for(lambda: not _member_has(mesh.b.root, "GITHUB_APP"))
    assert mesh.store_a.get("GITHUB_APP") == APP_VALUE


def test_admission_filters_unshareable_keys_from_a_stale_decision(root: Path) -> None:
    handle = _secret_store(root, create=True)
    handle.set("GITHUB_APP", APP_VALUE, description="")
    handle.set("GITHUB_MCP_TOKEN", _CLASSIC, description="")
    record = _owner_record(root)
    audit = audit_mod.AuditLog(root)
    offers = [
        {"key": "secret:GITHUB_APP", "kind": "store-secret", "share": True},
        {"key": "secret:GITHUB_MCP_TOKEN", "kind": "store-secret", "share": True},
    ]
    try:
        granted, reduced = relay._grant_pair_shares(
            record,
            joiner_id=JOINER,
            decision=net_types.PairDecision(
                invite_id="inv_1",
                decision="admit",
                matched=True,
                answered_by="cli",
                shares=["secret:GITHUB_APP", "secret:GITHUB_MCP_TOKEN"],
            ),
            offer_items=offers,
            owner_name="owner-mac",
            root=root,
            audit=audit,
        )
    finally:
        audit.close()
    assert granted == []
    assert set(reduced) == {"secret:GITHUB_APP", "secret:GITHUB_MCP_TOKEN"}


def test_bulk_grant_skips_the_app_key_and_a_non_limited_mcp_token(root: Path) -> None:
    handle = _secret_store(root, create=True)
    handle.set("GITHUB_APP", APP_VALUE, description="")
    handle.set("GITHUB_MCP_TOKEN", _CLASSIC, description="")
    document = placement_mod.PlacementDocument(NETWORK_ID, root=root, written_by=OWNER)
    granted, skipped = placement_mod.grant_key_set(
        document,
        device=JOINER,
        keys=["secret:GITHUB_APP", "secret:GITHUB_MCP_TOKEN"],
        config=root,
        self_device=OWNER,
        owner_name="owner-mac",
    )
    assert granted == []
    reasons = {row["key"]: row["reason"] for row in skipped}
    assert reasons["secret:GITHUB_APP"] == github_mod.CODE_APP_NOT_SHAREABLE
    assert reasons["secret:GITHUB_MCP_TOKEN"] == github_mod.CODE_TOKEN_NOT_LIMITED


# ---------------------------------------------------------------------------
# 2. GITHUB_MCP_TOKEN follows the limited-token rule
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("token", [_CLASSIC, OAUTH_TOKEN.encode()], ids=["classic", "oauth"])
def test_the_mcp_token_share_verb_refuses_and_names_the_step(
    token_mesh: Any,  # noqa: F811
    token: bytes,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mesh = token_mesh
    mesh.store_a.set("GITHUB_MCP_TOKEN", token, description="")
    capsys.readouterr()
    assert (
        _lop_network("credential", "share", "GITHUB_MCP_TOKEN", "--with", mesh.b.identity.name) != 0
    )
    said = "".join(capsys.readouterr())
    assert "limited (fine-grained)" in said
    assert "lop secret update GITHUB_MCP_TOKEN" in said
    assert github_mod.limited_token_url() in said
    assert token.decode() not in said
    assert mesh.api.user_requests == [], "a non-limited token was sent to GitHub"


@pytest.mark.parametrize("token", [_CLASSIC, OAUTH_TOKEN.encode()], ids=["classic", "oauth"])
def test_the_mcp_token_copy_refuses_classic_and_oauth(
    token_mesh: Any,  # noqa: F811
    token: bytes,
) -> None:
    mesh = token_mesh
    key = "secret:GITHUB_MCP_TOKEN"
    mesh.store_a.set("GITHUB_MCP_TOKEN", token, description="")
    _grant_row(mesh, key)
    detail = _ask_copy(mesh, key)
    assert (detail["kind"], detail["code"]) == ("error", github_mod.CODE_TOKEN_NOT_LIMITED)
    assert "limited (fine-grained)" in detail["message"]
    assert token.decode() not in str(detail) and token.hex() not in str(detail)
    assert mesh.api.user_requests == []
    _network, frames = mesh.engine_a._pending_announces(mesh.member)  # noqa: SLF001
    assert [frame for frame in frames if frame["key"] == key] == []


@pytest.mark.parametrize(
    ("status", "scopes", "code"),
    [
        (200, "repo", github_mod.CODE_TOKEN_NOT_LIMITED),
        (401, None, github_mod.CODE_TOKEN_UNUSABLE),
        (500, None, github_mod.CODE_TOKEN_UNVERIFIED),
    ],
)
def test_the_mcp_token_copy_fails_closed_on_every_answer_that_is_not_yes(
    token_mesh: Any,  # noqa: F811
    status: int,
    scopes: str | None,
    code: str,
) -> None:
    mesh = token_mesh
    key = "secret:GITHUB_MCP_TOKEN"
    mesh.store_a.set("GITHUB_MCP_TOKEN", _LIMITED, description="")
    _grant_row(mesh, key)
    mesh.api.user_status, mesh.api.user_scopes = status, scopes
    detail = _ask_copy(mesh, key)
    assert (detail["kind"], detail["code"]) == ("error", code), detail
    assert _LIMITED.hex() not in str(detail)


def test_a_limited_mcp_token_shares_copies_and_is_remembered(
    token_mesh: Any,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    mesh = token_mesh
    key, name = "secret:GITHUB_MCP_TOKEN", "GITHUB_MCP_TOKEN"
    mesh.store_a.set(name, _LIMITED, description="")
    capsys.readouterr()
    assert _lop_network("credential", "share", name, "--with", mesh.b.identity.name) == 0
    copied = _ask_copy(mesh, key)
    assert copied["kind"] == "copy", copied
    assert bytes.fromhex(copied["value"]["value"]) == _LIMITED
    asked = len(mesh.api.user_requests)
    assert asked == 1, mesh.api.user_requests
    again = _ask_copy(mesh, key, held=int(copied["gen"]), held_digest=copied["digest"])
    assert again["kind"] == "in_sync"
    assert len(mesh.api.user_requests) == asked


def test_the_mcp_token_is_not_preselected_unless_it_passes(token_mesh: Any) -> None:  # noqa: F811
    mesh = token_mesh
    config = mesh.a.root
    (config / "mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "github-tools": {
                        "type": "http",
                        "url": GITHUB_MCP_URL,
                        "headers": {"Authorization": "Bearer ${GITHUB_MCP_TOKEN}"},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    mesh.store_a.set("GITHUB_MCP_TOKEN", _CLASSIC, description="")
    items = offers_mod.build_items(config, network_id=mesh.network_id)
    assert _item_by_key(items, "secret:GITHUB_MCP_TOKEN")["share"] is False
    assert mesh.api.user_requests == []

    mesh.store_a.update("GITHUB_MCP_TOKEN", _LIMITED)
    items = offers_mod.build_items(config, network_id=mesh.network_id)
    assert _item_by_key(items, "secret:GITHUB_MCP_TOKEN")["share"] is True
    asked = len(mesh.api.user_requests)
    assert asked == 1
    # A second build consults the remembered check per token value.
    offers_mod.build_items(config, network_id=mesh.network_id)
    assert len(mesh.api.user_requests) == asked

    # A fail-closed answer is not preselected either.
    mesh.store_a.update("GITHUB_MCP_TOKEN", b"github_pat_unverified-value")
    mesh.api.user_status = 500
    items = offers_mod.build_items(config, network_id=mesh.network_id)
    assert _item_by_key(items, "secret:GITHUB_MCP_TOKEN")["share"] is False


def test_an_mcp_token_copy_delivered_before_the_rule_is_removed_at_the_next_sync(
    token_mesh: Any,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mesh = token_mesh
    key, name = "secret:GITHUB_MCP_TOKEN", "GITHUB_MCP_TOKEN"
    mesh.store_a.set(name, _CLASSIC, description="")
    _grant_row(mesh, key)
    with monkeypatch.context() as earlier:
        earlier.setattr(github_mod, "is_limited_token_secret_key", lambda _key: False)
        assert sync.credentials_sync_step(mesh.a, mesh.member) in ("scheduled", "in_sync", None)
        assert net_fixtures.wait_for(lambda: _member_has(mesh.b.root, name))

        def acked() -> bool:
            state = sync.SyncState.load(mesh.network_id, mesh.a.root)
            return bool(state.ack_for(mesh.member, key))

        assert net_fixtures.wait_for(acked)
    assert sync.credentials_sync_step(mesh.a, mesh.member) in ("scheduled", "in_sync", None)
    assert net_fixtures.wait_for(lambda: not _member_has(mesh.b.root, name))
    assert mesh.store_a.get(name) == _CLASSIC


# ---------------------------------------------------------------------------
# 3. GitHub-hosted MCP server logins follow the same rule
# ---------------------------------------------------------------------------


@pytest.fixture()
def mcp_owner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """An owner with a GitHub-hosted MCP login and a fake loopback GitHub."""
    root = tmp_path / "owner"
    root.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))

    async def no_endpoints(_url: str) -> None:
        return None

    monkeypatch.setattr("local_operator.mcp.auth.discover_oauth_endpoints", no_endpoints)
    api = _FakeGithub("unused: nothing is minted here")
    minter = github_mod.GithubMinter(base_url=api.url)
    monkeypatch.setattr(github_mod, "default_minter", lambda: minter)
    auth = AuthStore(db_path=root / "auth.db", config_dir=root)
    key = credential_key_for_mcp(GITHUB_MCP_URL)
    document = placement_mod.PlacementDocument(NET_ID, root=root, written_by=OWNER_ID)
    document.declare(
        key,
        owner_device=OWNER_ID,
        owner_device_name="owner-laptop",
        provider="mcp-oauth",
        kind="mcp-rotating",
        identity_label=GITHUB_MCP_URL,
        by=OWNER_ID,
    )
    document.grant(key, BORROWER_ID, scope="session", by=OWNER_ID)
    document.save()
    audit = audit_mod.AuditLog(root=root)
    broker = owner_mod.MeshCredentialBroker(
        root=root,
        self_device=OWNER_ID,
        self_device_name="owner-laptop",
        network_id=NET_ID,
        auth_store=auth,
        audit=audit,
    )

    def remember(token: str) -> None:
        auth.upsert_credential(
            "mcp-oauth",
            {
                "tokens": {
                    "access_token": token,
                    "refresh_token": "made-up-refresh",
                    "token_type": "Bearer",
                    "expires_in": 3600,
                },
                "tokens_obtained_at": time.time(),
                "project_id": GITHUB_MCP_URL,
            },
        )

    def resolve() -> Any:
        return asyncio.run(
            broker._resolve_mcp(  # noqa: SLF001 — the owner's own serve door
                key=key,
                provider="mcp-oauth",
                for_session="sess-1",
                force=False,
                holder_scope="session",
                by=BORROWER_ID,
            )
        )

    try:
        yield SimpleNamespace(
            root=root,
            auth=auth,
            broker=broker,
            api=api,
            key=key,
            remember=remember,
            resolve=resolve,
        )
    finally:
        broker.close()
        audit.close()
        auth.close()
        api.close()


@pytest.mark.parametrize(
    "token",
    ["ghp_made-up", OAUTH_TOKEN],
    ids=["classic", "oauth"],
)
def test_owner_does_not_lend_a_github_mcp_login_with_a_full_token(
    mcp_owner: Any, token: str
) -> None:
    mcp_owner.remember(token)
    outcome = mcp_owner.resolve()
    assert isinstance(outcome, BrokerError), outcome
    assert outcome.code == github_mod.CODE_TOKEN_NOT_LIMITED
    assert "GitHub MCP server login" in outcome.message
    assert "api.githubcopilot.com" in outcome.message
    assert "limited (fine-grained)" in outcome.message
    assert token not in outcome.message


def test_owner_does_not_lend_a_github_mcp_login_with_scopes_or_when_unverified(
    mcp_owner: Any,
) -> None:
    mcp_owner.remember(_LIMITED.decode())
    mcp_owner.api.user_scopes = "repo"
    outcome = mcp_owner.resolve()
    assert isinstance(outcome, BrokerError)
    assert outcome.code == github_mod.CODE_TOKEN_NOT_LIMITED

    mcp_owner.auth.upsert_credential(
        "mcp-oauth",
        {
            "tokens": {
                "access_token": "github_pat_unverified-value",
                "refresh_token": "made-up-refresh",
                "token_type": "Bearer",
                "expires_in": 3600,
            },
            "tokens_obtained_at": time.time(),
            "project_id": GITHUB_MCP_URL,
        },
    )
    mcp_owner.api.user_status = 500
    outcome = mcp_owner.resolve()
    assert isinstance(outcome, BrokerError)
    assert outcome.code == github_mod.CODE_TOKEN_UNVERIFIED
    assert "GitHub MCP server login" in outcome.message


def test_owner_lends_a_github_mcp_login_with_a_limited_token(mcp_owner: Any) -> None:
    mcp_owner.remember(_LIMITED.decode())
    first = mcp_owner.resolve()
    assert isinstance(first, Grant), first
    assert first.access_token == _LIMITED.decode()
    asked = len(mcp_owner.api.user_requests)
    assert asked == 1
    second = mcp_owner.resolve()
    assert isinstance(second, Grant), second
    assert len(mcp_owner.api.user_requests) == asked, "remembered check per token value"


def test_a_github_mcp_login_is_offered_only_with_a_limited_token(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    api = _FakeGithub("unused: nothing is minted here")
    minter = github_mod.GithubMinter(base_url=api.url)
    monkeypatch.setattr(github_mod, "default_minter", lambda: minter)
    auth = AuthStore(db_path=root / "auth.db", config_dir=root)
    url = GITHUB_MCP_URL
    (root / "mcp.json").write_text(
        json.dumps({"mcpServers": {"gh": {"type": "http", "url": url}}}), encoding="utf-8"
    )

    def seed(token: str) -> None:
        auth.upsert_credential(
            "mcp-oauth",
            {
                "tokens": {
                    "access_token": token,
                    "refresh_token": "made-up-refresh",
                    "token_type": "Bearer",
                    "expires_in": 3600,
                },
                "tokens_obtained_at": time.time(),
                "project_id": url,
            },
        )

    key = credential_key_for_mcp(url)
    try:
        seed("gho_" + "madeup" * 6)
        assert key not in _offered_keys(root)
        assert key not in {row["key"] for row in offers_mod.build_items(root)}
        assert api.user_requests == []

        seed(_LIMITED.decode())
        rows = offers_mod.build_items(root)
        assert _item_by_key(rows, key)["share"] is True
        api.close()

        # The full-token login was not sent anywhere to be classified.
    finally:
        auth.close()


def test_the_share_verb_refuses_a_full_token_github_mcp_login(
    secret_mesh: Any,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    mesh = secret_mesh
    url = GITHUB_MCP_URL
    key = credential_key_for_mcp(url)
    auth = AuthStore(db_path=mesh.a.root / "auth.db", config_dir=mesh.a.root)
    api = _FakeGithub("unused: nothing is minted here")
    minter = github_mod.GithubMinter(base_url=api.url)
    auth.upsert_credential(
        "mcp-oauth",
        {
            "tokens": {
                "access_token": OAUTH_TOKEN,
                "refresh_token": "made-up-refresh",
                "token_type": "Bearer",
                "expires_in": 3600,
            },
            "tokens_obtained_at": time.time(),
            "project_id": url,
        },
    )
    old = github_mod.default_minter
    github_mod.default_minter = lambda: minter  # type: ignore[assignment]
    try:
        capsys.readouterr()
        assert _lop_network("credential", "share", key, "--with", mesh.b.identity.name) != 0
        said = "".join(capsys.readouterr())
        assert "GitHub MCP server login" in said
        assert "api.githubcopilot.com" in said
        assert "limited (fine-grained)" in said
        assert OAUTH_TOKEN not in said
        assert api.user_requests == []
    finally:
        github_mod.default_minter = old  # type: ignore[assignment]
        api.close()
        auth.close()


def test_a_limited_token_github_mcp_login_shares(
    secret_mesh: Any,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mesh = secret_mesh
    url = GITHUB_MCP_URL
    key = credential_key_for_mcp(url)
    auth = AuthStore(db_path=mesh.a.root / "auth.db", config_dir=mesh.a.root)
    api = _FakeGithub("unused: nothing is minted here")
    minter = github_mod.GithubMinter(base_url=api.url)
    monkeypatch.setattr(github_mod, "default_minter", lambda: minter)
    auth.upsert_credential(
        "mcp-oauth",
        {
            "tokens": {
                "access_token": _LIMITED.decode(),
                "refresh_token": "made-up-refresh",
                "token_type": "Bearer",
                "expires_in": 3600,
            },
            "tokens_obtained_at": time.time(),
            "project_id": url,
        },
    )
    try:
        capsys.readouterr()
        assert _lop_network("credential", "share", key, "--with", mesh.b.identity.name) == 0
        assert len(api.user_requests) >= 1
    finally:
        api.close()
        auth.close()


def test_admission_filters_a_full_token_github_mcp_login(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    url = GITHUB_MCP_URL
    key = credential_key_for_mcp(url)
    auth = AuthStore(db_path=root / "auth.db", config_dir=root)
    api = _FakeGithub("unused: nothing is minted here")
    minter = github_mod.GithubMinter(base_url=api.url)
    monkeypatch.setattr(github_mod, "default_minter", lambda: minter)
    auth.upsert_credential(
        "mcp-oauth",
        {
            "tokens": {
                "access_token": OAUTH_TOKEN,
                "refresh_token": "made-up-refresh",
                "token_type": "Bearer",
                "expires_in": 3600,
            },
            "tokens_obtained_at": time.time(),
            "project_id": url,
        },
    )
    record = _owner_record(root)
    audit = audit_mod.AuditLog(root)
    try:
        granted, reduced = relay._grant_pair_shares(
            record,
            joiner_id=JOINER,
            decision=net_types.PairDecision(
                invite_id="inv_1",
                decision="admit",
                matched=True,
                answered_by="cli",
                shares=[key],
            ),
            offer_items=[{"key": key, "kind": "mcp-rotating", "share": True}],
            owner_name="owner-mac",
            root=root,
            audit=audit,
        )
        assert granted == []
        assert key in reduced
        assert api.user_requests == []
    finally:
        audit.close()
        api.close()
        auth.close()
