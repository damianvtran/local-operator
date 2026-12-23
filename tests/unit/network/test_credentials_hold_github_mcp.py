"""GitHub and MCP logins ride the offline hold too, and still die at once on a panic.

THE DECISION (Damian, 2026-11-14, verbatim): GitHub and MCP logins — "Yes, GitHub and
MCP" — get the same 24 h offline hold as model logins (#3922). Before it they stopped
at the 15-minute grant window, so node sessions lost push, PRs and MCP servers while
the owner's Mac slept. Design: ``docs/design/mesh-credential-renewal.md`` §A.

WHAT MADE IT UNSAFE BEFORE, AND IS PINNED HERE: two scheduled DELETEs killed a lent
GitHub App installation token at the grant WINDOW end — the owner's lender and the
borrower's own belt. Holding the token past the window would have handed out a dead
token, so both now fire at the HOLD end, and the three causes that must end access
NOW (a panic, a share revoke, a lost membership) DELETE it on the borrower at once,
because the owner may be the device that is away.

Real path: two relays on loopback (the repo's ``mesh`` fixture), the owner relay
stopped the way a closed lid stops it, a loopback ``api.github.com`` whose revoke is
the only authority on liveness (``_FakeGithub``), and a real MCP OAuth row persisted
through ``McpTokenStorage``. The hold is scaled down (grant 2 s, hold 6 s) so the
window end and the hold end are both observable in bounded time. Synthetic ids only.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import time
from typing import Any

import pytest
import yaml

from local_operator.network import store
from local_operator.network.credentials import github as github_mod
from local_operator.network.credentials import mcp_state
from local_operator.network.credentials import owner as owner_mod
from local_operator.network.credentials import placement as placement_mod
from local_operator.network.credentials.client import MeshCredentialClient
from local_operator.network.credentials.types import (
    BrokerError,
    CredentialRef,
    Grant,
    GrantScope,
)
from tests.unit.network import conftest as net_fixtures
from tests.unit.network.test_credentials_github import (  # noqa: F401 — fixtures by import
    BORROWER_DEVICE,
    OWNER_DEVICE,
    SCRATCH,
    _ask_grant,
    _Env,
    _FakeGithub,
    _no_secret_broker_daemon,
    _seed_app_key,
    app_keypair,
    env,
    github_api,
    owner,
)
from tests.unit.network.test_credentials_held_offline import _restart_owner, _stop_owner
from tests.unit.network.test_credentials_offline_hold import _hold_records
from tests.unit.network.test_credentials_owner import (  # noqa: F401 — fixtures by import
    STUB_PROVIDER,
    idp,
    stub_provider,
)
from tests.unit.network.test_credentials_real_link import (  # noqa: F401 — fixtures by import
    _lop_network,
    _pulled_or_held,
    mesh,
)
from tests.unit.network.test_relay_e2e import (  # noqa: F401 — fixtures by import
    _pair,
    devices,
    serve_shaped_relay,
)

GRANT_TTL_S = 2.0
HOLD_S = 6.0
MCP_URL = "https://mcp.hold.test/mcp"
MCP_KEY = f"mcp:{MCP_URL}"


def _write_config(root: Any, *, repositories: list[str] | None = None) -> None:
    credentials: dict[str, Any] = {"grant_ttl_s": GRANT_TTL_S, "offline_hold_s": HOLD_S}
    if repositories is not None:
        credentials["github"] = {"repositories": list(repositories)}
    (root / "config.yml").write_text(
        yaml.safe_dump({"values": {"network": {"credentials": credentials}}}), encoding="utf-8"
    )


@pytest.fixture
def held(
    mesh: Any,  # noqa: F811
    github_api: _FakeGithub,  # noqa: F811
    app_keypair: tuple[str, str],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> Any:
    """Owner A lends GitHub (App arm) and one MCP login to B; B borrows each once."""
    from mcp.shared.auth import OAuthToken

    from local_operator.mcp.auth import McpTokenStorage
    from local_operator.providers.auth_store import AuthStore

    _write_config(mesh.a.root, repositories=[SCRATCH])
    _write_config(mesh.b.root)
    _seed_app_key(mesh.a.root, app_keypair[0])
    # The borrower's belt / immediate revoke reads the module's base at CALL time.
    monkeypatch.setattr(github_mod, "GITHUB_API_BASE", github_api.url)
    # ``raising=False`` so the cell runs (and fails on its assertion) on a base tree.
    monkeypatch.setattr(github_mod, "_REVOKED_NOW", {}, raising=False)

    auth = AuthStore(config_dir=mesh.a.root)
    try:
        asyncio.run(
            McpTokenStorage(MCP_URL, auth).set_tokens(
                OAuthToken.model_validate(
                    {
                        "access_token": "mcp-held-access",
                        "refresh_token": "mcp-held-refresh",
                        "expires_in": 3600,
                    }
                )
            )
        )
    finally:
        auth.close()
    for key in (github_mod.GITHUB_KEY, MCP_KEY):
        assert _lop_network("credential", "share", key, "--with", mesh.b.identity.name) == 0
        assert _pulled_or_held(mesh, key)
    # The owner relay's lender mints and revokes against the loopback GitHub. Its
    # broker exists once something is shared; the lender is built on the first mint.
    broker = owner_mod.broker_for_relay(mesh.a)
    assert broker is not None
    broker._github_minter = github_mod.GithubMinter(base_url=github_api.url)  # noqa: SLF001
    client = MeshCredentialClient.for_this_device(mesh.b.root)
    assert client is not None
    gh_env, gh_token = github_mod.borrowed_git_env(client=client, root=mesh.b.root)
    assert gh_token.startswith("ghs_") and gh_env["GH_TOKEN"] == gh_token
    gh_grant = client.grants.peek(github_mod.GITHUB_KEY, "")
    assert isinstance(gh_grant, Grant) and gh_grant.hold_until_ms > gh_grant.grant_expires_at_ms
    mcp_grant = client.request_grant_sync(MCP_KEY, provider="mcp-oauth")
    assert isinstance(mcp_grant, Grant), mcp_grant
    assert mcp_grant.access_token == "mcp-held-access"
    try:
        yield type(
            "Held",
            (),
            {"client": client, "gh": gh_grant, "mcp": mcp_grant, "api": github_api, "mesh": mesh},
        )
    finally:
        # A belt scheduled at a hold end must not outlive this cell's loopback GitHub.
        cancel = getattr(github_mod, "cancel_pending_self_revokes", None)
        if cancel is not None:
            cancel()


def _past_window(grant: Grant) -> None:
    assert net_fixtures.wait_for(
        lambda: time.time() * 1000 > grant.grant_expires_at_ms + 200, timeout_s=10.0
    )


def test_the_tool_github_env_survives_the_owner_and_renews_on_return(
    held: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tool's redaction-gated door, not only the inner git-env helper.

    A broker/cache-only success misses a caller that drops the env before its
    child starts. Keep the real lent_github_env path and one session partition
    through grant -> offline hold -> owner return; the last step must replace
    the old grant and retire its durable held status, not just keep a bearer.
    """
    client, net = held.client, held.mesh
    session_id = "github-held-tool-session"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(net.b.root))
    registered = 0
    sink: list[str] = []

    def register(value: str) -> None:
        # The consumer must supply a working redaction sink. Keep only digests,
        # never the synthetic installation bearer itself.
        sink.append(hashlib.sha256(value.encode()).hexdigest())

    def _digest(value: str) -> str:
        return hashlib.sha256(value.encode()).hexdigest()

    def tool_has_token() -> bool:
        # Count BEARER registrations, not sink calls. lent_github_env also
        # registers the optional diagnostic scope it writes beside the bearer
        # (the JSON and its token-derived identity, PR #4052) so neither leaks
        # through an env dump; those are display metadata, and a raw call count
        # would tie this lifecycle test to whether that hint is present.
        # Every other sink call must be exactly that scope's two values.
        nonlocal registered
        sink.clear()
        tool_env, _ = github_mod.lent_github_env(
            session_id=session_id, register=register, client=client
        )
        token = tool_env.get("GH_TOKEN") or ""
        if not token:
            return False
        expected = [_digest(token)]
        scope = tool_env.get("LOCAL_OPERATOR_GITHUB_DIAGNOSTIC_SCOPE")
        if scope:
            expected += [_digest(scope), _digest(json.loads(scope)["identity"])]
        assert sink == expected, "the sink saw something other than the bearer and its scope"
        registered += 1
        return True

    assert tool_has_token(), "the tool received no initial GitHub environment"
    first = client.grants.peek(github_mod.GITHUB_KEY, session_id)
    assert isinstance(first, Grant)
    assert first.grant_id

    _stop_owner(net)
    _past_window(first)
    assert tool_has_token(), "the tool lost GH_TOKEN while the offline hold was valid"
    offline = client.grants.peek(github_mod.GITHUB_KEY, session_id)
    assert isinstance(offline, Grant)
    assert offline.grant_id == first.grant_id
    offline_state = mcp_state.load(net.network_id, net.b.root)[github_mod.GITHUB_KEY]
    assert offline_state["state"] == "held"
    served = [
        row
        for row in _hold_records(net.b.root)
        if row["event"] == "credential.held_served" and row["detail"]["grant_id"] == first.grant_id
    ]
    assert len(served) == 1

    # Install the existing minter-factory seam BEFORE restart: reconnect work
    # may ask before the helper returns, and it too must use the loopback issuer.
    monkeypatch.setattr(
        github_mod, "default_minter", lambda: github_mod.GithubMinter(base_url=held.api.url)
    )
    returned = _restart_owner(net, monkeypatch)
    try:
        assert tool_has_token(), "the tool received no GitHub environment after owner return"
        fresh = client.grants.peek(github_mod.GITHUB_KEY, session_id)
        assert isinstance(fresh, Grant)
        assert fresh.grant_id != first.grant_id, "owner return reused the held grant"
        assert not fresh.held_offline
        row = mcp_state.load(net.network_id, net.b.root)[github_mod.GITHUB_KEY]
        assert row["state"] == "synced", "owner return left the old held status live"
        assert "until" not in row
        assert registered == 3
    finally:
        returned.stop()


def test_github_and_mcp_are_served_through_the_hold_and_refused_after_it(held: Any) -> None:
    """The headline: owner away past the 15-min window → both still serve; past the hold → not.

    RED on c651774d: both came back ``owner_offline`` right after the window, and the
    borrower's belt had already DELETEd the App token at the window end.
    """
    client, net, api = held.client, held.mesh, held.api
    _stop_owner(net)
    _past_window(held.gh)

    gh = client.request_grant_sync(github_mod.GITHUB_KEY, provider=github_mod.GITHUB_KEY)
    assert isinstance(gh, Grant), f"github lapsed at the grant window: {gh!r}"
    assert gh.held_offline is True and gh.access_token == held.gh.access_token
    # NEVER REVOKED AT THE WINDOW END WHILE HELD: neither the owner's lender nor the
    # borrower's belt fired, so the token the hold serves still authenticates.
    assert held.gh.access_token not in api.revoke_requests, "a window-end DELETE killed it"
    assert api.live(held.gh.access_token)
    # The real git path serves the same held token.
    _env, token = github_mod.borrowed_git_env(client=client, root=net.b.root)
    assert token == held.gh.access_token

    mcp = client.request_grant_sync(MCP_KEY, provider="mcp-oauth")
    assert isinstance(mcp, Grant), f"mcp lapsed at the grant window: {mcp!r}"
    assert mcp.held_offline is True and mcp.access_token == "mcp-held-access"
    # The durable evidence every MCP/GitHub status surface reads says "held" and until when.
    rows = mcp_state.load(net.network_id, net.b.root)
    for key, grant in ((MCP_KEY, mcp), (github_mod.GITHUB_KEY, gh)):
        assert rows[key]["state"] == "held", rows
        assert rows[key]["until"] == pytest.approx(grant.held_until_ms / 1000.0)
        assert mcp_state.held_until_clause(rows[key]["until"]).endswith(" UTC")
    # The token's own expiry still caps the hold: never past the App token's hour.
    assert gh.held_until_ms <= held.gh.token_expires_at_ms

    # Past the hold: refused, and the belt DELETEd the App token at the HOLD end.
    # EACH GRANT HAS ITS OWN HOLD END, stamped when it arrived (owner_now + HOLD_S,
    # capped by this device's receipt): the fixture fetches MCP after GitHub, so the
    # MCP hold ends later by however long that took. Waiting on GitHub's end alone
    # asserted MCP refused while it was still legitimately held whenever a loaded
    # runner spent >200 ms between the two fetches (merge-train run 43689107052).
    # So wait past the LATER of the two deadlines the serves above reported.
    hold_end_ms = max(gh.held_until_ms, mcp.held_until_ms)
    assert net_fixtures.wait_for(
        lambda: time.time() * 1000 > hold_end_ms + 200, timeout_s=HOLD_S + 5
    )
    for key, provider in ((github_mod.GITHUB_KEY, github_mod.GITHUB_KEY), (MCP_KEY, "mcp-oauth")):
        after = client.request_grant_sync(key, provider=provider)
        assert isinstance(after, BrokerError) and after.code == "owner_offline", after
    assert net_fixtures.wait_for(lambda: not api.live(held.gh.access_token), timeout_s=5.0)
    assert api.revoke_requests.count(held.gh.access_token) == 1, api.revoke_requests
    rows = mcp_state.load(net.network_id, net.b.root)
    assert rows[MCP_KEY]["state"] == "unavailable", rows


def test_a_panic_ends_the_github_hold_and_deletes_the_token_at_once(held: Any) -> None:
    """Panic while held: refused, and the BORROWER DELETEs the App token (owner is away)."""
    client, net, api = held.client, held.mesh, held.api
    _stop_owner(net)
    _past_window(held.gh)
    assert isinstance(
        client.request_grant_sync(github_mod.GITHUB_KEY, provider=github_mod.GITHUB_KEY), Grant
    ), "precondition: the hold serves"
    held_mcp = client.request_grant_sync(MCP_KEY, provider="mcp-oauth")
    assert isinstance(held_mcp, Grant) and held_mcp.held_offline
    rows = mcp_state.load(net.network_id, net.b.root)
    assert {rows[k]["state"] for k in (github_mod.GITHUB_KEY, MCP_KEY)} == {"held"}, rows
    with store.mutate(net.network_id, net.b.root) as copy:
        copy.trust = "untrusted"
        store.save(copy, net.b.root)
    refused = client.request_grant_sync(github_mod.GITHUB_KEY, provider=github_mod.GITHUB_KEY)
    assert isinstance(refused, BrokerError), "a panicked node served a held GitHub token"
    # #3947 m2: the panic ends EVERY held reading on disk at once, not at ``until`` —
    # the MCP row too, though nothing has read the MCP key since. (The GitHub row was
    # already replaced by the refused dial's own ``unavailable`` evidence.)
    rows = mcp_state.load(net.network_id, net.b.root)
    for key in (github_mod.GITHUB_KEY, MCP_KEY):
        assert rows[key]["state"] != "held" and "until" not in rows[key], rows
    assert rows[MCP_KEY]["state"] == "revoked", rows
    assert net_fixtures.wait_for(lambda: not api.live(held.gh.access_token), timeout_s=5.0)
    assert api.revoke_requests.count(held.gh.access_token) == 1, api.revoke_requests
    # Long before the hold end: this was the panic's DELETE, not the belt's.
    assert time.time() * 1000 < held.gh.hold_until_ms
    mcp = client.request_grant_sync(MCP_KEY, provider="mcp-oauth")
    assert isinstance(mcp, BrokerError), "a panicked node served a held MCP bearer"


def test_a_share_revoke_ends_the_github_hold_and_deletes_the_token_at_once(held: Any) -> None:
    """The pull's withdrawal while the owner is away: the placement change kills it now.

    The owner's revoke reaches a node as its relay's pull rewriting the placement file
    (#3922 Q2); with the owner relay stopped, that rewrite is applied here directly.
    """
    client, net, api = held.client, held.mesh, held.api
    _stop_owner(net)
    _past_window(held.gh)
    assert isinstance(
        client.request_grant_sync(github_mod.GITHUB_KEY, provider=github_mod.GITHUB_KEY), Grant
    )
    document = placement_mod.PlacementDocument.load(
        net.network_id, net.b.root, self_device=net.borrower
    )
    document.revoke(github_mod.GITHUB_KEY, net.borrower, by=net.owner)
    document.save()
    refused = client.request_grant_sync(github_mod.GITHUB_KEY, provider=github_mod.GITHUB_KEY)
    assert isinstance(refused, BrokerError) and refused.code == "not_a_holder", refused
    assert net_fixtures.wait_for(lambda: not api.live(held.gh.access_token), timeout_s=5.0)
    assert api.revoke_requests.count(held.gh.access_token) == 1, api.revoke_requests
    assert time.time() * 1000 < held.gh.hold_until_ms
    # #3947 m2: the git push clause stops saying "held until" the moment it ends.
    row = mcp_state.load(net.network_id, net.b.root)[github_mod.GITHUB_KEY]
    assert row["state"] == "revoked" and row["code"] == "not_a_holder", row
    from local_operator.network import readiness

    assert "held" not in readiness.github_fact(net.b.root)


def _mcp_status_reason(net: Any) -> str:
    """The ``/mcp`` row's reason for MCP_KEY, from B's evidence file as it is now."""
    row = mcp_state.load(net.network_id, net.b.root).get(MCP_KEY) or {}
    return _status_row(dict(row))["reason"]


def test_a_share_revoke_by_pull_retires_the_mcp_held_row(held: Any) -> None:
    """#3947 R2-m1 / QA Q4c: the pull's withdrawal ends the MCP ``held`` reading at once.

    The pull rewrites the placement file; this process's client sees it on its next
    read and clears every slot. Before the fix only the GitHub row was retired, the
    MCP row kept "held from … until", and the later ``not_a_holder`` read had nothing
    left to drop so it retired nothing either.
    """
    client, net = held.client, held.mesh
    _stop_owner(net)
    _past_window(held.mcp)
    assert isinstance(client.request_grant_sync(MCP_KEY, provider="mcp-oauth"), Grant)
    assert isinstance(
        client.request_grant_sync(github_mod.GITHUB_KEY, provider=github_mod.GITHUB_KEY), Grant
    )
    assert _mcp_status_reason(net).startswith("held from"), _mcp_status_reason(net)
    document = placement_mod.PlacementDocument.load(
        net.network_id, net.b.root, self_device=net.borrower
    )
    document.revoke(MCP_KEY, net.borrower, by=net.owner)
    document.save()
    assert client.placement is not None  # the read a session's next request makes
    rows = mcp_state.load(net.network_id, net.b.root)
    assert rows[MCP_KEY]["state"] == "revoked" and "until" not in rows[MCP_KEY], rows
    assert rows[github_mod.GITHUB_KEY]["state"] == "held", "a key still shared was retired"
    assert "held from" not in _mcp_status_reason(net)
    refused = client.request_grant_sync(MCP_KEY, provider="mcp-oauth")
    assert isinstance(refused, BrokerError) and refused.code == "not_a_holder", refused
    assert "held from" not in _mcp_status_reason(net)


def test_a_fresh_process_retires_a_held_row_whose_share_is_gone(held: Any) -> None:
    """The QA's fresh-client shape: the withdrawal landed before this process read it,
    so no placement change is seen here — the ``not_a_holder`` arm retires it."""
    client, net = held.client, held.mesh
    _stop_owner(net)
    _past_window(held.mcp)
    assert isinstance(client.request_grant_sync(MCP_KEY, provider="mcp-oauth"), Grant)
    document = placement_mod.PlacementDocument.load(
        net.network_id, net.b.root, self_device=net.borrower
    )
    document.revoke(MCP_KEY, net.borrower, by=net.owner)
    document.save()
    fresh = MeshCredentialClient.for_this_device(net.b.root)
    assert fresh is not None
    refused = fresh.request_grant_sync(MCP_KEY, provider="mcp-oauth")
    assert isinstance(refused, BrokerError) and refused.code == "not_a_holder", refused
    assert mcp_state.load(net.network_id, net.b.root)[MCP_KEY]["state"] == "revoked"
    assert "held from" not in _mcp_status_reason(net)


def test_an_unrelated_placement_edit_does_not_kill_the_held_token(held: Any) -> None:
    """Negative control for the withdrawal hook: only a GitHub withdrawal DELETEs."""
    client, net, api = held.client, held.mesh, held.api
    document = placement_mod.PlacementDocument.load(
        net.network_id, net.b.root, self_device=net.borrower
    )
    document.revoke(MCP_KEY, net.borrower, by=net.owner)
    document.save()
    assert client.placement is not None  # the re-read that clears the cache
    time.sleep(0.5)
    assert held.gh.access_token not in api.revoke_requests and api.live(held.gh.access_token)


def test_a_lost_membership_ends_the_github_hold_and_deletes_the_token_at_once(
    held: Any,
) -> None:
    client, net, api = held.client, held.mesh, held.api
    _stop_owner(net)
    _past_window(held.gh)
    with store.mutate(net.network_id, net.b.root) as copy:
        me = copy.self_member()
        assert me is not None
        me.removed_at = time.time()
        store.save(copy, net.b.root)
    refused = client.request_grant_sync(github_mod.GITHUB_KEY, provider=github_mod.GITHUB_KEY)
    assert isinstance(refused, BrokerError), refused
    assert net_fixtures.wait_for(lambda: not api.live(held.gh.access_token), timeout_s=5.0)
    assert api.revoke_requests.count(held.gh.access_token) == 1, api.revoke_requests


def test_a_forced_refresh_of_github_is_never_served_from_the_hold(held: Any) -> None:
    """Negative control: the hold bridges an outage; it never answers a forced refresh."""
    client, net = held.client, held.mesh
    _stop_owner(net)
    _past_window(held.gh)
    forced = client.request_grant_sync(
        github_mod.GITHUB_KEY, provider=github_mod.GITHUB_KEY, force_refresh=True
    )
    assert isinstance(forced, BrokerError) and forced.code == "owner_offline", forced


def test_an_mcp_bearer_the_server_refused_is_not_held_again(held: Any) -> None:
    """A 401 on a held bearer ends it: driven through the real ``BrokeredBearerAuth``.

    Review #3947 m3: the server is an ``httpx2`` mock that refuses everything with a
    401, and the connect goes through the auth flow MCP really uses. The held bearer
    is sent once; the flow reports, drops the slot and re-asks, the owner is away and
    the hold has nothing left to serve, so neither the retry nor a later request
    carries a bearer at all.
    """
    import httpx2

    from local_operator.network.credentials.mcp_bearer import BrokeredBearerAuth

    client, net = held.client, held.mesh
    _stop_owner(net)
    _past_window(held.mcp)
    sent: list[str] = []

    def refuse(request: Any) -> Any:
        sent.append(request.headers.get("Authorization", "<none>"))
        return httpx2.Response(401)

    auth = BrokeredBearerAuth(url=MCP_URL, key=MCP_KEY, client=client)

    async def connect_twice() -> None:
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(refuse), auth=auth) as http:
            await http.get(MCP_URL)
            await http.get(MCP_URL)

    asyncio.run(connect_twice())
    assert sent == ["Bearer mcp-held-access", "<none>"], sent
    assert client.grants.peek(MCP_KEY, "") is None
    again = client.request_grant_sync(MCP_KEY, provider="mcp-oauth")
    assert isinstance(again, BrokerError) and again.code == "owner_offline", again


def test_member_rm_on_the_owner_revokes_the_removed_nodes_app_token(held: Any) -> None:
    """#3947 M2: ``member rm`` DELETEs the removed node's App token at once, on the OWNER.

    The removed node is the one that cannot be trusted to revoke it itself, and since
    the lender's scheduled DELETE moved to the hold end (the token's hour) nothing
    else would end it inside that hour. Owner relay up; the node is not asked.
    """
    net, api = held.mesh, held.api
    token = held.gh.access_token
    assert api.live(token)
    net.a._ctl_member_rm({"network": net.network_id, "device_id": net.borrower})  # noqa: SLF001
    assert net_fixtures.wait_for(lambda: not api.live(token), timeout_s=10.0)
    assert token in api.revoke_requests
    assert time.time() * 1000 < held.gh.hold_until_ms, "that was the hold-end belt, not rm"
    broker = owner_mod.broker_for_relay(net.a)
    assert broker is not None
    assert broker._lender().outstanding(holder=net.borrower) == 0  # noqa: SLF001


def test_a_node_that_leaves_has_its_app_token_revoked_by_the_owner(held: Any) -> None:
    """#3947 M2's sibling: a ``disconnect`` (``net_leave``) ends the leaver's App token too."""
    net, api = held.mesh, held.api
    token = held.gh.access_token
    net.b._ctl_disconnect({"network": net.network_id})  # noqa: SLF001
    assert net_fixtures.wait_for(lambda: not api.live(token), timeout_s=10.0)
    assert token in api.revoke_requests
    # The scaled hold is 6 s, so a DELETE after it could be the belt: only one
    # before the hold end is the owner's revoke on the leave.
    assert time.time() * 1000 < held.gh.hold_until_ms, "that was the hold-end belt"


def test_removal_revoke_is_scoped_to_its_network_and_devices(
    owner: Any, github_api: _FakeGithub  # noqa: F811
) -> None:
    """The owner-side primitive: only the named devices, only the broker's network."""
    from types import SimpleNamespace

    _write_config(owner.root, repositories=[SCRATCH])
    token = _ask_grant(owner, BORROWER_DEVICE)["access_token"]
    server = SimpleNamespace(**{owner_mod._BROKER_ATTR: owner.broker})  # noqa: SLF001
    assert owner_mod.revoke_lent_on_removal(server, "n_other", [BORROWER_DEVICE]) == 0
    assert owner_mod.revoke_lent_on_removal(server, "n_gh", ["d_" + "9" * 32]) == 0
    assert github_api.revoke_requests == [] and github_api.live(token)
    assert owner_mod.revoke_lent_on_removal(server, "n_gh", [BORROWER_DEVICE]) == 1
    assert github_api.revoke_requests == [token] and not github_api.live(token)


def test_an_owner_restriction_ends_a_held_github_token_at_once(held: Any) -> None:
    """#3947 m1 on the reachable path: a ``consent_withdrawn`` answer heard before the
    outage refuses the held serve AND DELETEs the token, like a revoke."""
    client, net, api = held.client, held.mesh, held.api
    client.state.observe(
        github_mod.GITHUB_KEY, "consent_withdrawn", owner_device=net.owner, retry_after_ms=1
    )
    client.state.save()
    _stop_owner(net)
    _past_window(held.gh)
    refused = client.request_grant_sync(github_mod.GITHUB_KEY, provider=github_mod.GITHUB_KEY)
    assert isinstance(refused, BrokerError) and refused.code == "consent_withdrawn", refused
    assert net_fixtures.wait_for(lambda: not api.live(held.gh.access_token), timeout_s=5.0)
    assert time.time() * 1000 < held.gh.hold_until_ms, "that was the hold-end belt"


@pytest.mark.parametrize("verdict", ["consent_withdrawn", "consent_unverifiable"])
def test_the_hot_read_revokes_on_every_admission_verdict(
    held: Any, monkeypatch: pytest.MonkeyPatch, verdict: str
) -> None:
    """#3947 m1: ``_serve_cached`` follows ``_held_or``'s rule — any verdict DELETEs.

    White-box on purpose: GitHub serves through ``live_grant`` today and never reaches
    the hot read, so the rule is pinned at the method, with a reuse stamp that makes
    the read young enough to reach the shared admission fence.
    """
    client, api = held.client, held.api
    # A window long enough that the cache's re-ask margin does not hide the slot.
    gh = dataclasses.replace(held.gh, grant_expires_at_ms=int(time.time() * 1000) + 600_000)
    client.grants.put(github_mod.GITHUB_KEY, "sess-hot", gh, lifecycle_fence="f", selection={})
    monkeypatch.setattr(type(client), "_lifecycle_fence", lambda self, key: "f")
    monkeypatch.setattr(
        type(client), "_hold_admission", lambda self, policy, document, key: (verdict, "")
    )
    assert (
        client._serve_cached(  # noqa: SLF001
            github_mod.GITHUB_KEY, "sess-hot", model_id="", selection={}
        )
        is None
    )
    assert client.grants.peek(github_mod.GITHUB_KEY, "sess-hot") is None
    assert net_fixtures.wait_for(lambda: not api.live(gh.access_token), timeout_s=5.0)


def test_a_personal_token_hold_can_be_capped_alone(tmp_path: Any) -> None:
    """The PAT/``gh`` cap: defaults to the hold (Damian, "Full 24 h for personal tokens
    too"), can only shorten it, and a garbled value reads as the hold."""
    from local_operator.network.credentials import github_token_hold_s, offline_hold_s

    root = tmp_path
    (root / "config.yml").write_text(
        yaml.safe_dump({"values": {"network": {"credentials": {}}}}), encoding="utf-8"
    )
    assert github_token_hold_s(root) == offline_hold_s(root) == 86400.0
    for value, expected in ((3600, 3600.0), (10**9, 86400.0), (1, 900.0), ("x", 86400.0)):
        (root / "config.yml").write_text(
            yaml.safe_dump(
                {"values": {"network": {"credentials": {"github_token_hold_s": value}}}}
            ),
            encoding="utf-8",
        )
        assert github_token_hold_s(root) == expected, value


# -- the owner's lender: the scheduled DELETE moved to the hold end -------------


def test_the_owner_lender_revokes_at_the_hold_end_not_the_window_end(
    owner: Any, github_api: _FakeGithub  # noqa: F811
) -> None:
    """RED on c651774d: the lender's DELETE fired at ``grant_expires_at_ms``."""
    _write_config(owner.root, repositories=[SCRATCH])
    detail = _ask_grant(owner, BORROWER_DEVICE)
    token = detail["access_token"]
    grant_end = detail["grant_expires_at_ms"] / 1000.0
    hold_end = detail["hold_until_ms"] / 1000.0
    assert hold_end - grant_end >= HOLD_S - GRANT_TTL_S - 1
    assert net_fixtures.wait_for(lambda: time.time() > grant_end + 0.5, timeout_s=10.0)
    assert github_api.revoke_requests == [], "the owner revoked at the grant window end"
    assert github_api.live(token)
    assert net_fixtures.wait_for(lambda: not github_api.live(token), timeout_s=HOLD_S + 5)
    assert github_api.revoke_requests == [token]
    assert time.time() >= hold_end - 0.1


def test_owner_share_revoke_still_deletes_the_held_token_at_once(
    owner: Any, github_api: _FakeGithub  # noqa: F811
) -> None:
    _write_config(owner.root, repositories=[SCRATCH])
    token = _ask_grant(owner, BORROWER_DEVICE)["access_token"]
    assert owner.broker.revoke_outstanding(github_mod.GITHUB_KEY, BORROWER_DEVICE) == 1
    assert github_api.revoke_requests == [token] and not github_api.live(token)


# -- units: which tokens are revocable, and when the belt fires -----------------


def _gh_grant(*, token_exp_ms: int, hold_until_ms: int = 0, held_until_ms: int = 0) -> Grant:
    now_ms = int(time.time() * 1000)
    return Grant(
        access_token="ghs_unit",
        kind="bearer",
        token_expires_at_ms=token_exp_ms,
        grant_expires_at_ms=now_ms + 2_000,
        hold_until_ms=hold_until_ms,
        held_until_ms=held_until_ms,
        credential_ref=CredentialRef(
            owner_device=OWNER_DEVICE,
            owner_device_name="owner-laptop",
            provider=github_mod.GITHUB_KEY,
            kind=github_mod.GITHUB_KIND,
            credential_id=0,
        ),
        served_by=OWNER_DEVICE,
        scope=GrantScope(kind="device"),
    )


def test_only_an_installation_token_is_revocable() -> None:
    """PAT and ``gh`` arms send ``token_expires_at_ms = 0``: no DELETE is aimed at them."""
    assert github_mod.is_installation_grant(_gh_grant(token_exp_ms=int(time.time() * 1000) + 1))
    assert not github_mod.is_installation_grant(_gh_grant(token_exp_ms=0))
    assert github_mod.revoke_now([_gh_grant(token_exp_ms=0)]) == []


def test_the_belt_fires_at_the_hold_end(tmp_path: Any) -> None:
    now_ms = int(time.time() * 1000)
    _write_config(tmp_path)
    # A held serve carries the end it was served under.
    held = _gh_grant(token_exp_ms=now_ms + 3_600_000, held_until_ms=now_ms + 5_000)
    assert github_mod.belt_revoke_at_ms(held, tmp_path) == now_ms + 5_000
    # A fresh, stamped grant: the owner's hold, capped by the token and this device.
    fresh = _gh_grant(token_exp_ms=now_ms + 3_600_000, hold_until_ms=now_ms + 4_000)
    from local_operator.network.credentials.client import GrantCache

    GrantCache().put(github_mod.GITHUB_KEY, "", fresh)  # stamps the receipt
    assert github_mod.belt_revoke_at_ms(fresh, tmp_path) == now_ms + 4_000
    # An older owner that states no hold: today's window end, unchanged.
    old = _gh_grant(token_exp_ms=now_ms + 3_600_000)
    assert github_mod.belt_revoke_at_ms(old, tmp_path) == old.grant_expires_at_ms


# -- the MCP status surface (``/mcp``, ``lop network mcp credentials``) -------------


def _status_row(evidence: dict[str, Any]) -> dict[str, Any]:
    from types import SimpleNamespace

    from local_operator.mcp import credential_status

    return credential_status._oauth_row(  # noqa: SLF001
        "linear",
        url=MCP_URL,
        key=MCP_KEY,
        peer_name="node2",
        placement={"owner_device": OWNER_DEVICE, "owner_device_name": "owner-laptop"},
        holder=True,
        # A stand-in for ``_GrantIndex``: the two reads ``_oauth_row`` makes.
        grant=SimpleNamespace(  # type: ignore[arg-type]
            state=lambda _url: "absent", dead=lambda _url: False
        ),
        evidence=evidence,
        origin_peer=False,
        mesh_gone=False,
        refs=[],
    )


def test_the_mcp_status_row_says_held_until_and_lapses_to_unreachable() -> None:
    until = time.time() + 1800
    evidence = {
        "state": "held",
        "code": "owner_offline",
        "owner_device": OWNER_DEVICE,
        "owner_name": "owner-laptop",
        "at": time.time(),
        "until": until,
    }
    row = _status_row(evidence)
    hhmm = time.strftime("%H:%M UTC", time.gmtime(until))
    assert row["state"] == "synced", row
    assert row["reason"] == (
        f"held from owner-laptop until {hhmm} — lent before it went offline; nothing is "
        "renewed until it is back"
    )
    lapsed = _status_row({**evidence, "until": time.time() - 1})
    assert lapsed["state"] == "not_yet_synced", lapsed
    assert "held from" not in lapsed["reason"]
    # Same reading as a plain "owner unreachable" row: one remedy, not two.
    assert lapsed["reason"] == _status_row({**evidence, "state": "unavailable"})["reason"]


def test_held_is_in_the_closed_vocabulary_and_survives_a_load(tmp_path: Any) -> None:
    """``load`` drops a state outside ``STATES``; ``held`` must round-trip with its end."""
    assert "held" in mcp_state.STATES
    until = time.time() + 60
    mcp_state.record("n_x", MCP_KEY, state="held", code="owner_offline", until=until, root=tmp_path)
    row = mcp_state.load("n_x", tmp_path)[MCP_KEY]
    assert row["state"] == "held" and row["until"] == pytest.approx(until)
    mcp_state.record("n_x", MCP_KEY, state="unavailable", code="owner_offline", root=tmp_path)
    assert "until" not in mcp_state.load("n_x", tmp_path)[MCP_KEY]


def test_the_owner_states_the_personal_token_cap_on_the_grant(
    owner: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """The cap reaches the wire: a token grant's ``hold_until_ms`` honours it."""
    (owner.root / "config.yml").write_text(
        yaml.safe_dump({"values": {"network": {"credentials": {"github_token_hold_s": 1800}}}}),
        encoding="utf-8",
    )
    before = int(time.time() * 1000)
    grant = owner.broker._grant_from_owner_token(  # noqa: SLF001
        token="ghp_SYNTHETIC_cap",
        expires=github_mod.EXPIRES_NEVER,
        key=github_mod.GITHUB_KEY,
        provider="",
        common={},
        # Required since #3951 (designated repositories reach the token-arm grant).
        # One synthetic name: this cell is about the hold cap, not the designation.
        repositories=["octo/synthetic"],
    )
    after = int(time.time() * 1000)
    assert before + 1_800_000 <= grant.hold_until_ms <= after + 1_800_000
    assert not github_mod.is_installation_grant(grant)


def test_the_revoke_receipt_names_the_hold_bound_and_the_github_remedy(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#3947 M1: a revoke stops a node that HEARS it; a lost one keeps a PAT for the hold."""
    from local_operator.network import cli as network_cli

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    lines = "\n".join(
        network_cli._github_revoke_lines("node2", 0, github_mod.SOURCE_TOKEN)  # noqa: SLF001
    )
    assert "as soon as it hears this revoke" in lines
    assert "(lost, stolen or offline) it may keep using it for up to 24 h" in lines
    assert "revoke the PAT at GitHub" in lines
    assert "window end" not in lines
    payload = network_cli._github_revocation_payload(  # noqa: SLF001
        0, 900, github_mod.SOURCE_TOKEN
    )
    assert payload["lent_grant_max_s"] == 86400 and payload["grant_window_s"] == 900
    app = network_cli._github_revocation_payload(1, 900, github_mod.SOURCE_APP)  # noqa: SLF001
    assert app["lent_grant_max_s"] == 3600
    assert "window end" not in "\n".join(
        network_cli._github_revoke_lines("node2", None, github_mod.SOURCE_APP)  # noqa: SLF001
    )
    # #3947 R2-m2: the bound is what was LENT, never the current setting. A cap
    # lowered after lending changes nothing in the receipt; the lent hold does.
    (tmp_path / "config.yml").write_text(
        yaml.safe_dump({"values": {"network": {"credentials": {"github_token_hold_s": 900}}}}),
        encoding="utf-8",
    )
    unknown = "\n".join(
        network_cli._github_revoke_lines("node2", 0, github_mod.SOURCE_GH)  # noqa: SLF001
    )
    assert "for up to 24 h after its last grant" in unknown and "15 min" not in unknown
    lent_until_ms = int((time.time() + 5 * 3600) * 1000)
    hhmm = time.strftime("%H:%M UTC", time.gmtime(lent_until_ms / 1000))
    lent = "\n".join(
        network_cli._github_revoke_lines(  # noqa: SLF001
            "node2", 0, github_mod.SOURCE_GH, lent_hold_until_ms=lent_until_ms
        )
    )
    assert f"it may keep using it until {hhmm} (the hold it was lent with)" in lent
    lent_payload = network_cli._github_revocation_payload(  # noqa: SLF001
        0, 900, github_mod.SOURCE_GH, lent_hold_until_ms=lent_until_ms
    )
    assert 5 * 3600 - 5 <= lent_payload["lent_grant_max_s"] <= 5 * 3600
    assert lent_payload["lent_hold_until"] == pytest.approx(lent_until_ms / 1000)


def test_the_revoke_op_reports_the_hold_it_lent(
    owner: Any, github_api: _FakeGithub, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """#3947 R2-m2 at the source: the relay's revoke ack carries the lent hold end,
    and lowering the cap afterwards does not move it."""
    from local_operator.network.credentials import _LocalOps  # noqa: PLC2701

    _write_config(owner.root, repositories=[SCRATCH])
    detail = _ask_grant(owner, BORROWER_DEVICE)
    monkeypatch.setattr(owner_mod, "broker_for_relay", lambda server: owner.broker)
    (owner.root / "config.yml").write_text(
        yaml.safe_dump({"values": {"network": {"credentials": {"github_token_hold_s": 900}}}}),
        encoding="utf-8",
    )
    acked = _LocalOps(server=object()).revoke(
        {"credential_key": github_mod.GITHUB_KEY, "holder": BORROWER_DEVICE}
    )
    assert acked["revoked"] == 1
    assert acked["lent_hold_until_ms"] == detail["hold_until_ms"] > 0
    # Another holder was lent nothing: no hold to report.
    other = _LocalOps(server=object()).revoke(
        {"credential_key": github_mod.GITHUB_KEY, "holder": "d_" + "7" * 32}
    )
    assert other["lent_hold_until_ms"] == 0


# ---------------------------------------------------------------------------
# A subagent bridges the owner outage on its ANCESTOR's held GitHub grant
# (2026-11-21). WHY: the grant cache is keyed per (key, session id), so a
# review/QA subagent spawned on a remote node while the lender was offline had
# an empty slot, got ``owner_offline`` and ran ``gh`` with no login, though the
# parent session held an admitted grant with most of its hold left. GitHub
# lending is device-scoped; the session id is attribution and cache keying.
# ---------------------------------------------------------------------------


def _ask(client: Any, session_id: str, *, key: str = "", fallback: tuple[str, ...] = ()) -> Any:
    key = key or github_mod.GITHUB_KEY
    provider = key if key == github_mod.GITHUB_KEY else "mcp-oauth"
    extra: dict[str, Any] = {"hold_fallback_session_ids": fallback} if fallback else {}
    return client.request_grant_sync(key, session_id=session_id, provider=provider, **extra)


def _bridged_rows(root: Any) -> list[dict[str, Any]]:
    return [row for row in _hold_records(root) if row.get("event") == "credential.held_bridged"]


def _parent_holds(held: Any) -> Grant:
    """The parent session borrows its own grant while the owner is still up."""
    parent = _ask(held.client, "parent")
    assert isinstance(parent, Grant) and parent.access_token.startswith("ghs_"), parent
    return parent


def test_a_child_session_bridges_the_outage_on_its_parents_held_github_grant(held: Any) -> None:
    """RED on 981a699bc: the child's own slot was empty, so it got ``owner_offline``."""
    client, net = held.client, held.mesh
    parent = _parent_holds(held)
    _stop_owner(net)
    _past_window(parent)
    parent_held = _ask(client, "parent")
    assert isinstance(parent_held, Grant) and parent_held.held_offline, parent_held

    child = _ask(client, "child", fallback=("parent",))
    assert isinstance(child, Grant), f"the subagent lost GitHub with its parent held: {child!r}"
    assert child.held_offline is True
    assert child.grant_id == parent.grant_id and child.access_token == parent.access_token
    # THE HOLD NEVER EXTENDS: the copy keeps the parent's receipt clocks.
    assert 0 < child.held_until_ms <= parent_held.held_until_ms
    copied = client.grants.peek(github_mod.GITHUB_KEY, "child")
    assert copied is not None and copied.received_wall == parent.received_wall

    # HONEST AUDIT (condition b): the child is the consumer, the parent the source.
    rows = _bridged_rows(net.b.root)
    assert len(rows) == 1, rows
    detail = rows[0]["detail"]
    assert detail["consumer"] == "child" and detail["bridged_from"] == "parent", detail
    assert detail["grant_id"] == parent.grant_id
    assert parent.access_token not in json.dumps(rows), "a receipt carried the token"

    # The ONE door registers the bridged bearer with the child's scrubber before return.
    registered: list[str] = []
    gh_env, token = github_mod.lent_github_env(
        session_id="child2",
        register=registered.append,
        client=client,
        hold_fallback_session_ids=("parent",),
    )
    assert token == parent.access_token and gh_env["GH_TOKEN"] == token
    assert registered and registered[0] == token
    # No scrubber, no bearer (condition e), ancestors or not.
    assert github_mod.lent_github_env(
        session_id="child3", register=None, client=client, hold_fallback_session_ids=("parent",)
    ) == ({}, "")
    assert client.grants.peek(github_mod.GITHUB_KEY, "child3") is None


def test_a_child_with_no_harness_ancestors_bridges_nothing(
    held: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Condition (a): only ``ToolContext.ancestor_session_ids`` reaches the bridge.

    A forged parent id in the environment or in the bash tool's arguments is not
    read by anything, so the child stays refused and is told why, without a token.
    """
    from local_operator.harness.types import ToolContext
    from local_operator.tools import builtin
    from local_operator.variables import VariableStore

    client, net = held.client, held.mesh
    parent = _parent_holds(held)
    _stop_owner(net)
    _past_window(parent)
    monkeypatch.setattr(github_mod, "_client_for", lambda *a: client)
    for name in ("LOCAL_OPERATOR_PARENT_SESSION_ID", "LOP_PARENT_SESSION_ID", "PARENT_SESSION_ID"):
        monkeypatch.setenv(name, "parent")
    ledger = VariableStore(cwd=str(net.b.root))
    forged = ToolContext(cwd=str(net.b.root), variables=ledger, session_id="forger")
    notes: list[str] = []
    gh_env = asyncio.run(builtin._github_git_injections(forged, notes))  # noqa: SLF001
    assert gh_env == {}
    assert len(notes) == 1 and "isn't answering" in notes[0] and parent.access_token not in notes[0]

    async def run() -> Any:
        return await builtin.execute_bash(
            "forged",
            {"command": "echo ${GH_TOKEN:-none}", "ancestor_session_ids": ["parent"]},
            None,
            None,
            forged,
        )

    text = asyncio.run(run()).text
    assert parent.access_token not in text
    assert client.grants.peek(github_mod.GITHUB_KEY, "forger") is None
    assert _bridged_rows(net.b.root) == []

    # The SAME context built by the harness with its real ancestry does bridge.
    child = forged.model_copy(update={"session_id": "child", "ancestor_session_ids": ("parent",)})
    notes = []
    gh_env = asyncio.run(builtin._github_git_injections(child, notes))  # noqa: SLF001
    assert gh_env.get("GH_TOKEN") == parent.access_token and notes == []
    assert parent.access_token not in ledger.redact(f"x {parent.access_token} y")


def test_mcp_and_provider_keys_never_bridge(held: Any) -> None:
    """Condition (c): GitHub keys only."""
    client, net = held.client, held.mesh
    mcp_parent = _ask(client, "parent", key=MCP_KEY)
    assert isinstance(mcp_parent, Grant), mcp_parent
    _stop_owner(net)
    _past_window(mcp_parent)
    assert isinstance(_ask(client, "parent", key=MCP_KEY), Grant), "precondition: parent held"
    refused = _ask(client, "child", key=MCP_KEY, fallback=("parent",))
    assert isinstance(refused, BrokerError) and refused.code == "owner_offline", refused
    assert client.grants.peek(MCP_KEY, "child") is None
    # A provider (model) key in an ancestor slot: the bridge refuses before it looks.
    client.grants.put("anthropic", "parent", dataclasses.replace(held.gh))
    assert client._bridge_ancestor_hold("anthropic", "child", ("parent",)) == ""  # noqa: SLF001
    assert client.grants.peek("anthropic", "child") is None
    assert _bridged_rows(net.b.root) == []


def test_a_bridge_is_refused_past_the_hold_end(held: Any) -> None:
    client, net = held.client, held.mesh
    parent = _parent_holds(held)
    _stop_owner(net)
    _past_window(parent)
    parent_held = _ask(client, "parent")
    assert isinstance(parent_held, Grant)
    assert net_fixtures.wait_for(
        lambda: time.time() * 1000 > parent_held.held_until_ms + 200, timeout_s=HOLD_S + 5
    )
    refused = _ask(client, "child", fallback=("parent",))
    assert isinstance(refused, BrokerError) and refused.code == "owner_offline", refused
    assert client.grants.peek(github_mod.GITHUB_KEY, "child") is None
    assert _bridged_rows(net.b.root) == []


def test_a_withdrawn_share_refuses_the_bridge(held: Any) -> None:
    client, net = held.client, held.mesh
    parent = _parent_holds(held)
    _stop_owner(net)
    _past_window(parent)
    assert isinstance(_ask(client, "child", fallback=("parent",)), Grant), "precondition"
    document = placement_mod.PlacementDocument.load(
        net.network_id, net.b.root, self_device=net.borrower
    )
    document.revoke(github_mod.GITHUB_KEY, net.borrower, by=net.owner)
    document.save()
    refused = _ask(client, "child2", fallback=("parent",))
    assert isinstance(refused, BrokerError) and refused.code == "not_a_holder", refused
    for sid in ("parent", "child", "child2"):
        assert client.grants.peek(github_mod.GITHUB_KEY, sid) is None, sid


def test_a_panic_refuses_the_bridge(held: Any) -> None:
    client, net = held.client, held.mesh
    parent = _parent_holds(held)
    _stop_owner(net)
    _past_window(parent)
    with store.mutate(net.network_id, net.b.root) as copy:
        copy.trust = "untrusted"
        store.save(copy, net.b.root)
    refused = _ask(client, "child", fallback=("parent",))
    assert isinstance(refused, BrokerError), "a panicked node bridged a held GitHub token"
    assert client.grants.peek(github_mod.GITHUB_KEY, "child") is None
    assert _bridged_rows(net.b.root) == []


def test_a_busy_owner_bridges_the_parents_current_lease(
    held: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``owner_busy`` with an UNEXPIRED parent lease: the child takes it as the plain lease."""
    client, net = held.client, held.mesh
    parent = _parent_holds(held)
    busy = BrokerError(code="owner_busy", key=github_mod.GITHUB_KEY, owner_device=net.owner)
    monkeypatch.setattr(client, "_request_grant_once", lambda *a, **k: busy)
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    assert _ask(client, "orphan") is busy
    child = _ask(client, "child", fallback=("parent",))
    assert isinstance(child, Grant), child
    assert child.grant_id == parent.grant_id and not child.held_offline
    rows = _bridged_rows(net.b.root)
    assert [(r["detail"]["consumer"], r["detail"]["bridged_from"]) for r in rows] == [
        ("child", "parent")
    ], rows
    assert rows[0]["cause"] == "busy", rows


def test_a_token_that_expires_inside_the_hold_ends_it(owner: Any) -> None:  # noqa: F811
    """The hold never outlives the date GitHub gave: past it the token cannot work."""
    ends = int(time.time()) + 3600
    stamp = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(ends))
    grant = owner.broker._grant_from_owner_token(  # noqa: SLF001
        token="synthetic",
        expires=github_mod._expires_from_header(stamp),  # noqa: SLF001
        key=github_mod.GITHUB_KEY,
        provider="",
        common={},
        repositories=["octo/synthetic"],
    )
    assert grant.hold_until_ms == ends * 1000
    assert not github_mod.is_installation_grant(grant)
