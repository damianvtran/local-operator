"""Credential brokering END TO END over two real relays — the seam CI never drove.

WHY THIS FILE EXISTS (QA round 1, Q2). Every leg-2 frame the borrower's relay sent to
the owner carried no ``req``. ``PeerLink.request`` registers a waiter only for a frame
that has one, so the call returned ``None`` at once and the borrower reported "owner
offline" — while the owner really did refresh, audit and serve the grant into a reply
nobody was waiting for. CI was 24/24 green because no test drove ``serve_grant``,
``serve_report`` or ``pull_placement`` over a link: the transport tests built their own
frames WITH a ``req``, and the in-process tests called the owner's handler directly.

So nothing here builds a broker frame by hand except the one probe that must lack a
``req``. Every step is the product's own path:

* the SHARE and the REVOKE are ``lop network credential …`` through the real parser
  (so an argument the parser never defines fails here — Q1);
* the borrower asks ITS OWN relay over its loopback control socket (leg 1), exactly as
  a session's store does, and that relay asks the owner's relay over a real,
  mutually-authenticated TCP link (leg 2);
* the owner resolves against a real ``AuthStore`` whose refresh POSTs to a rotating
  loopback IdP that refuses a spent token, so the POST count is a fact.

ONE PROCESS, TWO ROOTS — and the one constraint that shapes the test. ``AuthStore``
derives its database from ``LOCAL_OPERATOR_CONFIG_DIR``, not from its argument, so the
ambient root is kept on the OWNER for the whole test and the borrower is driven only
through APIs that take its root explicitly (its relay, its client). The borrower never
constructs an ``AuthStore`` here; the brokered turn through a borrower's store is
covered separately, and QA drives the whole thing across real processes.
"""

from __future__ import annotations

import argparse
import asyncio
import time
from pathlib import Path
from typing import Any, TypedDict

import pytest

from local_operator.network import relay, store
from local_operator.network.credentials import placement as placement_mod
from local_operator.network.credentials.client import MeshCredentialClient
from local_operator.network.credentials.types import BrokerError, Grant
from tests.unit.network import conftest as net_fixtures
from tests.unit.network.test_credentials_owner import (  # noqa: F401 — fixtures by import
    STUB_PROVIDER,
    RotatingIdP,
    idp,
    stub_provider,
)
from tests.unit.network.test_relay_e2e import (  # noqa: F401 — fixtures by import
    _pair,
    devices,
)

Devices = tuple[relay.RelayServer, relay.RelayServer, str, int]


def _parser() -> argparse.ArgumentParser:
    """The shipped ``lop network`` parser, built the way ``lop`` builds it."""
    from local_operator.network import cli as network_cli

    parser = argparse.ArgumentParser(prog="lop")
    network_cli.add_parser(parser.add_subparsers(dest="command"))
    return parser


def _lop_network(*argv: str) -> int:
    """Run one ``lop network …`` command exactly as typed: parse, then dispatch."""
    from local_operator.network import cli as network_cli

    return network_cli.main(_parser().parse_args(["network", *argv]))


@pytest.fixture()
def mesh(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Owner A (admin, relay running, an EXPIRED login) and borrower B (drive, relay running).

    The owner's login is expired on purpose, so the first grant must refresh: a test
    that served a live token would prove nothing about the one-POST property or about
    a refresh being spent on a reply nobody receives.
    """
    # ``getfixturevalue`` by name, as ``test_credentials_transport`` does: a parameter of
    # the same name would shadow the import that makes each fixture reachable.
    request.getfixturevalue("stub_provider")
    stub_idp: RotatingIdP = request.getfixturevalue("idp")
    pair_devices: Devices = request.getfixturevalue("devices")
    server_a, server_b, host, port = pair_devices
    record, _host, _port = _pair(pair_devices, monkeypatch, role="drive")
    # THE AMBIENT ROOT IS THE OWNER'S from here on: see the module docstring.
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(server_a.root))
    # B must be able to DIAL A: the pairing leaves A's row on B with no endpoint, and a
    # relay started later syncs only its own row.
    with store.mutate(record.network_id, server_b.root) as copy:
        owner_row = copy.member(server_a.identity.device_id)
        assert owner_row is not None
        owner_row.endpoints = [f"{host}:{port}"]
        store.save(copy, server_b.root)
    server_b.start()

    from local_operator.providers.auth_store import AuthStore

    auth = AuthStore(config_dir=server_a.root)
    auth.upsert_credential(
        STUB_PROVIDER,
        {
            "type": "oauth",
            "access": "-".join(("stale", "access")),
            "expires": int(time.time() * 1000) - 60_000,
            "refresh": stub_idp.current_refresh,
            "email": "owner@example.test",
        },
    )
    auth.close()
    try:
        yield type(
            "Mesh",
            (),
            {
                "a": server_a,
                "b": server_b,
                "network_id": record.network_id,
                "owner": server_a.identity.device_id,
                "borrower": server_b.identity.device_id,
                "idp": stub_idp,
            },
        )
    finally:
        server_b.stop()


def _share(mesh: Any) -> None:
    # No ``--network``: this device is in exactly one, which is how an operator types it.
    assert _lop_network("credential", "share", STUB_PROVIDER, "--with", mesh.b.identity.name) == 0


def _pull(mesh: Any) -> dict[str, Any]:
    """``lop network credentials`` on B, as far as its relay: the leg-1 placement op."""
    found = store.find_own_relay(mesh.b.root)
    assert found is not None, "the borrower's relay published no record"
    reply = relay.control_request(found, "credential_placement", timeout=30.0)
    assert isinstance(reply, dict), reply
    detail = reply.get("detail")
    return detail if isinstance(detail, dict) else reply


def _pulled_or_held(mesh: Any, key: str) -> bool:
    """Pull on B, then: did the pull merge ``key``, or did B already hold it?

    ``credential share`` PUSHES the new row to B when it can (``share_push``), so a pull
    right after a share may find nothing left to merge. The invariant these cells need
    is that B holds the row once the pull has run, whichever path delivered it.
    """
    pulled = _pull(mesh)
    if key in pulled.get("changed", []):
        return True
    document = placement_mod.PlacementDocument.load(
        mesh.network_id, mesh.b.root, self_device=mesh.b.identity.device_id
    )
    return document.is_holder(key, mesh.b.identity.device_id)


def _borrower_client(mesh: Any) -> MeshCredentialClient:
    client = MeshCredentialClient.for_this_device(mesh.b.root)
    assert client is not None, "the borrower cannot borrow: the share never reached it"
    return client


def _audit(server: relay.RelayServer, event: str) -> list[dict[str, Any]]:
    server.audit.flush()
    return [row for row in server.audit.tail(500) if row.get("event") == event]


def test_an_mcp_borrow_follows_an_owner_rotation_over_both_relay_legs(mesh: Any) -> None:
    """A holder re-borrows the owner's current MCP token; no refresh copy exists.

    Both relay legs and the real client/store APIs are in the path. The rotation
    is persisted through ``McpTokenStorage`` itself, and only synthetic values
    are used.
    """
    from mcp.shared.auth import OAuthToken

    from local_operator.mcp.auth import McpTokenStorage
    from local_operator.providers.auth_store import AuthStore

    url = "https://mcp.rotation.test/mcp"
    key = f"mcp:{url}"
    auth = AuthStore(config_dir=mesh.a.root)
    try:
        storage = McpTokenStorage(url, auth)
        asyncio.run(
            storage.set_tokens(
                OAuthToken.model_validate(
                    {
                        "access_token": "synthetic-access-one",
                        "refresh_token": "synthetic-refresh-one",
                        "expires_in": 3600,
                    }
                )
            )
        )
        assert _lop_network("credential", "share", key, "--with", mesh.b.identity.name) == 0
        assert _pulled_or_held(mesh, key)
        client = _borrower_client(mesh)

        first = client.request_grant_sync(key, provider="mcp-oauth")
        assert isinstance(first, Grant), first
        assert first.access_token == "synthetic-access-one"

        assert storage.store_refresh_result(
            OAuthToken.model_validate(
                {
                    "access_token": "synthetic-access-two",
                    "refresh_token": "synthetic-refresh-two",
                    "expires_in": 3600,
                }
            ),
            **{"presented_refresh_token": "synthetic-refresh-one"},
        )
        second = client.request_grant_sync(key, provider="mcp-oauth")
        assert isinstance(second, Grant), second
        assert second.access_token == "synthetic-access-two"
        assert second.grant_id != first.grant_id
    finally:
        auth.close()


def test_a_share_reaches_the_borrower_and_a_borrow_is_served_over_the_link(
    mesh: Any,
) -> None:
    """Q2's headline, inverted: pull learns the share, a grant arrives, ONE POST.

    Before the fix both halves failed on this exact path — the pull came back with
    ``changed: []`` and no file, and the grant came back ``owner_offline`` while the
    owner's IdP logged a POST.
    """
    _share(mesh)
    assert _pulled_or_held(mesh, STUB_PROVIDER)
    document = placement_mod.PlacementDocument.load(
        mesh.network_id, mesh.b.root, self_device=mesh.borrower
    )
    assert document.owner_of(STUB_PROVIDER) == mesh.owner
    assert document.is_holder(STUB_PROVIDER, mesh.borrower)

    grant = _borrower_client(mesh).request_grant_sync(STUB_PROVIDER, session_id="sess-1")
    assert isinstance(grant, Grant), grant
    assert grant.credential_ref.owner_device == mesh.owner
    assert grant.access_token and grant.access_token != "-".join(("stale", "access"))
    assert len(mesh.idp.posts) == 1, "the owner did not refresh exactly once"
    # The owner served it and the borrower received it: nothing arrived as a stray.
    assert all(link.stray_replies == 0 for link in mesh.b.links.values())


def _share_github(mesh: Any) -> None:
    """The ``github`` row on both devices, as a share leaves it."""
    from local_operator.network.credentials import github as github_mod

    for root in (mesh.a.root, mesh.b.root):
        document = placement_mod.PlacementDocument.load(
            mesh.network_id, root, self_device=mesh.owner
        )
        document.declare(
            github_mod.GITHUB_KEY,
            owner_device=mesh.owner,
            owner_device_name="owner",
            kind=github_mod.GITHUB_KIND,
            by=mesh.owner,
        )
        document.grant(github_mod.GITHUB_KEY, mesh.borrower, scope="device", by=mesh.owner)
        document.save()


@pytest.mark.parametrize("checked_first", [True, False], ids=["failed-check", "owner-just-away"])
def test_a_gh_login_lent_before_the_owner_was_updated_is_not_held(
    mesh: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, checked_first: bool
) -> None:
    """The borrower's relay runs throughout; the owner is updated, then goes away.

    The old owner is the real one with its grant put back into the earlier wire shape:
    a ``gh`` login, a full offline hold, and no word on what was lent.
    """
    import dataclasses

    from local_operator.network.credentials import github as github_mod
    from local_operator.network.credentials import owner as owner_mod
    from local_operator.network.credentials import renew_push
    from local_operator.network.credentials.github_source import (
        GithubSource,
        LendSource,
    )
    from local_operator.secrets import access
    from tests.unit.network.test_credentials_held_offline import (
        _restart_owner,
        _stop_owner,
    )
    from tests.unit.network.test_relay_e2e import serve_shaped_relay

    login = "gho_" + "madeup" * 6
    access.open_store(mesh.a.root, create=True).set("GITHUB_TOKEN", b"github_pat_made-up")
    _share(mesh)
    assert _pulled_or_held(mesh, STUB_PROVIDER)
    _share_github(mesh)
    broker = owner_mod.MeshCredentialBroker
    lend = broker._grant_from_owner_token

    async def old_source(_self: Any, root: Any, _minter: Any) -> LendSource:
        named = github_mod.Designation(repositories=("acme/one",), origin="explicit")
        return LendSource(github_mod.SOURCE_TOKEN, login, "none", named)

    def old_grant(self: Any, **kwargs: Any) -> Any:
        return dataclasses.replace(lend(self, **kwargs), lent_source="", lent_expires="")

    with monkeypatch.context() as old:
        old.setattr(GithubSource, "resolve", old_source)
        old.setattr(broker, "_grant_from_owner_token", old_grant)
        client = _borrower_client(mesh)
        leases = {n: client.request_grant_sync("github", session_id=n) for n in ("one", "two")}
        for lease in leases.values():
            assert isinstance(lease, Grant) and lease.access_token == login, lease
        # What the relay holds for its sessions, fetched from the same owner.
        relay_client = MeshCredentialClient.for_relay(mesh.b)
        assert relay_client is not None
        assert renew_push.renew_key(mesh.b, relay_client, mesh.owner, "github") == "renewed"
        assert renew_push.held_keys(mesh.b) == ["github"]

    def down(_self: Any, _token: str) -> Any:
        raise github_mod.GithubApiError("offline", "synthetic")

    monkeypatch.setattr(github_mod.GithubMinter, "authenticated_user", down)
    _stop_owner(mesh)
    soon = 5_000 if checked_first else -1
    first = leases["one"]
    assert isinstance(first, Grant)
    first.grant_expires_at_ms = int(time.time() * 1000) + soon
    if checked_first:
        updated = _restart_owner(mesh, monkeypatch)
        try:
            refused = client.request_grant_sync("github", session_id="one")
            assert isinstance(refused, BrokerError), "the gh login outlived the failed check"
            assert refused.code == github_mod.CODE_TOKEN_UNVERIFIED
            assert client.grants.peek("github", "two") is None
        finally:
            updated.stop()
        assert net_fixtures.wait_for(lambda: not any(k.alive for k in mesh.b.links.values()))

    def ask(asking: MeshCredentialClient, session: str) -> Any:
        return asking.request_grant_sync(
            "github", session_id=session, hold_fallback_session_ids=("one",)
        )

    sessions = ("one", "two", "a-subagent") if checked_first else ("one", "a-subagent")
    for session in sessions:
        after = ask(client, session)
        assert isinstance(after, BrokerError) and after.code == "owner_offline", (session, after)

    # The borrower restarts: nothing it kept on disk brings the login back.
    mesh.b.stop()
    kept = [path for path in tmp_path.rglob("*") if path.is_file()]
    assert any(path.is_relative_to(mesh.b.root) for path in kept)
    for path in kept:
        assert login.encode() not in path.read_bytes(), path
    again = serve_shaped_relay(
        mesh.b.root,
        monkeypatch,
        settings=relay.NetworkSettings(port=0, listen_address="127.0.0.1"),
        identity=mesh.b.identity,
        audit=mesh.b.audit,
    )
    again.bind()
    again.bind_control()
    again.start()
    try:
        assert renew_push.held_keys(again) == []
        after = ask(_borrower_client(mesh), "one")
        assert isinstance(after, BrokerError), after
    finally:
        again.stop()


def test_four_waiting_github_borrows_do_not_fail_a_model_borrow(
    mesh: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GitHub does not answer, and every slow-op worker of the owner is waiting for it."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from local_operator.network.credentials import github as github_mod
    from local_operator.secrets import access

    access.open_store(mesh.a.root, create=True).set("GITHUB_TOKEN", b"github_pat_made-up")
    release = threading.Event()
    asked = []

    def silent(_self: Any, _token: str) -> Any:
        asked.append(1)
        release.wait(20)
        raise github_mod.GithubApiError("offline", "synthetic")

    monkeypatch.setattr(github_mod.GithubMinter, "authenticated_user", silent)
    _share(mesh)
    assert _pulled_or_held(mesh, STUB_PROVIDER)
    _share_github(mesh)
    client = _borrower_client(mesh)
    try:
        with ThreadPoolExecutor(max_workers=relay.SLOW_OP_WORKERS) as pool:
            waiting = [
                pool.submit(client.request_grant_sync, "github", session_id=f"gh-{n}")
                for n in range(relay.SLOW_OP_WORKERS)
            ]
            assert net_fixtures.wait_for(lambda: bool(asked))
            time.sleep(0.3)  # the other three reach the owner and join the same check
            assert not any(ask.done() for ask in waiting)
            grant = client.request_grant_sync(STUB_PROVIDER, session_id="model")
            assert isinstance(grant, Grant), grant
            refusals = [ask.result(15) for ask in waiting]
        codes = {r.code for r in refusals if isinstance(r, BrokerError)}
        assert len(refusals) == relay.SLOW_OP_WORKERS and codes == {
            github_mod.CODE_TOKEN_UNVERIFIED
        }, refusals
        assert len(asked) == 1
    finally:
        release.set()


def test_a_frame_that_cannot_be_answered_costs_the_owner_nothing(mesh: Any) -> None:
    """The ORDERING half of Q2: a request whose reply cannot be matched is refused FIRST.

    Sent with ``link.send`` because ``request`` is exactly the call that, for a frame
    with no ``req``, gives up without waiting. The owner answers with a refusal the
    borrower can only count as a stray — and it must not have spent a token POST, or
    written a grant into its audit, on the way.
    """
    _share(mesh)
    _pull(mesh)
    link, _reason = mesh.b._ensure_link_with_reason(mesh.owner)  # noqa: SLF001 — the dial seam
    assert link is not None
    strays = link.stray_replies
    sent = link.send(
        {
            "op": "net_broker",
            "kind": "grant",
            "key": STUB_PROVIDER,
            "provider": STUB_PROVIDER,
            "from_device": mesh.borrower,
            "for_session": "sess-noreq",
            "model_id": "stub-model",
        }
    )
    assert sent
    assert net_fixtures.wait_for(
        lambda: link.stray_replies > strays
    ), "the owner never answered at all"
    assert mesh.idp.posts == [], "an unmatchable request spent the owner's refresh token"
    assert _audit(mesh.a, "credential.grant") == []


def test_a_failure_report_reaches_the_owners_broker(mesh: Any) -> None:
    """Q7: a real report carries the borrower's session and must still be HEARD.

    The report is sent with a session id, as ``rotate_sibling`` always sends it. Before
    the fix that id travelled as ``session_id``, which the owner's chokepoint reads as
    "act on a session I own" and refuses, so the owner's report arm never ran from a real
    turn. The owner's own ``credential.report`` audit record is the proof it ran.
    """
    _share(mesh)
    _pull(mesh)
    found = store.find_own_relay(mesh.b.root)
    assert found is not None
    reply = relay.control_request(
        found,
        "credential_report",
        timeout=30.0,
        credential_key=STUB_PROVIDER,
        kind="unavailable",
        session_id="sess-7",
        model_id="stub-model",
    )
    assert isinstance(reply, dict)
    detail = reply.get("detail")
    assert isinstance(detail, dict) and detail.get("action") == "noted", reply
    records = _audit(mesh.a, "credential.report")
    assert records, "the report never reached the owner's broker"
    assert records[-1]["detail"]["sub"] == mesh.borrower
    assert records[-1].get("session_id") == "sess-7"


def test_a_revoked_borrower_is_refused_by_name(
    mesh: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    """Q4 on the real path: the refusal names the share, not the owner's build.

    ``credential revoke`` also takes ``broker_credential`` off B's member row, so the
    owner's TRANSPORT refuses before its broker can say ``not_a_holder`` — and that
    refusal used to reach B as "runs a build that cannot lend credentials", cached for
    five minutes as ``unsupported``.
    """
    _share(mesh)
    _pull(mesh)
    assert isinstance(
        _borrower_client(mesh).request_grant_sync(STUB_PROVIDER, session_id="sess-1"), Grant
    )
    capsys.readouterr()
    assert _lop_network("credential", "revoke", STUB_PROVIDER, "--from", mesh.b.identity.name) == 0
    # Q5: the receipt states the three latencies, including the one TTL does not bound.
    receipt = capsys.readouterr().out
    assert "new borrows by" in receipt and "refused now" in receipt, receipt
    assert "stays valid at the provider until the token expires" in receipt, receipt
    # B's own copy of the sharing list still names B (it has not pulled), so B really
    # asks: the refusal under test is the OWNER's answer, not a local short-circuit.
    refused = _borrower_client(mesh).request_grant_sync(STUB_PROVIDER, session_id="sess-2")
    assert isinstance(refused, BrokerError), refused
    assert refused.code == "not_a_holder", refused
    assert "does not share" in refused.message and "cannot lend" not in refused.message


def test_an_offline_owner_is_named_with_when_it_was_last_seen(mesh: Any) -> None:
    """Q6: "last seen never" for an owner that had served a grant seconds earlier.

    ``member.last_seen_at`` is stamped only by a rotation, so on a real row it is empty;
    the grant this device was just served is the sighting that counts.
    """
    _share(mesh)
    _pull(mesh)
    assert isinstance(
        _borrower_client(mesh).request_grant_sync(STUB_PROVIDER, session_id="sess-1"), Grant
    )
    mesh.a.stop()
    # WAIT OUT THE SHUTDOWN GAP rather than race it (review round 3, F2): ``stop``
    # shuts the owner's worker pool ~50 ms before it closes links, and this test is
    # about an owner that is GONE. The gap itself is its own test below.
    assert net_fixtures.wait_for(lambda: not any(link.alive for link in mesh.b.links.values()))
    offline = _borrower_client(mesh).request_grant_sync(STUB_PROVIDER, session_id="sess-2")
    assert isinstance(offline, BrokerError), offline
    assert offline.code == "owner_offline", offline
    assert "last seen just now" in offline.message, offline.message


def test_an_owner_that_is_shutting_down_reads_as_offline(mesh: Any) -> None:
    """F2 (review round 3): the owner mid-``stop`` answered ``internal`` in its own voice.

    ``RelayServer.stop`` shuts the slow-op pool FIRST and closes links ~50 ms later. A
    borrower whose link is still up in that gap gets "this device's relay is stopping",
    which was classified ``internal``, cached, and shown to the borrower as if its own
    relay were stopping. This holds the gap open deterministically by doing exactly
    ``stop``'s first step and nothing else.
    """
    _share(mesh)
    _pull(mesh)
    client = _borrower_client(mesh)
    assert isinstance(client.request_grant_sync(STUB_PROVIDER, session_id="sess-1"), Grant)
    pool, _slots = mesh.a._slow_executor()  # noqa: SLF001 — ``stop``'s own first step
    pool.shutdown(wait=False, cancel_futures=True)
    assert any(link.alive for link in mesh.b.links.values()), "the gap was not held open"
    stopping = _borrower_client(mesh).request_grant_sync(STUB_PROVIDER, session_id="sess-2")
    assert isinstance(stopping, BrokerError), stopping
    assert stopping.code == "owner_offline", stopping
    assert "relay is stopping" not in stopping.message, stopping.message


def test_a_static_key_revoke_says_the_copy_never_expires(
    mesh: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    """F3 (review round 3): the receipt promised "until the token expires" for a key
    that never expires. A static API key shared and then revoked must say the only true
    thing: a copy lives until the key is rotated at the provider — in the lines AND in
    the ``--json`` payload an incident script would read.
    """
    import json

    from local_operator.providers.auth_store import AuthStore

    auth = AuthStore(config_dir=mesh.a.root)
    auth.upsert_credential(
        "deepseek", {"type": "api_key", "key": "-".join(("static", "fixture", "value"))}
    )
    auth.close()
    peer = mesh.b.identity.name
    assert _lop_network("credential", "share", "deepseek", "--with", peer) == 0
    capsys.readouterr()
    assert _lop_network("credential", "revoke", "deepseek", "--from", peer) == 0
    receipt = capsys.readouterr().out
    assert "never expires" in receipt and "rotate the 'deepseek' key" in receipt, receipt
    assert "until the token expires" not in receipt, receipt

    from tests.unit.network.finite_recovery import restore_finite

    restore_finite(mesh.a.root, "deepseek", peer)
    capsys.readouterr()
    assert _lop_network("credential", "revoke", "deepseek", "--from", peer, "--json") == 0
    payload = json.loads(capsys.readouterr().out)
    assert "never expires" in payload["revocation"]["copied_bearer"], payload


_MISSING = object()


class _RetryReportFields(TypedDict, total=False):
    # Only this wire key may carry malformed values. An unrestricted **dict
    # could also bind control_request's typed local options (report_timeout).
    retry_after_ms: object


def test_a_report_with_a_garbled_retry_value_is_answered_not_crashed(mesh: Any) -> None:
    """QA round 2: a non-numeric ``retry_after_ms`` crashed the BORROWER's leg-1 handler.

    ``_LocalOps.report`` read it with a bare ``int(...)``: ``"abc"`` raised ``ValueError``
    and the control reply came back ``null`` — the same hole m1 closed on the owner's
    side, in the other direction. Each shape a peer or a skewed build could send —
    non-numeric, negative, absurdly large, ``NaN``, a container, missing — must reach the
    owner and come back with a DEFINED answer, over the real socket and the real link.
    """
    _share(mesh)
    _pull(mesh)
    found = store.find_own_relay(mesh.b.root)
    assert found is not None
    # ``10**400`` travels as a 401-digit JSON integer (review round 4, R4-M1).
    for value in ("abc", -5, 10**18, 10**400, "nan", [1], _MISSING):
        extra: _RetryReportFields = {} if value is _MISSING else {"retry_after_ms": value}
        reply = relay.control_request(
            found,
            "credential_report",
            timeout=30.0,
            credential_key=STUB_PROVIDER,
            kind="unavailable",
            session_id="sess-garbled",
            **extra,
        )
        assert isinstance(reply, dict), (value, reply)
        detail = reply.get("detail")
        assert isinstance(detail, dict) and detail.get("action") == "noted", (value, reply)


def test_a_pull_of_a_document_with_a_401_digit_field_still_merges(
    mesh: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R4-M1 over a socket: the owner's document carries 401-digit numbers on the WIRE.

    The owner's own serialiser would never write one (its loader passes every number
    through the boundary helper), so the reply is widened where a lying or skewed peer
    would widen it — after the document is built, before it is framed. B's relay must
    decode it off the real TCP link, merge it with the fields read as their fail-safe
    floor, and answer; before the helper was total the merge raised ``OverflowError``.
    """
    from local_operator.network.credentials import owner as owner_mod
    from local_operator.network.credentials import share_push

    # THIS CELL IS ABOUT THE PULL: the share's push would otherwise deliver the row
    # whenever B happens to hold a link to A, leaving the widened pull nothing to merge.
    monkeypatch.setattr(
        share_push,
        "push_share",
        lambda *a, **k: {"delivered": False, "outcome": "skipped:test_disabled"},
    )
    _share(mesh)
    original = owner_mod.MeshCredentialBroker.placement_frame

    def _widened(self: Any, link: Any, frame: dict[str, Any]) -> dict[str, Any]:
        detail = original(self, link, frame)
        document = detail.get("document")
        if isinstance(document, dict):
            document["epoch"] = 10**400
            for row in document.get("credentials") or []:
                row["doc_rev"] = 10**400
                row["declared_at"] = 10**400
        return detail

    monkeypatch.setattr(owner_mod.MeshCredentialBroker, "placement_frame", _widened)
    detail = _pull(mesh)
    assert detail.get("changed") == [STUB_PROVIDER], detail
    assert "skipped" not in detail, detail
    assert isinstance(
        _borrower_client(mesh).request_grant_sync(STUB_PROVIDER, session_id="s-w"), Grant
    )


# ---------------------------------------------------------------------------
# Q1 (review round 1): the STORE path's report must name the lent row
# ---------------------------------------------------------------------------


class _NoLocalRows:
    """The local half of a ``MeshAwareAuthStore``, never consulted on this path.

    ``rotate_sibling`` only reaches the local store when the mesh does not claim
    the failure, and the bearer handed in below is exactly what the grant cache is
    holding — so the ``api_key`` arm attributes it before any local read. The
    methods exist so a regression that falls through fails an assertion instead of
    an ``AttributeError``.
    """

    def list_credentials(self, provider: str) -> list[Any]:
        return []

    def rotate_sibling(self, *args: Any, **kwargs: Any) -> bool:
        return False


def test_the_stores_report_carries_the_lent_rows_id_over_the_link(mesh: Any) -> None:
    """Q1: a report raised through ``MeshAwareAuthStore`` targets the row it was lent.

    ``providers/failover`` reaches the owner through
    ``MeshAwareAuthStore.rotate_sibling`` → ``_report_failure`` → ``report_sync`` —
    the path a real turn uses, and the one the direct ``report_sync`` cells do not
    traverse. With the drop BEFORE the report, the grant cache was already empty
    when the id was read, so the frame carried no id and the owner refreshed its
    FIRST row: on this two-row owner — row 1 model-blocked so the lend lands on row
    2 — the refresh token the IdP sees is the observable, and it must be row 2's.
    """
    from local_operator.network.credentials import store as credentials_store
    from local_operator.providers.auth_store import AuthStore
    from local_operator.providers.failover import ProviderError

    _share(mesh)
    _pull(mesh)

    store = AuthStore(config_dir=mesh.a.root)
    try:
        rows = store.list_credentials(STUB_PROVIDER)
        assert len(rows) == 1, rows
        first = rows[0]
        token0 = mesh.idp.current_refresh
        second = store.upsert_credential(
            STUB_PROVIDER,
            {
                "type": "oauth",
                "access": "-".join(("row2", "stale")),
                "expires": int(time.time() * 1000) - 60_000,
                "refresh": token0,
                "email": "row2@example.test",
            },
        )
        assert second.id != first.id
        # Row 1 is out of rotation FOR THIS MODEL ONLY — a real block row, so the
        # owner's resolve skips it for the lend while it stays in the id space a
        # report's first-row fallback would pick. That is exactly the two-row shape
        # the fallback can mis-target.
        store.block_credential(first.id, STUB_PROVIDER, block_scope="model:fable", block_ms=600_000)

        client = _borrower_client(mesh)
        grant = client.request_grant_sync(
            STUB_PROVIDER, session_id="sess-inv", model_id="claude-fable-5"
        )
        assert isinstance(grant, Grant), grant
        assert grant.credential_ref.credential_id == second.id, grant
        assert mesh.idp.posts == [token0], mesh.idp.posts

        row2 = next(r for r in store.list_credentials(STUB_PROVIDER) if r.id == second.id)
        token_after_lend = str(row2.data.get("refresh") or "")
        assert token_after_lend and token_after_lend != token0, token_after_lend
        # Expire row 2 again through the product's own write path, so a refresh
        # aimed at it POSTs — and the token it posts is by construction the one the
        # report resolved.
        store.upsert_credential(
            STUB_PROVIDER,
            {
                "type": "oauth",
                "access": "-".join(("row2", "expired-again")),
                "expires": int(time.time() * 1000) - 60_000,
                "refresh": token_after_lend,
                "email": "row2@example.test",
            },
        )

        side = credentials_store.MeshAwareAuthStore(
            _NoLocalRows(), mesh=client, config_dir=mesh.b.root
        )
        rotated = side.rotate_sibling(
            STUB_PROVIDER,
            "sess-inv",
            ProviderError(401, "invalid_grant"),
            str(grant.access_token),
        )
        assert rotated is False, rotated  # no local sibling: the report IS the answer

        assert mesh.idp.posts == [token0, token_after_lend], (
            "the owner refreshed a row other than the one the grant named: "
            f"{mesh.idp.posts!r} — row 2's pre-report token is {token_after_lend!r}, "
            f"the never-lent row 1's is {token0!r}"
        )
        # The never-lent row is untouched in the other direction too.
        after = [
            r
            for r in store.list_credentials(STUB_PROVIDER, include_disabled=True)
            if r.id == first.id
        ]
        assert after and after[0].disabled_cause is None, after
        assert str(after[0].data.get("refresh") or "") == token0, after[0].data
    finally:
        store.close()


@pytest.mark.parametrize("broker_only", [False, True])
def test_native_lifecycle_registered_cadence_uses_real_login_and_idp_refresh(mesh, broker_only):
    """The lifecycle producer must be native writes, never test-seeded counters."""
    import asyncio

    from local_operator.network import definitions
    from local_operator.network.credentials import lifecycle
    from local_operator.providers.auth_store import AuthStore

    definitions.stop_syncer(mesh.a)
    definitions.stop_syncer(mesh.b)
    _share(mesh)
    _pull(mesh)
    if broker_only:
        with store.mutate(mesh.network_id, mesh.a.root) as record:
            record.self_capabilities = ["broker_credential"]
            store.save(record, mesh.a.root)
    clock = definitions.DefinitionsSyncer(mesh.a)
    auth = AuthStore(db_path=mesh.a.root / "auth.db", config_dir=mesh.a.root)
    try:
        native = auth.list_credentials(STUB_PROVIDER)[0]
        incarnation = auth.native_login_incarnation(native.id)
        clock.tick(now=1000)
        observed = lifecycle.LifecycleStore(mesh.network_id, mesh.b.root)
        baseline = observed.load().high_water
        ident = next(iter(baseline))
        assert baseline[ident] == (1, 1)
        # The real rotating loopback IdP is exercised, not a replacement upsert
        # mislabeled as refresh. Existing native identity and login marker persist.
        assert asyncio.run(auth.ensure_oauth_fresh(native.id)) is not None
        assert auth.native_login_incarnation(native.id) == incarnation
        clock.tick(now=1061)
        assert observed.load().high_water[ident] == (1, 2)
        auth.delete_credentials_for_provider(STUB_PROVIDER)
        clock.tick(now=1122)
        assert observed.load().high_water[ident] == (1, 3)
        auth.upsert_credential(
            STUB_PROVIDER,
            {
                "type": "oauth",
                "access": "test-new-access",
                "refresh": "test-new-refresh",
                "expires": 9999999999999,
                "email": "owner@example.test",
            },
        )
        clock.tick(now=1183)
        assert observed.load().high_water[ident] == (2, 4)
    finally:
        auth.close()
