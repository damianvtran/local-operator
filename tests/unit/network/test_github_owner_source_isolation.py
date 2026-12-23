"""The GitHub source must not queue behind unrelated default-executor work.

Only synthetic login material and the existing loopback owner fixture are used.
A deliberately occupied executor proves the failure domain, not the historical
occupant of the operator's keychain. All workers are released before teardown.
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any

import pytest

from local_operator.network.credentials import github as github_mod
from local_operator.network.credentials import owner as owner_mod
from tests.unit.network import test_github_designation_refresh as relay_fixtures
from tests.unit.network import test_github_source_ladder as source_fixtures
from tests.unit.network.test_github_designation_refresh import _lop_network_json
from tests.unit.network.test_github_source_ladder import _ask, _owner_for
from tests.unit.network.test_relay_e2e import devices  # noqa: F401 — pytest fixture

# Reuse the existing pytest fixture objects, not a second owner/relay rig.
env = source_fixtures.env
github_api = source_fixtures.github_api
app_keypair = source_fixtures.app_keypair
github_mesh = relay_fixtures.github_mesh


def test_occupied_default_workers_do_not_starve_a_github_grant(
    env: Any, github_api: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _owner_for(env, github_api, github_mod.SOURCE_TOKEN, monkeypatch=monkeypatch) as rig:
        release = threading.Event()
        entered = [threading.Event(), threading.Event()]

        def unrelated(index: int) -> None:
            entered[index].set()
            assert release.wait(5), "the test must release each owned worker"

        async def occupy() -> list[Any]:
            loop = asyncio.get_running_loop()
            return [loop.run_in_executor(None, unrelated, i) for i in range(2)]

        futures = rig.broker._loop.submit(occupy(), timeout=2)
        assert all(event.wait(2) for event in entered)
        # Scale only the handler budget; the stored token and actual owner grant path
        # stay real. Main waits behind these workers and answers rate_limited.
        rig.broker._op_deadline_s = owner_mod.HANDLER_WAIT_MARGIN_S + 1
        try:
            detail = _ask(rig)
            print("SOURCE_ISOLATION_RESULT", detail.get("kind"), detail.get("code"))
            assert detail.get("kind") == "grant", detail.get("code")
        finally:
            release.set()

            async def settled() -> None:
                await asyncio.gather(*futures)

            rig.broker._loop.submit(settled(), timeout=2)


def test_owner_checks_the_token_once_per_window_and_after_invalidation(
    env: Any, github_api: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.unit.network.test_credentials_github import BORROWER_DEVICE

    with _owner_for(env, github_api, github_mod.SOURCE_TOKEN, monkeypatch=monkeypatch) as rig:
        clock = [100.0]
        rig.broker._github_source._clock = lambda: clock[0]
        calls = github_api.user_requests
        for _ in range(3):
            assert _ask(rig)["kind"] == "grant"
        assert len(calls) == 1
        clock[0] += 301
        assert _ask(rig)["kind"] == "grant"
        assert len(calls) == 2
        rig.broker.revoke_outstanding("github", BORROWER_DEVICE)
        assert _ask(rig)["kind"] == "grant"
        assert len(calls) == 3
        rig.broker.revoke_all_outstanding(cause="panic")
        assert _ask(rig)["kind"] == "grant"
        assert len(calls) == 4


def test_whole_read_timeout_is_single_flight_and_never_starts_replacement_workers(
    env: Any, github_api: Any, monkeypatch: pytest.MonkeyPatch, caplog: Any
) -> None:
    from local_operator.network.credentials import github_source
    from tests.unit.network.test_github_source_ladder import PAT

    with _owner_for(env, github_api, github_mod.SOURCE_TOKEN, monkeypatch=monkeypatch) as rig:
        release = threading.Event()
        calls = []

        def stuck(_root: Any) -> str:
            calls.append(threading.get_ident())
            assert release.wait(3)
            return PAT

        monkeypatch.setattr(github_mod, "read_token_secret", stuck)
        monkeypatch.setattr(github_source, "SOURCE_TIMEOUT_S", 0.04)
        try:
            for _ in range(3):
                detail = _ask(rig)
                assert detail["kind"] == "error" and detail["code"] == "rate_limited"
                assert detail["reason"] == "owner_busy"
            assert any("flight_age_ms" in r.message for r in caplog.records)
            assert len(calls) == 1
            # Revoke while an abandoned read is still running. Its result must
            # not be remembered by the next epoch or be returned to a new caller.
            rig.broker.revoke_all_outstanding(cause="panic")
        finally:
            release.set()
            rig.broker._github_source._thread.join(2)
        assert rig.broker._github_source._confirmed is None
        assert not rig.broker._github_source._thread.is_alive()


def test_concurrent_different_sessions_join_the_same_source_read(
    env: Any, github_api: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from tests.unit.network.test_github_source_ladder import PAT

    with _owner_for(env, github_api, github_mod.SOURCE_TOKEN, monkeypatch=monkeypatch) as rig:
        started = threading.Event()
        release = threading.Event()
        calls = []

        def read(_root: Any) -> str:
            calls.append(1)
            started.set()
            assert release.wait(3)
            return PAT

        monkeypatch.setattr(github_mod, "read_token_secret", read)
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(_ask, rig, for_session=f"synthetic-{i}") for i in range(4)]
            try:
                assert started.wait(2)
            finally:
                release.set()
            assert all(f.result(3)["kind"] == "grant" for f in futures)
        assert len(calls) == 1


@pytest.mark.parametrize("sleeping", [False, True])
def test_a_token_github_stopped_accepting_is_not_lent_after_the_window(
    env: Any, github_api: Any, monkeypatch: pytest.MonkeyPatch, sleeping: bool
) -> None:
    with _owner_for(env, github_api, github_mod.SOURCE_TOKEN, monkeypatch=monkeypatch) as rig:
        clock = [0.0]
        rig.broker._github_source._clock = lambda: 0.0 if sleeping else clock[0]
        if sleeping:
            rig.broker._github_source._wall_clock = lambda: clock[0]
        assert _ask(rig)["kind"] == "grant"
        github_api.user_status = 401
        clock[0] = 301
        assert _ask(rig)["code"] == github_mod.CODE_TOKEN_UNUSABLE


def test_a_removed_token_is_refused_at_the_next_ask_inside_the_window(
    env: Any, github_api: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The check is remembered; the token is not."""
    with _owner_for(env, github_api, github_mod.SOURCE_TOKEN, monkeypatch=monkeypatch) as rig:
        assert _ask(rig)["kind"] == "grant"

        def removed(_root: Any) -> str:
            raise github_mod.GithubTokenError("absent", "synthetic removal")

        monkeypatch.setattr(github_mod, "read_token_secret", removed)
        assert _ask(rig)["code"] == "no_local_credential"


@pytest.fixture()
def borrower(
    request: pytest.FixtureRequest, env: Any, github_api: Any, monkeypatch: pytest.MonkeyPatch
) -> Any:
    """A client borrowing from a real owner: a limited token, or ``param`` = the App."""
    from types import SimpleNamespace

    from local_operator.network import relay, store
    from local_operator.network.credentials.client import MeshCredentialClient
    from tests.unit.network.test_credentials_github import (
        BORROWER_DEVICE,
        _seed_borrower_network,
    )

    source = getattr(request, "param", github_mod.SOURCE_TOKEN)
    pem = ""
    if source == github_mod.SOURCE_APP:
        pem = request.getfixturevalue("app_keypair")[0]
    with _owner_for(env, github_api, source, pem=pem, monkeypatch=monkeypatch) as rig:
        _seed_borrower_network(env.root, "n_gh")
        client = MeshCredentialClient(
            root=env.root, self_device=BORROWER_DEVICE, network_id="n_gh", placement=rig.document
        )
        calls = []
        response = [None]

        def ask(_record: Any, op: str, **fields: Any) -> Any:
            assert op == "credential_grant"
            calls.append(fields)
            detail = response[0] or _ask(rig, for_session=fields.get("session_id", ""))
            return {"op": "ack", "detail": detail}

        monkeypatch.setattr(store, "find_own_relay", lambda _root: object())
        monkeypatch.setattr(relay, "control_request", ask)
        yield SimpleNamespace(rig=rig, client=client, calls=calls, response=response)


def test_current_permission_lease_survives_a_proactive_lookup_timeout(borrower: Any) -> None:
    import time

    from local_operator.network.credentials.types import Grant

    b = borrower
    original = b.client.request_grant_sync("github", session_id="synthetic")
    assert isinstance(original, Grant)
    original.grant_expires_at_ms = int(time.time() * 1000) + 60_000
    original_expiry = original.grant_expires_at_ms
    b.response[0] = {"kind": "error", "code": "owner_busy", "key": "github"}
    served = b.client.request_grant_sync("github", session_id="synthetic")
    assert served is original
    assert served.grant_expires_at_ms == original_expiry
    from local_operator.network.credentials.effective import effective_access

    assert (
        effective_access("github", root=b.rig.env.root, mesh=b.client).state == "effective_borrow"
    )
    assert len(b.calls) == 2, "one ordinary borrow and one proactive ask, not a storm"
    print("CURRENT_LEASE_RESULT", {"served": True, "extended": False, "asks": len(b.calls)})


def test_expired_lease_inside_its_hold_is_served_held_while_the_owner_is_busy(
    borrower: Any,
) -> None:
    """Busy is bridged by the offline hold (incident 2026-11-17), never as the lease.

    Before, an expired lease was refused on ``owner_busy`` even with hours of hold
    left; now ``_held_or`` serves it MARKED held, bounded by its hold end, with one
    ask and no retry. ``test_credentials_busy_hold.py`` pins the fences.
    """
    import time

    from local_operator.network.credentials.types import Grant

    b = borrower
    original = b.client.request_grant_sync("github", session_id="synthetic")
    assert isinstance(original, Grant)
    original.grant_expires_at_ms = int(time.time() * 1000) - 1
    b.response[0] = {"kind": "error", "code": "owner_busy", "key": "github"}
    served = b.client.request_grant_sync("github", session_id="synthetic")
    assert isinstance(served, Grant) and served.held_offline
    assert served.access_token == original.access_token
    assert served.held_until_ms <= original.hold_until_ms
    assert len(b.calls) == 2, "served from the hold: no retry"


@pytest.mark.parametrize("expired,forced", [(True, False), (False, True)])
def test_expired_past_its_hold_or_force_refreshed_grant_is_never_reused(
    borrower: Any, expired: bool, forced: bool
) -> None:
    import time

    from local_operator.network.credentials.types import BrokerError, Grant

    b = borrower
    original = b.client.request_grant_sync("github", session_id="synthetic")
    assert isinstance(original, Grant)
    original.grant_expires_at_ms = int(time.time() * 1000) + (-1 if expired else 60_000)
    if expired:
        # The hold ended with the lease: nothing may bridge the busy owner.
        original.hold_until_ms = original.grant_expires_at_ms
    b.response[0] = {"kind": "error", "code": "owner_busy", "key": "github"}
    refused = b.client.request_grant_sync("github", session_id="synthetic", force_refresh=forced)
    assert isinstance(refused, BrokerError) and refused.code == "owner_busy"
    assert len(b.calls) == 3, "only one bounded retry"


@pytest.mark.parametrize("ending", ["revoke", "panic", "answered-deny"])
def test_revocation_and_panic_never_reuse_a_current_github_lease(
    borrower: Any, ending: str
) -> None:
    import time

    from local_operator.network import store
    from local_operator.network.credentials.types import BrokerError, Grant
    from tests.unit.network.test_credentials_github import BORROWER_DEVICE, OWNER_DEVICE

    b = borrower
    original = b.client.request_grant_sync("github", session_id="synthetic")
    assert isinstance(original, Grant)
    original.grant_expires_at_ms = int(time.time() * 1000) + 60_000
    b.response[0] = {"kind": "error", "code": "owner_busy", "key": "github"}
    if ending == "revoke":
        b.rig.document.revoke("github", BORROWER_DEVICE, by=OWNER_DEVICE)
        b.rig.document.save()
    elif ending == "panic":
        with store.mutate("n_gh", b.rig.env.root) as record:
            record.trust = "untrusted"
            store.save(record, b.rig.env.root)
    else:
        b.response[0] = {"kind": "error", "code": "not_a_holder", "key": "github"}
    answer = b.client.request_grant_sync("github", session_id="synthetic")
    assert isinstance(answer, BrokerError)
    assert answer.code == "not_a_holder"
    assert b.client.grants.peek("github", "synthetic") is None
    assert len(b.calls) <= 2, "a policy answer must not be retried"


@pytest.mark.parametrize("how", ["renewal", "forced"])
def test_a_gh_lend_from_before_ends_at_the_next_ask(
    borrower: Any, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    """A borrower still holding a gh login from an earlier version, owner updated.

    The held grant has hours of offline hold left, and none of it is used: an
    owner that ANSWERS ends the hold, whatever the hold's own end says.
    """
    import time

    from local_operator.network.credentials import mcp_state
    from local_operator.network.credentials.types import BrokerError, Grant
    from tests.unit.network.test_github_source_ladder import GHO, _seed_gh_login

    b = borrower
    root = b.rig.env.root
    held = b.client.request_grant_sync("github", session_id="synthetic")
    assert isinstance(held, Grant)
    held.access_token = GHO
    if how == "renewal":
        held.grant_expires_at_ms = int(time.time() * 1000) - 1
    # The owner now has only a gh login.
    _seed_gh_login(b.rig.env.home, GHO)
    monkeypatch.setattr(github_mod, "resolve_source", lambda *a, **k: github_mod.SOURCE_GH)
    refused = b.client.request_grant_sync(
        "github", session_id="synthetic", force_refresh=how == "forced"
    )
    assert isinstance(refused, BrokerError), refused
    assert refused.code == github_mod.CODE_LIMITED_TOKEN_REQUIRED
    assert github_mod.limited_token_url() in refused.message
    assert github_mod.SAVE_TOKEN_COMMAND in refused.message
    assert GHO not in refused.message
    assert b.client.grants.peek("github", "synthetic") is None
    # The reason outlives this process, so a status surface can still give the step.
    assert mcp_state.load("n_gh", root)["github"]["code"] == refused.code
    # And with the owner away afterwards there is nothing left to serve from a hold.
    b.response[0] = {"kind": "error", "code": "owner_offline", "key": "github"}
    after = b.client.request_grant_sync("github", session_id="synthetic")
    assert isinstance(after, BrokerError)


def test_borrower_retries_only_the_new_code_and_stops_after_one_retry(
    borrower: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.network.credentials.types import BrokerError, Grant

    b = borrower
    responses = [
        BrokerError(code="owner_busy", key="github"),
        b.client.request_grant_sync("github", session_id="fixture-only"),
    ]
    assert isinstance(responses[1], Grant)
    calls = []

    def once(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return responses[min(len(calls) - 1, 1)]

    monkeypatch.setattr(b.client, "_request_grant_once", once)
    assert isinstance(b.client.request_grant_sync("github", session_id="new"), Grant)
    assert len(calls) == 2
    calls.clear()
    responses[:] = [BrokerError(code="github_limited_token_required", key="github")] * 2
    assert isinstance(b.client.request_grant_sync("github", session_id="new"), BrokerError)
    assert len(calls) == 1


# Actual argparse -> local control -> two paired TCP relays -> owner token source.
@pytest.mark.parametrize("recover", [True, False])
def test_real_two_relay_refresh_recovers_one_source_deadline(
    github_mesh: Any, monkeypatch: pytest.MonkeyPatch, recover: bool
) -> None:
    from local_operator.network import cli
    from local_operator.network.credentials import github_source

    release = threading.Event()
    reads = []

    def read(_root: Any) -> str:
        reads.append(1)
        assert release.wait(3)
        return "github_pat_synthetic"

    monkeypatch.setattr(github_mod, "resolve_source", lambda *a, **k: github_mod.SOURCE_TOKEN)
    # This cell is about the deadline; the check has its own cells in the ladder file.
    monkeypatch.setattr(github_mod, "check_limited_token", lambda *a, **k: "none")
    monkeypatch.setattr(github_mod, "read_token_secret", read)
    monkeypatch.setattr(github_source, "SOURCE_TIMEOUT_S", 0.04)
    original = cli._relay_answer
    codes = []

    def answer(*args: Any, **kwargs: Any) -> Any:
        detail = original(*args, **kwargs)
        codes.append(detail.get("code", detail.get("kind")))
        if (
            detail.get("code") == "rate_limited"
            and detail.get("reason") == "owner_busy"
            and recover
        ):
            release.set()
        return detail

    monkeypatch.setattr(cli, "_relay_answer", answer)
    try:
        if not recover:
            import argparse
            import io
            import json
            from contextlib import redirect_stdout

            parser = argparse.ArgumentParser(prog="lop")
            cli.add_parser(parser.add_subparsers(dest="command"))
            output = io.StringIO()
            with redirect_stdout(output):
                rc = cli.main(
                    parser.parse_args(["network", "credential", "refresh", "github", "--json"])
                )
            refusal = json.loads(output.getvalue())
            assert rc == 1 and refusal["code"] == "owner_busy"
            assert "could not finish reading" in refusal["message"]
            assert "too many credential requests" not in refusal["message"]
            assert codes == ["rate_limited", "rate_limited"]
            print("REAL_REFRESH_REFUSAL", refusal)
            return
        receipt = _lop_network_json("credential", "refresh", "github")
        assert receipt["ok"] is True and "access_token" not in receipt
        assert codes == ["rate_limited", "grant"]
        # The stored token is read afresh by the retry; only the check is remembered.
        assert len(reads) == 2
        print(
            "REAL_REFRESH_RESULT",
            {
                "ok": receipt["ok"],
                "codes": codes,
                "source_reads": len(reads),
                "verified_narrowing": bool(receipt.get("narrowing")),
            },
        )
    finally:
        release.set()


def test_owner_budget_timeout_names_only_default_executor_occupants(
    env: Any, github_api: Any, monkeypatch: pytest.MonkeyPatch, caplog: Any
) -> None:
    with _owner_for(env, github_api, github_mod.SOURCE_TOKEN, monkeypatch=monkeypatch) as rig:
        release = threading.Event()
        entered = [threading.Event(), threading.Event()]

        def held_worker(index: int, private_argument: str) -> None:
            entered[index].set()
            assert release.wait(4)

        async def occupy() -> list[Any]:
            return [
                asyncio.create_task(
                    asyncio.to_thread(held_worker, i, "NEVER_LOG_THIS_SYNTHETIC_VALUE")
                )
                for i in range(2)
            ]

        def queued_resolve() -> None:
            pass

        async def resolver(**_kwargs: Any) -> Any:
            return await asyncio.get_running_loop().run_in_executor(None, queued_resolve)

        futures = rig.broker._loop.submit(occupy(), timeout=2)
        assert all(event.wait(2) for event in entered)
        monkeypatch.setattr(rig.broker, "_resolve_once", resolver)
        rig.broker._op_deadline_s = owner_mod.HANDLER_WAIT_MARGIN_S + 1
        try:
            wire = _ask(rig)
            assert wire["code"] == "rate_limited" and wire["reason"] == "owner_busy"
            records = [
                r.message for r in caplog.records if "credential owner budget expired" in r.message
            ]
            assert len(records) == 1
            assert "held_worker" in records[0] and "queued_resolve" in records[0]
            assert (
                "queue_wait_ms" in records[0] and "NEVER_LOG_THIS_SYNTHETIC_VALUE" not in records[0]
            )
            assert len(records[0]) < 2000
        finally:
            release.set()

            async def settled() -> None:
                await asyncio.gather(*futures)

            rig.broker._loop.submit(settled(), timeout=2)


def test_owner_busy_does_not_erase_a_known_consent_denial(borrower: Any) -> None:
    import time

    from local_operator.network.credentials.types import BrokerError, Grant
    from tests.unit.network.test_credentials_github import OWNER_DEVICE

    b = borrower
    grant = b.client.request_grant_sync("github", session_id="synthetic")
    assert isinstance(grant, Grant)
    grant.grant_expires_at_ms = int(time.time() * 1000) + 60_000
    b.client.state.observe("github", "consent_withdrawn", owner_device=OWNER_DEVICE)
    b.client.state.save()
    b.response[0] = {"kind": "error", "code": "owner_busy", "key": "github"}
    assert isinstance(b.client.request_grant_sync("github", session_id="synthetic"), BrokerError)
    assert b.client.grants.peek("github", "synthetic") is None
    assert b.client.state.held_policy_refusal("github", OWNER_DEVICE) == "consent_withdrawn"


def test_a_revoke_during_the_source_read_is_not_reported_as_retryable_busy(
    env: Any, github_api: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from tests.unit.network.test_credentials_github import BORROWER_DEVICE, OWNER_DEVICE
    from tests.unit.network.test_github_source_ladder import PAT

    with _owner_for(env, github_api, github_mod.SOURCE_TOKEN, monkeypatch=monkeypatch) as rig:
        entered = threading.Event()
        release = threading.Event()

        def read(_root: Any) -> str:
            entered.set()
            assert release.wait(3)
            return PAT

        monkeypatch.setattr(github_mod, "read_token_secret", read)
        with ThreadPoolExecutor(max_workers=1) as pool:
            answer = pool.submit(_ask, rig)
            try:
                assert entered.wait(2)
                rig.document.revoke("github", BORROWER_DEVICE, by=OWNER_DEVICE)
                rig.document.save()
                rig.broker.revoke_outstanding("github", BORROWER_DEVICE)
            finally:
                release.set()
            assert answer.result(3)["code"] == "not_a_holder"
        assert rig.broker._github_source._confirmed is None


def test_a_panic_during_backoff_prevents_the_second_borrower_ask(
    borrower: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time
    from types import SimpleNamespace

    from local_operator.network import store
    from local_operator.network.credentials import client as client_mod
    from local_operator.network.credentials.types import BrokerError

    b = borrower
    b.response[0] = {"kind": "error", "code": "owner_busy", "key": "github"}
    sleeps = []

    def panic(delay: float) -> None:
        sleeps.append(delay)
        with store.mutate("n_gh", b.rig.env.root) as record:
            record.trust = "untrusted"
            store.save(record, b.rig.env.root)

    # The stdlib time module is shared across the pytest worker. Swapping the
    # client's binding keeps unrelated thread sleeps from triggering panic.
    stdlib_sleep = time.sleep
    monkeypatch.setattr(client_mod, "time", SimpleNamespace(monotonic=time.monotonic, sleep=panic))
    assert time.sleep is stdlib_sleep, "the borrower backoff fake must not intercept other threads"
    result = b.client.request_grant_sync("github", session_id="synthetic")
    assert isinstance(result, BrokerError) and result.code == "not_a_holder"
    assert len(b.calls) == 1 and sleeps == [0.25]


def test_isolated_source_preserves_the_owners_context(
    env: Any, github_api: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import contextvars

    marker = contextvars.ContextVar("synthetic_owner_scope", default=False)
    with _owner_for(env, github_api, github_mod.SOURCE_TOKEN, monkeypatch=monkeypatch) as rig:
        original = github_mod.resolve_source
        observed = []

        def source(root: Any) -> str:
            observed.append(marker.get())
            return original(root)

        monkeypatch.setattr(github_mod, "resolve_source", source)
        token = marker.set(True)
        try:
            assert _ask(rig)["kind"] == "grant"
        finally:
            marker.reset(token)
        assert observed and all(observed), "off-loop probing must preserve the owner's context"


def test_budget_timeout_keeps_a_base_shaped_borrowers_held_grant(
    borrower: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.network.credentials import client as client_mod
    from local_operator.network.credentials.types import BrokerError, Grant

    b = borrower
    held = b.client.request_grant_sync("github", session_id="legacy")
    assert isinstance(held, Grant)

    async def timeout(**kwargs: Any) -> Any:
        raise TimeoutError("synthetic owner budget")

    monkeypatch.setattr(b.rig.broker, "_resolve_once", timeout)
    wire = _ask(b.rig, for_session="legacy-budget")
    # Base borrowers do not understand the additive reason. Preserve their
    # actual transient-code set, not the new build's owner_busy exemption.
    monkeypatch.setattr(
        client_mod,
        "_TRANSIENT_REFUSALS",
        frozenset({"internal", "rate_limited", "quota_blocked", "unsupported"}),
    )
    legacy = BrokerError.from_detail({k: v for k, v in wire.items() if k != "reason"})
    b.client._held_or(legacy, "github", "legacy", force_refresh=False)
    kept = b.client.grants.peek("github", "legacy") is held
    assert kept, "a base-shaped borrower must retain its already-held grant"
    assert wire["code"] == "rate_limited" and wire["reason"] == "owner_busy"


def test_new_borrower_normalizes_the_additive_busy_reason_and_retries_once(borrower: Any) -> None:
    from local_operator.network.credentials.types import BrokerError

    b = borrower
    b.response[0] = {
        "kind": "error",
        "key": "github",
        "code": "rate_limited",
        "reason": "owner_busy",
    }
    result = b.client.request_grant_sync("github", session_id="new", force_refresh=True)
    assert isinstance(result, BrokerError) and result.code == "owner_busy"
    assert "could not finish reading" in result.message
    assert "too many credential requests" not in result.message
    assert len(b.calls) == 2
    row = b.client.state.observation("github")
    assert row is not None and row["status"] == "rate_limited" and row["reason"] == "owner_busy"
    remembered = b.client.cached_refusal("github")
    assert remembered is not None and remembered.code == "owner_busy"


def test_panic_evicts_the_confirmed_check_before_the_async_revoke_worker(
    env: Any, github_api: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from local_operator.network import relay

    with _owner_for(env, github_api, github_mod.SOURCE_TOKEN, monkeypatch=monkeypatch) as rig:
        assert _ask(rig)["kind"] == "grant"
        assert rig.broker._github_source._confirmed
        # A structural dispatch host, not a second listening relay/test server.
        server: Any = SimpleNamespace(**{owner_mod._BROKER_ATTR: rig.broker})
        entered, release = threading.Event(), threading.Event()

        def revoke(*args: Any) -> None:
            entered.set()
            assert release.wait(3)

        monkeypatch.setattr(owner_mod, "revoke_lent_on_panic", revoke)
        worker = relay.RelayServer._revoke_lent_on_panic(server, "n_gh")
        try:
            assert entered.wait(2)
            cache_empty = rig.broker._github_source._confirmed is None
            assert cache_empty, "panic must evict memory before the blocked worker"
        finally:
            release.set()
            worker.join(2)
        assert not worker.is_alive()


@pytest.mark.asyncio
async def test_source_deadline_and_flight_age_share_the_injected_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator.network.credentials import github_source

    source = github_source.GithubSource()
    clock = [100.0]
    source._clock = lambda: clock[0]
    source._wall_clock = lambda: 100.0
    entered, release = threading.Event(), threading.Event()

    def read(*args: Any) -> str:
        entered.set()
        assert release.wait(3)
        return ""

    monkeypatch.setattr(github_mod, "resolve_source", read)
    first = asyncio.create_task(source.resolve(None, None))
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        clock[0] += 13
        assert source.diagnostics()["flight_age_ms"] == 13_000
        with pytest.raises(github_source.SourceBusy):
            await source.resolve(None, None)
        release.set()
        with pytest.raises(github_source.SourceBusy):
            await first
    finally:
        release.set()
        await asyncio.gather(first, return_exceptions=True)
        source.close()


def test_explicit_refresh_retains_the_app_budget_and_busy_status_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from argparse import Namespace

    from local_operator.network import cli
    from local_operator.network.credentials import BROKER_OP_DEADLINE_S
    from local_operator.network.types import MeshRefusal

    calls = []

    def ask(*args: Any, **kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return {"kind": "error", "key": "github", "code": "not_a_holder"}

    monkeypatch.setattr(cli, "_relay_answer", ask)
    with pytest.raises(MeshRefusal):
        cli._cmd_credential_refresh(Namespace(key="github"))
    assert len(calls) == 1 and calls[0]["timeout"] == BROKER_OP_DEADLINE_S
    assert cli._refusal_words("owner_busy", "owner") == "owner is busy — try again shortly"


@pytest.mark.parametrize("key", ["anthropic", "mcp:https://synthetic.invalid/mcp"])
def test_other_family_budget_timeouts_keep_their_existing_code(
    env: Any, github_api: Any, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    from tests.unit.network.test_credentials_github import BORROWER_DEVICE, OWNER_DEVICE

    with _owner_for(env, github_api, github_mod.SOURCE_TOKEN, monkeypatch=monkeypatch) as rig:
        rig.document.declare(
            key,
            owner_device=OWNER_DEVICE,
            owner_device_name="owner",
            provider=key,
            identity_label="",
            by=OWNER_DEVICE,
        )
        rig.document.grant(key, BORROWER_DEVICE, scope="device", by=OWNER_DEVICE)
        rig.document.save()

        async def timeout(**kwargs: Any) -> Any:
            raise TimeoutError("synthetic owner budget")

        monkeypatch.setattr(rig.broker, "_resolve_once", timeout)
        wire = _ask(rig, key=key, provider=key)
        assert wire["code"] == "rate_limited" and "reason" not in wire


def test_missing_designation_is_an_explicit_refusal_not_an_assertion(
    env: Any, github_api: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.network.credentials.github_source import LendSource
    from local_operator.network.credentials.types import BrokerError
    from tests.unit.network.test_credentials_github import BORROWER_DEVICE

    with _owner_for(env, github_api, github_mod.SOURCE_TOKEN, monkeypatch=monkeypatch) as rig:

        async def missing(*args: Any) -> Any:
            return LendSource(github_mod.SOURCE_TOKEN, "synthetic-not-a-credential")

        monkeypatch.setattr(rig.broker._github_source, "resolve", missing)
        result = rig.broker._loop.submit(
            rig.broker._resolve_github(
                key="github",
                provider="github",
                for_session="synthetic",
                holder_scope="device",
                by=BORROWER_DEVICE,
            ),
            timeout=2,
        )
        assert isinstance(result, BrokerError) and result.code == "internal"
        assert "scope could not be verified" in result.message


def test_a_failed_check_answers_the_retries_that_follow_it(
    env: Any, github_api: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.network.credentials import github_source

    with _owner_for(env, github_api, github_mod.SOURCE_TOKEN, monkeypatch=monkeypatch) as rig:
        clock = [100.0]
        rig.broker._github_source._clock = lambda: clock[0]
        github_api.user_status = 503
        for n in range(4):
            detail = _ask(rig, for_session=f"synthetic-{n}")
            assert detail["code"] == github_mod.CODE_TOKEN_UNVERIFIED
        assert len(github_api.user_requests) == 1
        github_api.user_status = 200
        clock[0] += github_source.CHECK_RETRY_S
        assert _ask(rig)["kind"] == "grant"
        assert len(github_api.user_requests) == 2


def test_a_slow_check_is_shared_bounded_and_its_late_answer_used(
    env: Any, github_api: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three borrows and a copy of the same token: one call, and none waits it out."""
    import time
    from concurrent.futures import ThreadPoolExecutor

    from local_operator.network.credentials import github_source

    with _owner_for(env, github_api, github_mod.SOURCE_TOKEN, monkeypatch=monkeypatch) as rig:
        source, minter = rig.broker._github_source, rig.broker._github_minter
        release = threading.Event()
        asked = []
        real = minter.authenticated_user

        def slow(token: str) -> Any:
            asked.append(1)
            assert release.wait(5)
            return real(token)

        def copy() -> str:
            with pytest.raises(github_mod.GithubTokenError) as refused:
                github_mod.check_token_copy(
                    "secret:GITHUB_TOKEN", env.root, minter=minter, check=source.confirm
                )
            return refused.value.kind

        monkeypatch.setattr(minter, "authenticated_user", slow)
        monkeypatch.setattr(github_source, "CHECK_TIMEOUT_S", 0.4)
        began = time.monotonic()
        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                asks = [pool.submit(_ask, rig, for_session=f"synthetic-{i}") for i in range(3)]
                copied = pool.submit(copy)
                codes = {ask.result(3)["code"] for ask in asks}
                assert codes == {github_mod.CODE_TOKEN_UNVERIFIED}
                assert copied.result(3) == "unverified"
            assert _ask(rig)["code"] == github_mod.CODE_TOKEN_UNVERIFIED
            assert time.monotonic() - began < 2, "a caller waited for the whole slow call"
            assert len(asked) == 1
        finally:
            release.set()
            for thread in list(source._checking):
                thread.join(3)
        assert _ask(rig)["kind"] == "grant"
        assert len(asked) == 1, "GitHub's late answer was thrown away"


def test_an_unfinished_check_refuses_the_ask_and_leaves_confirmed_leases_alone(
    borrower: Any, github_api: Any
) -> None:
    """GitHub is down: nothing new is lent, nothing lent is cut short or extended."""
    import time

    from local_operator.network.credentials.types import BrokerError, Grant

    b = borrower
    source = b.rig.broker._github_source

    def borrow(session: str) -> Any:
        return b.client.request_grant_sync("github", session_id=session)

    leases = {name: borrow(name) for name in ("one", "two", "three")}
    assert all(isinstance(lease, Grant) for lease in leases.values())
    # "one" is close to its end, so its next ask goes to the owner.
    leases["one"].grant_expires_at_ms = int(time.time() * 1000) + 5_000
    ends = {n: (g.grant_expires_at_ms, g.hold_until_ms) for n, g in leases.items()}

    source.invalidate()  # the remembered yes has passed; GitHub must be asked again
    github_api.user_status = 503
    refused = borrow("new")
    assert isinstance(refused, BrokerError) and refused.code == github_mod.CODE_TOKEN_UNVERIFIED
    assert b.client.grants.peek("github", "new") is None
    asks = len(b.calls)
    for name, lease in leases.items():
        assert borrow(name) is lease, name
        assert (lease.grant_expires_at_ms, lease.hold_until_ms) == ends[name]
    assert len(b.calls) == asks + 1, "only the lease near its end asked the owner"

    # At its own end it stops, although its offline hold has hours left.
    leases["one"].grant_expires_at_ms = int(time.time() * 1000) - 1
    ended = borrow("one")
    assert isinstance(ended, BrokerError) and ended.code == github_mod.CODE_TOKEN_UNVERIFIED
    assert borrow("two") is leases["two"]

    # A definite answer ends all of them.
    source.invalidate()
    github_api.user_status = 401
    assert borrow("new").code == github_mod.CODE_TOKEN_UNUSABLE
    assert all(b.client.grants.peek("github", name) is None for name in leases)


def test_two_tokens_asked_about_in_turn_share_the_slots(
    env: Any, github_api: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One check per token however the asks alternate, and a cap on all of them."""
    from local_operator.network.credentials import github_source

    source = github_source.GithubSource()
    release = threading.Event()
    asked: list[str] = []

    def slow(token: str, *, minter: Any = None) -> str:
        asked.append(token)
        assert release.wait(5)
        return "none"

    monkeypatch.setattr(github_mod, "check_limited_token", slow)
    monkeypatch.setattr(github_source, "CHECK_TIMEOUT_S", 0.02)

    def refused(token: str) -> bool:
        with pytest.raises(github_mod.GithubTokenError) as caught:
            source.confirm(token)
        return caught.value.kind == "unverified"

    try:
        for _ in range(6):
            assert refused("upper") and refused("lower")
        assert sorted(asked) == ["lower", "upper"]
        for n in range(8):
            source.invalidate()  # a revoke forgets the answers, never the running calls
            assert refused(f"other-{n}")
        assert len(asked) == len(source._checking) == github_source.CHECK_SLOTS
    finally:
        release.set()
        source.close()
    assert not source._checking
