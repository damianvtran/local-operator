"""The bridge transport: owner pin, auth discipline, refusal mapping, PUT rules.

The real client is driven end to end against ``httpx.MockTransport``: every
assertion below is about bytes that would cross the wire (headers, bodies,
call counts), not about mocks standing in for the client's own logic. The
credential store is a small fake that mirrors ``AuthStore``'s surface
(``list_credentials`` / ``get_credential`` / ``ensure_oauth_fresh_or_raise``),
so the owner-pin rules run against rows, not against a resolver stub.
"""

from __future__ import annotations

import ast
import json
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest

from local_operator.providers.auth_store import AuthStoreError
from local_operator.team_bridge import client as tb_client
from local_operator.team_bridge.client import (
    CLOSED_VALIDATION_RULES,
    VALIDATION_SENTENCES,
    BridgeRefusal,
    BridgeSignInRequired,
    BridgeUnreachable,
    TeamBridgeClient,
)

pytestmark = pytest.mark.asyncio


@dataclass
class FakeRow:
    id: int
    data: dict[str, Any] = field(default_factory=dict)
    provider: str = "radient"
    credential_type: str = "oauth"
    disabled_cause: str | None = None


class FakeStore:
    """The credential seam, shaped like the exact surface the client uses."""

    def __init__(
        self,
        rows: list[FakeRow] | None = None,
        *,
        refresh: dict[str, Any] | None = None,
        refresh_error: Exception | None = None,
        switch_to: list[FakeRow] | None = None,
        switch_after: int | None = None,
    ) -> None:
        self.rows = list(
            rows
            if rows is not None
            else [FakeRow(1, data={"access": "token-1", "account_id": "acc_1"})]
        )
        self.refresh_calls: list[tuple[int, bool]] = []
        self.resolve_requests = 0
        self.list_calls = 0
        self._refresh = refresh
        self._refresh_error = refresh_error
        self._switch_to = switch_to
        self._switch_after = switch_after

    def _maybe_switch(self) -> None:
        self.resolve_requests += 1
        if (
            self._switch_to is not None
            and self._switch_after is not None
            and self.resolve_requests > self._switch_after
        ):
            self.rows = list(self._switch_to)

    def list_credentials(self, provider: str | None = None, include_disabled: bool = False):
        self.list_calls += 1
        self._maybe_switch()
        return [r for r in self.rows if provider is None or r.provider == provider]

    def get_credential(self, credential_id: int) -> FakeRow | None:
        self._maybe_switch()
        for row in self.rows:
            if row.id == credential_id:
                return row
        return None

    async def ensure_oauth_fresh_or_raise(
        self, credential_id: int, *, force: bool = False, row_guard=None
    ):
        self.refresh_calls.append((credential_id, force))
        if force and self._refresh_error is not None:
            raise self._refresh_error
        row = self.get_credential(credential_id)
        if row is None:
            return None
        if row_guard is not None:
            row_guard(row)
        data = dict(row.data)
        # Mirrors the real store's shape for these tests: the ordinary read
        # serves the stored row; the FORCED (post-401) path applies the
        # scripted refresh and rewrites the row's data in place.
        if force and self._refresh is not None:
            data.update(self._refresh)
            row.data.update(self._refresh)
        return data


def _ok(result: Any, status: int = 200) -> httpx.Response:
    return httpx.Response(status, json={"msg": "ok", "result": result})


def _err(status: int, code: str, *, details: dict[str, Any] | None = None) -> httpx.Response:
    body: dict[str, Any] = {"error": "refused", "code": code}
    if details:
        body["details"] = details
    return httpx.Response(status, json=body)


def _make_client(
    handler, *, store: Any = None, credential_id: int | None = None, config_dir: Path | None = None
) -> TeamBridgeClient:
    return TeamBridgeClient(
        config_dir,
        base_url="https://hub.example/v1",
        store=store or FakeStore(),
        transport=httpx.MockTransport(handler),
        credential_id=credential_id,
    )


@pytest.fixture(autouse=True)
def _destination_open(monkeypatch: pytest.MonkeyPatch) -> None:
    # resolve_radient_oauth_access is deliberately no longer imported here: the
    # client resolves its own exact row (see the module docstring), so its
    # tests provision a store rather than patching the cascade resolver.
    monkeypatch.setattr(tb_client, "org_oauth_destination_allowed", lambda base: True)


# ---------------------------------------------------------------------------
# the owner pin (A1)
# ---------------------------------------------------------------------------


async def test_no_login_surfaces_without_any_request():
    """No OAuth row: §13.2's sign-in state, and ZERO traffic."""

    requests: list[httpx.Request] = []
    client = _make_client(lambda request: requests.append(request), store=FakeStore(rows=[]))

    with pytest.raises(BridgeSignInRequired):
        await client.status()
    assert requests == []


async def test_an_application_key_is_not_a_bridge_credential():
    """A key-only login proves a tenant, not the person — never a fallback."""

    key_row = FakeRow(1, data={"api_key": "rad-x"}, credential_type="api_key")
    requests: list[httpx.Request] = []
    client = _make_client(lambda request: requests.append(request), store=FakeStore(rows=[key_row]))

    with pytest.raises(BridgeSignInRequired):
        await client.status()
    assert requests == []


async def test_several_oauth_rows_refuse_rather_than_pick_a_mailbox():
    rows = [
        FakeRow(1, data={"access": "token-1", "account_id": "acc_1"}),
        FakeRow(2, data={"access": "token-2", "account_id": "acc_2"}),
    ]
    requests: list[httpx.Request] = []
    client = _make_client(lambda request: requests.append(request), store=FakeStore(rows=rows))

    with pytest.raises(BridgeSignInRequired):
        await client.status()
    assert requests == []


async def test_an_explicit_pin_selects_its_exact_row_among_several():
    rows = [
        FakeRow(1, data={"access": "token-1", "account_id": "acc_1"}),
        FakeRow(2, data={"access": "token-2", "account_id": "acc_2"}),
    ]
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["authorization"])
        return _ok({"available": True})

    client = _make_client(handler, store=FakeStore(rows=rows), credential_id=2)
    await client.status()
    assert seen == ["Bearer token-2"]


async def test_a_pin_pointing_at_a_removed_row_is_the_sign_in_state():
    requests: list[httpx.Request] = []
    client = _make_client(
        lambda request: requests.append(request), store=FakeStore(rows=[]), credential_id=7
    )
    with pytest.raises(BridgeSignInRequired):
        await client.status()
    assert requests == []


async def test_a_401_refreshes_the_exact_row_once_then_retries():
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["authorization"])
        if len(seen) == 1:
            return httpx.Response(401, json={"error": "unauthorized"})
        return _ok({"available": True})

    store = FakeStore(refresh={"access": "token-2"})
    client = _make_client(handler, store=store)

    result = await client.status()

    assert result == {"available": True}
    assert seen == ["Bearer token-1", "Bearer token-2"]
    # ONE FORCED refresh, of the EXACT pinned row (id 1) — the expiry clock may
    # still read fresh for a bearer the server already rejected. (The ordinary
    # resolution read is not a refresh: only ``force`` entries count.)
    assert [call for call in store.refresh_calls if call[1]] == [(1, True)]


async def test_a_second_401_stops_and_surfaces_the_sign_in_state():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "no"})

    store = FakeStore(refresh={"access": "token-2"})
    client = _make_client(handler, store=store)

    with pytest.raises(BridgeSignInRequired):
        await client.status()
    # Never a second refresh / loop: exactly one FORCED refresh, then stop.
    assert [call for call in store.refresh_calls if call[1]] == [(1, True)]


async def test_a_dead_grant_during_refresh_is_terminal():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "no"})

    store = FakeStore(refresh_error=AuthStoreError("grant refused"))
    client = _make_client(handler, store=store)

    with pytest.raises(BridgeSignInRequired):
        await client.status()


async def test_an_owner_mismatch_refuses_before_the_retry():
    """A re-login replacing the account behind the same row must not re-send."""

    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["authorization"])
        if len(seen) == 1:
            return httpx.Response(401, json={"error": "unauthorized"})
        return _ok({"available": True})

    store = FakeStore(refresh={"access": "token-2", "account_id": "acc_2"})
    client = _make_client(handler, store=store)

    with pytest.raises(BridgeSignInRequired):
        await client.status()
    assert seen == ["Bearer token-1"]  # the retry never left


async def test_a_refused_destination_names_the_configuration_remedy(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(tb_client, "org_oauth_destination_allowed", lambda base: False)
    requests: list[httpx.Request] = []
    client = _make_client(lambda request: requests.append(request))

    with pytest.raises(BridgeRefusal) as info:
        await client.status()

    assert info.value.code == "bridge_destination_refused"
    assert "RADIENT_ORG_ALLOW_NONCANONICAL_BASE" in info.value.message
    assert requests == []


# ---------------------------------------------------------------------------
# refusals (§6.5)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "status,code,retry",
    [
        (400, "invalid_request", None),
        (403, "bridge_not_available", None),
        (403, "bridge_disabled", None),
        (403, "recipient_unavailable", None),
        (409, "screening_required", None),
        (409, "invalid_transition", None),
        (409, "consent_version_unknown", None),
        (413, "payload_too_large", None),
        (422, "invalid_tenant", None),
        (429, "rate_limited", 7),
        (503, "messaging_unavailable", None),
    ],
)
async def test_the_server_code_maps_through_verbatim(status: int, code: str, retry: int | None):
    details = {"retry_after_seconds": retry} if retry is not None else None

    def handler(request: httpx.Request) -> httpx.Response:
        return _err(status, code, details=details)

    client = _make_client(handler)
    with pytest.raises(BridgeRefusal) as info:
        await client.status()

    refusal = info.value
    assert (refusal.code, refusal.http_status) == (code, status)
    if retry is not None:
        assert refusal.retry_after_seconds == retry
    else:
        assert refusal.retry_after_seconds is None


async def test_retry_after_falls_back_to_the_header():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429, json={"error": "slow down", "code": "rate_limited"}, headers={"Retry-After": "5"}
        )

    client = _make_client(handler)
    with pytest.raises(BridgeRefusal) as info:
        await client.status()
    assert info.value.retry_after_seconds == 5


async def test_consent_version_unknown_is_a_refresh_status_signal():
    def handler(request: httpx.Request) -> httpx.Response:
        return _err(409, "consent_version_unknown")

    client = _make_client(handler)
    with pytest.raises(BridgeRefusal) as info:
        await client.put_settings(
            state="active",
            consent_version="bridge_consent_v1",
            endpoint=None,
            expected_account_id="acc_1",
            tenant_id="tnt_1",
        )
    assert info.value.refreshes_status is True
    assert info.value.advice is None


async def test_transport_failure_is_its_own_class():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    client = _make_client(handler)
    with pytest.raises(BridgeUnreachable) as info:
        await client.status()
    assert info.value.code == "bridge_unreachable"
    assert info.value.http_status is None


async def test_a_2xx_without_a_result_is_not_a_success():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"msg": "ok"})

    client = _make_client(handler)
    with pytest.raises(BridgeRefusal) as info:
        await client.status()
    assert info.value.code == "bridge_invalid_response"


# The closed ``(field, rule)`` validation table, pinned against RFC §6.5. The
# rule set is CLOSED: a rule that ships undocumented, or a documented rule that
# silently disappears, fails here rather than drifting.
_EXPECTED_RULES: dict[str, set[str]] = {
    "label": {
        "empty",
        "too_long",
        "taken",
        "control_character",
        "invisible_character",
        "unsupported_space",
        "invalid_utf8",
    },
    "state": {"unknown_value", "no_endpoint", "resume_via_active"},
    "consented_via": {"unknown_value"},
    "tenant_id": {"required"},
    "body": {"malformed"},
}


def test_the_closed_validation_table_matches_the_rfc():
    assert {
        field: set(rules) for field, rules in CLOSED_VALIDATION_RULES.items()
    } == _EXPECTED_RULES


@pytest.mark.parametrize(
    "field,rule", sorted((f, r) for f, rules in _EXPECTED_RULES.items() for r in rules)
)
async def test_every_field_rule_case_renders_its_client_sentence_or_none(field: str, rule: str):
    """Every closed-table case: a user-fixable rule carries its sentence, a
    client bug carries none — never a sentence dressed up as advice."""

    def handler(request: httpx.Request) -> httpx.Response:
        return _err(400, "invalid_request", details={"field": field, "rule": rule})

    client = _make_client(handler)
    with pytest.raises(BridgeRefusal) as info:
        await client.put_settings(
            state="active",
            consent_version="bridge_consent_v1",
            endpoint=None,
            expected_account_id="acc_1",
            tenant_id="tnt_1",
        )

    expected = VALIDATION_SENTENCES.get((field, rule))
    assert info.value.advice == expected

    if field == "label" and rule in {
        "control_character",
        "invisible_character",
        "unsupported_space",
        "invalid_utf8",
    }:
        # The four character-class refusals share one sentence (the RFC's table
        # repeats it): one string, four rows, no drift.
        assert expected == (
            "That name contains characters that can't be used. "
            "Use plain letters, numbers and spaces."
        )


def test_the_label_sentences_are_the_rfcs_own():
    assert VALIDATION_SENTENCES[("label", "empty")] == "Give your agent a name."
    assert VALIDATION_SENTENCES[("label", "too_long")] == "Use 64 characters or fewer."
    assert VALIDATION_SENTENCES[("label", "taken")] == (
        "Another agent in your organization already uses that name. Choose a different one."
    )


# ---------------------------------------------------------------------------
# PUT rules (§5.2)
# ---------------------------------------------------------------------------


async def test_state_is_required_on_every_request():
    client = _make_client(lambda request: _ok({}))
    with pytest.raises(TypeError):
        await client.put_settings(consent_version="v1")  # type: ignore[call-arg]


@pytest.mark.parametrize("bundled", ["paused", "disabled"])
async def test_a_pause_or_opt_out_is_sent_alone(bundled: str):
    sent: list[httpx.Request] = []
    client = _make_client(lambda request: sent.append(request) or _ok({}))

    with pytest.raises(ValueError, match="sent alone"):
        await client.put_settings(state=bundled, label="My agent")
    assert sent == []

    # The name change as its own request is fine (state=active).
    await client.put_settings(
        state="active",
        consent_version="v1",
        label="My agent",
        endpoint=None,
        expected_account_id="acc_1",
        tenant_id="tnt_1",
    )
    assert len(sent) == 1


async def test_consent_echo_is_required_from_a_fresh_endpoint_or_from_disabled():
    sent: list[httpx.Request] = []
    client = _make_client(lambda request: sent.append(request) or _ok({}))

    with pytest.raises(ValueError, match="consent_version"):
        await client.put_settings(state="active", endpoint=None)
    with pytest.raises(ValueError, match="consent_version"):
        await client.put_settings(state="active", endpoint={"state": "disabled"})
    assert sent == []

    # A resume of a paused endpoint needs no consent...
    await client.put_settings(state="active", endpoint={"state": "paused"})
    # ...and an unknown endpoint lets the SERVER drive the 409 path.
    await client.put_settings(state="active")
    assert len(sent) == 2


async def test_consented_via_is_the_closed_set():
    sent: list[dict[str, Any]] = []
    client = _make_client(lambda request: sent.append(json.loads(request.content)) or _ok({}))

    with pytest.raises(ValueError, match="consented_via"):
        await client.put_settings(
            state="active",
            consent_version="v1",
            consented_via="email",
            endpoint=None,
            expected_account_id="acc_1",
            tenant_id="tnt_1",
        )

    await client.put_settings(
        state="active",
        consent_version="v1",
        consented_via="dialog",
        endpoint=None,
        expected_account_id="acc_1",
        tenant_id="tnt_1",
    )
    assert sent[-1]["consented_via"] == "dialog"


async def test_the_body_bound_is_checked_before_the_wire():
    client = _make_client(lambda request: _ok({}))
    with pytest.raises(BridgeRefusal) as info:
        await client.put_settings(
            state="active",
            consent_version="v1",
            label="x" * 5000,
            endpoint=None,
            expected_account_id="acc_1",
            tenant_id="tnt_1",
        )
    assert info.value.code == "payload_too_large"
    assert info.value.http_status == 413


async def test_tenant_id_rides_the_body_when_given():
    sent: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return _ok({"endpoint": None, "settings": {}})

    client = _make_client(handler)
    await client.put_settings(
        state="active",
        consent_version="v1",
        tenant_id="tnt_1",
        endpoint=None,
        expected_account_id="acc_1",
    )
    assert sent == [{"state": "active", "tenant_id": "tnt_1", "consent_version": "v1"}]


# ---------------------------------------------------------------------------
# allowlist (§6.1, §9)
# ---------------------------------------------------------------------------


def _entry(i: int) -> dict[str, Any]:
    return {"direction": "send", "effect": "allow", "target": {"endpoint_id": f"bep_{i}"}}


async def test_replace_set_bounds():
    sent: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return _ok({"allowlist": {"tenant_id": "tnt_1", "entries": []}})

    client = _make_client(handler)

    with pytest.raises(ValueError, match="at most 200"):
        await client.put_allowlist([_entry(i) for i in range(201)])

    await client.put_allowlist([_entry(i) for i in range(200)])
    assert len(sent[0]["entries"]) == 200

    # The clear is the empty REPLACE-SET: the key is present, deliberately.
    await client.put_allowlist([])
    assert sent[1] == {"entries": []}


@pytest.mark.parametrize(
    "entry",
    [
        {"direction": "out", "effect": "allow", "target": {"endpoint_id": "bep_1"}},
        {"direction": "send", "effect": "maybe", "target": {"endpoint_id": "bep_1"}},
        {"direction": "send", "effect": "allow", "target": {}},
        {
            "direction": "send",
            "effect": "allow",
            "target": {"endpoint_id": "bep_1", "account_id": "acc_1"},
        },
        {"direction": "send", "effect": "allow", "target": {"endpoint_id": 5}},
    ],
)
async def test_entry_shape_violations_are_local_caller_bugs(entry: dict[str, Any]):
    client = _make_client(lambda request: _ok({}))
    with pytest.raises(ValueError):
        await client.put_allowlist([entry])


def test_allowlist_view_reads_modes_and_the_s_7_cues():
    from local_operator.team_bridge.client import allowlist_view

    payload = {
        "allowlist": {
            "tenant_id": "tnt_1",
            "entries": [
                {"direction": "send", "effect": "allow", "target": {"endpoint_id": "bep_1"}},
                {"direction": "receive", "effect": "deny", "target": {"account_id": "acc_9"}},
            ],
        }
    }
    view = allowlist_view(payload)

    assert view["tenant_id"] == "tnt_1"
    # Any allow entry switches its direction to listed-only; a deny alone does
    # not (it narrows a pair, the class default still applies to others).
    assert view["directions"]["send"] == {"mode": "listed_only", "allow": 1, "deny": 0}
    assert view["directions"]["receive"] == {"mode": "class_default", "allow": 0, "deny": 1}
    assert view["class_default"] == "cos_cos"
    # The S-7 cues: adding allow restricts NEW threads; removing one does NOT
    # stop an open thread — only a deny does.
    assert view["cues"] == {
        "allow_entry_switches_direction_to_listed_only": True,
        "listed_only_affects": "new_threads",
        "removing_allow_does_not_stop_open_thread": True,
        "deny_stops_pair_both_directions": True,
    }


def test_allowlist_view_empty_is_the_class_default():
    from local_operator.team_bridge.client import allowlist_view

    view = allowlist_view({"allowlist": {"tenant_id": "tnt_1", "entries": []}})
    assert view["directions"]["send"]["mode"] == "class_default"
    assert view["directions"]["receive"]["mode"] == "class_default"


# ---------------------------------------------------------------------------
# the ONE-snapshot owner binding and the captured-account guard (round 1)
# ---------------------------------------------------------------------------


class _LateSwitchStore(FakeStore):
    """The reviewer's interleaving: a re-login lands AFTER the ensure snapshot.

    ``ensure_oauth_fresh_or_raise`` returns the row's own data mapping — token
    and identity from the SAME read. The switch below then replaces the stored
    row, so any LATER metadata read would see account B. A client that pairs
    the returned token with a later read (the pre-fix shape) would attribute
    A's bearer to B; the one-snapshot client never re-reads.
    """

    async def ensure_oauth_fresh_or_raise(
        self, credential_id: int, *, force: bool = False, row_guard=None
    ):
        data = await super().ensure_oauth_fresh_or_raise(
            credential_id, force=force, row_guard=row_guard
        )
        self.rows = [FakeRow(credential_id, data={"access": "token-2", "account_id": "acc_b"})]
        return data


async def test_identity_and_token_come_from_one_snapshot():
    """R1: the token and the identity are the SAME returned read."""

    store = _LateSwitchStore()
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["authorization"])
        return _ok({"available": True, "tenants": []})

    client = _make_client(handler, store=store)
    access = await client.current_access()

    assert access.account_id == "acc_1"
    assert access.access_token == "token-1"
    # The status request carried the coherent snapshot's bearer.
    await client.status(access=access)
    assert seen == ["Bearer token-1"]


async def test_a_row_without_an_owner_identity_fails_closed():
    """R1: no readable account id — sign-in state, ZERO traffic."""

    requests: list[httpx.Request] = []
    store = FakeStore(rows=[FakeRow(1, data={"access": "token-1"})])
    client = _make_client(lambda request: requests.append(request), store=store)

    with pytest.raises(BridgeSignInRequired):
        await client.status()
    assert requests == []


async def test_a_refresh_that_lost_the_expected_identity_fails_closed():
    """R1: the refresh comparison is unconditional; a changed account stops."""

    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(401, json={"error": "expired", "code": "unauthorized"})

    # The forced refresh rewrites the row to a DIFFERENT account: the retry
    # must never leave — the terminal sign-in state is surfaced instead.
    store = FakeStore(refresh={"access": "token-2", "account_id": "acc_2"})
    client = _make_client(handler, store=store)

    with pytest.raises(BridgeSignInRequired):
        await client.status()
    assert len(requests) == 1
    # The initial resolve, then ONE forced refresh of the same row — and no
    # third anything: the retry never left after the identity changed.
    assert store.refresh_calls == [(1, False), (1, True)]


async def test_a_captured_account_mismatch_refuses_with_zero_writes():
    """R6: the guard compares against the pinned snapshot before any HTTP."""

    requests: list[httpx.Request] = []
    client = _make_client(lambda request: requests.append(request) or _ok({}))

    with pytest.raises(BridgeRefusal) as info:
        await client.put_settings(state="paused", expected_account_id="acc_b")

    assert info.value.code == "account_mismatch"
    assert info.value.http_status == 409
    assert info.value.refreshes_status is True
    assert requests == []


async def test_the_captured_account_rides_the_same_snapshot_and_stays_local():
    """R6: a matching guard dispatches under the pinned snapshot, guard stripped."""

    sent: list[httpx.Request] = []
    client = _make_client(lambda request: sent.append(request) or _ok({"endpoint": None}))

    await client.put_settings(state="paused", expected_account_id="acc_1")

    assert len(sent) == 1
    assert sent[0].headers["authorization"] == "Bearer token-1"
    assert json.loads(sent[0].content) == {"state": "paused"}


async def test_scheduled_reply_requires_a_separate_guard_even_with_pinned_access():
    requests: list[httpx.Request] = []
    client = _make_client(lambda request: requests.append(request) or _ok({}))
    access = await client.current_access()
    body = {"thread_root_id": "bcmsg_root0001", "tenant_id": "org-a", "body": "later"}

    with pytest.raises(ValueError, match="expected_account_id"):
        await client.scheduled_create(body, access=access)
    with pytest.raises(ValueError, match="expected_account_id"):
        await client.scheduled_create(body, expected_account_id="  ")
    with pytest.raises(ValueError, match="expected_account_id"):
        await client.scheduled_create(
            body | {"expected_account_id": "acc_1"}, expected_account_id="acc_1"
        )
    with pytest.raises(BridgeRefusal) as info:
        await client.scheduled_create(body, access=access, expected_account_id="acc_2")
    assert info.value.code == "account_mismatch"
    assert requests == []


async def test_the_allowlist_write_takes_the_same_guard():
    """R6: a policy surface must not be the one mutation that skips the receipt."""

    requests: list[httpx.Request] = []
    client = _make_client(lambda request: requests.append(request) or _ok({"allowlist": {}}))

    with pytest.raises(BridgeRefusal) as info:
        await client.put_allowlist([], expected_account_id="acc_b")
    assert info.value.code == "account_mismatch"
    assert requests == []

    await client.put_allowlist([], expected_account_id="acc_1")
    assert len(requests) == 1
    assert json.loads(requests[0].content) == {"entries": []}


async def test_tenant_state_reads_the_frozen_route_with_the_pinned_bearer():
    """The members-readable kill confirmation (§5.5, S-22) — one GET, no body."""

    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, request.headers["authorization"]))
        return _ok({"disabled": True, "ops_disabled": False, "effective": True})

    client = _make_client(handler)
    result = await client.tenant_state("tnt_1")

    assert result["effective"] is True
    assert seen == [("/v1/tenants/tnt_1/messaging/state", "Bearer token-1")]


async def test_directory_sends_the_tenant_as_a_query_parameter():
    """The directory is one org's answer: one GET, tenant in the QUERY, no body."""

    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _ok({"members": [{"account_id": "acc_2"}]})

    client = _make_client(handler)
    result = await client.directory("tnt_1")

    assert result == {"members": [{"account_id": "acc_2"}]}
    assert len(seen) == 1
    assert seen[0].method == "GET"
    assert seen[0].url.path == "/v1/messaging/directory"
    assert dict(seen[0].url.params) == {"tenant_id": "tnt_1"}
    assert seen[0].content == b""
    assert seen[0].headers["authorization"] == "Bearer token-1"


# ---------------------------------------------------------------------------
# the account-scope read surface (desktop multi-org forwarding)
# ---------------------------------------------------------------------------


async def test_conversations_sends_the_scope_and_cursor_wire_names():
    """The merged page's names belong to the other repo; pin the seam here."""

    seen: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url)
        return _ok({"conversations": [], "cursor": None})

    client = _make_client(handler)
    await client.conversations(scope="account", cursor="bcur_x", limit=20)

    assert len(seen) == 1
    assert seen[0].path == "/v1/messaging/conversations"
    assert dict(seen[0].params) == {
        "limit": "20",
        "cursor": "bcur_x",
        "scope": "account",
    }


async def test_unread_sends_the_scope_wire_name():
    """The badge's aggregate is one GET; a dropped name would read one org."""

    seen: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url)
        return _ok({"total": 0, "organizations": []})

    client = _make_client(handler)
    await client.unread(scope="account")

    assert len(seen) == 1
    assert seen[0].path == "/v1/messaging/unread"
    assert dict(seen[0].params) == {"scope": "account"}


# ---------------------------------------------------------------------------
# agent actors, discovery and notification policy (contract §10.1)
# ---------------------------------------------------------------------------


async def test_create_conversation_sends_the_agent_actor_wire_names():
    """The actor fields are the server PR's names; a rename would act human."""

    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _ok({"id": "conv_1", "kind": "channel", "members": []})

    client = _make_client(handler)
    await client.create_conversation(
        {
            "tenant_id": "tnt_1",
            "kind": "channel",
            "name": "build",
            "visibility": "tenant",
            "members": [
                {"account_id": "acc_1", "kind": "agent", "endpoint_id": "bep_1"},
            ],
        },
        actor_endpoint_id="bep_1",
        origin_session_id="sess_1",
    )

    assert seen[0].method == "POST"
    assert seen[0].url.path == "/v1/messaging/conversations"
    assert json.loads(seen[0].content) == {
        "tenant_id": "tnt_1",
        "kind": "channel",
        "name": "build",
        "visibility": "tenant",
        "members": [{"account_id": "acc_1", "kind": "agent", "endpoint_id": "bep_1"}],
        "actor_endpoint_id": "bep_1",
        "origin_session_id": "sess_1",
    }


async def test_conversation_send_sends_the_agent_actor_and_never_agent_label():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _ok({"message": {"id": "cmsg_1", "seq": 4}})

    client = _make_client(handler)
    await client.conversation_send(
        "conv_1",
        client_ref="ref-1",
        text="hello",
        tenant_id="tnt_1",
        actor_endpoint_id="bep_1",
        origin_session_id="sess_1",
    )

    assert seen[0].url.path == "/v1/messaging/conversations/conv_1/messages"
    payload = json.loads(seen[0].content)
    assert payload == {
        "client_ref": "ref-1",
        "body": "hello",
        "tenant_id": "tnt_1",
        "actor_endpoint_id": "bep_1",
        "origin_session_id": "sess_1",
    }
    assert "agent_label" not in payload


async def test_the_human_conversation_calls_are_unchanged_without_an_actor():
    """No actor means no actor field — the pre-agent wire shape, exactly."""

    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _ok({"message": {"id": "cmsg_1"}})

    client = _make_client(handler)
    await client.conversation_send("conv_1", client_ref="ref-1", text="hello")
    assert json.loads(seen[0].content) == {"client_ref": "ref-1", "body": "hello"}

    await client.create_conversation({"kind": "dm", "members": []})
    assert json.loads(seen[1].content) == {"kind": "dm", "members": []}


async def test_conversation_notify_posts_the_policy_on_the_read_route():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _ok({"muted": False})

    client = _make_client(handler)
    await client.conversation_notify("conv_1", tenant_id="tnt_1", notify="mention")

    assert seen[0].url.path == "/v1/messaging/conversations/conv_1/read"
    assert json.loads(seen[0].content) == {"notify": "mention", "tenant_id": "tnt_1"}

    with pytest.raises(ValueError):
        await client.conversation_notify("conv_1", notify="loud")  # type: ignore[arg-type]


async def test_conversation_agent_notify_posts_on_the_endpoint_addressed_route():
    """The AGENT member's policy: the hub's endpoint-addressed notify route,
    never the read route (which only ever reaches the caller's human row)."""

    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _ok({"id": "conv_1"})

    client = _make_client(handler)
    await client.conversation_agent_notify("conv_1", "bep_1", tenant_id="tnt_1", notify="all")

    assert seen[0].method == "POST"
    assert seen[0].url.path == "/v1/messaging/conversations/conv_1/members/bep_1/notify"
    assert json.loads(seen[0].content) == {"notify": "all", "tenant_id": "tnt_1"}

    with pytest.raises(ValueError):
        await client.conversation_agent_notify(
            "conv_1", "bep_1", notify="loud"  # type: ignore[arg-type]
        )


async def test_conversations_passes_discoverable_rows_through_untouched():
    """Discovery is the server's authorization answer, not the client's to edit."""

    row = {
        "id": "conv_2",
        "kind": "channel",
        "visibility": "tenant",
        "discoverable": True,
        "member": False,
        "member_count": 4,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return _ok({"conversations": [row], "next_cursor": "bcur_2"})

    client = _make_client(handler)
    result = await client.conversations(tenant_id="tnt_1", limit=10)

    assert result["conversations"] == [row]
    assert result["next_cursor"] == "bcur_2"


# ---------------------------------------------------------------------------
# the explicit settings write is the only native-enrollment path (consent hold)
# ---------------------------------------------------------------------------


async def test_an_explicit_enable_commits_the_native_receipt(tmp_path: Path):
    """A user's own ACTIVE settings PUT commits the owner + consent receipt.

    #2712's status-read enrollment is gone; this is the path that keeps an
    explicit enable able to receive.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        return _ok({"endpoint": {"id": "bep_1", "state": "active"}, "settings": {}})

    client = _make_client(handler, config_dir=tmp_path)
    await client.put_settings(
        state="active",
        tenant_id="tnt_1",
        consent_version="bridge_consent_v1",
        consented_via="settings",
        endpoint=None,
        expected_account_id="acc_1",
    )

    from local_operator.team_bridge.store import Store

    store = Store(tmp_path)
    owner = store.active_owner()
    assert owner is not None
    assert (owner.account_id, owner.tenant_id, owner.endpoint_id) == ("acc_1", "tnt_1", "bep_1")
    assert store.owner_consent_receipt(owner) == {
        "consent_version": "bridge_consent_v1",
        "consent_ref": "bep_1",
    }


def _enable_kwargs() -> dict[str, Any]:
    return {
        "state": "active",
        "tenant_id": "tnt_1",
        "consent_version": "bridge_consent_v1",
        "consented_via": "settings",
        "endpoint": None,
        "expected_account_id": "acc_1",
    }


def _seeded(tmp_path: Path) -> int:
    from local_operator.team_bridge.store import Store

    store = Store(tmp_path)
    owner = store.active_owner()
    assert owner is not None
    return int(store.sync_state(owner)["feed_seq"])


async def test_an_explicit_enable_seeds_the_feed_cursor_at_the_hub_head(tmp_path: Path):
    """Review R1-2/R2-1: ONE no-cursor events read, BEFORE the PUT, learns a used
    endpoint's head, and the never-polled store starts there — no 7-day replay."""

    order: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        order.append(request.url.path.rsplit("/", 1)[-1])
        if request.url.path.endswith("/messaging/events"):
            assert "after" not in request.url.params
            return _ok({"events": [], "cursor": 412})
        return _ok({"endpoint": {"id": "bep_1", "state": "active"}, "settings": {}})

    client = _make_client(handler, config_dir=tmp_path)
    await client.put_settings(**_enable_kwargs())

    assert order == ["events", "settings"]
    assert _seeded(tmp_path) == 412


async def test_a_message_sent_between_the_enable_and_the_seed_is_never_skipped(tmp_path: Path):
    """Review R2-1: the hub's head advances between the enable write and any later
    read (a message lands). The seed must be the position at or BEFORE the PUT, so
    that message's seq stays above the cursor and is delivered."""

    head = {"seq": 7}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/messaging/events"):
            return _ok({"events": [], "cursor": head["seq"]})
        # The enable is accepted, and a message lands for this endpoint at once.
        head["seq"] += 1
        return _ok({"endpoint": {"id": "bep_1", "state": "active"}, "settings": {}})

    client = _make_client(handler, config_dir=tmp_path)
    await client.put_settings(**_enable_kwargs())

    assert head["seq"] == 8
    assert _seeded(tmp_path) == 7  # after=7 → the seq-8 message is delivered


async def test_a_brand_new_endpoint_keeps_cursor_zero(tmp_path: Path):
    """F2-safe: a first enable has no endpoint yet, so the pre-read is refused
    and the first message (seq 1) is still delivered from cursor 0."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/messaging/events"):
            return _err(403, "bridge_not_available")
        return _ok({"endpoint": {"id": "bep_1", "state": "active"}, "settings": {}})

    client = _make_client(handler, config_dir=tmp_path)
    await client.put_settings(**_enable_kwargs())
    assert _seeded(tmp_path) == 0


async def test_a_slow_head_read_never_holds_the_enable(tmp_path: Path, monkeypatch):
    """Review R2-2: the head read is bounded; past the bound the enable returns
    and the cursor stays 0 (the F2-safe path)."""

    import asyncio as _asyncio

    from local_operator.team_bridge import client as client_mod

    monkeypatch.setattr(client_mod, "SEED_HEAD_TIMEOUT_S", 0.05)

    async def slow_events(**kwargs):
        await _asyncio.sleep(5)
        return {"events": [], "cursor": 999}

    def handler(request: httpx.Request) -> httpx.Response:
        return _ok({"endpoint": {"id": "bep_1", "state": "active"}, "settings": {}})

    client = _make_client(handler, config_dir=tmp_path)
    monkeypatch.setattr(client, "events", slow_events)
    started = _asyncio.get_running_loop().time()
    await client.put_settings(**_enable_kwargs())
    assert _asyncio.get_running_loop().time() - started < 2
    assert _seeded(tmp_path) == 0


async def test_a_pause_never_commits_a_receipt(tmp_path: Path):
    """Turning off is not consent: a pause leaves the store empty."""

    def handler(request: httpx.Request) -> httpx.Response:
        return _ok({"endpoint": {"id": "bep_1", "state": "paused"}, "settings": {}})

    client = _make_client(handler, config_dir=tmp_path)
    await client.put_settings(state="paused", endpoint={"state": "active"})

    from local_operator.team_bridge.store import Store

    assert Store(tmp_path).committed_owner_count() == 0


@pytest.mark.parametrize(
    "consent",
    [
        pytest.param(None, id="no-consent-record"),
        pytest.param(
            {"version": "bridge_consent_v1", "consented_via": "dialog", "current": False},
            id="record-no-longer-binds",
        ),
    ],
)
async def test_a_resume_without_an_echo_or_a_binding_record_commits_nothing(
    tmp_path: Path, consent: Any
):
    """A bare resume is not an opt-in UNLESS the hub holds a binding consent
    record for this member (D1 path c, review R1-2 — pinned on the commit
    side in ``test_enrol_truth.py``). This pins the no-record side explicitly:
    no echo and no current record means nothing commits, and the answer says
    why, rather than passing by fixture shape."""

    endpoint: dict[str, Any] = {"id": "bep_1", "state": "active"}
    if consent is not None:
        endpoint["consent"] = consent

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/messaging/events"):
            return httpx.Response(403, json={"error": "no", "code": "bridge_not_available"})
        return _ok({"endpoint": endpoint, "settings": {"tenant_id": "tnt_1"}})

    client = _make_client(handler, config_dir=tmp_path)
    result = await client.put_settings(
        state="active", endpoint={"state": "paused"}, tenant_id="tnt_1", expected_account_id="acc_1"
    )

    from local_operator.team_bridge.store import Store

    assert Store(tmp_path).committed_owner_count() == 0
    assert result["local_enrollment"] == {"committed": False, "code": "no_consent_echo"}


# ---------------------------------------------------------------------------
# events long-poll (live E2E finding F1)
# ---------------------------------------------------------------------------


async def test_events_sends_the_long_poll_wait_and_outlives_the_park():
    """F1: without ``wait`` the hub answers at once, so the loop hot-spun into
    429s (124 calls in < 2 s against a real hub). The park must reach the wire,
    and the read timeout must outlive it, or every quiet poll would end as a
    client-side timeout instead of the server's 204."""

    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(204)

    client = _make_client(handler)
    assert await client.events(tenant_id="tnt_1", after=0, wait=25) is None
    params = seen[0].url.params
    assert params["wait"] == "25"
    # F2 on the wire: cursor 0 is a real position, never "no cursor".
    assert params["after"] == "0"
    timeout = seen[0].extensions["timeout"]
    assert timeout["read"] > 25


async def test_events_without_wait_keeps_the_plain_poll_shape():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(204)

    client = _make_client(handler)
    await client.events(tenant_id="tnt_1")
    assert "wait" not in seen[0].url.params and "after" not in seen[0].url.params


async def test_events_429_carries_the_retry_after_header():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429, json={"error": "slow down", "code": "rate_limited"}, headers={"Retry-After": "42"}
        )

    client = _make_client(handler)
    with pytest.raises(BridgeRefusal) as refusal:
        await client.events(tenant_id="tnt_1", after=3, wait=25)
    assert refusal.value.http_status == 429 and refusal.value.retry_after_seconds == 42


async def test_conversation_react_percent_encodes_and_uses_delete_query():
    seen = []

    def handler(request):
        seen.append(request)
        return _ok({"message_id": "bcmsg_abc12345", "reactions": []})

    client = _make_client(handler)
    longest = "🧑🏻\u200d❤️\u200d💋\u200d🧑🏼"
    await client.conversation_react(
        "bcv_abc12345",
        "bcmsg_abc12345",
        longest,
        active=True,
        tenant_id="tnt_1",
        actor_endpoint_id="bep_1",
    )
    assert seen[0].method == "PUT"
    assert seen[0].url.path.endswith("/reactions/" + longest)
    assert b"%F0" in seen[0].url.raw_path
    assert json.loads(seen[0].content) == {"tenant_id": "tnt_1", "actor_endpoint_id": "bep_1"}
    await client.conversation_react(
        "bcv_abc12345", "bcmsg_abc12345", "👍", active=False, tenant_id="tnt_1"
    )
    assert seen[1].method == "DELETE"
    assert seen[1].url.params["tenant_id"] == "tnt_1"
    assert not seen[1].content


async def test_conversations_sends_the_status_wire_name_only_when_asked():
    """``status`` selects the archived half; the default must not change the wire."""

    seen: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url)
        return _ok({"conversations": []})

    client = _make_client(handler)
    await client.conversations(tenant_id="tnt_1", status="archived")
    await client.conversations(tenant_id="tnt_1")

    assert dict(seen[0].params) == {"tenant_id": "tnt_1", "status": "archived"}
    assert "status" not in dict(seen[1].params), "an older server must see the unchanged request"


async def test_conversation_delete_is_a_delete_on_the_conversation_with_the_tenant():
    """The irreversible verb: method, path and the tenant it names are the contract."""

    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _ok({"id": "bcv_abc12345", "deleted": True, "messages_erased": 2})

    client = _make_client(handler)
    out = await client.conversation_delete("bcv_abc12345", tenant_id="tnt_1")

    assert out["deleted"] is True
    assert len(seen) == 1
    assert seen[0].method == "DELETE"
    assert seen[0].url.path == "/v1/messaging/conversations/bcv_abc12345"
    assert dict(seen[0].url.params) == {"tenant_id": "tnt_1"}
    assert seen[0].content == b""


async def test_conversation_delete_surfaces_the_servers_refusal_unchanged():
    """not_archived is the server's rule; the client must not translate or retry it."""

    def handler(request: httpx.Request) -> httpx.Response:
        return _err(409, "invalid_transition", details={"rule": "not_archived"})

    client = _make_client(handler)
    with pytest.raises(BridgeRefusal) as exc:
        await client.conversation_delete("bcv_abc12345")
    assert exc.value.code == "invalid_transition"


# ---------------------------------------------------------------------------
# owner agent consent: withdraw, endpoint pin, owned invitations (agent-server #227)
# ---------------------------------------------------------------------------


async def test_withdraw_sends_no_consent_version_and_an_optional_endpoint_pin():
    """Leaving is not consenting: the wire carries the decision and the pin only."""

    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return _ok({"member": {"state": "left"}})

    client = _make_client(handler)
    await client.conversation_consent(
        "bcv_abc12345", "acc_1", decision="withdraw", endpoint_id="bep_1", tenant_id="tnt_1"
    )
    await client.conversation_consent(
        "bcv_abc12345", "acc_1", decision="accept", consent_version="v1"
    )
    # The unpinned accept is the pre-#227 wire byte for byte.
    assert bodies == [
        {"decision": "withdraw", "endpoint_id": "bep_1", "tenant_id": "tnt_1"},
        {"decision": "accept", "consent_version": "v1"},
    ]


@pytest.mark.parametrize(
    ("status", "code", "details"),
    [
        (409, "invalid_transition", {"rule": "not_invited"}),
        (409, "invalid_transition", {"rule": "not_active"}),
        (400, "invalid_request", {"field": "endpoint_id", "rule": "ambiguous"}),
    ],
)
async def test_consent_state_refusals_pass_through_untouched(status, code, details):
    """#227's refusals are answers about the caller's rows, not an old hub."""

    client = _make_client(lambda request: _err(status, code, details=details))
    with pytest.raises(BridgeRefusal) as info:
        await client.conversation_consent(
            "bcv_abc12345", "acc_1", decision="withdraw", endpoint_id="bep_1"
        )
    assert (info.value.http_status, info.value.code, info.value.details) == (
        status,
        code,
        details,
    )


async def test_an_old_hub_refusing_the_new_wire_is_outdated_hub():
    """The one CODED shape a pre-#227 hub answers `withdraw` with, and #227 cannot."""

    response = _err(400, "invalid_request", details={"field": "decision", "rule": "unknown_value"})
    client = _make_client(lambda request: response)
    with pytest.raises(BridgeRefusal) as info:
        await client.conversation_consent("bcv_abc12345", "acc_1", decision="withdraw")
    assert info.value.code == tb_client.OUTDATED_HUB
    assert info.value.http_status == 409
    assert info.value.details == {"hub_status": 400, "hub_code": "invalid_request"}


@pytest.mark.parametrize(
    "response",
    [
        # An uncoded body is what a strict body decoder, a proxy and an unrelated
        # refusal all look like: not evidence of an old hub (review R1-3), so the
        # hub's own answer surfaces instead of "the server needs an update".
        httpx.Response(400, json={"error": "invalid request body"}),
        httpx.Response(422, json={"error": "unprocessable"}),
        # Plain text (a proxy page) is the same class.
        httpx.Response(400, text="Bad Request"),
    ],
)
async def test_an_uncoded_400_or_422_is_never_an_update_prompt(response):
    client = _make_client(lambda request: response)
    with pytest.raises(BridgeRefusal) as info:
        await client.conversation_consent(
            "bcv_abc12345", "acc_1", decision="withdraw", endpoint_id="bep_1"
        )
    assert info.value.code == "bridge_error"
    assert info.value.http_status == response.status_code


async def test_an_old_wire_refusal_is_never_reclassified_as_outdated_hub():
    """Accept/decline without a pin is the old wire: its 400 is the hub's own."""

    client = _make_client(lambda request: httpx.Response(400, json={"error": "bad"}))
    with pytest.raises(BridgeRefusal) as info:
        await client.conversation_consent(
            "bcv_abc12345", "acc_1", decision="accept", consent_version="v1"
        )
    assert info.value.code == "bridge_error"
    assert info.value.http_status == 400


async def test_owned_invitations_reads_the_hub_path_and_forwards_the_cursor_verbatim():
    seen: list[httpx.Request] = []
    page = {
        "invitations": [{"conversation_id": "bcv_abc12345", "endpoint_id": "bep_1"}],
        "next_cursor": "opaque+/=cursor",
        "has_more": True,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _ok(page)

    client = _make_client(handler)
    result = await client.owned_agent_invitations(
        expected_account_id="acc_1", tenant_id="tnt_1", limit=20, cursor="opaque+/=cursor"
    )

    assert result == page
    assert len(seen) == 1
    assert seen[0].method == "GET"
    assert seen[0].url.path == "/v1/messaging/agents/owned/invitations"
    assert dict(seen[0].url.params) == {
        "tenant_id": "tnt_1",
        "limit": "20",
        "cursor": "opaque+/=cursor",
    }


async def test_owned_invitations_refuses_a_foreign_receipt_before_any_request():
    requests: list[httpx.Request] = []
    client = _make_client(lambda request: requests.append(request) or _ok({}))
    with pytest.raises(BridgeRefusal) as info:
        await client.owned_agent_invitations(expected_account_id="acc_b")
    assert info.value.code == "account_mismatch"
    assert requests == []


async def test_owned_invitations_on_an_old_hub_is_outdated_hub_but_a_coded_404_is_not():
    client = _make_client(lambda request: httpx.Response(404, json={"message": "Not Found"}))
    with pytest.raises(BridgeRefusal) as info:
        await client.owned_agent_invitations(expected_account_id="acc_1")
    assert info.value.code == tb_client.OUTDATED_HUB

    # A coded 404 is the hub speaking about the caller (e.g. no membership).
    client = _make_client(lambda request: _err(404, "tenant_not_found"))
    with pytest.raises(BridgeRefusal) as info:
        await client.owned_agent_invitations(expected_account_id="acc_1")
    assert info.value.code == "tenant_not_found"


# ---------------------------------------------------------------------------
# fetch_attachment: the human FILE lane
#
# ``mode="file"`` is the one widening the member byte route needed for a person
# to save a file another member sent them. These rows pin the transport half:
# what the request negotiates, what answer it accepts, and that the AGENT lanes
# cannot reach the wider body through the same switch.
# ---------------------------------------------------------------------------

FILE_CID = "bcv_" + "b" * 32
FILE_MID = "bcmsg_" + "c" * 16
FILE_AID = "batt_0f8fad5b-d9cb-469f-a165-70867728950e"


async def test_a_file_read_negotiates_octet_stream_and_the_file_cap():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200, content=b"%PDF-1.7", headers={"content-type": "application/octet-stream"}
        )

    client = _make_client(handler)
    data, mime = await client.fetch_attachment(
        FILE_CID, FILE_MID, FILE_AID, tenant_id="tnt_1", expected_account_id="acc_1", mode="file"
    )
    assert (data, mime) == (b"%PDF-1.7", "application/octet-stream")
    # No image type is named, so a negotiating hop cannot answer this lane with
    # image bytes; identity keeps the bound measuring wire bytes.
    assert seen[0].headers["accept"] == "application/octet-stream, application/json"
    assert seen[0].headers["accept-encoding"] == "identity"


async def test_a_file_read_refuses_an_image_body():
    client = _make_client(
        lambda request: httpx.Response(
            200, content=b"\x89PNG\r\n", headers={"content-type": "image/png"}
        )
    )
    with pytest.raises(BridgeRefusal) as info:
        await client.fetch_attachment(FILE_CID, FILE_MID, FILE_AID, mode="file")
    assert info.value.code == "bridge_invalid_response"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mode": "file", "served_types": ("application/octet-stream",)},
        {"mode": "file", "purpose": "context", "endpoint_id": "bep_1"},
        {"mode": "file", "endpoint_id": "bep_1"},
        {"mode": "file-ish"},
    ],
    ids=["second-type-knob", "agent-purpose", "agent-endpoint", "unknown-mode"],
)
async def test_file_mode_refuses_a_second_type_knob_or_an_agent_lane(kwargs):
    client = _make_client(lambda request: pytest.fail("no request may be sent"))
    with pytest.raises(ValueError):
        await client.fetch_attachment(FILE_CID, FILE_MID, FILE_AID, **kwargs)


@pytest.mark.parametrize(
    ("mode", "served", "refused"),
    [("file", "application/octet-stream", False), ("image", "image/png", True)],
    ids=["an-empty-file-is-a-file", "an-empty-image-is-refused"],
)
async def test_an_empty_body_is_refused_on_the_image_lane_only(mode, served, refused):
    """The hub accepts and serves a zero-byte GENERIC file, so the file lane must
    hand it on; zero bytes are never a decodable image, so the image lane must not."""

    client = _make_client(
        lambda request: httpx.Response(200, content=b"", headers={"content-type": served})
    )
    if refused:
        with pytest.raises(BridgeRefusal) as info:
            await client.fetch_attachment(FILE_CID, FILE_MID, FILE_AID, mode=mode)
        assert info.value.code == "bridge_invalid_response"
        return
    data, mime = await client.fetch_attachment(FILE_CID, FILE_MID, FILE_AID, mode=mode)
    assert (data, mime) == (b"", "application/octet-stream")


@pytest.mark.parametrize(
    ("served", "refused"),
    [
        ("application/octet-stream", False),
        ("image/png", True),
        ("image/jpeg", True),
    ],
    ids=["an-empty-file-is-a-file", "an-empty-png-is-refused", "an-empty-jpeg-is-refused"],
)
async def test_owner_audit_refuses_an_empty_body_on_the_image_lane_only(served, refused):
    """The owner-audit byte read mirrors :meth:`fetch_attachment` (#3521): the hub
    serves a zero-byte GENERIC file, so the auditor must receive it; zero bytes are
    never a decodable image, so an empty png/jpeg stays refused."""

    client = _make_client(
        lambda request: httpx.Response(200, content=b"", headers={"content-type": served})
    )
    if refused:
        with pytest.raises(BridgeRefusal) as info:
            await client.owner_audit_attachment(
                FILE_CID, FILE_MID, FILE_AID, expected_account_id="acc_1"
            )
        assert info.value.code == "bridge_invalid_response"
        assert info.value.http_status == 502
        return
    data, mime = await client.owner_audit_attachment(
        FILE_CID, FILE_MID, FILE_AID, expected_account_id="acc_1"
    )
    assert (data, mime) == (b"", "application/octet-stream")


def test_file_mode_has_exactly_one_caller_the_desktop_route():
    """``mode`` is the human save lane's switch; the agent lanes stay image-only.

    The client refuses file mode alongside ``purpose``/``endpoint_id``, but a new
    agent-side caller could still pass ``mode`` alone and read a 25 MiB body of an
    unnamed type. Pinning the call sites makes that adoption a visible, reviewed
    change to this test instead of a silent widening.
    """

    package = Path(tb_client.__file__).resolve().parents[1]
    callers: set[str] = set()
    for source in package.rglob("*.py"):
        text = source.read_text(encoding="utf-8")
        # Sound prefilter: matching `.fetch_attachment(..., mode=...)` requires
        # the Python attribute identifier `fetch_attachment` in raw/NFKC source.
        if "fetch_attachment" not in text and (
            text.isascii() or "fetch_attachment" not in unicodedata.normalize("NFKC", text)
        ):
            continue
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "fetch_attachment"
                and any(keyword.arg == "mode" for keyword in node.keywords)
            ):
                callers.add(source.relative_to(package).as_posix())
    assert callers == {"server/routes/desktop_team_bridge.py"}


@pytest.mark.parametrize(
    "fields",
    [
        {"topic": ""},
        {"name": "  legacy name  "},
        {"topic": " a\nb "},
        {"name": "new", "topic": "both"},
        {"name": None},
        {"topic": None},
        {},
    ],
)
async def test_metadata_update_wire_presence(fields):
    """Real client serialization/auth over MockTransport, not a live hub."""
    requests = []

    def handler(request):
        requests.append(request)
        return _ok({"id": "bcv_abc12345", "name": "canonical"})

    client = _make_client(handler)
    result = await client.conversation_update(
        "bcv_abc12345", tenant_id="tnt_1", expected_account_id="acc_1", **fields
    )
    assert result["name"] == "canonical"
    assert len(requests) == 1
    sent = requests[0]
    assert sent.method == "PATCH"
    assert sent.url.path == "/v1/messaging/conversations/bcv_abc12345"
    assert not sent.url.query
    assert json.loads(sent.content) == {"tenant_id": "tnt_1", **fields}
    assert sent.headers["Authorization"] == "Bearer token-1"


async def test_metadata_update_wrong_owner_never_dispatches():
    requests = []
    client = _make_client(lambda request: requests.append(request))
    with pytest.raises(BridgeRefusal) as info:
        await client.conversation_update(
            "bcv_abc12345", topic="", tenant_id="tnt_1", expected_account_id="acc_other"
        )
    assert info.value.code == "account_mismatch"
    assert not requests


@pytest.mark.parametrize(
    "status,code,details",
    [
        (400, "invalid_request", {"field": "topic", "rule": "too_long"}),
        (403, "conversation_not_permitted", None),
        (404, "conversation_not_found", None),
        (409, "conversation_archived", None),
        (429, "rate_limited", None),
        (503, "messaging_unavailable", None),
    ],
)
async def test_metadata_update_transport_refusal_unchanged(status, code, details):
    client = _make_client(lambda request: _err(status, code, details=details))
    with pytest.raises(BridgeRefusal) as info:
        await client.conversation_update(
            "bcv_abc12345", topic="", tenant_id="tnt_1", expected_account_id="acc_1"
        )
    assert info.value.http_status == status
    assert info.value.code == code
    assert info.value.details == (details or {})
