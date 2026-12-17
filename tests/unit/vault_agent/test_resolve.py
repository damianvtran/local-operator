"""H5-H8: pickup, refusal map, single shot and the exact endpoint, through a stub transport."""

from __future__ import annotations

import base64
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from local_operator.vault_agent import eligibility, keys, wire
from local_operator.vault_agent.resolve import (
    UNAVAILABLE,
    VaultAgentRefusal,
    parse_reference,
    pick_up,
    resolve_item,
)

from .conftest import (
    AUTHORITY_CHALLENGE,
    ENDPOINT,
    ITEM,
    LOCAL_CHALLENGE,
    SEED,
    TENANT,
    VAULT,
    Transport,
    make_client,
    mint_answer,
)

NOW = 1_800_000_000


def _resolve(config_dir: Path, transport: Transport):
    return resolve_item(
        config_dir,
        vault_id=VAULT,
        item_id=ITEM,
        client_factory=lambda _root: make_client(transport),
        clock=lambda: NOW + 0.9,
    )


# -- H5: pickup ---------------------------------------------------------------


def _row(**overrides):
    row = {
        "delegation_id": "vdl_x",
        "tenant_id": TENANT,
        "endpoint_id": ENDPOINT,
        "key_fingerprint": keys.fingerprint_for_seed(SEED),
        "expires_at": "2026-11-10T00:00:00Z",
        "state": "live",
    }
    row.update(overrides)
    return row


def test_pickup_follows_a_dotted_cursor_and_picks_the_exact_match() -> None:
    fp = keys.fingerprint_for_seed(SEED)
    cursor = "vdl_" + "a" * 32 + "." + "b" * 16
    transport = Transport(
        answers=[
            (
                200,
                {
                    "delegations": [_row(delegation_id="vdl_wrong_ep", endpoint_id="bep_other")],
                    "next_cursor": cursor,
                },
            ),
            (
                200,
                {
                    "delegations": [
                        _row(delegation_id="vdl_wrong_fp", key_fingerprint="0" * 64),
                        _row(delegation_id="vdl_match"),
                        _row(
                            delegation_id="vdl_revoked",
                            state="revoked",
                            expires_at="2027-01-01T00:00:00Z",
                        ),
                    ],
                    "next_cursor": None,
                },
            ),
        ]
    )
    grant = pick_up(make_client(transport), tenant_id=TENANT, endpoint_id=ENDPOINT, fingerprint=fp)
    assert grant is not None and grant.delegation_id == "vdl_match"
    assert transport.calls[1]["params"] == {"tenant_id": TENANT, "cursor": cursor}
    assert all(call["allow_redirects"] is False for call in transport.calls)


def test_pickup_takes_the_latest_expiry_of_several_matches() -> None:
    fp = keys.fingerprint_for_seed(SEED)
    transport = Transport(
        answers=[
            (
                200,
                {
                    "delegations": [
                        _row(delegation_id="vdl_early", expires_at="2026-11-08T00:00:00Z"),
                        _row(delegation_id="vdl_late", expires_at="2026-11-12T00:00:00Z"),
                        _row(delegation_id="vdl_mid", expires_at="2026-11-09T00:00:00Z"),
                    ],
                    "next_cursor": None,
                },
            )
        ]
    )
    grant = pick_up(make_client(transport), tenant_id=TENANT, endpoint_id=ENDPOINT, fingerprint=fp)
    assert grant is not None and grant.delegation_id == "vdl_late"


def test_pickup_with_no_match_is_none() -> None:
    fp = keys.fingerprint_for_seed(SEED)
    transport = Transport(
        answers=[
            (200, {"delegations": [_row(endpoint_id="bep_raw-mixed_123")], "next_cursor": None})
        ]
    )
    # A case-folded endpoint is NOT ours (H8 at the selection step too).
    assert (
        pick_up(make_client(transport), tenant_id=TENANT, endpoint_id=ENDPOINT, fingerprint=fp)
        is None
    )


# -- the happy path, H8 exact endpoint ------------------------------------------


def test_resolve_mints_signs_and_calls_route_15_with_exact_bytes(config_dir, open_gate) -> None:
    transport = Transport(
        answers=[(200, mint_answer()), (200, {"value": "  canary-value\n", "expires_at": None})]
    )
    resolved = _resolve(config_dir, transport)
    assert resolved.value == "  canary-value\n"  # not trimmed

    mint, call = transport.calls
    assert mint["method"] == "POST" and mint["url"].endswith("/v1/vaults/challenges")
    assert mint["json"] == {"op": "resolve", "vault_id": VAULT, "item_id": ITEM}
    assert call["url"].endswith(f"/v1/vault-items/{ITEM}/resolve")
    assert call["params"] == {"as": "agent", "endpoint_id": ENDPOINT, "vault_id": VAULT}
    headers = call["headers"]
    assert headers["X-Vault-Challenge"] == LOCAL_CHALLENGE
    assert headers["X-Vault-Delegation"] == "vdl_a"
    assert headers["X-Vault-Agent-Ts"] == str(NOW)
    assert headers["Authorization"] == "Bearer person-token"

    # The proof verifies over the EXACT endpoint and the AUTHORITY challenge id.
    commitment = wire.resolve_commitment(
        tenant_id=TENANT,
        vault_id=VAULT,
        item_id=ITEM,
        authority_challenge_id=AUTHORITY_CHALLENGE,
        ledger_version=(1 << 53) + 1,
    )
    message = wire.agent_proof_message(
        commitment=commitment, delegation_id="vdl_a", endpoint_id=ENDPOINT, timestamp=NOW
    )
    proof = headers["X-Vault-Agent-Proof"]
    signature = base64.urlsafe_b64decode(proof + "=" * (-len(proof) % 4))
    Ed25519PublicKey.from_public_bytes(keys.public_key_from_seed(SEED)).verify(signature, message)


@pytest.mark.parametrize(
    "bad",
    [
        {"tenant_id": "tnt_other"},
        {"challenge_id": "vch_" + "1" * 32},
        {"authority_challenge_id": "vch_" + "2" * 64},
        {"ledger_version": 42},
        {"ledger_version": "042"},
    ],
)
def test_a_malformed_mint_is_refused_before_route_15(config_dir, open_gate, bad) -> None:
    transport = Transport(answers=[(200, mint_answer(**bad))])
    with pytest.raises(VaultAgentRefusal) as info:
        _resolve(config_dir, transport)
    assert info.value.code == ("wrong_tenant" if "tenant_id" in bad else "protocol_error")
    assert len(transport.calls) == 1


# -- H6: the refusal map ---------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "body", "code", "phrase"),
    [
        (
            403,
            {"code": "assertion_invalid", "details": {"reason": "proof_invalid"}},
            "proof_invalid",
            "clock",
        ),
        (403, {"code": "vault_no_access"}, "vault_no_access", "no longer a member"),
        (401, {"code": "identity_required"}, "identity_required", "lop login radient"),
        (410, {"code": "secret_expired"}, "secret_expired", "expired"),
        (404, {"code": "not_found"}, "not_found", "No such Vault item"),
        (
            403,
            {"code": "conversation_vaults_disabled"},
            "conversation_vaults_disabled",
            "Conversation vaults are disabled",
        ),
        (503, {"code": "vault_unavailable"}, "unavailable", "do not retry now"),
    ],
)
def test_route_15_refusals_map_to_a_remedy(
    config_dir, open_gate, status, body, code, phrase
) -> None:
    transport = Transport(answers=[(200, mint_answer()), (status, body)])
    with pytest.raises(VaultAgentRefusal) as info:
        _resolve(config_dir, transport)
    assert info.value.code == code
    assert phrase in str(info.value)
    # The grant survives every refusal but delegation_required.
    assert eligibility.read_grant(
        config_dir,
        tenant_id=TENANT,
        endpoint_id=ENDPOINT,
        fingerprint=keys.fingerprint_for_seed(SEED),
    )


def test_delegation_required_clears_the_cached_grant(config_dir, open_gate) -> None:
    transport = Transport(answers=[(200, mint_answer()), (403, {"code": "delegation_required"})])
    with pytest.raises(VaultAgentRefusal) as info:
        _resolve(config_dir, transport)
    assert info.value.code == "delegation_required"
    assert "lop vault connect" in str(info.value)
    assert not (eligibility.vault_dir(config_dir) / eligibility.GRANT_NAME).exists()


@pytest.mark.parametrize("code", ["vault_not_available", "plan_required"])
def test_a_plan_refusal_closes_the_gate_record(config_dir, open_gate, code) -> None:
    transport = Transport(answers=[(403, {"code": code})])
    with pytest.raises(VaultAgentRefusal) as info:
        _resolve(config_dir, transport)
    assert info.value.code == code
    record = eligibility._read_json(
        eligibility.vault_dir(config_dir) / eligibility.ELIGIBILITY_NAME
    )
    assert record is not None and record["eligible"] is False and record["closed_by"] == code


@pytest.mark.parametrize("operation", ["resolve", "share"])
def test_team_trial_ended_closes_gate_and_explains_items_are_kept(
    config_dir, open_gate, operation: str
) -> None:
    from local_operator.vault_agent.resolve import refusal_for

    if operation == "resolve":
        transport = Transport(answers=[(403, {"code": "team_trial_ended"})])
        with pytest.raises(VaultAgentRefusal) as info:
            _resolve(config_dir, transport)
        refusal = info.value
    else:

        class _ShareTrialEndedError(Exception):
            status_code = 403
            code = "team_trial_ended"
            details: dict[str, object] = {}

        refusal = refusal_for(config_dir, _ShareTrialEndedError(), operation="share")

    assert refusal.code == "team_trial_ended"
    message = str(refusal)
    assert "trial has ended" in message
    assert "kept" in message
    assert "subscribes" in message
    record = eligibility._read_json(
        eligibility.vault_dir(config_dir) / eligibility.ELIGIBILITY_NAME
    )
    assert (
        record is not None
        and record["eligible"] is False
        and record["closed_by"] == "team_trial_ended"
    )
    assert (
        eligibility._record_open(
            record,
            tenant_id=TENANT,
            endpoint_id=ENDPOINT,
            base=str(record.get("base_url", "")),
        )
        is False
    )


def test_a_dark_mint_is_unavailable_not_an_error_loop(config_dir, open_gate) -> None:
    transport = Transport(answers=[(503, {"code": "vault_unavailable"})])
    with pytest.raises(VaultAgentRefusal) as info:
        _resolve(config_dir, transport)
    assert str(info.value) == UNAVAILABLE
    assert len(transport.calls) == 1


# -- H7: single shot -------------------------------------------------------------


def test_a_503_on_route_15_is_never_retried(config_dir, open_gate) -> None:
    transport = Transport(answers=[(200, mint_answer()), (503, {"code": "vault_unavailable"})])
    with pytest.raises(VaultAgentRefusal):
        _resolve(config_dir, transport)
    # One mint, one resolve: no second presentation of the burned challenge.
    assert [c["url"].rsplit("/", 1)[-1] for c in transport.calls] == ["challenges", "resolve"]
    assert not transport.answers


# -- preconditions refuse before any HTTP ------------------------------------------


def test_no_seed_refuses_before_any_call(config_dir, open_gate, monkeypatch) -> None:
    monkeypatch.setattr(keys, "load_seed", lambda endpoint, base=None: None)
    transport = Transport()
    with pytest.raises(VaultAgentRefusal) as info:
        _resolve(config_dir, transport)
    assert info.value.code == "not_connected"
    assert transport.calls == []


def test_no_grant_refreshes_route_29_once_and_refuses_before_mint(config_dir, open_gate) -> None:
    eligibility.clear_grant(config_dir)
    transport = Transport(answers=[(200, {"delegations": [], "next_cursor": None})])
    with pytest.raises(VaultAgentRefusal) as info:
        _resolve(config_dir, transport)
    assert info.value.code == "not_connected"
    assert [c["method"] for c in transport.calls] == ["GET"]
    assert transport.calls[0]["url"].endswith("/vault-delegations")


def test_multi_grant_resolve_selects_matching_vault_grant_without_refresh(
    config_dir, open_gate
) -> None:
    fp = keys.fingerprint_for_seed(SEED)
    vlt_b = "vlt_b"
    grant_a = eligibility.Grant(
        delegation_id="vdl_a",
        expires_at="2999-12-31T00:00:00Z",
        tenant_id=TENANT,
        endpoint_id=ENDPOINT,
        key_fingerprint=fp,
        vault_ids=(VAULT,),
    )
    grant_b = eligibility.Grant(
        delegation_id="vdl_b",
        expires_at="2999-06-01T00:00:00Z",
        tenant_id=TENANT,
        endpoint_id=ENDPOINT,
        key_fingerprint=fp,
        vault_ids=(vlt_b,),
        write=True,
        max_share_ttl_seconds=86_400,
    )
    # Primary cached grant is vdl_a (longer expiry), but resolving vlt_b MUST use vdl_b.
    eligibility.write_grant(config_dir, grant_a, grants=[grant_a, grant_b])
    transport = Transport(
        answers=[(200, mint_answer()), (200, {"value": "secret-for-b", "expires_at": None})]
    )
    resolved = resolve_item(
        config_dir,
        vault_id=vlt_b,
        item_id=ITEM,
        client_factory=lambda _root: make_client(transport),
        clock=lambda: NOW,
    )
    assert resolved.value == "secret-for-b"
    assert [c["url"].rsplit("/", 1)[-1] for c in transport.calls] == ["challenges", "resolve"]
    headers = transport.calls[1]["headers"]
    assert headers["X-Vault-Delegation"] == "vdl_b"
    commitment = wire.resolve_commitment(
        tenant_id=TENANT,
        vault_id=vlt_b,
        item_id=ITEM,
        authority_challenge_id=AUTHORITY_CHALLENGE,
        ledger_version=(1 << 53) + 1,
    )
    message = wire.agent_proof_message(
        commitment=commitment, delegation_id="vdl_b", endpoint_id=ENDPOINT, timestamp=NOW
    )
    proof = headers["X-Vault-Agent-Proof"]
    signature = base64.urlsafe_b64decode(proof + "=" * (-len(proof) % 4))
    Ed25519PublicKey.from_public_bytes(keys.public_key_from_seed(SEED)).verify(signature, message)


def test_resolve_refreshes_route_29_on_cache_miss_and_legacy_cache(config_dir, open_gate) -> None:
    fp = keys.fingerprint_for_seed(SEED)
    vlt_b = "vlt_b"
    # Cache only knows about VAULT (vdl_a); resolving vlt_b triggers a one-shot route-29 refresh.
    transport = Transport(
        answers=[
            (
                200,
                {
                    "delegations": [
                        _row(
                            delegation_id="vdl_a",
                            expires_at="2999-12-31T00:00:00Z",
                            vault_ids=[VAULT],
                            tenant_wide=False,
                        ),
                        _row(
                            delegation_id="vdl_b",
                            expires_at="2999-06-01T00:00:00Z",
                            vault_ids=[vlt_b],
                            tenant_wide=False,
                        ),
                    ],
                    "next_cursor": None,
                },
            ),
            (200, mint_answer()),
            (200, {"value": "refreshed-b", "expires_at": None}),
        ]
    )
    resolved = resolve_item(
        config_dir,
        vault_id=vlt_b,
        item_id=ITEM,
        client_factory=lambda _root: make_client(transport),
        clock=lambda: NOW,
    )
    assert resolved.value == "refreshed-b"
    assert [c["method"] for c in transport.calls] == ["GET", "POST", "POST"]
    assert transport.calls[2]["headers"]["X-Vault-Delegation"] == "vdl_b"
    cached = eligibility.read_grants(
        config_dir, tenant_id=TENANT, endpoint_id=ENDPOINT, fingerprint=fp
    )
    assert {g.delegation_id for g in cached} == {"vdl_a", "vdl_b"}

    # Legacy cache without scope metadata also refreshes once before resolving.
    eligibility._write_json(
        eligibility.vault_dir(config_dir) / eligibility.GRANT_NAME,
        {
            "delegation_id": "vdl_legacy",
            "expires_at": "2999-01-01T00:00:00Z",
            "tenant_id": TENANT,
            "endpoint_id": ENDPOINT,
            "key_fingerprint": fp,
        },
    )
    assert eligibility.has_cached_scope(config_dir) is False
    transport_legacy = Transport(
        answers=[
            (
                200,
                {
                    "delegations": [
                        _row(
                            delegation_id="vdl_tw",
                            expires_at="2999-06-01T00:00:00Z",
                            vault_ids=[],
                            tenant_wide=True,
                        )
                    ],
                    "next_cursor": None,
                },
            ),
            (200, mint_answer()),
            (200, {"value": "tenant-wide-val", "expires_at": None}),
        ]
    )
    resolved_tw = resolve_item(
        config_dir,
        vault_id=vlt_b,
        item_id=ITEM,
        client_factory=lambda _root: make_client(transport_legacy),
        clock=lambda: NOW,
    )
    assert resolved_tw.value == "tenant-wide-val"
    assert transport_legacy.calls[2]["headers"]["X-Vault-Delegation"] == "vdl_tw"


def test_resolve_refuses_no_access_after_refresh_without_clearing_other_grants(
    config_dir, open_gate
) -> None:
    fp = keys.fingerprint_for_seed(SEED)
    transport = Transport(
        answers=[
            (
                200,
                {
                    "delegations": [
                        _row(
                            delegation_id="vdl_a",
                            expires_at="2999-12-31T00:00:00Z",
                            vault_ids=[VAULT],
                            tenant_wide=False,
                        )
                    ],
                    "next_cursor": None,
                },
            )
        ]
    )
    with pytest.raises(VaultAgentRefusal) as info:
        resolve_item(
            config_dir,
            vault_id="vlt_other",
            item_id=ITEM,
            client_factory=lambda _root: make_client(transport),
            clock=lambda: NOW,
        )
    assert info.value.code == "no_access"
    assert "vlt_other" in str(info.value)
    assert "lop vault connect" in str(info.value)
    assert [c["method"] for c in transport.calls] == ["GET"]
    # Existing valid grant for VAULT stays cached.
    remaining = eligibility.read_grants(
        config_dir, tenant_id=TENANT, endpoint_id=ENDPOINT, fingerprint=fp
    )
    assert [g.delegation_id for g in remaining] == ["vdl_a"]


def test_resolve_rejects_foreign_tenant_row_during_route_29_refresh(config_dir, open_gate) -> None:
    """S-1 regression: a foreign-tenant row returned on route 29 is dropped and
    cannot poison the cache or be used to resolve."""

    eligibility.clear_grant(config_dir)
    transport = Transport(
        answers=[
            (
                200,
                {
                    "delegations": [
                        _row(
                            delegation_id="vdl_foreign",
                            tenant_id="tnt_foreign",
                            expires_at="2999-12-31T00:00:00Z",
                            vault_ids=[VAULT],
                            tenant_wide=False,
                        )
                    ],
                    "next_cursor": None,
                },
            )
        ]
    )
    with pytest.raises(VaultAgentRefusal) as info:
        _resolve(config_dir, transport)
    assert info.value.code == "not_connected"
    assert [c["method"] for c in transport.calls] == ["GET"]
    assert not (eligibility.vault_dir(config_dir) / eligibility.GRANT_NAME).exists()


def test_a_closed_gate_refuses_before_any_call(config_dir, monkeypatch) -> None:
    monkeypatch.setattr(eligibility, "gate", lambda _root: None)
    transport = Transport()
    with pytest.raises(VaultAgentRefusal) as info:
        _resolve(config_dir, transport)
    assert info.value.code == "not_available"
    assert "lop vault status --json" in str(info.value) and "fresh session" in str(info.value)
    assert transport.calls == []


@pytest.mark.parametrize(
    "link",
    [
        "https://evil.example/dashboard/vaults/vlt_abc/items/vit_def",
        "http://console.radienthq.com/dashboard/vaults/vlt_abc/items/vit_def",
        "https://console.radienthq.com:8443/dashboard/vaults/vlt_abc/items/vit_def",
        "https://u@console.radienthq.com/dashboard/vaults/vlt_abc/items/vit_def",
        "https://console.radienthq.com.evil/dashboard/vaults/vlt_abc/items/vit_def",
    ],
)
def test_parse_reference_refuses_a_link_from_any_other_origin(link) -> None:
    """Security S-5: the console's exact origin, nothing else."""
    with pytest.raises(VaultAgentRefusal) as info:
        parse_reference(None, link)
    assert info.value.code == "invalid_reference"


def test_a_damaged_key_is_a_refusal_with_a_remedy(config_dir, open_gate, monkeypatch) -> None:
    from local_operator.secrets.errors import SecretCorrupt

    def damaged(endpoint, base=None):
        raise SecretCorrupt("damaged")

    monkeypatch.setattr(keys, "load_seed", damaged)
    transport = Transport()
    with pytest.raises(VaultAgentRefusal) as info:
        _resolve(config_dir, transport)
    assert info.value.code == "key_unreadable"
    assert "lop vault disconnect" in str(info.value) and transport.calls == []


def test_a_non_nfc_id_is_refused_before_route_15(config_dir, open_gate, monkeypatch) -> None:
    """Security S-6: the authority signs NFC bytes; a non-NFC endpoint id could
    never verify, so it is refused locally rather than normalised."""
    decomposed = "bep_cafe\u0301"
    gate = eligibility.Gate(tenant_id=TENANT, endpoint_id=decomposed, tenant_name="Acme")
    monkeypatch.setattr(eligibility, "gate", lambda _root: gate)
    monkeypatch.setattr(keys, "load_seed", lambda endpoint, base=None: SEED)
    fingerprint = keys.fingerprint_for_seed(SEED)
    eligibility.write_grant(
        config_dir,
        eligibility.Grant("vdl_a", "2999-01-01T00:00:00Z", TENANT, decomposed, fingerprint),
    )
    transport = Transport(answers=[(200, mint_answer())])
    with pytest.raises(VaultAgentRefusal) as info:
        _resolve(config_dir, transport)
    assert info.value.code == "invalid_id"
    # S-7: refused before the mint, so nothing is spent.
    assert transport.calls == []


def test_parse_reference_accepts_a_console_item_link() -> None:
    url = "https://console.radienthq.com/dashboard/vaults/vlt_abc/items/vit_def"
    assert parse_reference(None, url) == ("vlt_abc", "vit_def")
    assert parse_reference("vlt_x", "vit_y") == ("vlt_x", "vit_y")
    with pytest.raises(VaultAgentRefusal):
        parse_reference("vlt_x", "vit_y/../../admin")
    with pytest.raises(VaultAgentRefusal):
        parse_reference(None, "vit_y")


@pytest.mark.parametrize(
    "card_url",
    [
        f"https://console.radienthq.com/dashboard/vault-cards/{VAULT}/{ITEM}",
        f"https://Console.RadientHQ.com/dashboard/vault-cards/{VAULT}/{ITEM}",
        f"https://console.radienthq.com/dashboard/VAULT-CARDS/{VAULT}/{ITEM}",
        f"https://console.radienthq.com/dashboard/vault%2dcards/{VAULT}/{ITEM}",
        f"https://console.radienthq.com/dashboard/vault-cards/{VAULT}/{ITEM}/transactions",
        (
            f"https://console.radienthq.com/dashboard/vault-cards/{VAULT}/{ITEM}"
            f"/dashboard/vaults/{VAULT}/items/{ITEM}"
        ),
    ],
)
def test_parse_reference_refuses_console_payment_card_link_before_http(card_url: str) -> None:
    """RFC v2 R-3 / MINOR-1: anchored card URL matching catches mixed-case, encoded,
    subpath, and path-suffix smuggling links before any HTTP call."""
    with pytest.raises(VaultAgentRefusal) as info:
        parse_reference(None, card_url)
    assert info.value.code == "payment_card_resolve_refused"
    assert "checkout" in str(info.value).lower()


@pytest.mark.parametrize("raw_kind", ["payment_card", "PAYMENT_CARD", " payment_card ", 6])
def test_resolve_refuses_payment_card_kind_variants_on_mint_resolve_and_upstream_errors(
    config_dir, open_gate, raw_kind
) -> None:
    """RFC v2 R-3 / MAJOR-2: case/whitespace/int-6 payment_card variants are refused
    everywhere (mint, resolve, refusal_for)."""
    from local_operator.clients._http import APIError
    from local_operator.vault_agent.resolve import refusal_for

    # 1. Mint answer advertising payment_card stops before route 15.
    mint_card = mint_answer()
    mint_card["kind"] = raw_kind
    t_mint = Transport(answers=[(200, mint_card)])
    with pytest.raises(VaultAgentRefusal) as info_mint:
        _resolve(config_dir, t_mint)
    assert info_mint.value.code == "payment_card_resolve_refused"
    assert len(t_mint.calls) == 1  # refused before route 15

    # 2. Resolve body with payment_card variant is refused and never leaks value.
    t_body = Transport(
        answers=[
            (200, mint_answer()),
            (200, {"kind": raw_kind, "value": '{"card_id":"ic_should_not_leak"}'}),
        ]
    )
    with pytest.raises(VaultAgentRefusal) as info_body:
        _resolve(config_dir, t_body)
    assert info_body.value.code == "payment_card_resolve_refused"
    assert "ic_should_not_leak" not in str(info_body.value)

    # 3. Upstream typed refusals map cleanly to payment_card_resolve_refused.
    for err in (
        APIError("refused", status_code=403, code="payment_card_resolve_refused"),
        APIError("refused", status_code=403, code="payment_card_not_resolvable"),
        APIError("denied", status_code=403, code="vault_denied", details={"kind": raw_kind}),
        APIError(
            "unsupported",
            status_code=400,
            code="unsupported_item_kind",
            details={"reason": raw_kind},
        ),
    ):
        mapped = refusal_for(config_dir, err)
        assert mapped.code == "payment_card_resolve_refused"
        assert "checkout" in str(mapped).lower()


def test_gen1_resolve_fails_closed_on_unknown_non_none_kind(config_dir, open_gate) -> None:
    """MAJOR-2: Gen 1 resolve fails closed when server returns an unrecognized item kind."""
    t_unknown_resolve = Transport(
        answers=[
            (200, mint_answer()),
            (200, {"kind": "unknown_future_kind", "value": "secret-val"}),
        ]
    )
    with pytest.raises(VaultAgentRefusal) as info:
        _resolve(config_dir, t_unknown_resolve)
    assert info.value.code == "protocol_error"

    mint_unknown = mint_answer()
    mint_unknown["kind"] = 99
    t_unknown_mint = Transport(answers=[(200, mint_unknown)])
    with pytest.raises(VaultAgentRefusal) as info_mint:
        _resolve(config_dir, t_unknown_mint)
    assert info_mint.value.code == "protocol_error"
    assert len(t_unknown_mint.calls) == 1


def test_vault_client_freeze_card_hits_monotone_freeze_route_and_validates_ids() -> None:
    transport = Transport(answers=[(200, {"card_status": "frozen"})])
    client = make_client(transport)
    out = client.freeze_card(vault_id=VAULT, item_id=ITEM)
    assert out == {"card_status": "frozen"}
    assert len(transport.calls) == 1
    call = transport.calls[0]
    assert call["method"] == "POST"
    assert call["url"].endswith(f"/v1/vaults/{VAULT}/cards/{ITEM}/freeze")
    assert call["allow_redirects"] is False

    with pytest.raises(ValueError):
        client.freeze_card(vault_id="bad", item_id=ITEM)
    with pytest.raises(ValueError):
        client.freeze_card(vault_id=VAULT, item_id="vit_../evil")
    assert len(transport.calls) == 1
