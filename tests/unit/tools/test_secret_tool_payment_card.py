"""RFC v2 R-3: ``secret(op="vault_resolve")`` hard refusal for ``kind == "payment_card"``.

Verifies that virtual payment cards can NEVER be written into ``VariableStore``
or exposed to shell environment variables through any path:
1. Console card deep link (``/dashboard/vault-cards/{vault_id}/{item_id}``)
2. Explicit ``kind="payment_card"`` argument on ``execute_secret``
3. Defense-in-depth refusal in ``_op_vault_resolve`` if ``resolve_item`` ever
   returns ``Resolved(..., kind="payment_card")``
4. Upstream ``payment_card_resolve_refused`` / ``vault_denied`` refusal
"""

from __future__ import annotations

import logging

import pytest

from local_operator.clients._http import APIError
from local_operator.harness.types import AbortSignal, ToolContext
from local_operator.tools.secret_tool import execute_secret
from local_operator.variables import VariableStore
from local_operator.vault_agent import resolve

VAULT = "vlt_" + "a" * 24
ITEM = "vit_" + "1" * 24
SENSITIVE_MARKER = "4111111111114242-cvv-999"


@pytest.mark.asyncio
async def test_vault_resolve_refuses_console_card_url_before_http_and_store(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    called = {"resolve": 0}

    def _boom(*_args, **_kwargs):
        called["resolve"] += 1
        raise AssertionError("resolve_item must not be called for a vault-cards link")

    monkeypatch.setattr(resolve, "resolve_item", _boom)
    store = VariableStore()
    caplog.set_level(logging.DEBUG)

    result = await execute_secret(
        "call-card-url",
        {
            "op": "vault_resolve",
            "item_id": f"https://console.radienthq.com/dashboard/vault-cards/{VAULT}/{ITEM}",
            "name": "corp_card",
        },
        AbortSignal(),
        None,
        ToolContext(variables=store),
    )

    assert result.is_error
    assert result.details == {"op": "vault_resolve", "code": "payment_card_resolve_refused"}
    assert "checkout" in result.text.lower()
    assert called["resolve"] == 0
    assert store.credential_names() == []
    assert store.credential_env() == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("raw_kind", ["payment_card", "PAYMENT_CARD", " payment_card ", 6])
async def test_vault_resolve_refuses_explicit_payment_card_kind_before_http_and_store(
    monkeypatch: pytest.MonkeyPatch, raw_kind
) -> None:
    called = {"resolve": 0}

    def _boom(*_args, **_kwargs):
        called["resolve"] += 1
        raise AssertionError("resolve_item must not be called when kind=payment_card")

    monkeypatch.setattr(resolve, "resolve_item", _boom)
    store = VariableStore()

    result = await execute_secret(
        "call-card-kind",
        {
            "op": "vault_resolve",
            "vault_id": VAULT,
            "item_id": ITEM,
            "kind": raw_kind,
            "name": "corp_card",
        },
        AbortSignal(),
        None,
        ToolContext(variables=store),
    )

    assert result.is_error
    assert result.details == {"op": "vault_resolve", "code": "payment_card_resolve_refused"}
    assert "checkout" in result.text.lower()
    assert called["resolve"] == 0
    assert store.credential_names() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("raw_kind", ["payment_card", "PAYMENT_CARD", " payment_card ", 6])
async def test_vault_resolve_refuses_resolved_payment_card_before_variable_store_write(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, raw_kind
) -> None:
    """Defense-in-depth (MAJOR-2): even if resolve_item returned a payment_card
    payload (any case/whitespace or int 6), _op_vault_resolve must refuse BEFORE
    VariableStore.store_credential."""

    def _fake_resolve(_root, *, vault_id: str, item_id: str) -> resolve.Resolved:
        assert vault_id == VAULT and item_id == ITEM
        return resolve.Resolved(
            value=SENSITIVE_MARKER,
            username="cardholder",
            expires_at=None,
            name="Cloud Card",
            kind=raw_kind,  # type: ignore[arg-type]
        )

    monkeypatch.setattr(resolve, "resolve_item", _fake_resolve)
    store = VariableStore()
    caplog.set_level(logging.DEBUG)

    result = await execute_secret(
        "call-card-resolved",
        {
            "op": "vault_resolve",
            "vault_id": VAULT,
            "item_id": ITEM,
            "name": "corp_card",
        },
        AbortSignal(),
        None,
        ToolContext(variables=store),
    )

    assert result.is_error
    assert result.details == {"op": "vault_resolve", "code": "payment_card_resolve_refused"}
    assert "checkout" in result.text.lower()
    assert SENSITIVE_MARKER not in result.text
    assert SENSITIVE_MARKER not in repr(result.details)
    assert SENSITIVE_MARKER not in caplog.text
    assert store.credential_names() == []
    assert store.credential_env() == {}


@pytest.mark.asyncio
async def test_vault_resolve_surfaces_upstream_payment_card_refusal_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _refuse(_root, *, vault_id: str, item_id: str) -> resolve.Resolved:
        raise resolve.refusal_for(
            _root,
            APIError(
                "payment cards cannot be resolved",
                status_code=403,
                code="payment_card_resolve_refused",
            ),
        )

    monkeypatch.setattr(resolve, "resolve_item", _refuse)
    store = VariableStore()

    result = await execute_secret(
        "call-card-upstream",
        {
            "op": "vault_resolve",
            "vault_id": VAULT,
            "item_id": ITEM,
            "name": "corp_card",
        },
        AbortSignal(),
        None,
        ToolContext(variables=store),
    )

    assert result.is_error
    assert result.details == {"op": "vault_resolve", "code": "payment_card_resolve_refused"}
    assert "checkout" in result.text.lower()
    assert store.credential_names() == []
