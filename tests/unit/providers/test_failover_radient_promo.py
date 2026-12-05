"""Radient Slice 3 promotional-credit error classification and recovery tests.

Covers RFC §4.2.4 & §4.4:
- HTTP 403 ``promo_verification_required`` / ``promo_funded_account_required``:
  classified as ``billing`` notices on a valid key — never ``auth``, never
  triggering OAuth refresh or sibling credential rotation, never silently
  failing over to another provider on the primary target, and surfacing the
  server's recovery message directly.
- HTTP 429 ``promo_spend_limit_reached`` / ``promo_concurrency_limit``:
  temporary caps (not auth / bad-key failures) respecting ``Retry-After`` and
  distinguishing spend-window caps from short burst/concurrency throttles.
- HTTP 400 ``promo_request_cost_limit`` / ``promo_request_unsupported``:
  per-request promotional policy limits classified as ``billing`` notices
  rather than generic malformed schema/request bugs.
- Negative controls: ordinary HTTP 403 auth/permission rejections, HTTP 401,
  and HTTP 5xx keep their exact existing classification and failover behavior.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from local_operator.harness.subagent import _child_failure_cause
from local_operator.harness.types import (
    ChatRequest,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamStartEvent,
    StreamTextDelta,
    TextContent,
)
from local_operator.hub_sync.resolver import classify_failure as classify_resolver_error
from local_operator.providers.auth_store import AuthStore
from local_operator.providers.clients import (
    OpenAICompatClient,
    _compat_stream_error,
    _openai_response_error,
    raise_for_status,
)
from local_operator.providers.failover import (
    ProviderError,
    append_auth_recovery,
    classify_provider_error,
    extract_radient_promo_code,
    is_auth_error,
    is_context_overflow,
    is_direct_credential_rotation_error,
    is_image_rejection,
    is_input_refusal,
    is_invalidated_credential_error,
    is_radient_promo_billing_error,
    is_radient_promo_concurrency_limit_error,
    is_radient_promo_error,
    is_radient_promo_spend_limit_error,
    is_rendered_auth_error,
    is_rendered_billing_error,
    is_rendered_out_of_credits_error,
    is_request_too_large,
    is_rotation_eligible,
    is_server_side_failure,
    is_transient_error,
    is_usage_limit_error,
    stream_with_failover,
)

PROMO_VERIFICATION_MESSAGE = (
    "Your API key is valid. Free promotional credits on this account are paused "
    "pending verification. Add credits at "
    "https://console.radienthq.com/dashboard/billing?unlock=starter-credit or "
    "email support@radienthq.com to request account verification."
)
PROMO_VERIFICATION_URL = "https://console.radienthq.com/dashboard/billing?unlock=starter-credit"
PROMO_VERIFICATION_PAYLOAD: dict[str, Any] = {
    "error": {
        "type": "promo_verification_required",
        "code": "promo_verification_required",
        "message": PROMO_VERIFICATION_MESSAGE,
    },
    "action_url": PROMO_VERIFICATION_URL,
}

PROMO_FUNDED_MESSAGE = (
    "This feature requires a funded account. Add credits at "
    "https://console.radienthq.com/dashboard/billing to use it."
)
PROMO_FUNDED_PAYLOAD: dict[str, Any] = {
    "error": {
        "type": "promo_funded_account_required",
        "code": "promo_funded_account_required",
        "message": PROMO_FUNDED_MESSAGE,
    },
}

PROMO_SPEND_MESSAGE = (
    "Promotional spend window limit reached. Wait for the window to reset or "
    "add credits at https://console.radienthq.com/dashboard/billing."
)
PROMO_CONCURRENCY_MESSAGE = "Too many concurrent requests on promotional credits. Retry shortly."
PROMO_COST_LIMIT_MESSAGE = (
    "Estimated request cost exceeds the per-request promotional credit limit. "
    "Add credits at https://console.radienthq.com/dashboard/billing to lift this cap."
)
PROMO_UNSUPPORTED_MESSAGE = (
    "This request option is not supported on promotional credits. "
    "Add credits at https://console.radienthq.com/dashboard/billing to use it."
)


def _http_response(
    status: int,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    return httpx.Response(
        status,
        json=payload,
        headers=headers,
        request=httpx.Request("POST", "https://api.radienthq.com/v1/chat/completions"),
    )


def _radient_request() -> ChatRequest:
    return ChatRequest(
        model=ModelSpec(
            provider="radient",
            model_id="auto",
            base_url="https://api.radienthq.com/v1",
        ),
        messages=[Message(role="user", content=[TextContent(text="hello")])],
    )


# ---------------------------------------------------------------------------
# HTTP 403: promo_verification_required & promo_funded_account_required
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "payload", "expected_message", "expected_action_url"),
    [
        (
            "promo_verification_required",
            PROMO_VERIFICATION_PAYLOAD,
            PROMO_VERIFICATION_MESSAGE,
            PROMO_VERIFICATION_URL,
        ),
        (
            "promo_funded_account_required",
            PROMO_FUNDED_PAYLOAD,
            PROMO_FUNDED_MESSAGE,
            None,
        ),
    ],
)
def test_promo_403_via_raise_for_status_classifies_as_billing_never_auth(
    code: str,
    payload: dict[str, Any],
    expected_message: str,
    expected_action_url: str | None,
) -> None:
    with pytest.raises(ProviderError) as exc_info:
        raise_for_status(_http_response(403, payload))

    err = exc_info.value
    assert err.status == 403
    assert err.error_code == code
    assert err.action_url == expected_action_url
    assert err.kind == "billing"
    assert classify_provider_error(err) == "billing"
    assert err.auth_error is False
    assert err.retryable is False

    # Never classified as auth, invalidated, rotation-eligible, or usage-limit.
    assert is_auth_error(err) is False
    assert is_invalidated_credential_error(err) is False
    assert is_rotation_eligible(err) is False
    assert is_direct_credential_rotation_error(err) is False
    assert is_usage_limit_error(err) is False
    assert is_transient_error(err) is False
    assert is_server_side_failure(err) is False
    assert is_radient_promo_error(err) is True
    assert is_radient_promo_billing_error(err) is True

    rendered = str(err)
    assert rendered == f"billing notice (HTTP 403): {expected_message}"
    # Action URL already present in the RFC message must not be duplicated.
    if expected_action_url:
        assert rendered.count(expected_action_url) == 1
    assert is_rendered_billing_error(rendered) is True
    assert is_rendered_auth_error(rendered) is False
    assert is_rendered_out_of_credits_error(rendered) is False
    assert append_auth_recovery(rendered, "radient") == rendered
    assert _child_failure_cause(rendered) == "child-provider-error"
    assert classify_resolver_error(err) == ("provider-error", "request", None)


@pytest.mark.parametrize(
    "code",
    ["promo_verification_required", "promo_funded_account_required"],
)
def test_promo_403_detected_across_structured_json_and_serialized_forms(code: str) -> None:
    """Detection works via error_code, raw JSON, serialized prefix, or auth_error=True."""
    raw_json = json.dumps(
        {
            "error": {
                "type": code,
                "code": code,
                "message": "Limit reached while promo usage is pending verification.",
            }
        }
    )
    variants = [
        ProviderError(403, "Promo credits paused", error_code=code),
        ProviderError(
            403, "Promo credits paused", auth_error=True, retryable=True, error_code=code
        ),
        ProviderError(403, raw_json),
        ProviderError(403, raw_json, auth_error=True),
        ProviderError(403, f"{code}: Free credits paused pending verification."),
        # Even if message prose happens to contain a usage-limit marker ("limit reached"),
        # the promo billing code wins over quota heuristics.
        ProviderError(403, "Promotional limit reached; verify account", error_code=code),
    ]
    for err in variants:
        assert err.error_code == code
        assert err.kind == "billing"
        assert err.auth_error is False
        assert err.retryable is False
        assert is_auth_error(err) is False
        assert is_rotation_eligible(err) is False
        assert is_direct_credential_rotation_error(err) is False
        assert is_usage_limit_error(err) is False
        assert is_radient_promo_billing_error(err) is True


def test_promo_403_appends_safe_action_url_only_when_missing_and_rejects_unsafe_urls() -> None:
    payload_without_url_in_msg = {
        "error": {
            "type": "promo_funded_account_required",
            "code": "promo_funded_account_required",
            "message": "This feature requires a funded account.",
        },
        "action_url": "https://console.radienthq.com/dashboard/billing",
    }
    with pytest.raises(ProviderError) as exc_info:
        raise_for_status(_http_response(403, payload_without_url_in_msg))
    assert exc_info.value.action_url == "https://console.radienthq.com/dashboard/billing"
    assert "https://console.radienthq.com/dashboard/billing" in str(exc_info.value)

    for bad_url in (
        "javascript:alert(1)",
        "http://console.radienthq.com/dashboard/billing",
        "https://console.radienthq.com@evil.example/billing",
        "https://console.radienthq.com/billing\x1b[2K",
        "https://console.radienthq.com/billing\u202e",
        "https://console.radienthq.com/billing with space",
    ):
        payload = {
            "error": {
                "code": "promo_verification_required",
                "message": "Promo paused.",
            },
            "action_url": bad_url,
        }
        with pytest.raises(ProviderError) as bad_info:
            raise_for_status(_http_response(403, payload))
        assert bad_info.value.action_url is None
        assert bad_url not in str(bad_info.value)


def test_promo_403_handles_numeric_code_with_promo_type() -> None:
    payload = {
        "error": {
            "code": 403,
            "type": "promo_verification_required",
            "message": PROMO_VERIFICATION_MESSAGE,
        }
    }
    with pytest.raises(ProviderError) as exc_info:
        raise_for_status(_http_response(403, payload))
    err = exc_info.value
    assert err.error_code == "promo_verification_required"
    assert err.kind == "billing"
    assert is_auth_error(err) is False


# ---------------------------------------------------------------------------
# HTTP 429: promo_spend_limit_reached & promo_concurrency_limit
# ---------------------------------------------------------------------------


def test_promo_spend_limit_reached_429_respects_retry_after_and_distinguishes_label() -> None:
    payload = {
        "error": {
            "type": "promo_spend_limit_reached",
            "code": "promo_spend_limit_reached",
            "message": PROMO_SPEND_MESSAGE,
        }
    }
    with pytest.raises(ProviderError) as exc_info:
        raise_for_status(_http_response(429, payload, headers={"Retry-After": "3600"}))

    err = exc_info.value
    assert err.status == 429
    assert err.error_code == "promo_spend_limit_reached"
    assert err.kind == "quota"
    assert err.auth_error is False
    assert err.retryable is True
    assert err.retry_after_ms == 3_600_000
    assert is_auth_error(err) is False
    assert is_usage_limit_error(err) is True
    assert is_direct_credential_rotation_error(err) is True
    assert is_radient_promo_error(err) is True
    assert is_radient_promo_billing_error(err) is False
    assert is_radient_promo_spend_limit_error(err) is True
    assert is_radient_promo_concurrency_limit_error(err) is False

    rendered = str(err)
    assert rendered == (
        f"promotional spend limit reached (HTTP 429, retry in 1h): {PROMO_SPEND_MESSAGE}"
    )
    assert is_rendered_auth_error(rendered) is False
    assert is_rendered_out_of_credits_error(rendered) is False
    assert append_auth_recovery(rendered, "radient") == rendered


def test_promo_concurrency_limit_429_respects_retry_after_and_is_not_auth() -> None:
    payload = {
        "error": {
            "type": "promo_concurrency_limit",
            "code": "promo_concurrency_limit",
            "message": PROMO_CONCURRENCY_MESSAGE,
        }
    }
    with pytest.raises(ProviderError) as exc_info:
        raise_for_status(_http_response(429, payload, headers={"Retry-After": "2"}))

    err = exc_info.value
    assert err.status == 429
    assert err.error_code == "promo_concurrency_limit"
    assert err.kind == "quota"
    assert err.auth_error is False
    assert err.retryable is True
    assert err.retry_after_ms == 2000
    assert is_auth_error(err) is False
    assert is_usage_limit_error(err) is True
    assert is_direct_credential_rotation_error(err) is True
    assert is_radient_promo_error(err) is True
    assert is_radient_promo_billing_error(err) is False
    assert is_radient_promo_concurrency_limit_error(err) is True
    assert is_radient_promo_spend_limit_error(err) is False

    rendered = str(err)
    assert (
        rendered
        == f"rate limit or quota exceeded (HTTP 429, retry in 2s): {PROMO_CONCURRENCY_MESSAGE}"
    )
    assert is_rendered_auth_error(rendered) is False
    assert append_auth_recovery(rendered, "radient") == rendered


# ---------------------------------------------------------------------------
# HTTP 400: promo_request_cost_limit & promo_request_unsupported
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "message"),
    [
        ("promo_request_cost_limit", PROMO_COST_LIMIT_MESSAGE),
        ("promo_request_unsupported", PROMO_UNSUPPORTED_MESSAGE),
    ],
)
def test_promo_400_codes_classify_as_billing_not_generic_request_bug(
    code: str, message: str
) -> None:
    payload = {
        "error": {
            # Even if the server uses a generic OpenAI envelope type alongside the promo code.
            "type": "invalid_request_error",
            "code": code,
            "message": message,
        }
    }
    with pytest.raises(ProviderError) as exc_info:
        raise_for_status(_http_response(400, payload))

    err = exc_info.value
    assert err.status == 400
    assert err.error_code == code
    assert err.kind == "billing"
    assert classify_provider_error(err) == "billing"
    assert err.auth_error is False
    assert err.retryable is False
    assert is_auth_error(err) is False
    assert is_rotation_eligible(err) is False
    assert is_direct_credential_rotation_error(err) is False
    assert is_usage_limit_error(err) is False
    assert is_radient_promo_error(err) is True
    assert is_radient_promo_billing_error(err) is True

    rendered = str(err)
    assert rendered == f"billing notice (HTTP 400): {message}"
    assert not rendered.startswith("invalid request")
    assert is_rendered_billing_error(rendered) is True
    assert is_rendered_auth_error(rendered) is False

    # Never trips request-shape recovery heuristics (context overflow / image / input refusal).
    for probe in (err, rendered):
        assert is_context_overflow(probe) is False
        assert is_request_too_large(probe) is False
        assert is_input_refusal(probe) is False
        assert is_image_rejection(probe) is False


def test_promo_400_with_serialized_string_and_usage_prose_stays_billing() -> None:
    err = ProviderError(
        400,
        "promo_request_cost_limit: Insufficient promo allowance for usage on this request.",
    )
    assert err.error_code == "promo_request_cost_limit"
    assert err.kind == "billing"
    assert is_usage_limit_error(err) is False
    assert is_rotation_eligible(err) is False


# ---------------------------------------------------------------------------
# In-band SSE / OpenAI Responses error envelopes
# ---------------------------------------------------------------------------


def test_compat_stream_error_and_responses_error_classify_promo_codes() -> None:
    chunk = {
        "error": {
            "type": "promo_verification_required",
            "code": "promo_verification_required",
            "message": PROMO_VERIFICATION_MESSAGE,
        },
        "action_url": PROMO_VERIFICATION_URL,
    }
    sse_err = _compat_stream_error(chunk)
    assert sse_err.error_code == "promo_verification_required"
    assert sse_err.action_url == PROMO_VERIFICATION_URL
    assert sse_err.kind == "billing"
    assert sse_err.auth_error is False
    assert sse_err.retryable is False
    assert is_auth_error(sse_err) is False
    assert is_rotation_eligible(sse_err) is False

    resp_err = _openai_response_error(
        {
            "error": {
                "type": "promo_funded_account_required",
                "code": "promo_funded_account_required",
                "message": PROMO_FUNDED_MESSAGE,
            }
        }
    )
    assert resp_err.error_code == "promo_funded_account_required"
    assert resp_err.kind == "billing"
    assert resp_err.auth_error is False
    assert resp_err.retryable is False
    assert is_auth_error(resp_err) is False


# ---------------------------------------------------------------------------
# Negative controls: ordinary 403 auth, 401, and 5xx MUST NOT regress
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "message"),
    [
        ("invalid_api_key", "Invalid API key provided."),
        ("revoked_token", "This API token has been revoked."),
        ("organization_forbidden", "Your organization does not have access to this endpoint."),
        ("permission_denied", "Request had insufficient authentication scopes."),
        (None, "Forbidden"),
    ],
)
def test_ordinary_403_auth_errors_keep_exact_auth_classification_and_rotation(
    code: str | None, message: str
) -> None:
    error_obj: dict[str, Any] = {"message": message}
    if code is not None:
        error_obj["code"] = code
        error_obj["type"] = "authentication_error"

    with pytest.raises(ProviderError) as exc_info:
        raise_for_status(_http_response(403, {"error": error_obj}))

    err = exc_info.value
    assert err.status == 403
    assert err.kind == "auth"
    assert classify_provider_error(err) == "auth"
    assert err.auth_error is True
    assert err.retryable is False
    assert is_auth_error(err) is True
    assert is_rotation_eligible(err) is True
    assert is_direct_credential_rotation_error(err) is True
    assert is_radient_promo_error(err) is False
    assert is_radient_promo_billing_error(err) is False

    rendered = str(err)
    assert rendered == f"authentication failed (HTTP 403): {message}"
    assert is_rendered_auth_error(rendered) is True
    assert is_rendered_billing_error(rendered) is False
    hinted = append_auth_recovery(rendered, "radient")
    assert "/login radient" in hinted


def test_status_scoping_keeps_401_auth_and_500_transient_even_with_promo_text() -> None:
    """Status scoping guarantees 401 always stays auth and 5xx always stays transient."""
    err_401 = ProviderError(
        401,
        "Invalid bearer token (promo_verification_required)",
        auth_error=True,
        error_code="promo_verification_required",
    )
    assert (
        extract_radient_promo_code(401, err_401.message, error_code="promo_verification_required")
        is None
    )
    assert err_401.kind == "auth"
    assert is_auth_error(err_401) is True
    assert is_rotation_eligible(err_401) is True

    err_500 = ProviderError(
        500,
        "Internal error while checking promo_verification_required",
        retryable=True,
        error_code="promo_verification_required",
    )
    assert (
        extract_radient_promo_code(500, err_500.message, error_code="promo_verification_required")
        is None
    )
    assert err_500.kind == "transient"
    assert err_500.retryable is True
    assert is_radient_promo_billing_error(err_500) is False


# ---------------------------------------------------------------------------
# Real wire + stream_with_failover end-to-end tests
# ---------------------------------------------------------------------------


class _SingleKeyAuth:
    """Minimal ``FailoverAuthStore`` for 429 retry-after backoff tests."""

    def __init__(self, keys: dict[str, list[str]]) -> None:
        self._keys = {provider: list(items) for provider, items in keys.items()}
        self._idx = {provider: 0 for provider in keys}
        self.rotations: list[tuple[str, str | None]] = []
        self.force_refreshes: list[str] = []

    async def get_api_key(
        self,
        provider: str,
        session_id: str | None = None,
        *,
        force_refresh: bool = False,
        read_only: bool = False,
        model_id: str = "",
        exclude_keys: Any = None,
        exclude_credential_ids: Any = None,
    ) -> str | None:
        if force_refresh:
            self.force_refreshes.append(provider)
        pool = self._keys.get(provider, [])
        idx = self._idx.get(provider, 0)
        while idx < len(pool):
            candidate = pool[idx]
            if exclude_keys and candidate in exclude_keys:
                idx += 1
                continue
            return candidate
        return None

    def rotate_sibling(
        self,
        provider: str,
        session_id: str | None,
        error: BaseException,
        api_key: str | None = None,
        **kwargs: Any,
    ) -> bool:
        self.rotations.append((provider, api_key))
        self._idx[provider] = self._idx.get(provider, 0) + 1
        return self._idx[provider] < len(self._keys.get(provider, []))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "payload", "expected_code", "expected_fragment"),
    [
        (403, PROMO_VERIFICATION_PAYLOAD, "promo_verification_required", PROMO_VERIFICATION_URL),
        (403, PROMO_FUNDED_PAYLOAD, "promo_funded_account_required", PROMO_FUNDED_MESSAGE),
        (
            400,
            {
                "error": {
                    "type": "promo_request_cost_limit",
                    "code": "promo_request_cost_limit",
                    "message": PROMO_COST_LIMIT_MESSAGE,
                }
            },
            "promo_request_cost_limit",
            PROMO_COST_LIMIT_MESSAGE,
        ),
        (
            400,
            {
                "error": {
                    "type": "promo_request_unsupported",
                    "code": "promo_request_unsupported",
                    "message": PROMO_UNSUPPORTED_MESSAGE,
                }
            },
            "promo_request_unsupported",
            PROMO_UNSUPPORTED_MESSAGE,
        ),
    ],
)
async def test_stream_with_failover_promo_billing_never_refreshes_rotates_or_fails_over(
    tmp_path: Path,
    status: int,
    payload: dict[str, Any],
    expected_code: str,
    expected_fragment: str,
) -> None:
    """Real OpenAICompatClient -> raise_for_status -> stream_with_failover path.

    Even with sibling Radient credentials AND a configured OpenAI fallback chain,
    Radient promo 403/400 billing notices MUST:
    - make exactly 1 wire call (no retry, no OAuth refresh, no sibling rotation),
    - never silently walk to the fallback provider, and
    - surface the server's clear billing/verification recovery message directly.
    """
    store = AuthStore(tmp_path / "auth.db")
    try:
        store.upsert_credential(
            "radient",
            {
                "type": "oauth",
                "access": "tok-primary",
                "refresh": "ref-primary",
                "expires": 9_999_999_999_000,
            },
        )
        store.upsert_credential("radient", {"type": "api_key", "key": "rad-sibling-key"})
        store.upsert_credential("openai", {"type": "api_key", "key": "sk-fallback-openai"})

        force_refresh_calls: list[str] = []
        rotate_calls: list[str] = []
        orig_rotate = store.rotate_sibling
        orig_get_oauth_access = store.get_oauth_access
        orig_get_api_key = store.get_api_key

        def spy_rotate(*args: Any, **kwargs: Any) -> bool:
            rotate_calls.append(str(args))
            return orig_rotate(*args, **kwargs)

        async def spy_get_oauth_access(provider: str, *args: Any, **kwargs: Any) -> Any:
            if kwargs.get("force_refresh"):
                force_refresh_calls.append(f"oauth:{provider}")
            return await orig_get_oauth_access(provider, *args, **kwargs)

        async def spy_get_api_key(provider: str, *args: Any, **kwargs: Any) -> Any:
            if kwargs.get("force_refresh"):
                force_refresh_calls.append(f"key:{provider}")
            return await orig_get_api_key(provider, *args, **kwargs)

        store.rotate_sibling = spy_rotate  # type: ignore[method-assign]
        store.get_oauth_access = spy_get_oauth_access  # type: ignore[method-assign]
        store.get_api_key = spy_get_api_key  # type: ignore[method-assign]

        http_calls: list[tuple[str, str]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            http_calls.append((str(request.url), request.headers.get("authorization", "")))
            return httpx.Response(status, json=payload, request=request)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            wire_client = OpenAICompatClient(
                "https://api.radienthq.com/v1", http_client=http_client
            )
            target_calls: list[str] = []

            async def client_for(spec: ModelSpec) -> OpenAICompatClient:
                target_calls.append(f"{spec.provider}/{spec.model_id}")
                return wire_client

            settings = {
                "retry": {
                    "enabled": True,
                    "maxRetries": 3,
                    "baseDelayMs": 10,
                    "fallbackChains": {"radient/auto": ["openai/gpt-5"]},
                }
            }
            with pytest.raises(ProviderError) as exc_info:
                async for _ in stream_with_failover(
                    _radient_request(), store, settings, client_for
                ):
                    pass

        err = exc_info.value
        assert err.status == status
        assert err.error_code == expected_code
        assert err.kind == "billing"
        assert expected_fragment in str(err)
        # Exactly ONE call to the primary target, ZERO refreshes, ZERO rotations, ZERO failovers.
        assert target_calls == ["radient/auto"]
        assert len(http_calls) == 1
        assert force_refresh_calls == []
        assert rotate_calls == []
        # Credential rows stay healthy and unblocked in AuthStore.
        rows = store.list_credentials("radient")
        assert len(rows) == 2
        assert all(r.disabled_cause is None for r in rows)
    finally:
        store.close()


@pytest.mark.asyncio
async def test_stream_with_failover_ordinary_403_still_rotates_and_falls_back(
    tmp_path: Path,
) -> None:
    """Negative control on the exact same real wire path: ordinary 403 rotates and fails over."""
    store = AuthStore(tmp_path / "auth.db")
    try:
        store.upsert_credential("radient", {"type": "api_key", "key": "rad-bad-key-1"})
        store.upsert_credential("radient", {"type": "api_key", "key": "rad-bad-key-2"})
        store.upsert_credential("openai", {"type": "api_key", "key": "sk-fallback-openai"})

        seen_auths: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            auth_header = request.headers.get("authorization", "")
            seen_auths.append(auth_header)
            if "sk-fallback-openai" in auth_header:
                sse = (
                    'data: {"id":"1","choices":[{"delta":{"content":"fallback ok"},'
                    '"finish_reason":null}]}\n\n'
                    'data: {"id":"1","choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                    "data: [DONE]\n\n"
                )
                return httpx.Response(
                    200,
                    content=sse.encode("utf-8"),
                    headers={"content-type": "text/event-stream"},
                    request=request,
                )
            return httpx.Response(
                403,
                json={"error": {"code": "invalid_api_key", "message": "API key revoked"}},
                request=request,
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            wire_client = OpenAICompatClient(
                "https://api.radienthq.com/v1", http_client=http_client
            )

            async def client_for(_spec: ModelSpec) -> OpenAICompatClient:
                return wire_client

            settings = {
                "retry": {
                    "enabled": True,
                    "maxRetries": 2,
                    "baseDelayMs": 1,
                    "fallbackChains": {"radient/auto": ["openai/gpt-5"]},
                }
            }
            chunks: list[str] = []
            async for ev in stream_with_failover(_radient_request(), store, settings, client_for):
                if isinstance(ev, StreamTextDelta):
                    chunks.append(ev.delta)

        assert "".join(chunks) == "fallback ok"
        # Rotated across both Radient credentials and then fell over to OpenAI.
        assert any("rad-bad-key-1" in h for h in seen_auths)
        assert any("rad-bad-key-2" in h for h in seen_auths)
        assert any("sk-fallback-openai" in h for h in seen_auths)
    finally:
        store.close()


@pytest.mark.asyncio
async def test_stream_with_failover_promo_403_on_fallback_skips_rotation_and_continues_chain(
    tmp_path: Path,
) -> None:
    """When Radient is a FALLBACK (not primary), promo 403 skips rotation and tries next hop."""
    store = AuthStore(tmp_path / "auth.db")
    try:
        store.upsert_credential("anthropic", {"type": "api_key", "key": "ant-key"})
        store.upsert_credential("radient", {"type": "api_key", "key": "rad-key-1"})
        store.upsert_credential("radient", {"type": "api_key", "key": "rad-key-2"})
        store.upsert_credential("openai", {"type": "api_key", "key": "sk-ok"})

        calls: list[tuple[str, str | None]] = []

        class _FakeClient:
            def __init__(self, spec: ModelSpec) -> None:
                self.spec = spec

            async def stream(
                self, _req: ChatRequest, api_key: str | None, oauth_access: Any = None
            ):
                calls.append((f"{self.spec.provider}/{self.spec.model_id}", api_key))
                if self.spec.provider == "anthropic":
                    raise ProviderError(429, "rate limited", retryable=True, retry_after_ms=60_000)
                if self.spec.provider == "radient":
                    raise ProviderError(
                        403,
                        PROMO_VERIFICATION_MESSAGE,
                        error_code="promo_verification_required",
                    )
                yield StreamStartEvent()
                yield StreamTextDelta(delta="served by openai")
                yield StreamEndEvent(stop_reason="stop")

        async def client_for(spec: ModelSpec) -> Any:
            return _FakeClient(spec)

        req = ChatRequest(
            model=ModelSpec(provider="anthropic", model_id="claude-opus-5"),
            messages=[Message(role="user", content=[TextContent(text="hi")])],
        )
        settings = {
            "retry": {
                "enabled": True,
                "maxRetries": 2,
                "baseDelayMs": 1,
                "fallbackChains": {
                    "anthropic/claude-opus-5": ["radient/auto", "openai/gpt-5"],
                },
            }
        }
        chunks: list[str] = []
        async for ev in stream_with_failover(req, store, settings, client_for):
            if isinstance(ev, StreamTextDelta):
                chunks.append(ev.delta)

        assert "".join(chunks) == "served by openai"
        radient_calls = [c for c in calls if c[0] == "radient/auto"]
        # Radient was tried ONCE — no sibling rotation on promo 403 — then chain moved to openai.
        assert len(radient_calls) == 1
    finally:
        store.close()


@pytest.mark.asyncio
async def test_promo_spend_limit_429_honours_short_retry_after_once_and_skips_long_or_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``promo_spend_limit_reached`` honours short Retry-After once, never hammers without it."""
    import local_operator.providers.failover as fo

    sleeps: list[int] = []

    async def fake_sleep(delay_ms: int, _signal: Any) -> None:
        sleeps.append(delay_ms)

    monkeypatch.setattr(fo, "_abortable_sleep", fake_sleep)
    settings = {"retry": {"enabled": True, "maxRetries": 3, "baseDelayMs": 100}}

    # Case 1: short Retry-After (5s) -> sleeps 5s and retries ONCE, succeeding on attempt 2.
    attempts_short = 0

    class _ShortSpendClient:
        async def stream(self, _req: ChatRequest, _api_key: str | None, oauth_access: Any = None):
            nonlocal attempts_short
            attempts_short += 1
            if attempts_short == 1:
                raise ProviderError(
                    429,
                    PROMO_SPEND_MESSAGE,
                    retryable=True,
                    retry_after_ms=5000,
                    error_code="promo_spend_limit_reached",
                )
            yield StreamStartEvent()
            yield StreamTextDelta(delta="recovered after window")
            yield StreamEndEvent(stop_reason="stop")

    async def short_client_for(_spec: ModelSpec) -> Any:
        return _ShortSpendClient()

    auth_short = _SingleKeyAuth({"radient": ["rad-key-1"]})
    out: list[str] = []
    async for ev in stream_with_failover(
        _radient_request(), auth_short, settings, short_client_for
    ):
        if isinstance(ev, StreamTextDelta):
            out.append(ev.delta)
    assert "".join(out) == "recovered after window"
    assert attempts_short == 2
    assert sleeps == [5000]
    assert auth_short.force_refreshes == []

    # Case 2: long Retry-After (1h) -> does NOT sleep; surfaces immediately.
    sleeps.clear()
    attempts_long = 0

    class _LongSpendClient:
        async def stream(self, _req: ChatRequest, _api_key: str | None, oauth_access: Any = None):
            nonlocal attempts_long
            attempts_long += 1
            raise ProviderError(
                429,
                PROMO_SPEND_MESSAGE,
                retryable=True,
                retry_after_ms=3_600_000,
                error_code="promo_spend_limit_reached",
            )
            yield  # pragma: no cover

    async def long_client_for(_spec: ModelSpec) -> Any:
        return _LongSpendClient()

    auth_long = _SingleKeyAuth({"radient": ["rad-key-1"]})
    with pytest.raises(ProviderError) as long_exc:
        async for _ in stream_with_failover(
            _radient_request(), auth_long, settings, long_client_for
        ):
            pass
    assert attempts_long == 1
    assert sleeps == []
    assert auth_long.force_refreshes == []
    assert "promotional spend limit reached (HTTP 429, retry in 1h)" in str(long_exc.value)

    # Case 3: no Retry-After -> does NOT do blind sub-second burst retries.
    sleeps.clear()
    attempts_no_header = 0

    class _NoHeaderSpendClient:
        async def stream(self, _req: ChatRequest, _api_key: str | None, oauth_access: Any = None):
            nonlocal attempts_no_header
            attempts_no_header += 1
            raise ProviderError(
                429,
                PROMO_SPEND_MESSAGE,
                retryable=True,
                retry_after_ms=None,
                error_code="promo_spend_limit_reached",
            )
            yield  # pragma: no cover

    async def no_hdr_client_for(_spec: ModelSpec) -> Any:
        return _NoHeaderSpendClient()

    auth_no_hdr = _SingleKeyAuth({"radient": ["rad-key-1"]})
    with pytest.raises(ProviderError) as no_hdr_exc:
        async for _ in stream_with_failover(
            _radient_request(), auth_no_hdr, settings, no_hdr_client_for
        ):
            pass
    assert attempts_no_header == 1
    assert sleeps == []
    assert auth_no_hdr.force_refreshes == []
    assert str(no_hdr_exc.value).startswith("promotional spend limit reached (HTTP 429):")


@pytest.mark.asyncio
async def test_promo_concurrency_limit_429_retries_after_retry_after_and_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``promo_concurrency_limit`` respects Retry-After and retries up to 2 times."""
    import local_operator.providers.failover as fo

    sleeps: list[int] = []

    async def fake_sleep(delay_ms: int, _signal: Any) -> None:
        sleeps.append(delay_ms)

    monkeypatch.setattr(fo, "_abortable_sleep", fake_sleep)
    attempts = 0

    class _ConcurrencyClient:
        async def stream(self, _req: ChatRequest, _api_key: str | None, oauth_access: Any = None):
            nonlocal attempts
            attempts += 1
            if attempts <= 2:
                raise ProviderError(
                    429,
                    PROMO_CONCURRENCY_MESSAGE,
                    retryable=True,
                    retry_after_ms=2000,
                    error_code="promo_concurrency_limit",
                )
            yield StreamStartEvent()
            yield StreamTextDelta(delta="slot acquired")
            yield StreamEndEvent(stop_reason="stop")

    async def client_for(_spec: ModelSpec) -> Any:
        return _ConcurrencyClient()

    settings = {"retry": {"enabled": True, "maxRetries": 3, "baseDelayMs": 100}}
    auth = _SingleKeyAuth({"radient": ["rad-key-1"]})
    out: list[str] = []
    async for ev in stream_with_failover(_radient_request(), auth, settings, client_for):
        if isinstance(ev, StreamTextDelta):
            out.append(ev.delta)
    assert "".join(out) == "slot acquired"
    assert attempts == 3
    assert sleeps == [2000, 2000]
    assert auth.force_refreshes == []
