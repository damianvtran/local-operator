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
import sqlite3
import threading
import time
from collections.abc import Callable
from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator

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
from local_operator.incidents import classify_incident
from local_operator.providers.auth_store import AuthStore
from local_operator.providers.clients import (
    OpenAICompatClient,
    _compat_stream_error,
    _openai_response_error,
    raise_for_status,
)
from local_operator.providers.failover import (
    FailoverRouteState,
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
    is_radient_promo_rate_limit_error,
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
    assert rendered == f"{code} (HTTP 403): {expected_message}"
    # Action URL already present in the RFC message must not be duplicated.
    if expected_action_url:
        assert rendered.count(expected_action_url) == 1
    assert is_rendered_billing_error(rendered) is True
    assert is_rendered_auth_error(rendered) is False
    assert is_rendered_out_of_credits_error(rendered) is False
    assert append_auth_recovery(rendered, "radient") == rendered
    assert _child_failure_cause(rendered) == "child-provider-error"
    assert classify_resolver_error(err) == ("provider-error", "request", None)
    assert classify_incident(rendered).category == "billing"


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
        ProviderError(403, "Promo credits paused", provider="radient", error_code=code),
        ProviderError(
            403,
            "Promo credits paused",
            auth_error=True,
            retryable=True,
            provider="radient",
            error_code=code,
        ),
        ProviderError(403, raw_json, provider="radient"),
        ProviderError(403, raw_json, auth_error=True, provider="radient"),
        ProviderError(
            403, f"{code}: Free credits paused pending verification.", provider="radient"
        ),
        # Even if message prose happens to contain a usage-limit marker ("limit reached"),
        # the promo billing code wins over quota heuristics on Radient.
        ProviderError(
            403,
            "Promotional limit reached; verify account",
            provider="radient-key",
            error_code=code,
        ),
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
    assert is_rotation_eligible(err) is False
    assert is_direct_credential_rotation_error(err) is False
    assert is_radient_promo_error(err) is True
    assert is_radient_promo_billing_error(err) is False
    assert is_radient_promo_rate_limit_error(err) is True
    assert is_radient_promo_spend_limit_error(err) is True
    assert is_radient_promo_concurrency_limit_error(err) is False

    rendered = str(err)
    assert rendered == (
        f"rate limit or quota exceeded (HTTP 429, retry in 1h): {PROMO_SPEND_MESSAGE}"
    )
    assert is_rendered_auth_error(rendered) is False
    assert is_rendered_out_of_credits_error(rendered) is False
    assert append_auth_recovery(rendered, "radient") == rendered
    assert classify_incident(rendered).category == "rate-limit"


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
    assert is_rotation_eligible(err) is False
    assert is_direct_credential_rotation_error(err) is False
    assert is_radient_promo_error(err) is True
    assert is_radient_promo_billing_error(err) is False
    assert is_radient_promo_rate_limit_error(err) is True
    assert is_radient_promo_concurrency_limit_error(err) is True
    assert is_radient_promo_spend_limit_error(err) is False

    rendered = str(err)
    assert (
        rendered
        == f"rate limit or quota exceeded (HTTP 429, retry in 2s): {PROMO_CONCURRENCY_MESSAGE}"
    )
    assert is_rendered_auth_error(rendered) is False
    assert append_auth_recovery(rendered, "radient") == rendered
    assert classify_incident(rendered).category == "rate-limit"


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
    assert rendered == f"{code} (HTTP 400): {message}"
    assert not rendered.startswith("invalid request")
    assert is_rendered_billing_error(rendered) is True
    assert is_rendered_auth_error(rendered) is False
    assert classify_incident(rendered).category == "billing"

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
        provider="radient",
    )
    assert err.error_code == "promo_request_cost_limit"
    assert err.kind == "billing"
    assert is_usage_limit_error(err) is False
    assert is_rotation_eligible(err) is False
    assert str(err) == (
        "promo_request_cost_limit (HTTP 400): "
        "Insufficient promo allowance for usage on this request."
    )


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
    sse_err = _compat_stream_error(chunk, provider="radient")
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
        },
        provider="radient",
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
    assert "rate limit or quota exceeded (HTTP 429, retry in 1h)" in str(long_exc.value)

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
    assert str(no_hdr_exc.value).startswith("rate limit or quota exceeded (HTTP 429):")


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


# ---------------------------------------------------------------------------
# Wave 1 remediation regressions — real loopback HTTP + AuthStore + SSE + i18n
# ---------------------------------------------------------------------------


@contextmanager
def _loopback_server(
    respond: Callable[[str, dict[str, str], bytes], tuple[int, dict[str, str], bytes]],
) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    """Run a real loopback HTTP server on ``127.0.0.1:0`` and record every request."""
    records: list[dict[str, Any]] = []
    lock = threading.Lock()

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 — BaseHTTPRequestHandler contract
            length = int(self.headers.get("content-length", "0") or "0")
            body = self.rfile.read(length) if length else b""
            headers = {k.lower(): v for k, v in self.headers.items()}
            with lock:
                records.append(
                    {
                        "path": self.path,
                        "authorization": headers.get("authorization", ""),
                        "ts": time.monotonic(),
                    }
                )
            status, resp_headers, resp_body = respond(self.path, headers, body)
            self.send_response(status)
            for key, value in resp_headers.items():
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(resp_body)))
            self.end_headers()
            self.wfile.write(resp_body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}/v1", records
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def _credential_block_count(db_path: Path, provider: str | None = None) -> int:
    with closing(sqlite3.connect(db_path)) as conn:
        if provider is None:
            row = conn.execute("SELECT COUNT(*) FROM auth_credential_blocks").fetchone()
        else:
            row = conn.execute(
                "SELECT COUNT(*) FROM auth_credential_blocks WHERE provider_key LIKE ?",
                (f"{provider}:%",),
            ).fetchone()
        return int(row[0]) if row else 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("promo_code", "message"),
    [
        ("promo_spend_limit_reached", PROMO_SPEND_MESSAGE),
        ("promo_concurrency_limit", PROMO_CONCURRENCY_MESSAGE),
    ],
)
async def test_loopback_long_promo_429_never_rotates_or_blocks_valid_credentials(
    tmp_path: Path,
    promo_code: str,
    message: str,
) -> None:
    """BLOCKER-1: long promo 429 (Retry-After: 3600) with siblings: 1 call, 0 rotations, 0 block."""
    body = json.dumps(
        {"error": {"type": promo_code, "code": promo_code, "message": message}}
    ).encode("utf-8")

    def respond(_path: str, _headers: dict[str, str], _req_body: bytes):
        return (
            429,
            {"Content-Type": "application/json", "Retry-After": "3600"},
            body,
        )

    db_path = tmp_path / "auth.db"
    store = AuthStore(db_path)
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

        rotate_calls: list[tuple[Any, ...]] = []
        force_refresh_calls: list[str] = []
        orig_rotate = store.rotate_sibling
        orig_get_oauth = store.get_oauth_access
        orig_get_key = store.get_api_key

        def spy_rotate(*args: Any, **kwargs: Any) -> bool:
            rotate_calls.append(args)
            return orig_rotate(*args, **kwargs)

        async def spy_oauth(provider: str, *args: Any, **kwargs: Any) -> Any:
            if kwargs.get("force_refresh"):
                force_refresh_calls.append(f"oauth:{provider}")
            return await orig_get_oauth(provider, *args, **kwargs)

        async def spy_key(provider: str, *args: Any, **kwargs: Any) -> Any:
            if kwargs.get("force_refresh"):
                force_refresh_calls.append(f"key:{provider}")
            return await orig_get_key(provider, *args, **kwargs)

        store.rotate_sibling = spy_rotate  # type: ignore[method-assign]
        store.get_oauth_access = spy_oauth  # type: ignore[method-assign]
        store.get_api_key = spy_key  # type: ignore[method-assign]

        with _loopback_server(respond) as (base_url, wire_records):
            req = ChatRequest(
                model=ModelSpec(provider="radient", model_id="auto", base_url=base_url),
                messages=[Message(role="user", content=[TextContent(text="hello")])],
            )
            async with httpx.AsyncClient() as http_client:
                wire_client = OpenAICompatClient(base_url, http_client=http_client)

                async def client_for(_spec: ModelSpec) -> OpenAICompatClient:
                    return wire_client

                settings = {"retry": {"enabled": True, "maxRetries": 3, "baseDelayMs": 10}}
                t0 = time.monotonic()
                with pytest.raises(ProviderError) as exc_info:
                    async for _ in stream_with_failover(req, store, settings, client_for):
                        pass
                elapsed = time.monotonic() - t0

        err = exc_info.value
        assert err.status == 429
        assert err.error_code == promo_code
        assert err.retry_after_ms == 3_600_000
        assert len(wire_records) == 1
        assert [r["authorization"] for r in wire_records] == ["Bearer tok-primary"]
        assert rotate_calls == []
        assert force_refresh_calls == []
        assert _credential_block_count(db_path) == 0
        assert all(row.disabled_cause is None for row in store.list_credentials("radient"))
        assert elapsed < 5.0
    finally:
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("promo_code", "expected_attempts"),
    [
        ("promo_spend_limit_reached", 2),  # 1 initial + 1 bounded same-credential retry
        ("promo_concurrency_limit", 3),  # 1 initial + 2 bounded same-credential retries
    ],
)
async def test_loopback_short_persistent_promo_429_stays_same_credential_bounded_and_unblocked(
    tmp_path: Path,
    promo_code: str,
    expected_attempts: int,
) -> None:
    """BLOCKER-1: persistent short promo 429 retries in place, honours Retry-After, 0 blocks."""
    body = json.dumps(
        {"error": {"type": promo_code, "code": promo_code, "message": "temporary promo cap"}}
    ).encode("utf-8")

    def respond(_path: str, _headers: dict[str, str], _req_body: bytes):
        return (429, {"Content-Type": "application/json", "Retry-After": "1"}, body)

    db_path = tmp_path / "auth.db"
    store = AuthStore(db_path)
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

        rotate_calls: list[Any] = []
        orig_rotate = store.rotate_sibling

        def spy_rotate(*args: Any, **kwargs: Any) -> bool:
            rotate_calls.append(args)
            return orig_rotate(*args, **kwargs)

        store.rotate_sibling = spy_rotate  # type: ignore[method-assign]

        with _loopback_server(respond) as (base_url, wire_records):
            req = ChatRequest(
                model=ModelSpec(provider="radient", model_id="auto", base_url=base_url),
                messages=[Message(role="user", content=[TextContent(text="hello")])],
            )
            async with httpx.AsyncClient() as http_client:
                wire_client = OpenAICompatClient(base_url, http_client=http_client)

                async def client_for(_spec: ModelSpec) -> OpenAICompatClient:
                    return wire_client

                settings = {"retry": {"enabled": True, "maxRetries": 5, "baseDelayMs": 10}}
                with pytest.raises(ProviderError) as exc_info:
                    async for _ in stream_with_failover(req, store, settings, client_for):
                        pass

        assert exc_info.value.error_code == promo_code
        assert len(wire_records) == expected_attempts
        # Every attempt used the exact same primary bearer — never rotated to sibling.
        assert [r["authorization"] for r in wire_records] == [
            "Bearer tok-primary"
        ] * expected_attempts
        # Each retry waited at least the advertised 1s Retry-After.
        for prev, curr in zip(wire_records, wire_records[1:]):
            assert curr["ts"] - prev["ts"] >= 0.9
        assert rotate_calls == []
        assert _credential_block_count(db_path) == 0
    finally:
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "promo_code",
    ["promo_spend_limit_reached", "promo_concurrency_limit"],
)
async def test_promo_429_isolated_pinned_and_revisit_paths_never_rotate_or_double_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    promo_code: str,
) -> None:
    """BLOCKER-1: isolated, pinned, and revisit paths respect the same-credential cap."""
    import local_operator.providers.failover as fo

    sleeps: list[int] = []

    async def fake_sleep(delay_ms: int, _signal: Any) -> None:
        sleeps.append(delay_ms)

    monkeypatch.setattr(fo, "_abortable_sleep", fake_sleep)

    db_path = tmp_path / "auth.db"
    store = AuthStore(db_path)
    try:
        store.upsert_credential("radient", {"type": "api_key", "key": "rad-key-1"})
        store.upsert_credential("radient", {"type": "api_key", "key": "rad-key-2"})
        store.upsert_credential("openai", {"type": "api_key", "key": "sk-fallback"})

        # 1. Isolated errand (retry disabled): 1 call, 0 sibling re-resolve, 0 blocks.
        isolated_calls: list[str | None] = []

        class _IsolatedClient:
            async def stream(
                self, _req: ChatRequest, api_key: str | None, oauth_access: Any = None
            ):
                isolated_calls.append(api_key)
                raise ProviderError(
                    429,
                    "promo cap",
                    retryable=True,
                    retry_after_ms=3_600_000,
                    provider="radient",
                    error_code=promo_code,
                )
                yield  # pragma: no cover

        async def iso_client_for(_spec: ModelSpec) -> Any:
            return _IsolatedClient()

        isolated_req = ChatRequest(
            model=ModelSpec(provider="radient", model_id="auto"),
            messages=[Message(role="user", content=[TextContent(text="title")])],
            isolated=True,
        )
        with pytest.raises(ProviderError) as iso_exc:
            async for _ in stream_with_failover(
                isolated_req, store, {"retry": {"enabled": True, "maxRetries": 3}}, iso_client_for
            ):
                pass
        assert iso_exc.value.error_code == promo_code
        assert len(isolated_calls) == 1
        assert _credential_block_count(db_path) == 0

        # 2. Pinned route with long Retry-After (3600s): 1 call (no early probation retry!).
        pinned_calls: list[str | None] = []
        sleeps.clear()

        class _PinnedClient:
            async def stream(
                self, _req: ChatRequest, api_key: str | None, oauth_access: Any = None
            ):
                pinned_calls.append(api_key)
                raise ProviderError(
                    429,
                    "promo cap",
                    retryable=True,
                    retry_after_ms=3_600_000,
                    provider="radient",
                    error_code=promo_code,
                )
                yield  # pragma: no cover

        async def pinned_client_for(_spec: ModelSpec) -> Any:
            return _PinnedClient()

        pinned_req = ChatRequest(
            model=ModelSpec(provider="radient", model_id="auto"),
            messages=[Message(role="user", content=[TextContent(text="pinned")])],
        )
        with pytest.raises(ProviderError):
            async for _ in stream_with_failover(
                pinned_req,
                store,
                {"retry": {"enabled": True, "maxRetries": 3, "baseDelayMs": 10}},
                pinned_client_for,
                route_state=FailoverRouteState(launch_pin="radient/auto"),
            ):
                pass
        assert len(pinned_calls) == 1
        assert sleeps == []
        assert _credential_block_count(db_path) == 0

        # 3. Revisit path: Radient exhausts its bounded short-retry budget, OpenAI fallback
        #    returns a recoverable short 429 triggering the revisit sweep -> Radient is NOT
        #    revisited a second time.
        revisit_calls: list[tuple[str, str | None]] = []
        sleeps.clear()

        class _RevisitClient:
            def __init__(self, spec: ModelSpec) -> None:
                self.spec = spec

            async def stream(
                self, _req: ChatRequest, api_key: str | None, oauth_access: Any = None
            ):
                revisit_calls.append((self.spec.provider, api_key))
                if self.spec.provider == "radient":
                    raise ProviderError(
                        429,
                        "promo cap",
                        retryable=True,
                        retry_after_ms=1000,
                        provider="radient",
                        error_code=promo_code,
                    )
                raise ProviderError(
                    429,
                    "openai burst",
                    retryable=True,
                    retry_after_ms=1000,
                    provider="openai",
                )
                yield  # pragma: no cover

        async def revisit_client_for(spec: ModelSpec) -> Any:
            return _RevisitClient(spec)

        settings = {
            "retry": {
                "enabled": True,
                "maxRetries": 3,
                "baseDelayMs": 10,
                "fallbackChains": {"radient/auto": ["openai/gpt-5"]},
            }
        }
        with pytest.raises(ProviderError):
            async for _ in stream_with_failover(
                _radient_request(), store, settings, revisit_client_for
            ):
                pass
        radient_hits = [key for prov, key in revisit_calls if prov == "radient"]
        expected_radient = 2 if promo_code == "promo_spend_limit_reached" else 3
        assert len(radient_hits) == expected_radient
        assert len(set(radient_hits)) == 1
        # OpenAI's ordinary 429 legitimately blocked its own credential while
        # Radient's promo 429 left ZERO blocks on Radient credentials.
        assert _credential_block_count(db_path, provider="radient") == 0
        assert _credential_block_count(db_path, provider="openai") >= 1
    finally:
        store.close()


@pytest.mark.asyncio
async def test_loopback_responses_sse_terminal_events_preserve_nested_code() -> None:
    """BLOCKER-2: POST /responses SSE response.failed reads inner error code & validated link."""
    scenarios: list[tuple[str, dict[str, Any], int | None, str, str, bool, str | None]] = [
        (
            "openai",
            {
                "type": "response.failed",
                "response": {
                    "status": "failed",
                    "error": {"code": "invalid_api_key", "message": "account policy"},
                },
            },
            401,
            "auth",
            "invalid_api_key",
            False,
            None,
        ),
        (
            "openai",
            {
                "type": "response.failed",
                "response": {
                    "status": "failed",
                    "error": {"code": "context_length_exceeded", "message": "too many tokens"},
                },
            },
            400,
            "request",
            "context_length_exceeded",
            False,
            None,
        ),
        (
            "radient",
            {
                "type": "response.failed",
                "response": {
                    "status": "failed",
                    "error": {
                        "code": "promo_verification_required",
                        "message": "account policy",
                        "action_url": PROMO_VERIFICATION_URL,
                    },
                },
            },
            None,
            "billing",
            "promo_verification_required",
            False,
            PROMO_VERIFICATION_URL,
        ),
    ]

    for (
        provider,
        event_payload,
        expected_status,
        expected_kind,
        expected_code,
        expected_retryable,
        expected_url,
    ) in scenarios:
        sse_bytes = f"event: response.failed\ndata: {json.dumps(event_payload)}\n\n".encode("utf-8")

        def respond(
            _path: str,
            _headers: dict[str, str],
            _req_body: bytes,
            payload_bytes: bytes = sse_bytes,
        ):
            return (200, {"Content-Type": "text/event-stream"}, payload_bytes)

        with _loopback_server(respond) as (base_url, wire_records):
            req = ChatRequest(
                model=ModelSpec(
                    provider=provider,
                    model_id="gpt-5",
                    base_url=base_url,
                    supports_responses_api=True,
                ),
                messages=[Message(role="user", content=[TextContent(text="hello")])],
            )
            async with httpx.AsyncClient() as http_client:
                client = OpenAICompatClient(
                    base_url, http_client=http_client, openai_api="responses"
                )
                with pytest.raises(ProviderError) as exc_info:
                    async for _ in client.stream(req, api_key="sk-test"):
                        pass

        err = exc_info.value
        assert len(wire_records) == 1
        assert wire_records[0]["path"].endswith("/responses")
        assert err.status == expected_status
        assert err.kind == expected_kind
        assert err.error_code == expected_code
        assert err.retryable is expected_retryable
        assert err.action_url == expected_url
        rendered = str(err)
        assert "response.failed" not in rendered
        if expected_url is not None:
            assert rendered.count(expected_url) == 1
            assert classify_incident(rendered).category == "billing"
            assert _child_failure_cause(rendered) == "child-provider-error"

    # Radient response.failed with top-level action_url appends valid link once and drops http://.
    top_url_err = _openai_response_error(
        {
            "type": "response.failed",
            "response": {
                "error": {"code": "promo_verification_required", "message": "account policy"}
            },
            "action_url": PROMO_VERIFICATION_URL,
        },
        provider="radient",
    )
    assert top_url_err.kind == "billing"
    assert top_url_err.action_url == PROMO_VERIFICATION_URL
    assert str(top_url_err).count(PROMO_VERIFICATION_URL) == 1

    unsafe_resp_err = _openai_response_error(
        {
            "type": "response.failed",
            "response": {"error": {"type": "promo_verification_required"}},
            "action_url": "http://example.org/billing",
        },
        provider="radient",
    )
    assert unsafe_resp_err.action_url is None
    assert "http://example.org/billing" not in str(unsafe_resp_err)

    # OpenAI response.failed carrying a promo code + action_url must NOT be treated as Radient.
    openai_promo_err = _openai_response_error(
        {
            "type": "response.failed",
            "response": {
                "error": {
                    "code": "promo_verification_required",
                    "message": "account policy",
                    "action_url": PROMO_VERIFICATION_URL,
                }
            },
        },
        provider="openai",
    )
    assert openai_promo_err.kind != "billing"
    assert openai_promo_err.action_url is None
    assert PROMO_VERIFICATION_URL not in str(openai_promo_err)


@pytest.mark.asyncio
async def test_provider_scoping_structured_precedence_and_statusless_inband() -> None:
    """MAJOR-1: promo handling stays Radient-scoped, prefers structured codes, keeps categories."""
    # 1. OpenAI 403 with explicit permission_denied and incidental promo prose stays auth.
    openai_body = json.dumps(
        {
            "error": {
                "code": "permission_denied",
                "message": "Access to resource promo_verification_required denied",
            }
        }
    ).encode("utf-8")

    def respond_openai(_path: str, _headers: dict[str, str], _req_body: bytes):
        return (403, {"Content-Type": "application/json"}, openai_body)

    with _loopback_server(respond_openai) as (base_url, _records):
        req = ChatRequest(
            model=ModelSpec(provider="openai", model_id="gpt-5", base_url=base_url),
            messages=[Message(role="user", content=[TextContent(text="hello")])],
        )
        async with httpx.AsyncClient() as http_client:
            client = OpenAICompatClient(base_url, http_client=http_client)
            with pytest.raises(ProviderError) as exc_info:
                async for _ in client.stream(req, api_key="sk-openai"):
                    pass
    openai_err = exc_info.value
    assert openai_err.status == 403
    assert openai_err.kind == "auth"
    assert openai_err.auth_error is True
    assert is_rotation_eligible(openai_err) is True
    assert is_radient_promo_error(openai_err) is False
    assert classify_incident(str(openai_err)).category == "auth"
    assert classify_incident(str(openai_err), provider="openai").category == "auth"

    # 2. Even an OpenAI 403 with error.code == "promo_verification_required" stays auth.
    openai_code_resp = httpx.Response(
        403,
        json={
            "error": {
                "code": "promo_verification_required",
                "message": "Third-party resource policy",
            },
            "action_url": PROMO_VERIFICATION_URL,
        },
        request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"),
    )
    with pytest.raises(ProviderError) as openai_code_exc:
        raise_for_status(openai_code_resp, provider="openai")
    assert openai_code_exc.value.kind == "auth"
    assert openai_code_exc.value.action_url is None
    assert PROMO_VERIFICATION_URL not in str(openai_code_exc.value)
    assert is_radient_promo_error(openai_code_exc.value) is False

    # Same OpenAI URL without explicit provider argument also stays isolated from Radient.
    with pytest.raises(ProviderError) as openai_url_exc:
        raise_for_status(openai_code_resp)
    assert openai_url_exc.value.kind == "auth"
    assert is_radient_promo_error(openai_url_exc.value) is False

    # 3. Even on Radient, an explicit non-promo code beats incidental promo prose in message.
    radient_conflict_resp = _http_response(
        403,
        {
            "error": {
                "code": "permission_denied",
                "message": "Access to resource promo_verification_required denied",
            }
        },
    )
    with pytest.raises(ProviderError) as radient_conflict_exc:
        raise_for_status(radient_conflict_resp, provider="radient")
    assert radient_conflict_exc.value.kind == "auth"
    assert radient_conflict_exc.value.auth_error is True
    assert classify_incident(str(radient_conflict_exc.value), provider="radient").category == "auth"

    # 4. HTTP 401 with incidental promo prose stays auth across BOTH ProviderError and incidents.
    err_401 = ProviderError(
        401,
        "Access to resource promo_verification_required denied",
        auth_error=True,
        provider="radient",
    )
    assert err_401.kind == "auth"
    assert classify_incident(str(err_401)).category == "auth"
    assert classify_incident(str(err_401), provider="radient").category == "auth"

    # 5. Statusless in-band chat stream promo_spend_limit_reached classifies as rate-limit!
    spend_sse = _compat_stream_error(
        {
            "error": {
                "code": "promo_spend_limit_reached",
                "message": "account policy",
            }
        },
        provider="radient",
    )
    assert spend_sse.status is None
    assert spend_sse.kind == "quota"
    assert spend_sse.error_code == "promo_spend_limit_reached"
    assert classify_incident(str(spend_sse)).category == "rate-limit"
    assert classify_incident(str(spend_sse), provider="radient").category == "rate-limit"

    # 6. Statusless in-band chat stream promo_verification_required classifies as billing!
    billing_sse = _compat_stream_error(
        {
            "error": {
                "code": "promo_verification_required",
                "message": "account policy",
            }
        },
        provider="radient",
    )
    assert billing_sse.status is None
    assert billing_sse.kind == "billing"
    assert classify_incident(str(billing_sse)).category == "billing"
    assert _child_failure_cause(str(billing_sse)) == "child-provider-error"


@pytest.mark.asyncio
async def test_loopback_messageless_promo_response_scrubs_rejected_non_https_action_url() -> None:
    """MAJOR-2: message-less promo response with rejected http:// URL never leaks URL into text."""
    bad_payloads = [
        (
            {
                "error": {"type": "promo_verification_required"},
                "action_url": "http://example.org/billing",
            },
            "http://example.org/billing",
        ),
        (
            {"type": "promo_verification_required", "action_url": "javascript:alert(1)"},
            "javascript:alert(1)",
        ),
        (
            {
                "error": {},
                "code": "promo_funded_account_required",
                "action_url": "http://example.org/pay",
            },
            "http://example.org/pay",
        ),
    ]
    for payload, rejected_url in bad_payloads:
        payload_bytes = json.dumps(payload).encode("utf-8")

        def respond(
            _path: str,
            _headers: dict[str, str],
            _req_body: bytes,
            body_bytes: bytes = payload_bytes,
        ):
            return (403, {"Content-Type": "application/json"}, body_bytes)

        with _loopback_server(respond) as (base_url, _records):
            req = ChatRequest(
                model=ModelSpec(provider="radient", model_id="auto", base_url=base_url),
                messages=[Message(role="user", content=[TextContent(text="hello")])],
            )
            async with httpx.AsyncClient() as http_client:
                client = OpenAICompatClient(base_url, http_client=http_client)
                with pytest.raises(ProviderError) as exc_info:
                    async for _ in client.stream(req, api_key="rad-key"):
                        pass

        err = exc_info.value
        rendered = str(err)
        assert err.kind == "billing"
        assert err.action_url is None
        assert rejected_url not in err.message
        assert rejected_url not in rendered
        assert rendered == f"{err.error_code} (HTTP 403)"
        assert is_rendered_billing_error(rendered) is True
        assert classify_incident(rendered).category == "billing"

    # Message-less promo response WITH a valid HTTPS action_url renders it cleanly once.
    valid_resp = _http_response(
        403,
        {
            "error": {"type": "promo_verification_required"},
            "action_url": PROMO_VERIFICATION_URL,
        },
    )
    with pytest.raises(ProviderError) as valid_exc:
        raise_for_status(valid_resp, provider="radient")
    rendered_valid = str(valid_exc.value)
    assert valid_exc.value.action_url == PROMO_VERIFICATION_URL
    assert rendered_valid == f"promo_verification_required (HTTP 403): {PROMO_VERIFICATION_URL}"
    assert rendered_valid.count(PROMO_VERIFICATION_URL) == 1


def test_no_untranslated_english_promo_labels_and_i18n_catalogues_clean() -> None:
    """MAJOR-3: no new unkeyed English product labels in failover.py; i18n catalogues consistent."""
    import local_operator.providers.failover as fo
    from scripts.i18n.check import check_catalogues

    assert "billing" not in fo._KIND_LABELS
    assert not hasattr(fo, "_PROMO_SPEND_LIMIT_LABEL")
    assert check_catalogues() == []

    # Billing notices render using the wire machine identifier, never unkeyed English prose.
    billing_err = ProviderError(
        403,
        PROMO_VERIFICATION_MESSAGE,
        provider="radient",
        error_code="promo_verification_required",
    )
    assert str(billing_err).startswith("promo_verification_required (HTTP 403):")
    assert not str(billing_err).lower().startswith("billing notice")

    # Spend-limit 429 reuses the pre-existing quota label.
    spend_err = ProviderError(
        429,
        PROMO_SPEND_MESSAGE,
        retryable=True,
        retry_after_ms=3_600_000,
        provider="radient",
        error_code="promo_spend_limit_reached",
    )
    assert str(spend_err).startswith(f"{fo._KIND_LABELS['quota']} (HTTP 429, retry in 1h):")
