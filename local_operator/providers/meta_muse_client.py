"""Muse Responses compatibility without changing other OpenAI-compatible hosts.

Meta's observed contract accepts auto-selected function tools, not Codex headers,
custom tools or tool_choice. Keep this boundary explicit rather than pretending a
static Muse key is a ChatGPT OAuth bearer. Protocol source: OpenCodex #3191 and
its current meta-muse adapter; independently implemented, not vendor-supported.
"""

from __future__ import annotations

import copy
import hashlib
import re
import uuid
from collections.abc import AsyncIterator
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

import httpx

from local_operator.harness.types import (
    ChatRequest,
    StreamEndEvent,
    StreamEvent,
    StreamToolCallDelta,
)
from local_operator.providers.clients import OpenAICompatClient
from local_operator.providers.failover import ProviderError

ATTRIBUTION_REFUSAL = (
    "Muse Code subscription billing could not be verified for this response. "
    "Run /login meta-muse and try again. If this repeats, update lop or contact support. "
    "No PAYG fallback was selected."
)
_ACTIVE_OBSERVATION: ContextVar[dict[str, Any] | None] = ContextVar(
    "meta_muse_observation", default=None
)

if TYPE_CHECKING:
    from local_operator.providers.auth_store import OAuthAccess


def tool_aliases(request: ChatRequest) -> dict[str, str]:
    """Give invalid names deterministic, collision-free Meta-compatible spellings."""
    originals = {tool.name for tool in request.tools}
    # Reserve original valid names first: a-b must not shadow a_b, regardless
    # of tool registration order or the contents of a prior replay transcript.
    occupied = {name for name in originals if re.fullmatch(r"[A-Za-z0-9_]{1,64}", name)}
    mapping: dict[str, str] = {}
    for name in sorted(originals):
        alias = re.sub(r"[^A-Za-z0-9_]", "_", name)[:64] or "tool"
        if alias != name:
            stem = alias
            digest = hashlib.sha256(name.encode()).hexdigest()[:12]
            attempt = 0
            # A hash candidate can itself be a reserved ORIGINAL name. Check
            # every final spelling; numeric retries guarantee progress without
            # assuming distinct digests and stay stable across replay/order.
            while alias in occupied:
                suffix = "_" + digest + (f"_{attempt}" if attempt else "")
                alias = stem[: 64 - len(suffix)] + suffix
                attempt += 1
        occupied.add(alias)
        mapping[name] = alias
    return mapping


def muse_prompt_cache_key(lineage: str | None) -> str | None:
    """Meta's ``prompt_cache_key`` for one cache lineage, or ``None`` without one.

    WHY the key is sent at all: Meta's prompt cache is keyed. Measured live on
    api.meta.ai/v1 (2026-12-09, muse-ember-1.1, identical 4.2K-token prefix):
    with no key ``cached_tokens`` was 0 on 5/5 repeats; with a stable key it was
    4084/4198 from the second request on, and 94-99% of each turn of a growing
    multi-turn ``input`` was cached. The key also selects the backend -- the
    same prefix under a different key is cold -- so it must be ONE value per
    lineage (session, or a fork's parent), never per request. Meta's own Muse
    Code client sends ``prompt_cache_key`` the same way (one per session), so
    this is the subscription route's own contract, not a PAYG-only field.

    WHY a digest rather than the lineage itself: the lineage is the transcript
    directory name (``configure``'s ``_cache_lineage_id``), a local session
    label we never send to a third party verbatim -- the same rule
    ``_codex_affinity_headers`` follows. A UUIDv5 under a fixed namespace is
    opaque, fits Meta's ``[A-Za-z0-9._:-]{1,64}`` key grammar, and is stable
    across retries, resumes, model switches and fresh client instances, which
    is exactly the stability the backend affinity needs.
    """
    if not lineage or not lineage.strip():
        return None
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"local-operator:meta-muse-cache:{lineage}"))


def _rename_items(value: Any, mapping: dict[str, str]) -> None:
    """Only function-call names change; never mutate opaque encrypted reasoning."""
    if isinstance(value, dict):
        if value.get("type") == "function_call" and isinstance(value.get("name"), str):
            value["name"] = mapping.get(value["name"], value["name"])
        for child in value.values():
            _rename_items(child, mapping)
    elif isinstance(value, list):
        for child in value:
            _rename_items(child, mapping)


class MetaMuseClient(OpenAICompatClient):
    """Narrow public-Responses dialect; no account bearer or PAYG fallback."""

    # Muse's shipped stability contract (tests/unit/providers/test_muse_prefix_stability.py)
    # requires every request body to extend the previous one byte for byte, so a
    # trailing inline-UI hint would break it on the very next request. See the
    # attribute on the base class for the trade-off; the hint rides the head of
    # ``input`` instead, where it is identical on every request.
    inline_ui_hint_rides_head = True

    last_subscription_observation: dict[str, Any] | None = None
    last_request_id: str | None = None

    def _observe_responses_headers(self, headers: httpx.Headers) -> None:
        request_id = headers.get("x-request-id") or headers.get("request-id")
        self.last_request_id = (
            request_id if request_id and re.fullmatch(r"[A-Za-z0-9_-]{1,128}", request_id) else None
        )
        state = _ACTIVE_OBSERVATION.get()
        if state is not None:
            state["request_id"] = self.last_request_id

    def _observe_responses_error(self, response: httpx.Response) -> None:
        """Retain schema identifiers, not the possibly credential-reflecting body.

        A grammar alone would admit arbitrary secrets as error codes/field names.
        Keep a finite protocol vocabulary and a small decode budget; unknown values
        deliberately disappear rather than becoming durable incident evidence.
        """
        if len(response.content) > 16_384:
            return
        try:
            payload = response.json()
        except (ValueError, RecursionError):
            return
        error = payload.get("error") if isinstance(payload, dict) else None
        if not isinstance(error, dict):
            return
        safe: dict[str, str] = {}
        for key, allowed in {
            "type": {
                "invalid_request_error",
                "authentication_error",
                "permission_error",
                "rate_limit_error",
                "server_error",
            },
            "code": {
                "invalid_value",
                "invalid_parameter",
                "unknown_parameter",
                "missing_required_parameter",
                "context_length_exceeded",
                "unsupported_parameter",
                "unsupported_value",
                "invalid_request",
                "invalid_api_key",
                "model_not_found",
            },
        }.items():
            value = error.get(key)
            if isinstance(value, str) and value in allowed:
                safe[key] = value
        param = error.get("param")
        # Only known Responses schema paths qualify, including bounded array
        # offsets. Opaque IDs, tool names, payload values and prose never qualify.
        fields = {
            "model",
            "input",
            "instructions",
            "tools",
            "tool_choice",
            "reasoning",
            "effort",
            "include",
            "store",
            "stream",
            "max_output_tokens",
            "temperature",
            "top_p",
            "type",
            "content",
            "role",
            "name",
            "parameters",
            "strict",
            "call_id",
            "arguments",
            "output",
            "id",
            "encrypted_content",
            "summary",
            "text",
            "image_url",
            "image",
            "format",
            "properties",
            "required",
            "additionalProperties",
            "description",
            "items",
            "function",
        }
        if isinstance(param, str) and len(param) <= 160:
            parts = re.fullmatch(
                r"[A-Za-z_]+(?:\[[0-9]{1,4}\])?(?:\.[A-Za-z_]+(?:\[[0-9]{1,4}\])?)*", param
            )
            if parts and all(part in fields for part in re.findall(r"[A-Za-z_]+", param)):
                safe["param"] = param
        state = _ACTIVE_OBSERVATION.get()
        if state is not None:
            state["error_diagnostics"] = safe

    def _observe_responses_event(self, payload: dict[str, Any]) -> None:
        from local_operator.providers.meta_muse_usage import subscription_observation

        value = (
            payload.get("subscription")
            if payload.get("type") == "response.subscription_usage"
            else None
        )
        # The normalized fixture form remains useful for compatible gateways,
        # but the actual Meta frame is the named event above, not response.*.usage.
        if value is None:
            response = payload.get("response")
            nested = response if isinstance(response, dict) else {}
            value = payload.get("subscription_usage") or nested.get("subscription_usage")
        receipt = subscription_observation(value)
        if receipt is not None:
            self.last_subscription_observation = receipt
            state = _ACTIVE_OBSERVATION.get()
            if state is not None:
                state["receipt"] = receipt

    def _headers(
        self, api_key: str | None, oauth_access: "OAuthAccess | None" = None
    ) -> dict[str, str]:
        key = oauth_access.access_token if oauth_access is not None else api_key
        if not key or not key.startswith("LLM|"):
            raise ProviderError(
                401,
                "Muse Code subscription key unavailable; run /login meta-muse.",
                kind="auth",
                retryable=False,
                fail_closed=True,
            )
        return {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "x-api-version": "1.0.0",
            "Authorization": f"Bearer {key}",
        }

    def _codex_responses_mode(self, oauth_access: "OAuthAccess | None") -> bool:
        return False

    def _build_responses_body(
        self, request: ChatRequest, *, endpoint: str | None = None, scope: str | None = None
    ) -> dict[str, Any]:
        if request.tools and request.tool_choice == "required":
            raise ProviderError(
                400, "Muse Code supports automatic function-tool selection only.", retryable=False
            )
        body = super()._build_responses_body(request, endpoint=endpoint, scope=scope)
        body.pop("tool_choice", None)
        # Retention stays stripped: Muse Code never sends it, so its effect on
        # the subscription route is unverified (PAYG accepts "24h"; that is not
        # evidence about this endpoint's subscription contract).
        body.pop("prompt_cache_retention", None)
        # Set (or replace) the key OUTSIDE the base builder's
        # ``supports_prompt_cache`` gate: Meta caches every Muse model once a key
        # is present, and a discovered row with no cache-read price must not
        # silently fall back to the measured 0% hit rate. See
        # ``muse_prompt_cache_key`` for the evidence and the digest.
        body.pop("prompt_cache_key", None)
        cache_key = muse_prompt_cache_key(request.prompt_cache_key)
        if cache_key is not None:
            body["prompt_cache_key"] = cache_key
        body["store"] = False
        body["include"] = ["reasoning.encrypted_content"]
        if request.tool_choice == "none":
            # Omitting tools is the only verified way to enforce a no-tools
            # aside. Sending tool_choice:none is rejected by this endpoint.
            body.pop("tools", None)
        aliases = tool_aliases(request)
        for tool in body.get("tools", []):
            if tool.get("type") != "function":
                raise ProviderError(
                    400, "Muse Code does not support custom tools.", retryable=False
                )
            tool["name"] = aliases.get(tool["name"], tool["name"])
        _rename_items(body.get("input"), aliases)
        return body

    async def stream(
        self,
        request: ChatRequest,
        api_key: str | None,
        oauth_access: "OAuthAccess | None" = None,
    ) -> AsyncIterator[StreamEvent]:
        token = _ACTIVE_OBSERVATION.set({"receipt": None, "request_id": None})
        try:
            async for event in self._stream_muse(request, api_key, oauth_access):
                yield event
        except ProviderError as original:
            # Classify upstream before dropping possibly reflected token text.
            # Only our exact local attribution refusal survives as prose.
            if original.message == ATTRIBUTION_REFUSAL:
                message = ATTRIBUTION_REFUSAL
            elif original.kind == "request":
                state = _ACTIVE_OBSERVATION.get() or {}
                details = state.get("error_diagnostics") or {}
                diagnostic_note = "; ".join(f"{key}={value}" for key, value in details.items())
                # A receipt-shaped header can still reflect private submitted
                # input. Syntax is not origin evidence, so never publish it in
                # the durable error message. Successful attribution is unchanged.
                context_advice = (
                    " Shorten the conversation context or start a new conversation."
                    if details.get("code") == "context_length_exceeded"
                    else ""
                )
                message = (
                    "Muse rejected this request. Don't Continue unchanged; use /model "
                    "to choose another configured model, or change the request."
                    f"{context_advice} No automatic PAYG switch was attempted."
                )
                # The shared error frame already names kind/status. Put recovery
                # first so narrow terminals do not bury the action under details.
                if diagnostic_note:
                    message += f" Details: {diagnostic_note}."
            else:
                message = (
                    f"Unofficial Muse Code request failed "
                    f"(HTTP {original.status or 'unavailable'}). "
                    "Check your subscription or sign in again; no PAYG fallback was selected."
                )
            raise ProviderError(
                original.status,
                message,
                kind=original.kind,
                retryable=original.retryable,
                retry_after_ms=original.retry_after_ms,
                request_sent=original.request_sent,
                auth_error=original.auth_error,
                transport=original.transport,
                transport_cause=original.__cause__ if original.transport else None,
                # PRESERVE the raiser's own flag; never force it here. Forcing
                # ``fail_closed`` on every wrapped error is what stopped a
                # recoverable quota 429 from reaching the user's CONFIGURED
                # fallback chains: the failover engine raises immediately on a
                # fail-closed error, so the cascade never ran (evidence session
                # 5ebdcd0d1ec8). A quota block is the primary being unable to
                # serve, not a silent billable fallback -- descending to a
                # target the user configured is their explicit choice. Only the
                # billing-attribution refusal and the missing-meter refusal
                # arrive here with the flag set.
                fail_closed=original.fail_closed,
            ) from None
        except httpx.HTTPError:
            raise ProviderError(
                None,
                "Unofficial Muse Code connection failed; no PAYG fallback was selected.",
                kind="transient",
                retryable=True,
                transport=True,
            ) from None
        finally:
            _ACTIVE_OBSERVATION.reset(token)

    async def _stream_muse(
        self,
        request: ChatRequest,
        api_key: str | None,
        oauth_access: "OAuthAccess | None" = None,
    ) -> AsyncIterator[StreamEvent]:
        self.last_subscription_observation = None
        self.last_request_id = None
        reverse = {alias: name for name, alias in tool_aliases(request).items()}
        async for event in super().stream(request, api_key, oauth_access):
            if isinstance(event, StreamEndEvent) and event.error is not None:
                if event.stop_reason == "refusal":
                    # A refusal is the provider's ANSWER, not provider weather:
                    # pass it through so the loop renders it and the failover
                    # engine can never re-ask refused content on another route.
                    # Every other dialect yields refusal ends rather than
                    # raising them; Muse converts them for no benefit.
                    pass
                else:
                    # Error bodies can echo a submitted key. Preserve the status
                    # classification, never the provider body. Deliberately NOT
                    # fail-closed: an unknown mid-stream provider fault is
                    # exactly what a configured fallback is for, and the engine
                    # still refuses to replay once any content was forwarded.
                    raise ProviderError(None, "Muse Code stream failed.")
            if isinstance(event, StreamToolCallDelta) and event.name:
                event = event.model_copy(update={"name": reverse.get(event.name, event.name)})
            elif isinstance(event, StreamEndEvent) and event.provider_payload:
                payload = copy.deepcopy(event.provider_payload)
                _rename_items(payload, reverse)
                event = event.model_copy(update={"provider_payload": payload})
            if isinstance(event, StreamEndEvent):
                # The terminal Responses frame may PRECEDE the meter frame.
                # The parent yields End only after draining EOF/[DONE], so this
                # gate cannot discard a late valid receipt. Context-local state
                # prevents an aside/concurrent call from borrowing an old meter.
                state = _ACTIVE_OBSERVATION.get() or {}
                receipt = state.get("receipt")
                if receipt is None:
                    raise ProviderError(
                        None, ATTRIBUTION_REFUSAL, kind="unknown", retryable=False, fail_closed=True
                    )
                event = event.model_copy(
                    update={
                        "provider_payload": {
                            **(event.provider_payload or {}),
                            "meta_muse": {
                                "subscription_usage": receipt,
                                "request_id": state.get("request_id"),
                            },
                        }
                    }
                )
            yield event
