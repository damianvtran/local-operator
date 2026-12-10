"""Muse Responses compatibility without changing other OpenAI-compatible hosts.

Meta's observed contract accepts auto-selected function tools, not Codex headers,
custom tools or tool_choice. Keep this boundary explicit rather than pretending a
static Muse key is a ChatGPT OAuth bearer. Protocol source: OpenCodex #3191 and
its current meta-muse adapter; independently implemented, not vendor-supported.

The WIRE dialect (tool aliasing, stateless body, prompt-cache key, error
diagnostics) is shared with the pay-as-you-go ``meta`` provider and lives in
``meta_responses``. What stays here is everything that makes this the
SUBSCRIPTION route: the ``LLM|`` key grammar, the per-request receipt gate and
the "no PAYG fallback" wording.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from local_operator.harness.types import StreamEndEvent
from local_operator.providers.failover import ProviderError

# Re-exported: tests and callers import these from here, and the subscription
# route's cache key must stay byte-identical to what it always sent.
from local_operator.providers.meta_responses import (  # noqa: F401
    _ACTIVE_OBSERVATION,
    MetaResponsesClient,
    muse_prompt_cache_key,
    tool_aliases,
)

ATTRIBUTION_REFUSAL = (
    "Muse Code subscription billing could not be verified for this response. "
    "Run /login meta-muse and try again. If this repeats, update lop or contact support. "
    "No PAYG fallback was selected."
)

if TYPE_CHECKING:
    from local_operator.providers.auth_store import OAuthAccess


class MetaMuseClient(MetaResponsesClient):
    """Narrow public-Responses dialect; no account bearer or PAYG fallback."""

    last_subscription_observation: dict[str, Any] | None = None

    def _new_observation(self) -> dict[str, Any]:
        self.last_subscription_observation = None
        return {**super()._new_observation(), "receipt": None}

    def _dialect_error(self, kind: str) -> str:
        if kind == "tool_choice_required":
            return "Muse Code supports automatic function-tool selection only."
        return "Muse Code does not support custom tools."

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
                # Refused while building headers, before any request: the 401 is
                # ours, not Meta's (``agent_end.provider_failure`` drops it).
                request_sent=False,
            )
        return {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "x-api-version": "1.0.0",
            "Authorization": f"Bearer {key}",
        }

    def _wrap_provider_error(self, original: ProviderError, state: dict[str, Any]) -> ProviderError:
        # Only our exact local attribution refusal survives as prose.
        if original.message == ATTRIBUTION_REFUSAL:
            message = ATTRIBUTION_REFUSAL
        elif original.kind == "request":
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
        return ProviderError(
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
        )

    def _connection_error(self, cause: BaseException | None = None) -> ProviderError:
        return ProviderError(
            None,
            "Unofficial Muse Code connection failed; no PAYG fallback was selected.",
            kind="transient",
            retryable=True,
            transport=True,
        )

    def _stream_error(self) -> ProviderError:
        return ProviderError(None, "Muse Code stream failed.")

    def _finish_end_event(self, event: StreamEndEvent, state: dict[str, Any]) -> StreamEndEvent:
        # The terminal Responses frame may PRECEDE the meter frame. The parent
        # yields End only after draining EOF/[DONE], so this gate cannot discard
        # a late valid receipt. Context-local state prevents an aside/concurrent
        # call from borrowing an old meter.
        receipt = state.get("receipt")
        if receipt is None:
            raise ProviderError(
                None, ATTRIBUTION_REFUSAL, kind="unknown", retryable=False, fail_closed=True
            )
        return event.model_copy(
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
