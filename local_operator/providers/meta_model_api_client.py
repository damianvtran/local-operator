"""The official pay-as-you-go Meta Model API (provider ``meta``).

Same Responses wire as the Muse Code subscription route -- the dialect is shared
in ``meta_responses`` -- but a DIFFERENT product with a different payer:

* Key grammar. Meta documents PAYG keys as ``LLM_<numeric id>_<secret>``
  (https://dev.meta.ai/docs/authentication, read 2026-12-09). Muse Code
  subscription keys are ``LLM|<id>|…`` and belong to ``meta-muse``. This client
  REFUSES the ``LLM|`` grammar before any request, mirroring ``meta-muse``'s
  refusal of everything that is not ``LLM|``: the two routes never spend each
  other's credential, in either direction, so a subscription denial can never
  turn into a PAYG bill and a PAYG key can never be passed off as plan usage.
  Any OTHER spelling is sent as-is -- Meta may issue a new key format, and the
  server's own 401 is a better verdict than a local guess.
* No receipt. PAYG responses carry no ``response.subscription_usage`` frame and
  are billed per token at list price (``model/registry.py``'s ``meta`` rows), so
  the end event passes through.
* Failover. Errors keep the base classification (429 -> ``quota`` with the
  server's ``Retry-After``; 5xx/timeouts -> retryable) and are NEVER marked
  fail-closed, so a fallback chain the USER configured (``meta`` ->
  ``deepseek``) descends normally. Nothing here, and nothing in the registry,
  names ``meta-muse`` as an implicit fallback; only an explicit user chain can.
* ZDR. The shared dialect sends the stateless body (``store: false``,
  encrypted reasoning replay, no ``previous_response_id``/``background``) that
  Meta's Zero Data Retention teams require, so the default works there.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import httpx

from local_operator.i18n.keys import providers_meta_model_api as messages
from local_operator.i18n.messages import render_resolved
from local_operator.providers.failover import ProviderError
from local_operator.providers.failure_evidence import (
    PRE_SEND_PHASES,
    transport_phase_of,
)
from local_operator.providers.meta_responses import MetaResponsesClient

if TYPE_CHECKING:
    from local_operator.harness.types import ChatRequest
    from local_operator.providers.auth_store import OAuthAccess

PROVIDER = "meta"

#: The Muse Code subscription key prefix (``meta_muse_client`` accepts ONLY
#: this). Spelled once so the login, the desktop key check and the wire agree.
SUBSCRIPTION_KEY_PREFIX = "LLM|"


def is_subscription_key(key: str | None) -> bool:
    """Whether ``key`` has the Muse Code subscription grammar (``LLM|…``)."""
    return bool(key) and str(key).strip().startswith(SUBSCRIPTION_KEY_PREFIX)


def subscription_key_reason() -> str:
    """The sentence refusing a subscription key on the PAYG route."""
    return render_resolved(messages.key_subscription_key())


def reject_subscription_key(key: str) -> str | None:
    """Login-time guard: the refusal for a subscription key, else ``None``."""
    return subscription_key_reason() if is_subscription_key(key) else None


def _transport_message(phase: str) -> str:
    """The sentence for a non-timeout transport failure, chosen by socket phase.

    "Couldn't connect" is only true when the socket provably never got as far as
    sending the request (dns/connect/tls, from the exception TYPE, see
    ``failure_evidence.transport_phase_of``). Anything later -- a read cut after
    HTTP 200, a failed write, a phase we cannot prove -- happened on a connection
    that existed, so it is the stream that failed. Before this, a response cut
    mid-stream (seen live on the naming side call) read "Couldn't connect".
    """
    if phase in PRE_SEND_PHASES:
        return render_resolved(messages.inference_connection_failed())
    return render_resolved(messages.inference_stream_failed())


class MetaModelApiClient(MetaResponsesClient):
    """Meta Model API, pay-as-you-go: the shared dialect plus a PAYG key gate."""

    def _headers(
        self, api_key: str | None, oauth_access: "OAuthAccess | None" = None
    ) -> dict[str, str]:
        # A PAYG key is never an OAuth grant; an access token reaching here would
        # be a mis-wired credential, so it is ignored rather than trusted.
        key = (api_key or "").strip()
        if not key:
            raise ProviderError(
                401,
                render_resolved(messages.key_missing()),
                kind="auth",
                retryable=False,
                provider=PROVIDER,
                # Local and pre-dispatch: nothing reached Meta.
                request_sent=False,
            )
        if is_subscription_key(key):
            # fail_closed: rotating to "another credential" or descending a
            # chain cannot fix a key of the wrong PRODUCT, and the request was
            # never sent. The user must pick the route that owns the key.
            raise ProviderError(
                401,
                subscription_key_reason(),
                kind="auth",
                retryable=False,
                fail_closed=True,
                request_sent=False,
                provider=PROVIDER,
            )
        return {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "Authorization": f"Bearer {key}",
        }

    def _build_responses_body(
        self, request: "ChatRequest", *, endpoint: str | None = None, scope: str | None = None
    ) -> dict[str, Any]:
        # Contributor-mode ids license the user's prompts and outputs for
        # training Meta models (https://dev.meta.ai/docs/pricing-rate-limits,
        # "Contributor mode"). The catalogue never offers them; this refuses a
        # hand-typed one too, before anything is sent -- consent to a training
        # licence is not something a model id should be able to give.
        if request.model.model_id.strip().casefold().endswith("-contributor"):
            raise ProviderError(
                400,
                render_resolved(messages.inference_contributor_refused()),
                kind="request",
                retryable=False,
                fail_closed=True,
                request_sent=False,
                provider=PROVIDER,
            )
        return super()._build_responses_body(request, endpoint=endpoint, scope=scope)

    def _dialect_error(self, kind: str) -> str:
        if kind == "tool_choice_required":
            return render_resolved(messages.inference_tool_choice_required())
        return render_resolved(messages.inference_custom_tools())

    def _wrap_provider_error(self, original: ProviderError, state: dict[str, Any]) -> ProviderError:
        """Our sentence, the original's classification, never the provider body.

        Meta's error bodies can echo submitted text (and some providers echo the
        key itself), so only a status and the allowlisted diagnostics recorded by
        ``_observe_responses_error`` survive. Our own local refusals (wrong key
        product, missing key, dialect limits) are already rendered copy and pass
        through unchanged.
        """
        status = original.status
        if original.message in self._local_refusals():
            message = original.message
        elif original.kind == "auth":
            message = render_resolved(messages.inference_auth_failed(status=str(status or 401)))
        elif original.transport and original.kind != "timeout":
            # A transport ProviderError; never "HTTP None". A timeout is not a
            # failed connection and keeps the generic line below.
            message = _transport_message(
                # ``transport_cause`` is stored as ``__cause__`` by ProviderError.
                original.transport_phase
                or transport_phase_of(original.__cause__)
            )
        elif status == 429 or original.kind == "quota":
            message = render_resolved(messages.inference_rate_limited())
        elif original.kind == "request":
            details = state.get("error_diagnostics") or {}
            if details.get("code") == "context_length_exceeded":
                message = render_resolved(messages.inference_context_too_long())
            elif details:
                note = "; ".join(f"{key}={value}" for key, value in details.items())
                message = render_resolved(messages.inference_request_rejected_details(details=note))
            else:
                message = render_resolved(messages.inference_request_rejected())
        elif status is not None:
            message = render_resolved(messages.inference_request_failed(status=str(status)))
        else:
            message = render_resolved(messages.inference_request_failed_unknown())
        return ProviderError(
            status,
            message,
            kind=original.kind,
            retryable=original.retryable,
            retry_after_ms=original.retry_after_ms,
            request_sent=original.request_sent,
            auth_error=original.auth_error,
            transport=original.transport,
            transport_cause=original.__cause__ if original.transport else None,
            # Preserved, never forced: only the wrong-key-product refusal above
            # is fail-closed. A 429 or an outage must reach the user's own
            # configured fallback chain.
            fail_closed=original.fail_closed,
            provider=PROVIDER,
        )

    def _local_refusals(self) -> frozenset[str]:
        return frozenset(
            {
                subscription_key_reason(),
                render_resolved(messages.key_missing()),
                render_resolved(messages.inference_tool_choice_required()),
                render_resolved(messages.inference_custom_tools()),
                render_resolved(messages.inference_stream_failed()),
                render_resolved(messages.inference_contributor_refused()),
            }
        )

    def _connection_error(self, cause: BaseException | None = None) -> ProviderError:
        timed_out = isinstance(cause, httpx.TimeoutException)
        return ProviderError(
            None,
            (
                render_resolved(messages.inference_request_failed_unknown())
                if timed_out
                else _transport_message(transport_phase_of(cause))
            ),
            kind="timeout" if timed_out else "transient",
            retryable=True,
            transport=True,
            transport_cause=cause,
            provider=PROVIDER,
        )

    def _stream_error(self) -> ProviderError:
        return ProviderError(
            None, render_resolved(messages.inference_stream_failed()), provider=PROVIDER
        )
