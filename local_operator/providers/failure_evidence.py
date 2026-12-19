"""Typed evidence about the LAST failed provider request of a turn.

WHY this exists: a supervisor that drives ``lop exec`` as a subprocess
(Minerva's agent-runtime-svc, docs/lop-harness-design.md §8.2-8.3 there) decides
whether it may hand a failed turn to a DIFFERENT provider. That is only safe
when the failed request provably never started work -- a typed 429/503 refusal,
or a socket that never wrote the request -- and the decision must never be made
by parsing English (the rendered error, stderr, a provider's prose). So the
harness publishes what it KNOWS, as typed fields, on the final ``agent_end``
frame (``AgentEndEvent.provider_failure``), and leaves out what it does not.

Every field is written from typed state set where the fact was observed:

* ``status``/``kind``/``retry_after_ms``/``failover_from`` -- the
  :class:`~local_operator.providers.failover.ProviderError` itself;
* ``wire_error_type``/``wire_error_code`` -- the provider's own ``error.type`` /
  ``error.code`` strings, set by ``clients.raise_for_status`` from the parsed
  body and filtered HERE through a finite allowlist, so an unexpected value
  (which could be anything a body echoes) is dropped rather than published;
* ``transport_phase``/``request_sent`` -- the transport exception's TYPE and
  cause chain (:func:`transport_phase_of`), never its message;
* ``accepted`` -- the failover walk, which is the one frame that counts the
  events a request's stream produced before it failed (``stamp_attempt``).

Absent means "not proven", never "false".
"""

from __future__ import annotations

import socket
import ssl
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from local_operator.harness.types import ProviderFailure

#: Socket phases that end before any byte of the request can reach the
#: provider. A failure in one of these PROVES the request was never sent.
PRE_SEND_PHASES: frozenset[str] = frozenset({"dns", "connect", "tls"})

#: Phases in which no response can have streamed yet: the pre-send phases plus
#: a failed write (part of the request may have left, but the provider cannot
#: have answered a request it never finished receiving).
PRE_RESPONSE_PHASES: frozenset[str] = PRE_SEND_PHASES | {"write"}

#: Provider ``error.type`` values that may be published. The OpenAI-compatible
#: envelope vocabulary (OpenAI, OpenRouter, DeepSeek, Meta Model API -- Meta's
#: error-handling guide, read 2026-12-09) plus Anthropic's. Closed on purpose:
#: a body can echo request text or a key into any string field.
ERROR_TYPES: frozenset[str] = frozenset(
    {
        "invalid_request_error",
        "authentication_error",
        "permission_error",
        "not_found_error",
        "rate_limit_error",
        "server_error",
        "api_error",
        "overloaded_error",
        "insufficient_quota",
        "request_too_large",
    }
)

#: Provider ``error.code`` values that may be published (same sources and the
#: same reason for being closed). Meta's documented codes are the superset the
#: Meta client already allowlists in ``meta_responses._observe_responses_error``.
ERROR_CODES: frozenset[str] = frozenset(
    {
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
        "rate_limit_exceeded",
        "insufficient_quota",
        "server_shutting_down",
        "service_overloaded",
        "backend_unavailable",
        "payload_too_large",
        "gateway_timeout",
        "server_error",
    }
)


def _chain(exc: BaseException | None) -> list[BaseException]:
    """``exc`` and its causes/contexts, bounded and cycle-safe."""
    seen: list[BaseException] = []
    while exc is not None and len(seen) < 16 and all(exc is not other for other in seen):
        seen.append(exc)
        exc = exc.__cause__ or exc.__context__
    return seen


def transport_phase_of(exc: BaseException | None) -> str:
    """Which socket phase ``exc`` failed in: dns|connect|tls|write|read, or ``""``.

    Read from exception TYPES only (httpx's transport hierarchy and the OS
    errors httpcore/anyio chain under it), never from a message. A
    ``ConnectError`` is refined by its cause chain because httpx raises it for
    all three pre-send failures: a ``socket.gaierror`` underneath is a DNS
    failure, an ``ssl.SSLError`` a TLS handshake failure, anything else a
    refused/unreachable connect. A pool timeout never acquired a connection, so
    it is a connect-phase failure too. Unknown -> ``""`` (not proven).
    """
    import httpx

    chain = _chain(exc)
    if not chain:
        return ""
    head = chain[0]
    if isinstance(head, (httpx.WriteError, httpx.WriteTimeout)):
        return "write"
    if isinstance(head, (httpx.ReadError, httpx.ReadTimeout, httpx.RemoteProtocolError)):
        return "read"
    if isinstance(head, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)) or (
        isinstance(head, httpx.ProxyError)
    ):
        if any(isinstance(link, socket.gaierror) for link in chain):
            return "dns"
        if any(isinstance(link, ssl.SSLError) for link in chain):
            return "tls"
        return "connect"
    # Not wrapped by httpx at all (a transport that raises the OS error).
    if isinstance(head, socket.gaierror):
        return "dns"
    if isinstance(head, ssl.SSLError):
        return "tls"
    if isinstance(head, ConnectionRefusedError):
        return "connect"
    return ""


def stamp_transport(error: Any, cause: BaseException | None) -> Any:
    """Record ``cause``'s socket phase on ``error``; a pre-send phase proves no send."""
    phase = transport_phase_of(cause)
    error.transport_phase = phase
    if phase in PRE_SEND_PHASES:
        error.request_sent = False
    return error


def carry_failure_evidence(source: Any, target: Any) -> Any:
    """Copy the typed evidence fields from ``source`` onto a re-worded ``target``.

    For clients that replace a provider error with their own sentence (the Meta
    clients never surface a provider body): the wording changes, the evidence
    must not.
    """
    for name in ("wire_error_type", "wire_error_code", "response_status_error", "transport_phase"):
        value = getattr(source, name, None)
        if value:
            setattr(target, name, value)
    return target


def stamp_attempt(error: Any, *, events_seen: bool) -> Any:
    """Mark ``error`` as the failure of ONE dispatched provider request.

    Called by the failover walk for every attempt that reached a client stream.
    ``accepted`` is proven True by any event that stream produced, and proven
    False only when nothing can have streamed: the HTTP status line itself was
    the error, or the socket failed before a response could start. Anything
    else (an in-band error frame on a 200 stream that the client raised before
    yielding, a read that died waiting for headers) stays unproven.
    """
    error.attempt_observed = True
    if getattr(error, "accepted", None) is not None:
        return error
    if events_seen:
        error.accepted = True
    elif getattr(error, "request_sent", True) is False:
        # A request that never left (a local refusal before dispatch, a
        # pre-send socket failure) cannot have been answered.
        error.accepted = False
    elif getattr(error, "response_status_error", False):
        error.accepted = False
    elif getattr(error, "transport", False) and error.transport_phase in PRE_RESPONSE_PHASES:
        error.accepted = False
    return error


def _allowed(value: Any, allowed: frozenset[str]) -> str:
    return value if isinstance(value, str) and value in allowed else ""


def provider_failure_record(error: Any) -> "ProviderFailure | None":
    """The typed ``agent_end.provider_failure`` record for ``error``, or ``None``.

    Prefers the LAST dispatched request (``error.last_attempt``, stamped by
    ``stream_with_failover``) over the error the walk chose to REPORT, which is
    ranked by diagnostic value and need not be the last one. ``None`` for
    anything that is not a provider failure with an attributed provider/model.
    """
    from local_operator.harness.types import ProviderFailure
    from local_operator.providers.failover import ProviderError

    if not isinstance(error, ProviderError):
        return None
    source = getattr(error, "last_attempt", None) or error
    if not source.provider or not source.model:
        return None
    observed = bool(getattr(source, "attempt_observed", False))
    request_sent = source.request_sent if observed or source.request_sent is False else None
    failover_state = (
        getattr(error, "failover_state", None) or getattr(source, "failover_state", None) or ""
    )
    return ProviderFailure(
        provider=source.provider,
        model_id=source.model,
        # A status the harness invented for a request it never sent (a local
        # "no key" refusal) is not an HTTP status anyone received.
        status=source.status if source.status is not None and request_sent is not False else None,
        kind=source.kind,
        error_type=_allowed(getattr(source, "wire_error_type", None), ERROR_TYPES),
        error_code=_allowed(getattr(source, "wire_error_code", None), ERROR_CODES),
        request_sent=request_sent,
        accepted=getattr(source, "accepted", None) if observed else None,
        transport_phase=getattr(source, "transport_phase", "") or "",
        retry_after_ms=source.retry_after_ms,
        failover_from=source.failover_from or "",
        failover_state=failover_state if isinstance(failover_state, str) else "",
    )


#: Provider/incident kinds where switching to another model is an actionable
#: remedy. Shared by session incident journaling, TUI recovery hints, and
#: Mobile Relay projection so all surfaces agree on when to offer Switch Model.
SWITCHABLE_FAILURE_KINDS: frozenset[str] = frozenset(
    {
        "quota",
        "rate-limit",
        "billing",
        "auth",
        "transient",
        "timeout",
        "provider",
        "network",
    }
)

#: Failure kinds that are about the request bytes, user cancel, context size,
#: or an MCP server — switching models is NOT the right remedy.
NON_SWITCHABLE_FAILURE_KINDS: frozenset[str] = frozenset(
    {
        "request",
        "aborted",
        "context-length",
        "content-filter",
        "reasoning-echo",
        "mcp",
    }
)

#: Failover exhaustion states that make even an ``unknown`` provider-attributed
#: failure actionable via switching models.
FAILOVER_STATES_ALLOWING_UNKNOWN_SWITCH: frozenset[str] = frozenset(
    {
        "none_configured",
        "disabled",
        "exhausted",
    }
)


def _strip_provenance_prefix(text: str) -> str:
    from local_operator.providers.failover import _PROVENANCE_PREFIX_RE

    return _PROVENANCE_PREFIX_RE.sub("", text.strip(), count=1).strip()


def is_excluded_switch_error_text(raw: str) -> bool:
    """True when ``raw`` names a non-switchable failure class.

    Excludes user aborts, invalid requests, context-length/413 overflows,
    content-filter/input refusals, DeepSeek reasoning-echo refusals, and MCP
    authentication errors so none of those ever gain a Switch Model CTA.
    """
    if not raw or not raw.strip():
        return False
    head = _strip_provenance_prefix(raw)
    lowered = head.lower()
    if (
        lowered == "aborted"
        or lowered.startswith("aborted:")
        or lowered.startswith("aborted (")
        or lowered == "interrupted"
        or lowered.startswith("invalid request")
        or lowered.startswith("mcp server ")
        or "mcp server '" in lowered
        or 'mcp server "' in lowered
    ):
        return True
    try:
        from local_operator.incidents import classify_incident

        incident = classify_incident(raw)
        if incident.category in ("context-length", "reasoning-echo", "mcp"):
            return True
    except Exception:  # noqa: BLE001 — classification must never break rendering
        pass
    try:
        from local_operator.providers.failover import (
            is_context_overflow,
            is_input_refusal,
            is_request_too_large,
            names_content_verdict,
        )

        if (
            is_context_overflow(raw)
            or is_request_too_large(raw)
            or is_input_refusal(raw)
            or names_content_verdict(raw)
        ):
            return True
    except Exception:  # noqa: BLE001
        pass
    try:
        from local_operator.mcp.manager import mcp_auth_recovery_hint

        if mcp_auth_recovery_hint(raw):
            return True
    except Exception:  # noqa: BLE001
        pass
    return False


def switch_model_suggested_for_failure(
    *,
    kind: str,
    failover_state: str = "",
    provider: str = "",
    raw: str = "",
) -> bool:
    """Whether structured failure metadata warrants a Switch Model CTA."""
    norm_kind = (kind or "").strip().lower()
    norm_state = (failover_state or "").strip().lower()
    norm_provider = (provider or "").strip()
    if norm_kind in NON_SWITCHABLE_FAILURE_KINDS:
        return False
    if raw and is_excluded_switch_error_text(raw):
        return False
    if norm_kind in SWITCHABLE_FAILURE_KINDS:
        return True
    if (
        norm_kind == "unknown"
        and norm_provider
        and norm_state in FAILOVER_STATES_ALLOWING_UNKNOWN_SWITCH
    ):
        return True
    return False


def incident_provider_failure_payload(
    provider_failure: Any,
    *,
    raw: str = "",
) -> dict[str, Any] | None:
    """Build the additive ``details["provider_failure"]`` record for ``session_incident``."""
    if provider_failure is None:
        return None
    if isinstance(provider_failure, Mapping):
        provider = str(provider_failure.get("provider") or "").strip()
        model_id = str(provider_failure.get("model_id") or "").strip()
        kind = str(provider_failure.get("kind") or "unknown").strip().lower() or "unknown"
        failover_state = str(provider_failure.get("failover_state") or "").strip()
        raw_status = provider_failure.get("status")
    else:
        provider = str(getattr(provider_failure, "provider", "") or "").strip()
        model_id = str(getattr(provider_failure, "model_id", "") or "").strip()
        kind = str(getattr(provider_failure, "kind", "unknown") or "unknown").strip().lower()
        failover_state = str(getattr(provider_failure, "failover_state", "") or "").strip()
        raw_status = getattr(provider_failure, "status", None)
    if not provider and not model_id and not kind:
        return None
    payload: dict[str, Any] = {
        "version": 1,
        "provider": provider,
        "model_id": model_id,
        "kind": kind,
        "failover_state": failover_state,
        "switch_model_suggested": switch_model_suggested_for_failure(
            kind=kind,
            failover_state=failover_state,
            provider=provider,
            raw=raw,
        ),
    }
    if (
        isinstance(raw_status, int)
        and not isinstance(raw_status, bool)
        and 100 <= raw_status <= 599
    ):
        payload["status"] = raw_status
    return payload


def classify_switch_model_error(
    rendered_error: str,
    *,
    provider_failure: Any | None = None,
    cut_off: bool = False,
    aborted: bool = False,
    allow_incident_fallback: bool = False,
) -> tuple[bool, str, str]:
    """Decide ``(switch_model, kind, provider)`` for a turn error or incident.

    Prefers typed ``provider_failure`` metadata when present; falls back to
    strict rendered-error prefix matching for pre-metadata events/rows so
    non-provider errors never gain a Switch Model CTA. When
    ``allow_incident_fallback`` is True (for legacy durable ``session_incident``
    rows that carry no structured ``provider_failure``), also consults
    ``incidents.classify_incident`` for switchable categories.
    """
    if cut_off or aborted:
        return False, "", ""
    if provider_failure is not None:
        if isinstance(provider_failure, Mapping):
            pf_provider = str(provider_failure.get("provider") or "").strip()
            pf_kind = str(provider_failure.get("kind") or "").strip().lower()
            pf_state = str(provider_failure.get("failover_state") or "").strip()
            if "switch_model_suggested" in provider_failure:
                suggested = bool(provider_failure.get("switch_model_suggested"))
                if suggested and rendered_error and is_excluded_switch_error_text(rendered_error):
                    return False, pf_kind, pf_provider
                return suggested, pf_kind, pf_provider
        else:
            pf_provider = str(getattr(provider_failure, "provider", "") or "").strip()
            pf_kind = str(getattr(provider_failure, "kind", "") or "").strip().lower()
            pf_state = str(getattr(provider_failure, "failover_state", "") or "").strip()
        suggested = switch_model_suggested_for_failure(
            kind=pf_kind,
            failover_state=pf_state,
            provider=pf_provider,
            raw=rendered_error,
        )
        return suggested, pf_kind, pf_provider

    text = (rendered_error or "").strip()
    if not text or is_excluded_switch_error_text(text):
        return False, "", ""

    head = _strip_provenance_prefix(text)
    lowered = head.lower()
    if lowered.startswith("rate limit or quota exceeded"):
        return True, "quota", ""
    if lowered.startswith("out of credits"):
        return True, "billing", ""
    if lowered.startswith("authentication failed"):
        return True, "auth", ""
    if lowered.startswith("provider timeout"):
        return True, "timeout", ""
    if lowered.startswith("transient provider error"):
        return True, "transient", ""
    if lowered.startswith("provider error (http "):
        return True, "provider", ""
    if lowered.startswith("failover exhausted for '"):
        return True, "provider", ""
    if lowered.startswith("no api key configured for provider '"):
        return True, "auth", ""
    if lowered.startswith("pin ") and " failed;" in lowered:
        return True, "provider", ""

    try:
        from local_operator.providers.failover import (
            is_radient_promo_error,
            is_rendered_billing_error,
        )

        if is_rendered_billing_error(text):
            return True, "billing", "radient"
        if is_radient_promo_error(text):
            return True, "quota", "radient"
    except Exception:  # noqa: BLE001
        pass

    if allow_incident_fallback:
        try:
            from local_operator.incidents import classify_incident

            incident = classify_incident(text)
            if incident.category in SWITCHABLE_FAILURE_KINDS:
                return True, incident.category, ""
        except Exception:  # noqa: BLE001
            pass

    return False, "", ""
