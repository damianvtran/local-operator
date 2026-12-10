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
    )
