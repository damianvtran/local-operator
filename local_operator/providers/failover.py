"""Credential rotation, model fallback chains, and failover streaming.

Three independent tiers from the provider-rotation design (§5):

- **Tier 1** — a/b/c credential rotation inside one provider
  (:func:`resolve_next_key`): initial resolve / force-refresh same account /
  rotate to a sibling. 403 and usage-limit errors skip the refresh step
  (a valid-but-denied token cannot be fixed by refreshing). Attempted keys
  are tracked in a set and capped at 64 so sibling pools cannot loop.
- **Tier 2** — model fallback chains (:func:`resolve_chain` /
  :func:`expand_fallback_candidates`), configured in config.yml
  ``values.retry.fallbackChains``.
- **High level** — :func:`stream_with_failover` composes both: rotate the
  credential, then walk the chain, backing off between attempts.
"""

from __future__ import annotations

import asyncio
import dataclasses
import errno
import inspect
import json
import logging
import random
import re
import ssl
import time
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Collection,
    Iterator,
    Mapping,
    Sequence,
)
from contextvars import ContextVar
from http import HTTPStatus
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol, cast, runtime_checkable

import httpx

from local_operator.harness.types import (
    AbortSignal,
    ChatRequest,
    ImageContent,
    ModelSpec,
    OneTurnSecretScopeError,
    RenderedStreamError,
    StreamAttemptReceipt,
    StreamEndEvent,
    StreamEvent,
    StreamModelEvent,
    StreamReasoningDelta,
    StreamStartEvent,
    StreamUsageEvent,
    TextContent,
    Usage,
    one_turn_public_text,
    one_turn_safe_log_detail,
    one_turn_scrubbed_text,
)
from local_operator.model.effort import (
    AUTO_EFFORT,
    EFFORT_ORDER,
    FALLBACK_EFFORTS,
    SUPPORTED_EFFORTS,
    resolve_carried_effort_in,
)
from local_operator.providers.account_policy import (
    DEFAULT_ACCOUNT_SELECTION_POLICY,
    AccountSelectionPolicy,
)

if TYPE_CHECKING:  # import cycle: both modules import this one at runtime
    from local_operator.providers.auth_store import OAuthAccess, StoredCredential
    from local_operator.providers.clients import WireClient

    # Keep the optional hook contract readable without concatenated forward
    # references: Pyright rejects those as cast types even though Python joins them.
    _CodexTurnStateScope = Callable[
        [ChatRequest, str | None, OAuthAccess | None], tuple[str, str] | None
    ]

# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

#: The KINDS of provider failure. This is the one thing an error frame has to
#: get across — what SORT of problem this is, and therefore what to do about
#: it — and it is exactly what the reported frame `✕ HTTP 404:` did not say.
#: Names, not codes: nobody reads a status and knows whether to wait, re-login,
#: or fix their request.
ProviderErrorKind = Literal[
    "billing",  # account billing/verification or promo-credit policy notice: do not refresh/rotate
    "quota",  # rate limited or out of quota: wait, or use another credential
    "auth",  # the bearer was rejected: re-login or rotate
    "timeout",  # the request or the stream ran out of time: retry
    "transient",  # 5xx, dropped connection, stalled stream: retry
    "request",  # the provider read the request and refused it: fix the request
    "aborted",  # the user stopped it
    "unknown",
]

#: What each kind is CALLED in the frame the user reads. Lowercase to match the
#: harness's notice voice ("turn failed", "interrupted", "usage panel
#: unavailable") — a capitalised label in that column reads as a different app.
_KIND_LABELS: dict[str, str] = {
    "quota": "rate limit or quota exceeded",
    "auth": "authentication failed",
    "timeout": "provider timeout",
    "transient": "transient provider error",
    "request": "invalid request",
    "aborted": "aborted",
    "unknown": "provider error",
}

#: The label an HTTP 402 renders under INSTEAD of ``_KIND_LABELS["quota"]``.
#:
#: A 402 is classified ``kind="quota"`` on purpose (see :func:`_classify_fields`:
#: rotation and the direct-credential refresh skip key off it), but the WORDS the
#: user reads must not follow that kind. "rate limit or quota exceeded" tells a
#: signed-in user with a zero balance to wait out a window that never reopens,
#: and the downstream incident classifier (``incidents.classify_incident``) read
#: the same words and filed the failure as ``rate-limit`` rather than
#: ``billing``. The label is chosen at render time from the STATUS, so the kind,
#: and everything that dispatches on it, is untouched.
_OUT_OF_CREDITS_LABEL = "out of credits"

#: Provider IDs that belong to Radient (OAuth/Pass and pasted-key flavours).
#: Promotional-credit error classification is strictly scoped to Radient so
#: unrelated providers' prose or codes can never be reclassified as Radient
#: billing notices or promo throttles.
RADIENT_PROVIDERS: frozenset[str] = frozenset({"radient", "radient-key"})

#: Radient promotional-credit HTTP 403 refusal codes (RFC §4.2.4 & §4.4).
#:
#: These arrive on a VALID API key when free promotional credits are paused
#: pending verification or when an endpoint requires a funded account. They are
#: billing notices, NEVER bearer/auth rejections: they must never classify as
#: ``auth``, never trigger OAuth/credential refresh or rotation, and never
#: silently fail over to another provider on the primary target.
RADIENT_PROMO_BILLING_403_CODES: frozenset[str] = frozenset(
    {
        "promo_verification_required",
        "promo_funded_account_required",
    }
)

#: Radient promotional-credit HTTP 429 temporary cap codes (with ``Retry-After``).
#: Temporary spend-window or concurrency caps, NOT permanent quota/auth errors.
RADIENT_PROMO_RATE_LIMIT_429_CODES: frozenset[str] = frozenset(
    {
        "promo_spend_limit_reached",
        "promo_concurrency_limit",
    }
)

#: Radient promotional-credit HTTP 400 per-request limit codes.
#: Promotional policy limits on a single request (estimated cost cap or
#: unsupported feature on promo credits), NOT generic malformed schema bugs.
RADIENT_PROMO_REQUEST_400_CODES: frozenset[str] = frozenset(
    {
        "promo_request_cost_limit",
        "promo_request_unsupported",
    }
)

#: All Radient promo codes that classify as non-retryable billing notices
#: (never auth, never rotation-eligible, never silent fallback on primary).
RADIENT_PROMO_BILLING_CODES: frozenset[str] = (
    RADIENT_PROMO_BILLING_403_CODES | RADIENT_PROMO_REQUEST_400_CODES
)

#: Complete set of Radient promotional-credit structured error codes.
RADIENT_PROMO_ERROR_CODES: frozenset[str] = (
    RADIENT_PROMO_BILLING_403_CODES
    | RADIENT_PROMO_RATE_LIMIT_429_CODES
    | RADIENT_PROMO_REQUEST_400_CODES
)

#: Anchored prefix matchers for serialized machine codes (never incidental prose).
_RADIENT_PROMO_PREFIX_RE = re.compile(
    r"^(" + "|".join(sorted(RADIENT_PROMO_ERROR_CODES)) + r")(?:\s*\(|:|\s*$)",
    re.IGNORECASE,
)
_RADIENT_PROMO_BILLING_PREFIX_RE = re.compile(
    r"^(" + "|".join(sorted(RADIENT_PROMO_BILLING_CODES)) + r")(?:\s*\(|:|\s*$)",
    re.IGNORECASE,
)
_PROVENANCE_PREFIX_RE = re.compile(
    r"^failed on [^\s:]+(?:\s+after failing over from [^\s:]+)?:\s*",
    re.IGNORECASE,
)
_RENDERED_LABEL_PREFIX_RE = re.compile(
    r"^(?:"
    + "|".join(
        re.escape(label) for label in sorted({*_KIND_LABELS.values(), _OUT_OF_CREDITS_LABEL})
    )
    + r")(?:\s*\([^)]*\))?:\s*",
    re.IGNORECASE,
)


def is_radient_provider(provider: str | None) -> bool:
    """Whether ``provider`` identifies a Radient provider flavour."""
    return bool(provider) and provider.strip().lower() in RADIENT_PROVIDERS


#: Substrings that mean "you have run out" UNAMBIGUOUSLY, wherever the provider
#: chose to put them. Matched against the provider's own message because the
#: status alone is not enough: anthropic answers an OAuth credential used
#: off-Claude-Code with an opaque 429, and google/openrouter both report quota
#: through a 403 or a bare body.
_USAGE_LIMIT_MARKERS = (
    "quota",
    "rate limit",
    "rate_limit",
    "resource_exhausted",
    "limit reached",
)

#: Words that USUALLY mean exhaustion and sometimes mean permission. They are
#: separated from the set above because they are the ones that misfire: google's
#: real 403 PERMISSION_DENIED text is "Request had insufficient authentication
#: scopes.", which the combined set read as a quota exhaustion and rendered as
#: `rate limit or quota exceeded (HTTP 403)` — sending the user to wait out a
#: problem only a re-login or a scope change clears. So on a status that is
#: ITSELF about the bearer (401/403), only the unambiguous set counts.
_WEAK_USAGE_LIMIT_MARKERS = (
    "usage limit",
    "usage_limit",
    "insufficient quota",
    "insufficient_quota",
    "insufficient balance",
    "insufficient credits",
    "insufficient funds",
)

#: The provider's own STRUCTURED ``error.code``/``error.type`` (the value
#: ``clients._extract_error_code`` hands :class:`ProviderError`) that type a
#: failure as an exhausted rate or quota. Read before any text: a typed verdict
#: outranks words (OpenAI/Meta ``rate_limit_exceeded``/``insufficient_quota``,
#: Anthropic ``rate_limit_error``, and the lower-cased AWS exception names
#: ``bedrock.errors.provider_error_for`` passes for a throttle -- AWS sends
#: ``ServiceQuotaExceededException`` as an HTTP 400 on the streaming invoke).
_USAGE_LIMIT_ERROR_CODES = frozenset(
    {
        "rate_limit_exceeded",
        "rate_limit_error",
        "insufficient_quota",
        "throttlingexception",
        "servicequotaexceededexception",
        "toomanyrequestsexception",
    }
)

#: Structured codes/types that type a failure as a defect of THE REQUEST. With
#: one of these, no word in the body can make it a quota problem: the body of a
#: rejected request routinely ECHOES the request (a tool schema, an enum value,
#: the prompt), and that echo is the caller's text, not the provider's verdict.
_REQUEST_ERROR_CODES = frozenset(
    {
        "invalid_request_error",
        "invalid_request",
        "invalid_prompt",
        "bad_request",
        "invalid_value",
        "invalid_parameter",
        "unknown_parameter",
        "missing_required_parameter",
        "unsupported_parameter",
        "unsupported_value",
        "context_length_exceeded",
        "request_too_large",
        "payload_too_large",
        "not_found_error",
        "model_not_found",
    }
)

_TIMEOUT_MARKERS = ("timeout", "timed out", "deadline exceeded", "stream stalled")

#: Substrings that mean "this MACHINE cannot reach ANY network right now" — a
#: DNS lookup, route, or socket connect that failed before a single HTTP byte
#: was exchanged, so no provider was actually reached. Matched against the same
#: lowercased ``class name + detail`` haystack :func:`wrap_transport_error`
#: builds, because the exception class and its errno text are the whole of the
#: evidence: a connectivity loss carries no HTTP status and no provider words.
#:
#: This is a DIFFERENT condition from an ordinary transient 5xx even though both
#: classify ``kind="transient"``. A 5xx means a reachable provider is unwell, so
#: the fix is to retry FAST (8s cap) and rotate to another credential/provider.
#: A connectivity loss means the laptop was closed, carried between office and
#: home, and is mid-reconnect to wifi — every provider is equally unreachable,
#: so rotating credentials and walking the fallback chain are pure waste. What
#: that scenario needs instead is PATIENCE: a minutes-long backoff (see
#: :func:`connectivity_backoff_delay_ms`) that keeps the interactive session
#: alive across a normal reconnect rather than dying inside ~80s.
#:
#: Each marker cites the errno/wording it catches. macOS and Linux word the same
#: failure differently, so both spellings are listed:
#:   - "nodename nor servname" / "errno 8": macOS ``getaddrinfo`` DNS failure —
#:     the exact string the reported ``ConnectError`` carried on reconnect.
#:   - "temporary failure in name resolution" / "name or service not known" /
#:     "getaddrinfo failed": Linux/glibc ``EAI_AGAIN`` / ``EAI_NONAME`` and the
#:     generic resolver-failure wording.
#:   - "network is unreachable" / "errno 51": ``ENETUNREACH`` (macOS 51, Linux
#:     101) — no route to the network, which is the interface having no default
#:     route yet after waking... but ALSO what one unroutable address family
#:     looks like, which is why this half is held to a stricter standard below.
#:   - "no route to host" / "errno 65": ``EHOSTUNREACH`` (macOS 65, Linux 113),
#:     and ambiguous in exactly the same way.
#:   - "network is down" / "errno 50": ``ENETDOWN`` — the interface is still
#:     coming up.
#:   - "can't assign requested address" / "cannot assign requested address" /
#:     "errno 49" / "errno 99": ``EADDRNOTAVAIL`` (macOS 49, Linux 99) — the
#:     socket had no source address it could bind. macOS words it "can't" and
#:     Linux "Cannot", so both spellings are listed. This is the one the
#:     2026-09-15 incident actually carried, and it is the reason the markers
#:     below are no longer the WHOLE of the evidence: a laptop mid-wifi-reconnect
#:     reports it, and it arrives one hop down the cause chain (see
#:     :func:`_transport_chain`), where the top-level sentence says nothing.
#:
#: DELIBERATELY EXCLUDED — do not re-add: ``ECONNREFUSED`` ("connection refused"
#: / errno 61 on macOS, 111 on Linux). A refused connection is a TCP RST from the
#: destination, which PROVES the host was reachable — the exact opposite of the
#: offline machine this path exists for. An offline machine cannot even resolve
#: or route to a host, so it yields the DNS/route/net-unreachable failures above,
#: never a refusal. Treating a refusal as connectivity loss would give a
#: genuinely-down LOCAL provider (ollama, LM Studio, a localhost proxy) the
#: 8-minute patient wait AND suppress the fallback-chain walk that otherwise
#: routes around it — a regression. A refusal stays an ordinary transient error.
#:
#: The list is split in two below by WHAT THE EVIDENCE PROVES, which is not a
#: stylistic division: see :data:`_MACHINE_ONLY_MARKERS` for the failures no
#: destination can cause, and :data:`_ROUTE_EVIDENCE_MARKERS` for the route
#: errors that can mean either the machine or the one address that was dialled.
_MACHINE_ONLY_MARKERS = (
    "nodename nor servname",
    "errno 8",
    "temporary failure in name resolution",
    "name or service not known",
    "getaddrinfo failed",
    "network is down",
    "errno 50",
    "can't assign requested address",
    "cannot assign requested address",
    "errno 49",
    "errno 99",
)

#: Route errors: evidence that can mean EITHER "this machine has no route" or
#: "this one address is not routable from here", and therefore NOT sufficient
#: on its own when it is only reached by unwinding the chain.
#:
#: The ambiguity is real and was measured (agent review R1-3): a dial to a single
#: IPv6 literal from a machine with no v6 route raises
#: ``ConnectError("All connection attempts failed")`` over ``OSError(65)`` — the
#: same shape as an interface that woke up with no default route yet. The two
#: want opposite treatment: the first is a per-target condition whose remedy is
#: the fallback walk, the second is the waking-laptop case this whole path
#: exists for.
#:
#: So a route error counts on its own only when it is the failure's OWN account
#: (the exception the caller holds, or the ``message`` of a wrapped one — see
#: ``is_connectivity_loss``), which is what this module has always read and what
#: its docstring above promised. Reached any other way it must be corroborated,
#: by :data:`_MACHINE_ONLY_MARKERS`/``_MACHINE_ONLY_ERRNOS`` or by anyio's
#: multi-address aggregate: ``connect_tcp`` raises an ``ExceptionGroup`` for
#: ``len(oserrors) > 1`` and a bare ``OSError`` otherwise, so a group IS anyio
#: telling us EVERY address of the name failed to route, where one lone failure
#: says nothing about the machine.
_ROUTE_EVIDENCE_MARKERS = (
    "network is unreachable",  # macOS ENETUNREACH 51, Linux 101
    "errno 51",
    "no route to host",  # EHOSTUNREACH — macOS 65, Linux 113
    "errno 65",
)

#: Every wording that marks a pre-connect failure, in one tuple, for callers that
#: only want "does this text look like connectivity at all". The two halves are
#: kept separate above because ``is_connectivity_loss`` weights them differently.
_CONNECTIVITY_LOSS_MARKERS = _MACHINE_ONLY_MARKERS + _ROUTE_EVIDENCE_MARKERS

#: ``errno`` values no DESTINATION can cause: the socket could not be given a
#: source address, or the interface is down. Sufficient on their own, wherever on
#: the chain they appear. Read off the ``OSError`` objects rather than parsed out
#: of their text, and through the ``errno`` module rather than as literals, so
#: each entry is correct on BOTH platforms at once: ``EADDRNOTAVAIL`` is 49 on
#: macOS and 99 on Linux, and hard-coding either number is a classifier that
#: silently stops working when the same code runs under Linux.
#:
#: NOT a one-for-one mirror of the marker lists, and the difference is not an
#: oversight to be "restored": the resolution half of
#: :data:`_MACHINE_ONLY_MARKERS` (``nodename nor servname``, ``errno 8``,
#: ``temporary failure in name resolution``, ``name or service not known``,
#: ``getaddrinfo failed``) has NO counterpart here, because ``getaddrinfo``
#: reports ``EAI_*`` codes, which are not ``errno`` values at all and whose
#: numbering is not stable across platforms. The mapping is exact for the
#: route/address/interface failures only.
_MACHINE_ONLY_ERRNOS: tuple[int, ...] = (
    errno.EADDRNOTAVAIL,  # macOS 49 / Linux 99 — no source address to bind
    errno.ENETDOWN,  # macOS 50 / Linux 100 — the interface is still coming up
)

#: The ``errno`` counterparts of :data:`_ROUTE_EVIDENCE_MARKERS`, and admitted on
#: the same terms: sufficient when the failure's own text carries it, otherwise
#: only with corroboration.
_ROUTE_EVIDENCE_ERRNOS: tuple[int, ...] = (
    errno.ENETUNREACH,  # macOS 51 / Linux 101 — no route to the network
    errno.EHOSTUNREACH,  # macOS 65 / Linux 113 — no route to that host
)

#: Wordings that prove the DESTINATION was reached, which refutes
#: :func:`is_connectivity_loss` whatever else the chain says. The complement of
#: :data:`_CONNECTIVITY_LOSS_MARKERS`, and consulted only from
#: :func:`_is_destination_reached`:
#:   - "connection refused" / "econnrefused" / "errno 61" / "errno 111":
#:     ``ECONNREFUSED`` (macOS 61, Linux 111) — a TCP RST from the far end. The
#:     errno is also compared as an integer (see
#:     :data:`_DESTINATION_REACHED_ERRNOS`); these wordings cover the case where
#:     the errno survives only inside a message. Kept EXPLICIT rather than
#:     implied by "no marker matched", because the fallback at the end of
#:     :func:`is_connectivity_loss` treats exactly that silence as offline.
_DESTINATION_REACHED_MARKERS = (
    "connection refused",
    "econnrefused",
    "errno 61",
    "errno 111",
)

#: ``errno`` values proving the far end answered. ``ECONNREFUSED`` only: a
#: reset, a broken pipe or a protocol error all say the connection was
#: ESTABLISHED, but they arrive as their own classes
#: (:data:`_MID_STREAM_TRANSPORT_LOSS_CLASSES` handles the ones that matter),
#: and widening this set would start excusing the pre-connect failures the
#: patient budget exists for.
_DESTINATION_REACHED_ERRNOS: tuple[int, ...] = (errno.ECONNREFUSED,)

#: Transport failures that mean "a connection that was ALREADY WORKING died" —
#: the mid-stream counterpart to :data:`_CONNECTIVITY_LOSS_MARKERS`, and
#: deliberately a SEPARATE tuple consulted only by
#: :func:`is_mid_stream_connectivity_loss`.
#:
#: The two lists answer different questions and must not be merged. The markers
#: above are all PRE-connection evidence: a name that would not resolve, a route
#: that did not exist. A socket that dies AFTER the response body started cannot
#: produce any of them — the name already resolved and the route already existed
#: — so it raises one of these classes instead, frequently with an EMPTY message
#: (``httpx.ReadError('')`` is what a TCP RST mid-body actually surfaces as, so
#: matching on text alone catches nothing and the class name is the whole of the
#: evidence).
#:
#: Why these are treated as the local link failing rather than the provider
#: failing, when the same classes could mean either: by the time this predicate
#: is asked, bytes have ALREADY flowed on this connection. The name resolved,
#: the route existed, the provider accepted the request and began answering. A
#: provider that was healthy enough to start streaming and then drops the TCP
#: connection without an HTTP status is far more likely to be on the other side
#: of a link that just went away (the laptop closed at home and opened at work)
#: than to have failed in a way worth rotating credentials over — and a provider
#: that genuinely failed mid-answer says so IN BAND, with a status or an error
#: chunk, which :func:`is_mid_stream_connectivity_loss` excludes on ``status``.
#:
#: ``httpx.ProtocolError`` is included for its ``RemoteProtocolError`` member
#: ("peer closed connection without sending complete message body"), which is
#: how a truncated chunked body arrives. ``LocalProtocolError`` rides the same
#: base but cannot occur here: it is raised while BUILDING a request, before
#: any byte is forwarded, so this predicate is never reached with one.
_MID_STREAM_TRANSPORT_LOSS_CLASSES: tuple[type[BaseException], ...] = (
    httpx.ReadError,
    httpx.WriteError,
    httpx.CloseError,
    httpx.ReadTimeout,
    httpx.WriteTimeout,
    httpx.ProtocolError,
)

#: Class NAMES for the wrapped-``ProviderError`` path, where the exception
#: object is gone and its class name survives only as the HEAD of ``message``
#: (``"<ClassName>: <detail>"``, or the bare name when the detail is empty —
#: see :func:`wrap_transport_error`), which is precisely why that wrap puts the
#: class name there rather than only the detail.
#:
#: Matched with ``startswith`` rather than a substring scan, because these are
#: only evidence in the NAME position: a provider whose prose happens to say
#: "read error" is describing its own trouble, not this machine's socket. The
#: bare name is matched (no trailing colon) because ``httpx.ReadError('')``
#: wraps to exactly ``"ReadError"`` with no colon at all — and an empty message
#: is the single most common shape of a real mid-body RST.
#:
#: The CONCRETE classes are enumerated, not the bases: nothing raises a bare
#: ``ProtocolError``. Kept adjacent to the class tuple so the two cannot drift.
_MID_STREAM_TRANSPORT_LOSS_NAMES = (
    "readerror",
    "writeerror",
    "closeerror",
    "readtimeout",
    "writetimeout",
    "remoteprotocolerror",
)

#: Substrings by which an AGGREGATOR reports, IN BAND on an HTTP 200 stream,
#: that one of its UPSTREAM hosts died — the gateway's own routing/transport
#: failure, not a refusal of the request WE sent it.
#:
#: OpenRouter is a GATEWAY: it answers 200, begins streaming, and then one of the
#: upstream hosts behind it drops the connection mid-body. The status line is
#: already spent, so the gateway reports it INSIDE the stream as an error chunk
#: carrying ``code: 502`` and a message naming the upstream host and the
#: transport that died. The recorded incident (a Minerva sentinel pass,
#: 2026-09-13) is the canonical shape:
#:
#:     provider_unavailable: Upstream error from Together: Stream error:
#:     h2 protocol error: error reading a body from connection
#:
#: Every marker below is evidence of THAT class — a routing or transport
#: failure on the gateway's side of the hop, which is exactly the class a
#: re-issue repairs because the gateway re-routes to another host. They are
#: matched case-insensitively as substrings of the composed message, because
#: that message is assembled by the client from several fields
#: (``metadata.error_type``, the relay sentence, the upstream's JSON-encoded
#: ``raw``) and the order and casing are the aggregator's formatting, not part
#: of the signal. Deliberately NARROW: a 5xx that names none of these and carries
#: no relay envelope — see :func:`is_aggregator_upstream_stream_failure` for that
#: second, provenance-shaped piece of evidence — is left exactly as it was,
#: because "the gateway 500ed" with no evidence about WHAT failed is not a routing
#: failure we are entitled to replay.
#:
#: A second recorded wording of the same class is the gateway's IDLE TIMER:
#: OpenRouter answers an in-band 504 ``Upstream idle timeout exceeded`` when a
#: chosen upstream host stalls mid-generation (the field's F2 arm, control-repeat
#: episode task 010 run c1, ``runs/a1796-c1-task_010-20260930-034755`` — the run
#: died holding a partial answer). The gateway's own words name the UPSTREAM as
#: the thing that failed, which is routing evidence about the gateway's side of
#: the hop, not a verdict on our request — so a re-issue is served by another of
#: its hosts, exactly like the shapes above.
_AGGREGATOR_UPSTREAM_STREAM_FAILURE_MARKERS = (
    "provider_unavailable",
    "upstream error from",
    "stream error",
    "h2 protocol error",
    "network connection lost",
    "json error injected into sse stream",
    "upstream idle timeout",
)

#: The only stream events that may be forwarded WITHOUT making an attempt
#: non-retryable inside :func:`stream_with_failover`.
#:
#: ``forwarded_any`` means exactly one thing: the caller has been handed output
#: that cannot be un-shown, so replaying this attempt would stream it twice.
#: Every member here fails that test — it carries NOTHING the caller has seen:
#:
#: * ``StreamStartEvent`` is a boundary marker announcing that the provider
#:   began. Counting it would make every failure landing after acceptance but
#:   before the first token non-retryable (Anthropic 529s, in-band error chunks
#:   on a 200 stream), bypassing credential rotation and the whole fallback
#:   chain. It would also misreport a pre-content transport death as a
#:   MID-STREAM loss, which is what :func:`is_mid_stream_connectivity_loss`
#:   infers from this very flag.
#: * ``StreamReasoningDelta`` carries the model's private reasoning, which is
#:   DISPLAY-ONLY all the way down: the loop republishes it as
#:   ``ReasoningDeltaEvent``, no front end writes it into a message, the
#:   transcript never holds it, and it is never echoed back to the provider as
#:   ``reasoning_content``. Counting it would re-break the case above for the
#:   reasoning families this harness runs -- and for a long-thinking model the
#:   reasoning phase IS most of the pre-content window -- in exchange for
#:   nothing durable. The one cost is accepted knowingly: a retry re-emits the
#:   thinking stream, so a viewer sees a second burst of reasoning for the same
#:   turn. That is cosmetic and self-correcting (the fragment stream is not
#:   accumulated anywhere), while a dead turn that credential rotation would
#:   have recovered is not.
#: * ``StreamUsageEvent`` carries the provider's token accounting for the call
#:   so far, which is METADATA and not content: it renders nothing, joins no
#:   transcript, and its consumers document it as one report per provider call
#:   (see ``Session.complete_aside``) — so a retry that reports again is
#:   reporting a second real call, not repeating the first. Only the
#:   OpenAI-compatible and Responses clients emit usage before the end of a
#:   stream, which bounds where a lone event can be the FIRST thing forwarded.
#:
#: An ALLOWLIST of "safe to retry", deliberately, rather than a list of the
#: events that count as seen: the two differ in how a FUTURE event type fails.
#: An unlisted type counts as seen, so a type nobody listed costs at most the
#: pre-existing behaviour — a retry that was available but not taken — never a
#: delta the user reads twice. Add a member only after checking every consumer
#: on the caller's side of the driver for a render, a transcript entry, or
#: another durable effect.
_RETRY_SAFE_STREAM_EVENTS: tuple[type[StreamEvent], ...] = (
    StreamStartEvent,
    StreamReasoningDelta,
    StreamUsageEvent,
)


#: Substrings by which a provider says "this ACCOUNT may not use fast mode",
#: as distinct from "this account has run out".
#:
#: Anthropic answers an unentitled fast-mode request with
#: ``HTTP 429 {'type': 'rate_limit_error', 'message': 'Usage credits are
#: required for fast mode.'}`` — measured 2026-09-04 on a live Claude
#: subscription that serves the very same model at standard speed without
#: complaint. Every signal a 429 normally carries is therefore WRONG here: the
#: account has quota, waiting will not help, and rotating to a sibling account
#: reproduces it (the entitlement is per-account, and the next account is no
#: more entitled than the first). Left unclassified, one ``/fast`` on an
#: unentitled account would walk the whole cascade marking healthy credentials
#: quota-blocked and cooling down routes that were never exhausted — spending
#: the user's actual capacity to discover a permission answer.
#:
#: Matched on the provider's own words because the status cannot distinguish
#: them, which is the same reasoning \:data:`_USAGE_LIMIT_MARKERS` records for
#: reading bodies rather than statuses. Deliberately narrow: "fast mode" must
#: appear, so a genuine credit exhaustion that merely mentions credits is still
#: read as the exhaustion it is.
_FAST_MODE_REFUSAL_MARKERS = (
    "required for fast mode",
    "fast mode is not available",
    "fast mode is not supported",
    # The OpenAI-shaped rejection, measured on the Codex backend. Anchored on
    # the verb rather than the bare field name: a quota body that merely
    # NAMES `service_tier` (a priority-tier rate limit, say) is still a quota
    # body, and a bare-field marker reclassified it as transient (review F2).
    "unsupported service_tier",
    "invalid service_tier",
)


#: Bodies a gateway sends when its model ROUTING table momentarily lacks an
#: id it serves — observed as OpenRouter answering ``400: qwen/qwen3.8-max is
#: not a valid model ID`` on the 97th request of a session whose previous 96
#: it had served on that exact id, and serving it again seconds later. By
#: status alone this is ``kind="request"``: deterministic, abort the turn, do
#: not walk the chain — and ``_relayed_upstream_failure`` deliberately leaves
#: the aggregator's own FLAT refusals there, on the reasoning that a body
#: naming the problem is actionable. That reasoning holds for an id that has
#: never worked; it does not hold for an id that served a moment ago, which
#: is the evidence the driver has and the aggregator's wording lacks. So the
#: words select the CANDIDATE and :data:`_SERVED_SELECTORS` supplies the
#: proof; neither alone reclassifies anything. Anchored on unknown-model
#: phrasing, never on a bare "invalid"/"not found" (a 400 about an invalid
#: PARAMETER must stay a request defect). omp carries the same reroll for the
#: same reason (``isCopilotTransientModelError``).
_MODEL_ROUTING_FLAP_MARKERS = (
    "is not a valid model id",
    "is not a valid model",
    "model not found",
    # OpenRouter's routing 404. Anchored with "for" so the deterministic
    # per-request variants ("No endpoints found that support tool use",
    # "...matching your data policy") — which describe OUR request and will
    # 404 identically on every re-ask — stay request defects (review R3).
    "no endpoints found for",
    "model is not available",
    "the model does not exist",
)

#: In-place re-asks a model-routing flap earns on the SAME credential before
#: the turn takes the ordinary request-defect path. A flap clears in seconds
#: (it did live: three probes 200'd within a minute of the 400), and a
#: catalogue that has genuinely dropped the id fails identically on every
#: retry, so the budget is small and flat: the cost of being wrong is
#: ``MAX_MODEL_FLAP_RETRIES`` cheap 400s, the cost of not trying was a
#: 75-minute sentinel pass dying with its root cause established and nothing
#: written.
MAX_MODEL_FLAP_RETRIES = 3
MODEL_FLAP_RETRY_DELAY_MS = 2_000

#: Degraded re-asks a provider INPUT refusal earns before the walk surfaces it.
#:
#: One per rung of the ladder (screenshots removed, then older observations
#: removed -- see :func:`_next_input_refusal_degrade`). Two, not more: the
#: ladder only SHRINKS the request, and after both rungs the removable text is
#: already gone; every further attempt would re-send bytes the screen has
#: already refused. No backoff accompanies these: the refusal is a content
#: verdict on the BYTES (the provider's own remedy is "modify the input content
#: and retry"), and a verdict does not clear with time -- waiting would only
#: delay the outcome.
MAX_INPUT_REFUSAL_RETRIES = 2

#: How many of the NEWEST messages the shed rung keeps byte-identical.
#: Everything older that is a tool row collapses to a placeholder; the model's
#: own turns and user messages are left alone (reasoning-echo contracts and
#: the task statement live there). A fixed recent window rather than "half the
#: history" so the working set -- the screens the model is currently acting on
#: -- is predictably untouched.
INPUT_REFUSAL_KEEP_RECENT_MESSAGES = 24

#: What a removed image block, and a shed tool row, become on the wire. TEXT,
#: not a re-encoded image: the point is to change the bytes the content screen
#: scans, and a re-encoded image is the same visual bytes. Each sentence says
#: what happened so a reader of the request (or of a replayed transcript) can
#: reconstruct why it is missing.
INPUT_REFUSAL_IMAGE_PLACEHOLDER = (
    "[screenshot removed: the provider refused the previous request as "
    "inappropriate input content]"
)
INPUT_REFUSAL_OBSERVATION_PLACEHOLDER = (
    "[earlier observation trimmed: the provider refused the previous request "
    "as inappropriate input content]"
)

#: The clause :func:`_legible_input_refusal` appends to the provider's own
#: words when an input refusal turns terminal. It doubles as the idempotence
#: header: a second pass finds it and returns the error unchanged rather than
#: stacking a second note.
_INPUT_REFUSAL_NOTE_MARKER = "the provider refused the request's input as inappropriate content"

#: Ceiling for the composed terminal message. The provider's own words are
#: capped at ``clients.MAX_ERROR_MESSAGE_CHARS`` (500) on the way in; the note
#: adds one bounded sentence, and this keeps the total bounded even if a
#: future relay sends a longer body.
_MAX_INPUT_REFUSAL_MESSAGE_CHARS = 900

#: Bounded IDENTICAL re-asks a provider MEDIA-DOWNLOAD failure earns on the
#: SAME target and credential before the walk surfaces it legibly.
#:
#: The class (see :func:`is_media_download_failure`) is the provider's OWN
#: pre-processing failing to obtain a media item the request carried: the
#: request was never processed, so an attempt costs one send and nothing was
#: executed or shown. The provider documents the causes as fetch-side and its
#: published client-side remedy — serve the media inline — is already what this
#: harness does, so a re-ask is the one remedy left that can succeed and no
#: change to OUR bytes can help it. Two, not more: each re-ask is a full
#: request, the documented causes are transient, and a request that fails the
#: class deterministically must reach the legible terminal rather than burn
#: budget on the same bytes a third time.
MAX_MEDIA_DOWNLOAD_RETRIES = 2

#: Flat wait before a media-download re-ask, with no ramp: the failure is about
#: the provider's fetch attempt, not a resource that recovers on a schedule,
#: and the documented timeout variants are seconds-scale. Sized like the
#: model-flap re-ask's settle delay rather than derived from a measurement.
MEDIA_DOWNLOAD_RETRY_DELAY_MS = 2_000

#: The clause :func:`_legible_media_download_failure` appends to the provider's
#: own words when a media-download failure turns terminal. It doubles as the
#: idempotence header, the same way the input-refusal note's marker does.
_MEDIA_DOWNLOAD_NOTE_MARKER = (
    "the provider's data inspection could not download a media item the request carried"
)

#: Ceiling for the composed terminal message, matching the input-refusal
#: note's bound and for the same reason.
_MAX_MEDIA_DOWNLOAD_MESSAGE_CHARS = 900

#: ``provider/model-id`` selectors that have served at least one request in
#: THIS process. The evidence that turns an unknown-model 4xx from "your id
#: is wrong" into "the catalogue blinked": an id that answered 200 earlier
#: cannot have been invalid, so a later refusal of the same id is the
#: gateway's state, not our bytes. Process-wide rather than per session on
#: purpose — a child session's success is as much proof as the parent's, and
#: the naming/compaction errands ride the same clients. Never cleared: an id
#: that once existed and was truly retired earns at most
#: ``MAX_MODEL_FLAP_RETRIES`` cheap re-asks before the ordinary path
#: surfaces the provider's words, which is the accepted cost.
_SERVED_SELECTORS: set[str] = set()


def note_selector_served(spec: "ModelSpec") -> None:
    """Record that ``spec`` answered a request; see :data:`_SERVED_SELECTORS`."""
    _SERVED_SELECTORS.add(f"{spec.provider}/{spec.model_id}")


def is_model_routing_flap(exc: "ProviderError", spec: "ModelSpec") -> bool:
    """Whether a 4xx is the gateway momentarily not knowing a model it HAS served.

    Two conditions, both required: a 400/404 whose body carries the
    unknown-model wording, AND a selector this process has already seen
    answer a request. A never-served id with the same body is the actionable
    refusal the aggregator means it to be and must still abort at once (the
    "flat unknown model" contract in ``_relayed_upstream_failure``); a 5xx
    already takes the transient path; 401/403/429 have their own kinds; any
    other 4xx text is a request the provider read and refused. Narrow on
    purpose: a false negative costs one more marker, a false positive costs
    three cheap 400s on a request that was going to fail anyway.
    """
    if exc.status not in (400, 404):
        return False
    if f"{spec.provider}/{spec.model_id}" not in _SERVED_SELECTORS:
        return False
    lowered = (exc.message or "").lower()
    # Deterministic per-request refusals (OpenRouter routing filter elimination,
    # request-too-large, image rejection) never clear by re-sending identical bytes;
    # fail fast so Session._recover_if_request_too_large / degrade runs immediately.
    if (
        _ROUTING_EXHAUSTION_MARKER in lowered
        or is_request_too_large(exc)
        or is_image_rejection(exc)
    ):
        return False
    return any(marker in lowered for marker in _MODEL_ROUTING_FLAP_MARKERS)


def is_fast_mode_refusal(status: int | None, message: str) -> bool:
    """Whether this failure is the provider refusing FAST MODE specifically.

    True means the request would have succeeded at standard speed, so the honest
    recovery is to drop the speed dial and re-ask — never to blame the
    credential. See :data:`_FAST_MODE_REFUSAL_MARKERS`.

    Marker-based on purpose, and consulted by :func:`_is_usage_limit` for
    EVERY error regardless of whether the dial is on, so the markers must be
    unambiguous. The driver applies a second, wider test when it KNOWS the
    request asked for fast mode — see :func:`is_fast_mode_refusal_for`.
    """
    if status is not None and status >= 500:
        return False
    lowered = (message or "").lower()
    return any(marker in lowered for marker in _FAST_MODE_REFUSAL_MARKERS)


def is_fast_mode_refusal_for(exc: "ProviderError", *, fast_requested: bool) -> bool:
    """The driver's test: should THIS failure be answered by retrying at standard speed?

    Wider than :func:`is_fast_mode_refusal`, because the driver knows what the
    request asked for. Anthropic documents that fast mode has a DEDICATED rate
    limit, answered with a plain 429 (``retry-after``, no distinguishing
    text), and recommends "fall back to standard speed" on it. That body
    carries none of the markers, so by text alone it is a quota exhaustion —
    and treating it as one spends the same-credential wait budget on the fast
    tier and then rotates through siblings, the exact walk the dial must not
    cause, while standard capacity was available throughout (review F5).

    So when the request asked for fast mode, ANY 429 is answered by dropping
    the dial first. The cost of being wrong is one extra request at standard
    speed against a genuinely exhausted account, which then fails the same
    way it would have and takes the ordinary quota path from there. The
    marker test still applies to the 4xx rejections (400/422) whose status
    alone says nothing.
    """
    if not fast_requested:
        return False
    if exc.status == 429:
        return True
    return is_fast_mode_refusal(exc.status, str(exc))


def _promo_codes_for_status(status: int | None) -> frozenset[str]:
    """Which Radient promo codes are valid for ``status``.

    Strictly status-scoped so a real 401 bearer rejection or 5xx server outage
    can never be reclassified by an unexpected body string.
    """
    if status == 403:
        return RADIENT_PROMO_BILLING_403_CODES
    if status == 429:
        return RADIENT_PROMO_RATE_LIMIT_429_CODES
    if status == 400:
        return RADIENT_PROMO_REQUEST_400_CODES
    if status is None:
        return RADIENT_PROMO_ERROR_CODES
    return frozenset()


def extract_radient_promo_code(
    status: int | None,
    message: str,
    *,
    error_code: str | None = None,
    provider: str | None = None,
) -> str | None:
    """Return the matched Radient promo error code for ``(status, message, error_code)``.

    Strictly scoped to Radient (``provider`` must be ``"radient"`` or
    ``"radient-key"``) and strictly prefers structured evidence over incidental
    prose so an unrelated provider or an explicit non-promo error code (e.g.
    ``permission_denied`` whose prose happens to mention a promo identifier) is
    never reclassified:

    1. Explicit structured ``error_code`` parsed from the response JSON
       (``error.code`` / ``error.type``). If an explicit non-promo ``error_code``
       is present, stop immediately — never fall through to prose matching.
    2. Structured JSON embedded directly in ``message`` (when a caller passed a
       raw response body straight to :class:`ProviderError`). Only JSON
       ``code`` / ``type`` fields are inspected, never JSON ``message`` prose.
    3. Anchored leading machine-code prefix in serialized error text (e.g.
       ``"promo_verification_required: ..."`` or bare
       ``"promo_verification_required"``), never arbitrary mid-sentence prose.
    """
    if not is_radient_provider(provider):
        return None
    eligible = _promo_codes_for_status(status)
    if not eligible:
        return None
    if isinstance(error_code, str) and error_code.strip():
        normalized = error_code.strip().lower()
        return normalized if normalized in eligible else None
    if not message or "promo_" not in message.lower():
        return None
    stripped = message.lstrip()
    if stripped.startswith("{"):
        try:
            parsed = json.loads(stripped)
        except ValueError:
            parsed = None
        if isinstance(parsed, Mapping):
            err = parsed.get("error")
            candidates: list[Any] = []
            if isinstance(err, Mapping):
                candidates.extend((err.get("code"), err.get("type")))
            candidates.extend((parsed.get("code"), parsed.get("type")))
            for candidate in candidates:
                if isinstance(candidate, str):
                    normalized = candidate.strip().lower()
                    if normalized in eligible:
                        return normalized
            return None
    match = _RADIENT_PROMO_PREFIX_RE.match(stripped)
    if match:
        token = match.group(1).lower()
        if token in eligible:
            return token
    return None


def _is_usage_limit(
    status: int | None,
    message: str,
    *,
    error_code: str | None = None,
    provider: str | None = None,
) -> bool:
    """429, or a body that SAYS it ran out.

    Three bounds, each of which was a real misclassification:

    - **Not above 500.** A 5xx is the server failing, so a 5xx body mentioning a
      limit is still the server failing and still worth retrying. Without this an
      empty-bodied 507 read as quota, because :func:`_describe_bare_status` fills
      the message from the status phrase and "Insufficient Storage" contains
      ``insufficient``. (Found by enumerating every ``HTTPStatus`` phrase against
      these markers. 408/504 collide with the timeout markers too, harmlessly:
      both are already timeouts by status.)
    - **Unambiguous markers only on 401/403**, per
      :data:`_WEAK_USAGE_LIMIT_MARKERS`.
    - **402 is NOT here**, though it is a quota problem: this predicate also
      drives ``AuthStore.rotate_sibling``, which PRESERVES the sticky credential
      for a usage limit on the reasoning that the same account is first choice
      again once the window passes. A spent balance does not come back in sixty
      seconds, so 402 is named as quota in :func:`_classify_fields` and routed
      past the pointless token refresh by
      :func:`is_direct_credential_rotation_error`, without claiming that its
      credential is worth staying on.
    - **Status and structured fields before text.** Found in the Minerva
      benchmark on v0.118.43: Meta Model API answered HTTP 400
      ``invalid_request_error`` "Invalid JSON schema ... null is not of type
      'array'", the body ECHOED the tool schema, a tool enum value
      ``insufficient_evidence`` matched the weak marker, and a schema defect
      rendered as "rate limit reached (HTTP 429)" -- also writing a usage-limit
      block against a healthy key through ``rotate_sibling``. A 4xx body is the
      provider describing OUR request, so it is the one place an echo of the
      caller's own text is routine. The order is therefore:

      1. A structured usage code (:data:`_USAGE_LIMIT_ERROR_CODES`, including
         Bedrock's throttle exception names) is a usage limit, except on a
         413: a request too large for a per-minute token budget can never fit
         until it shrinks, so the status wins (Groq answers exactly that).
      2. 401/402/403 are about the CALLER's standing, not the request, so they
         keep the text branch exactly as before, and a request-defect code
         does not veto them: DeepSeek's spent balance is a 402 whose body code
         is ``invalid_request_error`` ("Insufficient Balance"), and it must stay
         the same usage limit OpenRouter's code-less 402 "Insufficient
         credits" is.
      3. Any other 4xx, or a request-defect code (:data:`_REQUEST_ERROR_CODES`)
         on a status-less in-band error, is never a usage limit by its words.
      4. A status-less in-band error otherwise keeps the text branch, because
         it has no status to read.

      A raiser that TYPES the kind outright (Bedrock's ``provider_error_for``,
      a wrapper re-wording a provider verdict) is honoured by
      :func:`is_usage_limit_error` rather than here, because this predicate
      sees fields, not the error.
    """
    promo_code = extract_radient_promo_code(
        status, message, error_code=error_code, provider=provider
    )
    if promo_code in RADIENT_PROMO_BILLING_CODES:
        # Promotional billing/verification (403) and per-request promo limit
        # (400) refusals are billing notices, never rate-limit/quota windows,
        # even if their prose contains words like "limit reached" or "usage".
        return False
    if promo_code in RADIENT_PROMO_RATE_LIMIT_429_CODES:
        return True
    if is_fast_mode_refusal(status, message):
        # A fast-mode entitlement refusal wears a 429 but is a PERMISSION
        # answer: the same credential serves this model fine at standard speed.
        # Classifying it as quota would block a healthy account and send the
        # user to wait out a window that is not closed. See
        # :data:`_FAST_MODE_REFUSAL_MARKERS`.
        return False
    if status == 429:
        return True
    if status is not None and status >= 500:
        return False
    code = error_code.strip().lower() if isinstance(error_code, str) else ""
    if code in _USAGE_LIMIT_ERROR_CODES and status != 413:
        return True
    caller_standing = status in (401, 402, 403)
    if code in _REQUEST_ERROR_CODES and not caller_standing:
        return False
    if status is not None and 400 <= status < 500 and not caller_standing:
        return False
    lowered = message.lower()
    if status is None and (
        is_input_refusal(message) or is_context_overflow(message) or is_request_too_large(message)
    ):
        return False
    if any(marker in lowered for marker in _USAGE_LIMIT_MARKERS):
        return True
    if status in (401, 403):
        return False
    return any(marker in lowered for marker in _WEAK_USAGE_LIMIT_MARKERS)


def _classify_fields(
    status: int | None,
    message: str,
    *,
    retryable: bool,
    auth_error: bool,
    error_code: str | None = None,
    provider: str | None = None,
) -> ProviderErrorKind:
    """The kind, decided ONCE from the raw fields.

    ``message`` MUST be the provider's own words, and empty when it sent none.
    Never a message the harness synthesized: text this function wrote itself
    coming back through the markers is how an empty-bodied 507 became a quota
    exhaustion. :class:`ProviderError` classifies before it substitutes its
    floor text, and :func:`wrap_transport_error` states its kind outright.

    Order is the whole content of this function, so it is written down:

    1. A 401 is always the bearer. Nothing else produces one, and a 401 body
       mentioning "insufficient permissions" must not read as a quota problem.
       :func:`_is_usage_limit` extends the same care to 403 for the same reason.
    2. Radient promotional-credit structured codes next, ahead of generic
       403/400/quota heuristics: ``promo_verification_required`` /
       ``promo_funded_account_required`` (HTTP 403) and
       ``promo_request_cost_limit`` / ``promo_request_unsupported`` (HTTP 400)
       are ``billing`` notices on a valid key, while
       ``promo_spend_limit_reached`` / ``promo_concurrency_limit`` (HTTP 429)
       are temporary ``quota`` caps.
    3. Quota next, ahead of 403: google and openrouter both report exhausted
       quota with a 403, and telling that user "authentication failed" sends
       them to re-login for a problem that a login cannot fix. This is why the
       display order differs from :func:`is_auth_error`, which stays a pure
       401/403 rotation predicate. 402 joins it here rather than inside
       ``_is_usage_limit`` — see that function for the sticky-credential reason.
       Quota is read from the status and the provider's STRUCTURED code first;
       the body's words count only on 401/402/403 or with no status at all, so a
       400 that echoes a tool enum like ``insufficient_evidence`` stays a
       ``request`` (see ``_is_usage_limit``).
    4. Timeout ahead of transient: both retry, but only one of them tells the
       user the request was too slow rather than the provider being unwell.
    5. Anything else in the 4xx range is a request the provider READ and
       refused — retrying it unchanged burns quota for the same answer.
    """
    if status == 401:
        return "auth"
    promo_code = extract_radient_promo_code(
        status, message, error_code=error_code, provider=provider
    )
    if promo_code in RADIENT_PROMO_BILLING_CODES:
        return "billing"
    if promo_code in RADIENT_PROMO_RATE_LIMIT_429_CODES:
        return "quota"
    if status == 402 or _is_usage_limit(status, message, error_code=error_code, provider=provider):
        return "quota"
    if auth_error or status == 403:
        return "auth"
    if status in (408, 504) or any(m in message.lower() for m in _TIMEOUT_MARKERS):
        return "timeout"
    if retryable or (status is not None and status >= 500):
        return "transient"
    if status is not None and 400 <= status < 500:
        return "request"
    return "unknown"


def _describe_bare_status(status: int | None) -> str:
    """A message for a provider that sent NONE.

    An empty message is its own defect: it was half of the reported
    ``✕ HTTP 404:`` frame, and no amount of downstream care can render text
    that was never captured. Providers really do answer with an empty body —
    a gateway rejecting an unknown model is the common one — so the floor is
    set here, at construction, rather than trusted to every call site.
    """
    if status is None:
        return "the provider failed without reporting a reason"
    try:
        phrase = HTTPStatus(status).phrase
    except ValueError:  # a status no stdlib release has heard of
        return f"the provider sent no error message with its HTTP {status}"
    return f"{phrase} — the provider sent no error message"


def _format_retry_delay(delay_ms: int) -> str:
    """A wait as the phrase a waiting human wants: ``42s``, ``1m30s``.

    Neither existing formatter fits: ``wake.format_duration`` renders only
    EXACT units (a 41.6s ``Retry-After`` becomes ``41600ms``) and
    ``tui.widgets.tool_card.format_duration`` is a widget-layer import that has
    no business inside the provider driver. Rounded to the second because the
    fact being communicated is "come back in about this long".
    """
    if delay_ms < 1000:
        return f"{delay_ms}ms"
    seconds = round(delay_ms / 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h{minutes}m" if minutes else f"{hours}h"
    if minutes:
        return f"{minutes}m{seconds}s" if seconds else f"{minutes}m"
    return f"{seconds}s"


class ProviderError(RenderedStreamError):
    """A provider call failed, in a way the frame has to NAME.

    ``status`` is the HTTP status when known. ``retryable`` reflects whether
    the SAME credential may succeed again (429/5xx/timeout/network); auth
    errors are retryable only via rotation.

    A provider's answer, not a defect: ``RenderedStreamError`` tells the loop
    that ``__str__`` below is the complete diagnosis, so it logs the line
    without a stack. That makes ``__str__`` the whole of what the user is told,
    which is why it leads with :attr:`kind` and why an empty ``message`` is
    refused at construction rather than rendered as ``HTTP 404:``.

    ``message`` stays the provider's OWN words (the classifiers read it, and it
    usually says the useful thing — which limit, when it resets); the kind and
    the wait are composed in only on the way out.
    """

    #: Set by ``clients.raise_for_status`` when the provider's JSON error fields
    #: name a CONTENT verdict (PR #4212, S-7/S-12), read before ``message`` is
    #: capped. Declared here so the stamp is a typed attribute, not a monkey-patch.
    content_verdict_seen: bool = False

    #: Stamped only by the SSE parser for the code-less HTTP/2 body-read report.
    #: This is evidence from the gateway, not a local socket error (`transport`).
    in_band_h2_body_read_failure: bool = False

    #: TYPED FAILURE EVIDENCE for ``agent_end.provider_failure``
    #: (``providers/failure_evidence.py`` says why and who reads it). Each is
    #: written where its fact is observed and never parsed from ``message``:
    #: the provider's own ``error.type``/``error.code`` strings (raw here,
    #: allowlisted on the way out) and whether the error WAS the HTTP status
    #: line (``clients.raise_for_status``); the socket phase of a transport
    #: failure (``failure_evidence.transport_phase_of``); whether the request's
    #: stream had produced any event, and that the error belongs to a request
    #: the failover walk actually dispatched (``failure_evidence.stamp_attempt``);
    #: and, on the error ``stream_with_failover`` finally raises, the LAST
    #: dispatched request's own error, which the ranked reported error need not be.
    wire_error_type: str | None = None
    wire_error_code: str | None = None
    response_status_error: bool = False
    transport_phase: str = ""
    accepted: bool | None = None
    attempt_observed: bool = False
    last_attempt: "ProviderError | None" = None
    failover_state: str | None = None

    def __init__(
        self,
        status: int | None,
        message: str,
        *,
        retryable: bool = False,
        retry_after_ms: int | None = None,
        auth_error: bool = False,
        kind: ProviderErrorKind | None = None,
        request_sent: bool = True,
        transport: bool = False,
        transport_cause: BaseException | None = None,
        fail_closed: bool = False,
        block_on_rotate: bool = True,
        provider: str = "",
        model: str = "",
        failover_from: str = "",
        error_code: str | None = None,
        action_url: str | None = None,
        failover_state: str | None = None,
    ) -> None:
        provider_text = message.strip() if isinstance(message, str) else str(message)
        promo_code = extract_radient_promo_code(
            status, provider_text, error_code=error_code, provider=provider
        )
        resolved_error_code = promo_code or (
            error_code.strip() if isinstance(error_code, str) and error_code.strip() else None
        )
        if promo_code in RADIENT_PROMO_BILLING_CODES:
            # Promotional billing/verification (403) and per-request promo
            # limit (400) refusals arrive on a valid credential and are never
            # auth rejections or immediately retryable blips, even if a caller
            # naively computed ``auth_error=status in (401, 403)``.
            auth_error = False
            retryable = False
        elif promo_code in RADIENT_PROMO_RATE_LIMIT_429_CODES:
            auth_error = False
        #: Classified BEFORE the floor text is substituted, so the classifier only
        #: ever reads the provider's own words. Feeding it a message the harness
        #: wrote is how an empty-bodied 507 became a quota exhaustion —
        #: "Insufficient Storage" is the status phrase, not a provider saying it
        #: ran out. Empty text matches no marker, so a wordless failure is
        #: classified from its status alone, which is all the evidence there is.
        self._explicit_kind = kind is not None
        self.error_code: str | None = resolved_error_code
        self.action_url: str | None = action_url
        self.kind: ProviderErrorKind = kind or _classify_fields(
            status,
            provider_text,
            retryable=retryable,
            auth_error=auth_error,
            error_code=resolved_error_code,
            provider=provider,
        )
        text = provider_text or _describe_bare_status(status)
        super().__init__(text)
        self.status = status
        # Only pre-dispatch constructors may state False; absent usage elsewhere
        # is unknown spend, never proof that the request was free.
        self.request_sent = request_sent
        self.message = text
        self.retryable = retryable
        # Non-retryable normally still permits another fallback target. Local
        # resource refusals must stop the entire attempt chain, even before any
        # delta was forwarded (or when a host buffers the whole response).
        self.fail_closed = fail_closed
        #: Whether ``AuthStore.rotate_sibling`` may write a credential BLOCK for
        #: the failing row (default ``True``: every existing provider keeps its
        #: behaviour). ``False`` means "rotate away, but the row itself is not
        #: at fault": the store deprioritises instead, exactly as for a
        #: server-side failure. Only Bedrock's ``_unresolved`` sets it -- a
        #: botocore credential CHAIN that failed to resolve (expired SSO /
        #: ``aws login`` cache, missing profile) is re-read on every attempt, so
        #: a 60 s block would outlive the user's ``aws sso login`` and report
        #: "rate limit or quota exceeded" (QA Q8), while NOT rotating would
        #: strand a session sticky to that row away from a healthy sibling
        #: connection (review R3-1). Deprioritising satisfies both.
        self.block_on_rotate = block_on_rotate
        self.retry_after_ms = retry_after_ms
        self.auth_error = auth_error
        #: PROVENANCE, not classification: this error was built from a transport
        #: exception this machine's own client raised (:func:`wrap_transport_error`
        #: is the only writer), rather than parsed out of something a provider
        #: SAID. It exists because the two are indistinguishable by text, and one
        #: of them is a lie: an in-band error chunk on an HTTP 200 stream carries
        #: no status, so a provider describing its OWN upstream trouble
        #: ("upstream: network is unreachable at edge") reads exactly like this
        #: machine's socket dying. Message text alone cannot tell a failure this
        #: process observed from a failure a provider narrated, and
        #: :func:`is_mid_stream_connectivity_loss` gates a control-flow decision
        #: on that difference — whether to CONTINUE the turn or surface it.
        #:
        #: Deliberately not consulted by :func:`is_connectivity_loss`, whose
        #: pre-connect semantics and callers are unchanged by this PR: a client
        #: that builds its own connectivity ``ProviderError`` must keep taking
        #: the patient path there.
        self.transport = transport
        #: The transport exception this error was BUILT from, carried on the
        #: standard chain (``__cause__``) rather than a bespoke attribute so
        #: that :func:`is_connectivity_loss` — and anything else that walks a
        #: cause chain, a traceback printer included — can see the evidence the
        #: wrapper would otherwise throw away. It has to be preserved somewhere:
        #: ``wrap_transport_error`` keeps only the class name and ``str(exc)``,
        #: and for anyio's aggregate that string is a sentence with NO errno in
        #: it ("All connection attempts failed") — measured on this machine, a
        #: dial that failed with EADDRNOTAVAIL and one refused with ECONNREFUSED
        #: both arrive as exactly ``ConnectError: All connection attempts
        #: failed``. The errno that separates them is one hop further down, so
        #: the chain has to survive the wrap or the classifier is guessing.
        #:
        #: Assigned BEFORE ``connectivity_loss`` below, which is computed from
        #: this chain. Only :func:`wrap_transport_error` passes one, so every
        #: other construction site leaves ``__cause__`` untouched — including
        #: the callers that later do their own ``raise wrapped from exc``, where
        #: the interpreter assigns the same link again.
        if transport_cause is not None:
            self.__cause__ = transport_cause
        #: Stamped at construction so the flag travels with the exception across
        #: the layer boundary (see ``RenderedStreamError.connectivity_loss``):
        #: the harness must decide whether an interrupted turn is continuable,
        #: and it cannot import this module to ask. Computed by the SAME
        #: classifier every other call site uses rather than re-derived, so
        #: there is still exactly one definition of "the machine is offline".
        #: Safe to evaluate here — everything the classifier reads is already
        #: assigned above: ``status`` and ``message`` on this object, and the
        #: ``transport_cause`` chain handed to ``__cause__`` a few lines up.
        #:
        #: This is the PRE-CONNECT half only. The mid-stream half cannot be
        #: decided here, because it turns on a fact no exception carries:
        #: whether bytes had already reached the caller on this connection.
        #: Only the driver knows that (``forwarded_any``), so it is the driver
        #: that upgrades this flag on the mid-stream raise path — see
        #: :func:`is_mid_stream_connectivity_loss` and its two call sites in
        #: :func:`stream_with_failover`.
        #:
        #: Gated on ``transport`` — provenance — as well as on the classifier,
        #: and that gate is load-bearing rather than defensive. This flag DRIVES
        #: CONTROL FLOW in the harness (continue the turn, or end the run), and
        #: :func:`is_connectivity_loss` alone cannot support that weight: a
        #: provider's in-band error chunk on an HTTP 200 stream carries no
        #: status, so a provider describing its OWN upstream trouble
        #: ("upstream: network is unreachable at edge") matches the offline
        #: markers word for word. Believed, it would make the loop silently
        #: re-ask a turn the provider had already failed — burning the budget
        #: and hiding a failure the user needs to see — instead of surfacing it.
        #: Requiring that OUR client observed the failure is what makes the
        #: distinction, because the text cannot.
        #:
        #: :func:`is_connectivity_loss` itself is deliberately NOT gated this
        #: way: its callers choose a backoff, where believing such a provider
        #: merely means waiting patiently on one that is genuinely unwell, and
        #: changing it would alter behaviour this fix has no business touching.
        self.connectivity_loss = transport and is_connectivity_loss(self)
        #: WHICH TARGET PRODUCED THIS — not which model the user selected.
        #:
        #: The distinction is the whole of the attribution bug this pair
        #: exists to prevent. A turn can START on one model and be served,
        #: or refused, by another: an exhausted Anthropic quota hands the
        #: attempt to OpenAI, and OpenAI then answers with a ``cyber_policy``
        #: content filter. The text of that failure names no provider (the
        #: refusal is prose), so every surface downstream fell back to the
        #: SESSION's model and reported an OpenAI refusal against Anthropic —
        #: sending the reader to debug a provider that was never reached.
        #:
        #: Stamped by ``stream_with_failover`` at the one place that holds
        #: both facts (the per-attempt ``target`` and the walk's entry
        #: selector), so logs, telemetry, the session record and the incident
        #: card all read one answer instead of each re-deriving it.
        self.provider = provider
        self.model = model
        #: The selector the WALK STARTED FROM (the user's selection), and only
        #: when this error came from a different target. Empty for a primary
        #: failure, which is what keeps the rendered sentence short when there
        #: was no failover to describe.
        self.failover_from = failover_from
        #: Why failover stopped on this error: ``"none_configured"`` (retry and
        #: modelFallback enabled with zero configured hops), ``"disabled"``
        #: (retry or modelFallback off), ``"exhausted"`` (configured hops were
        #: tried and all failed), or ``None`` when not stamped at exhaustion.
        self.failover_state: str | None = failover_state

    @property
    def selector(self) -> str:
        """``provider/model`` of the target that produced this, or ``""``.

        Empty for every error the harness built about itself ("No API key
        configured for provider 'openai'") and for anything constructed by a
        caller that has no target to name — ``describe()`` then degrades to
        exactly ``str()``, so attribution never invents a model.
        """
        if self.provider and self.model:
            return f"{self.provider}/{self.model}"
        return ""

    @property
    def provenance(self) -> str:
        """The sentence that names the failing model, and how it was reached.

        ``"failed on openai/gpt-5 after failing over from anthropic/..."`` —
        the selection first, because the reader needs to know the model they
        chose was not the one that answered.
        """
        selector = self.selector
        if not selector:
            return ""
        if self.failover_from and self.failover_from != selector:
            return f"failed on {selector} after failing over from {self.failover_from}"
        return f"failed on {selector}"

    def describe(self) -> str:
        """The durable error text: attribution, then the unchanged failure.

        The kind/status (``content-filter``, ``cyber_policy``, ``HTTP 400``)
        is NOT reprinted here — it is preserved verbatim by ``str(self)``,
        which stays the second half. A retry on the same model fails the same
        way and a retry elsewhere may not, so the reader needs both facts in
        one line, each intact: which model, and what class of refusal.
        """
        provenance = self.provenance
        rendered = str(self)
        if not provenance:
            return rendered
        return f"{provenance}: {rendered}"

    def __str__(self) -> str:
        """``<kind> (HTTP <status>, retry in <wait>): <the provider's words>``.

        The kind comes first because it is the actionable part, and the wait
        rides in the parenthetical rather than the tail so that "try again in
        40s" survives a long provider message being wrapped or clipped.

        Two cases render as the bare message, because a label would restate what
        the text already says. An abort: the user pressed the key. And an error
        with NO status and NO kind — which is only ever one the harness wrote
        about itself ("No API key configured for provider 'openai'", "Failover
        exhausted for …"); prefixing those with ``provider error:`` produced a
        stutter and named a provider that was never called.
        """
        if (
            self.kind == "aborted"
            or (self.kind == "unknown" and self.status is None)
            or getattr(self, VERBATIM_MESSAGE_ATTR, False)
        ):
            return self.message
        facts = []
        if self.status is not None:
            facts.append(f"HTTP {self.status}")
        if self.retry_after_ms:
            facts.append(f"retry in {_format_retry_delay(self.retry_after_ms)}")
        # Chosen from the status/kind, not new English product prose:
        # - HTTP 402 uses ``_OUT_OF_CREDITS_LABEL`` (pre-existing).
        # - ``kind="billing"`` renders with the provider's exact wire error code
        #   (a technical identifier, not a client-authored English label) so no
        #   untranslated product copy is introduced and canonical billing
        #   classification survives serialization across statusful and statusless
        #   paths.
        # - ``promo_spend_limit_reached`` keeps ``kind="quota"`` and reuses the
        #   existing quota label so statusless SSE renders stay ``rate-limit``.
        if self.status == 402 and self.kind == "quota":
            label = _OUT_OF_CREDITS_LABEL
        elif self.kind == "billing":
            label = self.error_code or self.kind
        else:
            label = _KIND_LABELS.get(self.kind, _KIND_LABELS["unknown"])
        detail = f" ({', '.join(facts)})" if facts else ""
        body = self.message
        if self.kind == "billing" and label:
            lowered_body = body.lower()
            lowered_label = label.lower()
            if lowered_body == lowered_label:
                return f"{label}{detail}"
            if lowered_body.startswith(f"{lowered_label}:"):
                body = body[len(label) + 1 :].strip()
            elif lowered_body.startswith(f"{lowered_label} (") and body.endswith(")"):
                body = body[len(label) :].strip()[1:-1].strip()
        return f"{label}{detail}: {body}" if body else f"{label}{detail}"

    def _reclassify_for_radient_provider(self) -> None:
        """Apply Radient promo classification once ``self.provider`` is stamped.

        Allows failover to classify a ``ProviderError`` raised by a minimal
        client/test double targeting ``radient/...`` without admitting Radient
        promo heuristics on unattributed or non-Radient errors.
        """
        if self._explicit_kind or not is_radient_provider(self.provider):
            return
        promo_code = extract_radient_promo_code(
            self.status,
            self.message,
            error_code=self.error_code,
            provider=self.provider,
        )
        if not promo_code:
            return
        self.error_code = promo_code
        if promo_code in RADIENT_PROMO_BILLING_CODES:
            self.auth_error = False
            self.retryable = False
            self.kind = "billing"
        elif promo_code in RADIENT_PROMO_RATE_LIMIT_429_CODES:
            self.auth_error = False
            self.kind = "quota"


#: Provider wordings that mean "THIS MODEL takes no images at all", as opposed
#: to "this image block is bad". They became reachable when the registry stopped
#: denying images to models nothing has described (an undescribed model's
#: capability is unknown, and an unknown model is sent images): a text-only
#: endpoint behind such an id answers with one of these, and without a marker
#: the session re-sent the image and failed every turn (PR #3071 review round 1,
#: M1 / QA Q1). Stable substrings, not whole messages, because the surrounding
#: text carries indices and codes. Part of :data:`_IMAGE_REJECTION_MARKERS`
#: (the strip is the same), and also a set of its own because the strip's
#: LIFETIME differs: see :func:`is_image_modality_rejection`.
_IMAGE_MODALITY_REJECTION_MARKERS = (
    # OpenRouter, HTTP 404: "No endpoints found that support image input".
    "support image input",
    # DeepSeek direct, HTTP 400/422: "Failed to deserialize the JSON body into
    # the target type: messages[0]: unknown variant `image_url`, expected `text`".
    "unknown variant `image_url`",
    # OpenAI-compatible gateways, HTTP 400: "Invalid content type. image_url is
    # only supported by certain models." and the terser "image_url is not
    # supported".
    "image_url is only supported",
    "image_url is not supported",
    # Gemini-style gateways that accept media parts only on user turns:
    # "media parts are supported only in user messages" and the terser
    # "media parts are only supported in user messages". Both are stable
    # substrings because the surrounding text carries field indices.
    "media parts are supported only in user messages",
    "media parts are only supported in user",
)

#: Provider wordings that mean "an image block in this request is unusable".
#: Matched on the provider's OWN message, because no status distinguishes it:
#: it arrives as a plain 400 alongside every other malformed-request refusal.
#:
#: This is worth naming as its own condition because of how it FAILS. The image
#: lives in the conversation history, so once one is rejected every subsequent
#: request carries it again and gets the same 400 — including compaction, which
#: has to send the history to summarise it. The session is then unrecoverable
#: from inside: reload replays the same blocks, and /compact cannot run either.
#: Anthropic have had this open for over a year across many reports
#: (anthropics/claude-code#19031, #24387, #47391, #50708), where the same bytes
#: are accepted for hours and then refused, so the client cannot prevent it by
#: validating on the way in — it can only stop being poisoned by it.
_IMAGE_REJECTION_MARKERS = (
    "could not process image",
    "image could not be processed",
    "unable to process image",
    "invalid image",
    "does not match the provided media type",
    "image exceeds",
    "unsupported image",
    # The DIMENSION refusals, which the list above missed entirely and which
    # are the ones a long screenshot-taking session actually hits. Anthropic's
    # wording is "At least one of the image dimensions exceed max allowed
    # size: 8000 pixels" for a single oversized image, and "... max allowed
    # size for many-image requests: 2000 pixels" once a request carries more
    # than twenty images.
    #
    # The second is the nasty one: no image changed, the CONVERSATION grew, so
    # a block that was accepted for a hundred turns starts being refused and
    # keeps being refused forever. Without a marker here the degrade never
    # fired, and the session answered every prompt — and every /compact — with
    # the same 400 until it was abandoned. Observed live on 2026-08-18.
    #
    # Matched on the shared prefix so both variants and any future pixel
    # ceiling are covered by one marker, since the number is the part that
    # moves.
    "image dimensions exceed max allowed size",
    # The per-request image COUNT refusal: "Too much media: 0 document pages +
    # 101 images > 100" (measured live on claude-haiku-4-5, PR #3004 QA round
    # 1). Like the many-image dimension refusal it is reached by the
    # conversation growing, not by a bad block, and without a marker it
    # repeated on every prompt. The stale-frame batch flush
    # (``compaction.pruning.stale_flush_due``) keeps requests under the limit;
    # this is the backstop for images it cannot reach (user pastes, recent
    # frames). Unlike every other entry it is a property of the PROVIDER's
    # limit, not of a block, so the session scopes the resulting strip to
    # the provider (see :func:`is_image_count_rejection`).
    "too much media",
    "too many images",
    # The MODALITY refusals ("this model takes no images at all"); see
    # :data:`_IMAGE_MODALITY_REJECTION_MARKERS`.
    *_IMAGE_MODALITY_REJECTION_MARKERS,
)

#: The subset of :data:`_IMAGE_REJECTION_MARKERS` that names a per-request
#: image COUNT limit rather than a bad block (see :func:`is_image_count_rejection`).
_IMAGE_COUNT_REJECTION_MARKERS = ("too much media", "too many images")

#: Regex matching provider-reported per-request image-count ceilings such as
#: OpenRouter/Azure's ``Expected a maximum of 50 images (inclusive)``,
#: ``maximum of 20 images``, or ``max 100 images``. Requires a positive cap
#: (``>= 1``) so text-only modality refusals (``maximum of 0 images``) never
#: trigger futile count-ratcheting turns.
_IMAGE_COUNT_MAX_RE = re.compile(
    r"\b(?:expected\s+a\s+)?max(?:imum)?\s+(?:of\s+)?([1-9]\d*)\s+images?\b",
    re.IGNORECASE,
)
#: Regex matching Anthropic's ``101 images > 100`` image-count refusal wording.
_IMAGE_COUNT_OVER_RE = re.compile(r"\b\d+\s+images?\s*>\s*([1-9]\d*)\b", re.IGNORECASE)
#: Regex matching ``too many images (limit: 50)`` / ``too many images: max 50``.
_IMAGE_COUNT_LIMIT_RE = re.compile(
    r"\btoo\s+many\s+images?\b[^.\n]{0,40}?\b(?:limit|max(?:imum)?)\s*(?:of|is|:)?\s*([1-9]\d*)\b",
    re.IGNORECASE,
)
#: Rate-window / quota wording that distinguishes rate-limit refusals (e.g.
#: ``max 50 images per minute``, ``quota exceeded``) from per-request image-count limits.
_IMAGE_COUNT_RATE_LIMIT_RE = re.compile(
    r"\b(?:per\s+(?:second|sec|minute|min|hour|hr|day|month)|rate[\s_-]*limit|quota)\b"
    r"|/(?:sec|min|hr|hour|day)\b",
    re.IGNORECASE,
)
#: HTTP status embedded in rendered ``ProviderError.__str__`` strings.
_RENDERED_HTTP_STATUS_RE = re.compile(r"\(http\s+(\d{3})\)", re.IGNORECASE)
#: 4xx HTTP statuses that indicate auth, billing, or rate/quota refusal rather
#: than a per-request image payload error.
_IMAGE_REJECTION_EXCLUDED_STATUSES: frozenset[int] = frozenset({401, 402, 403, 429})
#: ``ProviderError.kind`` values that must NEVER classify as an image rejection
#: or image-count refusal (even when statusless or carrying image wording).
_IMAGE_REJECTION_EXCLUDED_KINDS: frozenset[str] = frozenset(
    {"auth", "billing", "quota", "timeout", "aborted"}
)
#: Rendered-error label prefixes corresponding to non-request error kinds.
_IMAGE_COUNT_EXCLUDED_LABELS: tuple[str, ...] = (
    _KIND_LABELS["auth"],
    _KIND_LABELS["quota"],
    _KIND_LABELS["timeout"],
    _KIND_LABELS["aborted"],
    _OUT_OF_CREDITS_LABEL,
    "billing",
    *RADIENT_PROMO_BILLING_403_CODES,
    *RADIENT_PROMO_RATE_LIMIT_429_CODES,
)


def _matches_image_count_text(haystack: str) -> bool:
    """Return True when ``haystack`` (lowercased) reports a per-request image-count ceiling."""
    if _IMAGE_COUNT_RATE_LIMIT_RE.search(haystack) is not None:
        return False
    return (
        any(marker in haystack for marker in _IMAGE_COUNT_REJECTION_MARKERS)
        or _IMAGE_COUNT_MAX_RE.search(haystack) is not None
    )


def parse_provider_image_count_limit(error: BaseException | str) -> int | None:
    """Extract the provider-reported max image count from an image-count refusal.

    Returns a positive integer ceiling (e.g. ``50`` from OpenRouter/Azure's
    ``Expected a maximum of 50 images (inclusive)`` or ``100`` from Anthropic's
    ``Too much media: 0 document pages + 101 images > 100``), or ``None`` when
    no positive numeric limit is stated.
    """
    text = error.message if isinstance(error, ProviderError) else str(error)
    for pattern in (_IMAGE_COUNT_MAX_RE, _IMAGE_COUNT_OVER_RE, _IMAGE_COUNT_LIMIT_RE):
        match = pattern.search(text)
        if match is not None:
            parsed = int(match.group(1))
            if parsed >= 1:
                return parsed
    return None


def _is_image_count_error(error: BaseException | str) -> bool:
    """Status- and kind-gated image-count check (non-auth/quota 4xx and statusless SSE)."""
    if isinstance(error, ProviderError):
        if error.kind in _IMAGE_REJECTION_EXCLUDED_KINDS:
            return False
        if error.status is not None and (
            not 400 <= error.status < 500 or error.status in _IMAGE_REJECTION_EXCLUDED_STATUSES
        ):
            return False
        return _matches_image_count_text(error.message.lower())
    text = error if isinstance(error, str) else str(error)
    haystack = text.lower()
    if not _matches_image_count_text(haystack):
        return False
    # Exclude non-request kind labels BEFORE inspecting any embedded HTTP status
    # so auth/billing/quota/timeout/aborted strings never slip through.
    if haystack.startswith(_IMAGE_COUNT_EXCLUDED_LABELS):
        return False
    status_match = _RENDERED_HTTP_STATUS_RE.search(haystack)
    if status_match is not None:
        status_code = int(status_match.group(1))
        return 400 <= status_code < 500 and status_code not in _IMAGE_REJECTION_EXCLUDED_STATUSES
    # Statusless SSE ``response.failed`` errors render without ``(HTTP NNN)``
    # (e.g. ``transient provider error: ...`` or ``provider error: ...``) when
    # the wire code was unmapped. Excluded kinds were already filtered above.
    return True


def is_image_count_rejection(error: BaseException | str) -> bool:
    """Did the provider refuse the request for carrying too MANY images?

    A subset of :func:`is_image_rejection`, split out because the remedy
    differs: no block is poisoned, the request crossed THIS provider's
    per-request image limit (e.g. 50 on OpenRouter/Azure fallback, 100 on
    200k-window Anthropic models). Also matches statusless SSE
    ``response.failed`` payloads (``status is None``) in addition to 4xx
    request refusals, while excluding 5xx, auth (401/403), billing (402),
    rate-limit/quota (429), timeout, and aborted errors.
    """
    return _is_image_count_error(error)


def is_image_modality_rejection(error: BaseException | str) -> bool:
    """Did the provider refuse images because THIS MODEL takes none at all?

    A subset of :func:`is_image_rejection` (same kind gate), split out for the
    same reason as :func:`is_image_count_rejection`: no block is poisoned, so
    the session's strip is evidence about the model it was talking to, not
    about the bytes. Scoping it that way lets a ``/model`` switch onto a
    vision model lift the strip instead of leaving the session blind on a
    model that would have seen the images.
    """
    if not is_image_rejection(error):
        return False
    text = error.message if isinstance(error, ProviderError) else str(error)
    haystack = text.lower()
    return any(marker in haystack for marker in _IMAGE_MODALITY_REJECTION_MARKERS)


def is_image_rejection(error: BaseException | str) -> bool:
    """Did the provider refuse the request BECAUSE of an image block?

    Accepts either the exception or its RENDERED form, because the two callers
    hold different things: the client layer catches a :class:`ProviderError`,
    while ``AgentEndEvent.error`` carries the already-rendered
    ``"<kind> (HTTP <status>): <provider's words>"`` string that the UI shows.

    Gated on the kind as well as the wording, either way round. A 5xx that
    happens to mention an image is the provider failing, not a bad block, and
    the degrade this drives is STICKY — so misreading weather as a poisoned
    image would quietly strip every image from the rest of the session for no
    reason. On the rendered form the gate is the kind's own label, so the two
    paths agree by construction instead of by a duplicated status range.
    """
    if _is_image_count_error(error):
        return True
    if isinstance(error, ProviderError):
        if error.kind in _IMAGE_REJECTION_EXCLUDED_KINDS:
            return False
        if error.status is not None and (
            not 400 <= error.status < 500 or error.status in _IMAGE_REJECTION_EXCLUDED_STATUSES
        ):
            return False
        haystack = error.message.lower()
    else:
        text = error if isinstance(error, str) else str(error)
        haystack = text.lower()
        if not haystack.startswith(_KIND_LABELS["request"]):
            return False
    return any(marker in haystack for marker in _IMAGE_REJECTION_MARKERS)


#: Wordings for "the REQUEST BODY was too big", which is a size problem, not
#: an image problem — deliberately a separate tuple from
#: :data:`_IMAGE_REJECTION_MARKERS` rather than four more entries in it.
#:
#: That list's contract is "did the provider refuse because of an image
#: BLOCK", and it drives a STICKY whole-session degrade that drops every image
#: forever. A 413 does not warrant it: the session that motivated this carried
#: 42 screenshots at 34 MB against a 32 MB cap, where shedding the 14 oldest
#: frames restores it and keeps 28 — against the degrade's zero. And the
#: degrade's own justification ("not a preventable condition on our side… the
#: only defence is to notice and stop") does not extend here, because a 413 IS
#: preventable on our side, mechanically, by sending fewer bytes.
#:
#: Anthropic's actual wording is "Request exceeds the maximum size", which
#: matched nothing anywhere in the harness; the rest cover the proxy edge
#: (Cloudflare in front of a direct API answers before the provider does) and
#: the ``request_too_large`` code the client already maps to 413.
#:
#: NO bare ``"413"`` marker, deliberately: it is a substring of ordinary token
#: counts, byte counts and timestamps, and ``"used 413000 tokens"`` would
#: misclassify. Match on wording, like every other rule here.
_REQUEST_TOO_LARGE_MARKERS = (
    "request exceeds the maximum size",
    "request_too_large",
    "request too large",
    "request was too large",
    "request entity too large",
    "payload too large",
)

#: OpenRouter's routing-exhaustion sentinel paired with a payload or multimodal
#: size filter. On long multimodal sessions carrying many frames and high
#: context, OpenRouter returns HTTP 404 (``kind="request"``) listing the routing
#: filters that eliminated every endpoint (e.g. ``Filter by Image Support
#: removed ...; Filter by Context Length removed ...``).
#:
#: Direct payload/image-size filters match unconditionally alongside the
#: sentinel. Context/token filters require ``Filter by Image`` alongside them so
#: pure text+document sessions hitting ``Filter by Context Length`` still fall
#: through ``Session._recover_if_request_too_large`` to
#: ``Session._degrade_largest_document_for_context`` instead of triggering image
#: shedding on a zero-image session. Pure modality refusals (``Filter by Image
#: Support`` alone) and non-size filters (``Filter by Max Price``) stay excluded.
_ROUTING_EXHAUSTION_MARKER = "every candidate endpoint was removed during routing"
_ROUTING_IMAGE_FILTER_MARKER = "filter by image"
_ROUTING_PAYLOAD_SIZE_FILTER_MARKERS = (
    "filter by max images",
    "filter by request size",
    "filter by payload",
)
_ROUTING_CONTEXT_FILTER_MARKERS = (
    "filter by context length",
    "filter by max prompt",
    "filter by max tokens",
    "filter by max context",
)


def is_request_too_large(error: BaseException | str) -> bool:
    """Did the provider refuse because the REQUEST BODY exceeded its cap?

    Accepts the exception or its rendered form for the same reason
    :func:`is_image_rejection` does: the client layer holds a
    :class:`ProviderError` while ``AgentEndEvent.error`` holds the already
    rendered ``"<kind> (HTTP <status>): <words>"`` string.

    Gated on status/kind as well as wording, and on the SAME both-ways-round
    principle: a 5xx mentioning size is the provider failing, not a body we
    can shrink. Status 413 alone is sufficient — it means exactly this and
    nothing else — while other 4xx must also carry a marker, because a 400 is
    the provider's catch-all.

    This is NOT wired to the sticky image degrade; it drives the graduated
    recovery (shed frames → compact → only then degrade), which is the whole
    reason it is a separate predicate.
    """
    if isinstance(error, ProviderError):
        if error.status == 413:
            return True
        # Gate on the KIND, not on a duplicated status range, so the two entry
        # points agree by construction rather than by two hand-kept rules. The
        # rendered form below can only check the kind's label, and an earlier
        # revision gated the exception on ``400 <= status < 500`` instead:
        # that made ``ProviderError(429, "...too large")`` answer True from
        # the exception and False from its own rendered string, and a
        # status-less error True from one and False from the other (agent
        # review round 1, R5). A 429 is the provider metering us and a 5xx is
        # weather; neither is a body we can shrink.
        if error.kind != "request":
            return False
        haystack = error.message.lower()
    else:
        text = error if isinstance(error, str) else str(error)
        haystack = text.lower()
        if not haystack.startswith(_KIND_LABELS["request"]):
            return False
        # Match rendered HTTP 413 from ``ProviderError.__str__`` so exception
        # and rendered forms agree by construction (never bare "413" in body).
        if haystack.startswith(f"{_KIND_LABELS['request']} (http 413)") or haystack.startswith(
            f"{_KIND_LABELS['request']} (http 413,"
        ):
            return True
    if any(marker in haystack for marker in _REQUEST_TOO_LARGE_MARKERS):
        return True
    if _ROUTING_EXHAUSTION_MARKER not in haystack:
        return False
    if any(marker in haystack for marker in _ROUTING_PAYLOAD_SIZE_FILTER_MARKERS):
        return True
    return _ROUTING_IMAGE_FILTER_MARKER in haystack and any(
        marker in haystack for marker in _ROUTING_CONTEXT_FILTER_MARKERS
    )


def is_context_overflow(error: BaseException | str) -> bool:
    """Did the provider refuse the request because it exceeded the context window?

    Mirrors :func:`is_request_too_large` and ``Session._degrade_largest_document_for_context``:
    accepts either :class:`ProviderError` or its rendered form, gated strictly on
    ``kind == "request"`` (never auth, billing, quota, or 5xx errors).
    """
    from local_operator.incidents import CONTEXT_LENGTH_MARKERS

    if isinstance(error, ProviderError):
        if error.kind != "request":
            return False
        haystack = error.message.lower()
    else:
        text = error if isinstance(error, str) else str(error)
        haystack = text.lower()
        if not haystack.startswith(_KIND_LABELS["request"]):
            return False
    if any(marker in haystack for marker in CONTEXT_LENGTH_MARKERS):
        return True
    return _ROUTING_EXHAUSTION_MARKER in haystack and any(
        marker in haystack for marker in _ROUTING_CONTEXT_FILTER_MARKERS
    )


#: The refusal CODE. Alone it is ambiguous about the side -- the same code
#: covers the output sentence -- but the field's relays carry it with wording,
#: and code-without-wording is treated as input-side unless the output phrase
#: is present (see the predicate).
_INPUT_REFUSAL_MARKERS = (
    "datainspectionfailed",
    "data_inspection_failed",
)

#: Wording by which providers report a CONTENT verdict (moderation, safety or
#: guardrail refusal), on any status. ONE pattern for every consumer so they
#: cannot drift (PR #4212, S-7): Team Bridge screening reads it to keep a
#: content-verdict 5xx from failing over to another screener
#: (``model_boundary._sender_cannot_cause``), and the HTTP client stamps
#: ``ProviderError.content_verdict_seen`` from the JSON error FIELDS before the
#: message is capped at ``clients.MAX_ERROR_MESSAGE_CHARS``.
#:
#: Round 3 (S-12 / m2): bare substrings over-matched ordinary outage wording
#: ("harmony" output parsers, "blocked by egress policy", "violates unique
#: constraint", "safety maintenance"), stopping a real outage at hop 0. Short
#: stems are therefore word-bounded and must sit next to a verdict word; the
#: distinctive phrases stay plain. Consumers use it ONE-WAY (a match only turns
#: an advance into a hold), so a miss costs a fallback hop and a false match a
#: held message — never a weaker screener on a verdict the regex DID see.
_CONTENT_VERDICT_PATTERNS = (
    *(re.escape(marker) for marker in _INPUT_REFUSAL_MARKERS),
    r"inappropriate content",
    r"\bmoderation\b",
    r"\bflagged\b",
    r"\bcontent[ _]polic",
    r"\bcontent[ _]filter",
    r"\bcontent exists risk\b",  # DeepSeek
    r"\bguardrail",
    r"\bprohibited[ _]content\b",  # Gemini PROHIBITED_CONTENT
    r"\bsafety\b[^.\n]{0,40}\b(?:block|filter|flag|refus|violat|prohibit)",  # Gemini SAFETY
    r"\b(?:block|filter|flag|refus)\w*\b[^.\n]{0,40}\bsafety\b",
    r"\bviolat\w*\b[^.\n]{0,40}\b(?:usage|content|acceptable|safety)?[ _]?polic",
    r"\bharm(?:ful)?\b",
    r"\bblocked\b[^.\n]{0,20}\b(?:content|safety|moderation)\b",
)
CONTENT_VERDICT_RE = re.compile("|".join(_CONTENT_VERDICT_PATTERNS), re.IGNORECASE)


def names_content_verdict(text: str) -> bool:
    """Whether ``text`` reports a provider CONTENT verdict (see the pattern above)."""

    return bool(text) and CONTENT_VERDICT_RE.search(text) is not None


#: The INPUT-side sentences the guardrail publishes, matched as whole PHRASES
#: rather than as loose words. The loose form ("inappropriate content" and
#: "input" anywhere in the message) over-matched: "Output data may contain
#: inappropriate content. Input tokens: 512" classified as an input refusal
#: (QA Q-2), and a degrade must never start from an output-side sentence.
#: "Input or output ..." is included on purpose: the provider documents it
#: under the same code, and when the input MAY be the trigger a bounded
#: degraded re-ask is the documented remedy.
_INPUT_REFUSAL_PHRASES = (
    "input data may contain inappropriate content",
    "input text data may contain inappropriate content",
    "input image data may contain inappropriate content",
    "input audio data may contain inappropriate content",
    "input or output data may contain inappropriate content",
)

#: The OUTPUT-side sentence, which must never classify as an input refusal even
#: when the code rides along: an output screen's failure keeps the ordinary
#: retry ladder, where a fresh generation can genuinely clear it.
_OUTPUT_REFUSAL_PHRASE = "output data may contain inappropriate content"


def is_input_refusal(error: BaseException | str) -> bool:
    """Did the provider refuse to PROCESS the request as inappropriate input?

    The class Alibaba reports as HTTP 400 ``data_inspection_failed`` ("Input
    text data may contain inappropriate content"): a content screen refused the
    request's INPUT before any inference, so the model never saw it. The
    provider's documented remedy is to MODIFY the input and retry ("Replace or
    modify the input image and retry" for the image variant); re-sending the
    identical bytes is not a recovery, which is why this predicate drives the
    bounded degrade ladder in :func:`stream_with_failover` rather than a retry.

    Accepts the exception or its RENDERED form, like the sibling predicates:
    the walk holds a :class:`ProviderError`, while ``AgentEndEvent.error``
    carries the rendered ``"<kind> (HTTP <status>): <words>"`` string.

    Gated on kind AND wording, both ways round, and deliberately narrow:

    * the exception form must be ``kind == "request"`` -- a 4xx the provider
      read and refused. The output-side "Output data may contain inappropriate
      content" arrives as a retryable 5xx and must keep the ordinary retry
      ladder, where a fresh generation can genuinely clear it;
    * the wording must name the INPUT as a whole phrase (``_INPUT_REFUSAL_PHRASES``)
      -- "output ... inappropriate content" with the word "input" elsewhere in
      the message (a token count, say) is NOT this class (QA Q-2).
    * the bare code is this class only when the output sentence is absent:
      when no wording at all arrived there is nothing that says which side the
      screen judged, and the bounded degraded re-ask is the safe reading;
    * a malformed 400 without these markers is still a terminal request defect
      and keeps today's behaviour.
    """
    if isinstance(error, ProviderError):
        if error.kind != "request":
            return False
        haystack = error.message.lower()
    else:
        text = error if isinstance(error, str) else str(error)
        haystack = text.lower()
        if not haystack.startswith(_KIND_LABELS["request"]):
            return False
    if any(phrase in haystack for phrase in _INPUT_REFUSAL_PHRASES):
        return True
    if any(marker in haystack for marker in _INPUT_REFUSAL_MARKERS):
        return _OUTPUT_REFUSAL_PHRASE not in haystack
    return False


#: Wordings for "the provider's pre-processing could not obtain a media item
#: the request carried", as the provider's own error table publishes the family
#: under HTTP 400 ``invalid_parameter_error``:
#:
#: * ``Failed to download multimodal content`` (the captured message), and
#: * ``Download the media resource timed out during the data inspection
#:   process`` / ``Unable to download the media resource during the data
#:   inspection process`` — both of which contain the second phrase.
#:
#: Deliberately a separate tuple from :data:`_INPUT_REFUSAL_MARKERS` and
#: :data:`_IMAGE_REJECTION_MARKERS`, because this class is neither: nothing
#: judged the request, and nothing about the bytes is wrong to fix — the media
#: fetch failed on the provider's side of the hop (their documented causes are
#: connectivity, latency, service instability, a blocked fetch user agent).
#: Re-sending identical bytes is therefore a legitimate recovery here, where
#: the refusal class's entire premise is that it is not.
#:
#: Anchored on the full phrases rather than the words "download" or
#: "multimodal" alone, so an unrelated 400 that merely mentions media (a
#: malformed field, an oversize image) keeps the ordinary terminal request
#: path.
_MEDIA_DOWNLOAD_FAILURE_MARKERS = (
    "failed to download multimodal content",
    "download the media resource",
)


def _rendered_http_status(rendered_error: str) -> int | None:
    """The HTTP status a rendered ``ProviderError`` carries, when one is visible.

    ``__str__`` renders ``<label> (HTTP <status>[, retry in <wait>]): <words>``,
    so the status — when the error had one — sits in the label's parenthetical,
    BEFORE the message. Only the head before the first colon is read, so a
    figure inside the provider's own words can never be mistaken for the
    status. ``None`` means no status is visible: the error had none, or only a
    retry wait was rendered — callers treat that exactly like the exception
    form's ``status is None``, i.e. not this class.
    """
    head = rendered_error.partition(":")[0]
    marker = " (http "
    at = head.lower().find(marker)
    if at == -1:
        return None
    digits = ""
    for char in head[at + len(marker) :]:
        if not char.isdigit():
            break
        digits += char
    return int(digits) if digits else None


def is_media_download_failure(error: BaseException | str) -> bool:
    """Did the provider fail to OBTAIN media the request carried?

    The class Alibaba reports as HTTP 400 ``invalid_parameter_error`` with
    "Failed to download multimodal content": its data-inspection step could
    not download a media resource out of the request, so the request was never
    processed by the model. The provider documents the causes as fetch-side —
    download timeouts, cross-region latency, source-service instability, a
    security policy blocking its fetch user agent — and its own published
    remedy for the URL-carried case is to serve the media inline; this harness
    already does that (every image block goes on the wire as a base64 data
    URL), so nothing on OUR side of the request can be changed to make the
    fetch succeed. What remains is a bounded IDENTICAL re-ask (see
    ``MAX_MEDIA_DOWNLOAD_RETRIES``), not the input-refusal degrade ladder:
    that ladder exists because the refusal's premise is "the same bytes get
    the same answer", which is exactly the premise this class does not have.

    Accepts the exception or its rendered form, like the sibling predicates,
    and reads the SAME gates off either shape: the rendered form's label
    states the kind and its parenthetical states the HTTP status, so a 5xx
    that merely carries the wording is rejected in both forms. The KIND gate
    deliberately spans two kinds rather than one: the provider documents this
    family under two wordings, and the one that says the download "timed out"
    is read by the classifier's own timeout markers as ``kind == "timeout"``
    while the same class without that word is ``kind == "request"``. Both are
    a 4xx the provider answered — the request was never processed either way —
    so the recovery must not split on which wording a given relay used. A 5xx
    mentioning a download is the provider failing on its own side and keeps
    the ordinary retry ladder; the status range, not the kind, draws that
    line (the kind can read "timeout" for a 400 whose message says so).
    """
    if isinstance(error, ProviderError):
        if error.status is None or not 400 <= error.status < 500:
            return False
        if error.kind not in ("request", "timeout"):
            return False
        haystack = error.message.lower()
    else:
        text = error if isinstance(error, str) else str(error)
        haystack = text.lower()
        # The rendered form carries BOTH facts the exception form gates on, so
        # both gates are mirrored: the label states the kind ("invalid request"
        # / "provider timeout" are the two kinds this class spans), and the
        # label's parenthetical states the HTTP status whenever the error had
        # one ("provider timeout (HTTP 504): …"). The status half is what used
        # to be missing: without it the rendered form accepted a 5xx that
        # merely carries the wording — "provider timeout" is a label a 504
        # wears too — where the exception form rejected it, so the two forms
        # disagreed on exactly that input (review R1-n3 / QA Q-2). A rendered
        # form with no status is the render of an error whose status is None,
        # which the exception form rejects too.
        if not (
            haystack.startswith(_KIND_LABELS["request"])
            or haystack.startswith(_KIND_LABELS["timeout"])
        ):
            return False
        status = _rendered_http_status(text)
        if status is None or not 400 <= status < 500:
            return False
    return any(marker in haystack for marker in _MEDIA_DOWNLOAD_FAILURE_MARKERS)


def _request_without_images(request: ChatRequest) -> ChatRequest | None:
    """``request`` with every image block replaced by a placeholder, or None.

    ``None`` means the request carries no image, so this rung can change
    nothing and the walk must not spend an attempt re-sending identical bytes
    (the one thing an input refusal has already told us not to do).

    Structure is preserved byte for byte otherwise -- same message objects,
    same roles, same ids and tool-call pairings -- because the wire encoders
    and provider-side validators read those fields, and only ``content`` is
    this rung's business. ``model_copy`` leaves everything else (usage,
    provider_payload, tool_call_id) untouched.
    """
    has_image = any(
        isinstance(block, ImageContent) for message in request.messages for block in message.content
    )
    if not has_image:
        return None
    messages = []
    for message in request.messages:
        if any(isinstance(block, ImageContent) for block in message.content):
            content = [
                (
                    TextContent(text=INPUT_REFUSAL_IMAGE_PLACEHOLDER)
                    if isinstance(block, ImageContent)
                    else block
                )
                for block in message.content
            ]
            message = message.model_copy(update={"content": content})
        messages.append(message)
    return request.model_copy(update={"messages": messages})


def _request_with_shed_history(
    request: ChatRequest, *, keep_recent: int = INPUT_REFUSAL_KEEP_RECENT_MESSAGES
) -> ChatRequest | None:
    """``request`` with OLD tool observations collapsed, or None if none are old.

    Only ``role == "tool"`` rows older than the newest ``keep_recent``
    messages are touched: tool rows carry the harvested environment text
    (screens, pages) and are the likeliest carrier of a content flag, while
    assistant turns must keep their reasoning echo on routes that require one
    and user messages may be the task statement itself. The row SKELETON is
    preserved -- id, tool_call_id and name stay, so call/result pairings the
    providers validate remain intact; only the content becomes the
    placeholder. ``None`` when nothing is old enough to shed, so the walk
    never spends an attempt that changes nothing.
    """
    cutoff = len(request.messages) - keep_recent
    if cutoff <= 0:
        return None
    shed = False
    messages = []
    for index, message in enumerate(request.messages):
        if index < cutoff and message.role == "tool":
            message = message.model_copy(
                update={"content": [TextContent(text=INPUT_REFUSAL_OBSERVATION_PLACEHOLDER)]}
            )
            shed = True
        messages.append(message)
    if not shed:
        return None
    return request.model_copy(update={"messages": messages})


def _next_input_refusal_degrade(
    request: ChatRequest, applied: Sequence[str]
) -> tuple[ChatRequest, str] | None:
    """The next rung of the input-refusal ladder, or None when none applies.

    Rungs are tried in order and each returns a request whose bytes differ
    from what the screen refused -- ``None`` from a rung means it would change
    nothing on THIS request, in which case the next rung gets its turn. The
    names in ``applied`` are the tokens recorded on the end event and mapped
    to user-facing copy by the harness loop.
    """
    if request.has_one_turn_secrets:
        # Input narrowing is a NEW request, not an identical transport retry.
        # The raw overlay is authorized only for the original safe template.
        raise OneTurnSecretScopeError("An armed one-turn secret request cannot be degraded.")
    if "screenshots_removed" not in applied:
        stripped = _request_without_images(request)
        if stripped is not None:
            return stripped, "screenshots_removed"
    if "older_observations_removed" not in applied:
        shed = _request_with_shed_history(request)
        if shed is not None:
            return shed, "older_observations_removed"
    return None


#: The env head's trailing ``Model: <provider/model>`` paragraph, as both
#: builders write it (``prompts_api`` and the subagent env block): the block's
#: last line, after a blank line or alone.
_ENV_MODEL_LINE = re.compile(r"(?:(?<=\n\n)|^)Model: (\S+)\Z")


def _request_naming_serving_model(request: ChatRequest) -> ChatRequest:
    """``request`` with its env-head ``Model:`` line naming the model it goes to.

    The session builds the head BEFORE the stream fn routes, so the label lagged
    one request at each edge: the first fallback-served call still read the
    primary, and the return probe still named the fallback (review R1-03). Here
    each attempt is already aimed, so the line is rewritten only when it names
    a different model -- i.e. exactly on the request that crosses an edge, which
    starts a new provider cache namespace anyway. Steady state is byte-identical.
    """
    label = f"{request.model.provider}/{request.model.model_id}"
    blocks = request.system_blocks
    for index in range(len(blocks) - 1, -1, -1):
        match = _ENV_MODEL_LINE.search(blocks[index])
        if match is None:
            continue
        if match.group(1) == label:
            return request
        updated = list(blocks)
        updated[index] = f"{blocks[index][: match.start()]}Model: {label}"
        return request.model_copy(update={"system_blocks": updated})
    return request


def _request_with_degradations(request: ChatRequest, applied: Sequence[str]) -> ChatRequest:
    """``request`` with the named rungs re-applied, in ladder order.

    The walk rebuilds ``current_request`` per target; this is what keeps the
    narrowing from being “healed” by a hop. Once one content screen has
    refused the request's input, the narrowed bytes are the bytes this CALL
    sends — restoring the pristine ones would re-send exactly what was refused
    to the next provider (review B1), and the end-event stamp would describe a
    request no attempt carried (QA Q-1). The token list only ever holds
    ladder-order prefixes (its producer appends as rungs run), so a rung that
    no longer applies on the rebuilt request simply keeps the prior state.
    """
    if applied and request.has_one_turn_secrets:
        raise OneTurnSecretScopeError("An armed one-turn secret request cannot be degraded.")
    for name in applied:
        if name == "screenshots_removed":
            stripped = _request_without_images(request)
            if stripped is not None:
                request = stripped
        elif name == "older_observations_removed":
            shed = _request_with_shed_history(request)
            if shed is not None:
                request = shed
    return request


def _legible_input_refusal(
    error: ProviderError,
    *,
    attempts: int,
    degradations: Sequence[str],
    policy_declined: bool = False,
) -> ProviderError:
    """``error`` with the recovery outcome appended, as the terminal message.

    Without this the terminal frame was the raw relayed 400 body, and a reader
    (a user, or a benchmark record) could not tell a content-screen refusal
    from a malformed request -- the turn read as "the model said nothing".
    The note keeps the provider's own words in FRONT (classifiers read the
    message; the prefix must stay what the provider said) and appends the two
    facts the record was missing: the request was never processed, and it was
    not re-sent unchanged.

    Idempotent on ``_INPUT_REFUSAL_NOTE_MARKER`` so a walk that surfaces the
    same class from a second target cannot stack notes, and bounded by
    ``_MAX_INPUT_REFUSAL_MESSAGE_CHARS`` so a long provider body cannot grow
    the frame without limit. ``policy_declined`` names the third disposition —
    the ladder existed and the call's retry policy declined it (M1 / Q-3) —
    so the message can never claim "unavailable" for a policy decision.
    """
    if _INPUT_REFUSAL_NOTE_MARKER in error.message:
        return error
    if attempts and degradations:
        steps = ", then ".join(
            "screenshots removed" if name == "screenshots_removed" else "older observations removed"
            for name in degradations
        )
        tail = f"A degraded retry ({steps}) was also refused, so it was not re-sent unchanged."
    elif policy_declined:
        # M1 / Q-3: this is NOT "unavailable" -- the ladder existed and the
        # call's retry policy declined it (retries disabled outright: an
        # isolated errand, or a caller that turned them off). A future reader
        # must be
        # able to tell the two states apart from the message alone.
        tail = (
            "This call's retry policy declined a degraded retry, so it was not re-sent unchanged."
        )
    else:
        tail = "No degraded retry was available for this request, so it was not re-sent unchanged."
    message = (
        f"{error.message} — {_INPUT_REFUSAL_NOTE_MARKER} (content screen); "
        f"the request was never processed by the model. {tail}"
    )
    if len(message) > _MAX_INPUT_REFUSAL_MESSAGE_CHARS:
        message = message[: _MAX_INPUT_REFUSAL_MESSAGE_CHARS - 1] + "…"
    wrapped = ProviderError(
        error.status,
        message,
        retryable=error.retryable,
        retry_after_ms=error.retry_after_ms,
        auth_error=error.auth_error,
        kind=error.kind,
    )
    wrapped.__cause__ = error
    return wrapped


def _legible_media_download_failure(
    error: ProviderError, *, attempts: int, policy_declined: bool = False
) -> ProviderError:
    """``error`` with the recovery outcome appended, as the terminal message.

    The raw frame for this class is a 400 body that reads like a malformed
    request; it does not say that the provider's own media fetch failed before
    any model saw the request. The note keeps the provider's own words in FRONT
    (classifiers read the message) and appends the facts the record was
    missing: the request was never processed, and whether it was re-asked.

    Idempotent on ``_MEDIA_DOWNLOAD_NOTE_MARKER`` and bounded by
    ``_MAX_MEDIA_DOWNLOAD_MESSAGE_CHARS``, the same contract as
    ``_legible_input_refusal`` and for the same reasons.
    """
    if _MEDIA_DOWNLOAD_NOTE_MARKER in error.message:
        return error
    if attempts:
        tail = f"A bounded re-ask ({attempts}) also failed, so it was not re-sent further."
    elif policy_declined:
        tail = "This call's retry policy declined a bounded re-ask, so it was not re-sent."
    else:
        tail = "No bounded re-ask was attempted, so it was not re-sent further."
    message = (
        f"{error.message} — {_MEDIA_DOWNLOAD_NOTE_MARKER}; "
        f"the request was never processed by the model. {tail}"
    )
    if len(message) > _MAX_MEDIA_DOWNLOAD_MESSAGE_CHARS:
        message = message[: _MAX_MEDIA_DOWNLOAD_MESSAGE_CHARS - 1] + "…"
    wrapped = ProviderError(
        error.status,
        message,
        retryable=error.retryable,
        retry_after_ms=error.retry_after_ms,
        auth_error=error.auth_error,
        kind=error.kind,
    )
    wrapped.__cause__ = error
    return wrapped


def classify_provider_error(error: BaseException) -> ProviderErrorKind:
    """The failure kind for anything the harness can catch.

    A raw exception is read best-effort from its CLASS and, for the timeout
    family, its text — which is enough for the stdlib timeout family and honest
    about the rest: a bare ``ValueError`` is a defect, not weather, and must NOT
    come back retryable.

    Deliberately NOT through the usage markers. The text of a raw exception is
    the harness's own words — a client's ``KeyError('usage')``, a parser's
    ``ValueError('insufficient data in chunk')`` — and reading them as evidence
    about the user's account is how the harness came to diagnose its own bugs as
    ``rate limit or quota exceeded``. :func:`wrap_transport_error` states its
    kind outright for exactly this reason; the same care belongs here, because
    this is the entry point every caller holding an unwrapped exception uses.
    A class name IS legitimate evidence of a timeout. Nothing in an exception's
    text is evidence about anyone's quota.

    A caller holding a TRANSPORT exception — ``httpx.TransportError`` and
    friends — should pass it through :func:`wrap_transport_error` first. Only
    the raiser knows that a dropped connection is weather; this function cannot
    tell that from a parse failure, and guessing in either direction is worse
    than being asked.
    """
    if isinstance(error, ProviderError):
        return error.kind
    if isinstance(error, (TimeoutError, asyncio.TimeoutError)):
        return "timeout"
    haystack = f"{type(error).__name__}: {error}".lower()
    if any(marker in haystack for marker in _TIMEOUT_MARKERS):
        return "timeout"
    return "unknown"


def _extract_promo_code_from_rendered_text(rendered: str) -> str | None:
    """Extract a leading structured Radient promo code from rendered error text.

    Matches ONLY an anchored code prefix (after optional provenance and/or an
    existing ``ProviderError`` kind label), never incidental prose in the body.
    """
    if not rendered or "promo_" not in rendered.lower():
        return None
    head = _PROVENANCE_PREFIX_RE.sub("", rendered.strip(), count=1)
    match = _RADIENT_PROMO_PREFIX_RE.match(head)
    if match:
        return match.group(1).lower()
    # Also recognize a structured promo code immediately following an existing
    # rendered label (e.g. ``rate limit or quota exceeded (HTTP 429): promo_concurrency_limit: ...``
    # or legacy ``out of credits (HTTP 402): promo_verification_required: ...``).
    # Never accept ``authentication failed`` so a 401/403 auth error mentioning a
    # promo code stays auth.
    lowered_head = head.lower()
    if lowered_head.startswith(_KIND_LABELS["auth"]):
        return None
    body = _RENDERED_LABEL_PREFIX_RE.sub("", head, count=1)
    if body != head:
        match = _RADIENT_PROMO_PREFIX_RE.match(body)
        if match:
            return match.group(1).lower()
    return None


def is_radient_promo_error(error: BaseException | str) -> bool:
    """Whether ``error`` carries any Radient promotional-credit error code."""
    if isinstance(error, ProviderError):
        return (
            extract_radient_promo_code(
                error.status,
                error.message,
                error_code=error.error_code,
                provider=error.provider,
            )
            is not None
        )
    if isinstance(error, str):
        return _extract_promo_code_from_rendered_text(error) is not None
    return False


def is_radient_promo_billing_error(error: BaseException) -> bool:
    """Whether ``error`` is a non-retryable Radient promo billing notice (403/400)."""
    if not isinstance(error, ProviderError):
        return False
    code = extract_radient_promo_code(
        error.status, error.message, error_code=error.error_code, provider=error.provider
    )
    return code in RADIENT_PROMO_BILLING_CODES


def is_radient_promo_rate_limit_error(error: BaseException) -> bool:
    """Whether ``error`` is a Radient HTTP 429 promo cap (spend or concurrency)."""
    if not isinstance(error, ProviderError):
        return False
    code = extract_radient_promo_code(
        error.status, error.message, error_code=error.error_code, provider=error.provider
    )
    return code in RADIENT_PROMO_RATE_LIMIT_429_CODES


def is_radient_promo_spend_limit_error(error: BaseException) -> bool:
    """Whether ``error`` is Radient's HTTP 429 ``promo_spend_limit_reached`` cap."""
    if not isinstance(error, ProviderError):
        return False
    return (
        extract_radient_promo_code(
            error.status, error.message, error_code=error.error_code, provider=error.provider
        )
        == "promo_spend_limit_reached"
    )


def is_radient_promo_concurrency_limit_error(error: BaseException) -> bool:
    """Whether ``error`` is Radient's HTTP 429 ``promo_concurrency_limit`` cap."""
    if not isinstance(error, ProviderError):
        return False
    return (
        extract_radient_promo_code(
            error.status, error.message, error_code=error.error_code, provider=error.provider
        )
        == "promo_concurrency_limit"
    )


def is_auth_error(error: BaseException) -> bool:
    """401/403-class failures (bearer rejected or denied).

    Deliberately NOT ``kind == "auth"``: this is the rotation predicate, and a
    403 whose body says "quota exceeded" must still rotate to a sibling
    credential even though the user is told it is a quota problem.

    Exception: Radient promotional-credit billing 403s
    (``promo_verification_required``, ``promo_funded_account_required``) arrive
    on a VALID API key and are billing notices, never auth rejections.
    """
    if isinstance(error, ProviderError):
        if is_radient_promo_billing_error(error):
            return False
        return error.auth_error or error.status in (401, 403)
    return False


#: Providers whose auth failures are not fixed by replacing a single API key
#: (multi-method connections whose errors name their own remedy).
_NO_CREDENTIAL_UPDATE_HINT = frozenset({"bedrock"})


def auth_recovery_hint(provider: str | None) -> str:
    """The local remedies for an authentication failure, as one clause.

    A provider's auth error shows only the provider's own words ("invalid
    x-api-key"), which tells the user WHAT happened but not what THEY can do
    about it from here. This is the sentence to append: rotate the stored key or
    re-run the login. Named by provider when we know it (so the command is
    copy-pasteable), generic otherwise. The ``/login`` form is the TUI's; the
    shell forms work anywhere.
    """
    if provider in _NO_CREDENTIAL_UPDATE_HINT:
        # Bedrock auth errors already carry the method-specific remedy (`aws
        # sso login`, IAM permission, ...) and no `<PROVIDER>_API_KEY` exists
        # for it: offering `credential update <BEDROCK_API_KEY>` names a
        # variable nothing reads and is wrong advice for SSO/IAM failures.
        # The login flow is the one remedy that applies to every method.
        return (
            f"To fix: `/login {provider}` in the TUI, `local-operator login "
            f"{provider}` from a shell."
        )
    if provider:
        return (
            f"To fix: `/login {provider}` in the TUI, `local-operator login "
            f"{provider}` from a shell, or `local-operator credential update "
            f"<{provider.upper()}_API_KEY>` to replace the stored key."
        )
    return (
        "To fix: re-run `/login <provider>` in the TUI, `local-operator login "
        "<provider>` from a shell, or `local-operator credential update <KEY>`."
    )


def append_auth_recovery(rendered_error: str, provider: str | None) -> str:
    """Append :func:`auth_recovery_hint` to an auth-classified rendered error.

    Gated on the rendered form starting with the auth label, so a quota 403
    (which reads "rate limit or quota exceeded" — a login cannot fix it) is left
    alone. The rendered string is what the UI already holds, matching the
    ``is_image_rejection`` string-form convention rather than requiring the
    original exception at the display site.
    """
    if not is_rendered_auth_error(rendered_error):
        return rendered_error
    return f"{rendered_error}\n{auth_recovery_hint(provider)}"


def is_rendered_auth_error(rendered_error: str) -> bool:
    """Whether a RENDERED error string is the auth kind.

    The one sanctioned way to read a kind back out of text: the failover
    module itself put ``_KIND_LABELS["auth"]`` at the front of every auth-kind
    error it rendered, so the prefix is its own statement rather than a guess
    about a provider's wording. This is the predicate :func:`append_auth_recovery`
    already applied inline; it is named so a second caller (the subagent
    runner, deciding whether a pinned child died of access) shares it instead
    of re-deriving the prefix and drifting from it.
    """
    return bool(rendered_error) and rendered_error.lower().startswith(_KIND_LABELS["auth"])


def is_rendered_out_of_credits_error(rendered_error: str) -> bool:
    """Whether a RENDERED error string is the out-of-credits (HTTP 402) refusal.

    The sibling of :func:`is_rendered_auth_error`, for the same reason: the
    display layers hold the rendered text, not the exception, and this module is
    the only writer of the label, so the prefix is its own statement rather than
    a guess about a provider's wording.

    The LEGACY rendering of the same failure also counts: before the 402 got
    its own label it read ``rate limit or quota exceeded (HTTP 402): ...``, and
    a runtime older than this one can still hand its rendered error to a newer
    display layer (a follower attached to an older owner). The quota label is
    only accepted together with the ``(HTTP 402`` fact, so a 429 never matches.
    """
    if not rendered_error:
        return False
    lowered = rendered_error.lower()
    return lowered.startswith(_OUT_OF_CREDITS_LABEL) or lowered.startswith(
        f"{_KIND_LABELS['quota']} (http 402"
    )


def is_rendered_billing_error(rendered_error: str) -> bool:
    """Whether a RENDERED error string carries a Radient promo billing code prefix."""
    if not rendered_error:
        return False
    head = _PROVENANCE_PREFIX_RE.sub("", rendered_error.strip(), count=1)
    return bool(_RADIENT_PROMO_BILLING_PREFIX_RE.match(head))


def is_usage_limit_error(error: BaseException) -> bool:
    """429 or provider-reported quota/rate exhaustion, agreeing with a TYPED kind.

    Where the raiser stated the kind outright (``ProviderError(kind=...)``),
    the verdict follows it rather than re-reading status and text:

    - a typed non-quota kind is never a usage limit. A transport wrap's text is
      the exception's (``ValueError('insufficient data in chunk')``), and a
      wrapper's is lop's own sentence, so neither is evidence about a quota;
    - a typed ``quota`` kind is one, whatever its status says -- Bedrock types
      ``ServiceQuotaExceededException`` on an HTTP 400 (PR #5053 review M-1:
      without this the walk retried an exhausted account 11 times per key),
      and a wrapper that re-worded a provider's rate-limit verdict keeps it --
      EXCEPT a 402, which stays out for the sticky-credential reason
      :func:`_is_usage_limit` gives (a spent balance does not reopen).

    An untyped error is read from its fields by :func:`_is_usage_limit`.
    """
    if not isinstance(error, ProviderError):
        return False
    fields = _is_usage_limit(
        error.status, error.message, error_code=error.error_code, provider=error.provider
    )
    if not error._explicit_kind:
        return fields
    if error.kind != "quota":
        return False
    return fields or error.status != 402


def is_timeout_error(error: BaseException) -> bool:
    """The request or the stream ran out of time (408/504, or a timeout
    exception the driver wrapped). Retryable: the next attempt may be served
    by a healthy node."""
    return classify_provider_error(error) == "timeout"


def is_transient_error(error: BaseException) -> bool:
    """Worth trying again UNCHANGED — 5xx, a dropped connection, a stalled
    stream, a timeout.

    Excludes quota (a wait, not a blip — retrying it immediately burns the
    quota that is already gone), auth (no retry can mint a valid bearer) and
    a refused request (the same bytes get the same answer). Those three are
    the errors that must NOT be retried, and this is the one place that says so.
    """
    return classify_provider_error(error) in ("transient", "timeout")


def is_mid_stream_connectivity_loss(error: BaseException) -> bool:
    """The link died AFTER the answer started — a turn worth CONTINUING.

    The mid-stream sibling of :func:`is_connectivity_loss`, and deliberately a
    second predicate rather than a widening of the first. The two are asked at
    different moments, about different evidence, to decide different things,
    and merging them would break both:

    - :func:`is_connectivity_loss` is asked BEFORE any byte was forwarded, to
      choose a patient minutes-long backoff over a fast retry-and-rotate. Its
      markers are pre-connection facts (a name that would not resolve, a route
      that did not exist), and they must stay that way: a provider that is
      genuinely broken has to keep the fast retry AND the fallback walk that
      routes around it. Handing it the ~9-minute patient wait while suppressing
      rotation would turn one sick provider into a stalled session.
    - This predicate is asked only once deltas have ALREADY reached the user,
      to decide whether the interrupted turn may be resumed. Bytes having
      flowed is the whole of the difference: the name resolved, the route
      existed, and the provider accepted the request and began answering, so a
      transport death *now* is far more likely to be the local link than the
      provider. That is an inference the pre-connect caller cannot make and
      must not inherit.

    Concretely, the exception families are disjoint. A mid-body TCP RST raises
    ``httpx.ReadError`` (routinely with an EMPTY message), a truncated chunked
    body raises ``RemoteProtocolError``, a silent link drop trips the stall
    watchdog's ``ReadTimeout`` — none of which can carry a DNS or route marker,
    which is why the pre-connect list classifies every one of them ``False``.

    ``status`` must still be absent, and that guard is doing real work here: a
    provider that answered — with an HTTP status, or with an in-band error
    chunk carrying one — reported its OWN failure, and replaying that turn
    would re-bill it while hiding a failure the user needs to see. Only a
    STATUS-LESS transport death qualifies.
    """
    if isinstance(error, ProviderError):
        if error.status is not None:
            return False
        # A provider that ANSWERED must not be able to talk its way into this
        # branch with its own prose. `wrap_transport_error` is the only writer
        # of a status-less transport failure, and it stamps this flag; an error
        # parsed out of a provider's error CHUNK never has it, however much its
        # message sounds like a socket failure (see `ProviderError.transport`).
        if not error.transport:
            return False
        # Only the NAME position counts — see the marker tuple.
        return error.message.lower().startswith(_MID_STREAM_TRANSPORT_LOSS_NAMES)
    return isinstance(error, _MID_STREAM_TRANSPORT_LOSS_CLASSES)


def is_aggregator_upstream_stream_failure(error: BaseException, provider: str | None) -> bool:
    """An AGGREGATOR's in-band, mid-stream report that an UPSTREAM host died.

    The third member of the family that decides whether an interrupted turn may
    be CONTINUED, and the one that exists because an aggregator is a GATEWAY
    rather than a provider. For a first-party provider the rule is — correctly —
    that a 5xx means the provider DID answer and replaying the turn would hide a
    failure the user needs to see. For a gateway whose in-band 5xx describes an
    UPSTREAM host dying, re-issuing the turn is exactly the remediation: the
    gateway has already accepted the request, answered 200 and begun streaming,
    so it routes the next attempt to another of its hosts — which is the
    failover the operator expects, and precisely what was lost when the sentinel
    pass above died holding 13 minutes of work.

    THE PROVIDER GATE carries as much weight as the error shape, so both are
    required. The identity is a fact only the driver holds (it parses the
    selector), which is why this predicate takes it rather than trying to infer
    it from the message. Believing the shape alone would widen the rule for
    first-party providers, where there is no sibling host to re-route to and the
    same words describe the provider's own service failing — a case whose
    current terminal behaviour is exactly what the loop's continuation budget
    was written to protect.

    The status gate keeps every REFUSAL terminal. A 4xx is the gateway
    answering about OUR request — a bad model slug, a bad field, auth, quota,
    moderation — and it is deterministic in its bytes, so re-asking earns the
    same answer while spending the turn's continuation budget. The only
    status-less exception is Radient's relayed HTTP/2 body-read failure: the
    SSE parser must positively identify it before non-HTTP codes and other
    wire fields are lost.

    A 5xx qualifies on EITHER of two kinds of evidence, and the second exists
    because the first cannot cover the incident's whole class:

    - the routing/transport WORDING in
      :data:`_AGGREGATOR_UPSTREAM_STREAM_FAILURE_MARKERS`, when the upstream
      host said something the markers recognise; or
    - the relay ENVELOPE's own sentence (``clients.RELAY_ENVELOPE_MARKER``),
      which is the gateway saying it is passing on an upstream provider's
      failure. That is PROVENANCE rather than wording, so it stands however
      opaque or unfamiliar the upstream host's body was — the case that stayed
      terminal while every fixture started from the marker-bearing body, i.e.
      the same incident waiting to happen again on a bare ``"ERROR"``.

    Two shapes keep the pre-fix behaviour, recorded as decisions rather than
    leftovers:

    - a 5xx carrying NEITHER evidence; and
    - ``503: no available model for this request``, a capacity/routing
      condition. A re-issue could genuinely route around it, so admitting it is
      arguable — but it makes no claim that anything DIED, and reading a routing
      report out of it would be inferring the gateway's mood rather than its
      words. Terminal costs the pre-existing behaviour (the operator reads the
      gateway's own diagnostic); admitting it would spend the continuation
      budget on what may be a property of the request's routing preferences.
    """
    if provider is None or not isinstance(error, ProviderError):
        return False
    # Imported at call time, like the sibling helpers in this module: `registry`
    # is a heavier module and this sits on the stream path.
    from local_operator.providers.registry import AGGREGATOR_PROVIDERS

    if provider not in AGGREGATOR_PROVIDERS:
        return False
    if error.status is None:
        return provider in {"radient", "radient-key"} and error.in_band_h2_body_read_failure
    if error.status < 500:
        return False
    # Imported at call time for the same reason as `registry` above: `clients`
    # imports THIS module at module scope for `ProviderError`, so the reverse
    # edge is deliberately taken late, from a frame that only runs once both
    # modules are loaded.
    from local_operator.providers.clients import RELAY_ENVELOPE_MARKER

    lowered = error.message.lower()
    if any(marker in lowered for marker in _AGGREGATOR_UPSTREAM_STREAM_FAILURE_MARKERS):
        return True
    # The envelope is the second kind of evidence: the gateway's own sentence
    # saying it is relaying an UPSTREAM provider's failure. Sourced from the
    # module that mints it rather than re-spelled here, because two copies of
    # the wording would drift into disagreeing about what a relay looks like.
    return RELAY_ENVELOPE_MARKER in lowered


def _mark_mid_stream_connectivity(error: ProviderError, *, provider: str | None = None) -> None:
    """Upgrade ``connectivity_loss`` on an error raised AFTER deltas were sent.

    Called from the two ``forwarded_any`` raise sites in
    :func:`stream_with_failover`, and only from there, because "bytes already
    reached the caller" is the fact the classification turns on and the driver
    is the only frame that holds it. Doing it here rather than in
    ``ProviderError.__init__`` is what keeps the pre-connect classifier honest:
    the same ``ReadError`` seen BEFORE any delta stays an ordinary transient
    and keeps its fast retry and its fallback walk.

    Two families qualify, and the flag means the same thing for both: the
    provider call was cut off mid-stream in a way that re-issuing the REMAINDER
    repairs, so the loop must continue the turn rather than end it.

    * :func:`is_mid_stream_connectivity_loss` — a status-less transport death.
    * :func:`is_aggregator_upstream_stream_failure` — a gateway reporting its
      own upstream host dying in band. ``provider`` is the selector's provider,
      passed in by the driver because the predicate needs the identity and this
      helper cannot recover it from the error. Only the forwarded-any
      ``ProviderError`` arm passes it: that is the arm an aggregator's IN-BAND
      report arrives on. The transport arm calls this bare: a local transport
      exception is not an in-band gateway report.

    Never clears the flag — a pre-connect connectivity loss that somehow
    surfaces here is still one. Only ever an upgrade.
    """
    if is_mid_stream_connectivity_loss(error) or is_aggregator_upstream_stream_failure(
        error, provider
    ):
        error.connectivity_loss = True


def _transport_chain(error: BaseException) -> Iterator[BaseException]:
    """Every exception reachable from ``error`` through the standard chain.

    WHY the chain, and not just the exception in hand: anyio reports a failed
    ``connect_tcp`` as ``OSError("All connection attempts failed")``
    (``anyio/_core/_sockets.py``), a sentence that carries **no errno** — the
    whole of the evidence sits one hop away, on the exception it was raised
    ``from``. That ``OSError`` is wrapped twice more before it reaches us
    (httpcore's ``ConnectError``, then httpx's), so ``ProviderError.message``
    is, for a real offline laptop AND for a real refused connection alike,
    exactly ``"ConnectError: All connection attempts failed"``. Reading only
    the top level cannot tell those apart, and did not: a machine that could
    not open any socket at all classified as an ordinary transient and got the
    3-attempt fast budget, which is the 2026-09-15 incident this fixes.

    Both links are walked because the layers above use both interchangeably.
    anyio raises with ``from`` (``__cause__``) while httpcore's
    ``map_exceptions`` reaches the same ``OSError`` through ``__context__``; a
    real chain measured on this machine is
    ``httpx.ConnectError --cause--> httpcore.ConnectError --context-->
    OSError("All connection attempts failed") --cause--> OSError(49, ...)``.
    Skipping either link would leave a shape that looks identical to the
    offline case classified as transient. That is a considered difference from
    the MCP transport renderer, which walks ONLY ``__cause__`` (agent review
    R1-6): that one puts the first network-ish exception it finds into a
    USER-VISIBLE sentence ("cannot resolve <host>"), where a stale neighbour
    would print a wrong diagnosis, while here the walk only decides which
    BUDGET a failure gets and a wrong answer is a longer wait. The errno the
    incident turns on is under a ``__context__`` hop, so excluding it would
    leave the real failure exactly as misclassified as before this change.

    ``BaseExceptionGroup`` members are unwound because a multi-address connect
    reports one failure per address family — a genuinely offline machine yields
    a group of ``ENETUNREACH``/``EADDRNOTAVAIL``, and so does a reachable host
    whose v6 route happens to be missing. Which of the two it is can only be
    decided by looking inside. ``id()`` memoisation is what makes a cyclic or
    self-referential chain terminate instead of spinning.

    ``__context__`` IS the interpreter's IMPLICIT link, so this walk can reach
    an exception that has nothing to do with the failure: any exception raised
    inside an unrelated ``except`` block inherits its handler's as ``__context__``.
    Nothing today is affected, and one constraint keeps it that way — every
    caller hands the classifier the exception the client ACTUALLY raised
    (``wrap_transport_error`` is passed the ``exc`` of the ``except`` it is
    called from, and passes that one on), so the chain walked is this failure's
    own. A future caller that wraps an error it merely happened to be holding
    inside an unrelated handler would be reading that neighbour's evidence as
    this failure's. That is the reason the walk is not offered as a general
    "what went wrong" utility.
    """
    seen: set[int] = set()
    stack: list[BaseException] = [error]
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        yield node
        if isinstance(node, BaseExceptionGroup):
            stack.extend(node.exceptions)
        if node.__cause__ is not None:
            stack.append(node.__cause__)
        if node.__context__ is not None:
            stack.append(node.__context__)


def _evidence_text(node: BaseException) -> str:
    """The lowercased text ONE chain node contributes as evidence.

    A :class:`ProviderError` contributes its ``message`` — the provider's own
    words behind the wrapped class name (``"<ClassName>: <detail>"``, see
    :func:`wrap_transport_error`) — rather than ``str()``, which would prepend
    the kind label the harness itself wrote (``"transient provider error: ..."``).
    Running harness-authored words back through a classifier is how this file
    has already misdiagnosed its own bugs once (see :func:`wrap_transport_error`
    on ``KeyError('usage')`` reading as quota exhaustion), so the label is kept
    out of the haystack here as well.
    """
    if isinstance(node, ProviderError):
        return node.message.lower()
    return f"{type(node).__name__}: {node}".lower()


def _is_connect_class(node: BaseException) -> bool:
    """Did our own client fail to ESTABLISH the connection?

    True for ``httpx.ConnectError`` and for httpcore's ``ConnectError`` under
    it, matched by MRO NAME rather than by importing httpcore: what matters is
    what the failure WAS, not which library happens to build it, and a
    subclass or a vendored copy must not slip past. ``ConnectTimeout`` is
    deliberately NOT here — a connect that timed out is its own kind
    (``kind="timeout"``), with its own budget.

    The second arm covers the same failure after :func:`wrap_transport_error`
    has flattened it: that message is built as ``"<ClassName>: <detail>"``, so
    a ``ProviderError`` wrapped from a connect failure still names the class in
    its first token. It keeps clients that build their own connectivity error
    (rather than letting :func:`wrap_transport_error` do it) classifying as
    before.
    """
    if any(cls.__name__ == "ConnectError" for cls in type(node).__mro__):
        return True
    return isinstance(node, ProviderError) and node.message.split(":", 1)[0].strip() == (
        "ConnectError"
    )


def _is_destination_reached(node: BaseException) -> bool:
    """Did this node prove the DESTINATION answered, whatever else it says?

    Two pieces of evidence refute "this machine has no network at all", and
    both mean the far end was reached:

    - A REFUSAL (``ConnectionRefusedError``, errno ``ECONNREFUSED``, or the
      wordings in :data:`_DESTINATION_REACHED_MARKERS`): a TCP RST from the
      destination. An offline machine cannot even resolve or route to a host,
      so it never produces one. This is the exclusion the marker tuple's
      docstring defends — a genuinely-down LOCAL provider (ollama, LM Studio, a
      localhost proxy) must keep its fast retry and its fallback walk instead
      of being parked for the patient budget.
    - A TLS handshake failure (``ssl.SSLError``): the TCP connection was
      ESTABLISHED before the handshake began, so the host was reached and the
      problem is a certificate or a protocol, never a missing network. Without
      this the fallback below would newly park a broken-certificate session for
      minutes, which is the kind of silent regression a classifier rewrite is
      most likely to leave behind.

    Checked ahead of the offline evidence, and it WINS: a v6 ``ENETUNREACH``
    beside a v4 ``ECONNREFUSED`` in one group means one address family has no
    route, not that the box is offline.
    """
    if isinstance(node, (ConnectionRefusedError, ssl.SSLError)):
        return True
    if getattr(node, "errno", None) in _DESTINATION_REACHED_ERRNOS:
        return True
    lowered = _evidence_text(node)
    return any(marker in lowered for marker in _DESTINATION_REACHED_MARKERS)


def _carries_machine_only_evidence(node: BaseException) -> bool:
    """Does this node state a failure no DESTINATION can cause?

    Resolution failures, ``EADDRNOTAVAIL`` and ``ENETDOWN`` are about this
    machine and nothing else, so they are sufficient wherever they appear — see
    :data:`_MACHINE_ONLY_MARKERS` / :data:`_MACHINE_ONLY_ERRNOS`.
    """
    if getattr(node, "errno", None) in _MACHINE_ONLY_ERRNOS:
        return True
    text = _evidence_text(node)
    return any(marker in text for marker in _MACHINE_ONLY_MARKERS)


def _carries_route_evidence(node: BaseException) -> bool:
    """Does this node state a ROUTE failure — machine, or one address?

    Deliberately a separate question from the one above: this evidence is
    ambiguous, and :func:`is_connectivity_loss` decides whether anything
    corroborates it. See :data:`_ROUTE_EVIDENCE_MARKERS`.
    """
    if getattr(node, "errno", None) in _ROUTE_EVIDENCE_ERRNOS:
        return True
    text = _evidence_text(node)
    return any(marker in text for marker in _ROUTE_EVIDENCE_MARKERS)


def is_connectivity_loss(error: BaseException) -> bool:
    """The MACHINE is offline — DNS/route/socket-connect failed before any HTTP.

    A narrow refinement of :func:`is_transient_error`, not a replacement: a
    connectivity loss IS transient (it heals on its own), but it is the specific
    transient that means *no provider was reached at all*, so unlike a 5xx the
    right response is a patient minutes-long wait rather than a fast retry-then-
    rotate. It exists for the close-laptop / change-location / reconnect-wifi
    cycle, which takes several minutes — longer than the ordinary ~80s transport
    budget — during which every provider and every credential is equally
    unreachable and rotation buys nothing.

    THE EVIDENCE IS THE WHOLE CHAIN, not one exception's text. It is gathered
    from every node :func:`_transport_chain` reaches — the exception itself, its
    ``__cause__``/``__context__`` links, and the members of any
    ``BaseExceptionGroup`` — and it is read three ways: the marker wordings
    below, the ``errno`` an ``OSError`` states exactly, and the class of the
    failure. That is what lets the two cases the incident could not tell apart
    be told apart: a machine with no usable source address raises
    ``EADDRNOTAVAIL`` on the chain under a sentence that says nothing, while a
    refused connection raises ``ECONNREFUSED`` in the same place.

    THE HONEST RULE FOR A SILENT CHAIN. A connect-class failure
    (:func:`_is_connect_class`) that yields no other readable evidence, no HTTP
    status and no sign the destination answered is classified as a connectivity
    loss. The reasoning is a negative one: at that point our own client could
    not open a socket, and the only alternative explanation it could have
    produced — a refusal, or a TLS failure — leaves evidence this walk would
    have seen. What remains is the machine. The alternative, returning ``False``
    on silence, is what the incident did, and the cost of it is worse than the
    cost of being wrong here: the failure it discards is the one that heals by
    itself within seconds, while a false positive on a genuinely broken
    CERTIFICATE is already excluded above and a false positive on a refusal is
    excluded by the veto.

    ROUTE EVIDENCE IS NOT SILENCE, AND NOT ENOUGH ON ITS OWN. A route error on
    the chain means the walk DID find an explanation, which is why it never
    reaches the fallback above — but that explanation is ambiguous ("this machine
    has no route" or "this one address is not routable from here"), so it is
    believed only where something corroborates it: in the failure's own text, or
    beside anyio's multi-address group. A lone route error reached by unwinding
    stays on the fast path it had before this change, because its remedy is the
    fallback walk, and parking that target for minutes instead was measured as a
    regression (agent review R1-3).

    Deliberately NOT gated on ``ProviderError.transport`` (provenance), unlike
    :func:`is_mid_stream_connectivity_loss`: this predicate only chooses a
    BACKOFF on that path, where believing a provider that narrates its own
    upstream trouble merely means waiting patiently, and the constructor gates
    the control-flow flag on provenance separately. See the ``KNOWN IMPRECISION``
    note on the mid-stream predicate for the split.

    Read from the same lowercased ``class name + detail`` haystack
    :func:`wrap_transport_error` builds, so it works both on the wrapped
    :class:`ProviderError` (whose ``message`` is ``"<ClassName>: <detail>"``)
    and on a raw exception a caller has in hand. Deliberately NOT gated on
    ``kind``: :func:`wrap_transport_error` keeps these ``kind="transient"``
    because "transient provider error" is the right frame for the user, so the
    class/errno text is the only signal that separates them from a 5xx.

    KNOWN IMPRECISION, deliberately left alone here. The ``status is None``
    guard means "no HTTP response", but an in-band error CHUNK on an HTTP 200
    stream also has no status (``_ANTHROPIC_ERROR_STATUS`` returns ``None`` for
    an unknown type), so a provider narrating its OWN upstream trouble —
    ``{"type": "upstream_error", "message": "upstream: network is unreachable
    at edge"}`` — matches these markers and classifies as this machine being
    offline. The consequence HERE is benign and arguably right: the caller
    waits patiently instead of hammering a provider whose upstream is down, and
    a provider that keeps saying it eventually exhausts the patient budget.

    It is NOT benign for a control-flow decision, which is why
    :func:`is_mid_stream_connectivity_loss` — the predicate that decides whether
    to CONTINUE an interrupted turn — additionally requires
    ``ProviderError.transport``, i.e. that our own client raised the failure
    rather than a provider having described one. Tightening this function the
    same way would change the patient-backoff behaviour of every existing
    caller, which is out of scope for the mid-stream fix that needed it.
    """
    # A real HTTP response means a provider WAS reached, so it is a 5xx/timeout,
    # never a connectivity loss — whatever the chain below it looks like.
    if isinstance(error, ProviderError) and error.status is not None:
        return False
    machine_only = False
    route_evidence = False
    multi_address = False
    connect_class = False
    # The failure's OWN account — the exception handed to us, or the message a
    # ProviderError was built from. Route evidence HERE is what this module has
    # always read (and what its docstring promises); the same wording reached by
    # unwinding is held to a stricter standard. See the tuples.
    route_in_own_account = _carries_route_evidence(error)
    for node in _transport_chain(error):
        if _is_destination_reached(node):
            return False
        if _is_connect_class(node):
            connect_class = True
        if isinstance(node, BaseExceptionGroup):
            # anyio's shape for a dial that tried MORE THAN ONE address
            # (`oserrors[0] if len(oserrors) == 1 else ExceptionGroup(...)`), so
            # its presence is the multi-address corroboration route evidence
            # needs — every address of the name failed to route.
            multi_address = True
        if _carries_machine_only_evidence(node):
            machine_only = True
        if _carries_route_evidence(node):
            route_evidence = True
    if machine_only:
        return True
    if route_evidence:
        return route_in_own_account or multi_address
    # ``connect_class`` alone: see THE HONEST RULE FOR A SILENT CHAIN above for
    # why silence is a verdict here rather than a shrug.
    return connect_class


def is_invalidated_credential_error(error: BaseException) -> bool:
    """The credential was EXPLICITLY revoked by the IdP — soft-delete worthy.

    Narrow on purpose (PR-03): only true invalidation signals qualify —
    anthropic ``invalid_request_error`` + ``revoked``, openai
    ``token_revoked``/``invalid_grant``, or a generic ``revoked`` /
    ``invalid_grant`` payload. An ordinary expired-token 401 is NOT
    invalidated: it goes through the refresh step (b) and the row stays
    enabled. Generic "invalid"/"unauthorized"/"expired" 401s never
    soft-delete.
    """
    if not isinstance(error, ProviderError):
        return False
    if error.status != 401:
        return False
    lowered = error.message.lower()
    if "invalid_grant" in lowered or "token_revoked" in lowered:
        return True
    # anthropic surfaces revocation as invalid_request_error + "revoked";
    # "revoked" alone is the generic marker both shapes share.
    return "revoked" in lowered


def is_rotation_eligible(error: BaseException) -> bool:
    """Whether credential rotation may act on this failure at all.

    ONE definition, because two callers MUST agree on it: the ordinary turn's
    rotation, and the isolated errand's single permitted extra attempt — an
    errand has to recover exactly where its turn does, and nowhere else.

    The set is the turn's own: a retryable failure (5xx/429/transport — the
    account may simply not be the one that should serve this), an outright
    auth error, or a bare 401/403. A request the provider READ and refused
    (``kind == "request"``: a 4xx that is not auth/quota/timeout) is
    DETERMINISTIC in its bytes — the same request fails identically on every
    other account — so it is not here, and nothing rotates on it. Promotional
    billing/verification refusals (``kind == "billing"``, e.g. Radient 403
    ``promo_verification_required`` / ``promo_funded_account_required`` or 400
    ``promo_request_*``) are likewise non-rotatable: the bearer is valid and
    rotating/refreshing credentials cannot resolve the billing notice.
    """
    if not isinstance(error, ProviderError):
        return False
    if (
        is_radient_promo_billing_error(error)
        or is_radient_promo_rate_limit_error(error)
        or (error.kind in ("request", "billing") and not error.auth_error and not error.retryable)
    ):
        # A raiser that EXPLICITLY classified a 403 as a request/billing refusal
        # (Bedrock's per-model access denial, or Radient's promo billing 403s)
        # is saying the bearer itself is valid. Radient promo 429 caps
        # (``promo_spend_limit_reached``, ``promo_concurrency_limit``) are
        # likewise same-credential-only: rotating to a sibling blocks a valid
        # credential in ``auth_credential_blocks`` and retries immediately
        # before the advertised reset window. A 403 constructed without an
        # explicit kind or Radient promo code still derives ``kind="auth"``.
        return False
    return error.retryable or error.auth_error or error.status in (401, 403)


def is_direct_credential_rotation_error(error: BaseException) -> bool:
    """Skip the refresh-same-account step for these: refreshing a
    valid-but-denied token cannot help, so rotate through the pool.

    402 is listed explicitly rather than through :func:`is_usage_limit_error`,
    which deliberately excludes it: a refreshed token still has no credits, so
    the refresh step is as pointless here as for a 403 — but a spent balance is
    not a window that reopens, so the credential must not keep its sticky place.

    Server-side failures (5xx, including Anthropic's 529 ``overloaded_error``,
    and transport timeouts) are here too. A refresh cannot fix the PROVIDER
    being overloaded, so the refresh step is equally pointless, and the sticky
    credential is not at fault so it keeps its place — that is exactly the
    contract this predicate expresses.

    The same answer decides which errors may cycle EVERY sibling rather than
    switching once and stopping. The ``legacy_auth_switch_used`` cap in
    :class:`AuthRetryKeyState` exists for the ordinary-401 case, where a second,
    third and fourth bearer are all equally likely to be rejected and cycling
    them only delays a login prompt the user has to answer anyway. That is the
    wrong rule for a pool of accounts that fail INDEPENDENTLY: with four
    Anthropic accounts and a 529 storm the cap stopped after the second account
    and reported the turn dead while two healthy accounts were never asked --
    the reported failure. Quota is the same story, since one account's spent
    weekly window says nothing about the other three. So exhaustion, payment,
    permission and server-side faults may walk the whole pool; only an ordinary
    401 keeps the single-switch cap.
    """
    if not isinstance(error, ProviderError):
        return False
    if is_radient_promo_billing_error(error) or is_radient_promo_rate_limit_error(error):
        return False
    return (
        is_usage_limit_error(error) or error.status in (402, 403) or is_server_side_failure(error)
    )


def is_server_side_failure(error: BaseException) -> bool:
    """The PROVIDER failed, not the credential: 5xx, or a timeout/transport blip.

    Kept separate from :func:`is_usage_limit_error` because the two want
    opposite blocking behaviour — a quota error blocks the credential for the
    reset window, while an overloaded provider must not get four credentials
    blocked for a fault none of them caused. ``AuthStore.rotate_sibling``
    deprioritises instead of blocking on the strength of this predicate.
    """
    if not isinstance(error, ProviderError):
        return False
    if error.kind in ("timeout", "transient"):
        return True
    return error.status is not None and error.status >= 500


def retry_after_ms_from_error(error: BaseException) -> int | None:
    if isinstance(error, ProviderError):
        return error.retry_after_ms
    return None


#: How much a failure tells the USER, which is what decides who owns the
#: reported-error slot when several attempts fail. The reported frame
#: ``✕ HTTP 404:`` was a real 429 quota exhaustion on the requested model,
#: overwritten by a bare 404 from a fallback selector the account cannot
#: serve — last-wins reported the least informative failure of the set.
_KIND_DIAGNOSTIC_RANK: dict[str, int] = {
    "billing": 5,  # names an actionable billing/verification or promo policy refusal
    "quota": 5,  # names the user's actual problem AND when it clears
    "auth": 4,  # names a credential they have to fix
    "request": 3,  # names something wrong with the request itself
    "timeout": 2,
    "transient": 2,
    "unknown": 1,
    "aborted": 0,  # they already know; never worth reporting over a real failure
}


def _attribute_failure(
    error: ProviderError, target: "FallbackTarget", primary_selector: str
) -> ProviderError:
    """Stamp WHICH target produced ``error``, and what it failed over from.

    Called at every point the walk turns "an exception" into "a failure of
    this target" — ``record()`` for the errors that compete for the reported
    slot, and the transport wrap for the errors that are re-raised directly.
    One helper rather than four inline assignments because the THREE facts
    have to agree: a stale ``provider``/``model`` beside a fresh
    ``failover_from`` would render a sentence that names the wrong pair.

    ``failover_from`` is empty when this IS the selection: there was no
    failover to narrate, and saying "failed on X after failing over from X"
    would be noise in the one case a reader least needs it.
    """
    provider, _, model_id = target.selector.partition("/")
    had_provider = bool(error.provider)
    error.provider = provider
    error.model = model_id
    error.failover_from = "" if target.selector == primary_selector else primary_selector
    if not had_provider and is_radient_provider(provider):
        error._reclassify_for_radient_provider()
    return error


def _note_attempt_failure(
    ledger: "_AttemptLedger | None", error: ProviderError, *, events_seen: bool
) -> None:
    """Stamp ``error`` as one dispatched request's failure and remember it as the last."""
    from local_operator.providers.failure_evidence import stamp_attempt

    stamp_attempt(error, events_seen=events_seen)
    if ledger is not None:
        ledger.last = error


def error_report_score(error: ProviderError, *, primary: bool) -> int:
    """Rank a failure for the reported-error slot; higher wins.

    The PRIMARY selector dominates every fallback: the user asked for that
    model, so its failure is the news of the turn, and a fallback's failure is
    a problem with the configured chain (logged, and reported only when the
    primary never failed at all).
    """
    return (10 if primary else 0) + _KIND_DIAGNOSTIC_RANK.get(error.kind, 1)


# ---------------------------------------------------------------------------
# Tier 1 — a/b/c credential rotation
# ---------------------------------------------------------------------------

AUTH_RETRY_MAX_ATTEMPTS = 64


@dataclasses.dataclass
class ApiKeyResolveContext:
    """What the resolver needs to pick a key: ``error is None`` ⇒ initial
    resolve; ``last_chance`` ⇒ rotate to a sibling credential."""

    last_chance: bool
    error: BaseException | None = None
    previous_key: str | None = None


ApiKeyResolver = Callable[[ApiKeyResolveContext], Awaitable[str | None] | str | None]


@dataclasses.dataclass
class AuthRetryKeyState:
    """Mutable rotation state shared across attempts for one request.

    ``legacy_auth_switch_used`` carries the legacy auth-switch semantics: an
    ORDINARY 401 gets exactly one refresh-same-account plus one sibling
    switch, then rotation is exhausted. Usage-limit/403 errors skip the
    refresh step and may cycle every distinct sibling instead.
    """

    #: Every DISTINCT bearer rotation has returned for this request. Also the
    #: retry budget's evidence that rotation happened at all: see
    #: :func:`_request_has_rotated`.
    attempted_keys: set[str] = dataclasses.field(default_factory=set)
    last_key: str | None = None
    refreshed_current: bool = False
    legacy_auth_switch_used: bool = False
    attempts: int = 0


async def _call_resolver(resolver: ApiKeyResolver, ctx: ApiKeyResolveContext) -> str | None:
    """Call a resolver that may be sync or async and normalise the result."""
    result = resolver(ctx)
    if inspect.isawaitable(result):
        return await result
    return result


async def resolve_next_key(
    state: AuthRetryKeyState,
    resolver: ApiKeyResolver,
    error: BaseException | None = None,
    *,
    signal: AbortSignal | None = None,
) -> str | None:
    """Next key to try, or ``None`` when rotation is exhausted.

    - ``error is None`` → (a) initial resolve (cheap, cached token OK).
    - ``error`` → (b) force-refresh the same account, then (c) rotate to a
      sibling — except 403/usage-limit skip (b) entirely.

    Termination: key already attempted, ≥64 attempts, resolver gives up, the
    signal aborted, or — for an ordinary 401 — the single refresh + single
    sibling switch (``legacy_auth_switch_used``) has been spent.
    """
    if signal is not None and signal.aborted:
        return None
    if state.attempts >= AUTH_RETRY_MAX_ATTEMPTS:
        return None
    state.attempts += 1

    async def _accept(key: str | None) -> str | None:
        if key is None or key in state.attempted_keys:
            return None
        state.attempted_keys.add(key)
        state.last_key = key
        return key

    if error is None:
        return await _accept(
            await _call_resolver(resolver, ApiKeyResolveContext(last_chance=False))
        )

    direct_rotation = is_direct_credential_rotation_error(error)
    # Ordinary 401: one refresh + one sibling switch, then stop
    # (legacyAuthSwitchUsed). Usage-limit/403 may keep cycling siblings.
    if not direct_rotation and state.legacy_auth_switch_used:
        return None

    # (b) Force-refresh the same account — skipped for valid-but-denied errors.
    if not state.refreshed_current and not direct_rotation:
        state.refreshed_current = True
        key = await _accept(
            await _call_resolver(
                resolver,
                ApiKeyResolveContext(last_chance=False, error=error, previous_key=state.last_key),
            )
        )
        if key is not None:
            return key

    # (c) Rotate to a sibling credential.
    if not direct_rotation:
        state.legacy_auth_switch_used = True
    return await _accept(
        await _call_resolver(
            resolver,
            ApiKeyResolveContext(last_chance=True, error=error, previous_key=state.last_key),
        )
    )


# ---------------------------------------------------------------------------
# Tier 2 — model fallback chains
# ---------------------------------------------------------------------------

#: Config problems are reported to the LOG, never the terminal: this module runs
#: under a full-screen TUI that owns stderr.
logger = logging.getLogger("local_operator.providers.failover")

DEFAULT_CHAIN_KEY = "default"
#: Re-exported from ``model.effort`` (a leaf module) rather than defined here:
#: ``settings_io`` validates a chain hop's effort at config-write time and
#: must not pull this module's module-level ``httpx`` import onto the TUI
#: startup path to do it (F9 — ``test_import_graph.py`` pins that path).
#: Fixed depths use ``SUPPORTED_EFFORTS``; chain parsers/validators instead
#: use ``FALLBACK_EFFORTS`` so explicit reset sentinels stay distinct.

#: The fixed depth vocabulary as an ordinal ladder, for anything a person READS.
#: ``auto`` is appended separately in chain diagnostics, never ranked here.
#: ``sorted()`` puts ``max`` between ``low`` and ``medium`` and sits ``minimal``
#: next to it - the two opposite ends of the scale, adjacent - which reads as
#: noise to someone who already knows the ladder from ``/effort`` (design round
#: 28).
#:
#: ``none`` is absent because :data:`SUPPORTED_EFFORTS` predates this and does
#: not admit it. An earlier version of this comment justified that as "no
#: reasoning is a property of the model, not a rung to fall back to", which the
#: set itself refutes: ``minimal`` is admitted, and no shipped model has a
#: ``minimal`` rung either, so that is the same kind of value being treated the
#: opposite way. (:func:`resolve_effort` clamps it to ``none`` on the gpt-5
#: family - the only tables carrying a ``none`` rung - and UP to ``low``
#: everywhere else.) So the boundary is the set's, not a semantic line:
#: recorded rather than rationalised, because the next person to move it should
#: know there is no principle holding it in place.
#:
#: What it costs, which is the part worth knowing before moving it: on the
#: Anthropic and o-series tables there is no way to say "retry with reasoning
#: off" in a chain hop at all. ``none`` is refused here, and ``minimal`` is not
#: a substitute because it clamps upward to ``low`` (design round 30).
CHAIN_EFFORT_LADDER = tuple(e for e in EFFORT_ORDER if e in SUPPORTED_EFFORTS)


@dataclasses.dataclass(frozen=True)
class FallbackTarget:
    """One resolved cascade entry.

    ``selector`` keeps routing compatible with the existing
    ``provider/model`` chain format. An absent ``effort`` carries/clamps the
    primary's choice; explicit ``auto`` instead resets it to the target's own
    default. Preserve the sentinel on the route, even when that default is a
    fixed level, so display, snapshots and subsequent turns retain the intent.
    """

    selector: str
    effort: str | None = None


def _chain_specificity(key: str, selector: str) -> int | None:
    """Higher = more specific; ``None`` = no match."""
    if key == selector:
        return 1 << 30  # exact beats every wildcard
    if key.endswith("/*"):
        prefix = key[:-2]
        if selector.startswith(prefix + "/"):
            return len(prefix)
    return None


def resolve_chain_key(selector: str, chains: Mapping[str, Sequence[Any]]) -> str | None:
    """WHICH chain key serves ``selector``, by specificity:
    exact ``provider/model`` → longest matching wildcard prefix → ``default``.

    ``None`` when nothing matches and no ``default`` is configured.

    Split out of :func:`resolve_chain` because the key is an ANSWER, not just an
    intermediate: a diagnostic that shows the user their cascade has to say
    which of several plausible keys is actually in force (an exact entry
    silently outranking a ``provider/*`` one is the whole confusion), and a
    caller re-deriving that with its own matching loop is a second definition of
    specificity that can disagree with the routing engine.
    """
    best_key: str | None = None
    best_score = -1
    for key in chains:
        if key == DEFAULT_CHAIN_KEY:
            continue
        score = _chain_specificity(key, selector)
        if score is not None and score > best_score:
            best_score = score
            best_key = key
    if best_key is None:
        return DEFAULT_CHAIN_KEY if DEFAULT_CHAIN_KEY in chains else None
    return best_key


def resolve_chain(selector: str, chains: Mapping[str, Sequence[Any]]) -> list[Any] | None:
    """The fallback chain for ``selector``, or ``None`` when none applies.

    Selection lives in :func:`resolve_chain_key`; this is the entries behind it.
    """
    key = resolve_chain_key(selector, chains)
    if key is None:
        return None
    return list(chains[key])


def _fallback_target(entry: Any) -> FallbackTarget | None:
    """Normalize a legacy selector string or a provider/model/effort mapping."""
    effort: str | None = None
    if isinstance(entry, str):
        selector = entry.strip()
    elif isinstance(entry, Mapping):
        provider = str(entry.get("provider") or "").strip()
        model = str(entry.get("model") or entry.get("model_id") or "").strip()
        selector = str(entry.get("selector") or "").strip()
        if not selector and provider and model:
            selector = f"{provider}/{model}"
        raw_effort = entry.get("effort")
        if raw_effort is not None:
            effort = str(raw_effort).strip().lower()
            if effort not in FALLBACK_EFFORTS:
                return None
    else:
        return None
    provider, model_id = parse_selector(selector)
    if not provider or not model_id:
        return None
    return FallbackTarget(selector=selector, effort=effort)


def expand_fallback_targets(
    selector: str, chain: Sequence[Any], *, primary_effort: str | None = None
) -> list[FallbackTarget]:
    """Materialize configured entries into unique provider/model/effort targets.

    ``provider/*`` keeps the failing model id. A mapping may explicitly repeat
    the current selector with a different effort; that is a real fallback
    route, while an unchanged legacy string is still suppressed. Callers that
    know the selected effort pass it so quota preflight and the stream agree:
    an explicitly identical effort is not another route to spend or pin.

    A DECISION-ONLY, SPEECH-ONLY OR MEDIA-ONLY PROVIDER IS DROPPED HERE
    (``registry.is_decision_only`` — TypeSafe's Jev; ``registry.is_speech_only``
    — ElevenLabs; ``registry.is_media_only`` — FAL), before the wildcard
    expansion below, so the selector is
    read for the provider it names rather than for the id a ``provider/*``
    entry would inherit. This is the one place a chain ENTRY becomes a ROUTE:
    the waterfall in ``model.configure``, the quota preflight and the TUI's
    chain display all materialize through this function, so filtering here is
    what makes "the fallback chain never routes a turn onto Jev" true for every
    one of them. A dropped entry is skipped exactly like an unparsable one — the
    remaining chain still runs, and a session whose entire chain names such a
    provider simply has no fallback, which is what it should have.
    """
    # Imported at call time, like the sibling helpers in this module: `registry`
    # is a heavier module and this one sits on the request path.
    from local_operator.providers.registry import (
        is_decision_only,
        is_media_only,
        is_speech_only,
    )

    primary_provider, _, bare_id = selector.partition("/")
    # A subscription choice is explicit. Neither an unrelated fallback into
    # Ultra nor silently leaving its pooled allowance is consent to that spend.
    if primary_provider == "google-ai-ultra":
        return []
    targets: list[FallbackTarget] = []
    for entry in chain:
        target = _fallback_target(entry)
        if target is None:
            continue
        entry_provider = parse_selector(target.selector)[0]
        if (
            entry_provider == "google-ai-ultra"
            or is_decision_only(entry_provider)
            or is_speech_only(entry_provider)
            or is_media_only(entry_provider)
        ):
            continue
        if target.selector.endswith("/*"):
            expanded_selector = f"{target.selector[:-1]}{bare_id}"
            # Wildcard expansion (``radient/*`` / ``radient-key/*``) must never
            # silently fail another model over into Radient Auto, which routes
            # to lower-cost/lower-quality models without consent. Entering
            # ``radient/auto`` or ``radient-key/auto`` requires an explicit
            # literal entry naming ``auto``; same-selector effort resets when
            # the user already selected ``radient/auto`` as primary remain
            # allowed.
            if (
                is_radient_provider(entry_provider)
                and bare_id.lower() == "auto"
                and expanded_selector != selector
            ):
                continue
            target = dataclasses.replace(target, selector=expanded_selector)
        if target.selector == selector and target.effort in (None, primary_effort):
            continue
        if target not in targets:
            targets.append(target)
    return targets


def expand_fallback_candidates(selector: str, chain: Sequence[Any]) -> list[str]:
    """Backward-compatible selector-only view of :func:`expand_fallback_targets`."""
    return [target.selector for target in expand_fallback_targets(selector, chain)]


# ---------------------------------------------------------------------------
# Backoff
# ---------------------------------------------------------------------------

BACKOFF_CAP_MS = 8000
BACKOFF_JITTER_FRACTION = 0.25

#: The per-sleep ceiling for a CONNECTIVITY-LOSS backoff, far larger than
#: :data:`BACKOFF_CAP_MS`. An ordinary transient 5xx retries against a REACHABLE
#: provider, so its 8s cap keeps an interactive turn snappy. A connectivity loss
#: means the machine itself is offline (laptop closed, carried between office and
#: home, mid-reconnect to wifi), which resolves on the order of minutes, not
#: seconds — so hammering every 8s just burns the retry budget while still
#: offline. Letting the individual sleeps grow to a minute matches the real
#: recovery timescale: one wake-up probe per ~minute is enough to catch the
#: reconnect, and there is nothing to be snappy for while there is no network.
CONNECTIVITY_BACKOFF_CAP_MS = 60_000

#: How many patient connectivity-loss retries one target may make before the
#: diagnostic error is surfaced. With the default 500ms base and the 60s cap the
#: delays grow 0.5,1,2,4,8,16,32s then sit at 60s, so 15 retries is a worst-case
#: total wait of ~9 minutes (0.5+1+2+4+8+16+32 + 60*8 = 543.5s) before a still-
#: offline machine gives up — comfortably past a normal close/move/reconnect
#: cycle, while still bounded so a genuinely dead network eventually surfaces
#: rather than hanging the session forever. Separate from ``max_retries``, which
#: sizes the FAST transport budget against a reachable provider and must stay
#: small; conflating them would either make 5xx retries crawl or make an offline
#: machine give up in ~80s (the reported disruption).
CONNECTIVITY_MAX_RETRIES = 15
# Interactive sessions must never disappear into a provider's quota-reset
# window. A 429 can carry Retry-After values of many minutes or hours; sleeping
# that duration before credential rotation makes the TUI look hung and prevents
# configured fallback models from running. Short throttles get two same-key
# retries — burst limits and OAuth concurrency limits ("another request is
# already being processed") clear in seconds, and one attempt only ever saw
# the collision that created it — while long waits rotate or surface
# immediately. Two, not the full ``max_retries`` budget: each attempt sleeps
# the ADVERTISED delay, so this cap is also the longest a screen sits waiting
# on one credential before a sibling or fallback is tried.
MAX_USAGE_RETRY_AFTER_MS = 30_000
MAX_SAME_CREDENTIAL_USAGE_RETRIES = 2

# Google's retry strategy starts at approximately one second before jitter.
# The general 500 ms default is tuned for transport faults; on a shared Vertex
# capacity burst it can spend both 429 retries before demand has time to ease.
VERTEX_429_BASE_DELAY_MS = 1_000

# The same-credential re-ask cap for a PINNED route (``FailoverRouteState.
# launch_pin``). A child launched on a resolved model may afford one bounded
# wait an interactive turn may not: the child runs as ONE long background call
# with no later message boundary at which routing could self-heal, so refusing
# the wait outright (the ``MAX_USAGE_RETRY_AFTER_MS`` rule above) is what let
# a single refused call descend the waterfall and silently pin the child to
# another vendor's model for its whole run. The wait is capped, not the
# refusal: a multi-hour advertised reset is still slept at most this long,
# re-asked once, and then treated as spent (``transport_retries`` counts the
# re-ask, so a pinned route adds at most one capped wait plus one request per
# credential).
PINNED_USAGE_RETRY_AFTER_CAP_MS = 60_000

# Same-credential retries for a SERVER-side fault (5xx/529/timeout) ONCE this
# request has rotated onto a second bearer. The first credential keeps the full
# configured budget -- a lone credential, an override bearer or a pool whose
# siblings are all spent must not lose retries it has nowhere else to spend --
# and the cap engages only when the multiplication it exists to prevent has
# actually begun. See `_request_has_rotated` for why this is
# observed rather than predicted.
MAX_SAME_CREDENTIAL_SERVER_RETRIES = 2

#: Hard ceiling on the requests one turn will aim at ONE PROVIDER for
#: server-side faults, across every credential it rotates through. The
#: per-credential cap above bounds each account; this bounds their PRODUCT,
#: which is the quantity that actually reaches that provider. Counted per
#: fallback target, because each target is a different service: rationing the
#: fallback for the primary's outage is how a chain stops being a chain.
#: Without it, widening rotation to walk the
#: whole pool multiplied the load by the pool size at exactly the moment the
#: provider was asking for less: 44 requests over ~190s for four accounts,
#: measured, against 22 before. Twelve keeps a four-account pool walkable (each
#: account still gets more than one look) while never exceeding the pre-change
#: behaviour, whatever the pool size.
MAX_SERVER_FAULT_REQUESTS_PER_TURN = 12

#: Ceiling on the pause before the loop-back sweep re-walks an exhausted
#: cascade. The sweep honours the shortest wait a provider advertised —
#: sleeping less would re-ask a question whose answer is already known — but a
#: long quota reset must not stall the verdict for hours: past this cap the
#: sweep goes immediately and lets resolution report whatever is still blocked.
LOOPBACK_MAX_WAIT_MS = 30_000

#: How long a FALLBACK target that exhausted its provider stays out of
#: consideration before the cascade asks it again. Without this the chain had
#: no memory between turns: every message boundary re-selected the FIRST
#: configured fallback, so a session that had settled on the one provider that
#: works replayed the whole waterfall — quota notice, then one "provider
#: failure" per dead target — on every single message, paying the serial
#: latency each time. Five minutes, not the 60s the primary-probe cooldown
#: uses: the primary is the model the user chose, so probing it early is worth
#: a request, while a fallback that hard-failed is just one of several
#: interchangeable reserves and nothing is lost by leaving it benched for a
#: few minutes. A longer advertised ``Retry-After`` extends the mark (see the
#: call site); a shorter one does not shrink it, because the annoyance this
#: exists to fix is measured in message-boundary intervals, not in seconds.
#: The mark is advisory, never a dead end: the loop-back sweep still revisits
#: benched targets before a turn is declared exhausted, and a target that
#: serves a request sheds its mark immediately.
FALLBACK_FAILURE_COOLDOWN_MS = 5 * 60 * 1000

#: Attempts the FIRST bearer may spend on a server-side fault before the turn
#: tries another credential. It is deliberately below ``max_retries``: until a
#: rotation has happened nothing knows whether a sibling exists, and spending
#: the full configured budget in place is how four healthy accounts got two
#: attempts between them (the reported bug). Small enough to leave the turn
#: ceiling room for a real pool walk, large enough to ride out the brief blips
#: that make up most 5xx traffic. A bearer that turns out to be alone gets the
#: rest of its configured budget back on the next pass, because rotation
#: exhausting is what ends the walk.
MAX_FIRST_CREDENTIAL_SERVER_RETRIES = 3


def backoff_delay_ms(base_delay_ms: int, attempt: int, *, rng: random.Random | None = None) -> int:
    """``min(base * 2^(attempt-1), 8000)`` with 25% downward jitter."""
    raw = min(base_delay_ms * (2 ** max(0, attempt - 1)), BACKOFF_CAP_MS)
    jitter_source = rng or random
    return max(0, int(raw - raw * BACKOFF_JITTER_FRACTION * jitter_source.random()))


def connectivity_backoff_delay_ms(
    base_delay_ms: int,
    attempt: int,
    *,
    cap_ms: int = CONNECTIVITY_BACKOFF_CAP_MS,
    rng: random.Random | None = None,
) -> int:
    """The patient variant of :func:`backoff_delay_ms` for a machine that is
    OFFLINE — same exponential growth and 25% downward jitter, but capped at
    ``cap_ms`` (defaults to :data:`CONNECTIVITY_BACKOFF_CAP_MS`, ~60s) instead of
    the fast 8s ceiling.

    A separate function rather than a parameter on ``backoff_delay_ms`` so the
    call sites read as two distinct policies — fast for a reachable provider,
    patient for no network — and so the fast cap can never be widened by
    accident. With the default base and cap the delays climb 0.5,1,2,4,8,16,32s
    and then sit at 60s, which is the cadence a reconnect actually happens on.
    The cap is a parameter, not the constant, so ``retry.connectivityBackoffCapMs``
    is honoured without a second code path.
    """
    raw = min(base_delay_ms * (2 ** max(0, attempt - 1)), cap_ms)
    jitter_source = rng or random
    return max(0, int(raw - raw * BACKOFF_JITTER_FRACTION * jitter_source.random()))


def _same_credential_retry_allowed(
    error: ProviderError,
    transport_retries: int,
    retry: "RetrySettings",
    *,
    has_rotated: bool = False,
    rotation_exhausted: bool = False,
    server_fault_requests: int = 0,
    pinned: bool = False,
) -> bool:
    if not error.retryable:
        return False
    if is_radient_promo_spend_limit_error(error):
        # Promotional spend-window caps (HTTP 429 ``promo_spend_limit_reached``)
        # are bounded and same-credential-only: honour a short advertised
        # Retry-After once; never hammer blindly when Retry-After is absent or
        # retry early before a long reset window (even on pinned routes).
        advertised = error.retry_after_ms or 0
        if advertised <= 0 or advertised > MAX_USAGE_RETRY_AFTER_MS:
            return False
        return transport_retries < min(retry.max_retries, 1)
    if is_radient_promo_concurrency_limit_error(error):
        # Promotional concurrency caps (HTTP 429 ``promo_concurrency_limit``)
        # are likewise bounded and same-credential-only: retry in place when no
        # long reset window is advertised, and surface immediately rather than
        # retrying early (even on pinned routes) when Retry-After exceeds the
        # short-wait cap.
        advertised = error.retry_after_ms or 0
        if advertised > MAX_USAGE_RETRY_AFTER_MS:
            return False
        return transport_retries < min(retry.max_retries, MAX_SAME_CREDENTIAL_USAGE_RETRIES)
    if is_usage_limit_error(error):
        advertised = error.retry_after_ms or 0
        if advertised > MAX_USAGE_RETRY_AFTER_MS:
            if pinned:
                # PIN PROBATION: on a pinned route a refusal the interactive
                # cap gives up on earns exactly ONE bounded same-credential
                # re-ask. The wait is capped at the call site (see
                # ``PINNED_USAGE_RETRY_AFTER_CAP_MS``) and ``transport_retries``
                # still counts the re-ask, so a pinned route adds at most one
                # capped wait plus one request per credential before rotation
                # or the same-family descent begins. A multi-hour reset cannot
                # clear while the child runs; the one re-ask IS the probation,
                # and the next refusal is treated as spent.
                return transport_retries < 1
            return False
        return transport_retries < min(retry.max_retries, MAX_SAME_CREDENTIAL_USAGE_RETRIES)
    if is_server_side_failure(error):
        # The turn-wide ceiling applies unconditionally: it is about what the
        # PROVIDER receives, so it cannot depend on how the requests were
        # distributed across credentials.
        if server_fault_requests >= MAX_SERVER_FAULT_REQUESTS_PER_TURN:
            return False
        # Rotation comes FIRST while it still has somewhere to go.
        #
        # A provider-side fault is not the credential's fault, but another
        # ACCOUNT is nonetheless the thing most likely to succeed -- the pool
        # walk is the fix this whole change exists to deliver. Spending a full
        # `max_retries` on the first bearer before rotating starves that walk
        # against the turn ceiling: four accounts, and only two were ever tried,
        # which is the original reported bug arriving by a new route.
        #
        # So each bearer gets a small allowance and the turn moves on, until
        # rotation reports it has nowhere left to go. `has_rotated` and
        # `rotation_exhausted` are both OBSERVATIONS the driver made -- what
        # rotation already did -- never predictions about the credential table.
        if rotation_exhausted:
            # Rotation has been tried and there is no other credential, so the
            # small allowances below -- which exist ONLY to get a turn moving to
            # another account -- have nothing left to buy. The bearer in hand
            # gets the budget the user configured rather than an allowance
            # sized for a pool that does not exist.
            return transport_retries < retry.max_retries
        if has_rotated:
            return transport_retries < min(retry.max_retries, MAX_SAME_CREDENTIAL_SERVER_RETRIES)
        # Not yet rotated. The first bearer gets a SMALL allowance rather than
        # the configured budget, because nothing yet knows whether a sibling
        # exists and finding out is cheap: rotation either produces another
        # credential (in which case the turn should be walking the pool, not
        # burning ten attempts in place -- the reported bug) or is exhausted, and
        # exhaustion ends the walk without costing anything. This deliberately
        # does NOT consult the credential table: every version that did drifted
        # from what the cascade actually selects (blocked rows, credential
        # types, override bearers, rows split across tiers), and each drift took
        # retries away from someone who had nowhere else to spend them.
        return transport_retries < min(retry.max_retries, MAX_FIRST_CREDENTIAL_SERVER_RETRIES)
    return transport_retries < retry.max_retries


def _normalize_chain_entry(entry: Any, chain_key: str) -> Any:
    """One fallback-chain entry, checked and returned in its own shape.

    The declared shape is a list of ``provider/model`` selector strings, and
    until this existed that shape was assumed rather than checked: a config
    written with structured entries parsed cleanly, resolved cleanly, and then
    died in the expansion with ``'dict' object has no attribute 'endswith'``.
    Not at startup, where a config error belongs: on EVERY turn, because that
    is the first moment a fallback chain is walked.

    So a mapping is accepted rather than rejected. Two forms are honoured:

    - ``{provider, model}`` becomes the selector string, which is all it ever
      meant;
    - a mapping that ALSO carries ``effort`` - the "retry cheaper on failure"
      form - is a real routing decision the chain's (selector, effort) shape
      now supports, so the effort is carried on a cleaned mapping. Flattening
      it to a selector would silently discard the one key that makes the entry
      mean something different.

    The effort's VALUE is checked here too, even though :func:`_fallback_target`
    is what ultimately rejects it. That function returns ``None`` for an
    unreadable target and cannot say why, so a single typo used to delete a
    whole fallback hop in silence: the operator configured failover, got none
    during an outage, and nothing connected it to the YAML (review round 29).
    It belongs here rather than at the point of rejection because this is the
    only layer that still holds the user's own text - the key it was written
    under and the value they typed - so the message can name the config rather
    than an internal target. It is NOT emitted once: ``from_settings`` is not
    memoized and re-normalizes per model call (review round 30), so a standing
    typo repeats in the log exactly as the sibling unsupported-key warning
    beside it always has.

    ``None`` means "not something this can turn into an entry"; the caller
    warns and drops it rather than letting it reach the wire.
    """
    if isinstance(entry, str):
        return entry.strip() or None
    if isinstance(entry, Mapping):
        provider = str(entry.get("provider", "") or "").strip()
        model = str(entry.get("model", entry.get("model_id", "")) or "").strip()
        if provider and model:
            # ``effort`` is honoured, so it is NOT an unsupported key - listing
            # it here is what let the old warning claim, in one sentence, both
            # that it was being ignored and that it was supported (R29-2).
            extra = sorted(set(entry) - {"provider", "model", "model_id", "effort"})
            if extra:
                # Named rather than swallowed: a chain entry that silently
                # drops half of what the user wrote is the next bug report.
                logger.warning(
                    "retry.fallbackChains[%s]: ignoring unsupported key(s) %s on entry %s/%s"
                    " - only provider, model and effort are honoured",
                    chain_key,
                    ", ".join(extra),
                    provider,
                    model,
                )
            raw_effort = entry.get("effort")
            if raw_effort is None:
                return f"{provider}/{model}"
            if str(raw_effort).strip().lower() not in FALLBACK_EFFORTS:
                logger.warning(
                    "retry.fallbackChains[%s]: dropping entry %s/%s - %r is not accepted in"
                    " a fallback chain hop; expected one of %s",
                    chain_key,
                    provider,
                    model,
                    raw_effort,
                    ", ".join((*CHAIN_EFFORT_LADDER, "auto")),
                )
            return {"provider": provider, "model": model, "effort": raw_effort}
    return None


def _normalize_chains(chains: Mapping[str, Any]) -> dict[str, list[Any]]:
    """Coerce the configured chains to ``{key: [entry, ...]}``, selector strings
    where that is what was written and structured entries where an ``effort``
    made the mapping load-bearing.

    Follows the convention the session factory uses for its compaction block:
    a malformed value degrades with a warning and never blocks. A bad chain is
    a preference about what to do when a model fails — losing it must not be
    more disruptive than the failure it was written to handle.
    """
    normalized: dict[str, list[str]] = {}
    for key, raw in chains.items():
        if not isinstance(key, str):
            logger.warning("retry.fallbackChains: ignoring non-string key %r", key)
            continue
        if isinstance(raw, str) or not isinstance(raw, Sequence):
            logger.warning("retry.fallbackChains[%s]: expected a list, got %s", key, type(raw))
            continue
        entries = []
        for entry in raw:
            kept = _normalize_chain_entry(entry, key)
            if kept is None:
                logger.warning("retry.fallbackChains[%s]: ignoring unreadable entry %r", key, entry)
                continue
            entries.append(kept)
        if entries:
            normalized[key] = entries
    return normalized


def _coerce_int(value: Any, default: int) -> int:
    """A config integer that degrades to ``default`` on junk input.

    ``from_settings`` re-parses on every model call and must never raise, so a
    non-numeric or missing value (``None`` when the key is absent) falls back to
    the shipped default rather than killing the turn. Mirrors the ``float()``
    guard the ``usageReservePercent`` path already uses at this same boundary.
    """
    if value is None or isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _coerce_clamped_int(value: Any, default: int, *, minimum: int, maximum: int) -> int:
    """Like :func:`_coerce_int`, clamped to ``[minimum, maximum]``."""
    coerced = _coerce_int(value, default)
    return max(minimum, min(maximum, coerced))


#: Shipped defaults and bounds for the periodic async transient-recovery probe.
#: Kept as module constants so ``config.py``, ``settings_io.py``, and
#: ``tests/unit/test_settings_io.py::_consumer_defaults`` stay locked together.
RECOVERY_PROBE_ENABLED_DEFAULT: Final = True
RECOVERY_PROBE_INITIAL_DELAY_MS_DEFAULT: Final = 900_000  # 15 minutes
RECOVERY_PROBE_INTERVAL_MS_DEFAULT: Final = 1_800_000  # 30 minutes
RECOVERY_PROBE_MIN_DELAY_MS: Final = 60_000  # 1 minute
RECOVERY_PROBE_MAX_DELAY_MS: Final = 86_400_000  # 24 hours


PINNED_FALLBACK_SAME_FAMILY = "same-family"
PINNED_FALLBACK_CROSS_FAMILY = "cross-family"
PINNED_FALLBACK_VALUES = (PINNED_FALLBACK_SAME_FAMILY, PINNED_FALLBACK_CROSS_FAMILY)

#: ``retry.pinnedFallback`` — what a pinned child's cascade may descend onto
#: when no same-family route can serve it. The shipped default WALKS THE
#: CONFIGURED CHAIN: targets are still ordered same-family first and a
#: cross-vendor hop remains the last resort, and any descent announces itself
#: (settle reason, parent-stream notice, job badge, completion row), so the
#: substitution the older default refused outright is instead DISCLOSED.
#: The refusal existed because a same-family-only walk made a pinned child
#: whose credential is unusable fail instantly even with a working hop
#: (2026-09-30 fleet incident: pinned sonnet roles died during the Anthropic
#: quota outage); ``same-family`` remains as the explicit strict opt-in that
#: keeps the visible pinned-child refusal. A module-level constant rather
#: than a literal at the reader, because ``tests/unit/test_settings_io.py::_consumer_defaults``
#: pins the ``/settings`` registry row to exactly this value; it IS the
#: ``PINNED_FALLBACK_CROSS_FAMILY`` member above rather than a second literal
#: for the same word (review round 1, nit F4).
DEFAULT_PINNED_FALLBACK = PINNED_FALLBACK_CROSS_FAMILY


@dataclasses.dataclass(frozen=True)
class RetrySettings:
    """The ``values.retry.*`` config surface."""

    enabled: bool = True
    max_retries: int = 10
    base_delay_ms: int = 500
    #: The PATIENT budget for a connectivity loss (machine offline). Distinct
    #: from ``max_retries`` because the two size different things: ``max_retries``
    #: is the FAST budget against a reachable provider (5xx/timeout), which must
    #: stay small, while these keep an interactive session alive across a
    #: minutes-long close/move/reconnect cycle. Defaults deliver that
    #: out-of-the-box — no config required — see the two constants they mirror.
    connectivity_max_retries: int = CONNECTIVITY_MAX_RETRIES
    connectivity_backoff_cap_ms: int = CONNECTIVITY_BACKOFF_CAP_MS
    model_fallback: bool = True
    usage_aware_fallback: bool = False
    usage_reserve_percent: float = 10.0
    #: Whether a session's FIRST account pick for a provider ranks the pool by
    #: cached remaining quota (``AuthStore._usage_ranked_order``). ON by
    #: default, unlike ``usage_aware_fallback``: it costs no network (it reads
    #: the reports the preflight and ``/usage`` already cached) and it can
    #: only reorder a pool of equally valid accounts, never remove one. The
    #: opt-out exists for an operator who wants the pure hash spread back --
    #: a single-account pool or a deliberately partitioned one. It reaches
    #: the store through ``SessionStreamFn`` alone, which is the only place
    #: a session id ever accompanies a resolve; the ranking never runs on a
    #: session-less resolve, so a store built outside a session (login CLI,
    #: MCP auth) has nothing for the flag to switch off.
    usage_aware_account_pick: bool = True
    # Canonical policy preserves legacy presence during parsing; it does not
    # change the provider/model/effort fallback route.
    account_selection_policy: AccountSelectionPolicy = DEFAULT_ACCOUNT_SELECTION_POLICY
    fallback_chains: Mapping[str, Sequence[Any]] = dataclasses.field(default_factory=dict)
    #: What a PINNED child may descend onto when no same-family route can
    #: serve — ``DEFAULT_PINNED_FALLBACK`` (walk the chain family-first with
    #: the cross-vendor hop as the announced last resort) or
    #: ``PINNED_FALLBACK_SAME_FAMILY`` (the explicit strict opt-in: refuse the
    #: cross-vendor hop and fail visibly instead). Read per call like
    #: every other retry field, so a config edit reaches running sessions with
    #: no ``/reload``.
    pinned_fallback: str = DEFAULT_PINNED_FALLBACK
    #: Periodic lightweight async recovery probe after a transient failover.
    #: Checks whether the primary model endpoint accepts requests again so a
    #: temporary blip does not leave a long-running session on a fallback for
    #: hours. Cadence is device-local (not synced across mesh devices).
    recovery_probe_enabled: bool = RECOVERY_PROBE_ENABLED_DEFAULT
    recovery_probe_initial_delay_ms: int = RECOVERY_PROBE_INITIAL_DELAY_MS_DEFAULT
    recovery_probe_interval_ms: int = RECOVERY_PROBE_INTERVAL_MS_DEFAULT

    @staticmethod
    def from_settings(settings: Mapping[str, Any] | None) -> "RetrySettings":
        retry = (settings or {}).get("retry", {}) if isinstance(settings, Mapping) else {}
        if not isinstance(retry, Mapping):
            retry = {}
        chains = retry.get("fallbackChains", retry.get("fallback_chains", {}))
        if not isinstance(chains, Mapping):
            chains = {}
        reserve = retry.get("usageReservePercent", retry.get("usage_reserve_percent", 10.0))
        try:
            reserve_percent = min(100.0, max(0.0, float(reserve)))
        except (TypeError, ValueError):
            reserve_percent = 10.0
        # A malformed connectivity budget must degrade to the shipped default,
        # not crash from_settings on EVERY turn (it re-parses per model call).
        # Same contract as usageReservePercent above: a bad value in the retry
        # block is a preference the harness can safely ignore, never a fatal.
        connectivity_max_retries = _coerce_int(
            retry.get("connectivityMaxRetries", retry.get("connectivity_max_retries")),
            CONNECTIVITY_MAX_RETRIES,
        )
        connectivity_backoff_cap_ms = _coerce_int(
            retry.get("connectivityBackoffCapMs", retry.get("connectivity_backoff_cap_ms")),
            CONNECTIVITY_BACKOFF_CAP_MS,
        )
        recovery_probe_enabled = bool(
            retry.get(
                "recoveryProbeEnabled",
                retry.get("recovery_probe_enabled", RECOVERY_PROBE_ENABLED_DEFAULT),
            )
        )
        recovery_probe_initial_delay_ms = _coerce_clamped_int(
            retry.get(
                "recoveryProbeInitialDelayMs",
                retry.get("recovery_probe_initial_delay_ms"),
            ),
            RECOVERY_PROBE_INITIAL_DELAY_MS_DEFAULT,
            minimum=RECOVERY_PROBE_MIN_DELAY_MS,
            maximum=RECOVERY_PROBE_MAX_DELAY_MS,
        )
        recovery_probe_interval_ms = _coerce_clamped_int(
            retry.get(
                "recoveryProbeIntervalMs",
                retry.get("recovery_probe_interval_ms"),
            ),
            RECOVERY_PROBE_INTERVAL_MS_DEFAULT,
            minimum=RECOVERY_PROBE_MIN_DELAY_MS,
            maximum=RECOVERY_PROBE_MAX_DELAY_MS,
        )
        # Junk or an absent key degrades to the shipped default, the same
        # fail-safe contract as `_coerce_int` and usageReservePercent above:
        # a bad preference must never kill a turn.
        raw_pinned = retry.get(
            "pinnedFallback", retry.get("pinned_fallback", DEFAULT_PINNED_FALLBACK)
        )
        pinned_fallback = raw_pinned.strip() if isinstance(raw_pinned, str) else ""
        if pinned_fallback not in PINNED_FALLBACK_VALUES:
            pinned_fallback = DEFAULT_PINNED_FALLBACK
        from local_operator.providers.account_policy import (
            effective_account_selection_policy,
        )

        account_policy = effective_account_selection_policy(settings)
        return RetrySettings(
            enabled=bool(retry.get("enabled", True)),
            max_retries=int(retry.get("maxRetries", retry.get("max_retries", 10))),
            base_delay_ms=int(retry.get("baseDelayMs", retry.get("base_delay_ms", 500))),
            connectivity_max_retries=connectivity_max_retries,
            connectivity_backoff_cap_ms=connectivity_backoff_cap_ms,
            model_fallback=bool(retry.get("modelFallback", retry.get("model_fallback", True))),
            usage_aware_fallback=bool(
                retry.get("usageAwareFallback", retry.get("usage_aware_fallback", False))
            ),
            usage_reserve_percent=reserve_percent,
            usage_aware_account_pick=account_policy == "headroom",
            account_selection_policy=account_policy,
            # Normalized HERE, at the one place config crosses into the module,
            # so every consumer downstream can rely on the declared type.
            fallback_chains=_normalize_chains(chains),
            pinned_fallback=pinned_fallback,
            recovery_probe_enabled=recovery_probe_enabled,
            recovery_probe_initial_delay_ms=recovery_probe_initial_delay_ms,
            recovery_probe_interval_ms=recovery_probe_interval_ms,
        )


def is_recovery_probe_eligible(
    error: ProviderError | None,
    *,
    retry: RetrySettings,
    primary_provider: str,
) -> bool:
    """Whether a primary target's failure qualifies for async recovery probing.

    Only self-healing faults are probed:
    - ``transient`` and ``timeout`` when ``retry.recovery_probe_enabled`` is on;
    - ``quota`` ONLY when ``retry.usage_aware_fallback`` is off (when it is on,
      the live usage oracle already owns recovery checks).
    Permanent/deterministic errors (``auth``, ``billing``, ``request``,
    ``aborted``, ``unknown``) and ``google-ai-ultra`` are never probed.
    """
    if not retry.recovery_probe_enabled:
        return False
    if not primary_provider or primary_provider == "google-ai-ultra":
        return False
    if error is None:
        return False
    if error.status == 402 or is_radient_promo_billing_error(error):
        # HTTP 402 ("out of credits") is intentionally classified under
        # kind="quota" for credential rotation, but an empty balance is a
        # billing problem that will not self-heal on a 30-minute timer.
        return False
    if error.kind in ("transient", "timeout"):
        return True
    if error.kind == "quota":
        return not retry.usage_aware_fallback
    return False


RouteChangeHandler = Callable[[FallbackTarget, str], Awaitable[None] | None]

#: Fired whenever the EFFECTIVE route settles on a different target — with the
#: fallback target when one is pinned, with ``None`` when requests return to
#: the primary. Distinct from ``on_change`` (which only narrates activations)
#: because a front end keeping its model display truthful needs BOTH edges:
#: without the clear edge the band keeps naming the fallback after the primary
#: recovered, which is the same lie in the other direction.
RouteSettleHandler = Callable[[FallbackTarget | None, str], Awaitable[None] | None]


@dataclasses.dataclass
class FailoverRouteState:
    """Session-sticky fallback route with a primary-probe cooldown.

    A successful fallback stays active for later model calls in the same user
    message until ``FALLBACK_FAILURE_COOLDOWN_MS`` has passed since the pin or
    the last re-probe; then the next turn request re-probes the primary (never
    mid-stream). At message boundaries, and at those mid-turn re-probes,
    quota-aware preflight may return to the primary only after
    ``primary_retry_at_ms``. Without that suppression a
    healthy quota endpoint would make a transport-broken primary consume the
    full prompt once per user message before failing over again.
    """

    active: FallbackTarget | None = None
    on_change: RouteChangeHandler | None = None
    primary_retry_at_ms: int = 0
    on_settle: RouteSettleHandler | None = None
    #: Set when the pin was placed by a QUOTA verdict (the usage-aware
    #: preflight or a quota-class failover), not a transport failure. When
    #: ``retry.usageAwareFallback`` is true, the usage endpoint can answer
    #: quota resets definitively, so a quota pin is re-probed at every message
    #: boundary regardless of ``primary_retry_at_ms`` — a cooldown sized to a
    #: 24h advertised reset would otherwise glue the session to a fallback for
    #: a day after the primary's 5-hour window (where the account reports one)
    #: reopened. When ``retry.usageAwareFallback`` is false (no live usage
    #: probe), and for transport pins, ``primary_retry_at_ms`` stays in effect.
    quota_pinned: bool = False
    #: One-shot flag set by boundary preflight when the primary looks eligible
    #: to retry while a fallback is still pinned. Keeping ``active`` intact
    #: until the primary actually completes a non-error stream prevents
    #: premature ``on_settle(None)`` / ``session_model_switch`` churn when the
    #: primary still fails (clock skew, stale usage cache, 429, or 5xx).
    primary_probe_pending: bool = False
    primary_probe_reason: str = "primary model recovered"
    #: Wall-clock ms the CURRENT pin was placed (0 when on the primary). The
    #: mid-turn re-probe (``SessionStreamFn._arm_midturn_reprobe``) measures
    #: its interval from here, so a run that never meets a message boundary
    #: (a long ``wait``, a subagent's single task) still re-checks the primary
    #: once per interval instead of riding the fallback to the end of the run.
    activated_at_ms: int = 0
    #: Whether the active fallback pin came from a transient/self-healing
    #: primary failure that should be checked periodically by the lightweight
    #: async recovery probe.
    probe_eligible: bool = False
    #: Earliest epoch-ms timestamp when the background recovery probe should
    #: next ping the primary model, or ``0`` when background probing is paused
    #: (e.g. a real-turn probe is already armed or probing is inactive).
    next_probe_at_ms: int = 0
    #: Interval (ms) between periodic background probes after the initial delay.
    probe_interval_ms: int = 0
    #: Lazily allocated wakeup event for ``RecoveryProbeController`` so route
    #: mutations outside a running event loop stay safe and synchronous.
    _probe_wake: asyncio.Event | None = dataclasses.field(
        default=None, init=False, repr=False, compare=False
    )
    #: The selector a CHILD was launched on when the launch resolved an
    #: explicit model (a role tier, or a resumed child's recorded tier) —
    #: ``None`` on every parent session and every inherit-child, which is the
    #: property every pin policy in this module is gated on. Set ONCE, at
    #: child build (``SessionStreamFn.mark_launch_pin``, called from
    #: ``harness/subagent.py``), because a child's run is one message and the
    #: pin has no later boundary at which it could be re-decided.
    launch_pin: str | None = None
    #: Per-target bench: ``(selector, effort) -> earliest ms it may be asked
    #: again``. Written when a FALLBACK target exhausts its provider during a
    #: walk, consulted by the next walk's first pass and by preflight's
    #: fallback selection, so a session that has settled past a dead target
    #: does not replay its failure — one notice and one serial timeout per
    #: message — at every message boundary. Deliberately NOT cleared by
    #: :meth:`clear`: the bench records facts about the fallback providers
    #: ("kimi 500'd out 40s ago"), and neither a model switch nor the primary
    #: recovering changes those facts. Entries expire on their own, and a
    #: target that serves a request sheds its mark via :meth:`clear_target`.
    #: The bench is advisory: the stream driver's loop-back sweep re-walks
    #: benched targets before any turn is declared exhausted, so it can delay
    #: a target but never remove the last route to a served turn.
    target_retry_at_ms: dict[tuple[str, str | None], int] = dataclasses.field(default_factory=dict)
    #: Selectors whose provider REFUSED fast mode for this session's
    #: credential (``provider/model_id``). Written by the stream driver the
    #: first time a fast request is refused and served at standard speed;
    #: consulted before every later request so the session stops paying a
    #: doomed fast attempt plus a 429 round-trip at every tool-batch boundary
    #: (review F1 — on an unentitled account that was the steady state, not
    #: an edge). The refusal is a fact about the ACCOUNT's entitlement on that
    #: route, so it outlives the turn; a ``/model`` switch does not clear it
    #: either, since the memory is keyed by selector. It IS cleared when the
    #: user turns the dial off and on again (``forget_fast_refusal``): an
    #: explicit re-ask is the one signal that the entitlement may have
    #: changed.
    fast_refused: set[str] = dataclasses.field(default_factory=set)
    #: Called ONCE per selector when the driver first records a refusal, with
    #: ``(selector, provider_message)``. The session bridges it to a warning
    #: notice and to switching its own dial off, so the band stops asserting
    #: ``fast`` over requests that are being served standard.
    on_fast_refused: Callable[[str, str], Awaitable[None] | None] | None = None
    #: Monotonic route-epoch metadata used to validate worker->parent route
    #: mirroring without letting stale or request-level child faults overwrite
    #: a newer parent route or primary recovery.
    route_epoch_ms: int = 0
    settled_at_ms: int = 0
    settled_fault_kind: str | None = None
    settled_verified: bool = False

    def fast_refused_for(self, selector: str) -> bool:
        return selector in self.fast_refused

    async def record_fast_refusal(self, selector: str, message: str) -> bool:
        """Latch ``selector`` and announce it; True when this is the FIRST time."""
        if selector in self.fast_refused:
            return False
        self.fast_refused.add(selector)
        if self.on_fast_refused is not None:
            result = self.on_fast_refused(selector, message)
            if inspect.isawaitable(result):
                await result
        return True

    def forget_fast_refusal(self, selector: str | None = None) -> None:
        """Let the user re-ask: one selector, or every one when ``None``."""
        if selector is None:
            self.fast_refused.clear()
        else:
            self.fast_refused.discard(selector)

    def probe_wake_event(self) -> asyncio.Event:
        """Return the lazily created wake event for the recovery probe loop."""
        if self._probe_wake is None:
            self._probe_wake = asyncio.Event()
        return self._probe_wake

    def notify_probe_wake(self) -> None:
        """Wake any waiting recovery-probe loop without requiring a running loop."""
        wake = self._probe_wake
        if wake is None:
            return
        try:
            wake.set()
        except RuntimeError:
            pass

    def schedule_primary_probe(self, reason: str = "primary model recovered") -> bool:
        """Arm a one-shot primary probe for the next stream walk without settling.

        Returns ``False`` when no fallback is pinned. Leaves ``active``,
        ``primary_retry_at_ms``, and ``quota_pinned`` untouched and does NOT
        fire ``on_settle``: the primary earns the recovery transition only once
        it serves a non-error response. Clears ``next_probe_at_ms`` so the
        background recovery loop pauses until the next real turn consumes the
        probe (if that turn fails on the primary, :meth:`rearm_primary_cooldown`
        resumes the periodic cadence).
        """
        if self.active is None:
            return False
        self.primary_probe_pending = True
        self.primary_probe_reason = reason or "primary model recovered"
        self.next_probe_at_ms = 0
        self.notify_probe_wake()
        return True

    def consume_primary_probe(self) -> str | None:
        """Consume a pending primary probe, returning its settle reason."""
        if not self.primary_probe_pending:
            return None
        reason = self.primary_probe_reason
        self.primary_probe_pending = False
        self.primary_probe_reason = "primary model recovered"
        return reason

    def cancel_primary_probe(self) -> None:
        """Clear any pending primary probe without changing the active route."""
        self.primary_probe_pending = False
        self.primary_probe_reason = "primary model recovered"

    def record_probe_failure(self, now_ms: int | None = None) -> None:
        """Advance the periodic probe deadline after a transient probe failure."""
        now = int(time.time() * 1000) if now_ms is None else now_ms
        if self.probe_interval_ms > 0:
            self.next_probe_at_ms = now + self.probe_interval_ms
            self.primary_retry_at_ms = max(self.primary_retry_at_ms, self.next_probe_at_ms)
        self.notify_probe_wake()

    def stop_probing(self) -> None:
        """Disable periodic background probing (e.g. permanent auth/billing/request error)."""
        self.probe_eligible = False
        self.next_probe_at_ms = 0
        self.notify_probe_wake()

    def rearm_primary_cooldown(
        self,
        cooldown_ms: int,
        *,
        quota: bool = False,
        now_ms: int | None = None,
        probe_eligible: bool | None = None,
    ) -> None:
        """Extend ``primary_retry_at_ms`` after a primary probe failed again.

        Ordinary sticky fallback traffic enters :meth:`activate` with
        ``self.active == target`` and intentionally never bumps the deadline so
        cooldowns cannot become a sliding window. Call this ONLY when a primary
        probe was actually attempted and failed.

        Replaces ``quota_pinned`` with the probe failure's actual origin rather
        than ORing with the stale flag: if a previously quota-pinned session
        saw a healthy usage report under ``usageAwareFallback: true`` and then
        hit a non-quota fault (e.g. HTTP 503), keeping ``quota_pinned=True``
        would bypass ``USAGE_CHECK_TTL_S`` and ``primary_retry_due()`` and
        hammer the broken primary on every turn.
        """
        now = int(time.time() * 1000) if now_ms is None else now_ms
        if cooldown_ms > 0:
            self.primary_retry_at_ms = max(self.primary_retry_at_ms, now + cooldown_ms)
        self.quota_pinned = quota
        if probe_eligible is False:
            self.probe_eligible = False
            self.next_probe_at_ms = 0
        elif self.probe_eligible and self.probe_interval_ms > 0:
            self.next_probe_at_ms = now + max(self.probe_interval_ms, max(0, cooldown_ms))
            self.primary_retry_at_ms = max(self.primary_retry_at_ms, self.next_probe_at_ms)
        self.notify_probe_wake()

    async def activate(
        self,
        target: FallbackTarget,
        reason: str,
        *,
        cooldown_ms: int = 0,
        quota: bool = False,
        probe_eligible: bool = False,
        probe_initial_delay_ms: int = 0,
        probe_interval_ms: int = 0,
        preserve_probe_schedule: bool = False,
    ) -> None:
        if self.active == target:
            # Already on this route: nothing changed, so nothing is re-armed.
            # Neither deadlines nor ``primary_probe_pending`` are touched here:
            # ``stream_with_failover`` calls ``activate`` on every request that
            # enters the sticky fallback route, so bumping deadlines turned a
            # fixed cooldown into a sliding window, and cancelling a pending
            # probe would race with a background recovery probe that just
            # succeeded during an in-flight call.
            # The quota origin is sticky in the same direction: once a pin
            # was placed on quota evidence it stays quota evidence, so a
            # re-activation must not downgrade the marker.
            self.quota_pinned = self.quota_pinned or quota
            return
        self.cancel_primary_probe()
        now = int(time.time() * 1000)
        if not preserve_probe_schedule:
            if cooldown_ms > 0:
                self.primary_retry_at_ms = max(
                    self.primary_retry_at_ms,
                    now + cooldown_ms,
                )
            self.quota_pinned = quota
            if probe_eligible and probe_initial_delay_ms > 0:
                self.probe_eligible = True
                self.probe_interval_ms = max(0, int(probe_interval_ms))
                self.next_probe_at_ms = now + max(int(probe_initial_delay_ms), max(0, cooldown_ms))
                self.primary_retry_at_ms = max(self.primary_retry_at_ms, self.next_probe_at_ms)
            else:
                self.probe_eligible = False
                self.next_probe_at_ms = 0
                self.probe_interval_ms = 0
        self.active = target
        self.activated_at_ms = now
        self.route_epoch_ms = max(self.route_epoch_ms + 1, now)
        self.settled_at_ms = now
        self.settled_fault_kind = "quota" if quota else "server"
        self.settled_verified = False
        self.notify_probe_wake()
        if self.on_change is not None:
            result = self.on_change(target, reason)
            if inspect.isawaitable(result):
                await result
        await self._settle(target, reason)

    def primary_retry_due(self, now_ms: int | None = None) -> bool:
        now = int(time.time() * 1000) if now_ms is None else now_ms
        return now >= self.primary_retry_at_ms

    def mark_target_failed(
        self,
        target: FallbackTarget,
        *,
        cooldown_ms: int,
        now_ms: int | None = None,
    ) -> None:
        """Bench ``target`` until ``now + cooldown_ms``.

        ``max()`` against any existing deadline so a fresh short failure
        cannot shrink a longer advertised quota-reset wait already recorded.
        """
        now = int(time.time() * 1000) if now_ms is None else now_ms
        key = (target.selector, target.effort)
        self.target_retry_at_ms[key] = max(self.target_retry_at_ms.get(key, 0), now + cooldown_ms)

    def target_retry_due(self, target: FallbackTarget, now_ms: int | None = None) -> bool:
        """True when ``target`` is not benched (or its bench has expired)."""
        now = int(time.time() * 1000) if now_ms is None else now_ms
        return now >= self.target_retry_at_ms.get((target.selector, target.effort), 0)

    def clear_target(self, target: FallbackTarget) -> None:
        """Drop ``target``'s bench mark — it just served a request."""
        self.target_retry_at_ms.pop((target.selector, target.effort), None)

    def clear(self) -> None:
        """Return the route to the primary WITHOUT announcing it.

        Kept for the callers that reset routing state as bookkeeping — a
        ``/model`` switch, a preflight that re-verified auth — where "back on
        the primary" is not news anyone needs. A recovery worth telling the
        front end about (the primary actually served a request again) goes
        through :meth:`clear_settled` instead.
        """
        self.active = None
        self.primary_retry_at_ms = 0
        self.quota_pinned = False
        self.activated_at_ms = 0
        self.probe_eligible = False
        self.next_probe_at_ms = 0
        self.probe_interval_ms = 0
        now_ms = int(time.time() * 1000)
        self.route_epoch_ms = max(self.route_epoch_ms + 1, now_ms)
        self.settled_at_ms = now_ms
        self.settled_fault_kind = None
        self.settled_verified = False
        self.cancel_primary_probe()
        self.notify_probe_wake()

    async def clear_settled(self, reason: str) -> None:
        """Return the route to the primary and NOTIFY ``on_settle``.

        Fires only on the transition (a fallback was actually pinned), so the
        ordinary case — the primary succeeding while it was already the route —
        stays silent rather than spamming the settle hook once per request.
        """
        was_fallback = self.active is not None
        self.clear()
        if was_fallback:
            self.settled_at_ms = self.route_epoch_ms
            self.settled_verified = True
            await self._settle(None, reason)

    async def _settle(self, target: FallbackTarget | None, reason: str) -> None:
        if self.on_settle is None:
            return
        result = self.on_settle(target, reason)
        if inspect.isawaitable(result):
            await result


def parse_selector(selector: str) -> tuple[str, str]:
    provider, _, model_id = selector.partition("/")
    return provider, model_id


# ---------------------------------------------------------------------------
# Pinned-child family policy
# ---------------------------------------------------------------------------
#: How a fallback target relates to a pinned child's launch model, as an
#: ordering rank. VENDOR-level on purpose, and NOT ``model_family()`` from
#: ``model.registry``: that function is a QUOTA-scoping notion ("which cap
#: does this model draw on") with no capability semantics, while the line
#: this policy draws is "the pin's own vendor" vs "a different vendor",
#: because a cross-vendor hop is the silent substitution the pin exists to
#: prevent.
PIN_FAMILY_SAME_MODEL = 0
PIN_FAMILY_SAME_VENDOR = 1
PIN_FAMILY_CROSS_VENDOR = 2


def _route_identity(provider: str, model_id: str, aggregators: "frozenset[str]") -> tuple[str, str]:
    """Normalize a selector to the ``(vendor, model)`` pair it ultimately serves.

    An aggregator route spells the underlying model as ``vendor/model`` after
    its own prefix (``openrouter/anthropic/claude-sonnet-5-5`` serves Anthropic's
    ``claude-sonnet-5-5``), so the SAME model reached directly and through an
    aggregator must compare equal no matter which side of the comparison the
    aggregator is on — the asymmetry review round 1 (F1) reproduced as a child
    failing on its own model. An aggregator id with no vendor segment
    (``openrouter/deepseek-chat``) has nothing to unwrap and keeps its own
    name; a direct route is already ``(provider, model_id)``.
    """
    if provider in aggregators:
        vendor, slash, rest = model_id.partition("/")
        if slash and vendor and rest:
            return vendor, rest
    return provider, model_id


def pinned_family_rank(pin_selector: str, target_selector: str) -> int:
    """Rank ``target_selector`` against a pinned child's ``pin_selector``.

    ``0`` PIN-PRESERVING — the same model through another route, whichever
    side of the comparison the aggregator is on (both sides are unwrapped
    with :func:`_route_identity`, so an aggregator-resolved pin can take its
    own model on the direct route — and a direct pin on an aggregator route;
    the rank cannot depend on which side is aggregated, review round 1, F1);
    ``1`` SAME-VENDOR — a sibling model of the pin's vendor, served directly
    or by an aggregator whose model id's leading segment names that vendor;
    ``2`` CROSS-VENDOR — anything else.

    Pure and total: an unparsable selector ranks cross-vendor, because a
    target this cannot read must not be treated as family. THE one definition
    of the policy — the cascade walk and the quota preflight both call it
    (``is_same_family`` and ``order_pinned_targets`` below are views over it),
    so the two entry points cannot drift into two opinions about which target
    may serve a pinned child.
    """
    pin_provider, pin_model = parse_selector(pin_selector)
    target_provider, target_model = parse_selector(target_selector)
    if not pin_provider or not target_provider:
        return PIN_FAMILY_CROSS_VENDOR
    # Imported at call time like this module's other registry readers: this
    # runs on the request path and `registry` should not ride the import graph
    # of every failover consumer.
    from local_operator.providers.registry import AGGREGATOR_PROVIDERS

    pin_vendor, pin_served_model = _route_identity(pin_provider, pin_model, AGGREGATOR_PROVIDERS)
    target_vendor, target_served_model = _route_identity(
        target_provider, target_model, AGGREGATOR_PROVIDERS
    )
    if pin_vendor == target_vendor and pin_served_model == target_served_model:
        return PIN_FAMILY_SAME_MODEL
    # An aggregator id may BE the pin's model id, or END WITH it, when there
    # is no vendor segment to unwrap (``openrouter/deepseek-chat`` vs
    # ``deepseek/deepseek-chat``); the same model through another route,
    # checked on EITHER side so the rank never depends on which side is the
    # aggregator.
    if target_provider in AGGREGATOR_PROVIDERS and (
        target_model == pin_model or target_model.endswith("/" + pin_model)
    ):
        return PIN_FAMILY_SAME_MODEL
    if pin_provider in AGGREGATOR_PROVIDERS and (
        pin_model == target_model or pin_model.endswith("/" + target_model)
    ):
        return PIN_FAMILY_SAME_MODEL
    if pin_vendor == target_vendor:
        return PIN_FAMILY_SAME_VENDOR
    return PIN_FAMILY_CROSS_VENDOR


def is_same_family(pin_selector: str, target_selector: str) -> bool:
    """Boolean view of :func:`pinned_family_rank` — may a pinned child be
    served here at all (i.e. not cross-vendor). Named separately because that
    is the question the strict filter and the pin's availability flag ask;
    the quota preflight reaches it through :func:`order_pinned_targets`."""
    return pinned_family_rank(pin_selector, target_selector) < PIN_FAMILY_CROSS_VENDOR


def order_pinned_targets(
    pin_selector: str, targets: Sequence[FallbackTarget], *, strict: bool
) -> list[FallbackTarget]:
    """Order fallback targets for a pinned route; ``strict`` also filters.

    Pin-preserving first, then same-vendor, then cross-vendor; the sort is
    stable, so targets of one rank keep their configured order. ``strict`` is
    the explicit ``retry.pinnedFallback: same-family`` opt-in and drops
    cross-vendor targets entirely — a pinned child must not silently land on
    another vendor's model — while the default keeps them, last, so a
    cross-vendor hop is the last resort and still proceeds loudly.
    """
    if strict:
        targets = [target for target in targets if is_same_family(pin_selector, target.selector)]
    ranked = [(pinned_family_rank(pin_selector, target.selector), target) for target in targets]
    ranked.sort(key=lambda pair: pair[0])
    return [target for _rank, target in ranked]


def settle_reason_for_target(
    route_state: "FailoverRouteState",
    target: FallbackTarget,
    reported: ProviderError | None,
) -> str:
    """The settle reason recorded when ``target`` becomes the effective route.

    Every reader of the reason chain forwards it to the user: ``_settle``
    hands it to the session's ``_on_route_settled`` (the notice, and
    ``ModelChangeEvent.reason``) and to the persisted ``active_model_route``
    row. Before this, every transport-driven pin recorded the bare string
    "provider failure", so a transcript could say WHICH model served and
    never WHY the route moved — the blind spot the pin-integrity
    investigation ran into. Only ADDS detail: the leading words "provider
    failure" stay, so a reader matching on them keeps working.
    """
    if reported is None:
        reason = "provider failure"
    else:
        status = f" HTTP {reported.status}" if reported.status else ""
        reason = f"provider failure: {reported.kind or 'unknown'}{status}"
    pin = route_state.launch_pin
    if pin is not None and pinned_family_rank(pin, target.selector) == PIN_FAMILY_CROSS_VENDOR:
        # "Loudly" for the cross-family opt-in: a pinned child crossing to
        # another vendor states it in the reason every reader forwards.
        reason = f"{reason} (cross-vendor descent for pinned {pin})"
    return reason


def _pinned_exhaustion_error(
    pin_selector: str,
    reported: ProviderError | None,
    blocked: Sequence[str],
    same_family_available: bool,
    *,
    strict: bool,
    hops_tried: Sequence[str],
    fallback_off: str | None,
) -> ProviderError:
    """The legible failure a pinned route raises when the walk ends unserved.

    Names the pin, the state and the remedies, because a bare provider error
    would leave the operator to guess that the failure is the policy working
    as designed rather than a misconfiguration. The copy is policy-aware,
    because the policies fail for different reasons: under the strict
    ``retry.pinnedFallback: same-family`` opt-in a silent model substitution
    is deliberately converted into a VISIBLE pinned-child refusal (and the
    refusal names the cross-vendor hops it declined), while under the default
    the walk served nothing because every configured hop was tried and could
    not — so the message names those hops, or says that none is configured,
    or that fallback is switched off. The non-strict arms label the quoted
    error ``Last failure:`` rather than ``Cause:``: the walk's most
    diagnostic error can come from a HOP, so the strict copy's attribution
    would misstate the default's (design review round 1, D4). ``kind="unknown"``
    is explicit: the text quotes a provider message, and letting the
    classifier re-derive a kind from that quote could dress the refusal as the
    provider's own quota error.

    THE FIRST SENTENCE IS THE ACTIONABLE HALF, and that is a measured layout
    constraint rather than a style choice: the failed child's dock row paints
    only its leading cells — the span is ``77 - len(label) - len(role)``,
    ~48-58 for typical child labels (design rounds 1-2, D4) — so the pin, the
    state and the ways out LEAD, and the diagnostics follow. Wording speaks
    the vocabulary of the ``/settings`` page that owns these terms — "hop",
    "allow cross-vendor" — never "target" and never the raw stored value
    (design round 1, D5); the disabled arm names its switch by the row's
    LABEL, looked up from the registry with the stored key only as a
    fallback, for the same reason (design review round 1, D2). Each arm's
    remedy phrase is asserted to land within those leading cells for a
    typical pin.

    The STRICT branch's ``same_family_available`` distinguishes its three
    exhaustion shapes so the note never lies about what was configured:
    same-family hops tried and spent, cross-vendor hops refused by policy,
    or neither configured — the last one reachable in its natural no-chain
    shape (review round 1, F3). The default branch reads ``hops_tried``
    (selectors, deduped, in walk order) and ``fallback_off`` — the tail's
    facts, passed in rather than re-derived here. The retry-disabled fast
    paths in the walk raise this same error with ``fallback_off="retry.enabled"``
    for a pinned child, because with the cascade switched off the tail is
    never reached (agent review round 1, F1; QA round 1, Q-1).
    """
    if reported is None:
        cause = "every route that could serve it failed"
    else:
        status = f" HTTP {reported.status}" if reported.status else ""
        # Every arm closes the cause with its own period; a provider message that
        # already ends in one rendered ".." (agent review round 1, F3).
        message = reported.message.rstrip().rstrip(".")
        cause = f"{reported.kind or 'failure'}{status}: {message}"
    if strict:
        notes: list[str] = []
        if same_family_available:
            notes.append("Every configured same-family hop was tried and could not serve it.")
        if blocked:
            notes.append(
                f"A cross-vendor hop ({', '.join(blocked)})"
                " is configured but refused by retry.pinnedFallback (same family only)."
            )
        if not notes:
            notes.append("No same-family hop is configured.")
        return ProviderError(
            None,
            f"Pin {pin_selector} failed; allow cross-vendor or add a same-family hop."
            f" Cause: {cause}."
            f" {' '.join(notes)}"
            " Fix: add a same-family hop to retry.fallbackChains, or set"
            " retry.pinnedFallback to allow cross-vendor.",
            retryable=False,
            kind="unknown",
        )
    if fallback_off is not None:
        # Name the switch by the LABEL its /settings row wears, not the raw
        # stored key: the page's vocabulary is what the operator acts on
        # (design review round 1, D2). Function-local import, in the idiom of
        # `model.effort`'s ladder read, so this provider module does not drag
        # the settings facade onto the routing stack's import graph; any
        # failure leaves the key standing in.
        switch = fallback_off
        try:
            from local_operator import settings_io

            setting = settings_io.resolve_key(fallback_off)
            if setting is not None:
                switch = setting.label
        except Exception:  # noqa: BLE001 — the copy degrades to the raw key
            switch = fallback_off
        return ProviderError(
            None,
            f"Pin {pin_selector} failed; turn fallback on in /settings ({switch}),"
            " or fix the pinned model."
            f" Last failure: {cause}.",
            retryable=False,
            kind="unknown",
        )
    if not hops_tried:
        return ProviderError(
            None,
            f"Pin {pin_selector} failed; add a hop to retry.fallbackChains."
            f" Last failure: {cause}."
            " No fallback hop is configured.",
            retryable=False,
            kind="unknown",
        )
    return ProviderError(
        None,
        f"Pin {pin_selector} failed; add another hop or fix credentials."
        f" Last failure: {cause}."
        " Every configured hop was tried and could not serve it:"
        f" {', '.join(hops_tried)}."
        " Fix: check the hops' credentials, or add another hop to retry.fallbackChains.",
        retryable=False,
        kind="unknown",
    )


def _pinned_fallback_disabled_error(pin_selector: str, error: ProviderError) -> ProviderError:
    """The legible failure for a pinned child with the cascade switched OFF.

    ``retry.enabled: false`` raises from the retry-disabled fast paths INSIDE
    the attempt loop, before the walk's tail — so the tail's ``fallback_off``
    argument alone could never serve a pinned child there, and the raw
    provider error surfaced instead of the copy this module promises (agent
    review round 1, F1; QA round 1, Q-1). Both fast-path raises call this for
    a pinned route; unpinned routes keep their exact pre-existing raises. The
    chain was never expanded — that expansion is gated on ``retry.enabled`` —
    so the policy flags passed here are the constants by construction.
    """
    return _pinned_exhaustion_error(
        pin_selector,
        error,
        (),
        False,
        strict=False,
        hops_tried=(),
        fallback_off="retry.enabled",
    )


def _carried_effort(base: ModelSpec, target_provider: str, target_model: str) -> str | None:
    """The level a hop may carry from ``base`` onto ``target_provider``.

    An AGGREGATOR target may receive a user's CHOICE but never an automatic
    SEED. ``build_model_spec`` refuses to seed ``reasoning_effort`` on an
    aggregator route at all — the aggregator's own default is not knowable from
    here, and sending a level measurably is not the same request as omitting one
    — but a failover hop reaches that same wire by a second path, so the
    invariant has to be enforced here too or it is only half a rule.

    Without this, a fallback firing was enough to switch reasoning ON for a user
    who never touched the dial. Measured through the real ``spec_for_target``
    and the real ``clients._reasoning_effort`` against the live 424-row
    OpenRouter listing: 18 ``openrouter/anthropic/*`` rows received a ``high``
    the same model does not receive when selected directly, so
    ``openrouter/anthropic/claude-opus-5`` answered two different ways depending
    on how it was reached. The count is 18 rather than the 8 of the previous
    release because this branch's ladder repair gave those dotted ids a ladder,
    and a carried level survives the wire client's membership re-check only
    where a ladder exists.

    The test for "a choice" is ``reasoning_effort != reasoning_default_effort``,
    which is not a heuristic but the DOCUMENTED contract of that pair: the two
    are set to the same value at build time and "diverge as soon as the user
    picks a level" (see ``build_model_spec``), which is precisely what ``/effort
    auto`` relies on to find its way back.

    A DIRECT target is deliberately left alone and still receives
    ``base.reasoning_effort`` as it always has. The seed is arguably not a
    choice there either — an Anthropic base seeding ``high`` carries it onto an
    OpenAI target, where ``high`` is a real level rather than Anthropic's
    documented no-op, across 30 measured direct-to-direct cells. But that
    predates this branch, is unchanged by it, and is a wire change on routes
    this PR is not otherwise touching; it belongs to its own reviewed change,
    not to a remediation round. Scoping the rule to aggregator targets closes
    exactly the defect this branch opened and nothing else.

    ONE case is accepted as indistinguishable: a user who explicitly picks the
    level that already equals the model's default (cycling the ladder all the
    way back around to ``high``) produces a spec byte-identical to the seeded
    one — verified by comparing ``model_dump()`` of both — so that choice is
    dropped on a hop to an aggregator. That is the right answer rather than
    merely the cheap one: asking for the level the model already runs at asks
    for the behaviour omission produces, so the target's own default honours it.
    Separating the two would need a third field recording was-explicitly-set,
    threaded through every writer, the session rebuild and the ``/model``
    switch — real cost on every spec to preserve a distinction that is
    unobservable on the direct route and that the no-seed rule forbids acting on
    for an aggregator anyway. If those states ever need to differ, that field is
    the fix; a sharper predicate here cannot be.
    """
    if base.reasoning_effort is None:
        return None
    if base.reasoning_effort_model_only:
        # A credential retry of the same model is still the suggested route.
        if (base.provider, base.model_id) != (target_provider, target_model):
            return None
        return base.reasoning_effort
    # Imported at call time, like the sibling `build_model_spec` import below:
    # `registry` is a heavier module and this one sits on the request path.
    from local_operator.providers.registry import AGGREGATOR_PROVIDERS

    if target_provider not in AGGREGATOR_PROVIDERS:
        return base.reasoning_effort
    if base.reasoning_effort == base.reasoning_default_effort:
        return None
    return base.reasoning_effort


def spec_for_target(base: ModelSpec, target: FallbackTarget) -> ModelSpec:
    """Build the fallback model's OWN spec, then carry only sampling choices.

    Cloning the primary spec kept its base URL, context window and capabilities;
    a cross-provider fallback could therefore send an OpenAI model to the
    Anthropic endpoint. Model metadata and transport identity belong to the
    target, while temperature/top-p remain session preferences.

    Reasoning effort is the exception in BOTH directions, and has to be. Its
    valid values are a property of the MODEL, so carrying the primary's level
    across a swap sends ``xhigh`` to a model whose ladder stops at ``high`` -
    a 400 on the request that was supposed to rescue the turn. But dropping it
    is not right either: a cascade entry that names no effort should not cost
    the user the level they asked for wherever the fallback accepts it. So an
    explicit ``target.effort`` wins (``auto`` means the TARGET's own default,
    not an inherited primary override), and otherwise :func:`resolve_effort_in`
    keeps the chosen level when the fallback accepts it and falls back to that
    model's own default when it does not — clamped against the target spec's
    OWN ladder, which is what keeps this from disagreeing with the model the
    hop actually runs on (see the call site). Onto an AGGREGATOR target only the
    user's CHOICE rides, never the automatic seed (:func:`_carried_effort`): a
    hop must not be able to switch reasoning on for a user who never touched the
    dial.

    ``supports_sampling_params`` needs no such care here, unlike in the
    clone-based version this replaced: it comes from the target's own
    ``build_model_spec`` rather than from the primary.

    The temperature/top-p CARRY is conditional for the same "this knob belongs
    to the model" reason as the effort clamp above. A sampling value is a
    property of the MODEL (see ``_SAMPLING_POLICY``), so carrying the primary's
    across a hop re-imposes a number the target's own vendor documents against
    — falling back from a 0.2-configured primary onto a Gemini target would
    reinstate precisely the value that makes it loop.

    So the target's OWN policy is authoritative and the primary's values are
    not carried at all. The knob cannot be treated as a session preference the
    way it used to be, because a non-``None`` value on the base spec is
    ambiguous: it may be a user's deliberate choice, but it is just as likely
    the PRIMARY family's own seed (Gemini 2.5's 1.0/0.95), and propagating that
    onto a target whose vendor documents 0.7/0.8 is the same category of error
    this whole policy exists to stop.

    The trade-off is deliberate and asymmetric: a session-level sampling
    preference does not follow a hop onto a family that documents its own
    value, whereas the reverse would re-impose a number documented to cause
    looping or an HTTP 400 on the model that is supposed to RESCUE the turn.
    A per-request override still reaches the wire through
    ``ChatRequest.temperature``, which outranks the spec in
    ``_sampling_params``.
    """
    from local_operator.model.configure import build_model_spec

    provider, model_id = parse_selector(target.selector)
    target_spec = build_model_spec(provider, model_id)
    # Resolve the reset before wire validation: direct providers may not accept
    # literal "auto", while routers may default to it. Keep the route sentinel
    # for identity/snapshot/display; only the request spec gets the resolved dial.
    explicit_effort = target_spec.reasoning_effort if target.effort == "auto" else target.effort
    # `target_spec` already carries its own family's policy from
    # `build_model_spec`, so the sampling knobs are simply left alone here --
    # they are named explicitly rather than omitted so the next reader sees the
    # decision instead of an absence.
    return target_spec.model_copy(
        update={
            "temperature": target_spec.temperature,
            "top_p": target_spec.top_p,
            "reasoning_effort": (
                explicit_effort
                if target.effort is not None
                # Clamped to the nearest rung rather than dropped or defaulted: see
                # `resolve_effort` for why "the model's default" silently inverts
                # a `none`, and why clamping preserves the direction of the ask.
                #
                # Clamped against the TARGET SPEC's ladder, not against the model
                # id. `build_model_spec` above may have taken the ladder from the
                # provider's own listing, while the id-keyed `resolve_effort`
                # only ever consults the hand-transcribed table — so the two
                # disagree exactly where the listing corrected us. For
                # `openai/gpt-5.4-pro` the table would clamp to `low`, a rung the
                # route rejects and the wire client silently drops on its own
                # membership check: a loss of depth under a status band still
                # naming the level, which is worse than a 400 because nothing
                # reports it. The spec is the single source of truth for what
                # this target accepts.
                #
                # `_carried_effort`, not `base.reasoning_effort`: onto an
                # aggregator only a level the user actually CHOSE may ride. The
                # seeded default would otherwise reach an aggregator wire that
                # `build_model_spec` deliberately keeps clear of one.
                #
                # The router's ``auto`` seed carries too (PR #5048 round 2,
                # MAJOR-2): a default-born Radient ``auto`` base holds it in
                # place of the standing ``model_effort``, and
                # ``resolve_carried_effort_in`` maps it back to that standing
                # level on a target whose ladder has no ``auto``.
                else resolve_carried_effort_in(
                    target_spec.reasoning_efforts,
                    target_spec.reasoning_default_effort,
                    _carried_effort(base, target_spec.provider, target_spec.model_id)
                    or (AUTO_EFFORT if base.reasoning_effort == AUTO_EFFORT else None)
                    or target_spec.reasoning_effort,
                )
            ),
            # Fast mode carries as a session PREFERENCE but is clamped by what
            # the target can actually do — the same shape as the effort clamp
            # above, and for the same reason. "Serve this fast" is a wish about
            # latency that stays true across a hop, so dropping it would
            # silently cost the user the dial they set; but the target's own
            # `supports_fast_mode` is authoritative about whether the key may
            # be sent at all, since a route that does not sell the tier rejects
            # it with a 400 on the request meant to RESCUE the turn.
            #
            # `and` rather than a carry: False on either side means off. The
            # target spec is freshly built above, so its support flag is the
            # route's own answer, never the primary's.
            "fast_mode": bool(base.fast_mode and target_spec.supports_fast_mode),
        }
    )


def spec_for_selector(base: ModelSpec, selector: str) -> ModelSpec:
    """Backward-compatible selector-only wrapper."""
    return spec_for_target(base, FallbackTarget(selector))


# ---------------------------------------------------------------------------
# High-level streaming with failover
# ---------------------------------------------------------------------------

# Factories may be sync (the usual case) or async, so the driver awaits when
# it has to. ``WireClient`` is quoted: clients.py imports this module.
ClientFactory = Callable[[ModelSpec], "WireClient | Awaitable[WireClient]"]


@runtime_checkable
class FailoverAuthStore(Protocol):
    """The credential-store slice the failover driver needs.

    Structural rather than the concrete ``AuthStore``: that module imports
    this one, and hosts (plus test doubles) supply only these members.
    """

    async def get_api_key(
        self,
        provider: str,
        session_id: str | None = None,
        *,
        force_refresh: bool = False,
        read_only: bool = False,
        model_id: str = "",
        # Declared so the contract matches what the driver actually sends: the
        # isolated auth re-resolve passes these to ask for a SIBLING without
        # taking any routing decision. A store that omits them still works —
        # the call raises ``TypeError``, the resolver reports no sibling, and
        # the errand keeps its single attempt — but a store that wants the
        # errand to recover has to accept them, and a Protocol that hid them
        # made "legacy stores are fine" rest on a swallowed exception rather
        # than on a stated contract.
        exclude_keys: Collection[str] | None = None,
        exclude_credential_ids: Collection[int] | None = None,
    ) -> str | None: ...  # pragma: no cover

    def rotate_sibling(
        self,
        provider: str,
        session_id: str | None,
        error: BaseException,
        api_key: str | None = None,
        *,
        model_id: str = "",
    ) -> bool: ...  # pragma: no cover


@runtime_checkable
class CredentialLister(Protocol):
    """A store that can enumerate what it holds for a provider.

    Optional, like :class:`OAuthAccessSource`: it exists only so a failure can
    say WHY no bearer was resolved (nothing configured, versus everything
    temporarily blocked). A store without it gets the unqualified wording,
    which is the honest answer when the distinction cannot be checked.
    """

    def list_credentials(self, provider: str) -> "list[StoredCredential]": ...  # pragma: no cover


@runtime_checkable
class OAuthAccessSource(Protocol):
    """A store that can also hand back the identity-carrying OAuth record.

    Deliberately NOT a subclass of :class:`FailoverAuthStore`: the record is
    an optional capability, so the driver tests for this ONE member with an
    ``isinstance`` against this runtime-checkable protocol. A store exposing
    only ``get_api_key`` yields bare bearers instead.
    """

    async def get_oauth_access(
        self,
        provider: str,
        session_id: str | None = None,
        *,
        force_refresh: bool = False,
        read_only: bool = False,
        model_id: str = "",
        #: Same optional exclusion contract as :meth:`FailoverAuthStore.get_api_key`.
        exclude_keys: Collection[str] | None = None,
        exclude_credential_ids: Collection[int] | None = None,
    ) -> "OAuthAccess | None": ...  # pragma: no cover


def _selector_for_request(request: ChatRequest) -> str:
    return f"{request.model.provider}/{request.model.model_id}"


async def _abortable_sleep(delay_ms: int, signal: AbortSignal | None) -> None:
    """Backoff sleep that returns early when the abort signal fires (PR-19)."""
    if delay_ms <= 0:
        return
    if signal is None:
        await asyncio.sleep(delay_ms / 1000)
        return
    loop = asyncio.get_running_loop()
    sleeper = loop.create_task(asyncio.sleep(delay_ms / 1000))
    abort_waiter = loop.create_task(signal.wait())
    try:
        done, _pending = await asyncio.wait(
            {sleeper, abort_waiter}, return_when=asyncio.FIRST_COMPLETED
        )
    finally:
        sleeper.cancel()
        abort_waiter.cancel()
    if abort_waiter in done:
        raise ProviderError(None, signal.reason or "aborted", retryable=False, kind="aborted")


def wrap_transport_error(exc: BaseException) -> ProviderError:
    """A non-``ProviderError`` failure as one, without losing what it was.

    The exception CLASS is kept in the message because for this family it is
    most of the diagnosis and often all of it: ``httpx.ConnectTimeout()`` and
    ``httpx.RemoteProtocolError()`` are routinely raised with no arguments at
    all, and ``ProviderError(None, str(exc))`` turned those into an error that
    printed nothing.

    The kind is stated OUTRIGHT rather than left to the text classifier, because
    the text here is the harness's own and running it through the quota markers
    made the harness misdiagnose its own bugs: a ``KeyError('usage')`` from a
    client parsing a usage block rendered as ``rate limit or quota exceeded``,
    and ``ValueError('insufficient data in chunk')`` did the same. The class name
    IS legitimate evidence of a timeout; nothing in an exception's text is
    evidence about the user's quota.
    """
    detail = str(exc).strip()
    name = type(exc).__name__
    haystack = f"{name} {detail}".lower()
    timed_out = isinstance(exc, (TimeoutError, asyncio.TimeoutError)) or any(
        marker in haystack for marker in _TIMEOUT_MARKERS
    )
    from local_operator.providers.failure_evidence import stamp_transport

    # The socket PHASE rides beside the classification (typed, from the
    # exception's type and cause chain): a dns/connect/tls failure also proves
    # the request was never sent, which ``agent_end.provider_failure`` reports.
    return stamp_transport(_wrapped_transport_error(exc, name, detail, timed_out), exc)


def _wrapped_transport_error(
    exc: BaseException, name: str, detail: str, timed_out: bool
) -> ProviderError:
    return ProviderError(
        None,
        f"{name}: {detail}" if detail else name,
        retryable=True,
        kind="timeout" if timed_out else "transient",
        # PROVENANCE: this failure was observed by our own client, not narrated
        # by a provider. `is_mid_stream_connectivity_loss` needs that distinction
        # and cannot recover it from the text — see `ProviderError.transport`.
        transport=True,
        # The CLASS NAME and the message are not the whole evidence this
        # exception carries, and for the connectivity classifier they are the
        # wrong half: anyio reports a failed connect as
        # `OSError("All connection attempts failed")`, raising it `from` the
        # `OSError` that actually holds the errno. Flattening to text threw that
        # away, so an offline machine and a refused connection became
        # indistinguishable here — the 2026-09-15 incident. Handing the original
        # to the ProviderError keeps it reachable without a second channel.
        transport_cause=exc,
    )


def is_successful_terminal(stop_reason: str, error: str | None) -> bool:
    """A capped answer is a successful call; a refusal is not, even with usage."""
    return stop_reason in ("stop", "length", "toolUse") and not error


def _billed_funding(provider: str, kind: str | None, key: str | None) -> str | None:
    """Refine a bill only from the serving route, never the advertised model."""
    if provider in {"radient", "radient-pass", "radient-key"}:
        # Radient meters the platform account, even when it routes upstream
        # to a different provider or returns a tariff rather than a receipt.
        return "usage_based"
    if provider in {"bedrock", "amazon-bedrock", "aws-bedrock"}:
        # The store wraps IAM profiles/role descriptors as api_key too.
        from local_operator.providers.bedrock.connection import DescriptorError, parse

        try:
            return "api_key" if parse(key or "").uses_bearer else "usage_based"
        except DescriptorError:
            return None
    if kind == "api_key":
        return "api_key"
    if kind == "oauth" and provider in {"google-vertex", "google-vertex-sa", "vertexai"}:
        return "usage_based"
    return None


def _stamp_serving_spec(
    event: StreamEvent, spec: ModelSpec, *, access: Any = None, key: str | None = None
) -> StreamEvent:
    """Copy the on-the-wire serving spec onto a usage-bearing event.

    ``stream_with_failover`` rewrites ``current_request.model`` to the fallback
    that actually served, but the recorder used to read the ORIGINAL
    ``ChatRequest`` and therefore stored every failover success under the
    session primary. Stamping here is the honest channel: a primary success,
    an isolated/naming call (``route_state`` is None), and a mid-turn failover
    all carry the spec that went on the wire for THIS attempt. Events without
    a ``usage`` pass through unchanged so the stream stays byte-for-byte for
    everything the turn actually consumes.
    """
    usage = getattr(event, "usage", None)
    if usage is None:
        return event
    try:
        from local_operator.model.costs import stamp_record_estimate
        from local_operator.providers.account_provenance import account_ref
        from local_operator.providers.registry import env_secret_is_oauth
        from local_operator.session.spend import inference_billing_labels

        # Credential choice belongs to this dispatch, not the provider registry:
        # two attempts on the same provider may spend different payment pools.
        kind = getattr(access, "kind", None)
        if key and (kind is None or not getattr(access, "credential_id", 0)):
            # Env credentials have no stored row and older access wrappers call
            # them api_key even when the resolver selected an OAuth-named env.
            kind = "oauth" if env_secret_is_oauth(key) else (kind or "api_key")
        basis, _ = inference_billing_labels(
            spec.provider, getattr(usage, "usd_cost", None), credential_kind=kind
        )
        funding = None
        provider = spec.provider.strip().lower()
        if basis == "billed":
            # A token by itself isn't evidence of a particular payment source.
            funding = _billed_funding(
                provider, kind if getattr(access, "kind", None) else None, key
            )
        elif (
            basis == "subscription_api_equivalent"
            and kind == "oauth"
            and provider in {"anthropic", "openai", "openai-device"}
            and getattr(usage, "funding", None) == "extra_credits"
        ):
            basis, funding = "billed", "extra_credits"
        # WHICH account served, as an opaque non-secret ref (``None`` for an
        # env/override credential, which has no stored row to attribute to). The
        # OAuth identity rides the access record; ``raw`` is the stored payload
        # for the paths that built the record without the flat fields.
        #
        # The store that owns the row mints the ref (``access.account_ref``): a
        # row-derived ref needs that store's namespace, and a mesh borrower
        # carries the OWNER's. The fallback recomputes only the global OAuth
        # identity ref (no store namespace, so ``None`` for a key).
        ref = getattr(access, "account_ref", None)
        if not (isinstance(ref, str) and ref):
            raw = getattr(access, "raw", None)
            raw = raw if isinstance(raw, dict) else {}
            ref = account_ref(
                spec.provider,
                kind=kind,
                credential_id=int(getattr(access, "credential_id", 0) or 0),
                org_id=getattr(access, "org_id", None) or raw.get("org_id"),
                account_id=getattr(access, "account_id", None) or raw.get("account_id"),
            )
        stamped = usage.model_copy(
            update={
                "provider": spec.provider,
                "model_id": spec.model_id,
                "billing_basis": basis,
                "funding": funding,
                "account_ref": ref,
            }
        )
        # Money, at the ONE seam every provider's usage events pass through. A
        # direct provider (DeepSeek, Anthropic, OpenAI, Gemini, Kimi, xAI) states
        # only tokens on the wire -- only an aggregator precomputes
        # ``usage.cost`` -- so without this the sealed turn records
        # ``usd_cost: null`` and nothing else: indistinguishable from an
        # unpriced call, and impossible to re-price from the record alone. See
        # ``model.costs.stamp_record_estimate`` for the three-way contract; a
        # receipt is never touched and an unpriced route is left alone.
        if isinstance(stamped, Usage):
            stamped = stamp_record_estimate(stamped, spec.provider, spec.model_id)
        return event.model_copy(update={"usage": stamped})
    except Exception:  # noqa: BLE001 — a stamp failure must not drop the event
        return event


def _stamp_input_refusal_recovery(event: StreamEvent, degradations: Sequence[str]) -> StreamEvent:
    """Record a degraded-retry recovery on the turn's END event.

    The payload key is the one durable, machine-visible trace that this turn's
    request is NOT what the caller built: the content screen refused the
    original bytes and the retry that answered carried a narrowed one. It
    rides the established harness-bookkeeping home (``provider_payload`` --
    ``pruned``/``details`` are the existing tenants; wire clients replay
    specific keys and never this one), reaches the transcript through the
    assistant message, and is what the loop turns into the user-facing
    notice. A no-op when no degradation happened, so an ordinary call's events
    stay byte-for-byte what they were.
    """
    if not degradations or not isinstance(event, StreamEndEvent):
        return event
    payload = dict(event.provider_payload or {})
    payload["input_refusal_recovery"] = {"degradations": list(degradations)}
    return event.model_copy(update={"provider_payload": payload})


def _stamp_attempted_selector(event: StreamEvent, spec: ModelSpec) -> StreamEvent:
    """Carry the effective API selector on a MARKED wordless end.

    WHY. The interrupted-turn recovery re-asks the route that actually served
    the failure, and on these turns no ``StreamModelEvent`` exists to name it
    (measured: the OpenRouter route ends wordlessly without one), while the
    REQUEST's model can name a different route than the one that served -- a
    sticky handoff or a driver fallback makes exactly that split. This frame
    is the only place that holds the truth (``spec`` -- the per-attempt
    selector, already consumed by the sibling stampers), so the end itself
    carries it forward and the loop never guesses. FAULT-ONLY: an unmarked
    end is returned unchanged, so every ordinary turn's events stay
    byte-for-byte what they were. The selector is the ATTEMPTED API route,
    not proof of the underlying provider/quantization.
    """
    if not isinstance(event, StreamEndEvent) or not event.retryable_interruption:
        return event
    return event.model_copy(update={"attempted_selector": spec})


def _stamp_failing_selector(event: StreamEvent, spec: ModelSpec) -> StreamEvent:
    """Carry the serving selector on an end that REPORTS a failure.

    FAULT-ONLY: an unmarked end is returned unchanged, so an ordinary turn's
    events stay byte-for-byte what they were.

    WHY the end event and not ``StreamModelEvent``: that frame is published only
    when the context budget changed or the credential is OAuth (see the yield
    above the attempt loop), so on the ordinary API-key path NOTHING tells the
    loop which target served. An in-band refusal — a content filter, which
    ``clients.py`` reports as ``refusal``/``error`` prose rather than an
    exception — therefore had no provenance at all and was attributed to the
    session's SELECTED model. This is the one frame that holds the truth here:
    it is the attempt's own ``spec``, and the same place the sibling stampers
    read it from.
    """
    if not isinstance(event, StreamEndEvent) or not event.error:
        return event
    return event.model_copy(update={"failing_selector": spec})


def _one_turn_scrub_stream_event(request: ChatRequest, event: StreamEvent) -> StreamEvent:
    """Sanitize provider-controlled metadata before any public subscriber.

    Content/argument deltas still flow privately to AgentLoop for final assembly.
    This boundary covers every production provider and retry, so response ids,
    upstream hosts, usage stamps, and errors cannot bypass the final scrub.
    """
    if isinstance(event, StreamStartEvent):
        return event.model_copy(
            update={"response_id": one_turn_public_text(request, event.response_id)}
        )
    if isinstance(event, StreamUsageEvent):
        usage = event.usage.model_copy(
            update={
                "provider": one_turn_public_text(request, event.usage.provider),
                "model_id": one_turn_public_text(request, event.usage.model_id),
            }
        )
        return event.model_copy(update={"usage": usage})
    if isinstance(event, StreamModelEvent):
        provider = one_turn_public_text(request, event.model.provider)
        model_id = one_turn_public_text(request, event.model.model_id)
        if provider is None or model_id is None:
            # Model identity is required by this lifecycle event. Unknown is a
            # fixed safe replacement, never a transformed provider identity.
            provider = provider or "unknown"
            model_id = model_id or "unknown"
        return event.model_copy(
            update={
                "model": event.model.model_copy(update={"provider": provider, "model_id": model_id})
            }
        )
    if isinstance(event, StreamEndEvent):
        update: dict[str, Any] = {
            "provider_payload": None,
            "served_provider": one_turn_public_text(request, event.served_provider),
            # The served-model slug rides the same path as the served host: an
            # aggregator's answer to "which family served this" is
            # provider-controlled text, and dropping it here (or letting it bypass
            # the sanitizer) would leave the one field this gate exists to protect
            # unscrubbed while the ledger still records it.
            "served_model": one_turn_public_text(request, event.served_model),
        }
        if event.usage is not None:
            update["usage"] = event.usage.model_copy(
                update={
                    "provider": one_turn_public_text(request, event.usage.provider),
                    "model_id": one_turn_public_text(request, event.usage.model_id),
                }
            )
        if event.error is not None:
            update["error"] = one_turn_scrubbed_text(
                request,
                event.error,
                "Provider detail withheld for one-turn secret request.",
            )
        for field in ("attempted_selector", "failing_selector"):
            selector = getattr(event, field)
            if selector is not None and (
                one_turn_public_text(request, selector.provider) is None
                or one_turn_public_text(request, selector.model_id) is None
            ):
                update[field] = None
        return event.model_copy(update=update)
    return event


@dataclasses.dataclass
class _PrimaryProbeTracker:
    """In-flight primary probe state observed at the ``stream_with_failover`` boundary.

    Tracking primary probe attempts outside ``_stream_with_failover_events``
    lets ``stream_with_failover`` re-arm ``primary_retry_at_ms`` on every
    non-abort escaping exception (``request``/``billing``, ``fail_closed``,
    mid-stream ``forwarded_any``, ``not retry.enabled``, spent connectivity
    budget) without duplicating guards across every ``raise`` site or catching
    consumer-injected exceptions.
    """

    active: bool = False
    in_primary: bool = False
    retry_after_ms: int = 0
    quota_failure: bool = False
    rearmed: bool = False


@dataclasses.dataclass
class _AttemptLedger:
    """The LAST dispatched request's failure, kept across the whole walk.

    The walk RAISES the most diagnostic failure it saw (``record()`` ranks
    them), which need not be the last request it sent; an external supervisor
    deciding whether that last request could have started work needs exactly
    that request. Kept outside ``_stream_with_failover_events`` for the same
    reason as :class:`_PrimaryProbeTracker`: one stamp at the boundary instead
    of one at every ``raise`` site.
    """

    last: ProviderError | None = None
    failover_state: str | None = None


def _is_abort_error(exc: BaseException, signal: AbortSignal | None) -> bool:
    if isinstance(exc, asyncio.CancelledError):
        return True
    if signal is not None and signal.aborted:
        return True
    return isinstance(exc, ProviderError) and exc.kind == "aborted"


# Optional scheduling notice scoped to one isolated caller and its abort
# signal. Keep it off ChatRequest and the shared session stream: neither a
# parallel turn nor an inherited task with a different signal can satisfy it.
isolated_dispatch: ContextVar[tuple[AbortSignal, asyncio.Future[None]] | None] = ContextVar(
    "isolated_dispatch", default=None
)


def _note_isolated_dispatch(request: ChatRequest, signal: AbortSignal | None) -> None:
    # Only at adapter entry are credentials, request shape and route known.
    # Stream construction precedes their asynchronous preparation.
    if request.isolated and (notice := isolated_dispatch.get()) is not None:
        owner, dispatched = notice
        if signal is owner and not dispatched.done():
            dispatched.set_result(None)


async def stream_with_failover(
    request: ChatRequest,
    auth: FailoverAuthStore,
    settings: Mapping[str, Any] | None,
    client_for: ClientFactory,
    *,
    session_id: str | None = None,
    signal: AbortSignal | None = None,
    route_state: FailoverRouteState | None = None,
) -> AsyncIterator[StreamEvent]:
    """Forward ordinary events unchanged; contain armed metadata at the boundary."""
    probe_tracker = _PrimaryProbeTracker()
    attempts = _AttemptLedger()
    stream = _stream_with_failover_events(
        request,
        auth,
        settings,
        client_for,
        session_id=session_id,
        signal=signal,
        route_state=route_state,
        _probe_tracker=probe_tracker,
        _attempts=attempts,
    )
    try:
        while True:
            try:
                event = await anext(stream)
            except StopAsyncIteration:
                break
            except Exception as exc:
                # The LAST dispatched request rides on whichever error escapes
                # (``agent_end.provider_failure`` describes that request, not the
                # ranked report). Never a self-reference: the reported error IS
                # the last attempt in the common single-request case.
                if (
                    isinstance(exc, ProviderError)
                    and exc.last_attempt is None
                    and attempts.last is not None
                    and attempts.last is not exc
                ):
                    exc.last_attempt = attempts.last
                if (
                    isinstance(exc, ProviderError)
                    and exc.kind != "aborted"
                    and exc.failover_state is None
                    and attempts.failover_state is not None
                ):
                    exc.failover_state = attempts.failover_state
                if (
                    route_state is not None
                    and route_state.active is not None
                    and probe_tracker.active
                    and probe_tracker.in_primary
                    and not probe_tracker.rearmed
                    and not _is_abort_error(exc, signal)
                ):
                    exc_retry_after = (
                        (exc.retry_after_ms or 0) if isinstance(exc, ProviderError) else 0
                    )
                    exc_quota = isinstance(exc, ProviderError) and exc.kind == "quota"
                    exc_permanent = isinstance(exc, ProviderError) and exc.kind in (
                        "auth",
                        "billing",
                        "request",
                    )
                    route_state.rearm_primary_cooldown(
                        max(60_000, probe_tracker.retry_after_ms, exc_retry_after),
                        quota=exc_quota,
                        probe_eligible=(False if exc_permanent else None),
                    )
                    probe_tracker.rearmed = True
                raise
            yield (
                _one_turn_scrub_stream_event(request, event)
                if request.has_one_turn_secrets
                else event
            )
    finally:
        await stream.aclose()


async def _activate_fallback_route(
    route_state: FailoverRouteState,
    target: FallbackTarget,
    *,
    reported: ProviderError | None,
    primary_last_error: ProviderError | None,
    primary_last_retry_after_ms: int,
    probing_primary: bool,
    probe_tracker: _PrimaryProbeTracker | None,
    retry: RetrySettings,
    primary_provider: str,
) -> None:
    """Activate ``target`` on ``route_state`` using primary-scoped pin metadata.

    Extracted from :func:`_stream_with_failover_events` to keep its control-flow
    graph within Pyright's analysis ceiling while preserving both #5447's
    short-burst 429 cooldown sizing and #5482's primary-scoped recovery-probe
    schedule preservation.
    """
    # Recovery-probe eligibility and quota-pin origin come strictly from the
    # primary target's own final failure. When a walk started already pinned on
    # one fallback and is moving to a second fallback without retrying the
    # primary, preserve the primary's existing ``quota_pinned`` flag, cooldown,
    # and probe schedule so a fallback hop's 429 or 503 cannot rewrite why the
    # primary was pinned off.
    preserve_probe_schedule = primary_last_error is None and route_state.active is not None
    # When resuming the already-pinned fallback after a failed primary probe,
    # pass the primary probe's own quota flag so a fallback hop's ``reported``
    # error during loop-back cannot re-set ``quota_pinned``.
    pin_quota = (
        route_state.quota_pinned
        if preserve_probe_schedule
        else (
            probe_tracker.quota_failure
            if probing_primary and probe_tracker is not None and route_state.active == target
            else (
                primary_last_error.kind == "quota"
                if primary_last_error is not None
                else (reported is not None and reported.kind == "quota")
            )
        )
    )
    pin_probe_eligible = (
        is_recovery_probe_eligible(
            primary_last_error,
            retry=retry,
            primary_provider=primary_provider,
        )
        if primary_last_error is not None
        else False
    )
    cooldown_err = primary_last_error if primary_last_error is not None else reported
    cooldown_retry_after_ms = (
        primary_last_retry_after_ms
        if primary_last_error is not None
        else ((reported.retry_after_ms or 0) if reported is not None else 0)
    )
    if (
        cooldown_err is not None
        and cooldown_err.kind == "quota"
        and 0 < cooldown_retry_after_ms <= 15_000
    ):
        # Short burst RPM/TPM 429s advertise a brief retry window; size outer
        # fallback cooldown proportionately instead of a full 60s pin that
        # busts prompt cache over a 2-second burst.
        cooldown_ms = max(15_000, cooldown_retry_after_ms)
    else:
        cooldown_ms = max(60_000, cooldown_retry_after_ms)
    primary_cooldown_ms = 0 if preserve_probe_schedule else cooldown_ms
    # A pin placed on quota evidence (a 429 walk, not a transport outage) is
    # re-probed at every message boundary when ``usageAwareFallback`` is
    # enabled. Transport pins (and quota pins when usage-aware fallback is off)
    # keep the cooldown / probe timer.
    await route_state.activate(
        target,
        settle_reason_for_target(route_state, target, reported),
        cooldown_ms=primary_cooldown_ms,
        quota=pin_quota,
        probe_eligible=pin_probe_eligible,
        probe_initial_delay_ms=(retry.recovery_probe_initial_delay_ms if pin_probe_eligible else 0),
        probe_interval_ms=(retry.recovery_probe_interval_ms if pin_probe_eligible else 0),
        preserve_probe_schedule=preserve_probe_schedule,
    )
    if reported is not None:
        route_state.settled_fault_kind = reported.kind


async def _stream_with_failover_events(
    request: ChatRequest,
    auth: FailoverAuthStore,
    settings: Mapping[str, Any] | None,
    client_for: ClientFactory,
    *,
    session_id: str | None = None,
    signal: AbortSignal | None = None,
    route_state: FailoverRouteState | None = None,
    _probe_tracker: _PrimaryProbeTracker | None = None,
    _attempts: _AttemptLedger | None = None,
) -> AsyncGenerator[StreamEvent, None]:
    """Stream one provider call with tier-1 + tier-2 failover.

    ONE rotation path (PR-04/05): failures are classified here, but every
    key decision — refresh-same-account (b), sibling rotation (c), the
    ordinary-401 single-switch cap — is delegated to
    :func:`resolve_next_key`. The driver never rotates directly.

    Transport-retryable errors (429/5xx/timeout/network) consume an
    INDEPENDENT retry budget (``retry.max_retries``) with backoff on the
    SAME credential before any rotation (PR-06); the budget resets when the
    credential changes.

    Events are forwarded as they arrive, so once anything has been yielded a
    mid-stream failure is re-raised: partial output cannot be un-shown. A
    ``request.replayable`` call opts out of that by BUFFERING instead of
    forwarding, which is what extends retry coverage to the one-shot errands
    (compaction summary, auto-naming) whose streams used to die permanently on
    a single stalled read — see the field's own docstring.

    Raises :class:`ProviderError` with the most diagnostic failure seen — see
    :func:`error_report_score` — when every option is spent.
    """
    retry = RetrySettings.from_settings(settings)
    primary_selector = _selector_for_request(request)
    primary_target = FallbackTarget(primary_selector, request.model.reasoning_effort)

    if request.model.provider == "google-ai-ultra":
        # Unlike metered provider pools, this grant pays from one chosen
        # account's allowance. A failed resolve must not trigger any rotation,
        # downgrade, or an earlier request's pinned fallback.
        retry = dataclasses.replace(retry, enabled=False)
        route_state = None

    if request.isolated:
        # DECORATION: at most one attempt on the model it named — with one
        # sanctioned exception, the single auth re-resolve latched below — and
        # no reach into anything the concurrent turn depends on. Expressed by
        # disabling retry rather than by a second code path, because "retry
        # disabled" already means exactly the three things needed here — no
        # fallback chain below, no transport-retry budget, and no credential
        # rotation (every rotation `continue` sits behind a `retry.enabled`
        # raise; the auth exception does not rotate anything, it re-READS).
        # Dropping the route state removes the fourth: a decorative call
        # neither pins the session to a fallback nor clears a pin the turn is
        # relying on. The fifth is not expressible here — the credential
        # cascade takes routing decisions of its own on a read — so the resolve
        # below is asked for read-only (`read_only=request.isolated`).
        retry = dataclasses.replace(retry, enabled=False)
        route_state = None

    if request.same_route_retry:
        # SINGLE ATTEMPT on the SAME machine: a recovery re-ask for an
        # interrupted turn goes back to the provider/model that actually
        # served the failed attempt, so the three denials ``isolated``
        # expresses by retry-off apply here too -- no fallback chain (the
        # chain gate below reads ``retry.enabled``), no transport-retry
        # budget, no credential rotation (every rotation ``continue`` sits
        # behind a ``retry.enabled`` raise) -- plus dropping route state so
        # the recovery neither reads nor rewrites the session's fallback pin.
        #
        # It is NOT isolated: the resolve below stays a normal WRITE (a
        # recovery re-ask is a real turn on the real cascade, subject to every
        # account/quota constraint of the credential it lands on), the request
        # keeps its ordinary errand/cache/account semantics, and it earns no
        # special auth re-resolve -- a recovery whose credential fails STOPS
        # with that failure as its reason rather than walking the pool. With
        # retries disabled globally this copy changes nothing, which is the
        # point: the recovery was never a retry budget, it is one re-ask.
        retry = dataclasses.replace(retry, enabled=False)
        route_state = None

    # The isolated errand's ONE rotation-class re-resolve has been spent.
    # Latched per REQUEST so a pool of dead keys cannot turn a decorative call
    # into a walk: the errand makes at most TWO AUTH attempts, and the second
    # only when the failure is on the class the TURN's own rotation acts on
    # (`is_rotation_eligible`) AND the read-only re-resolve produced a bearer
    # that differs from the one the provider just rejected — a sibling if the
    # pool has one, otherwise the same account force-refreshed.
    #
    # "Two auth attempts", not "two wire attempts": the pre-existing fast-mode
    # refusal re-ask (below, and deliberately NOT gated on `retry.enabled`)
    # can add one same-key attempt at standard speed before this latch is ever
    # consulted, so a fast-mode model's errand can reach three requests. That
    # path is older than this one and is left exactly as it was.
    isolated_auth_resolved = False

    # PIN MARKER: a child launched on a resolved model carries the model it
    # was launched on (``FailoverRouteState.launch_pin``, set once at child
    # build by ``harness/subagent.py``). Every pin policy below is gated on
    # it; a parent session and an inherit-child never carry one, so their
    # routing stays byte-for-byte unchanged.
    pin_selector = route_state.launch_pin if route_state is not None else None
    pinned = pin_selector is not None

    targets = [primary_target]
    # Pin policy state; the tail of the walk reads it to raise a legible
    # failure — policy-aware copy — instead of dressing a policy-forced
    # refusal as a bare provider error. STRICTNESS is a property of the (pin,
    # policy) pair, NOT of whether a chain happens to expand: with fallbacks
    # on, a pinned child with NO chain still fails VISIBLY with copy that
    # names the policy in force (review round 1, F3). The two flags stay
    # empty when no chain contributed candidates, which is exactly the shape
    # the strict branch of `_pinned_exhaustion_error` reads; the default
    # branch reads `full_targets` and the retry switches instead.
    pinned_strict = False
    pinned_blocked: list[str] = []
    pinned_family_available = False
    # Whether a chain is CONFIGURED for the primary, independent of what the
    # pin policy filters out of it: the borrowed-quota tail may only say "no
    # fallback is configured" when that is literally true (review round 1, F2).
    chain_configured = False
    if retry.enabled and retry.model_fallback:
        if pinned and pin_selector is not None:
            pinned_strict = retry.pinned_fallback != PINNED_FALLBACK_CROSS_FAMILY
        chain = resolve_chain(primary_selector, retry.fallback_chains)
        chain_configured = bool(chain)
        if chain:
            candidates = expand_fallback_targets(
                primary_selector, chain, primary_effort=request.model.reasoning_effort
            )
            if pinned and pin_selector is not None:
                # A PINNED child descends in same-family order; under the
                # explicit strict opt-in it never enters a cross-vendor
                # target at all, while the default keeps them — last,
                # announced. ORDER and FILTER both go through the one
                # predicate in `pinned_family_rank`, shared with the quota
                # preflight (`model.configure._first_available_fallback`), so
                # the walk and the message boundary cannot form two opinions
                # about which targets may serve a pinned child.
                pinned_family_available = any(
                    is_same_family(pin_selector, candidate.selector) for candidate in candidates
                )
                if pinned_strict:
                    pinned_blocked = [
                        candidate.selector
                        for candidate in candidates
                        if not is_same_family(pin_selector, candidate.selector)
                    ]
                candidates = order_pinned_targets(pin_selector, candidates, strict=pinned_strict)
            for candidate in candidates:
                if candidate not in targets:
                    targets.append(candidate)
    # The list as CONFIGURED, kept before the route-state trim below: the
    # loop-back sweep at the bottom of the walk re-checks the whole waterfall,
    # including targets the pin's cooldown excluded from the first pass. A
    # strict pin's cross-vendor exclusions are already applied by construction
    # above, so the sweep cannot be a back door around the pin policy.
    full_targets = list(targets)
    fallback_off = (
        "retry.enabled"
        if not retry.enabled
        else "retry.modelFallback" if not retry.model_fallback else None
    )
    hops_tried = tuple(dict.fromkeys(t.selector for t in full_targets if t != primary_target))
    exhaustion_failover_state = (
        "disabled"
        if fallback_off is not None
        else ("exhausted" if hops_tried else "none_configured")
    )
    if _attempts is not None:
        # Only propagate ``"disabled"`` / ``"none_configured"`` to early-exit
        # raises (non-failover primary 400/403, mid-stream cuts, ``fail_closed``,
        # input refusals, connectivity loss). ``"exhausted"`` is stamped
        # exclusively at the genuine walk-exhaustion tail once configured hops
        # have actually been walked.
        _attempts.failover_state = (
            exhaustion_failover_state if exhaustion_failover_state != "exhausted" else None
        )
    probing_primary = False
    probe_reason = "primary model recovered"
    if route_state is not None:
        # Non-turn helpers (compaction, aside, clearance, project_sync,
        # compaction_advisor) run with ``isolated=False`` to share the active
        # route, but must NOT consume a pending primary probe or emit recovery
        # switches from inside a background helper call.
        consumed_probe = route_state.consume_primary_probe() if request.purpose == "turn" else None
        if route_state.active in targets:
            active_idx = targets.index(route_state.active)
            if consumed_probe is not None:
                probing_primary = True
                probe_reason = consumed_probe
                if active_idx > 0:
                    # Probe the primary first; if it still fails, resume the
                    # already-settled fallback directly without churning
                    # through intermediate hops above the pin. ``full_targets``
                    # still keeps them for the loop-back sweep if active fails.
                    targets = [primary_target, *targets[active_idx:]]
            else:
                targets = targets[active_idx:]
        elif consumed_probe is not None:
            probe_reason = consumed_probe
            probing_primary = route_state.active is not None
    if _probe_tracker is not None:
        _probe_tracker.active = probing_primary

    reported: ProviderError | None = None
    reported_score = -1
    # Track the PRIMARY target's own final failure separately from ``reported``
    # (which ranks failures across all hops): recovery-probe eligibility must be
    # decided solely from why the primary failed, never from a later fallback
    # hop's error.
    primary_last_error: ProviderError | None = None
    primary_last_retry_after_ms = 0
    clients: dict[tuple[str, str | None], "WireClient"] = {}
    rng = random.Random()

    def record(error: ProviderError, *, primary: bool, target: FallbackTarget) -> None:
        """Offer ``error`` the reported-error slot, keeping the best so far.

        ``>=`` so that at equal rank the LATEST attempt wins, which is the
        long-standing behaviour within one selector.

        EVERY error that does not win the slot is logged, not just a fallback's.
        Only one failure can reach the frame, and picking the most diagnostic one
        means the others now go somewhere the user cannot see — so they have to
        go somewhere the reader of a log file can. A 429 on the first key
        followed by "api key is invalid or revoked" on the sibling reports the
        429 correctly and would otherwise mention the revoked credential
        nowhere at all.
        """
        nonlocal reported, reported_score
        # BEFORE the slot decision, and before every log line below: an error
        # that loses the slot is only ever read by whoever follows the log, so
        # a model name attached only on the winning branch would leave exactly
        # the failures nobody else can see unattributed.
        _attribute_failure(error, target, primary_selector)
        score = error_report_score(error, primary=primary)

        def diagnostic(error: ProviderError) -> str:
            # Provider prose can quote the raw request. The loop's later scrub
            # cannot retract a line already written by credential rotation.
            if request.has_one_turn_secrets:
                return one_turn_safe_log_detail(request, error)
            return error.describe()

        if score >= reported_score:
            if reported is not None:
                logger.warning("superseded by a more diagnostic failure: %s", diagnostic(reported))
            reported, reported_score = error, score
        else:
            logger.warning(
                "%s failed: %s",
                "requested model" if primary else "fallback selector",
                diagnostic(error),
            )

    # One walk down the cascade, then AT MOST one more. The second sweep exists
    # because "every target failed once" is not the same fact as "every target
    # is exhausted": by the time the walk reaches the end of the chain, the
    # failures at the top are minutes old — a 60s credential block written by
    # another process has expired, a transient outage has passed, a short rate
    # limit has reset — and targets the route-state pin trimmed off the first
    # pass were never asked at all this turn. Dying without looking again
    # reports exhaustion the harness has not actually verified.
    #
    # Bounded and discriminating, so the loop-back cannot become a hammer:
    # exactly one extra sweep per call, revisiting only targets that were never
    # walked this turn or whose failure was the kind that heals on its own
    # (quota/timeout/transient — see the `recoverable` marks below). A 400 the
    # provider meant, or a bearer it rejected past rotation, gets no second ask:
    # the same bytes would get the same answer.
    pending = list(targets)
    if route_state is not None:
        # Fallbacks that exhausted their provider within the cooldown window
        # sit out the first pass — re-paying their failure (one "provider
        # failure" notice plus a serial timeout per dead target, on every
        # message boundary) is the waterfall replay this bench exists to stop.
        # Filtered HERE rather than skipped inside the walk so a benched
        # target can never be the last pending item and starve the loop-back
        # sweep below, which is what still owes every filtered target a visit
        # (they are never added to `walked`): the bench delays a target, it
        # never removes the last route to a served turn. Two exemptions: the
        # primary, whose suppression is the route pin plus the preflight's
        # metered probe and never this bench, and the pinned route itself,
        # which is the target the session is actually running on — benching
        # it would orphan the very route the trim above started the walk
        # from. Either exemption also guarantees the first pass is non-empty.
        pending = [
            candidate
            for candidate in pending
            if candidate == primary_target
            or candidate == route_state.active
            or route_state.target_retry_due(candidate)
        ]
    walked: set[tuple[str, str | None]] = set()
    recoverable: set[tuple[str, str | None]] = set()
    # PR-D (Root 0): targets whose credential owner was SILENT after this device's
    # lease from it ran out, each with the store's keyless waiter. Non-empty, the
    # loop-back below waits for the owner (bounded, abortable, no dials) instead of
    # sweeping at once; ``owner_waited_s`` is how long it waited, for the sentence a
    # still-absent owner's revisit reports. See ``_await_owner_return``.
    owner_waits: dict[tuple[str, str | None], Any] = {}
    owner_waited_s: float | None = None
    # Server-fault spend per target, carried ACROSS the sweeps: the per-turn
    # ceiling is about what one provider receives, and a loop-back that reset
    # the counter would quietly double it.
    server_faults_by_target: dict[tuple[str, str | None], int] = {}
    shortest_retry_after_ms: int | None = None
    looped_back = False
    # Degraded re-asks a provider INPUT refusal has earned ON THIS CALL, and
    # what each attempt removed. Call-scoped rather than per target: the
    # ladder exists because the BYTES were refused, and the narrowing rides on
    # the request, so a retry that continues the walk must keep spending the
    # same allowance instead of opening a fresh ladder per target.
    input_refusal_retries = 0
    input_refusal_degradations: list[str] = []
    # Identical re-asks a provider MEDIA-DOWNLOAD failure has spent ON THIS
    # CALL (see `is_media_download_failure`). Call-scoped like the refusal
    # allowance above, for the same shape of reason: the allowance describes
    # the REQUEST, not a target -- once it is spent the walk raises rather
    # than hopping, so no hop can inherit or reset it.
    media_download_retries = 0
    while pending:
        target = pending.pop(0)
        selector = target.selector
        if _probe_tracker is not None:
            _probe_tracker.in_primary = target == primary_target
            if target == primary_target:
                _probe_tracker.retry_after_ms = 0
                _probe_tracker.quota_failure = False
                _probe_tracker.rearmed = False
        if signal is not None and signal.aborted:
            raise ProviderError(None, signal.reason or "aborted", retryable=False, kind="aborted")

        is_primary = selector == primary_selector
        provider, _model_id = parse_selector(selector)
        route_key = (selector, target.effort)
        spec = request.model if target == primary_target else spec_for_target(request.model, target)
        walked.add(route_key)
        if (
            looped_back
            and server_faults_by_target.get(route_key, 0) >= MAX_SERVER_FAULT_REQUESTS_PER_TURN
        ):
            # A revisit must not become a top-up: this target already aimed the
            # turn's whole server-fault allowance at its provider, and the
            # loop-back exists to catch freed capacity, not to keep spending
            # against an outage. Checked BEFORE the route-state activation
            # below, so a target the sweep refuses to ask cannot capture the
            # session's route pin on its way out (review R1-F1).
            continue
        client = clients.get(route_key)
        if client is None:
            built = client_for(spec)
            client = await built if inspect.isawaitable(built) else built
            clients[route_key] = client
        # ``with_model`` rather than a bare ``model_copy``: the generation bound
        # lives on the request and ``model_copy`` cannot re-run the validator, so
        # a straight copy carried the primary's bound onto a fallback that
        # publishes a smaller ceiling (34 shipped rows publish under 20K, e.g.
        # ``gemini-2.0-flash-exp`` at 8,192 -- an ask above the target's own
        # published maximum) and kept a small primary's ask on a large fallback.
        # ``with_model`` re-derives a POLICY-filled bound against the new spec and
        # carries a caller's named ask untouched (review M1 / QA Q5).
        # Once this call's input has been narrowed, the narrowing follows the
        # request wherever the walk goes: a hop to another target must not
        # restore the bytes a content screen refused (review B1 -- a hop is
        # not a licence to re-send them), and the end-event stamp must stay
        # true for whichever attempt answers (QA Q-1).
        pristine = request if target == primary_target else request.with_model(spec)
        current_request = _request_with_degradations(
            _request_naming_serving_model(pristine), input_refusal_degradations
        )
        if (
            route_state is not None
            and getattr(current_request.model, "fast_mode", False)
            and route_state.fast_refused_for(f"{spec.provider}/{spec.model_id}")
        ):
            # This route already refused fast mode for this session's account
            # (see `FailoverRouteState.fast_refused`). Ask at standard speed
            # from the start rather than paying the refused attempt again.
            #
            # `with_model` even though this is the SAME model with the speed dial
            # off: one rule for every re-aiming of a request, so no reader has to
            # work out which of the `model_copy` calls beside it happen to be
            # safe. The re-derivation is idempotent here -- the spec's published
            # ceiling is untouched by `fast_mode`.
            current_request = current_request.with_model(
                current_request.model.model_copy(update={"fast_mode": False})
            )
        if (
            route_state is not None
            and target != primary_target
            and not (request.purpose != "turn" and route_state.active == target)
        ):
            await _activate_fallback_route(
                route_state,
                target,
                reported=reported,
                primary_last_error=primary_last_error,
                primary_last_retry_after_ms=primary_last_retry_after_ms,
                probing_primary=probing_primary,
                probe_tracker=_probe_tracker,
                retry=retry,
                primary_provider=request.model.provider,
            )
        state = AuthRetryKeyState()
        error: BaseException | None = None
        access: "OAuthAccess | None" = None  # credential record for this attempt
        current_token: str | None = None
        transport_retries = 0
        # Patient retries spent waiting out a CONNECTIVITY LOSS (machine offline).
        # Kept SEPARATE from `transport_retries` because the two size opposite
        # things: the fast transport budget must stay small so a 5xx does not
        # crawl, while this rides out a minutes-long reconnect. It also does not
        # feed the server-fault counters or rotation — when there is no network,
        # every credential and every fallback provider is equally unreachable,
        # so this path retries the SAME target in place until the network comes
        # back (or the patient budget is spent), never rotating on the strength
        # of a failure the credential did not cause.
        connectivity_retries = 0
        # Per-target, like the connectivity budget: a flap is a fact about
        # this gateway's catalogue, so the allowance belongs to the target, not
        # the credential (rotation does not reset it) and not the turn.
        model_flap_retries = 0
        retry_same_key = False
        # Deferred fast-mode refusal for plain 429s: only latch after standard
        # speed actually serves cleanly so a true account-wide 429 does not
        # permanently flip the user's fast dial off.
        pending_fast_refusal: tuple[str, str] | None = None
        # Requests aimed at THIS target's provider that came back a server-side
        # fault, counted across every credential it rotates through.
        #
        # Per target, not per turn. A turn-wide counter let the primary's storm
        # spend the whole allowance and leave each fallback a single attempt
        # with no retries -- so a fallback that would have succeeded on its
        # second try never got one, which defeats the entire point of having a
        # chain. Each provider is a different service having a different day,
        # and the ceiling is about what ONE provider receives. Loaded from the
        # cross-sweep ledger so the loop-back sweep finishes the same ceiling
        # instead of opening a second one; a revisited target whose ledger is
        # already spent was skipped at the top of this walk, before it could
        # touch the route pin.
        server_fault_requests = server_faults_by_target.get(route_key, 0)
        quota_recovery_attempted = False
        # Attempts this target's FIRST bearer spent before rotation started, so
        # the restore below can hand back the remainder of the user's budget
        # instead of a fresh one.
        spent_before_rotation = 0
        # The last credential that actually produced a bearer, and whether its
        # configured budget has already been handed back once rotation ran out.
        last_access: "OAuthAccess | None" = None
        exhausted_budget_restored = False
        # The longest reset THIS target's own errors advertised, for sizing its
        # bench below. Tracked per target rather than read from `reported`,
        # which keeps the most diagnostic error of the WHOLE walk and would
        # bench this target for another provider's quota reset.
        target_retry_after_ms = 0
        target_quota_failure = False
        target_non_abort_failure = False

        def _note_target_error(err: ProviderError) -> None:
            nonlocal target_retry_after_ms, target_quota_failure, target_non_abort_failure
            nonlocal primary_last_error, primary_last_retry_after_ms
            target_retry_after_ms = max(target_retry_after_ms, err.retry_after_ms or 0)
            target_quota_failure = target_quota_failure or err.kind == "quota"
            target_non_abort_failure = target_non_abort_failure or err.kind != "aborted"
            if target == primary_target:
                primary_last_error = err
                primary_last_retry_after_ms = target_retry_after_ms
                if _probe_tracker is not None:
                    _probe_tracker.retry_after_ms = target_retry_after_ms
                    _probe_tracker.quota_failure = target_quota_failure

        while state.attempts <= AUTH_RETRY_MAX_ATTEMPTS:
            if signal is not None and signal.aborted:
                raise ProviderError(
                    None, signal.reason or "aborted", retryable=False, kind="aborted"
                )
            if not retry_same_key:
                from local_operator.providers.account_affinity import (
                    endpoint_mode_resolver,
                    selection_context,
                )

                with selection_context(
                    current_request,
                    retry.account_selection_policy if settings is not None else None,
                    endpoint_mode=endpoint_mode_resolver(client, current_request),
                ):
                    access = await _resolve_access_for_provider(
                        auth,
                        provider,
                        session_id,
                        state,
                        error,
                        read_only=request.isolated,
                        model_id=spec.model_id,
                        scoped_blocks=retry.usage_aware_fallback,
                    )
                token = access.access_token if access is not None else None
                if token != current_token:
                    if not exhausted_budget_restored:
                        # Attempts already charged to this bearer, INCLUDING the
                        # one the rotation cycle itself spends re-presenting it
                        # after a refresh. Missing that one is a whole extra
                        # request against a provider that is already failing.
                        spent_before_rotation = max(spent_before_rotation, transport_retries + 1)
                    current_token = token
                    transport_retries = 0  # fresh credential ⇒ fresh budget
                # Isolated requests take this too: they skip the preflight
                # entirely, so without the probe an errand would die on
                # "all credentials unusable" behind blocks the usage endpoint
                # says are stale. The probe only CLEARS blocks a fresh
                # verdict supersedes — it never writes one, never pins — so
                # it cannot move the concurrent turn's routing the way a
                # block or pin would. Gated on the same opt-in as the
                # preflight: it costs one usage fetch per blocked row, and a
                # session that has not asked for usage-aware routing keeps
                # the cheaper verdict-only behaviour.
                if (
                    access is None
                    and retry.usage_aware_fallback
                    and not quota_recovery_attempted
                    and (error is None or is_usage_limit_error(error))
                ):
                    # Every resolve path came back empty on a quota-shaped
                    # situation (or on the very first resolve, before any
                    # error exists): the cascade is hiding accounts behind
                    # quota blocks, and a family-scoped block can be hiding
                    # an account that serves THIS family. Probe the blocks
                    # before declaring the provider dead — at most once per
                    # target, so a provider whose usage endpoint disagrees
                    # with its wire answers cannot loop the walk.
                    quota_recovery_attempted = True
                    recovered = await _recover_quota_blocked(
                        auth,
                        provider,
                        spec.model_id,
                        reserve_percent=retry.usage_reserve_percent,
                    )
                    if recovered is not None:
                        access = recovered
                        error = None
                if access is None and error is not None:
                    # Rotation is exhausted: no other credential exists. The
                    # small pre-rotation allowance exists ONLY to get a turn
                    # moving to another account, so with nowhere to go the
                    # bearer already in hand finishes the budget the user
                    # configured -- once. Without this a lone credential, and
                    # the last account standing during an outage, lost every
                    # retry past the allowance (the regression rounds 2 and 3
                    # both filed).
                    if (
                        not exhausted_budget_restored
                        and last_access is not None
                        and spent_before_rotation <= retry.max_retries
                        and is_server_side_failure(error)
                        and server_fault_requests < MAX_SERVER_FAULT_REQUESTS_PER_TURN
                    ):
                        exhausted_budget_restored = True
                        access = last_access
                        # Carry the attempts already spent, and re-pin
                        # `current_token`, so the restored pass finishes the
                        # user's budget rather than starting a second one.
                        #
                        # Both halves are load-bearing. Rotation returning
                        # nothing makes `token` None, which trips the
                        # `token != current_token` reset a few lines above and
                        # zeroes the counter; re-pinning here stops the NEXT
                        # pass doing the same thing again. Without this a lone
                        # credential spent 2 x (max_retries + 1) requests
                        # against one provider -- twice the configured budget,
                        # in a change whose whole purpose is to stop hammering a
                        # provider that is already failing.
                        #
                        # `spent_before_rotation <= max_retries` above is part of
                        # the same contract, and the comparison is inclusive on
                        # purpose. `transport_retries` counts retries, so a
                        # bearer that has spent exactly `max_retries` has issued
                        # `max_retries + 1` requests and has none left; but the
                        # allowance can also land ON the budget (at
                        # `maxRetries: 4` the pre-rotation allowance of 3 makes
                        # `spent_before_rotation` 4), and an exclusive test
                        # skipped the restore there and cost the user their last
                        # request. Only that one value diverged, which is why a
                        # sweep of every setting -- not a sample -- is what the
                        # test does. `maxRetries: 0` is still exactly one
                        # request: `max()` below leaves the counter at the
                        # budget, so no retry is allowed through.
                        # Never LESS than what has already been spent: the
                        # restored pass finishes the configured budget, it does
                        # not reopen it. With a small `max_retries` the
                        # pre-rotation allowance can already have met or passed
                        # the budget, in which case there is nothing to restore
                        # and the loop simply ends.
                        transport_retries = max(spent_before_rotation, transport_retries)
                        current_token = last_access.access_token
                        error = None
                    else:
                        refused = _borrowed_refresh_refusal(auth, provider)
                        if refused is not None:
                            record(refused, primary=is_primary, target=target)
                            _note_target_error(refused)
                        break  # rotation exhausted for this provider
                if access is None and not _provider_allows_missing(provider):
                    # "No API key configured" is only true when the provider has
                    # NO credential at all. Said unconditionally it was actively
                    # misleading: a signed-in OAuth account that was merely
                    # rate-limited (blocked) resolves to None here too, and the
                    # reported frame sent the user off to configure a key they
                    # already had -- the reported `No API key configured for
                    # provider 'openai'` on an account signed in via OAuth.
                    # A borrowed quota refusal is recorded WITHOUT its "what
                    # next" tail: the error the turn ends on is chosen later
                    # (the primary outranks every hop), so a tail written here
                    # could promise a hop that has since failed. The walk's
                    # end adds it once, from the final state.
                    missing = _no_credential_error(auth, provider, model_id=spec.model_id)
                    waiter = owner_waits.get(route_key)
                    if (
                        waiter is not None
                        and owner_waited_s is not None
                        and _owner_wait_hint(auth, provider) is not None
                    ):
                        # The sweep after a wait found the owner STILL away: say so,
                        # with how long this turn waited (PR-D). Same class and the
                        # same pre-wire stamp as the sentence it replaces.
                        missing = _owner_wait_expired_error(waiter, owner_waited_s) or missing
                    record(missing, primary=is_primary, target=target)
                    # A borrowed quota refusal states the owner's reset; a fallback
                    # hop that is benched below waits it out like a local 429's
                    # advertised reset, instead of re-asking a resting pool each
                    # message. Errors without one leave the bench floor as it was.
                    _note_target_error(missing)
                    if missing.retryable:
                        # Retryable means blocked-not-absent: backoffs expire on
                        # their own (and other processes release credentials),
                        # so the loop-back sweep may find this provider
                        # serviceable again. A genuinely unconfigured provider
                        # is not retryable and gets no second visit.
                        recoverable.add(route_key)
                        if retry.enabled and not looped_back:
                            hint = _owner_wait_hint(auth, provider)
                            if hint is not None:
                                owner_waits[route_key] = hint
                    break
                error = None
            retry_same_key = False
            if access is not None:
                last_access = access
            key = access.access_token if access is not None else None
            if provider == "google-ai-ultra" and access is not None:
                from local_operator.providers.google_ai_ultra_client import (
                    allowance_error,
                )
                from local_operator.providers.usage import google_ai_ultra_observation

                observation = google_ai_ultra_observation(access.raw or {})
                if observation is not None and observation[1] is not None:
                    remaining_ms = observation[1] - int(time.time() * 1000)
                    if remaining_ms > 0:
                        raise _attribute_failure(
                            allowance_error(remaining_ms, request_sent=False),
                            target,
                            primary_selector,
                        )
            if current_request.model.auth_route_default:
                from local_operator.model.configure import auth_route_spec

                # The cascade may skip or refresh the row seen at startup, or
                # rotate again after an error. Bind only the omitted model to
                # this attempt's bearer so transport and model always agree.
                resolved = auth_route_spec(current_request.model, access)
                if resolved is not current_request.model:
                    current_request = current_request.with_model(resolved)
                    spec = resolved
                    yield StreamModelEvent(model=resolved)
            if provider == "openai" and access is not None:
                from local_operator.model.configure import context_spec_for_access

                # Resolve after EVERY account selection, even when the selector
                # is unchanged. Metadata is local budget, not a provider wire flag.
                #
                # Resolved from the REQUEST's model, not the route `spec`, and
                # the difference is a hang. The loop clamps knobs onto
                # `current_request.model` as it goes — the fast-mode latch above
                # and the refusal retry below both rewrite `fast_mode` there —
                # while `spec` stays the unclamped route. Rebinding from `spec`
                # restored `fast_mode=True` on every attempt, so a refused fast
                # request re-asked for fast on its "standard" retry, was
                # refused again, and spun with no attempt counter and no sleep
                # (15,592 attempts in 8 s, review round 5 F15). The budget
                # comparison keeps reading `spec` because that is what a change
                # in budget is a change FROM.
                resolved = await asyncio.to_thread(
                    context_spec_for_access, current_request.model, access, settings
                )
                changed_budget = any(
                    getattr(resolved, key) != getattr(spec, key)
                    for key in ("context_window", "default_context_window", "max_context_window")
                )
                spec = resolved
                # Same re-derivation as the fallback hop above: an OAuth-resolved
                # spec can publish a different output ceiling than the one the
                # bound was computed from, and ``model_copy`` would not notice.
                current_request = current_request.with_model(resolved)
                # An API request whose budget did not move remains a transparent
                # stream. OAuth still publishes unknown-resolution provenance.
                if changed_budget or access.kind == "oauth":
                    yield StreamModelEvent(model=spec)

            forwarded_any = False
            # Every event THIS request's stream produced, forwarded or buffered:
            # the proof the provider started answering (``accepted``), which
            # ``forwarded_any`` is not (a replayable call buffers everything).
            attempt_events = 0
            # A replayable call holds its events back so a failed attempt can be
            # discarded whole. Bounded by the errand's own output (a summary, a
            # title), which the caller was going to hold in full regardless.
            buffered: list[StreamEvent] | None = [] if current_request.replayable else None
            from local_operator.providers.account_affinity import (
                WireHintCapture,
                capture_wire_stream,
            )

            attempt_hint = WireHintCapture()
            receipt_pending = request.inline_ui_hint is not None
            sent_at_ms = int(time.time() * 1000)
            sent_monotonic = time.monotonic()
            successful_terminal = False
            failed_terminal = False
            error_terminal = False
            # A violated caller invariant is not a provider outage: do not
            # rotate credentials, silently change models, or retry it.
            current_request.validate_required_images()
            try:
                turn_state = current_request._codex_turn_state
                if turn_state is not None:
                    # After actual credential selection, before every adapter.
                    # None MUST clear: A→gateway→A cannot resurrect A's token.
                    scope_for = cast(
                        "_CodexTurnStateScope | None",
                        getattr(client, "codex_turn_state_scope", None),
                    )
                    scope = scope_for(current_request, key, access) if callable(scope_for) else None
                    turn_state.observe_attempt(*(scope or ("", "")))
                _note_isolated_dispatch(request, signal)
                async for event in capture_wire_stream(
                    client.stream(current_request, key, oauth_access=access), attempt_hint
                ):
                    attempt_events += 1
                    if receipt_pending:
                        # The encoder has run, even when its wire has no native
                        # opener. For an unsupported adapter this fresh capture
                        # stays None, clearing any failed primary before output.
                        # Do not count the receipt as forwarded output or flush
                        # it from a replayable attempt we will discard.
                        receipt_pending = False
                        receipt = StreamAttemptReceipt(
                            inline_ui_source_version=attempt_hint.inline_ui_source_version
                        )
                        if buffered is None:
                            yield receipt
                        else:
                            buffered.append(receipt)
                    if isinstance(event, StreamEndEvent):
                        successful_terminal = is_successful_terminal(event.stop_reason, event.error)
                        failed_terminal = failed_terminal or not successful_terminal
                        if not successful_terminal and event.stop_reason != "aborted":
                            error_terminal = True
                    if (
                        provider == "google-ai-ultra"
                        and successful_terminal
                        and isinstance(event, StreamEndEvent)
                    ):
                        await _retain_ultra_outcome(auth, access, sent_at_ms)
                    if spec.provider == "meta-muse" and isinstance(event, StreamEndEvent):
                        # Muse's quota arrives passively on the serving stream.
                        # Keep it on this store/account, never a default-home
                        # store or the account a concurrent request selected.
                        record_usage = getattr(auth, "record_muse_usage", None)
                        meta = (event.provider_payload or {}).get("meta_muse")
                        if access is not None and callable(record_usage) and isinstance(meta, dict):
                            try:
                                # AuthStore serializes its cross-thread SQLite
                                # handle. A contended metadata writer must not
                                # block delivery of every other async stream.
                                await asyncio.to_thread(
                                    record_usage, access, meta.get("subscription_usage")
                                )
                            except Exception:
                                # A quota-cache write must never replay a served
                                # inference. No exception text: it can carry SQL
                                # metadata or credential material.
                                logger.warning("Muse allowance receipt could not be retained")
                    stamped = _stamp_serving_spec(event, spec, access=access, key=key)
                    stamped = _stamp_input_refusal_recovery(stamped, input_refusal_degradations)
                    stamped = _stamp_attempted_selector(stamped, spec)
                    stamped = _stamp_failing_selector(stamped, spec)
                    if buffered is not None:
                        buffered.append(stamped)
                        continue
                    # ``forwarded_any`` gates retry, and it means exactly one
                    # thing: the caller has SEEN output that cannot be un-shown,
                    # so replaying this attempt would stream deltas twice.
                    # ``_RETRY_SAFE_STREAM_EVENTS`` names the only events that
                    # carry nothing the caller has seen and therefore block
                    # nothing; it holds the criterion, the members and the reason
                    # the test is an allowlist rather than a list of what counts.
                    if not isinstance(event, _RETRY_SAFE_STREAM_EVENTS):
                        forwarded_any = True
                    yield stamped
                # This selector just answered: from here on an unknown-model
                # 4xx on it is a catalogue flap, not a bad id (see
                # ``is_model_routing_flap``). Recorded for isolated errands too;
                # a naming call's 200 is exactly as much proof the id exists.
                note_selector_served(spec)
                if route_state is not None and target == primary_target:
                    if not failed_terminal:
                        # Settled, not silent: while a fallback was pinned the front
                        # end has been displaying THAT model, so the primary serving
                        # again is exactly the edge its display needs. An error or
                        # abort StreamEndEvent is not recovery and keeps the pin
                        # intact. A no-op when nothing was pinned (see
                        # `clear_settled`).
                        await route_state.clear_settled(probe_reason)
                    elif (
                        error_terminal
                        and probing_primary
                        and not (signal is not None and signal.aborted)
                    ):
                        # Non-abort in-band error terminal: keep the pin active
                        # and re-arm cooldown so the next boundary does not
                        # immediately hammer the primary with an expired deadline.
                        # User aborts (``stop_reason == "aborted"``) leave it alone.
                        route_state.rearm_primary_cooldown(60_000, quota=False)
                        if _probe_tracker is not None:
                            _probe_tracker.rearmed = True
                if _probe_tracker is not None and target == primary_target:
                    _probe_tracker.in_primary = False
                if route_state is not None:
                    # Serving a request is the affirmative signal that ends a
                    # bench: whatever exhausted this target's provider has
                    # passed, so the next walk may ask it again immediately.
                    route_state.clear_target(target)
                # This credential just served a request, so whatever provider
                # fault demoted it has passed. Without this the mark outlived
                # the outage for the life of the process, contradicting the
                # "lasts seconds" reasoning it is justified by and leaving a
                # perfectly good account permanently last in the pool.
                #
                # Skipped for an isolated request, which is the same rule the
                # cascade applies (`read_only`): a decorative call running beside
                # a user's turn must not move that turn's routing, and restoring
                # priority is as much a routing decision as removing it.
                if route_state is not None and not failed_terminal and not request.isolated:
                    now_settled = int(time.time() * 1000)
                    route_state.settled_verified = True
                    route_state.settled_at_ms = now_settled
                    if target == primary_target:
                        route_state.route_epoch_ms = max(
                            route_state.route_epoch_ms + 1, now_settled
                        )
                    if pending_fast_refusal is not None:
                        await route_state.record_fast_refusal(*pending_fast_refusal)
                        pending_fast_refusal = None
                if not request.isolated:
                    _clear_demotion(auth, provider, access)
                    if failed_terminal:
                        _invalidate_account_affinity(auth, provider, session_id, access, sent_at_ms)
                    hint = attempt_hint.hint
                    retain = getattr(auth, "record_account_success", None)
                    if (
                        successful_terminal
                        and not failed_terminal
                        and hint is not None
                        and callable(retain)
                    ):
                        # Only the completed attempt's immutable access identity
                        # may anchor; a clean empty iterator is not a success.
                        try:
                            retain(
                                provider,
                                session_id,
                                access,
                                current_request,
                                hint,
                                sent_at_ms,
                                sent_monotonic,
                            )
                        except Exception:
                            # Local bookkeeping must never replay a served turn.
                            logger.warning("Account affinity receipt could not be retained")
                    warm_sticky = getattr(auth, "record_warm_sticky_success", None)
                    if (
                        successful_terminal
                        and not failed_terminal
                        and access is not None
                        and access.credential_id > 0
                        and callable(warm_sticky)
                    ):
                        try:
                            warm_sticky(provider, session_id, access.credential_id)
                        except Exception:
                            logger.debug("Warm sticky timestamp update failed", exc_info=True)
                if buffered is None:
                    return  # clean completion; a buffered stream flushes below
            except asyncio.CancelledError:
                raise
            except ProviderError as exc:
                # ATTRIBUTE FIRST, before every exit from this handler. Three of
                # them raise past the walk without ever reaching `record()` —
                # `fail_closed`, the mid-stream `forwarded_any` re-raise, and
                # the provider-specific re-asks below — and an unattributed
                # error is the exact defect this PR exists to fix, one arm
                # further along. Stamping here rather than at each `raise` is
                # what keeps the next exit someone adds from inheriting it.
                exc = _attribute_failure(exc, target, primary_selector)
                _note_attempt_failure(_attempts, exc, events_seen=attempt_events > 0)
                if provider == "google-ai-ultra" and exc.request_sent:
                    await _retain_ultra_outcome(auth, access, sent_at_ms, error=exc)
                if not request.isolated:
                    _invalidate_account_affinity(auth, provider, session_id, access, sent_at_ms)
                if exc.fail_closed:
                    # A local generated-output envelope is not bad credentials
                    # or provider weather: replaying it on another account/route
                    # repeats the resource failure and hides the original cause.
                    record(exc, primary=is_primary, target=target)
                    raise
                if forwarded_any:
                    # Partial output already reached the caller, so this attempt
                    # cannot be retried HERE — replaying it would stream deltas
                    # the user has already read. Before it goes up, mark whether
                    # it is the kind of failure the LOOP can continue instead:
                    # only this frame knows bytes were forwarded, which is the
                    # whole of the mid-stream inference (see
                    # `is_mid_stream_connectivity_loss`).
                    #
                    # `provider` is passed through because one of the two
                    # continuable families is an AGGREGATOR's in-band upstream
                    # failure, whose classification needs the identity the
                    # selector holds and the error does not.
                    _mark_mid_stream_connectivity(exc, provider=provider)
                    raise
                if is_fast_mode_refusal_for(
                    exc, fast_requested=bool(getattr(current_request.model, "fast_mode", False))
                ):
                    # The provider sells this model but will not serve THIS
                    # account fast — Anthropic's "Usage credits are required
                    # for fast mode", its documented fast-tier rate limit (a
                    # bare 429), a backend that rejects the tier outright. The
                    # request is otherwise perfectly good, so drop the speed
                    # dial and re-ask on the SAME credential rather than
                    # rotating: nothing about the account is wrong, and the
                    # next one is no more entitled.
                    #
                    # BEFORE `record()`, deliberately: a refusal being recovered
                    # from must not occupy the reported-error slot, or a turn
                    # that later dies of something lower-ranked is reported as
                    # "Usage credits are required for fast mode" (review nit).
                    #
                    # The clone is scoped to THIS attempt's request, so the
                    # session's own preference is untouched here; the LATCH on
                    # the route state is what stops later requests re-paying
                    # the refusal, and its handler is what tells the user.
                    # Guarded by the flag actually being on, so it cannot loop.
                    # `with_model` for the same reason as its twin above.
                    current_request = current_request.with_model(
                        current_request.model.model_copy(update={"fast_mode": False})
                    )
                    refused_selector = f"{spec.provider}/{spec.model_id}"
                    logger.info(
                        "fast mode refused by %s (%s); retrying at standard speed",
                        refused_selector,
                        exc.status,
                    )
                    if route_state is not None and not request.isolated:
                        # Isolated errands (naming, compaction) must not move
                        # session state — the same rule the cascade applies to
                        # them everywhere else — so the latch and the notice
                        # are the turn's to record. Explicit refusal markers
                        # latch immediately; plain 429s wait for the standard-
                        # speed retry to succeed so an account-wide 429 does
                        # not falsely switch fast mode off.
                        if is_fast_mode_refusal(exc.status, exc.message):
                            await route_state.record_fast_refusal(refused_selector, exc.message)
                        else:
                            pending_fast_refusal = (refused_selector, exc.message)
                    retry_same_key = True
                    continue
                if (
                    retry.enabled
                    # Only the request KIND: a relayed 404 that clients.py has
                    # already reclassified transient owns the transport retry
                    # ladder below, and letting it through here as well would
                    # spend both budgets on one failure (review R2).
                    and exc.kind == "request"
                    and is_model_routing_flap(exc, spec)
                    and model_flap_retries < MAX_MODEL_FLAP_RETRIES
                ):
                    # The gateway's routing table blinked on an id it serves.
                    # Re-ask the SAME credential after a short flat delay
                    # rather than (a) aborting the turn as a request defect,
                    # which is what a bare 400 earns below, or (b) rotating,
                    # which buys nothing — the catalogue is per gateway, not
                    # per bearer. BEFORE `record()`, like the fast-mode
                    # refusal above: a flap being recovered from must not
                    # occupy the reported-error slot. Flat delay on purpose: a
                    # ramp only adds dead time to a coin flip the next attempt
                    # is equally likely to win. Budget spent, the error falls
                    # through to the ordinary request-kind handling and is
                    # surfaced with the provider's own words.
                    model_flap_retries += 1
                    logger.warning(
                        "model routing flap from %s/%s (%s%s); re-asking in %dms (%d/%d)",
                        spec.provider,
                        spec.model_id,
                        exc.status,
                        (
                            "; " + one_turn_safe_log_detail(current_request, exc)
                            if current_request.has_one_turn_secrets
                            else ": " + exc.message
                        ),
                        MODEL_FLAP_RETRY_DELAY_MS,
                        model_flap_retries,
                        MAX_MODEL_FLAP_RETRIES,
                    )
                    await _abortable_sleep(MODEL_FLAP_RETRY_DELAY_MS, signal)
                    retry_same_key = True
                    continue
                if exc.kind == "request" and is_input_refusal(exc):
                    # A content screen refused the request's INPUT: the model
                    # never saw it, and the provider's own remedy is "modify
                    # the input content and retry" -- re-sending the SAME bytes
                    # is not a recovery (the class is deterministic in them;
                    # see `is_input_refusal`). Spend the bounded ladder: re-ask
                    # the SAME target and credential with the request narrowed
                    # -- screenshots first, then older observations.
                    #
                    # BEFORE `record()`, like the fast-mode and flap re-asks
                    # above: a recovery being attempted must not occupy the
                    # reported-error slot. Unlike those two, the LADDER is
                    # gated on `retry.enabled` -- a decorative/isolated errand
                    # is not worth re-sending refused bytes for -- while the
                    # LEGIBILITY wrap below applies either way: a refusal that
                    # cannot be recovered must never read as an empty turn.
                    #
                    # When the ladder is spent or unavailable the refusal is
                    # TERMINAL FOR THE WALK, on every target (review B1 / QA
                    # Q-1): falling through would `break` to the next provider
                    # and hand it this request's bytes -- the exact ones a
                    # content screen refused -- while the end event (if the
                    # next target answered) stamped a recovery the answering
                    # request never carried. Returning the refusal here keeps
                    # the substitution red line, the call-scoped bound and the
                    # terminal sentence's claim all true at once.
                    degraded = _next_input_refusal_degrade(
                        current_request, input_refusal_degradations
                    )
                    if (
                        degraded is not None
                        and retry.enabled
                        and input_refusal_retries < MAX_INPUT_REFUSAL_RETRIES
                    ):
                        current_request, degradation = degraded
                        input_refusal_retries += 1
                        input_refusal_degradations.append(degradation)
                        logger.warning(
                            "provider refused the request's input as inappropriate content "
                            "(%s/%s, HTTP %s); re-asking with %s (%d/%d)",
                            spec.provider,
                            spec.model_id,
                            exc.status,
                            degradation.replace("_", " "),
                            input_refusal_retries,
                            MAX_INPUT_REFUSAL_RETRIES,
                        )
                        retry_same_key = True
                        continue
                    exc = _legible_input_refusal(
                        exc,
                        attempts=input_refusal_retries,
                        degradations=input_refusal_degradations,
                        policy_declined=degraded is not None and not retry.enabled,
                    )
                    record(exc, primary=is_primary, target=target)
                    raise exc
                if is_media_download_failure(exc):
                    # A provider refused a request carrying media because its
                    # OWN pre-processing could not download a media item — the
                    # request was never processed (see
                    # `is_media_download_failure`). The predicate owns the
                    # gates (a 4xx status, and a kind that spans "request" and
                    # the "timed out" wording's "timeout") — a second kind check
                    # here would silently drop the timeout variant back onto
                    # the ordinary ladder, which HOPS the chain with the same
                    # bytes. Unlike a content verdict,
                    # nothing is wrong with the bytes: every image goes out
                    # inline, the provider's own published remedy for the
                    # URL-carried case, and the documented causes are fetch-side
                    # weather. So the recovery is a bounded IDENTICAL re-ask on
                    # the same target and credential — no request change (there
                    # is nothing to change) and no hop (a different provider
                    # would serve a different model's answer, the substitution
                    # red line). Once the budget is spent the failure is
                    # TERMINAL for the walk and goes up carrying its diagnosis.
                    #
                    # BEFORE `record()`, like the flap and refusal re-asks
                    # above: a recovery being attempted must not occupy the
                    # reported-error slot.
                    if retry.enabled and media_download_retries < MAX_MEDIA_DOWNLOAD_RETRIES:
                        media_download_retries += 1
                        logger.warning(
                            "provider's data inspection could not download media the "
                            "request carried (%s/%s, HTTP %s); re-asking in %dms (%d/%d)",
                            spec.provider,
                            spec.model_id,
                            exc.status,
                            MEDIA_DOWNLOAD_RETRY_DELAY_MS,
                            media_download_retries,
                            MAX_MEDIA_DOWNLOAD_RETRIES,
                        )
                        await _abortable_sleep(MEDIA_DOWNLOAD_RETRY_DELAY_MS, signal)
                        retry_same_key = True
                        continue
                    exc = _legible_media_download_failure(
                        exc,
                        attempts=media_download_retries,
                        policy_declined=not retry.enabled,
                    )
                    record(exc, primary=is_primary, target=target)
                    raise exc
                record(exc, primary=is_primary, target=target)
                _note_target_error(exc)
                # A pre-wrapped connectivity loss (a client that turns httpx into
                # a ProviderError itself) takes the PATIENT path, ahead of the
                # server-fault ledger below. An offline machine's failure is not
                # the credential's or the provider's fault and every target is
                # equally unreachable, so it must neither charge the per-provider
                # fault ceiling nor rotate — it waits, in place, on a minutes-
                # long backoff, until the network returns or the patient budget
                # is spent. The sleep stays abortable, so Ctrl-C still wins.
                # Gated on retry.enabled so an isolated/decorative call never
                # enters the patient loop: connectivity loss is not an auth
                # failure, so it gets no re-resolve either and the
                # `not retry.enabled` raise below ends the errand on its first
                # attempt (which this loop would otherwise pre-empt).
                if retry.enabled and is_connectivity_loss(exc):
                    if connectivity_retries < retry.connectivity_max_retries:
                        connectivity_retries += 1
                        await _abortable_sleep(
                            connectivity_backoff_delay_ms(
                                retry.base_delay_ms,
                                connectivity_retries,
                                cap_ms=retry.connectivity_backoff_cap_ms,
                                rng=rng,
                            ),
                            signal,
                        )
                        retry_same_key = True
                        continue
                    # Patient budget spent while still offline: surface the most
                    # diagnostic failure of the walk, same as any other
                    # exhaustion, so the reported-error semantics stay intact.
                    raise (reported if reported is not None else exc) from exc
                if is_server_side_failure(exc):
                    server_fault_requests += 1
                    server_faults_by_target[route_key] = server_fault_requests
                vertex_429 = provider == "google-vertex" and exc.status == 429
                if (
                    exc.kind == "quota"
                    # Vertex's in-place retries and Radient promo 429s already
                    # honor the hint with a bounded same-credential budget.
                    # Don't schedule a second retry wave (or revisit a
                    # credential whose promo budget is unavailable/exhausted).
                    and not vertex_429
                    and not is_radient_promo_rate_limit_error(exc)
                    and exc.retry_after_ms
                    and exc.retry_after_ms <= LOOPBACK_MAX_WAIT_MS
                ):
                    # A throttle that clears within the loop-back's wait ceiling
                    # earns this target a second visit after the walk: the sweep
                    # sleeps the advertised delay first, so the revisit asks a
                    # question whose answer can actually have changed. Long
                    # quota resets are excluded — nothing about them changes in
                    # the seconds this turn has left — and server-side faults
                    # are excluded on purpose: their in-place retry budgets
                    # (`_same_credential_retry_allowed`, the per-target fault
                    # ceiling) already spent the turn's whole allowance for that
                    # provider, and a revisit would quietly double it.
                    recoverable.add(route_key)
                    shortest_retry_after_ms = min(
                        shortest_retry_after_ms or exc.retry_after_ms, exc.retry_after_ms
                    )
                if not retry.enabled:
                    if (
                        request.isolated
                        and not request.same_route_retry
                        and not isolated_auth_resolved
                        and is_rotation_eligible(exc)
                    ):
                        # The one widening of the isolated budget, and it is
                        # shaped exactly like the TURN's rotation — the same
                        # class of failure, on the same predicate the ordinary
                        # arm above delegates on. Deployment reality: a pool can
                        # hold a stale key, or a session can be sticky to an
                        # account the provider is currently refusing for a
                        # reason unrelated to its bytes, while the TURN beside
                        # us rotates past it and stays healthy. The errand's
                        # read-only resolve keeps landing on that row (the pick
                        # is a hash of the session id — re-firing the errand
                        # later picks the same row) and every naming call for
                        # such a session fails forever. One extra request, and
                        # only here, buys the title back: a READ-ONLY re-resolve
                        # hides the rejected bearer and may serve the errand
                        # from a sibling, and — when the pool has no sibling to
                        # offer — re-reads the SAME account the way the turn's
                        # first rotation leg would (see
                        # `_resolve_access_for_provider`). Both legs are the
                        # resolve's own sanctioned moves: the sticky pointer,
                        # the block list and the demotion set stay exactly as
                        # they were, so the turn beside us keeps resolving to
                        # precisely what it did before.
                        #
                        # A request the provider READ and refused (a 4xx that
                        # is not auth/quota/timeout) is still exactly-one-
                        # attempt: the same bytes fail identically on every
                        # other account, so there is nothing to rotate to and
                        # nothing for an errand to ask. Nor does the errand ever
                        # take a BACKOFF sleep — a rate limit says wait, and an
                        # errand must not (the sibling ask is a different
                        # account, not a second try at a throttled one). The
                        # store's own refresh bookkeeping is the one wait left:
                        # a forced refresh that finds the cross-process refresh
                        # lease held waits ~50 ms once before serving or
                        # giving up (`AuthStore._ensure_oauth_fresh`), which is
                        # bookkeeping rather than backoff, and it is bounded.
                        isolated_auth_resolved = True
                        sibling = await _resolve_access_for_provider(
                            auth,
                            provider,
                            session_id,
                            state,
                            exc,
                            read_only=request.isolated,
                            model_id=spec.model_id,
                            scoped_blocks=retry.usage_aware_fallback,
                            # The ROW, not just its bearer: an OAuth token
                            # rotates under a refresh, so a key-only exclusion
                            # would let the rejected account back in.
                            rejected_credential_id=(
                                access.credential_id if access is not None else None
                            ),
                        )
                        if sibling is not None and sibling.access_token != key:
                            # `retry_same_key` consumes the record just
                            # resolved: the loop top then skips its own resolve
                            # and fires this sibling directly.
                            access = sibling
                            retry_same_key = True
                            continue
                    # `exc` rather than a bare `raise`: an input refusal may
                    # have been re-wrapped legible above, and a bare raise
                    # re-raises the ORIGINAL exception object, silently
                    # dropping that diagnosis on the one path where the retry
                    # policy (not the ladder) declined the recovery.
                    #
                    # PINNED children get the legible failure instead: "never
                    # a bare provider error for a pinned child" holds even
                    # with the cascade switched off, and this fast path is
                    # where that shape raises (the walk tail is unreachable
                    # once `retry.enabled` is false — agent review round 1,
                    # F1).
                    if pinned and pin_selector is not None:
                        raise _pinned_fallback_disabled_error(pin_selector, exc) from exc
                    raise exc
                # If Vertex names a delay longer than even the pinned budget,
                # move on instead of waiting a minute only to retry too early.
                vertex_wait_fits = (
                    not vertex_429 or (exc.retry_after_ms or 0) <= PINNED_USAGE_RETRY_AFTER_CAP_MS
                )
                if vertex_wait_fits and _same_credential_retry_allowed(
                    exc,
                    transport_retries,
                    retry,
                    # OBSERVED, not predicted: has rotation actually produced a
                    # different bearer for this request? See
                    # `_request_has_rotated`.
                    has_rotated=_request_has_rotated(state),
                    rotation_exhausted=exhausted_budget_restored,
                    server_fault_requests=server_fault_requests,
                    pinned=pinned,
                ):
                    # 5xx/network-style failures use the configured budget.
                    # Rate limits retry once only when the advertised delay is
                    # short; long quota resets rotate or surface immediately —
                    # except on a PINNED route, where the one capped probation
                    # re-ask is what keeps a single refusal from silently
                    # descending onto another vendor's model.
                    transport_retries += 1
                    base = retry.base_delay_ms
                    if vertex_429:
                        base = max(base, VERTEX_429_BASE_DELAY_MS)
                    advertised = exc.retry_after_ms or 0
                    if pinned:
                        # A pinned child may afford a longer wait, never an
                        # unbounded one. For Vertex the hint already fits.
                        advertised = min(advertised, PINNED_USAGE_RETRY_AFTER_CAP_MS)
                    delay = max(advertised, backoff_delay_ms(base, transport_retries, rng=rng))
                    await _abortable_sleep(delay, signal)
                    retry_same_key = True
                    continue
                if _server_fault_budget_spent(exc, server_fault_requests):
                    # The turn has aimed its whole server-fault budget at this
                    # provider. Rotating again would keep spending it on an
                    # outage the credentials are not responsible for, so hand
                    # over to the fallback chain (a DIFFERENT provider) instead,
                    # which is the thing left that might actually succeed.
                    break
                if is_rotation_eligible(exc):
                    # Delegate: (b) refresh same account, then (c) rotate —
                    # resolve_next_key owns the decision (PR-04/05). The same
                    # predicate gates the isolated errand's one extra attempt,
                    # so the two recovery classes cannot drift apart.
                    error = exc
                    continue
                # A request the provider READ and refused (kind=="request": a
                # 4xx that is not auth/quota/timeout) is DETERMINISTIC in its
                # bytes — the same request fails identically on every other
                # provider. Walking the fallback chain on it is the storm this
                # guard stops: one malformed Anthropic 400 marched through
                # z.ai/kimi/etc, each 400ing on the same messages. When it is
                # the PRIMARY (the user's own model) that refused, abort the
                # turn now and surface its 400 rather than the last fallback's —
                # the user needs the words of the model they chose. Image
                # rejections take this path too: their recovery is the session's
                # _degrade_if_image_rejected (fired from the turn end event,
                # independent of this walk) plus a resend, NOT the chain, so
                # stopping the walk costs the image path nothing. A request-kind
                # error on a FALLBACK is left to fall through to the next
                # target: it can mean that one fallback rejected a field (an
                # effort rung its ladder lacks) the primary accepted, a
                # per-target defect the walk should route around. record() at
                # L1837 already stored this exc, so raising it surfaces the same
                # frame the reported slot holds. Gate strictly on kind=="request"
                # (not "unknown": a bare-status gateway failure may be transient
                # and a fallback can survive it).
                #
                # Accepted consequence (PR #4266 review R2-2): Bedrock's per-model
                # refusals -- ResourceNotFound and an AccessDenied scoped to one
                # model ARN -- are also kind=="request", so on the primary they
                # stop the turn here rather than walking the fallback chain,
                # although another model might serve. The user gets the error
                # for the model they chose; docs/providers/BEDROCK.md says so.
                # Billing/promotional-credit refusals on the primary (e.g.
                # Radient HTTP 403 ``promo_verification_required`` /
                # ``promo_funded_account_required`` or HTTP 400
                # ``promo_request_cost_limit`` / ``promo_request_unsupported``)
                # must likewise abort the walk and surface the server's clear
                # recovery message directly rather than silently failing over to
                # another provider as if the API key were bad. On a fallback hop
                # they still skip credential rotation and let the chain try the
                # next reserve target.
                if exc.kind in ("request", "billing") and is_primary:
                    raise exc
                break  # non-retryable for this provider
            except Exception as exc:  # network errors et al.
                if not request.isolated:
                    _invalidate_account_affinity(auth, provider, session_id, access, sent_at_ms)
                wrapped = _attribute_failure(wrap_transport_error(exc), target, primary_selector)
                _note_attempt_failure(_attempts, wrapped, events_seen=attempt_events > 0)
                if forwarded_any:
                    # Partial output already reached the caller, so this attempt
                    # cannot be retried — but the failure still has to arrive
                    # NAMED. Re-raised raw it was not a ``RenderedStreamError``,
                    # so the loop printed ``str(httpx.ConnectTimeout())`` (which
                    # is the empty string) into the frame AND a full traceback
                    # into the log.
                    #
                    # This is the arm a real mid-stream cut arrives on: no client
                    # catches httpx, so a socket that dies mid-body reaches here
                    # raw as `ReadError`/`RemoteProtocolError`/`ReadTimeout`.
                    # Mark it continuable before it leaves — see the sibling arm.
                    #
                    # `provider` is deliberately NOT passed here (unlike the
                    # sibling arm): `wrap_transport_error`'s result is
                    # status-less by construction, so the aggregator predicate it
                    # would feed cannot fire, and naming one would read as if
                    # this arm could classify an in-band gateway failure.
                    _mark_mid_stream_connectivity(wrapped)
                    raise wrapped from exc
                record(wrapped, primary=is_primary, target=target)
                _note_target_error(wrapped)
                # This is the arm a CONNECTIVITY LOSS actually arrives on: no
                # client in clients.py catches httpx, so a DNS/route/connect
                # failure on a closed-then-reconnecting laptop reaches here raw
                # and `wrap_transport_error` stamps it kind="transient". Give it
                # the PATIENT budget BEFORE the server-fault ledger and the
                # rotation logic below: an offline machine's failure is nobody's
                # fault and every provider/credential is equally unreachable, so
                # charging the fault ceiling or rotating buys nothing — the only
                # thing that helps is waiting, in place, for the network to come
                # back. The backoff is abortable, so Ctrl-C still breaks out.
                # Gated on retry.enabled so an isolated/decorative call never
                # enters the patient loop ahead of the `not retry.enabled` raise
                # below. Connectivity loss is not auth-class, so no re-resolve
                # follows it either: the errand ends on its first attempt.
                if retry.enabled and is_connectivity_loss(wrapped):
                    if connectivity_retries < retry.connectivity_max_retries:
                        connectivity_retries += 1
                        await _abortable_sleep(
                            connectivity_backoff_delay_ms(
                                retry.base_delay_ms,
                                connectivity_retries,
                                cap_ms=retry.connectivity_backoff_cap_ms,
                                rng=rng,
                            ),
                            signal,
                        )
                        retry_same_key = True
                        continue
                    # Patient budget spent while still offline: surface the most
                    # diagnostic failure, preserving the reported-error contract.
                    raise (reported if reported is not None else wrapped) from exc
                if is_server_side_failure(wrapped):
                    server_fault_requests += 1
                    server_faults_by_target[route_key] = server_fault_requests
                if not retry.enabled:
                    # Same pinned-child contract as the ProviderError arm's
                    # fast path above: the legible failure, never the bare
                    # transport error (agent review round 1, F1).
                    if pinned and pin_selector is not None:
                        raise _pinned_fallback_disabled_error(pin_selector, wrapped) from wrapped
                    raise wrapped from exc
                # Same budget rule as the ProviderError arm above, asked the same
                # way. This branch used to test `retry.max_retries` directly,
                # which quietly exempted it from the per-account server cap --
                # and this is the arm RAW transport failures take (no client in
                # clients.py catches httpx; `_guarded_chunks` deliberately raises
                # ReadTimeout on a stall), so a timeout storm still sent
                # max_retries x pool-size requests. `wrap_transport_error` stamps
                # these `kind="timeout"`, so the shared predicate already
                # classifies them correctly; the branch just was not asking.
                if _same_credential_retry_allowed(
                    wrapped,
                    transport_retries,
                    retry,
                    has_rotated=_request_has_rotated(state),
                    rotation_exhausted=exhausted_budget_restored,
                    server_fault_requests=server_fault_requests,
                    pinned=pinned,
                ):
                    transport_retries += 1
                    await _abortable_sleep(
                        backoff_delay_ms(retry.base_delay_ms, transport_retries, rng=rng), signal
                    )
                    retry_same_key = True
                    continue
                if _server_fault_budget_spent(wrapped, server_fault_requests):
                    break  # same ceiling, same reasoning as the arm above
                error = wrapped
                continue
            else:
                # Clean completion. The buffer is flushed OUTSIDE the try so a
                # consumer raising back into this generator is not mistaken for
                # a provider failure and retried.
                for event in buffered or ():
                    yield event
                return

        # Provider exhausted — walk on to the next fallback selector.

        if (
            route_state is not None
            and target == primary_target
            and probing_primary
            and target_non_abort_failure
            and not (signal is not None and signal.aborted)
        ):
            # The boundary probe failed again (non-abort). Re-arm
            # ``primary_retry_at_ms`` using ONLY this primary target's own
            # errors (not ``reported``, which on a loop-back sweep can belong
            # to a same-model lower-effort fallback hop). Resuming the
            # already-pinned fallback below hits ``activate``'s
            # ``self.active == target`` fast path (zero route churn, zero
            # settle edge, and deliberately no cooldown bump).
            primary_probe_still_eligible = is_recovery_probe_eligible(
                primary_last_error,
                retry=retry,
                primary_provider=request.model.provider,
            )
            route_state.rearm_primary_cooldown(
                max(60_000, target_retry_after_ms),
                quota=target_quota_failure,
                probe_eligible=(
                    False
                    if (primary_last_error is not None and not primary_probe_still_eligible)
                    else None
                ),
            )
            if _probe_tracker is not None:
                _probe_tracker.rearmed = True
        if _probe_tracker is not None and target == primary_target:
            _probe_tracker.in_primary = False

        if route_state is not None and target != primary_target:
            # Bench the exhausted fallback so the next message boundary does
            # not re-pay this failure. The bench floor is deliberately longer
            # than any advertised short throttle — the annoyance this fixes is
            # per-message replay, not per-second pacing — but a LONGER
            # advertised quota reset extends it, because asking before the
            # provider's own stated reset is guaranteed waste. The primary is
            # never benched here: its suppression is the route pin plus
            # `primary_retry_at_ms`, owned by the preflight, and the user's
            # chosen model deserves the periodic probe that cooldown meters.
            route_state.mark_target_failed(
                target,
                cooldown_ms=max(FALLBACK_FAILURE_COOLDOWN_MS, target_retry_after_ms),
            )

        if pending or looped_back or not retry.enabled:
            continue
        # The walk has reached the end of the waterfall. Before declaring the
        # whole cascade exhausted, sweep it once more from the top: targets the
        # route-state pin excluded were never asked this turn, and the ones
        # that failed with a self-healing kind (see `recoverable`) may have
        # been freed while the rest of the walk was busy failing. Skipping
        # this check reported "everything is exhausted" on evidence that had
        # already gone stale — and one expired 60s block is the difference
        # between a served turn and a dead one.
        revisit = [
            candidate
            for candidate in full_targets
            if (candidate.selector, candidate.effort) not in walked
            or (candidate.selector, candidate.effort) in recoverable
        ]
        if not revisit:
            continue
        looped_back = True
        # Honour the shortest advertised wait, but never stall an interactive
        # turn for a long quota reset: past the cap the sweep goes now and lets
        # resolution report whatever is still blocked.
        if shortest_retry_after_ms is not None:
            delay_ms = min(shortest_retry_after_ms, LOOPBACK_MAX_WAIT_MS)
        else:
            delay_ms = backoff_delay_ms(retry.base_delay_ms, 1, rng=rng)
        if owner_waits and all(
            (candidate.selector, candidate.effort) in owner_waits for candidate in revisit
        ):
            # PR-D (Root 0): EVERY revisited target is owner-away with its lease from
            # that owner ended, so nothing else could serve sooner. Wait for the owner
            # HERE, after every configured fallback was already walked and before
            # anything was sent. The wait replaces the backoff and makes no asks, so
            # the sweep below is the same single re-ask as before, only later: served
            # once if the owner came back, the real answer otherwise. Not C5: no grant
            # is served, refreshed or extended while it runs.
            #
            # ONLY when every one is (#3722 review R1-1): ``revisit`` also carries
            # targets the walk could not finish for their own reasons (a fallback's
            # 429 with its own retry-after, a primary the route pin excluded). Waiting
            # for an absent owner in front of those delayed a turn they would have
            # served in seconds by up to the whole bound. A mixed revisit keeps
            # today's backoff, and ``owner_waited_s`` stays ``None``, so its sweep
            # reports a still-absent owner with today's plain sentence.
            owner_waited_s = await _await_owner_return(list(owner_waits.values()), signal)
        else:
            await _abortable_sleep(delay_ms, signal)
        pending = revisit

    if pinned and pin_selector is not None:
        # A pinned child that ends the walk without serving fails LEGIBLY,
        # never with a bare provider error: under strict the refusal says the
        # cross-vendor hop was declined by policy; under the default the
        # message names the configured hops that were tried and could not
        # serve (or that none is configured / fallback is off). See
        # `_pinned_exhaustion_error` for the copy and its layout constraint.
        error = _pinned_exhaustion_error(
            pin_selector,
            reported,
            pinned_blocked,
            pinned_family_available,
            strict=pinned_strict,
            hops_tried=hops_tried,
            fallback_off=fallback_off,
        )
        error.failover_state = exhaustion_failover_state
        if reported is not None:
            raise error from reported
        raise error
    if reported is not None:
        # The pinned branch above needs no tail: its own copy already says
        # which hops were tried, declined or switched off.
        if getattr(reported, BORROWED_QUOTA_ATTR, False):
            _say_borrowed_quota_outcome(
                reported,
                auth,
                hops_tried=hops_tried,
                fallback_off=fallback_off,
                chain_configured=chain_configured,
            )
        reported.failover_state = exhaustion_failover_state
        raise reported
    raise ProviderError(
        None,
        f"Failover exhausted for '{primary_selector}'",
        retryable=False,
        failover_state=exhaustion_failover_state,
    )


async def _retain_ultra_outcome(
    auth: FailoverAuthStore,
    access: "OAuthAccess | None",
    sent_at_ms: int,
    *,
    error: ProviderError | None = None,
) -> None:
    from local_operator.providers.google_ai_ultra_client import ALLOWANCE_EXHAUSTED

    record = getattr(auth, "record_google_ai_ultra_outcome", None)
    if access is None or not callable(record):
        return
    if error is None:
        outcome = "served"
    elif error.error_code == ALLOWANCE_EXHAUSTED:
        outcome = "exhausted"
    elif error.status == 401:
        outcome = "unauthorized"
    else:
        return
    try:
        await asyncio.to_thread(
            record,
            access,
            outcome,
            sent_at_ms=sent_at_ms,
            retry_after_ms=error.retry_after_ms if error is not None else None,
        )
    except Exception:
        # An observation write must not replay a served turn or expose SQL.
        logger.warning("Google AI Ultra account observation could not be retained")


def _rotate_sibling(
    auth: FailoverAuthStore,
    provider: str,
    session_id: str | None,
    error: BaseException,
    api_key: str | None,
    model_id: str,
) -> None:
    """Step (c) of the a/b/c rotation, with the family dimension attached.

    A usage-limit verdict that binds ONLY on a model-family cap (Anthropic's
    ``7 day (Fable)``) must block the failing credential for THAT family, not
    for the whole account: the shared 5-hour / 7-day windows still serve every
    other family, and an account-wide block is exactly what later made an
    opus request report "all credentials unusable" on an account whose only
    spent window was Fable's. Stores that predate scoped blocks keep the old
    two-argument behaviour.
    """
    try:
        auth.rotate_sibling(provider, session_id, error, api_key=api_key, model_id=model_id)
    except TypeError:
        auth.rotate_sibling(provider, session_id, error, api_key=api_key)


async def _recover_quota_blocked(
    auth: FailoverAuthStore,
    provider: str,
    model_id: str,
    reserve_percent: float = 10.0,
) -> "OAuthAccess | None":
    """Probe accounts that quota blocks hid from the cascade, for THIS family.

    The reactive mirror of the preflight's blocked-account recovery. A quota
    block is an EARLIER verdict, and a family-scoped one is a verdict about
    ONE model family: when every account carries such a block (each written
    by a fable-5 request that genuinely could not be served), a request for a
    different family resolves to ``None`` and dies with "all credentials
    unusable" while spendable shared quota sits behind the blocks. Before
    accepting that, ask each blocked row's OWN usage whether the family this
    request names is actually spent; a row whose shared windows still hold
    headroom is unblocked (for that family) and served.

    Returns the recovered record, or ``None`` when no row recovers — the
    honest "nothing left" the caller already handles. Never raises: a probe
    that cannot get a definite answer leaves the block standing.
    """
    from local_operator.providers.auth_store import OAuthAccess as _OAuthRecord
    from local_operator.providers.usage import fetch_usage, usage_health

    if not isinstance(auth, CredentialLister):
        return None
    try:
        rows = [
            row
            for row in auth.list_credentials(provider)
            if row.credential_type == "oauth" and row.disabled_cause is None
        ]
    except Exception:
        return None
    for row in rows:
        if not _is_blocked_for_model(auth, row.id, provider, model_id):
            continue  # the cascade already sees this row; not our gap
        fresh = getattr(auth, "ensure_oauth_fresh", None)
        if not callable(fresh):
            return None  # stores without per-row refresh cannot be probed
        refresh_row = cast("Callable[[int], Awaitable[dict[str, Any] | None]]", fresh)
        try:
            creds = await refresh_row(row.id)
        except Exception:
            creds = None
        if not creds:
            continue
        token = creds.get("access")
        if not token:
            definition = _provider_definition(provider)
            key_fn = definition.get_api_key if definition is not None else None
            token = key_fn(creds) if key_fn else None
        if not token:
            continue
        try:
            async with httpx.AsyncClient() as probe_client:
                report = await fetch_usage(
                    probe_client,
                    provider,
                    access_token=token,
                    account_id=creds.get("account_id"),
                )
        except Exception:
            report = None
        if report is None:
            continue
        health = usage_health(report, model_id, reserve_percent=reserve_percent)
        # The normalized verdict includes eligible paid credits even when their
        # endpoint provides no percentage. Do not require remaining_fraction:
        # that would leave a credits-only account behind yesterday's quota block.
        if health.state not in ("healthy", "reserve"):
            continue  # genuinely spent for this family: the block stands
        _clear_blocks_for_model(auth, row.id, provider, model_id)
        # The usage endpoint's verdict, not a wire request: the next attempt
        # is the proof, and the log must not claim more than the probe gave.
        logger.info(
            "quota recovery: usage says credential %d for %s serves %s again (%s)",
            row.id,
            provider,
            model_id,
            health.state,
        )
        return _OAuthRecord(
            access_token=token,
            credential_id=row.id,
            account_id=creds.get("account_id"),
            email=creds.get("email"),
            org_id=creds.get("org_id"),
            kind="oauth",
            raw=creds,
        )
    return None


def _provider_definition(provider: str) -> Any:
    from local_operator.providers.registry import get_provider_definition

    return get_provider_definition(provider)


def _is_blocked_for_model(
    auth: FailoverAuthStore, credential_id: int, provider: str, model_id: str
) -> bool:
    probe = getattr(auth, "is_blocked_for_model", None)
    if callable(probe):
        return bool(probe(credential_id, provider, model_id))
    return bool(getattr(auth, "is_blocked", lambda *_a: False)(credential_id, provider))


def _clear_blocks_for_model(
    auth: FailoverAuthStore, credential_id: int, provider: str, model_id: str
) -> None:
    clear = getattr(auth, "clear_blocks_for_model", None)
    if not callable(clear):
        return
    clear(credential_id, provider, model_id)


async def _resolve_access_for_provider(
    auth: FailoverAuthStore,
    provider: str,
    session_id: str | None,
    state: AuthRetryKeyState,
    error: BaseException | None,
    *,
    read_only: bool = False,
    model_id: str = "",
    scoped_blocks: bool = False,
    rejected_credential_id: int | None = None,
) -> "OAuthAccess | None":
    """Bridge AuthStore into the a/b/c resolver shape, returning the
    :class:`~local_operator.providers.auth_store.OAuthAccess` record (or
    ``None``) so wire clients get identity headers alongside the bearer.

    ``read_only`` is the isolated request's sixth denial: the cascade itself
    mutates session-shared routing state on a READ — it blocks an OAuth row
    whose refresh raises and it writes (or clears) the session's sticky
    credential — and neither ``retry.enabled=False`` nor a dropped
    ``route_state`` is upstream of that. A decorative call resolves the account
    the turn is already on and decides nothing.

    The one thing ``read_only`` DOES allow is answering a caller that comes
    back with the bearer it was just handed rejected (``error`` set), because a
    decorative call must be able to serve ITSELF from where the turn already is
    without taking any routing decision of its own. The re-resolve makes the
    turn's two rotation legs, read-only, in the turn's own order of preference:

    - a SIBLING, by hiding the rejected row from that single resolve instead of
      rotating onto it — see the resolver's ``read_only`` branch. This is tried
      FIRST (the turn's own ``resolve_next_key`` force-refreshes the same
      account first, deliberately inverted here: a fresh token on the row the
      provider just rejected is the candidate least likely to work while a
      healthy sibling is never asked at all);
    - when the pool has no sibling to offer, the SAME account force-refreshed —
      the turn's leg (b), and the only repair a revoked-out-of-band bearer has.
      Without it a single-account pool failed naming forever while the turn
      beside it rotated the same token and stayed healthy (issue #1814).

    Both are one sanctioned extra attempt in total, and neither decides
    anything about routing.

    ``rejected_credential_id`` names the ROW whose bearer was just rejected, and
    it is what makes the sibling leg correct for OAuth. Two reasons it cannot
    be left to the bearer string alone:

    - A forced refresh of the SAME row returns a new bearer, which
      ``resolve_next_key``'s ``_accept`` treats as a fresh candidate. Under
      ``read_only`` the sibling leg therefore SKIPS the refresh-same-account
      ordering the ordinary path uses, so that a pool WITH a sibling does not
      spend the errand's one extra attempt re-presenting the credential least
      likely to work — and, when there is no sibling, the same
      force-refresh is taken on its own (``_same_account_refresh``), which is
      exactly the leg the ordinary path would have spent its turn on. An
      expired token is the turn's problem to fix, on the turn's own rotation.
    - A row's bearer can rotate underneath us (the concurrent turn refreshing
      it), so a key-only exclusion would let the rejected row back in. The same
      ID is why the sibling leg passes it on EVERY resolve it makes — which is
      also why the same-account leg cannot go through ``_access`` and has to ask
      the store without exclusions.
    """
    # Presence test, not a nominal one: stores exposing only get_api_key take
    # the bare-bearer path and get wrapped at the bottom of this function.
    oauth_store = auth if isinstance(auth, OAuthAccessSource) else None
    records: dict[str, "OAuthAccess"] = {}

    def _flags(force_refresh: bool) -> dict[str, bool]:
        """Each flag is passed only when set, so stores declaring the bare
        ``(provider, session_id)`` signature keep working."""
        flags: dict[str, bool] = {}
        if force_refresh:
            flags["force_refresh"] = True
        if read_only:
            flags["read_only"] = True
        return flags

    def _model_flags(force_refresh: bool) -> dict[str, Any]:
        """``model_id`` rides only when named: stores (and test doubles)
        that predate model-scoped quota blocks declare the bare signature."""
        flags: dict[str, Any] = _flags(force_refresh)
        if model_id:
            flags["model_id"] = model_id
        return flags

    def _exclusion_flags(rejected_key: str | None) -> dict[str, Any]:
        """The rejected row, named BOTH ways — see this function's docstring on
        why an id is required alongside the bearer for OAuth. Each key rides
        only when it has a value, so the flags stay absent for a store that has
        nothing to exclude."""
        flags: dict[str, Any] = {}
        if rejected_key:
            flags["exclude_keys"] = frozenset((rejected_key,))
        if rejected_credential_id:
            flags["exclude_credential_ids"] = frozenset((rejected_credential_id,))
        return flags

    async def _access(
        *, force_refresh: bool = False, exclude: str | None = None
    ) -> "OAuthAccess | None":
        if oauth_store is None:
            return None
        flags = _model_flags(force_refresh)
        flags.update(_exclusion_flags(exclude))
        return await oauth_store.get_oauth_access(provider, session_id, **flags)

    async def _same_account_refresh() -> str | None:
        """The account we were just handed, asked again with a FORCED refresh.

        The turn's first rotation leg (``resolve_next_key``'s (b)), taken
        read-only, and it deliberately carries NO exclusion: the whole point is
        to re-read the row the errand was just refused on, so hiding it — which
        is what ``_exclusion_flags`` does to every other resolve in this errand,
        on the row's ID as well as its bearer — would leave the leg with nothing
        to ask. A store whose token endpoint cannot mint a new bearer answers
        with the same string, which the retry latch rejects, so this can never
        become a second attempt on a throttled account.

        The only wait this leg can incur is the store's own: ``AuthStore`` waits
        ~50 ms once on a contended cross-process refresh lease before it serves
        or gives up — bookkeeping, not backoff, and it is bounded.
        """
        flags = _model_flags(True)  # force_refresh + read_only (+ model_id)
        if oauth_store is not None:
            record = await oauth_store.get_oauth_access(provider, session_id, **flags)
            if record is not None:
                records[record.access_token] = record
                return record.access_token
        # A store exposing only ``get_api_key`` has nothing to refresh: the
        # bearer comes back unchanged and the latch above rejects it.
        return await auth.get_api_key(provider, session_id, **flags)

    async def _key(*, force_refresh: bool = False, exclude: str | None = None) -> str | None:
        flags = _model_flags(force_refresh)
        flags.update(_exclusion_flags(exclude))
        return await auth.get_api_key(provider, session_id, **flags)

    async def resolver(ctx: ApiKeyResolveContext) -> str | None:
        try:
            if ctx.error is None:
                record = await _access()
                if record is None:
                    return await _key()
            elif read_only:
                # The isolated errand's sibling leg, and it is deliberately the
                # FIRST thing tried rather than the last. ``resolve_next_key``
                # ordinarily spends a leg on force-refreshing the same account
                # before rotating; for a decorative call that is the wrong
                # trade, because a refreshed token on the row the provider just
                # rejected is the candidate least likely to work, and spending
                # the errand's single extra attempt there means the healthy
                # sibling is never asked at all (an OAuth pool whose refresh
                # SUCCEEDS therefore stayed permanently unnamed). Re-authing a
                # stale account while a healthy sibling is on offer is the
                # turn's job, on the turn's own rotation; with no sibling to
                # offer, the same account IS the turn's own move and is taken
                # below.
                #
                # ``_rotate_sibling`` blocks or demotes the failing row and
                # moves session stickiness — routing decisions that belong to
                # the TURN, not to decoration running beside it — so the sibling
                # instead comes from the store hiding the rejected ROW from this
                # resolve alone: the sticky pointer, the block list and the
                # demotion set come out of the call exactly as they went in.
                #
                # A store that does not accept the exclusion kwargs raises
                # ``TypeError`` here, which the ``except Exception`` below turns
                # into "no sibling"; the driver's differs-check then refuses the
                # retry and the errand keeps its single-attempt budget. So a
                # foreign or older store degrades to today's behaviour rather
                # than breaking — covered by
                # ``test_a_store_on_the_protocols_exact_signature_keeps_one_attempt``.
                record = await _access(exclude=ctx.previous_key)
                if record is None:
                    key = await _key(exclude=ctx.previous_key)
                    if key is not None:
                        return key
                    # NO SIBLING. The turn's rotation has two legs — refresh the
                    # account it is on, then move to another — and the errand
                    # inverts them on purpose (sibling FIRST), because a
                    # refreshed token on the row the provider just rejected is
                    # the candidate least likely to work while a healthy sibling
                    # is sitting right there. When the pool has no sibling the
                    # inversion has nothing to buy, and the leg the turn would
                    # actually take is the one that repairs the failure this
                    # class is made of: a bearer the STORE believes is current
                    # and the WIRE refuses (revoked or rotated out of band, so
                    # the row's ``expires`` says nothing about it). Without this
                    # the errand had no move at all, and a single-account pool
                    # failed naming forever while the turn beside it
                    # force-refreshed the same row and was served — issue #1814.
                    #
                    # ``read_only`` still holds: the refresh is the account's own
                    # bookkeeping (a rotated token is persisted, as
                    # ``AuthStore._resolve`` documents), and no block, demotion or
                    # sticky write rides along. Stores without a refresh
                    # capability answer with the same bearer, which the retry
                    # latch rejects — so this cannot become a second attempt on a
                    # throttled account.
                    if is_direct_credential_rotation_error(ctx.error):
                        # The same rule the ordinary rotation applies: a
                        # valid-but-denied token (402/403/quota) and a provider-
                        # side fault are not the CREDENTIAL's problem, so
                        # refreshing it cannot help and the turn skips this leg
                        # too. The sibling ask above is the errand's whole
                        # answer on that class.
                        return None
                    logger.debug(
                        "isolated errand: no sibling for %s, re-reading the same "
                        "account after %s",
                        provider,
                        type(ctx.error).__name__,
                    )
                    return await _same_account_refresh()
            elif ctx.last_chance:
                # Family-scoped rotation blocks ride only with usage-aware
                # routing: on the opt-out path no preflight probe exists to
                # upgrade a family block to an account-wide one, so rotation
                # keeps the pre-existing account-wide semantics there.
                _rotate_sibling(
                    auth,
                    provider,
                    session_id,
                    ctx.error,
                    ctx.previous_key,
                    model_id if scoped_blocks else "",
                )
                record = await _access()
                if record is None:
                    return await _key()
            else:
                record = await _access(force_refresh=True)
                if record is None:
                    return await _key(force_refresh=True)
        except Exception:
            return None
        if record is None:
            return None
        records[record.access_token] = record
        return record.access_token

    token = await resolve_next_key(state, resolver, error)
    if token is None:
        return None
    record = records.get(token)
    if record is None:
        # Auth stores without get_oauth_access (test fakes) yield bare keys;
        # wrap them so clients see one uniform shape.
        from local_operator.providers.auth_store import OAuthAccess

        record = OAuthAccess(access_token=token, credential_id=0, kind="api_key")
    return record


def _invalidate_account_affinity(auth, provider, session_id, access, sent_at_ms):
    invalidate = getattr(auth, "record_account_failure", None)
    if callable(invalidate):
        try:
            invalidate(provider, session_id, access, sent_at_ms)
        except Exception:
            # Failure bookkeeping must not hide the original provider error.
            logger.warning("Account affinity failure could not be recorded")


def _clear_demotion(auth: FailoverAuthStore, provider: str, access: "OAuthAccess | None") -> None:
    """Restore a credential's priority after it successfully served a request.

    Best-effort and silent: a store need not implement demotion at all (it is an
    ``AuthStore`` detail, not part of the failover protocol), and a bookkeeping
    failure must never turn a SUCCESSFUL turn into an error.
    """
    if access is None or not access.credential_id:
        return
    clear = getattr(auth, "clear_deprioritized", None)
    if not callable(clear):
        return
    try:
        clear(provider, access.credential_id)
    except Exception:  # noqa: BLE001 - never fail a served request on bookkeeping
        logger.debug("could not clear demotion for %s/%s", provider, access.credential_id)


def _server_fault_budget_spent(error: ProviderError, server_fault_requests: int) -> bool:
    """Has this turn spent its whole server-fault allowance on one provider?

    Checked before ROTATING as well as before retrying, because rotation is the
    other way the same turn sends the provider another request: bounding only
    the same-credential path let a large pool walk straight past the ceiling.
    """
    return (
        is_server_side_failure(error)
        and server_fault_requests >= MAX_SERVER_FAULT_REQUESTS_PER_TURN
    )


def _request_has_rotated(state: AuthRetryKeyState) -> bool:
    """Has this request already been handed more than one distinct bearer?

    This decides ONE thing: whether the small per-credential allowance applies,
    because the budget is about to be spent AGAIN on another account -- the
    multiplication the cap exists to prevent.

    It reports what ALREADY HAPPENED -- more than one distinct bearer has been
    handed to this request -- rather than modelling the credential table. Five
    review rounds each found a predictive version drifting from what the cascade
    actually does: raw row counts, then blocked rows, then credential types,
    then override bearers with no row at all, then ``api_key`` rows split across
    cascade tiers where one always wins. Every drift cost a real user retries
    they needed. A fact about the past cannot drift, which is why this version
    has no sixth.
    """
    return len(state.attempted_keys) > 1


#: Typed provenance on a route refusal made BEFORE any request byte existed for
#: the hop. Set only by :func:`_mark_prewire_refusal`, whose every caller is a
#: credential-cascade answer — the reader is the screening chain walk
#: (``team_bridge/model_boundary.py``), which may try the next configured hop
#: when the refusal proves nothing was dispatched. Spelled once here because
#: the emitter owns the fact; a downstream layer must not guess it from ``kind``
#: (two shapes are ``unknown``) or from ``request_sent`` (a spend claim).
PREWIRE_REFUSAL_ATTR = "tb_screen_prewire"


def _mark_prewire_refusal(error: ProviderError) -> ProviderError:
    """Stamp a pre-dispatch route refusal with the fact the emitter knows.

    WHY AN ATTRIBUTE (B1/M1, PR #3212): the screening chain walk may fall over
    to another hop only when nothing left the wire, and these refusals are made
    one layer ABOVE the wire guard, so the guard's physical-send count cannot
    see them. Neither field can stand in for it: two of the three shapes below
    classify as ``kind="unknown"`` (a provider with no credential at all, a
    borrowed credential whose owner device is offline), and ``request_sent``
    is a spend claim read elsewhere (``supplements/generator.py`` accounting),
    so it is left as it was rather than repurposed as a routing signal.

    All three emissions are facts about the ROUTE, taken before any request
    byte existed for this hop (no bearer resolved, a blocked pool, a missing
    configuration, an offline owner) — none of them can be produced by the
    content a sender submitted, which is what makes advancing safe.
    """

    setattr(error, PREWIRE_REFUSAL_ATTR, True)
    return error


#: Set on a :class:`ProviderError` whose message is a complete sentence for a person
#: and must render WITHOUT the kind label, while keeping its ``kind`` for ranking.
#: Set by :func:`_borrowed_refresh_refusal` (#3616 design D6) and by the borrowed
#: quota arm of :func:`_no_credential_error` (the owner's sentence already says it
#: is rate-limited, so a kind label in front would only stutter): the label is
#: what the display layers key their LOCAL auth hint on (``is_rendered_auth_error``
#: -> ``append_auth_recovery``, TUI and headless alike), and that hint ("To fix:
#: /login <provider> … here") contradicts a sentence whose remedy is on ANOTHER
#: device. Verbatim also makes the first failing turn read exactly like the later
#: turns, which reach the same sentence through ``_no_credential_error``.
VERBATIM_MESSAGE_ATTR = "lo_verbatim_message"


#: Set on the ``quota`` error :func:`_no_credential_error` builds from a BORROWED
#: login's ``quota_blocked`` refusal, so the walk can finish its sentence with what
#: the turn did (:func:`_say_borrowed_quota_outcome`).
BORROWED_QUOTA_ATTR = "lo_borrowed_quota"


def _say_borrowed_quota_outcome(
    error: ProviderError,
    auth: FailoverAuthStore,
    *,
    hops_tried: Sequence[str],
    fallback_off: str | None,
    chain_configured: bool,
) -> None:
    """Append what THIS turn did after a borrowed login's quota refusal ended it.

    The broker's sentence can only say what the owner answered; the walk is the one
    place that knows the borrower's own chain. The 2026-11-12 incident on
    ``lop-remote-node-2`` is why this is said at all: the old copy promised "the
    usual failover… is already running" while the remote's chain was empty and the
    turn stopped.

    Called ONCE, on the error the walk actually raises, never when the refusal is
    recorded: the reported error is picked after the whole walk (the primary's
    outranks every hop's), so a "trying <hop>" tail written at record time
    survived as the final word after that hop had failed too (agent review round
    1, F1). By then the turn has stopped, so every arm states the end state:

    - fallback switched off (``retry.enabled`` / ``retry.modelFallback``) — say so
      and name the switch, since a configured chain is never expanded then;
    - hops tried — none of them served this turn;
    - no chain configured for this model — the only case that may point at
      ``retry.fallbackChains`` (chains are per device, not synced);
    - anything else (e.g. a pin policy filtered every hop) — only that no fallback
      model served, which is true whatever the cause (review round 1, F2).

    ``auth.device_label`` is duck-typed like the store's other hooks; a store
    without it reads "this device".
    """
    label_for = getattr(auth, "device_label", None)
    try:
        device = label_for() if callable(label_for) else ""
    except Exception:  # noqa: BLE001 - copy must never mask the real failure
        device = ""
    device = device if isinstance(device, str) and device else "this device"
    if fallback_off is not None:
        tail = f"Fallback is switched off on {device} ({fallback_off}), so the turn stops here."
    elif hops_tried:
        tail = (
            f"No model in the fallback chain on {device} served this turn"
            f" ({', '.join(hops_tried)})."
        )
    elif not chain_configured:
        tail = (
            f"No fallback is configured on {device} "
            "(retry.fallbackChains), so the turn stops here."
        )
    else:
        tail = "No fallback model served this turn."
    error.message = f"{error.message} {tail}"


def _borrowed_refresh_refusal(auth: FailoverAuthStore, provider: str) -> ProviderError | None:
    """The OWNER's could-not-refresh sentence, for a borrowed bearer's 401, or ``None``.

    Asked only where rotation is exhausted after a provider error. A borrowed
    credential's 401 is reported to the device that owns the login; when that
    device answers that it could not refresh it and has no other login to lend,
    the mesh-aware store holds a sentence naming that device and the command to
    run there (``network.credentials.store.borrowed_refresh_refusal``). Without
    this the loop broke out on the provider's own "authentication failed (HTTP
    401)" and the remedy appeared only on the NEXT turn (#3616 QA Q2).

    Kind ``auth``, so it ranks with the 401 it explains and — recorded after it —
    wins the report slot at equal rank (``record``'s ``>=``); a primary target's
    failure still outranks a fallback's as before. RENDERED VERBATIM
    (:data:`VERBATIM_MESSAGE_ATTR`), so no display layer adds the local re-login
    hint to a remedy that lives on the owner. Not retryable: the loop-back
    sweep would only be answered by the same hold. Duck-typed like
    :func:`_no_credential_error`'s hook: every other store lacks the method.
    """
    reason_for = getattr(auth, "borrowed_refresh_refusal", None)
    if not callable(reason_for):
        return None
    try:
        reason = reason_for(provider)
    except Exception:  # noqa: BLE001 - diagnosis must never mask the real failure
        return None
    if not isinstance(reason, str) or not reason:
        return None
    refused = ProviderError(None, reason, retryable=False, kind="auth")
    setattr(refused, VERBATIM_MESSAGE_ATTR, True)
    return refused


def _owner_wait_hint(auth: FailoverAuthStore, provider: str) -> Any | None:
    """The mesh-aware store's waiter for an absent credential owner, or ``None``.

    Duck-typed for the reason :func:`_no_credential_error` states: this module must
    not import the network package, and every other store lacks the method.
    """
    hint_for = getattr(auth, "owner_wait_hint", None)
    if not callable(hint_for):
        return None
    try:
        hint = hint_for(provider)
    except Exception:  # noqa: BLE001 - a hint that fails is no hint; fail fast as before
        return None
    return hint if callable(getattr(hint, "poll", None)) else None


async def _await_owner_return(hints: list[Any], signal: AbortSignal | None) -> float:
    """Wait for an absent owner, bounded and abortable; return the seconds waited.

    Ends at the first waiter that is no longer ``waiting`` (the owner's link was
    admitted again, or the share/membership/policy changed, so the sweep must ask
    now), at the bound, or on abort (``ProviderError(kind="aborted")``). Each poll is
    the waiter's file reads, off the event loop; nothing here dials, so N waiting
    turns cost N reads per poll interval and no storm. WALL TIME, not monotonic:
    the bound is stated against the owner's lease clock, and this module may not
    import the network package's clock helpers.
    """
    started = time.time()
    deadline = started + max(float(getattr(hint, "bound_s", 0.0)) for hint in hints)
    interval_s = min(float(getattr(hint, "poll_s", 1.0)) for hint in hints)
    while True:
        states = await asyncio.to_thread(lambda: [hint.poll() for hint in hints])
        if any(state != "waiting" for state in states):
            break
        remaining = deadline - time.time()
        if remaining <= 0:
            break
        await _abortable_sleep(max(1, int(min(interval_s, remaining) * 1000)), signal)
    return time.time() - started


def _owner_wait_expired_error(waiter: Any, waited_s: float) -> ProviderError | None:
    """The still-away owner's sentence, naming the wait, classed like the one it replaces."""
    try:
        reason = waiter.expired_reason(waited_s)
    except Exception:  # noqa: BLE001 - diagnosis must never mask the real failure
        return None
    if not isinstance(reason, str) or not reason:
        return None
    return _mark_prewire_refusal(ProviderError(None, reason, retryable=True, kind="unknown"))


def _no_credential_error(
    auth: FailoverAuthStore, provider: str, *, model_id: str | None = None
) -> ProviderError:
    """Say WHY no bearer could be resolved, distinguishing two opposite causes.

    Resolution returns ``None`` both when a provider has never been configured
    and when every credential it has is temporarily blocked (rate limit, a
    failed refresh). Those need opposite actions from the user -- go and sign
    in, versus wait or top up -- and reporting the first for the second is what
    told a user with a working OAuth login that they had no API key.

    Stores that cannot enumerate credentials (the structural protocol only
    promises ``get_api_key``) fall back to the original wording, which is the
    correct message whenever the answer is genuinely unknown.
    """
    # A STORE THAT KNOWS THE REAL REASON SAYS IT FIRST. The mesh-aware store
    # (``network.credentials.store``) lists a synthetic row for a credential it
    # borrows from another device, so the row count below would diagnose an
    # offline owner as "rate limited, a token refresh failed…" — sending the user
    # to wait out a limit that does not exist. Its broker has already written the
    # true sentence, naming the owner device and the local remedy. Duck-typed
    # rather than a Protocol import: this module must not import the network
    # package, and every other store simply lacks the method.
    reason_for = getattr(auth, "no_credential_reason", None)
    if callable(reason_for):
        try:
            reason = reason_for(provider)
        except Exception:  # noqa: BLE001 - diagnosis must never mask the real failure
            reason = None
        if isinstance(reason, str) and reason:
            # A BORROWED LOGIN'S QUOTA IS A QUOTA (2026-11-12, lop-remote-node-2): the
            # owner refused ``quota_blocked``, which is the same fact as a local
            # account resting, so it carries ``kind="quota"`` and the owner's reset
            # like one. Labelled ``unknown`` it read as an unclassified fault in every
            # display ("unknown: … is rate-limited"). Verbatim keeps the broker's
            # sentence free of a "rate limit or quota exceeded:" stutter; the walk
            # still advances to the next target below, as for any empty resolve.
            limit_for = getattr(auth, "no_credential_limit", None)
            try:
                limit_ms = limit_for(provider) if callable(limit_for) else None
            except Exception:  # noqa: BLE001 - diagnosis must never mask the real failure
                limit_ms = None
            if isinstance(limit_ms, int) and not isinstance(limit_ms, bool):
                limited = ProviderError(
                    None,
                    reason,
                    retryable=True,
                    kind="quota",
                    retry_after_ms=limit_ms or None,
                )
                setattr(limited, VERBATIM_MESSAGE_ATTR, True)
                setattr(limited, BORROWED_QUOTA_ATTR, True)
                return _mark_prewire_refusal(limited)
            # Kind ``unknown`` with no status renders the sentence verbatim (see
            # ``ProviderError.__str__``): it is already written for a person, and a
            # "rate limit or quota exceeded:" label in front would be the lie this
            # branch exists to remove. Retryable, like a block: the owner coming
            # back is exactly the kind of change the loop-back sweep can find.
            return _mark_prewire_refusal(
                ProviderError(None, reason, retryable=True, kind="unknown")
            )
    rows: list["StoredCredential"] = []
    if isinstance(auth, CredentialLister):
        try:
            rows = [row for row in auth.list_credentials(provider) if row.disabled_cause is None]
        except Exception:  # noqa: BLE001 - diagnosis must never mask the real failure
            rows = []
    if provider == "google-ai-ultra":
        from local_operator.i18n.keys import providers_google_ai_ultra, wire_errors_auth
        from local_operator.i18n.messages import render_resolved
        from local_operator.providers.auth_store import AuthStore
        from local_operator.providers.oauth.callback_server import ConfigurationError
        from local_operator.providers.oauth.google_ai_ultra import DesktopClient

        selected = AuthStore.google_ai_ultra_account(rows)
        if selected is None:
            return _mark_prewire_refusal(
                ProviderError(
                    None,
                    render_resolved(wire_errors_auth.credentials_missing()),
                    request_sent=False,
                )
            )
        try:
            configured = DesktopClient.configured().client_id
        except ConfigurationError as exc:
            return _mark_prewire_refusal(ProviderError(None, str(exc), request_sent=False))
        if selected.data.get("client_id") != configured:
            return _mark_prewire_refusal(
                ProviderError(
                    None,
                    render_resolved(providers_google_ai_ultra.oauth_client_changed()),
                    request_sent=False,
                )
            )
        rows = [selected]
    if not rows:
        return _mark_prewire_refusal(
            ProviderError(None, f"No API key configured for provider '{provider}'", retryable=False)
        )
    dead = _dead_grant_error(auth, provider)
    if dead is not None:
        return dead
    misconfigured = _refresh_configuration_error(auth, rows)
    if misconfigured is not None:
        return misconfigured
    kinds = {row.credential_type for row in rows}
    what = "OAuth sign-in" if "oauth" in kinds else "API key"
    count = len(rows)
    subject = (
        f"The {what} credential for provider '{provider}' is"
        if count == 1
        else f"All {count} {what} credentials for provider '{provider}' are"
    )
    # Retryable: the credential comes back on its own once the block expires,
    # which is materially different from a missing configuration.
    #
    # WHY THE CAUSE IS NOW NAMED WHEN IT IS PROVEN (2026-11-23): all six Anthropic
    # accounts had spent their weekly quota and this sentence still offered "rate
    # limited, a token refresh failed, or the stored credential could not be read",
    # which sent the diagnosis toward a routing defect. ``quota_eligibility`` reads
    # the SAME two gates the selection applied (the persisted block and
    # ``_reset_candidates``' usage verdict), so what it proves about the pool is
    # what made the pick come back empty; see :func:`_pool_cause_clause`. Message
    # text only: kind, retryability and ``request_sent`` are untouched.
    facts = _quota_facts(auth, provider, model_id)
    cause = _pool_cause_clause(facts, subject)
    if cause is not None:
        return _mark_prewire_refusal(
            ProviderError(None, cause, retryable=True, kind="quota", request_sent=False)
        )
    # The wording hedges on WHY deliberately. A row can also be present and
    # permanently unreadable -- a login flow storing a shape no cascade tier
    # resolves, which is what R21 was -- and for that user "temporarily
    # unavailable, retry once the limit resets" is advice that can never come
    # true, and it hides the real fix (sign in again). Naming the third cause
    # costs a clause and stops the message actively misdirecting; the rate-limit
    # case, which is the common one, still reads first.
    return _mark_prewire_refusal(
        ProviderError(
            None,
            (
                f"{subject} not usable right now (rate limited, a token refresh "
                "failed, or the stored credential could not be read). The "
                "credentials are still configured; retry once the limit resets, or "
                "sign in again to replace them." + _uncertain_pool_note(facts)
            ),
            retryable=True,
            kind="quota",
            request_sent=False,
        )
    )


def _wait_phrase(wait_ms: int) -> str:
    """A coarse, always-true-as-minutes-pass duration: ``~48 min``, ``~3h 5m``.

    Coarse on purpose, like ``quota_notice._reset_phrase`` (kept separate: that
    one is private to the notice and phrased for a banner): the message is built
    once and read later, and a second-accurate figure would be stale on arrival.
    """
    minutes = max(0, wait_ms) // 60_000
    if minutes < 2:
        return "under a minute"
    if minutes < 90:
        return f"~{minutes} min"
    hours = wait_ms // 3_600_000
    if hours < 48:
        rest = (wait_ms % 3_600_000) // 60_000
        return f"~{hours}h {rest}m" if rest else f"~{hours}h"
    return f"~{wait_ms // 86_400_000} days"


def _pool_cause_clause(facts: Any | None, subject: str) -> str | None:
    """The pool-wide cause the SELECTOR proves, as a sentence; ``None`` = say nothing new.

    Returns a sentence only for the two shapes ``AuthStore.quota_eligibility``
    can PROVE -- every enabled row out of the selection on quota grounds:

    * at least one row ``depleted`` -> the quota is spent. "Exhausted" is claimed
      for the pool only when EVERY row is depleted: a row that is merely blocked
      may be blocked by a failed token refresh (the same persisted block), which
      is not spent quota, so a mix says how many are which.
    * none ``depleted`` -> temporarily blocked, with no word about quota.

    Anything else -- a row with ``unknown`` usage evidence (stale, missing or
    unreadable), a store without the read, a read that raised, no ``model_id`` --
    returns ``None`` and the caller keeps its hedge, extended by
    :func:`_uncertain_pool_note`'s counts when the read did succeed. An empty pick with no proof of
    exhaustion must never be reported as exhaustion.

    The reopening time is stated ONLY when proven: ``retry_after_ms`` is non-zero
    only when every row's own reopening is proven. Counts and durations only --
    never an id, an email, an account or org name, or a provider error body.
    """
    if facts is None or not facts.all_quota_limited:
        return None
    rows = facts.rows
    total = len(rows)
    depleted = sum(1 for row in rows if row.usage_state == "depleted")
    blocked = total - depleted
    retry_after_ms = int(facts.retry_after_ms)
    proven = retry_after_ms > 0 or all(row.wait_ms is not None for row in rows)
    if depleted == 0:
        # A live block with no spent usage: a rate limit or a failed refresh --
        # the evidence does not say which, so neither is claimed.
        sentence = (
            f"{subject} not usable right now: temporarily blocked after a rate "
            "limit or a failed token refresh"
        )
        tail = (
            f" (retry in {_wait_phrase(retry_after_ms)})."
            if retry_after_ms > 0
            else ". When the block ends is not known."
        )
        return sentence + tail + " The credentials are still configured."
    if blocked == 0:
        sentence = f"{subject} not usable right now: their usage quota is exhausted"
    else:
        sentence = (
            f"{subject} not usable right now: usage quota is exhausted on "
            f"{depleted} of {total} and the other {blocked} are temporarily "
            "blocked (a rate limit or a failed token refresh)"
        )
    if retry_after_ms > 0:
        reopening = f"; earliest reopening in {_wait_phrase(retry_after_ms)}."
    elif proven:
        reopening = "; reopening is imminent."
    else:
        reopening = "; when the quota reopens is not known (no reset time is on record)."
    return sentence + reopening + " The credentials are still configured."


def _uncertain_pool_note(facts: Any | None) -> str:
    """The honest count appended to the hedge when exhaustion is NOT established.

    Says how many rows the selector proved out on quota grounds and how many it
    could not (usage evidence missing, stale or unreadable), and states plainly
    that spent quota is therefore not established. Empty when the read is
    unavailable or the pool has no rows: nothing more is known than the hedge says.
    """
    if facts is None or not facts.rows:
        return ""
    total = len(facts.rows)
    limited = sum(1 for row in facts.rows if row.quota_limited)
    open_rows = total - limited
    if open_rows == 0:
        return ""
    # An unblocked row is "open" whether its usage verdict is healthy or unknown
    # (stale/missing data): the selector fails open on both, so neither proves a
    # limit, and the empty pick then has another cause (a refresh that failed, or
    # a row that cannot be read).
    held = (
        f"{limited} of {total} are out of quota or temporarily blocked, but the "
        f"other {open_rows} show no spent quota or block"
        if limited
        else f"none of the {total} shows spent quota or a block"
    )
    return (
        f" Spent quota is not established: {held} (usage data healthy, missing or "
        "stale), so the cause may be a failed token refresh or an unreadable "
        "credential."
    )


def _quota_facts(auth: Any, provider: str, model_id: str | None) -> Any | None:
    """``AuthStore.quota_eligibility`` for this empty pick, or ``None`` when unavailable.

    Duck-typed for the reason :func:`_no_credential_error` states (stores need not
    expose it); the result is type-checked so a test double that answers anything
    cannot be read as proof. Read-only and offline: it consults only the persisted
    blocks and the cached usage evidence the selector already used -- no probe, no
    network. Any failure is "not known", never an error: a diagnosis must not mask
    the real failure.
    """
    if not model_id:
        return None
    read = getattr(auth, "quota_eligibility", None)
    if not callable(read):
        return None
    from local_operator.providers.auth_store import QuotaEligibility

    try:
        facts = read(provider, model_id)
    except Exception:  # noqa: BLE001 - diagnosis must never mask the real failure
        return None
    return facts if isinstance(facts, QuotaEligibility) else None


def dead_grant_reason(auth: Any, provider: str) -> tuple[bool, str | None]:
    """``(dead, reason)`` for a provider whose every usable row is a dead grant.

    ``dead`` is True only when at least one row is configured and EVERY enabled
    row carries the store's dead-grant tombstone: one live sibling means the
    provider can still serve, and naming a sign-in there would be wrong.
    ``reason`` is the recorded cause when the rows agree on one (today only
    Google Cloud session control's ``session_policy``), else ``None``.

    Duck-typed on ``grant_is_dead`` / ``grant_dead_reason`` like
    :func:`_no_credential_error`'s other probes: the structural store protocol
    promises neither, and a store without them simply answers "not dead". Any
    error reading them also answers "not dead" -- diagnosis must never mask the
    real failure, and the generic sentence is still true.
    """
    is_dead = getattr(auth, "grant_is_dead", None)
    if not callable(is_dead) or not isinstance(auth, CredentialLister):
        return False, None
    try:
        # Lazy like the former Ultra-only AuthStore import: failover and the
        # store import each other elsewhere, so neither may gain a module-level
        # dependency on the other here.
        from local_operator.providers.auth_store import aggregate_dead_grant_rows

        reason_of: Any = None
        reason_loaded = False

        def read_reason(row: Any) -> Any:
            nonlocal reason_of, reason_loaded
            if not reason_loaded:
                # Preserve the old lazy, optional adapter lookup: it happened
                # only after every effective row was known to be dead.
                reason_of = getattr(auth, "grant_dead_reason", None)
                reason_loaded = True
            return reason_of(row.id) if callable(reason_of) else None

        rows = [row for row in auth.list_credentials(provider) if row.disabled_cause is None]
        return aggregate_dead_grant_rows(
            rows,
            provider,
            row_is_dead=lambda row: bool(is_dead(row.id)),
            row_dead_reason=read_reason,
        )
    except Exception:  # noqa: BLE001 - diagnosis must never mask the real failure
        return False, None


def dead_grant_context(auth: Any, provider: str) -> tuple[bool, str | None, str | None]:
    """``(dead, reason, org_name)`` when every usable row for ``provider`` is dead.

    Extends :func:`dead_grant_reason` with the enforcing organization name
    recorded alongside org-MFA dead grants (``GRANT_DEAD_ORG_NAME_KEY``).
    ``org_name`` is returned only when ``reason`` is agreed across all dead
    effective rows AND every effective row agrees on the same non-empty
    sanitized org name; otherwise ``None`` so callers fall back to the
    ``_generic`` copy variant without naming the wrong organization.
    """
    is_dead = getattr(auth, "grant_is_dead", None)
    if not callable(is_dead) or not isinstance(auth, CredentialLister):
        return False, None, None
    try:
        from local_operator.providers.auth_store import (
            GRANT_DEAD_ORG_NAME_KEY,
            AuthStore,
            aggregate_dead_grant_rows,
        )
        from local_operator.providers.oauth.callback_server import sanitize_org_name

        reason_of: Any = None
        reason_loaded = False

        def read_reason(row: Any) -> Any:
            nonlocal reason_of, reason_loaded
            if not reason_loaded:
                reason_of = getattr(auth, "grant_dead_reason", None)
                reason_loaded = True
            return reason_of(row.id) if callable(reason_of) else None

        rows = [row for row in auth.list_credentials(provider) if row.disabled_cause is None]
        dead, reason = aggregate_dead_grant_rows(
            rows,
            provider,
            row_is_dead=lambda row: bool(is_dead(row.id)),
            row_dead_reason=read_reason,
        )
        if not dead or not reason:
            return dead, reason, None
        effective = rows
        if provider == "google-ai-ultra":
            selected = AuthStore.google_ai_ultra_account(rows)
            effective = [selected] if selected is not None else []
        org_of = getattr(auth, "grant_dead_org_name", None)
        org_names: set[str | None] = set()
        for row in effective:
            if callable(org_of):
                raw_org = org_of(row.id)
            else:
                data = getattr(row, "data", None)
                raw_org = data.get(GRANT_DEAD_ORG_NAME_KEY) if isinstance(data, Mapping) else None
            org_names.add(sanitize_org_name(raw_org))
        agreed_org = org_names.pop() if len(org_names) == 1 else None
        return True, reason, agreed_org
    except Exception:  # noqa: BLE001 - diagnosis must never mask the real failure
        return False, None, None


def dead_grant_rows(auth: Any, provider: str) -> tuple[list[Any], int]:
    """``(dead_rows, enabled_count)``: the signed-out OAuth rows of ``provider``.

    The PARTIAL counterpart of :func:`dead_grant_reason`, which answers only
    when every row is dead. One signed-out account beside a live one is
    silent there by design (the provider can still serve), yet it is exactly
    the remedy an operator needs when the live account runs out: on
    2026-12-17 a logged-out second Anthropic account with 71% of its week left
    went unnoticed while sessions ran on a fallback for hours. Same duck typing
    and same fail-quiet contract: any error answers "none dead".
    """
    is_dead = getattr(auth, "grant_is_dead", None)
    if not callable(is_dead) or not isinstance(auth, CredentialLister):
        return [], 0
    try:
        rows = [row for row in auth.list_credentials(provider) if row.disabled_cause is None]
        dead = [row for row in rows if row.credential_type == "oauth" and is_dead(row.id)]
    except Exception:  # noqa: BLE001 - diagnosis must never mask the real failure
        return [], 0
    return dead, len(rows)


def partial_sign_out_text(provider: str, total: int, identity: str, *, locale: str) -> str:
    """The keyed "1 of N sign-ins is signed out" sentence, rendered in ``locale``.

    Rendered HERE, beside :func:`sign_in_required_text`, for the same reason:
    the ``wire.providers.reauth`` namespace is deferred from the eager client
    bundle, so only finished text may leave this module. ``identity`` must
    already be display-masked by the caller.
    """
    from local_operator.i18n.keys import wire_providers_reauth
    from local_operator.i18n.messages import render
    from local_operator.providers.login_catalog import picker_label

    message = wire_providers_reauth.partial_sign_out(
        total=str(total),
        label=picker_label(provider, provider),
        identity=identity,
        provider=provider,
    )
    return render(message.code, dict(message.params), locale=locale)


def sign_in_required_text(
    provider: str,
    reason: str | None,
    *,
    locale: str,
    display: bool = False,
    org_name: str | None = None,
) -> str:
    """The keyed "sign in again" sentence for ``provider``, rendered in ``locale``.

    One rendering for the failover error (English: it is persisted and can reach
    the model) and the session's one-shot notice (the user's active locale), so
    the two cannot drift. ``reason`` selects policy-specific wording when the
    IdP told us why a working sign-in stopped working with nothing revoked
    (Google Workspace session control or Radient org-enforced two-step
    verification).

    ``display=True`` is for the notice a person reads, never the error text.
    That notice reaches every host as finished prose that is painted as-is
    (the TUI's ``NoticeBlock`` applies no bidi projection of its own), so in an
    Urdu paragraph the leading ``/`` of ``/login`` -- a neutral character --
    resolved to the RTL side and displayed detached from ``login`` (translation
    audit, 2026-11-20). The two remedies are therefore declared as WHOLE
    technical islands, the way the welcome screen's ``/login {provider}`` is;
    one island per command, because separate word islands re-order against each
    other. :func:`isolated_status_text` is a no-op unless the copy actually
    rendered in Urdu (an English fallback stays byte-identical), and the error
    path keeps ``display=False`` so no isolate control reaches the model.
    """
    from local_operator.i18n.display import TechnicalSpan, isolated_status_text
    from local_operator.i18n.keys import wire_providers_reauth
    from local_operator.i18n.messages import render_record
    from local_operator.providers.login_catalog import picker_label
    from local_operator.providers.oauth.callback_server import (
        ORG_MFA_REAUTH_REASONS,
        REAUTH_REASON_MFA_ENROLLMENT_REQUIRED,
        REAUTH_REASON_MFA_REAUTH_REQUIRED,
        REAUTH_REASON_SESSION_POLICY,
        sanitize_org_name,
    )

    clean_org = sanitize_org_name(org_name)
    # The key is SELECTED by reference and rendered here, in-process: the
    # namespace is deferred from the eager client bundle (catalogues.
    # DEFERRED_NAMESPACES), so only finished text may leave this function.
    if reason == REAUTH_REASON_MFA_ENROLLMENT_REQUIRED:
        if clean_org:
            key = wire_providers_reauth.mfa_enrollment_required
            message = key(org_name=clean_org)
        else:
            key = wire_providers_reauth.mfa_enrollment_required_generic
            message = key()
    elif reason == REAUTH_REASON_MFA_REAUTH_REQUIRED:
        if clean_org:
            key = wire_providers_reauth.mfa_reauth_required
            message = key(org_name=clean_org)
        else:
            key = wire_providers_reauth.mfa_reauth_required_generic
            message = key()
    else:
        # The short product name the login picker shows ("Vertex AI"), not the
        # registry's long descriptive name, so the sentence reads naturally.
        label = picker_label(provider, provider)
        key = (
            wire_providers_reauth.session_policy
            if reason == REAUTH_REASON_SESSION_POLICY
            else wire_providers_reauth.sign_in_expired
        )
        message = key(label=label, provider=provider)
    record = render_record(message.code, dict(message.params), locale=locale)
    # Only RTL-source copy is projected. The span validator also runs for
    # other locales and refuses a command glued to prose, which is correct
    # Chinese typography (`使用/login …，`), so it must not see that copy.
    from local_operator.i18n.resolve import RTL_LOCALES

    if not display or record.source_locale not in RTL_LOCALES:
        return record.text
    spans: list[TechnicalSpan] = []
    commands = (
        ("/login radient", "lop login radient")
        if reason in ORG_MFA_REAUTH_REASONS
        else (f"/login {provider}", f"lop login {provider}")
    )
    for command in commands:
        start = record.text.find(command)
        # A translation that dropped a command is the auditor's to catch; the
        # notice must still paint, so a missing one is simply not isolated.
        if start >= 0:
            spans.append(TechnicalSpan(start, start + len(command), command))
    return isolated_status_text(record, spans)


def org_mfa_guidance(
    code: str,
    *,
    org_name: str | None = None,
    surface: Literal["wire", "desktop"] = "wire",
    locale: str | None = None,
) -> str:
    """Actionable re-login guidance for HTTP 403 ``org_mfa_*`` refusals.

    Rendered in-process inside ``failover.py`` so the deferred
    ``wire.providers.reauth`` namespace stays confined to its verified
    plain-string render points (no deferred key crosses a wire boundary).

    * ``surface="wire"`` names both ``/login radient`` and ``lop login radient``
      for transport-neutral API/Bridge/Guard/Vault/billing clients.
    * ``surface="desktop"`` names ``Sign in to Radient`` (never terminal or
      slash commands) for Desktop API routes consumed by Local Operator UI.
    """
    from local_operator.i18n.keys import wire_providers_reauth
    from local_operator.i18n.messages import render, render_resolved
    from local_operator.providers.oauth.callback_server import (
        ORG_MFA_ENROLLMENT_REQUIRED_CODE,
        REAUTH_REASON_MFA_ENROLLMENT_REQUIRED,
        sanitize_org_name,
    )

    clean_org = sanitize_org_name(org_name)
    is_enrollment = code in (
        ORG_MFA_ENROLLMENT_REQUIRED_CODE,
        REAUTH_REASON_MFA_ENROLLMENT_REQUIRED,
    )
    if surface == "desktop":
        if is_enrollment:
            if clean_org:
                fn = wire_providers_reauth.desktop_org_mfa_enrollment_required
                message = fn(org_name=clean_org)
            else:
                fn_g = wire_providers_reauth.desktop_org_mfa_enrollment_required_generic
                message = fn_g()
        else:
            if clean_org:
                fn = wire_providers_reauth.desktop_org_mfa_reauth_required
                message = fn(org_name=clean_org)
            else:
                fn_g = wire_providers_reauth.desktop_org_mfa_reauth_required_generic
                message = fn_g()
    else:
        if is_enrollment:
            if clean_org:
                fn = wire_providers_reauth.org_mfa_enrollment_required
                message = fn(org_name=clean_org)
            else:
                fn_g = wire_providers_reauth.org_mfa_enrollment_required_generic
                message = fn_g()
        else:
            if clean_org:
                fn = wire_providers_reauth.org_mfa_reauth_required
                message = fn(org_name=clean_org)
            else:
                fn_g = wire_providers_reauth.org_mfa_reauth_required_generic
                message = fn_g()
    if locale is not None:
        return render(message.code, dict(message.params), locale=locale)
    return render_resolved(message)


def _dead_grant_error(auth: Any, provider: str) -> ProviderError | None:
    """An ``auth``-kind refusal when every row is a grant the IdP refused for good.

    WHY: without this a Google Vertex sign-in that its Workspace's Google Cloud
    session control had forced to expire (``invalid_grant`` / ``invalid_rapt``)
    resolved to no bearer and fell through to the generic sentence below, which
    is ``kind="quota"`` -- so the fallback notice read ``provider failure:
    quota`` and sent the user to wait out a limit that did not exist, when the
    only remedy is a fresh sign-in. The tombstone is the store's own recorded
    verdict, so this is a statement of fact, not a guess from wording.

    Retryable and pre-wire exactly like the quota sentence it replaces, so the
    walk still advances to the fallback and revisits on the loop-back sweep
    (which finds a sign-in made in another window meanwhile). The ``auth`` kind
    is a deliberate, provider-wide change for EVERY OAuth provider whose rows
    are all dead (anthropic, openai, ... not just Vertex): the route pin becomes
    the 60 s auth cooldown instead of a quota pin re-probed every message, Team
    Bridge records ``auth_unusable`` instead of ``quota``, and the session shows
    the sign-in notice and ``login-status`` shows ``sign-in required``. Each is
    the truthful reading of a grant only a sign-in can fix.
    """
    dead, reason, org_name = dead_grant_context(auth, provider)
    if not dead:
        return None
    return _mark_prewire_refusal(
        ProviderError(
            None,
            sign_in_required_text(provider, reason, locale="en", org_name=org_name),
            retryable=True,
            kind="auth",
            request_sent=False,
        )
    )


def _refresh_configuration_error(auth: Any, rows: list["StoredCredential"]) -> ProviderError | None:
    """An ``auth``-kind refusal when every row's refresh was refused as misconfigured.

    WHY: a Vertex sign-in made with an organisation's own OAuth client, on a
    machine where that client's secret is missing, is refused locally before
    any request (nothing is sent, nothing is tombstoned). Without this the walk
    fell through to the generic quota sentence -- "retry once the limit
    resets" -- which can never come true and hides the one remedy, storing the
    secret. The provider's own sentence (``vertex._client_secret``) names the
    missing variable and the ``lop credential update`` command, so it is used
    as is. ``auth`` rather than ``quota`` because the user must act on the
    credential configuration; it is not a dead grant, so no sign-in notice
    follows (``dead_grant_reason`` answers not-dead for these rows).

    Only when EVERY row agrees: one row that merely rested means the generic
    sentence is still the truthful one. Duck-typed like the other probes.
    """
    reason_of = getattr(auth, "refresh_configuration_error", None)
    if not callable(reason_of) or not rows:
        return None
    try:
        reasons = [reason_of(row.id) for row in rows]
    except Exception:  # noqa: BLE001 - diagnosis must never mask the real failure
        return None
    if not all(isinstance(reason, str) and reason for reason in reasons):
        return None
    return _mark_prewire_refusal(
        ProviderError(
            None,
            str(reasons[0]),
            retryable=True,
            kind="auth",
            request_sent=False,
        )
    )


def _provider_allows_missing(provider: str) -> bool:
    """Providers that self-authenticate (ollama/test) need no key at all."""
    from local_operator.providers.registry import get_provider_definition

    definition = get_provider_definition(provider)
    return bool(definition and definition.allows_missing_api_key)
