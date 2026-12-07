"""Shared HTTP error helpers for the API clients in this package.

Every client in this package wraps its ``requests`` calls in the same error
handling shape: catch ``RequestException``, pull the response body out of the
exception, and interpolate it into a ``RuntimeError`` message. The helpers here
are that extraction, in one place, so the behaviour is defined once instead of
being re-derived at every call site.

Two shapes exist on purpose:

* :func:`response_body` is the legacy shape — prose for a human, with the body
  interpolated into it. Call sites that predate machine-readable error codes
  keep using it, and they are UNCHANGED by the fix that made the body readable
  again: every body this module hands out goes through :func:`scrub_secrets`
  first, so a caller that interpolates one cannot leak a credential it never
  knew it was carrying. That is why the scrubber sits on the body's way OUT of
  this module rather than at each of the ~14 sites that surface one.
* :class:`APIError` is the structured one — the upstream's own ``error`` prose
  plus its stable ``code`` and ``details`` as attributes. A caller that has to
  CHOOSE A NEXT STEP from a refusal (the desktop app has to distinguish a taken
  name from a moderation hold) cannot switch on a sentence, and the sentence is
  not what the upstream promised to keep stable.
"""

import json
from typing import Any, Dict, Iterable, Optional, Tuple

import requests
from requests.exceptions import RequestException

# The shared credential-shape scrubber. Imported under an alias because this
# module defines the public `scrub_secrets` wrapper below, and re-exporting
# the name directly would make the two indistinguishable at a call site.
#
# `REDACTION_MARKER` no longer has a user inside this module (the value pass below
# is the shared one); it stays as a RE-EXPORT, which is how the tests for this
# package have always read it from here.
from local_operator.redaction_shapes import REDACTION_MARKER  # noqa: F401 — re-export
from local_operator.redaction_shapes import scrub_secrets as scrubbed_secrets
from local_operator.redaction_shapes import scrub_values

NO_RESPONSE_BODY = "No response body"
"""Stand-in used in error messages when a failed request has no readable body."""

MODEL_LIST_TIMEOUT: Tuple[float, float] = (10.0, 30.0)
"""``(connect, read)`` seconds for a provider's ``GET /models`` catalogue listing.

WHY IT EXISTS: ``requests`` has no default timeout, so a connection that is accepted
and then never answered (a TLS-inspecting proxy or antivirus, a captive portal, a
half-dead network) waited for the OS to drop the socket -- minutes. ``/v1/models`` is
refreshed right after sign-in and on every credentials change, and while it waited the
desktop app reported "Server is offline". The route now also runs the call off the
event loop; this bound is what frees the worker thread and answers the request.

HOW THE VALUES WERE CHOSEN (measured 2026-11-17 from a macOS host on a wired
connection, ``curl -w``, 20 sequential calls per endpoint):

* Radient ``GET https://api.radienthq.com/v1/models`` (authenticated, 305 KB): connect
  incl. TLS median 0.047 s / max 0.166 s; first byte median 0.170 s / max 0.366 s;
  total median 0.256 s / max 0.421 s.
* OpenRouter ``GET https://openrouter.ai/api/v1/models`` (914 KB): connect incl. TLS
  median 0.023 s / max 0.106 s; first byte median 0.054 s / max 0.133 s; total median
  0.141 s / max 0.303 s.

Desktop users sit behind slower links and inspecting proxies that this host does not
have, so the bounds keep two orders of magnitude of headroom over the observed max:
10 s to connect (60x the 0.166 s max) and 30 s per socket read (80x the 0.366 s
max first byte). ``requests``' read timeout is the gap BETWEEN bytes, not the whole
download, so a slow-but-progressing 1 MB body is never cut off by it.
"""


def response_body(exc: RequestException) -> str:
    """Extract the response body from a failed ``requests`` call.

    Args:
        exc: The exception raised by ``requests``. ``RequestException`` declares
            ``response``, which is ``None`` for failures that never got one
            (connection errors, timeouts, invalid URLs).

    Returns:
        The decoded, CREDENTIAL-SCRUBBED response body, or
        :data:`NO_RESPONSE_BODY` when there is none.
    """
    # ``is None``, NOT a falsy test. requests.Response.__bool__ returns
    # response.ok, so every 4xx/5xx response is falsy: the falsy form this used
    # to have reported NO_RESPONSE_BODY for exactly the responses that DO carry
    # one, which is every response an error path is handed. The bug was
    # documented here and left in place to keep the message text of the call
    # sites identical; it is fixed now because the publish path has to READ the
    # body (the hub's refusal codes ride in it) and a helper that claims there is
    # none is the wrong foundation for that.
    #
    # Readable-and-scrubbed is ONE step, deliberately: the body became readable
    # in the same change that made the legacy call sites surface bodies they
    # never saw before, and those sites interpolate what they are handed. A
    # helper that returns the raw body here would put every one of their
    # upstreams' echoes -- the ``Authorization`` header included -- into a
    # message the desktop app renders and the log keeps.
    #
    # THE POLICY THIS SETTLES, since the two halves of the same package had
    # opposite ones: a body is SHOWN (scrubbed) when the caller has no
    # machine-readable account of the failure -- the legacy prose sites, whose
    # whole value is the upstream's own sentence -- and is NOT quoted at all when
    # the upstream did send a designed vocabulary, which is why the structured
    # path reports only its ``error``/``code``/``details``. Neither half may show
    # a credential, and neither is a body-free half waiting to be made
    # consistent with the other.
    return scrubbed_response_body(exc.response)


def scrubbed_response_body(response: Optional[requests.Response]) -> str:
    """The body of a FAILED response, scrubbed, for interpolation into a message.

    The direct-site counterpart of :func:`response_body`: several clients raise
    their own ``RuntimeError`` on a non-2xx status they saw themselves rather
    than one ``requests`` raised for them, and read the body off the response
    directly. They come through here so that "the body a message quotes" is
    scrubbed in one place instead of in each of them, which is also why the
    scrubber below is a pattern rather than a list of the caller's own keys: the
    helper does not know which client called it.

    Args:
        response: The failed response, or ``None`` when there was none.

    Returns:
        The decoded, scrubbed body, or :data:`NO_RESPONSE_BODY` when there is
        nothing to show.
    """

    if response is None:
        return NO_RESPONSE_BODY
    # errors="replace": a body that is not valid UTF-8 (a gzip/binary error page,
    # a latin-1 proxy response) must not turn "report the failure" into a
    # UnicodeDecodeError raised from inside the error handler.
    body = response.content.decode(errors="replace")
    return scrub_secrets(body) if body.strip() else NO_RESPONSE_BODY


#: What a credential is replaced with in anything about to be surfaced.
#:
#: Imported from :mod:`local_operator.redaction_shapes` rather than defined
#: again here: every surface shares the marker, and a second copy in a second
#: module is how two redaction paths drift into disagreeing about what a
#: scrubbed value looks like.


def redact_secrets(text: str, secrets: Iterable[Optional[str]]) -> str:
    """Replace every occurrence of a KNOWN credential value with a marker.

    The exact-value half, and the only half a caller can supply values for. The
    shape half (a credential recognised by how it is SPELLED, which is what
    catches a secret the session was never told) lives in
    :func:`local_operator.redaction_shapes.scrub_secrets`; this function stays
    because a client that knows its own key should still remove it byte-for-byte
    — the key is not always spelled the way a shape would recognise.

    **The mask is the shared value pass** (:func:`~local_operator.redaction_shapes.scrub_values`),
    not a local substring loop: a letters-only value masks on word boundaries and
    every spelling the pass knows is masked, so this surface cannot drift from the
    policy every other one reads (agent review round 1, R1).

    Args:
        text: The text about to be surfaced.
        secrets: The credential values to remove. Empty and ``None`` entries are
            skipped, so a caller with no key configured changes nothing.

    Returns:
        The text with every non-empty secret replaced.
    """

    return scrub_values(text, secrets)


#: The shape table used to live in this module, with this package's clients as
#: its only callers. It moved to :mod:`local_operator.redaction_shapes` when the
#: same masking had to run on tool output, transcripts and live streams — a
#: pattern table reachable only from the HTTP clients was the reason a
#: credential printed by ``kubectl exec … env`` reached a transcript in full.
#: ``scrub_secrets`` below is that module's function, unchanged for callers here.


def scrub_secrets(text: str, secrets: Iterable[Optional[str]] = ()) -> str:
    """Remove known credential VALUES, then credential SHAPES, from a body.

    WHAT THIS GUARANTEES, AND WHAT IT DOES NOT: it guarantees that a credential
    spelled the way its issuer spells one -- a ``Bearer`` header, a named field,
    a query parameter, a vendor-prefixed token, a connection string -- cannot
    reach a message, whoever the caller is and whether or not they remembered
    anything. It does NOT recognise an opaque value with no such context around
    it (a bare tenant id, a short legacy key); for that, a client that KNOWS its
    own credential should also pass it to :func:`redact_secrets`.

    Every body this package surfaces goes through here, so the cheap catch is
    applied once and centrally. The cost of a miss is a leaked credential in a
    user-facing message and in the log; the cost of masking something that was
    not a credential is a slightly less specific error sentence.

    Args:
        text: The text about to be surfaced.
        secrets: Credential values to remove exactly, in addition to the shapes.

    Returns:
        The text with every recognised credential replaced by a marker.
    """

    return scrubbed_secrets(text, secrets)


def scrub_details(value: Any, secrets: Iterable[Optional[str]] = ()) -> Any:
    """The STRUCTURED counterpart of :func:`scrub_secrets`, for a refusal's details.

    WHY A SECOND ENTRY POINT: a refusal's ``details`` are a JSON object and not a
    sentence, so the masker has to walk them instead of being handed one string --
    but they are the SAME credential shapes, and re-deriving the patterns for them
    is how the two places drift. The values in there are what a client RENDERS
    (``details.rule``, ``details.field``) and what the desktop app builds a
    sentence from, so a credential an upstream put in one of them reaches the
    operator by exactly the route the message half was already fixed for.

    Recursive because the shape is the upstream's, not ours: ``categories`` is a
    list, and an arm that meets a nested object should walk it rather than skip it
    -- a field this module has no shape for is where an unscrubbed string hides.

    KEYS are deliberately left alone. A key is the part of the contract a renderer
    switches on (``field``, ``rule``, ``existing_agent_id``), so masking one would
    break a reader to protect against a value no upstream has been seen to put in a
    key. Non-string scalars pass through unchanged, so ``owned_by_caller`` and
    ``limit_bytes`` keep being the boolean and the number they were: the details
    are machine-readable by design, and a masker that stringified them would break
    the callers this exists to keep working.

    Args:
        value: The details value about to be surfaced, at any nesting depth.
        secrets: Credential values to remove exactly, in addition to the shapes.

    Returns:
        The same shape, with every recognised credential replaced by the marker.
    """

    if isinstance(value, str):
        return scrub_secrets(value, secrets)
    if isinstance(value, dict):
        return {key: scrub_details(item, secrets) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(scrub_details(item, secrets) for item in value)
    if isinstance(value, list):
        return [scrub_details(item, secrets) for item in value]
    return value


class APIError(RuntimeError):
    """An upstream refusal that keeps its machine-readable half.

    Carries the fields a caller switches on rather than folding them into the
    message:

    Attributes:
        status_code: The HTTP status the upstream answered with, or ``None``
            when the request never got a response (connection error, timeout).
        code: The upstream's stable error code, or ``None`` when it did not send
            one (an intermediary's HTML error page, a 500 with prose only).
        details: The upstream's structured details, always a dict (empty when it
            sent none). Never the raw body -- that is :attr:`body`'s job, and only
            where the prose sites need it -- and never a credential: the string
            values are masked on the way in (see :func:`scrub_details`), so this
            attribute does not hold one for a caller to surface later.
        body: The upstream body, ALREADY SCRUBBED, for the callers that have no
            machine-readable account of the failure and whose value is the
            upstream's own sentence: the legacy prose sites, and the
            transcription/speech paths that classify an upstream refusal by
            reading its envelope. ``None`` wherever the upstream sent a designed
            vocabulary -- :func:`api_error_from_response` deliberately leaves it
            unset there, because such a refusal is fully described by
            :attr:`code` and :attr:`details` and not carrying the body is one
            fewer place a credential could reach a client. The value comes from
            :func:`scrubbed_response_body` (shape rules) and :func:`redact_secrets`
            (this caller's own credential), so it is never the unscrubbed body.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int] = None,
        code: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        body: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.details: Dict[str, Any] = dict(details) if details else {}
        self.body = body


class NotModified(Exception):
    """A conditional GET answered ``304 Not Modified``: an OUTCOME, not a failure.

    A ``304`` is the upstream's own assertion that the representation the caller
    already holds -- the one its validator named -- is still current, so the call
    succeeded with **no body to read**. It has to be its own class because every
    neighbouring shape on this path would misread it:

    * ``raise_for_status()`` does not raise for a 3xx, so the request looks
      successful and the failure would surface later as an empty body parsed as
      an unrecognised envelope;
    * ``_refuse_redirect`` DOES refuse every 3xx (correctly -- a redirect must not
      re-send a bearer), so it would call a 304 ``unexpected_redirect``;
    * returning an empty dict would be indistinguishable from a payload that
      really was empty, and every caller of a manifest read has to WRITE
      something for that case (the hub check records it as a failure).

    Raising forces each caller to state what "nothing new" means for it, which
    for the hub check is "unchanged" -- never a failed check.

    Attributes:
        etag: The ``ETag`` the 304 carried, when the upstream sent one. The
            validator the caller sent is the authoritative one (a 304 is only
            produced for a match), so this is for diagnostics and for callers
            that did not keep their own copy.
    """

    def __init__(self, *, etag: Optional[str] = None) -> None:
        super().__init__("the upstream answered 304 Not Modified")
        self.etag = etag


def api_error_from_exception(
    exc: RequestException,
    *,
    prefix: str,
    secrets: Iterable[Optional[str]] = (),
) -> APIError:
    """Build an :class:`APIError` from the exception a ``requests`` call raised.

    The typed twin of the legacy prose shape
    ``RuntimeError(f"{prefix}: {exc}, Response Body: {body}")``: the message is
    byte-for-byte what that produced, and the status and the scrubbed body are
    ALSO carried as attributes so a caller can classify the failure instead of
    re-parsing its own message text. That difference is the whole point on the
    transcription path, where a transport failure, a provider quota refusal and
    the daemon's own internal fault have to reach a client as different statuses
    and only the failure itself knows which it was.

    The message keeps the ``Response Body`` clause only when there was a response
    to quote: "the status was 500 and it sent no body" and "we never reached it"
    are different failures, and a reader of the log cannot tell them apart from a
    shared message otherwise. The 2xx envelope legs are built by the clients
    directly -- there is no exception to pass here when the status was a success.

    Args:
        exc: The ``RequestException`` that was caught.
        prefix: What the caller was doing, e.g. ``"Failed to create transcription"``.
        secrets: Credential values to remove from the message and the body. An
            upstream that reflects the request it received must not be able to
            put this caller's key into either.

    Returns:
        An :class:`APIError` carrying the upstream status and the scrubbed body.
    """

    response = exc.response
    # The module's own shape rules have already run inside
    # :func:`scrubbed_response_body`; this adds the caller's credential, which no
    # shape rule can recognise as one. Identity, not equality, for the sentinel:
    # it is a module singleton, so `is` cannot be fooled by a server whose body
    # genuinely reads "No response body" -- that text is decoded fresh and is a
    # different string object, and a real body must be kept rather than dropped as
    # if it were the sentinel.
    raw = scrubbed_response_body(response)
    scrubbed = redact_secrets(raw, secrets)
    message = f"{prefix}: {exc}"
    if response is not None:
        message = f"{message}, Response Body: {scrubbed}"
    return APIError(
        message,
        status_code=response.status_code if response is not None else None,
        body=None if raw is NO_RESPONSE_BODY else scrubbed,
    )


def error_payload(body: str) -> Tuple[Optional[str], Optional[str], Dict[str, Any]]:
    """Pull ``(message, code, details)`` out of an upstream error body.

    The shape is the hub's: ``{"error": "...", "code": "...", "details": {...}}``
    with ``code``/``details`` additive, so a body carrying only ``error`` (every
    older build) still yields its message.

    Tolerant by design: an HTML error page, an empty body, or a ``code`` of the
    wrong type must not turn a refusal into a parse crash on the error path, so
    anything unrecognised yields ``(None, None, {})`` and the caller composes its
    own message from the status.

    Args:
        body: The decoded response body.

    Returns:
        The message, the code and the details the upstream sent.
    """
    try:
        parsed = json.loads(body)
    except (TypeError, ValueError):
        return None, None, {}
    if not isinstance(parsed, dict):
        return None, None, {}

    message = parsed.get("error")
    if not isinstance(message, str) or not message.strip():
        message = None

    code = parsed.get("code")
    if not isinstance(code, str) or not code.strip():
        code = None

    details = parsed.get("details")
    if not isinstance(details, dict):
        details = {}

    return message, code, details


def api_error_from_response(
    response: Optional[requests.Response],
    *,
    fallback_message: str,
    secrets: Iterable[Optional[str]] = (),
) -> APIError:
    """Build an :class:`APIError` from a failed response.

    WHY THE RAW BODY IS NOT SURFACED: the body of a failure the upstream did not
    describe is not written for the person who ends up seeing it — an
    intermediary's HTML error page, a stack trace, a dumped request. Interpolating
    it into a user-facing message (which is what the legacy call sites do) is how
    an upstream's internals, and anything a proxy decided to echo back, reach a
    desktop user and the log. Only the designed ``error`` string is used; the
    status is carried for the caller to report, and the body stays out of both.

    Args:
        response: The failed response, or ``None`` when the request never got one.
        fallback_message: The message to use when the upstream sent no usable one.
        secrets: Credential values to remove from the message. An upstream that
            reflects the request it received into its prose must not be able to
            put the caller's key into a message that gets rendered.

    Returns:
        An :class:`APIError` carrying the status, code and details.
    """
    if response is None:
        return APIError(fallback_message, status_code=None)

    message, code, details = error_payload(response.content.decode(errors="replace"))
    # ``details`` goes through the masker here, at the point the upstream's body
    # enters the package, for the same reason ``message`` does: what leaves this
    # module is a value object other code surfaces, and the fix that made the body
    # readable for every client is what put a credential-shaped string into a field
    # nothing was masking (a hub is free to put one in ``details``, and an arm that
    # forwards the dict verbatim publishes it). Masking the VALUE rather than the
    # response keeps the property for every consumer of the attribute, including
    # the ones that do not exist yet.
    safe_code = scrub_secrets(code, secrets) if code is not None else None
    return APIError(
        scrub_secrets(message or f"{fallback_message} (HTTP {response.status_code})", secrets),
        status_code=response.status_code,
        code=safe_code,
        details=scrub_details(details, secrets),
    )
