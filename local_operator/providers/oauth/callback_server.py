"""Loopback OAuth callback server shared by all authorization-code flows.

OAuth callback server. Invariants worth
preserving (they are scar tissue from real provider behaviour):

- The HTTP server starts BEFORE the auth URL is generated so the actually
  bound port lands in ``redirect_uri`` (the port-0 fallback changes it).
- When the provider validates redirect URIs (``redirect_uri`` pinned or
  ``allow_port_fallback=False``), a busy port MUST fail before the browser
  opens — otherwise the user gets an opaque 500 at the IdP and a 5-minute
  hang locally. ``fallback_ports`` widens this to a BOUNDED allowlist (the
  only ports the provider accepts) without weakening it: an OS-assigned port
  is still never advertised to such a provider.
- A busy port is retried briefly before it is believed. The common cause is a
  sibling login of ours still parked on its timeout, not a permanent squatter,
  so the ladder pokes ``GET /cancel`` at the incumbent once and retries —
  matching upstream Codex's ``bind_server``. **That poke only works because
  this server also ANSWERS ``/cancel``** (see ``_handle_connection``): sending
  it without implementing it, as this did at first, leaves the sibling holding
  the port and the retry waiting for something that will never happen.
- Two routes on one server: the callback path and ``/launch`` (302 to the
  pending auth URL) so a TUI can hand the user a short copy target.
- The paste-code prompt may only race the HTTP callback for providers that
  declare ``paste_code_flow`` — for the rest it deadlocks terminals.
"""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import hmac
import inspect
import json
import logging
import re
import secrets
import shutil
import subprocess
import unicodedata
import urllib.parse
import webbrowser
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any, Awaitable, Callable, NoReturn, TypeVar

from local_operator.ansi import strip_control_sequences
from local_operator.callback_page import Tone, render_callback_page
from local_operator.harness.types import AbortSignal
from local_operator.i18n.messages import RenderedMessage

DEFAULT_TIMEOUT_SECONDS = 300.0

#: Retry budget for a busy loopback port, per candidate port. Mirrors upstream
#: Codex (`codex-rs/login/src/server.rs::bind_server`, MAX_ATTEMPTS/RETRY_DELAY)
#: because the thing being waited out is the same: a just-exited sibling login
#: whose listening socket is still in the kernel's teardown path. Ten attempts
#: at 200 ms is ~2 s per port -- long enough to outlast that teardown, short
#: enough that a genuinely occupied port still fails before the browser opens.
PORT_RETRY_ATTEMPTS = 10
PORT_RETRY_DELAY_SECONDS = 0.2

#: How long the best-effort `GET /cancel` to a stale login server may take.
#: It is a courtesy shove, not a dependency: everything after it works whether
#: or not anything answered, so the budget is small on purpose.
STALE_CANCEL_TIMEOUT_SECONDS = 2.0


def _parse_pasted_callback(pasted: str) -> tuple[str, str]:
    """Pull ``(code, state)`` out of whatever the user actually pasted.

    Three shapes reach this prompt, and which one a user produces depends on
    what their provider's browser page shows them, not on what we asked for:

    1. The whole redirect URL (``http://localhost:54548/callback?code=..&state=..``),
       which is what a user copies from the address bar when the browser is on
       another machine and cannot reach this loopback port. This is the shape
       the "paste the redirect URL" fallback exists for.
    2. ``code#state``, which Anthropic renders as a single copy target.
    3. A bare authorization code.

    Handling only (2) and (3) meant a pasted URL was sent to the token endpoint
    verbatim AS the authorization code, so the fallback advertised for remote
    and headless sessions could not complete a login at all. Query parameters
    are tried first because a URL is unambiguous: it has a scheme and a
    ``code`` parameter, neither of which a bare code or a ``code#state`` pair
    can produce.
    """
    if "://" in pasted:
        parsed = urllib.parse.urlsplit(pasted)
        query = urllib.parse.parse_qs(parsed.query)
        code = (query.get("code") or [""])[0].strip()
        if code:
            # `state` may ride in the query (the ordinary case) or in the
            # fragment, which some providers use to keep it out of server logs.
            state = (query.get("state") or [""])[0].strip()
            if not state and parsed.fragment:
                frag = urllib.parse.parse_qs(parsed.fragment)
                state = (frag.get("state") or [""])[0].strip() or parsed.fragment.strip()
            return code, state
        # A URL with no `code` is an error redirect or a mis-copy. Falling
        # through would send the whole URL as the code and produce an opaque
        # provider-side rejection, so say what is wrong while the user is still
        # at the prompt.
        error = (query.get("error") or [""])[0].strip()
        if error:
            # The raw OAuth error code is kept deliberately. This is a
            # developer-facing CLI, and the code is the string a user searches
            # for and quotes in a support thread; translating it would remove
            # the only durable handle on the failure. What follows it is the
            # part that was missing: what to do next.
            description = (query.get("error_description") or [""])[0].strip()
            detail = f" ({description})" if description else ""
            raise LoginError(
                f"Authorization failed: {error}{detail}. Approve the sign-in in "
                "your browser, then paste the address bar contents again."
            )
        raise LoginError(
            "That URL carries no authorization code. Approve the sign-in in your "
            "browser, then copy the whole address bar and paste it here."
        )
    # Providers hand users "code#state" in the redirect URL fragment.
    if "#" in pasted:
        code, _, frag_state = pasted.partition("#")
        return _require_code(code.strip()), frag_state.strip()
    return _require_code(pasted), ""


def _require_code(code: str) -> str:
    """Reject a paste that yields no authorization code.

    A stray Enter at the prompt, or a fragment-only paste like ``#state``,
    otherwise reaches the token endpoint AS the code: the login is spent on a
    round trip that must fail, and the user gets an opaque provider error in
    the one place this flow exists to help people whose browser cannot reach
    the loopback port. Raising instead re-offers the prompt, which is what
    every other unusable shape in this parser already does.

    Checks the RESULT rather than the input's shape, so every branch that can
    produce an empty code is covered by construction.
    """
    if not code.strip():
        raise LoginError(
            "That paste carried no authorization code. Paste the code itself, "
            "or the whole redirect URL from your browser's address bar."
        )
    return code


def _describe_port_holders(ports: tuple[int, ...]) -> str:
    """Name the processes listening on ``ports``, or return "" if we cannot.

    "Port 1455 is in use" is true and useless; "Cursor (pid 4711) is holding
    it" is the same fact with the next action attached. `lsof` is the only
    portable-enough way to get it without taking a dependency (psutil is
    deliberately not one here -- see AGENTS.md), and it is absent or
    permission-limited often enough that this must degrade to silence rather
    than to a wrong answer: an empty string simply omits the clause.

    Never raises, and never blocks the failure path for long -- the login has
    already failed by the time this runs, and a hung diagnostic would turn a
    clear error into a hang.
    """
    binary = shutil.which("lsof")
    if binary is None:
        return ""
    holders: list[str] = []
    for port in ports:
        try:
            # Ports are ints from our own config, so there is no shell and no
            # interpolation risk; -F pcn asks for a stable machine-readable
            # stream of p(id), c(ommand) and n(ame) fields rather than the
            # localised table layout. The parse below reads the `c` field, so
            # dropping it from this argv silently removes the "X (pid N) is
            # holding it" clause from every message.
            completed = subprocess.run(  # noqa: S603 - fixed argv, no shell
                [binary, "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-F", "pcn"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        pid = ""
        for line in completed.stdout.splitlines():
            tag, value = line[:1], line[1:].strip()
            if tag == "p":
                pid = value
            elif tag == "c" and value:
                label = f"{value} (pid {pid})" if pid else value
                entry = f"{label} on port {port}" if len(ports) > 1 else label
                if entry not in holders:
                    holders.append(entry)
    if not holders:
        return ""
    if len(holders) == 1:
        return f"{holders[0]} is holding it."
    return f"Held by {', '.join(holders)}."


class LoginError(Exception):
    """Base error for interactive login failures.

    Set ``has_cta=True`` when the error message already carries a complete,
    surface-accurate recovery/retry command so outer CLI/TUI handlers render
    it once instead of wrapping it with a second retry instruction.
    """

    def __init__(self, message: str = "", *, has_cta: bool = False) -> None:
        super().__init__(message)
        self.has_cta = has_cta


class LoginDeniedError(LoginError):
    """The provider returned a state-verified denial of authorization."""


class LoginCancelledError(LoginError):
    """The user (or an abort signal) cancelled the login."""

    def __init__(self, message: str = "Login cancelled") -> None:
        super().__init__(message)


class LoginDeferredError(LoginError):
    """The user chose to finish a step outside this login, so nothing was stored.

    Not a failure and not a cancel: Amazon Bedrock's "I'll run it myself"
    answer to an expired AWS SSO session is a deliberate choice that ends the
    login with a command to run elsewhere (#4270 design D4 / QA Q7). Hosts
    render it as a neutral note, exit 0 from the CLI, and set ``command``
    apart so it can be copied. A ``LoginError`` subclass so any host that does
    not know it still ends the login rather than storing anything.
    """

    def __init__(self, message: str, *, command: str = "") -> None:
        super().__init__(message)
        self.command = command


class LoginTimeoutError(LoginError):
    """No callback/manual code arrived within the timeout window."""

    def __init__(self, message: str | None = None) -> None:
        super().__init__(
            message
            or "Timed out waiting for the login callback. If you run inside WSL/a VM, "
            "check that the system clock is in sync, then try again."
        )


class ConfigurationError(LoginError):
    """Local misconfiguration detected before any browser was opened."""


class RefreshNotSentError(LoginError):
    """A provider refused a refresh BEFORE its first request was written.

    ``LoginError`` alone cannot say that, and the difference is load-bearing:
    the store arms a write-ahead send marker immediately before it calls a
    provider's refresh function, so a plain refusal is indistinguishable from
    an exchange that may have reached the IdP and whose answer never arrived.
    Classified as the latter, a refusal that never presented the token leaves
    the marker armed, suppresses the next refresh for its whole bound, and
    reports a deferral the account does not owe (``RefreshUnconfirmedError``
    where the provider's own refusal was the truth).

    A provider raises this ONLY where no request could have been written — an
    issuer binding it cannot trust, a missing token, a pre-flight validation
    failure — never once a byte has been handed to a socket. Anything that
    might have reached the wire keeps raising ``LoginError`` so the marker
    survives: a wrongly-trusted send costs the whole token family.
    """


class InvalidGrantError(LoginError):
    """The stored grant is PERMANENTLY dead — only a fresh login can fix it.

    A refresh can fail two ways that look identical at the call site and are
    opposite in what the operator should do about them. A 5xx, a timeout, a
    429 or a dropped connection is the provider or the network being
    temporarily unwell: retrying is exactly right, and the existing
    per-account backoff exists for it. ``invalid_grant`` is the IdP stating
    that this refresh token will never be accepted again (revoked, superseded
    by a rotation we lost, or expired past its absolute lifetime), and no
    amount of retrying changes that answer.

    Conflating them is the defect this class exists to end: a dead kimi grant
    spent its retry budget, tripped ``usage_unavailable`` and then rendered as
    ``usage unavailable - last known 2d ago`` forever, a message that implies
    the numbers will come back on their own when the only remedy is
    ``/login <provider>``.

    Subclasses :class:`LoginError` deliberately: every existing ``except
    LoginError`` handler keeps working unchanged, and only callers that want
    the distinction test for this type.
    """


#: Why a grant died, persisted beside the dead-grant tombstone so a surface can
#: name the cause without another refresh. Every other dead grant carries no
#: reason and reads as a plain "sign-in expired".
REAUTH_REASON_SESSION_POLICY = "session_policy"
REAUTH_REASON_MFA_ENROLLMENT_REQUIRED = "mfa_enrollment_required"
REAUTH_REASON_MFA_REAUTH_REQUIRED = "mfa_reauth_required"

#: Org MFA reauth reasons emitted by Radient's token endpoint and 403 OrgMFAGuard.
ORG_MFA_REAUTH_REASONS = frozenset(
    {
        REAUTH_REASON_MFA_ENROLLMENT_REQUIRED,
        REAUTH_REASON_MFA_REAUTH_REQUIRED,
    }
)

#: Closed set of recognised persisted dead-grant reasons.
KNOWN_REAUTH_REASONS = frozenset(
    {
        REAUTH_REASON_SESSION_POLICY,
        REAUTH_REASON_MFA_ENROLLMENT_REQUIRED,
        REAUTH_REASON_MFA_REAUTH_REQUIRED,
    }
)

#: HTTP 403 machine codes emitted by Radient's OrgMFAGuard on hybrid / multi-org
#: API boundaries (RFC §3.1 / §5.3).
ORG_MFA_ENROLLMENT_REQUIRED_CODE = "org_mfa_enrollment_required"
ORG_MFA_REAUTH_REQUIRED_CODE = "org_mfa_reauth_required"
ORG_MFA_403_CODES = frozenset(
    {
        ORG_MFA_ENROLLMENT_REQUIRED_CODE,
        ORG_MFA_REAUTH_REQUIRED_CODE,
    }
)

#: BiDi formatting / isolate / override controls stripped from untrusted display
#: labels so an org name from an upstream error body cannot inject terminal
#: control state, spoof visual order, or break Urdu isolate painting.
_BIDI_CONTROL_CHARS = frozenset(
    "\u061c\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
)

#: Maximum length of a persisted or rendered ``org_name`` label (RFC §5.3).
ORG_NAME_MAX_CHARS = 80


def sanitize_org_name(value: Any, *, max_chars: int = ORG_NAME_MAX_CHARS) -> str | None:
    """Sanitize an untrusted ``org_name`` for persistence and terminal/UI display.

    Strips 7-bit/8-bit ANSI escape sequences (with CSI/OSC payloads), C0/C1/DEL
    control characters, Unicode line/paragraph separators (U+2028/U+2029), and
    BiDi control characters; collapses whitespace to single spaces; and caps at
    ``max_chars`` (default 80). Returns ``None`` if nothing printable remains.
    """
    if not isinstance(value, str):
        return None
    cleaned = strip_control_sequences(value)
    # Convert whitespace controls (\r, \n, \t, \v, \f, U+2028, U+2029) into
    # spaces BEFORE stripping C0/C1/BiDi characters so multi-line or
    # tab-separated names collapse cleanly ("Corp\n\tInc" -> "Corp Inc") rather
    # than gluing words together.
    normalized = "".join(" " if ch in "\r\n\t\v\f\u2028\u2029" else ch for ch in cleaned)
    filtered = "".join(
        ch
        for ch in normalized
        if ch not in _BIDI_CONTROL_CHARS
        and unicodedata.category(ch) not in ("Cc", "Zl", "Zp", "Cs")
    )
    collapsed = " ".join(filtered.split())
    if not collapsed:
        return None
    capped = collapsed[:max_chars].strip()
    return capped or None


def org_mfa_reason_for_code(code: str | None) -> str | None:
    """Map an HTTP 403 ``org_mfa_*`` wire code to its canonical reauth reason."""
    if code == ORG_MFA_ENROLLMENT_REQUIRED_CODE:
        return REAUTH_REASON_MFA_ENROLLMENT_REQUIRED
    if code == ORG_MFA_REAUTH_REQUIRED_CODE:
        return REAUTH_REASON_MFA_REAUTH_REQUIRED
    return None


def extract_org_mfa_org_name(payload: Mapping[str, Any] | None) -> str | None:
    """Extract and sanitize ``org_name`` from a 403/refresh ``org_mfa_*`` payload."""
    if not isinstance(payload, Mapping):
        return None
    candidates: list[Any] = [payload.get("org_name")]
    details = payload.get("details")
    if isinstance(details, Mapping):
        candidates.append(details.get("org_name"))
    error_obj = payload.get("error")
    if isinstance(error_obj, Mapping):
        err_details = error_obj.get("details")
        if isinstance(err_details, Mapping):
            candidates.append(err_details.get("org_name"))
        candidates.append(error_obj.get("org_name"))
    for candidate in candidates:
        cleaned = sanitize_org_name(candidate)
        if cleaned:
            return cleaned
    return None


class ReauthRequiredError(InvalidGrantError):
    """The IdP demands an interactive re-authentication by organisation policy.

    Raised for both Google Workspace's **Google Cloud session control**
    (``invalid_grant`` / ``error_subtype: invalid_rapt``) and Radient's
    organization-enforced two-step verification refusals (``invalid_grant`` /
    ``error_subtype: mfa_enrollment_required`` or ``mfa_reauth_required`` with
    optional sanitized ``org_name``).

    A subclass of :class:`InvalidGrantError` so every dead-grant handler (the
    tombstone, the cascade, ``/usage``) treats it identically; ``reason`` and
    ``org_name`` are instance attributes so surfaces explain WHY a working
    session stopped renewing without guessing from prose.
    """

    def __init__(
        self,
        message: str = "",
        *,
        reason: str = REAUTH_REASON_SESSION_POLICY,
        org_name: str | None = None,
        has_cta: bool = False,
    ) -> None:
        super().__init__(message, has_cta=has_cta)
        self.reason = reason
        self.org_name = sanitize_org_name(org_name)


def parse_reauth_subtype(body: str) -> tuple[str, str | None] | None:
    """Classify a token-endpoint body carrying an interactive re-auth policy subtype.

    Returns ``(reason, sanitized_org_name)`` when ``body`` is a JSON object with
    ``"error": "invalid_grant"`` and a recognised policy subtype:

    * Google Cloud session control: ``error_subtype == "invalid_rapt"`` (or
      fallback ``"invalid_rapt"`` in ``error_description``) ->
      ``(REAUTH_REASON_SESSION_POLICY, None)``.
    * Radient org-enforced MFA: ``error_subtype`` in
      ``{"mfa_enrollment_required", "mfa_reauth_required"}`` ->
      ``(subtype, sanitize_org_name(parsed.get("org_name")))``.

    Requires the ``invalid_grant`` verdict so a body mentioning a subtype under
    a transient/malformed error is never promoted to a permanent dead grant.
    """
    stripped = (body or "").strip()
    if not stripped.startswith("{"):
        return None
    try:
        parsed = json.loads(stripped)
    except ValueError:
        return None
    if not isinstance(parsed, dict) or parsed.get("error") != "invalid_grant":
        return None
    subtype = parsed.get("error_subtype")
    if isinstance(subtype, str):
        normalized = subtype.strip().lower()
        if normalized == "invalid_rapt":
            return (REAUTH_REASON_SESSION_POLICY, None)
        if normalized == REAUTH_REASON_MFA_ENROLLMENT_REQUIRED:
            return (
                REAUTH_REASON_MFA_ENROLLMENT_REQUIRED,
                extract_org_mfa_org_name(parsed),
            )
        if normalized == REAUTH_REASON_MFA_REAUTH_REQUIRED:
            return (
                REAUTH_REASON_MFA_REAUTH_REQUIRED,
                extract_org_mfa_org_name(parsed),
            )
    description = parsed.get("error_description")
    if isinstance(description, str) and "invalid_rapt" in description.lower():
        return (REAUTH_REASON_SESSION_POLICY, None)
    return None


def is_reauth_policy_response(body: str) -> bool:
    """Whether a token-endpoint body is Google's session-control refusal.

    Thin compatibility wrapper over :func:`parse_reauth_subtype`.
    """
    parsed = parse_reauth_subtype(body)
    return parsed is not None and parsed[0] == REAUTH_REASON_SESSION_POLICY


#: OAuth2 token-endpoint error codes that are terminal for a STORED grant
#: (RFC 6749 SS5.2). Terminal here means "re-presenting the same refresh token
#: to the same client can never succeed", which is a narrower question than
#: "was this request rejected".
#:
#: - ``invalid_grant``: the grant itself is revoked/expired/already-rotated.
#:   The direct signal, and the one observed against auth.kimi.com.
#: - ``invalid_client`` / ``unauthorized_client``: the CLIENT is rejected, so
#:   every grant held under it is unusable by us. A re-login is still the only
#:   move available to the operator, and burning a retry loop is still wrong.
#:
#: Deliberately EXCLUDED, all for one reason -- they describe a malformed or
#: unsupported REQUEST rather than a dead grant, so they would blame the user's
#: login for a bug or a config change of ours, and print a ``/login`` remedy
#: that cannot possibly work:
#:
#: - ``invalid_request`` and ``invalid_scope``.
#: - ``unsupported_grant_type``: the endpoint is refusing the
#:   ``grant_type=refresh_token`` PARAMETER, which says nothing about the
#:   stored grant. It was briefly listed here on the reasoning that retrying
#:   re-sends the same unsupported request -- true, but not-worth-retrying and
#:   dead are different questions, and only the second is this set's subject.
#:   The blast radius is what settles it: a token-endpoint config change would
#:   darken EVERY account on the provider at once with a remedy that cannot
#:   fix it, which is this defect's own failure mode restated.
#: - ``slow_down`` / ``authorization_pending``, which are device-flow polling
#:   states, not failures.
TERMINAL_GRANT_ERRORS = frozenset(
    {
        "invalid_grant",
        "invalid_client",
        "unauthorized_client",
    }
)

#: An ``error`` field that is prose rather than a code, and what it must say.
#:
#: Some identity providers answer a refused refresh with a sentence instead of
#: an RFC 6749 code. Measured against Radient's own endpoint:
#:
#:     401 {"error": "Token refresh failed: refresh token is expired or revoked"}
#:
#: The field parsed fine, but ``token refresh failed: refresh token is expired or
#: revoked`` is in no error-code set, so the verdict fell through as retryable --
#: and a dead grant classified retryable is what turned one refused refresh into
#: a crash loop (870 restarts in `tunnels/service.py`, each writing the same line
#: to the service log).
#:
#: The rule lives HERE, in the one shared classifier, not in each vendor's
#: refresh: a per-vendor check is how one cause ends up classified two ways, and
#: the same body would then mean "dead" for Radient and "retry" for anyone else
#: whose provider worded it the same way.
#:
#: It is deliberately narrow, because a FALSE permanent verdict is expensive:
#: `CredentialInvalidError` deprioritises a LIVE account in `/usage`, the routing
#: cascade and `model/configure.py` until the operator re-logs-in. So the body
#: must name a REFRESH TOKEN and call it dead, and it is consulted only when the
#: `error` field is free text -- a body that names a machine-readable code keeps
#: that code's meaning exactly (see the exclusions above), which is what stops a
#: ``{"error":"invalid_request","error_description":"...invalid_grant..."}``
#: from being read as a verdict about the grant.
#:
#: DIRECTION, SEPARATORS AND NEGATION, all three of which the first version got
#: wrong in a way its own probe list showed (review round 1, m1):
#:
#: * The verdict reads in BOTH orders. Radient states it token-first ("refresh
#:   token is expired or revoked"); the ordinary English paraphrase everyone
#:   reaches for first is adjective-first ("Invalid refresh token"), and that one
#:   was still classified retryable -- which is the incident's own failure mode
#:   one wording away.
#: * Separators are `[-_ ]?`, not `[_ ]?` ("refresh-token-expired"), and the match
#:   is case-insensitive, because a provider's field can carry any of them.
#:   BOUNDARY, recorded rather than discovered: a JOINED camel spelling inside the
#:   `error` FIELD still does not reach this rule. The field parser lowercases
#:   what it returns (RFC 6749 codes are lowercase), and a lowercased
#:   `refreshtokenexpired` is shape-identical to a machine code — which the rule
#:   above keeps retryable, deliberately, because a code we do not know is one we
#:   cannot judge. The joined form IS matched on the fallback path, where there is
#:   no parseable field and the raw body text is scanned.
#: * The gap between the two halves EXCLUDES a negation -- see
#:   :data:`_NEGATION_FREE_GAP`, where the spelling and the reason it cannot use
#:   `\bn't\b` both live.
#:
#: The gap a verdict word may sit away from the phrase it judges, with the
#: NEGATION GUARD the first version lacked.
#:
#: Python's `re` has no variable-width lookbehind, so "not" cannot be asserted
#: BEFORE the verdict word; instead it is excluded from the consumed span, which is
#: this tempered class: "one character that is not a full stop and does not start a
#: negation", repeatable. Two spellings of the negation are needed and neither is
#: `\bn't\b` -- there is no word boundary inside `isn't` (the `n` follows the word
#: character `s`), so the contraction is keyed on its apostrophe, ASCII or
#: typographic, and the guard is what keeps "... refresh token is not expired
#: yet", a working grant being DESCRIBED, out of this set.
_NEGATION_FREE_GAP = r"(?:(?!\bnot\b|n['\u2019]t\b)[^.])"

_DEAD_REFRESH_TOKEN = re.compile(
    # "refresh token is expired", "RefreshTokenExpired", "refresh-token-invalid",
    # "refresh_token no longer valid". No `\b` after `token` HERE: the joined
    # camel form has no boundary there, and the verdict word has to follow either
    # way.
    r"refresh[-_ ]?token"
    + _NEGATION_FREE_GAP
    + r"{0,48}?(?:expired|revoked|invalid|no longer valid)"
    # ...or the verdict first: "Invalid refresh token", "expired refresh_token".
    # `\b` after `token` on THIS alternative, unlike the one above: here both
    # halves are matched as WORDS, so nothing stops the phrase matching part of a
    # longer one, and a plural is the expensive direction — measured on the
    # round-2 head, prose DESCRIBING a working grant was read as a dead one
    # (`{"error": "the session expired; refresh tokens are rotated per use"}` →
    # True), which is the false permanent verdict the docstring above prices as
    # the costly one. The joined spellings are unaffected: they come through the
    # first alternative, which is where the boundary cannot be asserted.
    + r"|\b(?:invalid|expired|revoked)\b" + _NEGATION_FREE_GAP + r"{0,24}?refresh[-_ ]?token\b",
    re.IGNORECASE,
)

#: The shape of an RFC 6749 ``error`` code: one short lowercase token, no spaces.
#: Anything else in the field is prose, and prose is the only place
#: :data:`_DEAD_REFRESH_TOKEN` is allowed to speak.
_OAUTH_ERROR_CODE = re.compile(r"[a-z][a-z0-9_]{2,39}\Z")


def _names_a_dead_refresh_token(text: str) -> bool:
    return _DEAD_REFRESH_TOKEN.search(text) is not None


def _oauth_error_code(body: str) -> str | None:
    """The value of the OAuth2 ``error`` FIELD, or None if the body has none.

    Reading the field rather than scanning the body is what keeps the exclusion
    list above meaningful. A substring scan cannot express "this code, in the
    role of the verdict": ``invalid_client`` is a substring of
    ``invalid_client_id`` and ``invalid_grant`` of ``invalid_grant_type``, so
    the EXCLUDED ``invalid_request`` was being matched through the INCLUDED
    codes whenever a provider's prose mentioned one. All three of these are
    real 400 ``invalid_request`` shapes that a scan calls terminal:

        {"error":"invalid_request","error_description":"invalid_grant_type: ..."}
        {"error":"invalid_request","error_description":"the invalid_client_id ..."}
        {"error":"invalid_request","error_uri":"https://.../errors#invalid_grant"}

    The third is not even prose: RFC 6749 SS5.2 permits ``error_uri``, and a doc
    anchor naturally ends in the error's name.

    Two shapes are parsed because both are real: JSON (what the RFC specifies
    and what every provider here returns) and form-encoded (seen from proxies
    and older endpoints). Anything else returns None and the caller falls back
    to a scan -- degrading an unparseable body to "transient" outright is the
    failure this classification exists to remove, so the fallback stays.
    """
    stripped = body.strip()
    if not stripped:
        return None
    if stripped.startswith("{"):
        try:
            parsed = json.loads(stripped)
        except ValueError:
            return None
        if not isinstance(parsed, dict):
            return None
        # Some providers wrap the RFC object one level down (`{"error": {...}}`
        # with the code inside); read that shape too rather than mistaking the
        # envelope for a missing verdict.
        error = parsed.get("error")
        if isinstance(error, dict):
            error = error.get("code") or error.get("type") or error.get("error")
        return error.strip().lower() if isinstance(error, str) else None
    if "=" in stripped and "\n" not in stripped:
        for key, value in urllib.parse.parse_qsl(stripped):
            if key.strip().lower() == "error":
                return value.strip().lower()
    return None


def is_terminal_grant_response(status_code: int, body: str) -> bool:
    """Whether a non-200 token-endpoint response means the grant is dead.

    **The status code alone is not the signal, and must not be used as one.**
    RFC 6749 SS5.2 puts the machine-readable verdict in the BODY: the same 400
    carries ``invalid_grant`` (terminal) and ``invalid_request`` (our bug,
    retryable). Meanwhile a 401 is routinely a gateway or an auth proxy having
    a bad minute. So the code only gates which bodies are worth reading -- 5xx
    is the provider failing and its body is a stack trace or an HTML error
    page, never a verdict about the operator's grant.

    The verdict is taken from the parsed ``error`` field when the body yields
    one, and only from a substring scan when it does not. Parsing is what makes
    the exclusion list real (see :func:`_oauth_error_code`); the scan is what
    keeps an HTML-wrapped or otherwise unparseable ``invalid_grant`` from being
    silently downgraded to a retry loop that can never end.
    """
    # 5xx and 429 are the provider's problem, whatever the body says: keep
    # today's retry/backoff behaviour for them.
    if status_code >= 500 or status_code == 429:
        return False
    code = _oauth_error_code(body)
    if code is not None:
        if code in TERMINAL_GRANT_ERRORS:
            return True
        # The field carried something that is not a known code. A CODE we do
        # not recognise stays retryable, exactly as before; a sentence does not
        # get that benefit of the doubt, because a sentence is the shape some
        # providers use to state the verdict (see _DEAD_REFRESH_TOKEN).
        return _OAUTH_ERROR_CODE.fullmatch(code) is None and _names_a_dead_refresh_token(code)
    lowered = body.lower()
    return any(candidate in lowered for candidate in TERMINAL_GRANT_ERRORS) or (
        # An unparseable body is free text by definition (an HTML gateway page,
        # a form-encoded error), so the same prose rule applies to it.
        _names_a_dead_refresh_token(lowered)
    )


def raise_for_refresh_failure(
    provider_label: str, status_code: int, body: str, *, message: str | None = None
) -> NoReturn:
    """Raise the right error class for a failed token-endpoint refresh.

    One helper so every provider's refresh classifies identically. A dead
    grant is a property of OAuth2, not of a vendor, so anthropic/openai/xai/
    kimi/radient must not each decide it for themselves.

    ``NoReturn`` because it always raises: without it every call site reads to
    a type checker as though it falls through into the code that assumes a 200.

    ``message`` overrides the default wording for the one provider whose
    historical text differs (Radient's ``: HTTP {status} {body}``). The message
    is what a user searches for and quotes in a bug report, so this helper
    classifies the failure without restyling anyone's error string.
    """
    message = message or f"{provider_label} refresh failed ({status_code}): {body}"
    # 5xx and 429 are transient server/rate-limit answers, never dead-grant verdicts.
    if status_code < 500 and status_code != 429:
        reauth = parse_reauth_subtype(body)
        if reauth is not None:
            reason, org_name = reauth
            if reason == REAUTH_REASON_SESSION_POLICY:
                raise ReauthRequiredError(
                    f"{provider_label} refresh refused: your Google Workspace's Google Cloud "
                    "session control requires you to sign in again "
                    f"(https://support.google.com/a/answer/9368756). {message}",
                    reason=REAUTH_REASON_SESSION_POLICY,
                )
            org_label = org_name or "your organization"
            if reason == REAUTH_REASON_MFA_ENROLLMENT_REQUIRED:
                raise ReauthRequiredError(
                    f"{provider_label} refresh refused: {org_label} requires two-step "
                    f"verification before this session can renew. {message}",
                    reason=REAUTH_REASON_MFA_ENROLLMENT_REQUIRED,
                    org_name=org_name,
                )
            if reason == REAUTH_REASON_MFA_REAUTH_REQUIRED:
                raise ReauthRequiredError(
                    f"{provider_label} refresh refused: {org_label} requires a sign-in "
                    f"verified with two-step verification before this session can renew. "
                    f"{message}",
                    reason=REAUTH_REASON_MFA_REAUTH_REQUIRED,
                    org_name=org_name,
                )
    if is_terminal_grant_response(status_code, body):
        raise InvalidGrantError(message)
    raise LoginError(message)


# Callbacks the host (CLI/TUI) implements to drive the interactive flow.
# Every field is optional; sync or async callables both work.
@dataclasses.dataclass
class LoginCallbacks:
    """Host hooks for an interactive login.

    ``on_auth_url`` receives the authorization URL and an optional
    ``instructions`` string (the short ``/launch`` redirect when a loopback
    server is up). ``on_manual_code_input`` is only invoked for paste-code
    providers; returning ``None`` declines.

    ``on_warning`` reports something that WENT WRONG but did not end the login
    (a paste the flow could not use), as distinct from ``on_progress``, which
    narrates what is happening normally. They are separate hooks because a host
    styles them differently: routed through ``on_progress``, a failed
    authorization rendered in the same dim treatment as "opening your
    browser…", so the one line that explained why nothing happened read as
    routine narration. Optional, and falls back to ``on_progress`` when a host
    does not implement it, so no existing host loses the message.

    ``on_input_rejected`` fires when a value returned by
    ``on_manual_code_input`` could not be parsed, just before the flow asks
    again. It carries no message (``on_warning`` already delivered the reason)
    and exists so a host that RENDERED the paste can correct what it showed:
    the TUI settles its prompt into a receipt the moment the value is handed
    over, so without this it painted a success receipt over a paste the flow
    had rejected. A host with no such surface simply omits it.
    """

    on_auth_url: Callable[..., Awaitable[None] | None] | None = None
    on_progress: Callable[[str], Awaitable[None] | None] | None = None
    on_warning: Callable[[str], Awaitable[None] | None] | None = None
    on_input_rejected: Callable[[], Awaitable[None] | None] | None = None
    on_manual_code_input: Callable[[], Awaitable[str | None] | str | None] | None = None
    # Explicit configuration fields, not an OAuth code: endpoint setup or a
    # required post-auth project. The host decides how to capture them; flows
    # never touch stdin. None cancels; an empty value is interpreted by the
    # caller (optional endpoint fields can keep defaults; required login fields cancel).
    on_setup_input: Callable[[str, str, bool], Awaitable[str | None] | str | None] | None = None
    #: One single-select choice: ``(title, [(value, label, description)], default)``
    #: -> the chosen ``value``, or ``None`` to cancel. Structured logins (Amazon
    #: Bedrock's method / profile / Region pickers, login_kind "aws") ask
    #: through it so a host can render a real picker. Optional: a host without
    #: it gets a numbered ``on_setup_input`` prompt instead
    #: (``providers/bedrock/login.choose``), so existing embedders keep working.
    on_choice: (
        Callable[
            [str, list[tuple[str, str, str]], str | None],
            Awaitable[str | None] | str | None,
        ]
        | None
    ) = None
    #: Structured facts about the flow a host renders as CONTROLS rather than
    #: prose: ``user_code`` (a device flow's code), ``launch_url`` (the short
    #: loopback ``/launch`` alias) and ``expires_in`` (seconds until the flow's
    #: own deadline). Each flow calls it once, with whatever it knows, BEFORE
    #: ``on_auth_url``, so a host that publishes on the URL has the details already.
    #:
    #: Separate from ``instructions`` on purpose. ``instructions`` is display text a
    #: terminal prints verbatim ("Enter code: ABCD-1234"), and the desktop renderer
    #: used to regex the code back OUT of it to show a copyable chip -- a contract
    #: nobody had written down, broken by any rewording. The text stays for the
    #: hosts that print it; this hook is the typed channel for the ones that do
    #: not. Optional and reporting-only (``report_safely``), so no host has to
    #: implement it and a raising sink cannot cost a sign-in.
    on_flow_details: Callable[..., Awaitable[None] | None] | None = None
    #: Explicit host capability: warnings are actually displayed verbatim.
    #: Desktop currently maps warning callbacks to generic operation status,
    #: so presence of on_warning alone must NOT suppress a legal/privacy
    #: disclosure in URL instructions. Unknown hosts retain the full copy.
    displays_warnings: bool = False


async def report_flow_details(
    callbacks: LoginCallbacks,
    *,
    user_code: str | None = None,
    launch_url: str | None = None,
    expires_in: float | None = None,
) -> None:
    """Tell the host the flow's structured details, if it asked for them.

    One helper so every flow calls the hook with the same keyword shape; a flow
    passes only what it knows and the rest arrive as ``None``.
    """
    hook = callbacks.on_flow_details
    if hook is None:
        return
    await report_safely(
        functools.partial(
            hook,
            user_code=user_code or None,
            launch_url=launch_url or None,
            expires_in=expires_in,
        )
    )


_T = TypeVar("_T")


logger = logging.getLogger(__name__)


async def report_safely(
    hook: Callable[..., Awaitable[None] | None] | None,
    *args: Any,
) -> None:
    """Invoke a host REPORTING hook, swallowing anything it raises.

    Reporting hooks (``on_progress``, ``on_warning``, ``on_input_rejected``)
    tell the user what is happening; they take no part in deciding the login.
    An embedding host whose sink raises would otherwise propagate out of the
    waiter and out of ``_await_code`` -- losing a sign-in the browser callback
    was about to complete, which is the exact failure the surrounding code
    exists to prevent. A host that cannot render a message must not be able to
    destroy a credential grant.

    Deliberately NOT used for ``on_manual_code_input``: that hook returns a
    value the flow acts on, so an exception there is a real failure and has to
    surface rather than be swallowed.
    """
    if hook is None:
        return
    try:
        await maybe_await(hook(*args))
    except Exception:  # pragma: no cover - host-defined sinks
        logger.debug("a login reporting hook raised; continuing", exc_info=True)


async def maybe_await(value: Awaitable[_T] | _T) -> _T:
    """Await ``value`` when a host callback handed back an awaitable.

    Every hook a host supplies (see :class:`LoginCallbacks`) may be written
    sync or async, so results funnel through here instead of an inline
    ``__await__`` probe that no type checker can narrow.
    """
    if inspect.isawaitable(value):
        return await value
    return value


@dataclasses.dataclass
class CallbackFlowOptions:
    """Options for :class:`OAuthCallbackFlow`.

    ``redirect_uri`` pins the exact URI and disables port fallback (provider
    allowlist). ``manual_input_only`` skips the server entirely; the user
    pastes the code from the provider page.

    Three port policies are expressible, and the difference matters because a
    provider that validates redirect URIs rejects anything not on ITS
    allowlist -- with an opaque error raised at the IdP, after the browser has
    already opened:

    - ``allow_port_fallback=True`` (default): any OS-assigned port is fine.
      For providers that do not validate the redirect URI.
    - ``allow_port_fallback=False`` with no ``fallback_ports``: exactly one
      port, and a busy port fails locally before the browser opens.
    - ``fallback_ports`` non-empty: a BOUNDED allowlist -- ``preferred_port``
      first, then each fallback in order, and nothing else. This exists
      because a boolean cannot express "these two ports and no others", which
      is precisely OpenAI's situation: 1455 and 1457 are both server-side
      allowlisted for the Codex client id, and an OS-assigned third port is
      still a hard failure.
    """

    preferred_port: int
    callback_path: str = "/callback"
    callback_hostname: str = "localhost"
    redirect_uri: str | None = None
    allow_port_fallback: bool = True
    #: Additional provider-allowlisted ports tried, in order, after
    #: ``preferred_port``. Only meaningful with ``allow_port_fallback=False``
    #: and ``redirect_uri=None``: the advertised URI is built from the port
    #: actually bound, so pinning a literal URI and then binding a different
    #: port from this ladder would advertise an address nothing is listening
    #: on. ``__post_init__`` rejects that combination rather than letting it
    #: reach a provider as an opaque redirect-mismatch.
    fallback_ports: tuple[int, ...] = ()
    manual_input_only: bool = False
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    #: Display name of the provider being signed into ("Anthropic", "OpenAI"),
    #: rendered in a labelled trough on the browser landing page so the user
    #: can see WHOSE login just finished. Optional because the page is honest
    #: without it — the trough is omitted rather than faked (mirrors how the
    #: MCP flow treats its server URL).
    provider_label: str | None = None
    #: Strict callbacks authenticate denials too and never relay arbitrary query
    #: values to a host or to the browser (where they could expose a credential).
    callback_denial_message: str | RenderedMessage | None = None

    def __post_init__(self) -> None:
        # A port ladder and a pinned literal URI are mutually exclusive by
        # construction: `redirect_uri()` returns the pinned string verbatim, so
        # binding the second rung would advertise the first rung's port and the
        # provider would redirect the browser to a closed socket. Refusing here
        # turns a subtle, provider-side, post-browser failure into an obvious
        # local one at construction time.
        if self.fallback_ports and self.redirect_uri is not None:
            raise ValueError(
                "fallback_ports cannot be combined with a pinned redirect_uri: the "
                "advertised URI must name the port actually bound."
            )
        if self.fallback_ports and self.allow_port_fallback:
            raise ValueError(
                "fallback_ports requires allow_port_fallback=False: the ladder IS the "
                "allowlist, and an OS-assigned port would defeat it."
            )

    @property
    def candidate_ports(self) -> tuple[int, ...]:
        """Every port this flow may bind, in the order they are tried.

        Deduplicated so a provider that lists its preferred port again among
        the fallbacks does not spend a second retry budget on it.
        """
        ordered = (self.preferred_port, *self.fallback_ports)
        seen: dict[int, None] = {}
        for port in ordered:
            seen.setdefault(port, None)
        return tuple(seen)


class OAuthCallbackFlow(ABC):
    """Base class for authorization-code + PKCE logins with a loopback server.

    Subclasses implement only :meth:`generate_auth_url` and
    :meth:`exchange_token`. The base owns the server lifecycle, route
    dispatch, timeout, abort handling, and the browser launch (injectable
    for tests).
    """

    def __init__(
        self,
        options: CallbackFlowOptions,
        callbacks: LoginCallbacks | None = None,
        *,
        open_browser: Callable[[str], None] | None = None,
        signal: AbortSignal | None = None,
    ) -> None:
        self.options = options
        self.callbacks = callbacks or LoginCallbacks()
        self._open_browser = open_browser or (lambda url: webbrowser.open(url))
        self._signal = signal
        self._server: asyncio.base_events.Server | None = None
        self._bound_port: int | None = None
        self._pending_auth_url: str | None = None
        self._captured: asyncio.Future[tuple[str, str]] | None = None
        self._capture_error: asyncio.Future[str | LoginDeniedError] | None = None
        #: Resolved when a newer login asks this one to stand down over
        #: ``/cancel``. Separate from ``_capture_error`` because the outcome is
        #: a CANCELLATION, not a failure: hosts report the two differently, and
        #: a superseded login is not an error the user did anything about.
        self._cancelled: asyncio.Future[str] | None = None
        self._sent_state: str | None = None
        self._launch_csrf_token: str | None = None

    # -- subclass hooks ----------------------------------------------------

    def launch_disclosure_html(self, csrf_token: str) -> bytes | None:
        """Optional pre-consent disclosure HTML served at ``GET /launch``.

        Returning ``None`` (default) preserves the immediate ``302`` redirect to
        the provider authorization URL. Returning UTF-8 HTML serves a prominent
        disclosure page that requires explicit ``POST /launch/confirm`` with the
        per-flow ``csrf_token`` before redirecting (``303``) to the IdP.
        """
        return None

    @abstractmethod
    async def generate_auth_url(self, state: str, redirect_uri: str) -> str:
        """Build the provider authorization URL (PKCE params already stored)."""

    @abstractmethod
    async def exchange_token(self, code: str, state: str, redirect_uri: str) -> dict[str, Any]:
        """Exchange ``code`` for the provider credentials mapping (the shape is
        flow-specific, but always the ``OAuthCredentials`` dict the auth store
        persists)."""

    # -- server ------------------------------------------------------------

    @property
    def bound_port(self) -> int | None:
        """The port the loopback server actually bound to (None before start)."""
        return self._bound_port

    def redirect_uri(self) -> str:
        opts = self.options
        if opts.redirect_uri:
            return opts.redirect_uri
        port = self._bound_port if self._bound_port is not None else opts.preferred_port
        return f"http://{opts.callback_hostname}:{port}{opts.callback_path}"

    async def _cancel_stale_server(self, port: int) -> None:
        """Ask whatever holds ``port`` to shut down, if it is one of ours.

        A previous login of ours that is still parked on its timeout keeps the
        port for up to five minutes, and the user experiences that as "login is
        broken" with no way to tell it apart from Cursor squatting on 1455.
        Upstream Codex handles it by poking ``/cancel`` on the incumbent before
        retrying (`server.rs::send_cancel_request`), and this mirrors it.

        The other half of this is the ``/cancel`` ROUTE in
        ``_handle_connection``. Without it this method is theatre: the request
        is sent, our sibling answers 404, the port stays held, and the retry
        budget is spent waiting for a release that never comes. That was the
        state this code shipped in first, and it mattered most for Anthropic
        and Z.AI, which have no second rung to fall back to.

        Strictly best-effort: an unrelated server on that port answers 404 or
        garbage and nothing changes, so every failure here is swallowed and the
        retry ladder proceeds either way. It is deliberately a raw request
        rather than an httpx call -- the target may not speak HTTP at all.
        """
        writer: asyncio.StreamWriter | None = None
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection("127.0.0.1", port),
                timeout=STALE_CANCEL_TIMEOUT_SECONDS,
            )
            writer.write(
                b"GET /cancel HTTP/1.1\r\n"
                + f"Host: 127.0.0.1:{port}\r\n".encode("ascii")
                + b"Connection: close\r\n\r\n"
            )
            await asyncio.wait_for(writer.drain(), timeout=STALE_CANCEL_TIMEOUT_SECONDS)
            # Read the reply only to give the peer a chance to act on the
            # request before the socket closes; the content is irrelevant.
            await asyncio.wait_for(reader.read(64), timeout=STALE_CANCEL_TIMEOUT_SECONDS)
        except Exception:
            logger.debug("stale-login cancel on port %s did not complete", port, exc_info=True)
        finally:
            if writer is not None:
                try:
                    writer.close()
                    await writer.wait_closed()
                except Exception:
                    pass

    async def _try_bind(self, port: int, *, required: bool, may_cancel: bool = True) -> bool:
        """Bind ``port``. Returns True on success.

        ``required`` says whether this port is the only acceptable answer, and
        it decides whether waiting is worth anything. When the provider
        validates the redirect URI, a busy port is the difference between a
        login and no login, so it is worth ~2 s of retries to outlast a sibling
        login still tearing down. When ANY port will do, that same wait buys
        nothing: an OS-assigned port is one syscall away and just as valid, so
        retrying only delays every login that happens to find the preferred
        port occupied. Spending the budget there was a straight regression --
        3.8 s added to a case that used to be instant.

        The ``/cancel`` poke follows the same rule for a subtler reason: it is
        aimed at a stale login server of OURS, and standing one down is only
        justified when we actually need its port.
        """
        attempts = PORT_RETRY_ATTEMPTS if required else 1
        cancel_attempted = False
        for attempt in range(attempts):
            try:
                await self._listen(port)
                return True
            except OSError:
                if not required:
                    return False
                if may_cancel and not cancel_attempted:
                    cancel_attempted = True
                    await self._cancel_stale_server(port)
                if attempt < attempts - 1:
                    await asyncio.sleep(PORT_RETRY_DELAY_SECONDS)
        return False

    async def _start_server(self) -> None:
        opts = self.options
        # A provider that validates redirect URIs gets a BOUNDED ladder of
        # allowlisted ports and nothing else; everyone else keeps the single
        # preferred port plus an OS-assigned fallback. Either way a port we
        # cannot use must fail HERE -- before the browser opens -- which is the
        # invariant this module's docstring states.
        pinned = opts.redirect_uri is not None or not opts.allow_port_fallback
        candidates = opts.candidate_ports if pinned else (opts.preferred_port,)

        for index, port in enumerate(candidates):
            # Only the PREFERRED rung is poked, matching upstream's
            # `!using_fallback_port` guard. A fallback rung is a port we merely
            # may use, so an incumbent there has at least as much claim to it
            # as we do; standing one down to save ourselves a rung we do not
            # need would be taking someone else's login for our convenience.
            if await self._try_bind(port, required=pinned, may_cancel=index == 0):
                return

        if pinned:
            # `lsof` is a blocking subprocess, and this runs on the event loop
            # that a TUI is drawing from. Off-thread so the failure message
            # costs a thread rather than a visible freeze.
            holders = await asyncio.to_thread(_describe_port_holders, candidates)
            raise ConfigurationError(self._port_unavailable_message(candidates, holders))

        try:
            await self._listen(0)
        except OSError as exc:
            raise ConfigurationError(f"Could not bind a loopback callback server: {exc}") from exc

    async def _listen(self, port: int) -> None:
        """Bind ``port`` and serve on it, recording the server BEFORE any yield.

        Why not ``self._server = await asyncio.start_server(...)``: that call
        binds and listens, then yields once (``create_server``'s trailing
        ``sleep(0)``) BEFORE it returns the server. A cancellation landing on
        that yield -- a desktop sign-in superseded inside its first steps, which
        a burst of starts produces -- raises out of the ``await`` with the
        socket already listening and no reference to it anywhere, so ``run``'s
        ``_stop_server`` had nothing to close. The listener then held the fixed
        callback port for the life of the process, and every later sign-in
        silently advertised an ephemeral redirect port instead (QA round 2, Q1;
        reproduced deterministically by cancelling at each yield in turn).

        ``start_serving=False`` makes ``create_server`` return with no await
        between the bind and the return, so the server is on ``self._server``
        before anything can cancel us; ``start_serving`` then accepts
        connections, and a cancel on ITS yield leaves a recorded server that
        ``_stop_server`` closes.
        """
        self._server = await asyncio.start_server(
            self._handle_connection, "127.0.0.1", port, start_serving=False
        )
        self._bound_port = self._socket_port()
        try:
            await self._server.start_serving()
        except OSError:
            # ``start_serving`` is where ``listen()`` actually runs, so it can
            # fail on a socket that is already bound. The caller retries or falls
            # back to ``_listen(0)``, both of which overwrite ``self._server`` --
            # so close this one now or its bound socket leaks for the life of the
            # process (review round 3, NIT 1).
            server, self._server, self._bound_port = self._server, None, None
            server.close()
            raise

    def _port_unavailable_message(self, candidates: tuple[int, ...], holders: str = "") -> str:
        """Explain a failed bind in terms the user can act on.

        This message is the entire user-visible surface of the failure, and the
        opaque version of it ("Port N is required ... Stop the process holding
        it") sent users to search engines: it named no way to FIND the process,
        and it did not say why an arbitrary port could not simply be used
        instead. So it names the port, names what is holding it when the OS will
        tell us, and gives the command to look for oneself.
        """
        provider = self.options.provider_label or "This provider"
        if len(candidates) == 1:
            port = candidates[0]
            where = f"Port {port} is required for the {provider} login"
        else:
            listed = ", ".join(str(port) for port in candidates)
            where = f"The {provider} login can only use port {listed}, and all are"
        busy = " but is already in use." if len(candidates) == 1 else " in use."
        detail = f" {holders}" if holders else ""
        # `lsof` takes a comma list, so one command covers every candidate --
        # naming only the first left the second port's holder unfindable in
        # exactly the two-port case this message exists for.
        probe = f"lsof -nP -iTCP:{','.join(str(port) for port in candidates)} -sTCP:LISTEN"
        message = (
            f"{where}{busy}{detail} {provider} only accepts redirect URIs on "
            f"{'that port' if len(candidates) == 1 else 'those ports'}, so the login "
            "cannot fall back to another one. Quit the process holding it and run the "
            f"login again — `{probe}` shows what it is."
        )
        # This failure happens BEFORE the server starts, so the paste prompt --
        # the fallback this flow otherwise leans on -- is never offered. That
        # left the only stated remedy "kill the other process", which a user
        # who does not own that process cannot do. Naming the paste route makes
        # the hard failure recoverable, and it is only mentioned where a host
        # has actually attached a prompt.
        if self.callbacks.on_manual_code_input is not None:
            message += (
                " If you cannot free the port, run the login again and use the "
                "paste option: approve the sign-in in your browser, then paste "
                "the code or the whole redirect URL at the prompt."
            )
        return message

    def _socket_port(self) -> int | None:
        """The actually-bound port — the one that lands in redirect_uri."""
        if self._server is None or not self._server.sockets:
            return None
        return int(self._server.sockets[0].getsockname()[1])

    async def _stop_server(self) -> None:
        if self._server is not None:
            self._server.close()
            try:
                await self._server.wait_closed()
            except Exception:
                pass
            self._server = None

    async def _read_form_body(
        self,
        raw_headers: bytes,
        reader: asyncio.StreamReader,
        *,
        max_bytes: int = 16_384,
    ) -> dict[str, list[str]] | None:
        """Read a bounded ``application/x-www-form-urlencoded`` POST body."""
        content_length: int | None = None
        for line in raw_headers.split(b"\r\n")[1:]:
            if b":" not in line:
                continue
            name, value = line.split(b":", 1)
            header_name = name.strip().lower()
            if header_name == b"transfer-encoding":
                return None
            if header_name == b"content-length":
                if content_length is not None:
                    return None
                raw_len = value.strip()
                if not raw_len.isdigit():
                    return None
                content_length = int(raw_len)
        if content_length is None:
            content_length = 0
        if content_length < 0 or content_length > max_bytes:
            return None
        if content_length == 0:
            return {}
        try:
            body = await asyncio.wait_for(reader.readexactly(content_length), timeout=10.0)
        except (asyncio.IncompleteReadError, asyncio.TimeoutError, ConnectionError):
            return None
        return urllib.parse.parse_qs(body.decode("utf-8", "replace"), keep_blank_values=False)

    @staticmethod
    def _authorize_origin(url: str) -> str | None:
        """Extract a CSP-safe ``scheme://netloc`` origin for ``form-action``.

        Chromium applies ``form-action`` across cross-origin 303 redirects from
        ``POST /launch/confirm``, so the exact authorization origin must be
        paired with ``'self'`` (never a wildcard ``*``).
        """
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            return None
        if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
            return None
        if any(ord(ch) <= 0x20 or ord(ch) == 0x7F or ch in ";,*" for ch in parsed.netloc):
            return None
        return f"{parsed.scheme}://{parsed.netloc}"

    def _valid_launch_csrf(self, form: dict[str, list[str]] | None) -> bool:
        if form is None or not self._launch_csrf_token:
            return False
        submitted = (form.get("csrf_token") or [""])[0]
        if not submitted:
            return False
        return hmac.compare_digest(submitted, self._launch_csrf_token)

    async def _handle_connection(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        """Minimal HTTP/1.1 request parsing for loopback OAuth routes."""
        try:
            raw = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=10.0)
        except (asyncio.IncompleteReadError, asyncio.TimeoutError, ConnectionError):
            raw = b""
        request_line = raw.split(b"\r\n", 1)[0].decode("latin-1", "replace")
        parts = request_line.split(" ")
        method, target = (parts[0], parts[1]) if len(parts) >= 2 else ("", "")
        if not method or not target:
            # Browsers may preconnect while the user is still granting consent.
            # A timed-out/unfinished request is not an unknown HTTP route: an
            # unsolicited 404 can be reused for the later callback navigation,
            # showing "Nothing here" until reload. Close silently so that the
            # browser reconnects, without consuming or failing the OAuth flow.
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass
            return
        path = urllib.parse.urlsplit(target).path

        opts = self.options
        if path == opts.callback_path and method == "GET":
            denial = opts.callback_denial_message
            denial_text = denial.text if isinstance(denial, RenderedMessage) else denial
            raw_query = urllib.parse.urlsplit(target).query
            # Inspect raw query pairs with keep_blank_values=True so an empty
            # `state=` parameter or duplicate `state` parameter is recognized as
            # present and checked against `_sent_state`, rather than silently
            # dropped by parse_qsl(keep_blank_values=False).
            raw_fields = urllib.parse.parse_qsl(raw_query, keep_blank_values=True)
            fields = raw_fields if denial is not None else urllib.parse.parse_qsl(raw_query)
            query = dict(fields)
            error = query.get("error")
            if denial is not None and (
                not self._sent_state
                or not secrets.compare_digest(
                    query.get("state", "").encode(), self._sent_state.encode()
                )
                or len(fields) != len(query)
                or (error and "code" in query)
            ):
                # This applies before treating even a denial as Google's answer.
                self._finish_error(
                    "Authorization callback state mismatch — stale tab or forged redirect. "
                    "Restart the login."
                )
                await self._respond(
                    writer, 200, self._page("Sign-in failed", denial, tone="danger")
                )
            elif error and denial is not None:
                assert denial_text is not None
                self._finish_error(
                    LoginDeniedError(denial_text) if error == "access_denied" else denial_text
                )
                await self._respond(
                    writer, 200, self._page("Sign-in failed", denial, tone="danger")
                )
            elif error:
                desc = query.get("error_description", "")
                state_values = [value for key, value in raw_fields if key == "state"]
                state_present = bool(state_values)
                # Compare UTF-8 bytes so non-ASCII query values (e.g. %C3%A9)
                # never raise TypeError inside secrets.compare_digest.
                state_matches = (
                    len(state_values) == 1
                    and self._sent_state is not None
                    and secrets.compare_digest(
                        state_values[0].encode("utf-8"), self._sent_state.encode("utf-8")
                    )
                )
                if state_present and not state_matches:
                    # Reject any present-but-mismatched (including empty `state=`
                    # or duplicate `state`) callback as a forged/stale redirect
                    # without reflecting attacker-supplied `error_description`.
                    self._finish_error(
                        "Authorization callback state mismatch — stale tab or forged redirect. "
                        "Restart the login."
                    )
                    body = self._page(
                        "Sign-in failed",
                        "Authorization callback state mismatch — stale tab or forged redirect. "
                        "You can start the login again from Local Operator.",
                        tone="danger",
                    )
                    await self._respond(writer, 200, body)
                else:
                    # The raw error code is preserved verbatim (it is the string a
                    # user searches for), but a bare `access_denied` left the
                    # terminal with a verdict and no next step. Naming the remedy
                    # matches the paste-fallback path's message above. Raise typed
                    # LoginDeniedError ONLY when `state` is present AND matches
                    # `_sent_state` so an unauthenticated local GET without state
                    # cannot masquerade as a verified user denial (and legacy
                    # stateless tests still receive plain LoginError).
                    error_message = (
                        f"Authorization failed: {error} {desc}".strip()
                        + ". Nothing was connected — run the login again to retry."
                    )
                    self._finish_error(
                        LoginDeniedError(error_message)
                        if error == "access_denied" and state_matches
                        else error_message
                    )
                    # The provider's words go in their own labelled trough rather
                    # than into our sentence — same voice boundary the MCP flow
                    # draws, and where a bare `access_denied` reads as data rather
                    # than as broken English. Stripped `desc` falls back to the
                    # error code so a `error_description=%20%20%20` redirect still
                    # names what went wrong.
                    body = self._page(
                        "Sign-in failed",
                        "The provider did not grant this sign-in, so nothing was "
                        "connected. You can start the login again from Local Operator.",
                        tone="danger",
                        provider_message=desc.strip() or error,
                    )
                    await self._respond(writer, 200, body)
            else:
                code = query.get("code", "")
                state = query.get("state", "")
                if code:
                    # PR-13: a pinned loopback port accepts any local
                    # connection — verify the state we sent before trusting
                    # the code.
                    if self._sent_state is not None and not secrets.compare_digest(
                        state, self._sent_state
                    ):
                        self._finish_error(
                            "Authorization callback state mismatch — stale tab or forged "
                            "redirect. Restart the login."
                        )
                        body = self._page(
                            "Sign-in failed",
                            "This redirect did not match the login Local Operator "
                            "started. It may be a stale tab, or a redirect it "
                            "never asked for. Nothing was connected. Restart the "
                            "login from Local Operator.",
                            tone="danger",
                        )
                        await self._respond(writer, 200, body)
                    else:
                        self._finish(code, state)
                        # "Authorization complete", not "Signed in": this page is
                        # served on CODE receipt, before the token exchange, and
                        # its own detail line says the sign-in is still finishing.
                        # Matches the register of the MCP surface's "Authorized"
                        # (D1, PR #177 design round 1).
                        body = self._page(
                            "Authorization complete",
                            "Local Operator has the authorization code and is "
                            "finishing the sign-in.",
                            tone="success",
                        )
                        await self._respond(writer, 200, body)
                else:
                    # PR-14: no code AND no error — fail the login promptly
                    # instead of hanging out the 300 s timeout.
                    self._finish_error(
                        "Authorization callback arrived with neither a code nor an error "
                        "parameter. Restart the login."
                    )
                    body = self._page(
                        "No authorization code",
                        "The redirect arrived without an authorization code, so "
                        "there is nothing to hand back. You can start the login "
                        "again from Local Operator.",
                        tone="danger",
                    )
                    await self._respond(writer, 200, body)
        elif path == "/cancel" and method == "GET":
            # A NEWER login of ours found this port busy and is asking this
            # one to stand down so it can have it. Without this route the poke
            # in `_cancel_stale_server` lands on the 404 below and the
            # incumbent keeps the port -- which made the retry ladder's whole
            # premise ("the usual holder is a sibling still parked on its
            # timeout") false for our own servers. Upstream Codex implements
            # the same route for the same reason (`server.rs` `"/cancel" =>
            # ResponseAndExit`).
            #
            # Safe to honour unauthenticated: it is reachable only from
            # loopback, it destroys no credential, and the worst a local
            # process can do with it is end a login the user can simply run
            # again. It deliberately carries NO state check -- the caller is a
            # sibling process that never saw our `state`, which is the whole
            # point.
            self._finish_cancelled("Login superseded by a newer sign-in that needed this port.")
            body = self._page(
                "Sign-in cancelled",
                "Another sign-in started and took over this address, so this "
                "one was stopped. Nothing was connected. Continue in the "
                "window where you started the newer sign-in.",
                closable=False,
            )
            await self._respond(writer, 200, body)
        elif path == "/cancel" and method == "POST":
            form = await self._read_form_body(raw, reader)
            if not self._valid_launch_csrf(form):
                body = self._page(
                    "Invalid request",
                    "This cancellation request could not be verified. Close this tab or "
                    "restart sign-in from Local Operator.",
                    tone="danger",
                    show_provider=False,
                )
                await self._respond(writer, 403, body)
            else:
                self._finish_cancelled("Sign-in cancelled from the disclosure page.")
                body = self._page(
                    "Sign-in cancelled",
                    "You cancelled sign-in before connecting your account. Nothing was connected.",
                    closable=True,
                )
                await self._respond(writer, 200, body)
        elif path == "/launch" and method == "GET":
            if self._pending_auth_url:
                if self._launch_csrf_token is None:
                    self._launch_csrf_token = secrets.token_urlsafe(32)
                disclosure = self.launch_disclosure_html(self._launch_csrf_token)
                if disclosure is not None:
                    auth_origin = self._authorize_origin(self._pending_auth_url)
                    form_action = f"'self' {auth_origin}" if auth_origin else "'self'"
                    await self._respond(
                        writer,
                        200,
                        disclosure,
                        extra_headers=[
                            ("X-Frame-Options", "DENY"),
                            ("X-Content-Type-Options", "nosniff"),
                            (
                                "Content-Security-Policy",
                                f"default-src 'none'; style-src 'unsafe-inline'; "
                                f"form-action {form_action}",
                            ),
                            ("Referrer-Policy", "no-referrer"),
                        ],
                    )
                else:
                    await self._respond(
                        writer,
                        302,
                        b"",
                        extra_headers=[("Location", self._pending_auth_url)],
                    )
            else:
                body = self._page(
                    "No login in progress",
                    "There is no sign-in waiting on this address. Start the "
                    "login again from Local Operator.",
                    closable=False,
                    show_provider=False,
                )
                await self._respond(writer, 404, body)
        elif path == "/launch/confirm":
            if method != "POST":
                body = self._page(
                    "Method not allowed",
                    "Confirm sign-in from the Local Operator disclosure page.",
                    tone="danger",
                    closable=False,
                    show_provider=False,
                )
                await self._respond(writer, 405, body, extra_headers=[("Allow", "POST")])
            else:
                form = await self._read_form_body(raw, reader)
                if not self._valid_launch_csrf(form) or not self._pending_auth_url:
                    body = self._page(
                        "Invalid confirmation",
                        "This sign-in confirmation could not be verified or has expired. "
                        "Start the login again from Local Operator.",
                        tone="danger",
                        closable=False,
                        show_provider=False,
                    )
                    await self._respond(writer, 403, body)
                else:
                    await self._respond(
                        writer,
                        303,
                        b"",
                        extra_headers=[
                            ("Location", self._pending_auth_url),
                            ("Referrer-Policy", "no-referrer"),
                        ],
                    )
        else:
            # Browsers ask for /favicon.ico off their own bat; a neutral 404
            # keeps a speculative fetch from being mistaken for the redirect.
            body = self._page(
                "Nothing here",
                "This address only answers the login redirect.",
                closable=False,
                show_provider=False,
            )
            await self._respond(writer, 404, body)
        try:
            writer.close()
            await writer.wait_closed()
        except Exception:
            pass

    def _page(
        self,
        title: str,
        detail: str | RenderedMessage,
        *,
        tone: Tone = "neutral",
        provider_message: str | None = None,
        closable: bool = True,
        show_provider: bool = True,
    ) -> bytes:
        """One outcome of this login, as the shared Local Operator page.

        Same document the MCP OAuth listener serves (``callback_page``), so a
        user who authorizes a provider and an MCP server sees one product on
        both landings instead of a styled card on one and bare ``<h1>`` HTML
        on the other. The provider's display name rides along when the flow
        knows it — but only on real outcome pages. ``show_provider=False`` is
        for the neutral 404s (a speculative favicon fetch, ``/launch`` with
        nothing pending): a non-event given the outcome grammar of a labelled
        provider trough would read as if something happened with that provider
        (F2/D2, PR #177 round 1).
        """
        localized = detail if isinstance(detail, RenderedMessage) else None
        return render_callback_page(
            title,
            detail.text if isinstance(detail, RenderedMessage) else detail,
            tone=tone,
            provider=self.options.provider_label if show_provider else None,
            provider_message=provider_message,
            # The native denial detail already tells the user to close the tab.
            closable=closable and localized is None,
            detail_locale=localized.source_locale if localized is not None else None,
        ).encode()

    async def _respond(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        body: bytes,
        extra_headers: list[tuple[str, str]] | None = None,
    ) -> None:
        reason = {
            200: "OK",
            302: "Found",
            303: "See Other",
            403: "Forbidden",
            404: "Not Found",
            405: "Method Not Allowed",
        }.get(status, "OK")
        lines = [
            f"HTTP/1.1 {status} {reason}",
            f"Content-Length: {len(body)}",
            "Content-Type: text/html; charset=utf-8",
            "Cache-Control: no-store",
            "Connection: close",
        ]
        for name, value in extra_headers or []:
            lines.append(f"{name}: {value}")
        payload = ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1") + body
        try:
            writer.write(payload)
            await writer.drain()
        except Exception:
            pass

    def _clear_launch_state(self) -> None:
        self._pending_auth_url = None
        self._launch_csrf_token = None

    def _finish(self, code: str, state: str) -> None:
        self._clear_launch_state()
        if self._captured and not self._captured.done():
            self._captured.set_result((code, state))

    def _finish_error(self, message: str | LoginDeniedError) -> None:
        self._clear_launch_state()
        if self._capture_error and not self._capture_error.done():
            self._capture_error.set_result(message)

    def _finish_cancelled(self, message: str) -> None:
        self._clear_launch_state()
        if self._cancelled and not self._cancelled.done():
            self._cancelled.set_result(message)

    def _launch_url(self) -> str | None:
        """Short 302 alias for the auth URL; only safe for loopback http(s)."""
        if self.options.manual_input_only or self._server is None or self._bound_port is None:
            return None
        uri = urllib.parse.urlsplit(self.redirect_uri())
        if uri.scheme not in ("http", "https") or uri.hostname not in (
            "localhost",
            "127.0.0.1",
        ):
            return None
        if self.options.callback_path == "/launch":
            return None
        return f"http://{self.options.callback_hostname}:{self._bound_port}/launch"

    def _timeout_message(self) -> str | None:
        """Timeout copy that names the recovery, when there is one.

        A timeout has two quite different causes and the generic message serves
        only the rarer one. Either the user walked away — nothing to say beyond
        "try again" — or the browser DID complete the sign-in but its redirect
        never reached this machine, which is the remote/SSH case and the
        reported claude.ai-portal case. In the second, the user has been
        staring at a page carrying the code all along; the default message
        ("check that the system clock is in sync") sends them nowhere useful.

        Returning None keeps :class:`LoginTimeoutError`'s existing default,
        including the WSL/VM clock-drift note, for flows with no paste path.
        """
        if self.callbacks.on_manual_code_input is None:
            return None
        provider = self.options.provider_label or "the provider"
        return (
            f"Timed out waiting for the {provider} login callback. If your browser "
            "finished the sign-in but showed you a login code — or stayed on the "
            f"{provider} website instead of returning here — its redirect never "
            "reached this machine. Run the login again and paste that code, or the "
            "whole redirect URL from the address bar, at the prompt. If you run "
            "inside WSL/a VM, check that the system clock is in sync."
        )

    def _instructions(self) -> str | None:
        """The line shown under the auth URL while the login is pending.

        Two affordances, and the second one is why this method exists. The
        ``/launch`` URL is a convenience. The PASTE fallback is the escape
        hatch for the failure users actually hit — a browser that never reaches
        this machine's loopback port (a remote/SSH/WSL session, or the reported
        case where the provider leaves the user sitting in its own web portal
        instead of redirecting). Anthropic's own documentation points at it:
        if the browser shows a login code instead of redirecting back, paste
        the code into the terminal.

        It used to be invisible. The prompt was attached and functional, but
        nothing on screen said it existed, so a user watching a browser that
        was never going to redirect had no way to learn there was anything to
        do but wait out the five-minute timeout. Announcing it up front costs
        one line and turns a dead end into a recovery.

        Only announced when a prompt is actually attached
        (``on_manual_code_input``): promising a paste target that no host will
        offer is worse than saying nothing.
        """
        parts: list[str] = []
        launch_url = self._launch_url()
        if launch_url:
            parts.append(f"Or open: {launch_url}")
        if self.callbacks.on_manual_code_input is not None:
            parts.append(
                "If your browser shows a login code instead of returning here, "
                "paste that code — or the whole redirect URL from the address "
                "bar — at the prompt below."
            )
        return "\n".join(parts) if parts else None

    # -- driver ------------------------------------------------------------

    async def run(self) -> dict[str, Any]:
        """Run the full flow and return the exchanged credentials.

        Raises :class:`LoginCancelledError`, :class:`LoginTimeoutError`,
        :class:`ConfigurationError`, or whatever :meth:`exchange_token` raises.
        """
        loop = asyncio.get_running_loop()
        self._captured = loop.create_future()
        self._capture_error = loop.create_future()
        self._cancelled = loop.create_future()
        state = secrets.token_hex(16)
        self._sent_state = state
        self._launch_csrf_token = secrets.token_urlsafe(32)
        try:
            if not self.options.manual_input_only:
                await self._start_server()
            redirect_uri = self.redirect_uri()
            auth_url = await self.generate_auth_url(state, redirect_uri)
            self._pending_auth_url = auth_url
            launch_url = self._launch_url()
            browser_target = (
                launch_url
                if launch_url is not None
                and self.launch_disclosure_html(self._launch_csrf_token) is not None
                else auth_url
            )

            await report_flow_details(
                self.callbacks,
                launch_url=launch_url,
                expires_in=self.options.timeout_seconds,
            )
            if self.callbacks.on_auth_url is not None:
                await maybe_await(
                    self.callbacks.on_auth_url(auth_url, instructions=self._instructions())
                )
            if not self.options.manual_input_only:
                try:
                    self._open_browser(browser_target)
                except Exception:
                    pass  # headless host; the URL was already surfaced

            code, cb_state = await self._await_code()
            return await self.exchange_token(code, cb_state or state, redirect_uri)
        finally:
            await self._stop_server()

    async def _await_code(self) -> tuple[str, str]:
        assert self._captured is not None and self._capture_error is not None
        # `run()` creates this, but `_await_code` is also driven directly (by
        # tests, and by any caller that owns its own server lifecycle). A
        # future added to this class must not become a precondition existing
        # callers have to learn about, so it is created on demand here.
        if self._cancelled is None:
            self._cancelled = asyncio.get_running_loop().create_future()
        waiters: list[asyncio.Future[Any]] = []
        loop = asyncio.get_running_loop()

        async def _manual() -> tuple[str, str]:
            # Only paste-code providers may prompt; otherwise this races the
            # HTTP callback and leaves a dirty terminal (see module docstring).
            # The loops park forever: this task exists only to lose the race in
            # asyncio.wait, and re-parking is the correct answer if a future
            # ever did resolve.
            prompt = self.callbacks.on_manual_code_input
            while prompt is None:
                await asyncio.Future()  # park forever
            while True:
                pasted = await maybe_await(prompt())
                while pasted is None:
                    await asyncio.Future()  # declined; keep waiting for the browser
                try:
                    return _parse_pasted_callback(pasted.strip())
                except LoginError as exc:
                    # A paste this task cannot use must not end the login, AND
                    # must not leave the user with nowhere to put a corrected
                    # one. Two rules meet here:
                    #
                    # The prompt RACES the loopback callback -- it is the
                    # fallback for a browser that cannot reach this machine --
                    # so raising would let a mistyped URL kill a sign-in the
                    # browser was about to finish. That is why the line above
                    # re-parks on a DECLINED paste rather than failing.
                    #
                    # But parking is only the right answer when the callback can
                    # still win, and for the user this fallback EXISTS for it
                    # cannot: their browser is on another machine. For them a
                    # single mis-paste meant a settled prompt, a message telling
                    # them to copy the address bar, and no field left to paste
                    # it into -- then silence until the timeout. So the reason
                    # is reported and the prompt is offered AGAIN, which is the
                    # only outcome that matches what the message asks for.
                    #
                    # Declining the re-prompt still parks, so a user who has
                    # given up waits for the browser or the timeout exactly as
                    # before, and the callback keeps its chance to win either
                    # way because this loop never blocks it.
                    await report_safely(
                        self.callbacks.on_warning or self.callbacks.on_progress,
                        str(exc),
                    )
                    # Ordered after the message so a host that repaints on
                    # rejection does so with the reason already on screen
                    # above it.
                    await report_safely(self.callbacks.on_input_rejected)
                    # Yield before asking again. A host may implement
                    # ``on_manual_code_input`` SYNCHRONOUSLY (the callbacks are
                    # documented to allow it, and the CLI host and the tests
                    # both do), in which case nothing in this loop body ever
                    # suspends: ``maybe_await`` returns without awaiting on a
                    # plain value, so the loop would spin without returning
                    # control to the scheduler. That starves the whole event
                    # loop -- the loopback callback future can never be
                    # resolved, and the flow's own timeout can never fire, so a
                    # single bad paste hangs the login forever instead of
                    # merely ending it. Handing one iteration back to the
                    # scheduler is what keeps the race the comment above
                    # describes actually winnable.
                    #
                    # A host that returns a value WITHOUT waiting for the user
                    # (a test double, not a real prompt -- the TUI awaits a
                    # mounted block's future and the CLI awaits
                    # `asyncio.to_thread(read_line)`) will re-offer in a tight
                    # loop until another waiter wins or the flow's timeout
                    # fires. Bounded in TIME, not in WORK: the loop also
                    # reports each rejection, so such a host would see tens of
                    # thousands of warnings inside one timeout window (~37k in
                    # 1s when measured). Liveness is what the yield restores;
                    # an immediate-return prompt is a host bug, and this note
                    # exists so it reads as one rather than as merely wasteful.
                    await asyncio.sleep(0)

        async def _abort_watch() -> tuple[str, str]:
            assert self._signal is not None
            await self._signal.wait()
            raise LoginCancelledError(self._signal.reason or "Login cancelled")

        waiters.append(self._captured)
        waiters.append(self._capture_error)
        waiters.append(self._cancelled)
        waiters.append(loop.create_task(_manual()))
        if self._signal is not None:
            waiters.append(loop.create_task(_abort_watch()))

        try:
            done, _pending = await asyncio.wait(
                waiters,
                timeout=self.options.timeout_seconds,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            for task in waiters:
                task.cancel()
            # Let the cancelled helper tasks (the paste-code reader above all)
            # run their cleanup NOW, before ``exchange_token`` runs. A provider
            # whose exchange opens a second, post-callback prompt (Vertex asks
            # for a project ID when none is discoverable) otherwise races the
            # first prompt's teardown: the host's ``finally`` would clear the
            # NEW prompt's pending state, leaving Desktop with no field to
            # answer (409 on input) and the CLI with a stale reader.
            helpers = [task for task in waiters if isinstance(task, asyncio.Task)]
            if helpers:
                await asyncio.wait(helpers)

        if not done:
            raise LoginTimeoutError(self._timeout_message())

        # ``done`` is a SET, and more than one waiter can land in it: futures
        # that resolve in the same event-loop pass are all reported together,
        # so iterating it directly lets HASH ORDER pick the outcome. That is
        # not a theoretical concern -- a browser callback arriving as a sibling
        # login pokes ``/cancel`` co-resolves ``_captured`` with ``_cancelled``
        # and discarded an authorization code we already held (28% of
        # concurrent trials), and it downgraded a genuine
        # ``_capture_error`` -- the forged-redirect/state-mismatch check -- to a
        # cancellation that hosts render as a quiet "login cancelled" with no
        # remedy offered.
        #
        # So the outcomes are ranked and the most significant one wins,
        # regardless of which future the set happens to yield first:
        #
        #   0 success -- we hold a code. NEVER lose one that was captured:
        #     the user already approved in the browser, and a cancellation
        #     racing it does not un-approve it.
        #   1 failure -- a real error the user must see.
        #   2 cancellation -- correct only when nothing better happened.
        #
        # A cancelled waiter carries no outcome at all (the ``finally`` above
        # cancels every waiter, and ``.exception()`` on one raises rather than
        # returning), so it is ranked last and skipped.
        def _outcome_rank(task: asyncio.Future[Any]) -> int:
            if task.cancelled():
                return 3
            exc = task.exception()
            if exc is not None:
                # ``_abort_watch`` signals ctrl+C by RAISING; every other
                # exception is a real failure and outranks a cancellation.
                return 2 if isinstance(exc, LoginCancelledError) else 1
            # ``_captured`` and the manual-paste task both resolve to a
            # ``(code, state)`` tuple; only the string-valued futures below
            # describe a non-success.
            if isinstance(task.result(), (str, LoginDeniedError)):
                return 2 if task is self._cancelled else 1
            return 0

        for task in sorted(done, key=_outcome_rank):
            if task.cancelled():
                continue
            exc = task.exception()
            if exc is not None:
                raise exc
            result = task.result()
            if isinstance(result, LoginDeniedError):
                raise result
            if isinstance(result, str):
                # Which future resolved decides the EXCEPTION TYPE: a
                # superseded login is a cancellation (hosts report it quietly
                # and offer no remedy), while `_capture_error` is a real
                # failure worth surfacing.
                if task is self._cancelled:
                    raise LoginCancelledError(result)
                raise LoginError(result)
            return result
        raise LoginTimeoutError()  # every waiter was cancelled during teardown
