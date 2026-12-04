"""Mask OAuth/OIDC/SAML callback VALUES in browser-reported URLs and titles.

Why this exists
---------------
A browser action reports what is on screen: the page URL, the page title and a
``title — url`` line built from both. When the page is a sign-in CALLBACK the
URL carries a bearer-grade value — an authorization ``code``, an
``access_token``/``id_token`` in the FRAGMENT (implicit / hybrid /
``response_mode=fragment`` flows), a ``SAMLResponse`` — and a page with no
``<title>`` gets the URL itself as its title, so the same value appears two or
three times in one result. The shared shape table
(:mod:`local_operator.redaction_shapes`) masks credential-NAMED parameters it
can see, but it does not know OAuth's own vocabulary: ``code``, ``state``,
``session_state``, ``assertion``, ``SAMLResponse``, ``code_verifier`` passed
through, and its query-parameter rule is anchored on ``[?&]`` so a fragment
``#sig=`` passed too.

Scope and precision (docs/security/redaction-policy.md §2.1, §6)
-----------------------------------------------------------------
Only VALUES are masked. Key names, scheme, host, path, and every other
parameter stay byte-identical, so the agent still sees WHERE the browser
landed (``https://app.example.com/auth/callback?code=<masked>&state=<masked>
&scope=openid``). Names split into two tiers so an ordinary page keeps its
bytes:

* :data:`ALWAYS_SENSITIVE` — names with no non-credential reading in a URL
  (``access_token``, ``id_token``, ``SAMLResponse``, …). Masked in any URL.
* :data:`CALLBACK_SENSITIVE` — ``code``, ``state``, ``nonce``,
  ``session_state``: ordinary words that are a one-time grant or a replay /
  CSRF binding ONLY on a callback. Masked only when the URL is
  callback-shaped: it also carries an always-sensitive name, or an opaque
  ``code`` (>= :data:`_CODE_MIN_CHARS`) next to ``session_state``/``iss``/
  ``client_info``, next to an opaque ``state`` (see :func:`_is_opaque_state`),
  next to GitHub's install-time ``setup_action``, on a loopback host (RFC 8252
  §7.3 native-app redirect), or under a sign-in path segment. ``?code=US&state=CA``,
  ``?code=SUMMERSALE2026PROMO&state=CA`` and ``?state=closed`` stay readable.

Masking IN PLACE (inside the URL) and CONTAINMENT (scrubbing the value from
the rest of the result, registering it with the session) are separate tiers.
Only BEARER values — an always-sensitive name's value or a callback ``code`` —
are contained, and only when the shared promotion gate
(:func:`~local_operator.redaction_shapes.is_registerable_component`) accepts
them and they are not a path or origin (:func:`containable`). ``state``,
``nonce`` and ``session_state`` are CSRF / replay bindings that apps fill with
return paths, route names and tenant hosts; scrubbing or registering those
rewrote ``https://app.example.com/...`` links and later tool ARGUMENTS
(``git checkout -b <masked>``) — the #3943 over-redaction class — so they are
masked inside their callback URL and nowhere else. A title that echoes the
whole URL is still covered: it is a URL token too and the URL pass masks it.

Cost is linear in the result size: every pattern here is anchored at a
delimiter boundary so a long unbroken run (a ``data:`` URL, a base64 blob) is
scanned once, not once per offset — this runs on the event loop.

This module is pure; the browser tool applies it at its one result funnel
(``execute_browser`` in ``tools/builtin.py``).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any
from urllib.parse import quote, unquote, unquote_plus

from local_operator.redaction_shapes import REDACTION_MARKER, is_registerable_component

#: Parameter names whose value is a credential wherever it appears in a URL.
#: Compared case-insensitively. ``SAMLRequest``/``RelayState``/``SigAlg`` are
#: deliberately absent: an AuthnRequest and its relay pointer carry no
#: credential (the signature does, and ``signature``/``sig`` are listed).
ALWAYS_SENSITIVE = frozenset(
    {
        "access_token",
        "id_token",
        "refresh_token",
        "logout_token",
        "client_secret",
        "client_assertion",
        "assertion",
        "samlresponse",
        "samlart",
        "code_verifier",
        # Okta IDX interaction-code flow: a one-time grant redeemed with PKCE,
        # returned to the redirect URI in place of ``code``. A non-word name, so
        # it needs no callback context.
        "interaction_code",
        "oauth_token",
        "oauth_verifier",
        "token",
        "password",
        "passwd",
        "secret",
        "sig",
        "signature",
    }
)

#: Ordinary words that are a grant / replay binding only on a callback URL.
CALLBACK_SENSITIVE = frozenset({"code", "state", "nonce", "session_state"})

#: Companions that, next to an opaque ``code``, make a URL an OAuth callback
#: (RFC 6749 §4.1.2 ``state``; OIDC ``session_state``; RFC 9207 ``iss``;
#: Entra ID's ``client_info``).
_CODE_COMPANIONS = frozenset({"state", "session_state", "iss", "client_info"})

#: A GitHub App's install-time user authorization returns ``code`` with NO
#: ``state``, beside ``installation_id`` and ``setup_action``. ``setup_action``
#: is the marker: ``installation_id`` alone is too generic a name to make a
#: ``code`` a grant.
_INSTALL_COMPANIONS = frozenset({"setup_action"})

#: RFC 8252 §7.3: a native app's loopback redirect (``http://127.0.0.1:<port>/``)
#: carries ``code`` at an arbitrary path, often ``/``, with no ``state`` the
#: provider must echo. The host must be EXACTLY one of these literals — a name
#: that merely starts with ``localhost`` is an ordinary public host.
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "[::1]", "localhost"})

#: Path segments that name a sign-in landing page.
_CALLBACK_PATH = re.compile(
    r"(?i)(?:^|[/._-])(?:callback|callbacks|redirect|oauth2?|oidc|auth|authorize|"
    r"signin|sign-in|login|sso|acs|saml|cb)(?:$|[/._-])"
)

#: An authorization code is opaque and long (RFC 6749 leaves the format to the
#: issuer; GitHub's 20-hex is the shortest common one). A short ``code`` —
#: ``?code=US`` — is a country/promo/language code, not a grant.
_CODE_MIN_CHARS = 16

#: Exact-value echo scrubbing floor (see the module docstring).
_ECHO_MIN_CHARS = 8

#: Containment (session registration) floor, above the echo floor: a value
#: promoted session-wide outlives the result it came from.
REGISTER_MIN_CHARS = 12

#: A URL-ish token: a run without whitespace or the delimiters prose and JSON
#: wrap a URL in, containing ``?`` or ``#``. A scheme is NOT required — a
#: browser's fallback title for an untitled page is the URL without one.
#: The lookbehind anchors a token at the START of a run: unanchored, finditer
#: retried at every offset of a run with no ``?``/``#`` and rescanned to its
#: end each time — quadratic (a 32 KB ``data:`` URL took 8.7 s on the loop).
_URL_TOKEN = re.compile(r"(?<![^\s\"'<>`])[^\s\"'<>`]*[?#][^\s\"'<>`]*")

#: One ``name=value`` pair inside a query or fragment. The value stops at the
#: pair separators and at delimiters a URL token can be wrapped in.
_PAIR = re.compile(r"([A-Za-z0-9_.\-]+)=([^&#;\s\"'<>`()\[\]{}]*)")

#: Trailing punctuation that ends a sentence rather than a value.
_TRAILING = ".,;:!?"

#: Where a pair may begin: right after one of these.
_PAIR_SEPARATOR = re.compile(r"[?#&;]")


def _pairs(token: str) -> list[tuple[str, int, int]]:
    """``(lowercased name, value start, value end)`` for each query/fragment pair."""
    found: list[tuple[str, int, int]] = []
    start = min((i for i in (token.find("?"), token.find("#")) if i != -1), default=-1)
    if start == -1:
        return found
    consumed = start
    # A pair begins right after `?`, `#`, `&` or `;`; `=` inside a value
    # (base64 padding) is not a new pair. `_PAIR` is tried ONLY at those
    # positions (`.match`, not `finditer`): an unanchored search rescanned a
    # long name-character run from every offset — the same quadratic class as
    # `_URL_TOKEN`. Each attempt stops at the next separator, so the walk is
    # linear; positions inside a value already taken are skipped.
    for separator in _PAIR_SEPARATOR.finditer(token, start):
        if separator.start() < consumed:
            continue
        match = _PAIR.match(token, separator.end())
        if match is None:
            continue
        consumed = match.end()
        value_start, value_end = match.span(2)
        while value_end > value_start and token[value_end - 1] in _TRAILING:
            value_end -= 1
        found.append((match.group(1).lower(), value_start, value_end))
    return found


def _is_opaque_state(value: str) -> bool:
    """A ``state`` that looks generated, not a form field (``state=CA``).

    Clients mint ``state`` as random bytes, so it is long and not letters only;
    a shop's region/status ``state`` is a short word. This is what separates a
    callback at a plain path from ``/checkout?code=SUMMERSALE2026PROMO&state=CA``.
    """
    return len(value) >= 8 and not value.isalpha()


def _is_callback(token: str, pairs: list[tuple[str, int, int]]) -> bool:
    names = {name for name, _s, _e in pairs}
    if names & ALWAYS_SENSITIVE:
        return True
    code_lengths = [end - start for name, start, end in pairs if name == "code"]
    if not code_lengths or max(code_lengths) < _CODE_MIN_CHARS:
        return False
    if names & ((_CODE_COMPANIONS - {"state"}) | _INSTALL_COMPANIONS):
        return True
    if any(name == "state" and _is_opaque_state(token[s:e]) for name, s, e in pairs):
        return True
    head = re.split(r"[?#]", token, maxsplit=1)[0]
    if _host_of(head) in _LOOPBACK_HOSTS:
        return True
    return bool(_CALLBACK_PATH.search(_path_of(head)))


def _host_of(head: str) -> str:
    """The lowercased host of ``scheme://host[:port]/path`` (or ``host/path``).

    Userinfo and port are dropped; an IPv6 literal keeps its brackets, so it
    compares against :data:`_LOOPBACK_HOSTS` as written in a URL.
    """
    authority = head.split("://", 1)[-1].split("/", 1)[0].rsplit("@", 1)[-1].lower()
    if authority.startswith("["):
        return authority[: authority.find("]") + 1] if "]" in authority else authority
    return authority.split(":", 1)[0]


def _path_of(head: str) -> str:
    """The path of ``scheme://host/path`` (or ``host/path``), without the host."""
    without_scheme = head.split("://", 1)[-1]
    slash = without_scheme.find("/")
    return without_scheme[slash:] if slash != -1 else ""


def _sensitive_spans(token: str) -> list[tuple[int, int, str, str]]:
    """``(start, end, value, lowercased name)`` of each value to mask in place."""
    pairs = _pairs(token)
    if not pairs:
        return []
    callback = _is_callback(token, pairs)
    spans: list[tuple[int, int, str, str]] = []
    for name, start, end in pairs:
        if name not in ALWAYS_SENSITIVE and not (callback and name in CALLBACK_SENSITIVE):
            continue
        value = token[start:end]
        if not value or value == REDACTION_MARKER:
            continue
        spans.append((start, end, value, name))
    return spans


def _mask_named(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Mask callback values in every URL of ``text``; ``(name, value)`` of each."""
    if "=" not in text or ("?" not in text and "#" not in text):
        return text, []
    found: list[tuple[str, str]] = []
    out: list[str] = []
    last = 0
    for token_match in _URL_TOKEN.finditer(text):
        spans = _sensitive_spans(token_match.group(0))
        base = token_match.start()
        for start, end, value, name in spans:
            out.append(text[last : base + start])
            out.append(REDACTION_MARKER)
            last = base + end
            found.append((name, value))
    if not found:
        return text, []
    out.append(text[last:])
    return "".join(out), found


def mask_callback_urls(text: str) -> tuple[str, list[str]]:
    """Mask callback values in every URL of ``text``; return it and the values.

    Text with no sensitive pair is returned as the SAME string object, so an
    ordinary page's result is untouched byte for byte.
    """
    masked, found = _mask_named(text)
    return masked, [value for _name, value in found]


def _is_path_or_origin(value: str) -> bool:
    """A return path or an origin: a location, never a credential."""
    decoded = unquote_plus(value)
    return "://" in decoded or (decoded.startswith("/") and "/" in decoded[1:])


def containable(name: str, value: str) -> bool:
    """Whether a masked value may be scrubbed beyond its URL (echo, session).

    Bearer names only (always-sensitive, or the callback ``code``), and only
    values the shared promotion gate accepts: no ordinary word, no DNS-grammar
    name, no code keyword or placeholder, no path or origin. A refused value
    stays masked where its URL shows it.
    """
    if name not in ALWAYS_SENSITIVE and name != "code":
        return False
    if _is_path_or_origin(value):
        return False
    # No label: a URL parameter name is a NAME-driven hit, so the gate's
    # identifier refusal applies (its documented safe default).
    return is_registerable_component(value)


def _echo_forms(values: Iterable[str]) -> list[str]:
    """Each value and the spellings a title or prose may show it in."""
    forms: set[str] = set()
    for value in values:
        decoded = unquote(value)
        for form in (value, decoded, unquote_plus(value), quote(decoded, safe="")):
            # Each spelling passes the promotion gate on its own: a decoded
            # form can be a word or a name even when the raw one is not.
            if (
                len(form) >= _ECHO_MIN_CHARS
                and REDACTION_MARKER not in form
                and is_registerable_component(form)
            ):
                forms.add(form)
    # Longest first, so a value that contains another is replaced whole.
    return sorted(forms, key=len, reverse=True)


def _scrub_echoes(text: str, forms: list[str]) -> str:
    for form in forms:
        if form in text:
            text = text.replace(form, REDACTION_MARKER)
    return text


def redact_callback_strings(strings: list[str]) -> tuple[list[str], list[str]]:
    """Mask a result's strings as ONE unit; return them and the CONTAINED values.

    Two passes because the echo can come first: a title listed before the URL
    must still lose a value only the URL pass identifies. The returned values
    are the :func:`containable` ones only — what was echo-scrubbed and may be
    registered; a result can change with none returned (a callback ``state``).
    """
    masked: list[str] = []
    contained: list[str] = []
    changed = False
    for text in strings:
        new, found = _mask_named(text)
        masked.append(new)
        changed = changed or bool(found)
        contained.extend(value for name, value in found if containable(name, value))
    if not changed:
        return strings, []
    if not contained:
        return masked, []
    forms = _echo_forms(contained)
    return [_scrub_echoes(text, forms) for text in masked], contained


def _collect(value: Any, sink: list[str]) -> None:
    if isinstance(value, str):
        sink.append(value)
    elif isinstance(value, dict):
        for item in value.values():
            _collect(item, sink)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect(item, sink)


def _rebuild(value: Any, replacements: dict[str, str]) -> Any:
    if isinstance(value, str):
        return replacements.get(value, value)
    if isinstance(value, dict):
        return {key: _rebuild(item, replacements) for key, item in value.items()}
    if isinstance(value, list):
        return [_rebuild(item, replacements) for item in value]
    if isinstance(value, tuple):
        return tuple(_rebuild(item, replacements) for item in value)
    return value


def redact_callback_payload(texts: list[str], details: Any) -> tuple[list[str], Any, list[str]]:
    """Mask ``texts`` and every string nested in ``details`` together.

    Dict KEYS are never rewritten (a key is a name, not a value). Returns the
    new texts (the same list when nothing matched), the new details (the same
    object when nothing matched) and the contained values — see
    :func:`redact_callback_strings`; only those may be registered.
    """
    detail_strings: list[str] = []
    _collect(details, detail_strings)
    combined = list(texts) + detail_strings
    masked, values = redact_callback_strings(combined)
    if masked is combined:
        return texts, details, []
    new_texts = masked[: len(texts)]
    replacements = {
        old: new for old, new in zip(detail_strings, masked[len(texts) :]) if old != new
    }
    new_details = _rebuild(details, replacements) if replacements else details
    return new_texts, new_details, values
