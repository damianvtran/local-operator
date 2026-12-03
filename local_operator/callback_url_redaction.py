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
  ``code`` (>= :data:`_CODE_MIN_CHARS`) next to ``state``/``session_state``/
  ``iss``/``client_info`` or under a sign-in path segment. ``?code=US&state=CA``
  and ``?state=closed`` stay readable.

The masked values are then scrubbed, as exact strings (and their percent-
decoded spelling), from every other string of the SAME result — that is what
covers the title and fallback text that echo the URL. Exact-value scrubbing is
limited to values of :data:`_ECHO_MIN_CHARS` or more so a short ``state`` never
masks an ordinary word elsewhere.

This module is pure; the browser tool applies it at its one result funnel
(``execute_browser`` in ``tools/builtin.py``).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any
from urllib.parse import quote, unquote, unquote_plus

from local_operator.redaction_shapes import REDACTION_MARKER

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

#: A URL-ish token: a run without whitespace or the delimiters prose and JSON
#: wrap a URL in, containing ``?`` or ``#``. A scheme is NOT required — a
#: browser's fallback title for an untitled page is the URL without one.
_URL_TOKEN = re.compile(r"[^\s\"'<>`]*[?#][^\s\"'<>`]*")

#: One ``name=value`` pair inside a query or fragment. The value stops at the
#: pair separators and at delimiters a URL token can be wrapped in.
_PAIR = re.compile(r"([A-Za-z0-9_.\-]+)=([^&#;\s\"'<>`()\[\]{}]*)")

#: Trailing punctuation that ends a sentence rather than a value.
_TRAILING = ".,;:!?"


def _pairs(token: str) -> list[tuple[str, int, int]]:
    """``(lowercased name, value start, value end)`` for each query/fragment pair."""
    found: list[tuple[str, int, int]] = []
    start = min((i for i in (token.find("?"), token.find("#")) if i != -1), default=-1)
    if start == -1:
        return found
    for match in _PAIR.finditer(token, start):
        # A pair begins right after `?`, `#`, `&` or `;`; `=` inside a value
        # (base64 padding) is not a new pair.
        if match.start() == 0 or token[match.start() - 1] not in "?#&;":
            continue
        value_start, value_end = match.span(2)
        while value_end > value_start and token[value_end - 1] in _TRAILING:
            value_end -= 1
        found.append((match.group(1).lower(), value_start, value_end))
    return found


def _is_callback(token: str, pairs: list[tuple[str, int, int]]) -> bool:
    names = {name for name, _s, _e in pairs}
    if names & ALWAYS_SENSITIVE:
        return True
    code_lengths = [end - start for name, start, end in pairs if name == "code"]
    if not code_lengths or max(code_lengths) < _CODE_MIN_CHARS:
        return False
    if names & _CODE_COMPANIONS:
        return True
    head = re.split(r"[?#]", token, maxsplit=1)[0]
    return bool(_CALLBACK_PATH.search(_path_of(head)))


def _path_of(head: str) -> str:
    """The path of ``scheme://host/path`` (or ``host/path``), without the host."""
    without_scheme = head.split("://", 1)[-1]
    slash = without_scheme.find("/")
    return without_scheme[slash:] if slash != -1 else ""


def _sensitive_spans(token: str) -> list[tuple[int, int, str]]:
    pairs = _pairs(token)
    if not pairs:
        return []
    callback = _is_callback(token, pairs)
    spans: list[tuple[int, int, str]] = []
    for name, start, end in pairs:
        if name not in ALWAYS_SENSITIVE and not (callback and name in CALLBACK_SENSITIVE):
            continue
        value = token[start:end]
        if not value or value == REDACTION_MARKER:
            continue
        spans.append((start, end, value))
    return spans


def mask_callback_urls(text: str) -> tuple[str, list[str]]:
    """Mask callback values in every URL of ``text``; return it and the values.

    Text with no sensitive pair is returned as the SAME string object, so an
    ordinary page's result is untouched byte for byte.
    """
    if "=" not in text or ("?" not in text and "#" not in text):
        return text, []
    values: list[str] = []
    out: list[str] = []
    last = 0
    for token_match in _URL_TOKEN.finditer(text):
        spans = _sensitive_spans(token_match.group(0))
        base = token_match.start()
        for start, end, value in spans:
            out.append(text[last : base + start])
            out.append(REDACTION_MARKER)
            last = base + end
            values.append(value)
    if not values:
        return text, []
    out.append(text[last:])
    return "".join(out), values


def _echo_forms(values: Iterable[str]) -> list[str]:
    """Each value and the spellings a title or prose may show it in."""
    forms: set[str] = set()
    for value in values:
        decoded = unquote(value)
        for form in (value, decoded, unquote_plus(value), quote(decoded, safe="")):
            if len(form) >= _ECHO_MIN_CHARS and REDACTION_MARKER not in form:
                forms.add(form)
    # Longest first, so a value that contains another is replaced whole.
    return sorted(forms, key=len, reverse=True)


def _scrub_echoes(text: str, forms: list[str]) -> str:
    for form in forms:
        if form in text:
            text = text.replace(form, REDACTION_MARKER)
    return text


def redact_callback_strings(strings: list[str]) -> tuple[list[str], list[str]]:
    """Mask a result's strings as ONE unit; return them and the masked values.

    Two passes because the echo can come first: a title listed before the URL
    must still lose a value only the URL pass identifies.
    """
    masked: list[str] = []
    values: list[str] = []
    for text in strings:
        new, found = mask_callback_urls(text)
        masked.append(new)
        values.extend(found)
    if not values:
        return strings, []
    forms = _echo_forms(values)
    return [_scrub_echoes(text, forms) for text in masked], values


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
    new texts, the new details (the same object when nothing matched) and the
    masked values.
    """
    detail_strings: list[str] = []
    _collect(details, detail_strings)
    combined = list(texts) + detail_strings
    masked, values = redact_callback_strings(combined)
    if not values:
        return texts, details, []
    new_texts = masked[: len(texts)]
    replacements = {
        old: new for old, new in zip(detail_strings, masked[len(texts) :]) if old != new
    }
    new_details = _rebuild(details, replacements) if replacements else details
    return new_texts, new_details, values
