"""Radient harness attribution headers (stdlib-only, cached version lookup).

``agent-server`` reads ``X-Radient-Harness``, ``X-Radient-Client-Version`` and
``User-Agent`` to attribute inference, System 1 decisions, tool calls, model
listings and OAuth token traffic to Local Operator rather than another
OpenAI-compatible harness or an unlabelled HTTP client.

Like :mod:`local_operator.clients.radient_correlation`, this module must stay
importable on the System 1 decision path without dragging ``requests``,
``pydantic`` or ``httpx`` onto a hot cold-import path — hence stdlib imports only.

Scope and safety:
- Callers attach :func:`radient_client_headers` ONLY to Radient-bound requests
  (provider ``radient``/``radient-key``, request host ``api.radienthq.com``, or
  the Radient vendor/OAuth legs). ``is_radient_url`` matches the exact parsed
  hostname so ``X-Radient-Harness`` never leaks to OpenRouter, TypeSafe native,
  Anthropic, OpenAI, or lookalike/userinfo hosts.
- Version values are sanitized to ``^[A-Za-z0-9._+-]{1,32}$``, so CR/LF or
  non-ASCII header injection is impossible even if package metadata is corrupt.
- Older ``agent-server`` versions ignore unknown optional headers, so sending
  them never fails a request.
"""

import re
from functools import lru_cache
from importlib.metadata import version
from typing import Callable
from urllib.parse import urlsplit

RADIENT_HARNESS = "local-operator"
RADIENT_HARNESS_HEADER = "X-Radient-Harness"
RADIENT_CLIENT_VERSION_HEADER = "X-Radient-Client-Version"

#: Grammar ``agent-server`` validates ``X-Radient-Client-Version`` against.
_CLIENT_VERSION_RE = re.compile(r"[A-Za-z0-9._+-]{1,32}\Z")
_DISALLOWED_VERSION_CHARS_RE = re.compile(r"[^A-Za-z0-9._+-]+")

#: Fallback when distribution metadata is absent (e.g. a bare source tree) or
#: unusable; itself grammatical so the header contract still holds.
_FALLBACK_VERSION = "unknown"

_RADIENT_API_HOST = "api.radienthq.com"

__all__ = [
    "RADIENT_CLIENT_VERSION_HEADER",
    "RADIENT_HARNESS",
    "RADIENT_HARNESS_HEADER",
    "is_radient_url",
    "radient_client_headers",
]


@lru_cache(maxsize=4)
def _version_for_resolver(resolver: Callable[[str], str]) -> str:
    """Resolve and sanitize the lop version once per process/resolver.

    Keyed on the resolver identity so tests monkeypatching ``version`` get their
    patched answer while production reads ``importlib.metadata.version`` (which
    parses ``METADATA`` via ``email.parser`` on every call) at most once.

    Sanitization replaces runs of disallowed characters with ``-`` and truncates
    to 32 characters; the result is always inside ``_CLIENT_VERSION_RE``.
    """
    try:
        raw = str(resolver("local-operator") or "").strip()
    except Exception:
        # PackageNotFoundError (source checkout without dist-info) or malformed
        # METADATA: attribution is optional telemetry and must never raise.
        return _FALLBACK_VERSION
    cleaned = _DISALLOWED_VERSION_CHARS_RE.sub("-", raw)[:32]
    if not _CLIENT_VERSION_RE.match(cleaned):
        return _FALLBACK_VERSION
    return cleaned


def radient_client_headers() -> dict[str, str]:
    """Return a fresh dict of Local Operator's canonical Radient headers.

    Returns a new dict per call so callers can merge or mutate it freely without
    affecting later requests. Only ``User-Agent``, ``X-Radient-Harness`` and
    ``X-Radient-Client-Version`` are set — never ``Authorization`` or
    ``Content-Type``.
    """
    client_version = _version_for_resolver(version)
    return {
        RADIENT_HARNESS_HEADER: RADIENT_HARNESS,
        RADIENT_CLIENT_VERSION_HEADER: client_version,
        "User-Agent": f"{RADIENT_HARNESS}/{client_version}",
    }


def is_radient_url(url: str | None) -> bool:
    """Whether ``url`` is an ``http``/``https`` URL whose host is ``api.radienthq.com``.

    Matches the parsed hostname exactly (never a substring): lookalikes such as
    ``api.radienthq.com.evil.example``, ``evilapi.radienthq.com``, userinfo tricks
    (``https://api.radienthq.com@evil.example``), schemeless strings, non-HTTP
    schemes and malformed ports all return ``False`` rather than raising.
    """
    if not isinstance(url, str) or not url:
        return False
    try:
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https"):
            return False
        hostname = parts.hostname
        # Touch `.port` to reject non-numeric or out-of-range ports here.
        parts.port
    except ValueError:
        return False
    if not hostname:
        return False
    return hostname.lower().rstrip(".") == _RADIENT_API_HOST
