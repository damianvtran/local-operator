"""Shared inline session-mention contract (`[Label](session://<session_id>)`).

WHY THIS EXISTS
===============

Agents cite other ``lop`` sessions inline in prose using Markdown link syntax
``[Session Name](session://<session_id>)``. Every surface that renders Markdown
(the TUI, the mobile relay web UI, and any future desktop/export path) must
agree on the exact same session-id grammar so a malformed or hostile target
(``session://../other``, ``session://id?q=1``, ``session://id\\n``) can never
escape as an OSC-8 terminal hyperlink or an unexpected route navigation.

THE CONTRACT
============

* Valid href: ``^session://([A-Za-z0-9][A-Za-z0-9_-]{0,63})$`` (case-insensitive
  scheme, ASCII id, 1–64 chars starting with an alphanumeric).
* Python's ``$`` matches before a trailing ``\\n``; ``\\Z`` closes that gap so
  ``.match()`` and ``.fullmatch()`` both refuse control characters.
* :func:`is_session_scheme` recognises any ``session:`` href (valid or
  malformed) so renderers can strip the link cleanly instead of leaking raw
  ``session:`` URIs to a terminal or external link handler.
"""

from __future__ import annotations

import re

__all__ = [
    "SESSION_HREF_RE",
    "SESSION_ID_RE",
    "is_session_scheme",
    "parse_session_href",
]

#: Valid durable session id: 1-64 ASCII alphanumerics/hyphen/underscore,
#: starting with an alphanumeric. Rejects path separators, dots, query/fragment
#: markers, percent-encoding, whitespace and control chars (including trailing ``\n``).
SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z", re.ASCII)

#: Valid ``session://<session_id>`` href (case-insensitive scheme, strict ASCII id).
SESSION_HREF_RE = re.compile(
    r"^session://([A-Za-z0-9][A-Za-z0-9_-]{0,63})\Z",
    re.IGNORECASE | re.ASCII,
)

#: Any ``session:`` scheme prefix (valid or malformed), used to strip unsafe or
#: malformed ``session:`` links so they never leak as OSC-8 links.
_SESSION_SCHEME_RE = re.compile(r"^\s*session:", re.IGNORECASE | re.ASCII)


def parse_session_href(href: str) -> str | None:
    """Return ``session_id`` for a valid ``session://<id>`` href, else ``None``."""
    if not isinstance(href, str):
        return None
    match = SESSION_HREF_RE.fullmatch(href)
    return match.group(1) if match is not None else None


def is_session_scheme(href: str) -> bool:
    """True when ``href`` uses the ``session:`` scheme (whether valid or malformed)."""
    if not isinstance(href, str):
        return False
    return _SESSION_SCHEME_RE.match(href) is not None
