"""The ONE tolerant JSON parse every session-store reader shares.

A module of its own, and stdlib-only, because its callers sit on both sides of
``resume``'s imports: ``resume`` imports ``session.archived`` (and reaches
``session.temporary`` / ``session.placement`` from its scan), and those readers
need the same parse ``resume``'s own sidecar readers use. A leaf module is the
only home all of them can import at module scope without a cycle, and costs the
CLI's guarded startup path nothing (``json`` is already loaded there).
"""

from __future__ import annotations

import json
from typing import Any

#: Everything ``json.loads`` raises for a document that cannot be read as JSON.
#:
#: ``ValueError`` alone was the spelling every sidecar reader here used, and it
#: is incomplete: ``RecursionError`` is a ``RuntimeError``, and a crafted file
#: of deeply nested ``[`` (200,000 is plenty) overflows the decoder with it. One
#: such ``title.json`` or ``origin.json`` escaped every tolerant reader and took
#: the whole ``sessions`` listing down (it read as "no sessions to list"), the
#: relay's row listing down to zero rows, and ``list query=`` with it. Named
#: ONCE so a strict reader that must re-raise as its own typed refusal (and
#: keep the cause chained) catches exactly the tolerant readers' set.
JSON_UNREADABLE: tuple[type[Exception], ...] = (ValueError, RecursionError)


def load_json_tolerant(raw: str | bytes) -> Any | None:
    """``json.loads(raw)``, or ``None`` when ``raw`` is not readable JSON.

    The ONE parse every tolerant session-sidecar and transcript-line reader
    shares, so "unreadable" means the same thing everywhere a listing reads:
    a half-written file, a hand edit and a deeply nested document
    (:data:`JSON_UNREADABLE`) all cost the record they are in, never the
    listing that reads it.

    A literal ``null`` document also answers ``None``. That is deliberate and
    harmless: every caller rejects any non-object payload right after, so the
    two cases already lead to the same verdict.
    """
    try:
        return json.loads(raw)
    except JSON_UNREADABLE:
        return None
