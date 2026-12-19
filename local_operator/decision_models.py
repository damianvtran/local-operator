"""Canonical ids for the JEV decision-model family.

WHY THIS MODULE EXISTS
======================

One billable decision model reaches a client under several spellings:

* ``jev-1.16`` — the canonical id, and the id agent-server prices the call
  from: it is what the decision response's top-level ``cost.model`` states and
  what ``GET /v1/prices`` publishes under ``rates.decision_models``;
* ``jev-1.16.0`` — the pinned TypeSafe vendor id, echoed in the response's
  top-level ``model`` (and sent on Radient until agent-server exposes a bare
  ``jev-1.16`` alias);
* ``typesafe/jev-1.16`` — the OpenRouter catalogue id;
* ``jev-1.16-YYYYMMDD`` and ``typesafe/jev-1.16-YYYYMMDD`` — dated vendor
  echoes of the SAME generation.

Those are four wire spellings of one model, not four models. A ledger that
keys spend by the raw spelling grows a second row for the same money (and a
failed attempt under another spelling reads as an unexplained unknown), which
is exactly the defect this module removes: every row carries the canonical id
and every surface groups by it.

THE ALIAS LIST MIRRORS THE SERVER, IT IS NOT A GUESS
====================================================

The aliases mirror the rate ids agent-server publishes in ``GET /v1/prices``
(``rates.decision_models``); the canonical id is the ``cost.model`` the server
says it priced the amount from. A new server generation therefore requires a
NEW entry here — never a broader pattern. Historical generations (``jev-1.13``
and ``jev-1.14``) stay registered so past ledger rows keep canonicalizing to
their original generation. An unknown id is returned unchanged on purpose:
silently rewriting a future model into this generation's identity would put
its money on the wrong price row.

This module is a LEAF (imports the standard library only) so the accounting
layer, the session ledger and the TUI can all use it without a cycle.
"""

from __future__ import annotations

import re

#: The canonical id for the current System 1 decision-model generation (Jev 1.16).
#: Every ledger row for this generation carries this spelling.
CANONICAL_DECISIONS_MODEL = "jev-1.16"

#: The pinned vendor id TypeSafe echoes in a response's top-level ``model``
#: (also used on Radient ``/v1/decisions`` until bare ``jev-1.16`` is aliased).
PINNED_DECISIONS_MODEL = "jev-1.16.0"

#: The OpenRouter catalogue id for the same model.
OPENROUTER_DECISIONS_MODEL = "typesafe/jev-1.16"

#: Undated aliases of :data:`CANONICAL_DECISIONS_MODEL`. Dated echoes are
#: matched by :data:`_DATED_ECHO_RE` below, with the same family restriction.
DECISION_MODEL_ALIASES = frozenset(
    {
        CANONICAL_DECISIONS_MODEL,
        PINNED_DECISIONS_MODEL,
        OPENROUTER_DECISIONS_MODEL,
    }
)

#: ``jev-1.16-YYYYMMDD`` / ``typesafe/jev-1.16-YYYYMMDD``. The generation is
#: literal in the pattern: a new generation is a new entry, not a wider regex.
_DATED_ECHO_RE = re.compile(r"^(?:typesafe/)?jev-1\.16-\d{8}$")

#: Canonical id for the multimodal System 1 decision generation (Jev 1.16,
#: supporting image ``assets`` and ``box`` / ``choice`` / ``score`` / ``noul``).
CANONICAL_MULTIMODAL_DECISIONS_MODEL = "jev-1.16"

#: Pinned TypeSafe vendor id for the multimodal System 1 generation.
PINNED_MULTIMODAL_DECISIONS_MODEL = "jev-1.16.0"

#: Historical preview vendor alias for the Jev 1.14 multimodal generation.
PREVIEW_MULTIMODAL_DECISIONS_MODEL = "jev-preview"

#: OpenRouter catalogue id for the multimodal System 1 generation.
OPENROUTER_MULTIMODAL_DECISIONS_MODEL = "typesafe/jev-1.16"

#: Undated aliases of :data:`CANONICAL_MULTIMODAL_DECISIONS_MODEL`.
MULTIMODAL_DECISION_MODEL_ALIASES = frozenset(
    {
        CANONICAL_MULTIMODAL_DECISIONS_MODEL,
        PINNED_MULTIMODAL_DECISIONS_MODEL,
        OPENROUTER_MULTIMODAL_DECISIONS_MODEL,
    }
)

#: ``jev-1.16-YYYYMMDD`` / ``typesafe/jev-1.16-YYYYMMDD``.
_DATED_MULTIMODAL_ECHO_RE = re.compile(r"^(?:typesafe/)?jev-1\.16-\d{8}$")

#: Historical generation alias tables so existing ledger rows and vendor echoes
#: from prior Jev generations keep canonicalizing to their own generation id.
_HISTORICAL_GENERATIONS: tuple[tuple[str, frozenset[str], re.Pattern[str]], ...] = (
    (
        "jev-1.14",
        frozenset(
            {
                "jev-1.14",
                "jev-1.14.0",
                PREVIEW_MULTIMODAL_DECISIONS_MODEL,
                "typesafe/jev-1.14",
            }
        ),
        re.compile(r"^(?:typesafe/)?jev-1\.14-\d{8}$"),
    ),
    (
        "jev-1.13",
        frozenset({"jev-1.13", "jev-1.13.0", "typesafe/jev-1.13"}),
        re.compile(r"^(?:typesafe/)?jev-1\.13-\d{8}$"),
    ),
)


def canonical_model_id(model: str | None) -> str:
    """The canonical id for a known spelling; an unknown id is returned unchanged.

    ``None`` is normalised to the empty string: every caller records the result
    into a non-optional row field, where "no model recorded" is spelled ``""``
    and is different from a model this module does not recognise. An unknown id
    is returned as the ORIGINAL string (not the stripped spelling), because
    rewriting an id outside the family is exactly what this module exists to
    avoid.
    """
    if not model:
        return model or ""
    spelling = model.strip()
    if spelling in DECISION_MODEL_ALIASES or _DATED_ECHO_RE.fullmatch(spelling):
        return CANONICAL_DECISIONS_MODEL
    if spelling in MULTIMODAL_DECISION_MODEL_ALIASES or _DATED_MULTIMODAL_ECHO_RE.fullmatch(
        spelling
    ):
        return CANONICAL_MULTIMODAL_DECISIONS_MODEL
    for canonical, aliases, dated_re in _HISTORICAL_GENERATIONS:
        if spelling in aliases or dated_re.fullmatch(spelling):
            return canonical
    # Deliberately the ORIGINAL string, not ``spelling``: an unknown id that
    # arrived with incidental whitespace is still not ours to rewrite.
    return model


__all__ = [
    "CANONICAL_DECISIONS_MODEL",
    "CANONICAL_MULTIMODAL_DECISIONS_MODEL",
    "DECISION_MODEL_ALIASES",
    "MULTIMODAL_DECISION_MODEL_ALIASES",
    "OPENROUTER_DECISIONS_MODEL",
    "OPENROUTER_MULTIMODAL_DECISIONS_MODEL",
    "PINNED_DECISIONS_MODEL",
    "PINNED_MULTIMODAL_DECISIONS_MODEL",
    "PREVIEW_MULTIMODAL_DECISIONS_MODEL",
    "canonical_model_id",
]
