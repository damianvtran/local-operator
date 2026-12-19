"""Model-id spelling rules shared by every lookup that matches ids across sources.

WHY A MODULE OF ITS OWN
-----------------------
Three modules compare ids that different parties spelled: ``configure`` matches
what the user typed against a listing, ``discovery`` decides whether a requested
id is missing from a cached document (the ``want_id`` refetch trigger), and
``prices`` looks a provider's id up in a third-party price catalogue. They
cannot share the helpers through any one of themselves: ``configure`` is on the
CLI import path and must not import ``discovery`` (httpx) at module level, and
``discovery`` must not import ``configure`` back. Pure string functions with no
imports are the only thing all three can depend on without a cycle.

Nothing here touches the network, a file, or the registry.
"""

from __future__ import annotations

import re

#: A trailing Anthropic-style release stamp: `claude-opus-4-5-20251101`.
_DATE_SUFFIX_RE = re.compile(r"-\d{8}$")

#: A version separated by a dash between two digits: the `4-5` of `claude-opus-4-5`.
#: Anchored on digits BOTH sides so `qwen2.5-coder-1.5b` and `gpt-4o-mini` are left
#: alone — only a dash that is standing in for a decimal point is rewritten.
_DOTTED_VERSION_RE = re.compile(r"(?<=\d)-(?=\d)")

# Recognize published GPT-6.2 Responses families and later minors in those
# families, including snapshots. A lookalike, fine-tune, or future major is
# not evidence the endpoint implements the same instruction placement.
_OPENAI_DEVELOPER_INSTRUCTIONS_RE = re.compile(
    r"gpt-6\.(?:[2-9]|[1-9][0-9]+)-(?:astra|sol)(?:-\d{4}-\d{2}-\d{2})?$"
)


#: Recognizes versioned Gemini ids on the cleaned final path segment:
#: ``gemini-4-neon`` -> ``(4, 0)``, ``gemini-2.5-pro`` -> ``(2, 5)``,
#: ``gemini-10-ultra`` -> ``(10, 0)``. Anchored and bounded by ``-`` or end so
#: ``gemma-3-27b``, ``xgemini-4`` and ``gemini-exp-1206`` do not match.
_GEMINI_VERSION_RE = re.compile(r"^gemini-(\d+)(?:\.(\d+))?(?:-|$)")

#: Unversioned Gemini 4-series elemental model ids (released without ``-4-`` in
#: the slug, e.g. ``gemini-helium`` / ``gemini-helium-20261218``). Checked only
#: on the cleaned final path segment so ``gemini-exp-1206``, ``gemma-*``, and
#: ``xgemini-4`` stay unaffected while Gemini 4+ wire rules (implicit cache
#: telemetry, thoughtSignature replay, 1h cache TTL, sampling omission) apply.
_GEMINI_UNVERSIONED_4_RE = re.compile(r"^gemini-helium(?:-|$)")

#: Recognizes any Gemini family id on the cleaned final path segment, including
#: unversioned experimental ids (``gemini-exp-1206``) while excluding sibling
#: families (``gemma-3-27b``), substrings (``xgemini-4``, ``my-gemini-proxy``),
#: and opaque auto-routers (``openrouter/auto``, ``radient/auto``).
_GEMINI_FAMILY_RE = re.compile(r"^gemini(?:$|[-.])")


def _strip_gemini_segment(model_id: str) -> str:
    """Return the bare, lowercased model segment without route/variant/version tags.

    Strips vendor/resource prefixes (``google/``, ``models/``,
    ``publishers/google/models/``), router variant suffixes (``:nitro``,
    ``:free``, ``:floor``, ``:thinking``), and Vertex version pins (``@001``,
    ``@default``) so every Gemini check agrees on the exact weights family
    regardless of which hosting or aggregator spells the id.
    """
    segment = model_id.rsplit("/", 1)[-1].strip().casefold()
    segment = segment.split(":", 1)[0]
    segment = segment.split("@", 1)[0].strip()
    return segment


def gemini_model_version(model_id: str) -> tuple[int, int] | None:
    """Return ``(major, minor)`` for a versioned Gemini model id, else ``None``.

    Minor defaults to ``0`` when absent (``gemini-4-neon`` -> ``(4, 0)``).
    Unversioned Gemini 4-series elemental models (``gemini-helium``) map to
    ``(4, 0)``. Unversioned experimental ids (``gemini-exp-1206``), non-Gemini
    families (``gemma-3-27b``), and opaque routers (``openrouter/auto``) return
    ``None``.
    """
    segment = _strip_gemini_segment(model_id)
    match = _GEMINI_VERSION_RE.match(segment)
    if match is not None:
        major = int(match.group(1))
        minor = int(match.group(2)) if match.group(2) is not None else 0
        return (major, minor)
    if _GEMINI_UNVERSIONED_4_RE.match(segment) is not None:
        return (4, 0)
    return None


def is_gemini_model(model_id: str) -> bool:
    """Whether ``model_id`` identifies a Gemini model across any hosting/router."""
    return _GEMINI_FAMILY_RE.match(_strip_gemini_segment(model_id)) is not None


def is_gemini_2_5_or_later(model_id: str) -> bool:
    """Whether ``model_id`` is a versioned Gemini 2.5 or later model."""
    ver = gemini_model_version(model_id)
    return ver is not None and ver >= (2, 5)


def is_gemini_3_or_later(model_id: str) -> bool:
    """Whether ``model_id`` is a versioned Gemini 3.0 or later model."""
    ver = gemini_model_version(model_id)
    return ver is not None and ver >= (3, 0)


def is_gemini_4_or_later(model_id: str) -> bool:
    """Whether ``model_id`` is a versioned Gemini 4.0 or later model."""
    ver = gemini_model_version(model_id)
    return ver is not None and ver >= (4, 0)


def openai_developer_instructions_model(model_id: str) -> bool:
    """Model half of the Responses developer-instruction capability check."""
    return _OPENAI_DEVELOPER_INSTRUCTIONS_RE.fullmatch(model_id.lower()) is not None


def normalised_id(model_id: str) -> str:
    """A model id in the one spelling both sides of a match can agree on.

    Discovery NORMALISES ids on ingest — ``_row_from_gemini_entry`` strips
    Google's ``models/`` resource prefix so the rest of the system sees a bare id
    — while the user types whatever the provider's own documentation shows, which
    for Gemini is ``models/gemini-2.5-pro``. An exact-match-only lookup therefore
    missed the spelling Google itself publishes and handed that session the 128k
    unknown default. Case is folded for the same reason: an id is a wire
    identifier, not prose, and no provider ships two models differing only in case.
    """
    trimmed = model_id.strip()
    prefix = "models/"
    if trimmed.startswith(prefix):
        trimmed = trimmed[len(prefix) :]
    return trimmed.casefold()


def id_spellings(model_id: str) -> list[str]:
    """``model_id`` as a second-hand catalogue might spell it, most literal first.

    Providers and catalogues disagree about punctuation for the SAME model, and
    the disagreement is systematic rather than per-model: Anthropic ships
    `claude-opus-4-5-20251101` while OpenRouter lists `anthropic/claude-opus-4.5`
    and models.dev keys `openai/gpt-5.4` where the user may type `gpt-5-4`.
    Trying only the literal id would leave every dated Claude snapshot unpriced,
    which is precisely the population a price lookup exists for.

    Both rewrites are conservative — a date stamp is eight digits at the end, and a
    dash becomes a dot only between two digits — and every candidate must still be
    found in the catalogue before it is believed. A miss costs one dict lookup.

    Order is most-literal-first, and the DOTTED-WITH-DATE form comes before either
    date-stripped one on purpose: catalogues publish dated snapshots under their
    own dated ids alongside the undated alias (`anthropic/claude-3.5-sonnet-20240620`
    as well as `anthropic/claude-3.5-sonnet`), so stripping the date first would
    answer a question about one snapshot with the alias's price. Harmless while
    snapshots of a family share a rate, wrong the day one does not.
    """
    stripped = _DATE_SUFFIX_RE.sub("", model_id)
    candidates = [model_id]
    for candidate in (
        _DOTTED_VERSION_RE.sub(".", model_id),
        stripped,
        _DOTTED_VERSION_RE.sub(".", stripped),
    ):
        if candidate and candidate not in candidates:
            candidates.append(candidate)
    return candidates
