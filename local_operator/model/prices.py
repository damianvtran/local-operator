"""Provider-neutral prices and limits: models.dev first, OpenRouter's public
listing second, cached like a listing.

WHY THIS EXISTS
---------------
No direct provider quotes money in its model listing: Anthropic's ``/v1/models``
carries ``id``, ``display_name``, ``created_at`` and limits, OpenAI's is bare
ids, Gemini's has token limits only. So for an id the shipped registry has not
been taught, the ONLY price source used to be the OpenRouter listing, looked up
under a per-provider namespace. That coupled every direct provider's cost
display to one aggregator's public document and its id spellings — and on the
day Anthropic published ``claude-fable-5-1`` the OpenRouter document on disk was
six hours old and predated the row, so a user signed in only to Anthropic ran
the whole day at ``$0.00``.

`models.dev <https://models.dev>`_ is a community-maintained, keyless JSON of
every provider's models with ``cost {input, output, cache_read, cache_write}``
in $/MTok and ``limit {context, output}``, provider-keyed, updated the day a
model ships (verified: ``anthropic.models["claude-fable-5-1"]`` carried
10/50/0.25/12.5 and a 1M/128k limit on its release date). It answers a weak
ETag and honours ``If-None-Match`` with a 0-byte 304, so keeping it fresh
hourly costs one header round trip per machine.

WHY TWO SOURCES
---------------
One community-maintained JSON is one point of failure: a day-0 gap (the row
not merged yet), a shape drift, or the host being down all land as "unpriced"
for every direct provider at once. OpenRouter's public ``/api/v1/models`` is an
INDEPENDENT keyless document that quotes prices for the same models under a
per-vendor namespace (``anthropic/claude-fable-5.1``), so it is the secondary
leg of a ranked chain (:func:`price_row`): models.dev answers first; OpenRouter
is consulted ONLY for an id models.dev has no PRICED row for; the shipped
registry is what the caller falls back to when both miss. OpenRouter never
overrides a price models.dev or the provider's own listing quoted, and it
stays the authority for ``openrouter/*`` ids, which never enter this chain.
Both documents sit under the same stale-while-revalidate, lease and ``want_id``
machinery, so neither adds a request to a path that already has an answer.

WHAT IS STORED
--------------
The source is 4.4 MB and 200+ providers. What lands on disk is a PROJECTION:
only the providers this tree maps (:data:`_PRICE_CATALOGUE_KEYS`) and only the
fields a :class:`DiscoveredModel` can carry — measured at ~200 KB on 2026-09-28,
a quarter of the OpenRouter listing, so the JSON parse the resolution memo
exists to avoid stays in the tens of milliseconds. The ETag rides in the document so
the next fetch can be conditional. The document goes through
:func:`local_operator.model.catalogue.read_listing` under the key
``models-dev.listing`` — same directory, same lease, same stale-while-revalidate
state machine as every provider listing.

WHAT IS NOT TAKEN
-----------------
``supports_images`` is left ``None``: it carries a three-valued contract in
which a stated ``false`` is the PROVIDER's denial, and a second-hand catalogue
has no standing to issue one. ``supports_audio_input`` is the one capability
this catalogue DOES answer (the OQ-2 resolution): models.dev states
``modalities.input`` on essentially every row (8,274 of 8,274 measured
2026-09-28), and for a direct provider whose own listing carries no modality it
is the only machine source. The three-valued contract is
preserved — an absent or empty list is silence, a stated list answers by
membership — and it is carried on the row so a merger can treat silence as
"defer", never as a denial. ``supports_prompt_cache`` is inferred from a
quoted cache-read price, the same inference discovery makes for an
OpenAI-compatible listing and only ever widening.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import os
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from local_operator.model.catalogue import (
    DEFAULT_TTL_S,
    MISS_REFETCH_MIN_AGE_S,
    SOFT_TTL_S,
    _cache_path,
    _schedule_revalidate,
    invalidate,
    note_unavailable,
    peek_listing,
    read_listing,
)
from local_operator.model.discovery import (
    DEFAULT_TIMEOUT_S,
    DiscoveredModel,
    _bills_in_tokens,
    _effort_ladder,
    _positive_float,
    _positive_int,
)
from local_operator.model.ids import id_spellings, normalised_id

logger = logging.getLogger("local_operator.model.prices")

#: The public document. Keyless; see the module docstring for what it carries.
MODELS_DEV_URL = "https://models.dev/api.json"

#: Document name in the catalogue cache. Ends in ``.listing`` so the legacy
#: purge glob (``*.models.json``) can never match it.
PRICE_CATALOGUE_KEY = "models-dev.listing"

#: Stamped into the projection and required when it is read back, for the same
#: reason ``discovery.LISTING_CAPTURE_VERSIONS`` exists: a reader that starts
#: needing a field the writer did not record must be able to force one refetch
#: rather than serve zeros for a day. Version 1 is the five-field projection.
#:
#: Version 2 adds ``output_modalities``, which :func:`_row` needs to decide
#: whether a stated zero may be displayed as ``free`` (see
#: :func:`_bills_in_tokens`). A version-1 document carries no modality at all, so
#: the permissive default would let it keep claiming ``free`` for the very rows
#: this gate exists to silence — the lyria pair, which models.dev also quotes at
#: $0/0. The bump is what makes the fix take effect on an existing install
#: rather than a day later. It costs ONE unconditional refetch per install, on
#: whichever surface reads the document first: single-id resolution repairs it
#: in-call (:func:`_models_dev_providers`) and the picker's bulk read repairs it
#: off-loop (:func:`_repair_unusable_capture`). Both drop the document before
#: refetching, so the stale ETag cannot turn the repair into a 304 that rewrites
#: the same unusable capture.
#:
#: Version 3 adds ``input_modalities``, which :func:`_row` reads into
#: ``DiscoveredModel.supports_audio_input`` (the OQ-2 resolution): models.dev
#: states ``modalities.input`` on most rows (measured 2026-09-28: 756 rows carry
#: ``audio`` across the whole catalogue, 69 of them inside this projection's
#: mapped providers), and for a direct provider whose own listing has no
#: modality field it is the only machine source short of the hand-transcribed
#: registry rows. A version-2 document carries no input modality at all, so
#: every row would read as silent and the capability would stay invisible on an
#: existing install for up to a day — the same one-refetch repair as version 2,
#: on whichever surface reads the document first (single-id resolution repairs
#: in-call, the picker's bulk read repairs off-loop).
#: Version 4 adds the ``google-vertex`` provider key to the projection AND
#: reads nested ``cost.context_over_200k`` long-context tier pricing into
#: ``DiscoveredModel.long_context_*``. Existing installs cached a version-3
#: projection that omitted ``google-vertex`` entirely, so without bumping the
#: capture stamp Vertex AI models would miss their models.dev prices and >200k
#: tier rates until the 24h TTL expired. Same one-time refetch repair as v2/v3.
#:
#: Version 5 adds ``effort_levels``: the values of every ``reasoning_options``
#: entry of ``type: "effort"``, which :func:`_row` reads into
#: ``DiscoveredModel.reasoning_efforts`` and :func:`catalogue_effort_ladder`
#: serves to the providers in :data:`CATALOGUE_EFFORT_PROVIDERS`. It is what
#: lets a Gemini model released after this build show its real thinking ladder
#: (measured 2026-11-19: ``gemini-4-neon`` low/medium/high/xhigh,
#: ``gemini-3.8-flash`` low/medium/high, both matching live Vertex probes). A
#: version-4 document carries no ladder, so without the bump the dial would fall
#: back to the offline table for up to a day. Same one-time refetch repair.
PRICE_CATALOGUE_CAPTURE = 5

#: The LOCAL providers whose effort ladder may come from models.dev.
#:
#: Deliberately narrow, although the projection itself is provider-neutral. A
#: ladder is only worth advertising where (a) the provider's own listing states
#: none, so the catalogue answers a real silence, and (b) the client for that
#: provider maps the level onto its wire — otherwise the dial offers a rung that
#: never reaches the request. Both hold for Google: AI Studio and Vertex list no
#: thinking metadata (Vertex's publisher-model GET returns only
#: name/versionId/launchStage), and ``GoogleClient`` sends the level as
#: ``thinkingConfig.thinkingLevel``. Other direct providers either state their
#: own ladder or are covered by hand-transcribed ``model.effort`` rows whose
#: wire key was verified; widening this set is a per-provider decision.
CATALOGUE_EFFORT_PROVIDERS: frozenset[str] = frozenset({"google", "google-vertex"})

#: A local (canonical) provider id, mapped to the models.dev provider keys that
#: describe the same models — FIRST MATCH WINS, per model id. The local id is the
#: canonical one after ``credential_provider_id``, so the login flavours
#: (``xai-oauth``, ``openai-device``, ...) need no entry.
#:
#: ``_lookup`` returns the first key's entry for an id OUTRIGHT; it never
#: merges a second key's fields into it. The second keys are subscription/plan
#: catalogues models.dev lists apart from the pay-per-token one (Kimi's coding
#: plan lists ``k3``, which ``moonshotai`` does not; Z.AI's coding plan
#: likewise), reached only for an id the first key lacks entirely.
#: ``alibaba-token-plan`` is a plan of ``alibaba``'s models with its own key
#: first, so an id it lists answers with the plan's numbers alone — which
#: models.dev quotes as 0/0 on purpose, because the plan bills credits rather
#: than USD per token. Those zeros are the intended answer ("cost unknown", per
#: ``_fill_from_row``), NOT a hole for the pay-per-token key to fill: quoting
#: ``alibaba``'s USD rate for a credit plan would print a cost the user is not
#: paying. The pay-per-token key is there for a model the plan does not list.
#:
#: ``radient`` is deliberately absent: models.dev does not list it, and its own
#: listing quotes prices, so leg 1 of resolution already covers it.
_PRICE_CATALOGUE_KEYS: dict[str, tuple[str, ...]] = {
    "anthropic": ("anthropic",),
    "openai": ("openai",),
    "google": ("google",),
    "google-vertex": ("google-vertex", "google"),
    "xai": ("xai",),
    "deepseek": ("deepseek",),
    "together": ("togetherai",),
    "mistral": ("mistral",),
    "kimi": ("moonshotai", "kimi-for-coding"),
    "zai": ("zai", "zai-coding-plan"),
    "alibaba": ("alibaba",),
    "alibaba-token-plan": ("alibaba-token-plan", "alibaba"),
    "openrouter": ("openrouter",),
    # Muse Code's models live under models.dev's ``meta`` key, spelled with
    # the same bare ids the provider serves (``muse-spark-1.3``). Without
    # this entry the chain never looked, so a Muse id the shipped registry
    # had not been taught (Spark 1.1, a future point release) resolved 0/0
    # even though models.dev quotes the Spark table. Wonder 1.0 is the
    # known hole in that key (models.dev lists it with NO ``cost``), so it
    # falls through to the OpenRouter leg and then the registry — which is
    # why the registry rows carry Meta's published prices outright.
    "meta-muse": ("meta",),
    # The pay-as-you-go Meta Model API reads the SAME models.dev key (same
    # bare ids, Meta's Standard-mode per-token table), but it is NOT in
    # ``_PLAN_BILLED_KEYS``: a PAYG call is billed per token, so a stated zero
    # there would be a real quoted zero. The shipped ``meta`` registry rows are
    # fully priced, so this leg only prices an id discovery surfaced first
    # (a new point release). Contributor ids are never offered on ``meta``.
    "meta": ("meta",),
}

#: The models.dev keys whose ``0/0`` means "billed in plan credits", NOT "free".
#:
#: These catalogues describe subscription plans: the vendor genuinely does not
#: quote a USD-per-token rate, so models.dev records zeros as a way of saying
#: "not priced in dollars". A row from one of them therefore STATES a zero and
#: still has an unknowable cost — the one shape where the stated-zero signal
#: must not become the word ``free`` on screen, because the user IS paying, just
#: not per token. The distinction is per KEY rather than per row because it is a
#: property of the billing arrangement the catalogue describes: every id under
#: ``alibaba-token-plan`` is credit-billed and every id under ``zai`` is not,
#: whatever their individual costs happen to be.
#:
#: Contrast ``zai``/``moonshotai``/``google``, which are pay-per-token
#: catalogues: a zero there is a quoted zero (``zai/glm-4.7-flash`` is $0 on
#: Z.AI's own pricing page) and is exactly what ``free`` is for.
_PLAN_BILLED_KEYS: frozenset[str] = frozenset(
    {"alibaba-token-plan", "kimi-for-coding", "zai-coding-plan", "meta-muse"}
)

#: Every models.dev key the projection keeps, derived from the map above so the
#: two cannot disagree about what is on disk.
_PROJECTED_PROVIDERS: frozenset[str] = frozenset(
    key for keys in _PRICE_CATALOGUE_KEYS.values() for key in keys
)

#: A direct provider's id, mapped to the namespace OpenRouter publishes the same
#: models under — the SECONDARY leg of :func:`price_row`. Only a provider whose
#: OWN listing quotes no prices needs an entry, which is every direct provider in
#: this tree. The aggregators are deliberately absent: their own listing IS the
#: priced one, and ``openrouter/*`` ids already carry their namespace.
#:
#: Spelled out rather than derived because three of the namespaces are renames
#: (``x-ai``, ``qwen``, ``moonshotai``), verified against
#: ``GET https://openrouter.ai/api/v1/models`` on 2026-09-02; a derived guess
#: would silently price a model from whatever else happened to match.
#:
#: ``alibaba-token-plan`` has NO entry on purpose. models.dev quotes its models
#: as 0/0 because the plan bills credits rather than USD per token, and that zero
#: is the intended answer ("cost unknown"). Falling through to ``qwen/`` here
#: would print the pay-per-token USD rate for a plan the user is not paying it
#: on — precisely the number this chain must never invent.
OPENROUTER_NAMESPACE: dict[str, str] = {
    "anthropic": "anthropic",
    "openai": "openai",
    "google": "google",
    "google-vertex": "google",
    "deepseek": "deepseek",
    "mistral": "mistralai",
    "xai": "x-ai",
    "alibaba": "qwen",
    "kimi": "moonshotai",
    "zai": "z-ai",
    # OpenRouter publishes Meta's models under ``meta/`` (``meta/muse-spark-1.3``;
    # note Wonder is ``meta/muse-wonder`` there, without the ``-1.0`` the
    # first-party id carries, so that one spelling is the registry's job).
    "meta-muse": "meta",
    # Same namespace for the PAYG route; the per-token rates are the same
    # Standard-mode table (verified against GET /api/v1/models, 2026-12-09:
    # ``meta/muse-spark-1.3`` at $1.25/$4.25). Note ``meta/muse-ember`` and
    # ``meta/muse-wonder`` are un-versioned there, so 1.x ids miss this leg
    # and the shipped rows answer.
    "meta": "meta",
}

#: The OpenRouter document's name in the catalogue cache, for the keyless read
#: the secondary leg performs. Same key ``discovery._cache_key`` derives for the
#: provider's own listing (no credential, so no scope suffix): the picker's
#: OpenRouter rows and this leg share ONE document on disk.
OPENROUTER_CATALOGUE_KEY = "openrouter.listing"

#: Relative gap past which two sources pricing the same id are logged as
#: disagreeing. Diagnostic only — nothing acts on it — so a loose bound that
#: ignores rounding (models.dev quotes $10, OpenRouter 1e-5/token) is the point.
PRICE_DISAGREEMENT_RATIO = 0.05


def _output_modalities(modalities: Any) -> list[str]:
    """models.dev's ``modalities.output`` as a list of strings, else ``[]``.

    Normalised on the way IN so the on-disk document carries the same shape
    :func:`_bills_in_tokens` reads off an OpenRouter ``architecture`` mapping,
    and the two sources answer the free question through one predicate. An empty
    list is the "said nothing" case that predicate treats as text.
    """
    if not isinstance(modalities, Mapping):
        return []
    output = modalities.get("output")
    if not isinstance(output, (list, tuple)):
        return []
    return [item for item in output if isinstance(item, str)]


def _input_modalities(modalities: Any) -> list[str]:
    """models.dev's ``modalities.input`` as a list of strings, else ``[]``.

    Normalised on the way IN for the same reason as ``output`` above: the
    on-disk document must carry one shape regardless of what upstream sent,
    and ``[]`` is this projection's "said nothing" (mirroring ``output``),
    which :func:`_row` turns back into the field's third state, ``None``.
    """
    if not isinstance(modalities, Mapping):
        return []
    inputs = modalities.get("input")
    if not isinstance(inputs, (list, tuple)):
        return []
    return [item for item in inputs if isinstance(item, str)]


def _effort_levels(options: Any) -> list[str]:
    """The words of models.dev's ``type: "effort"`` reasoning options, else ``[]``.

    ``reasoning_options`` is a list of typed knobs (``effort`` with ``values``,
    ``budget_tokens`` with ``min``/``max``, a bare ``toggle``). Only ``effort``
    names tiers; a budget is a different wire parameter that no client here
    maps a word onto, so it must not become a ladder. Kept raw (unranked) on
    disk; :func:`_row` applies ``discovery._effort_ladder``'s ingest rules so
    there is ONE parser of effort words.
    """
    if not isinstance(options, (list, tuple)):
        return []
    levels: list[str] = []
    for option in options:
        if not isinstance(option, Mapping) or option.get("type") != "effort":
            continue
        values = option.get("values")
        if isinstance(values, (list, tuple)):
            levels.extend(value for value in values if isinstance(value, str))
    return levels


def project(body: Mapping[str, Any], etag: str | None) -> dict[str, Any]:
    """The on-disk document for a models.dev body: mapped providers, seven fields.

    Pure, so a test can hand it a captured body. Anything that is not the
    expected shape is skipped rather than raised — a key rename upstream must
    land as "no prices" (holes stay holes), never as a failed resolution.
    """
    providers: dict[str, dict[str, Any]] = {}
    for provider_key in _PROJECTED_PROVIDERS:
        provider = body.get(provider_key)
        if not isinstance(provider, Mapping):
            continue
        models = provider.get("models")
        if not isinstance(models, Mapping):
            continue
        projected: dict[str, Any] = {}
        for model_id, model in models.items():
            if not isinstance(model_id, str) or not isinstance(model, Mapping):
                continue
            cost = model.get("cost")
            limit = model.get("limit")
            projected[model_id] = {
                "name": model.get("name") if isinstance(model.get("name"), str) else "",
                "cost": dict(cost) if isinstance(cost, Mapping) else {},
                "limit": dict(limit) if isinstance(limit, Mapping) else {},
                "attachment": (
                    model.get("attachment") if isinstance(model.get("attachment"), bool) else None
                ),
                "release_date": (
                    model.get("release_date") if isinstance(model.get("release_date"), str) else ""
                ),
                # models.dev nests the same fact OpenRouter puts under
                # ``architecture``: ``modalities.output``. Carried so ``_row``
                # can refuse to call a per-artifact-billed model free — it
                # quotes the lyria pair at $0/0 exactly as OpenRouter does, so
                # without this the second source would reintroduce the claim the
                # first one now refuses to make.
                "output_modalities": _output_modalities(model.get("modalities")),
                # The INPUT half, normalised the same way. Carried so ``_row``
                # can answer the audio-input question (OQ-2): models.dev is a
                # standing second source for it, and for a provider whose own
                # listing carries no modality it is the only machine source.
                "input_modalities": _input_modalities(model.get("modalities")),
                # The named thinking tiers, for the providers whose listing
                # states none (see :data:`CATALOGUE_EFFORT_PROVIDERS`).
                "effort_levels": _effort_levels(model.get("reasoning_options")),
            }
        providers[provider_key] = projected
    return {"capture": PRICE_CATALOGUE_CAPTURE, "etag": etag, "providers": providers}


def _fetch(timeout: float, cache_dir: Path | None) -> dict[str, Any]:
    """The ``read_listing`` thunk: conditional GET, projected on the way in.

    A 304 hands the previous document back unchanged so ``_write_cache`` re-stamps
    its ``fetched_at`` — "validated just now" — without re-parsing 4.4 MB. Any
    other non-200, or a body that is not an object, raises so ``read_listing``
    applies its stale-beats-absent rule instead of overwriting a good document.

    ``httpx`` is imported here rather than at module level for the same reason
    ``configure`` imports discovery lazily: this module is reached from the
    resolution path, and a CLI invocation that resolves a fully described model
    never needs an HTTP client.
    """
    import httpx

    previous = peek_listing(PRICE_CATALOGUE_KEY, cache_dir=cache_dir).payload
    headers: dict[str, str] = {}
    etag = previous.get("etag") if previous is not None else None
    if isinstance(etag, str) and etag:
        headers["If-None-Match"] = etag
    from local_operator.model.deadline import check, current, remaining

    check()
    if current() is None:
        response = httpx.get(
            MODELS_DEV_URL, headers=headers, timeout=timeout, follow_redirects=True
        )
    else:
        # Foreground switch discovery and its price fallback share ONE absolute
        # budget; a slow provider must not earn a new price-fetch worker lease.
        from local_operator.model.deadline_http import ListingDeadlineTransport

        ceiling = remaining(timeout)
        with httpx.Client(
            transport=ListingDeadlineTransport(time.monotonic() + ceiling),
            timeout=ceiling,
            follow_redirects=True,
        ) as client:
            response = client.get(MODELS_DEV_URL, headers=headers)
    if response.status_code == 304 and previous is not None:
        logger.debug("models.dev catalogue unchanged (304, etag %s)", etag)
        return dict(previous)
    if response.status_code != 200:
        raise RuntimeError(f"models.dev answered {response.status_code}")
    body = response.json()
    if not isinstance(body, Mapping):
        raise RuntimeError("models.dev body is not an object")
    document = project(body, response.headers.get("etag"))
    logger.debug(
        "models.dev catalogue fetched: %d providers projected, etag %s",
        len(document["providers"]),
        document["etag"],
    )
    return document


def _usable(payload: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    """The ``providers`` map of a document this reader can use, else ``None``.

    A capture mismatch is treated as no document, same as discovery's reader:
    the shape may parse perfectly while a field this version needs is missing.
    """
    if payload is None:
        return None
    if _positive_int(payload.get("capture")) != PRICE_CATALOGUE_CAPTURE:
        return None
    providers = payload.get("providers")
    return providers if isinstance(providers, Mapping) else None


def _stated_price(value: object) -> float | None:
    """``value`` as a price models.dev actually STATED, or ``None``.

    Deliberately not :func:`_positive_float`, which collapses "stated zero",
    "absent" and "malformed" into the same ``0.0`` — this module's whole
    ranking turns on keeping the first apart from the other two. A bool is an
    int subclass and a ``True`` price is nonsense; a negative or non-finite
    number is not a price any vendor can charge, so both read as UNSTATED and
    the chain keeps looking rather than recording a zero the vendor never said.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number) or number < 0:
        return None
    return number


def _row(model_id: str, entry: Mapping[str, Any], key: str = "") -> DiscoveredModel:
    """One projected entry as the struct every other resolution leg speaks.

    ``key`` is the models.dev catalogue the entry was found under, and it decides
    what a stated zero MEANS: a plan catalogue (:data:`_PLAN_BILLED_KEYS`) quotes
    zeros because it bills credits rather than dollars, so its rows stop the
    chain exactly as before but are never marked ``free`` for display.

    Two facts live in a ``cost`` mapping and the chain needs them apart:

    * **models.dev STATED a price** — both ``input`` and ``output`` are real
      numbers. That alone is what stops the chain (see :func:`_priced`): a
      quoted price is an answer whatever its value.
    * **the stated price is ZERO** — both of those numbers are exactly ``0``.
      Only then is the row marked with :data:`_STATED_ZERO`, because only then
      does the struct lose the fact: a ``DiscoveredModel`` spells "free" and
      "unknown" the same way (``0.0``), so a symmetric zero would otherwise
      read as "nobody said anything" and fall through to the secondary.

    An ASYMMETRIC row (``input: 0, output: 15``) is stated but not zero, so it
    keeps its numbers and stops the chain on the ordinary positive-leg test —
    marking it would flatten a real $15 output price to free. Anything else —
    a missing or empty ``cost``, or one without numeric ``input`` and
    ``output`` — stays ``0.0`` and therefore "unanswered".
    """
    cost = entry.get("cost")
    cost = cost if isinstance(cost, Mapping) else {}
    limit = entry.get("limit")
    limit = limit if isinstance(limit, Mapping) else {}
    cache_read = _positive_float(cost.get("cache_read"))
    over_200k = cost.get("context_over_200k")
    lc_input = 0.0
    lc_output = 0.0
    lc_cache_read = 0.0
    lc_cache_write = 0.0
    lc_threshold = 0
    if isinstance(over_200k, Mapping):
        lc_input = _positive_float(over_200k.get("input"))
        lc_output = _positive_float(over_200k.get("output"))
        lc_cache_read = _positive_float(over_200k.get("cache_read"))
        lc_cache_write = _positive_float(over_200k.get("cache_write"))
        if lc_input > 0 or lc_output > 0:
            lc_threshold = 200_000
    name = entry.get("name")
    stated_input = _stated_price(cost.get("input"))
    stated_output = _stated_price(cost.get("output"))
    stated_zero = stated_input == 0.0 and stated_output == 0.0
    input_price = _positive_float(cost.get("input"))
    output_price = _positive_float(cost.get("output"))
    input_modalities = entry.get("input_modalities")
    if not isinstance(input_modalities, (list, tuple)):
        input_modalities = []
    # ``None`` when the list is absent or empty (silence); otherwise membership
    # answers in BOTH directions — see the constructor comment below.
    supports_audio = (
        any(isinstance(item, str) and item.strip().lower() == "audio" for item in input_modalities)
        if input_modalities
        else None
    )
    return DiscoveredModel(
        id=model_id,
        name=name if isinstance(name, str) else "",
        context_window=_positive_int(limit.get("context")),
        max_tokens=_positive_int(limit.get("output")),
        input_price=_STATED_ZERO if stated_zero else input_price,
        output_price=_STATED_ZERO if stated_zero else output_price,
        # Nearly the same fact as the marker, in the field that OUTLIVES this
        # module. ``_STATED_ZERO`` is an in-flight marker the chain strips on
        # the way out (:func:`_unmark`) and answers "does this row stop the
        # chain"; ``free`` is the durable statement a display reads and answers
        # "may this row say the word". They differ on exactly the plan
        # catalogues, whose zeros are an answer to the first question and not to
        # the second — a credit-billed model's real cost is unknowable, and
        # printing ``free`` for it would be a lie the user could act on.
        # The third way a stated zero fails to mean "free", beside a plan
        # catalogue: a model whose product is not tokens. models.dev quotes the
        # lyria pair at $0/0 per token while OpenRouter bills them per song and
        # per clip, so without this gate the secondary leg would restate the
        # claim the primary now withholds. One predicate, shared with the wire
        # parser (see :func:`_bills_in_tokens`).
        free=(
            stated_zero
            and key not in _PLAN_BILLED_KEYS
            and _bills_in_tokens({"output_modalities": entry.get("output_modalities")})
        ),
        cache_read_price=cache_read,
        cache_write_price=_positive_float(cost.get("cache_write")),
        long_context_threshold=lc_threshold,
        long_context_input_price=lc_input,
        long_context_output_price=lc_output,
        long_context_cache_read_price=lc_cache_read,
        long_context_cache_write_price=lc_cache_write,
        # Never from here: a second-hand catalogue cannot issue the provider's
        # denial that a stated ``False`` means. See the module docstring.
        supports_images=None,
        # Unlike ``supports_images``, models.dev IS read for audio input
        # (OQ-2): it states ``modalities.input`` on most rows, and for a
        # provider whose own listing carries no modality this is the only
        # machine source. Three-state discipline preserved: an absent or empty
        # list is silence, and a stated list answers by membership in both
        # directions — a wrong second-hand denial costs only the model-audio
        # rung, which the STT chain still covers.
        supports_audio_input=supports_audio,
        supports_prompt_cache=cache_read > 0,
        # Through discovery's one ingest rule (ascending, deduped, unknown words
        # dropped, an all-unknown or empty list read as silence -> ``None``), so
        # a catalogue ladder and a listing ladder can never disagree in shape.
        reasoning_efforts=_effort_ladder(entry.get("effort_levels")),
    )


def _lookup(providers: Mapping[str, Any], provider: str, model_id: str) -> DiscoveredModel | None:
    """``model_id`` under the first mapped key that lists it, or ``None``.

    Three spellings per key, most literal first: the id as given, the normalised
    id (``models/`` prefix stripped, case folded, matched against normalised keys)
    and the dotted/dashed rewrites in :func:`id_spellings`. For ``openrouter``
    the id already carries its ``vendor/`` namespace, which is how models.dev
    keys that provider too, so no namespace mapping is needed.

    The MATCHED key is handed to :func:`_row`, not just the entry: whether a
    stated zero may be displayed as ``free`` depends on which catalogue answered
    (see :data:`_PLAN_BILLED_KEYS`), and this is the only place that knows.
    """
    for key in _PRICE_CATALOGUE_KEYS.get(provider, ()):
        models = providers.get(key)
        if not isinstance(models, Mapping):
            continue
        for spelling in id_spellings(model_id):
            entry = models.get(spelling)
            if isinstance(entry, Mapping):
                return _row(spelling, entry, key)
        wanted = normalised_id(model_id)
        for candidate, entry in models.items():
            if isinstance(candidate, str) and isinstance(entry, Mapping):
                if normalised_id(candidate) == wanted:
                    return _row(candidate, entry, key)
    return None


#: The in-flight marker for "models.dev priced this id and the price is zero".
#: A listing row's PRICE FIELDS conflate "free" with "unknown" (0.0 either way),
#: so a stated zero cannot survive the trip through them; the marker lets the
#: chain tell the two apart internally and is stripped by :func:`_unmark` before
#: a row leaves this module. Module-private: no caller ever sees a negative
#: price.
#:
#: Purely in-flight, and NOT how the fact reaches a display —
#: :attr:`DiscoveredModel.free` is, set beside this marker in :func:`_row` and
#: never stripped. The two answer different questions (see the comment there),
#: which is why both exist rather than one doing double duty.
#:
#: NOT the same ``-1.0`` as ``providers.controller._price``'s UNKNOWN sentinel,
#: which the picker renders blank. The two spell opposite facts — "the vendor
#: stated zero" here, "nobody knows" there — and they never meet, because
#: :func:`_unmark` strips this one before any row reaches that function. Widen
#: either one's reach and they collide silently, so keep them apart.
_STATED_ZERO = -1.0


def _stated_zero(row: DiscoveredModel | None) -> bool:
    """Whether ``row`` carries the marker — i.e. models.dev said 0/0 on purpose.

    Both legs, because :func:`_row` only marks a row whose stated ``input`` and
    ``output`` are BOTH zero; a half-marked row cannot be constructed.
    """
    return row is not None and row.input_price == _STATED_ZERO and row.output_price == _STATED_ZERO


def _unmark(row: DiscoveredModel | None) -> DiscoveredModel | None:
    """The chain's exit: a stated-zero marker back to the ``0.0`` the struct speaks.

    ``price_row`` and ``price_catalogue_row`` both return through this so the
    marker cannot leak to a caller. ``0.0`` is the same zero the registry uses.

    ``free`` is deliberately NOT stripped with it: ``dataclasses.replace``
    carries it through, and it is what tells the display apart the two things
    this ``0.0`` could mean. ``providers.controller._price`` still maps a bare
    ``0.0`` to its own ``-1.0`` unknown marker for any provider that wants an
    API key — blank beats printing a third party's rate for the vendor's own
    endpoint — but it now consults ``free`` first, so a vendor-quoted zero
    reaches the picker as the word instead of an empty cell.
    """
    if _stated_zero(row):
        assert row is not None  # for the type checker; ``_stated_zero`` implies it
        return dataclasses.replace(row, input_price=0.0, output_price=0.0)
    return row


def _priced(row: DiscoveredModel | None) -> bool:
    """Whether a row answers the MONEY question — i.e. models.dev STATED a price.

    The chain exits on "stated", not on "non-zero" and not on "zero": a quoted
    price is an answer whatever its value, and the OpenRouter secondary — which
    prices the same weights hosted by a THIRD party — must never overwrite one.
    The two shapes a stated price takes are tested separately here because the
    struct records them differently:

    * a positive leg (``2.5/15``, and also the asymmetric ``0/15``) survives
      into the struct as itself, so the ordinary positive-leg test finds it;
    * a symmetric zero (``zai/glm-4.7-flash``, ``kimi-for-coding/k3``: free, or
      billed in plan credits) cannot, so :func:`_row` marks it and
      :func:`_stated_zero` reads the marker back.

    Those two are exhaustive over stated prices: :func:`_stated_price` refuses
    negatives and non-finite values, so a stated row always has a positive leg
    or is marked. Only an ABSENT price — no entry, or no ``cost`` mapping
    (``google/gemma-4-31b-it``) — leaves the money question open.

    An OpenRouter row passes through :func:`openrouter_lookup` unchanged and
    carries no marker, so for it this is the plain positive-leg test: a
    zero-priced OpenRouter route is not trusted to price the vendor's own API.
    """
    return row is not None and (row.input_price > 0 or row.output_price > 0 or _stated_zero(row))


def openrouter_lookup(
    rows: Iterable[DiscoveredModel], provider: str, model_id: str
) -> DiscoveredModel | None:
    """``provider/model_id`` in OpenRouter's rows, under the vendor namespace.

    Priced rows only: an unpriced OpenRouter row is a routing stub that can answer
    neither question a price lookup asks, and matching one would shadow a
    better-spelled sibling further down the candidate list. Spellings come from
    :func:`id_spellings` (``claude-fable-5-1`` → ``claude-fable-5.1``), the same
    map the models.dev lookup trusts, and the date-suffixed forms are tried
    before the stripped ones for the reason that function documents.

    Returns ``None`` for a provider with no namespace — the aggregators, whose
    ``openrouter/*`` ids are their own listing's business, and plan providers
    whose USD rate must not be borrowed (see :data:`OPENROUTER_NAMESPACE`).
    """
    namespace = OPENROUTER_NAMESPACE.get(provider)
    if namespace is None:
        return None
    wanted = {f"{namespace}/{spelling}" for spelling in id_spellings(model_id)}
    for row in rows:
        if row.id in wanted and _priced(row):
            return row
    return None


def _disagree(primary: DiscoveredModel, secondary: DiscoveredModel) -> bool:
    for mine, theirs in (
        (primary.input_price, secondary.input_price),
        (
            primary.output_price,
            secondary.output_price,
        ),
    ):
        if (
            mine > 0
            and theirs > 0
            and abs(mine - theirs) / max(mine, theirs) > (PRICE_DISAGREEMENT_RATIO)
        ):
            return True
    return False


def price_row(
    provider: str,
    model_id: str,
    *,
    models_dev: Mapping[str, Any] | None,
    openrouter: Iterable[DiscoveredModel] | None,
) -> DiscoveredModel | None:
    """THE ranked price chain over two pre-read documents, or ``None``.

    Pure: it reads nothing and fetches nothing, which is what lets the resolver
    (one id, budgeted, may fetch) and the picker's row builder (hundreds of
    ids, one read per document, never fetches) share it without drifting.

    1. models.dev (``models_dev``: the projection's ``providers`` map) — first
       refusal. A row here is the answer outright, INCLUDING one that states
       ``0/0``: the vendor quoted zero (or bills by plan credits) and the
       secondary's third-party hosting rate must not replace it. The zero
       arrives marked (:data:`_STATED_ZERO`) and is stripped on the way out,
       so callers see the same ``0.0`` they always have.
    2. OpenRouter (``openrouter``: the public listing's rows) — ONLY when
       models.dev has no row answering the money question: a day-0 gap, a
       cost-less stub, a shape drift, or the host being down. It fills the
       money; limits models.dev already gave (from a cost-less stub, say) are
       kept because the primary's limits are native while OpenRouter
       advertises the widest window across its routes.
    3. ``None`` — the caller keeps whatever the shipped registry says.

    When both price an id and disagree by more than
    :data:`PRICE_DISAGREEMENT_RATIO`, the fact is logged at debug and nothing
    else happens: the primary still wins. The log is how a drifting source gets
    noticed without either source being allowed to "correct" the other.
    """
    primary = _lookup(models_dev, provider, model_id) if models_dev is not None else None
    secondary = openrouter_lookup(openrouter, provider, model_id) if openrouter else None
    if _priced(primary):
        assert primary is not None  # for the type checker; ``_priced`` implies it
        if secondary is not None and _disagree(primary, secondary):
            logger.debug(
                "price sources disagree for %s/%s: models.dev %s/%s vs openrouter %s/%s",
                provider,
                model_id,
                primary.input_price,
                primary.output_price,
                secondary.input_price,
                secondary.output_price,
            )
        return _unmark(primary)
    if secondary is None:
        return _unmark(primary)
    if primary is None:
        return secondary
    # A models.dev stub with limits but no cost, and an OpenRouter price: take the
    # money from the secondary and keep the primary's native limits where it has
    # them. Every field is "first source that has it", never a blend.
    # ``free`` rides with the MONEY, so it comes from the secondary along with
    # the prices and is never taken from the primary: the primary reaching here
    # is by definition one that answered no money question at all (an empty
    # ``cost``), so it has nothing to say about whether the model is free.
    return dataclasses.replace(
        secondary,
        name=primary.name or secondary.name,
        context_window=primary.context_window or secondary.context_window,
        max_tokens=primary.max_tokens or secondary.max_tokens,
    )


def price_catalogue_row(
    provider: str,
    model_id: str,
    *,
    timeout: float = DEFAULT_TIMEOUT_S,
    ttl_s: float = DEFAULT_TTL_S,
    cache_dir: Path | None = None,
) -> DiscoveredModel | None:
    """Prices and limits for ``provider/model_id`` through the ranked chain.

    Never raises. ``timeout`` bounds the requests this may make and is the
    caller's remaining resolution budget (see ``configure._remaining_budget``),
    shared across both legs: a cold machine with no models.dev document pays
    one 4.4 MB download inside it, and the OpenRouter leg gets what is left.

    The ``want_id`` rule from discovery applies to both documents: an id absent
    from a document at least ``MISS_REFETCH_MIN_AGE_S`` old is refetched once,
    synchronously — for models.dev that is usually a 0-byte 304 unless the row
    really did just land, which is the case this exists for.

    The OpenRouter document is read ONLY when models.dev has no row answering
    the money question — and a stated ``0/0`` ANSWERS it, so a vendor-free or
    plan-billed model never touches the secondary either. A resolution
    models.dev answers costs no second parse, no second request, nothing on
    the paint path in the common case.
    """
    if provider not in _PRICE_CATALOGUE_KEYS:
        return None
    started = time.monotonic()
    try:
        models_dev = _models_dev_providers(provider, model_id, timeout, ttl_s, cache_dir)
    except Exception as exc:  # noqa: BLE001 — a price is never worth a failed start
        logger.debug("models.dev catalogue unavailable for %s/%s: %s", provider, model_id, exc)
        # Reported, not just logged: the row this leg returns is then missing
        # prices and limits for a FAULT, and ``configure``'s day memo must not
        # keep it (PR #2992 review round 2; see ``catalogue.collect_unavailable``).
        note_unavailable("models.dev catalogue")
        models_dev = None
    # The single "is the primary's answer complete" decision lives HERE so the
    # document read and the read-OpenRouter skip share one rule. The final
    # assembly — primary wins, secondary fills, limits merge — is all in
    # ``price_row``; this function only decides which documents it sees.
    primary = _lookup(models_dev, provider, model_id) if models_dev is not None else None
    if _priced(primary):
        return price_row(provider, model_id, models_dev=models_dev, openrouter=None)
    openrouter: list[DiscoveredModel] | None = None
    namespace = OPENROUTER_NAMESPACE.get(provider)
    if namespace is not None:
        try:
            openrouter = openrouter_rows(
                want_id=f"{namespace}/{model_id}",
                # What the primary left of the caller's budget, floored above
                # zero for the reason ``configure._remaining_budget`` gives.
                timeout=max(0.01, timeout - (time.monotonic() - started)),
                ttl_s=ttl_s,
                cache_dir=cache_dir,
            )
        except Exception as exc:  # noqa: BLE001 — same rule as the primary
            logger.debug("openrouter catalogue unavailable for %s/%s: %s", provider, model_id, exc)
            note_unavailable("openrouter catalogue")
    return price_row(provider, model_id, models_dev=models_dev, openrouter=openrouter)


def openrouter_rows(
    *,
    want_id: str | None = None,
    timeout: float = DEFAULT_TIMEOUT_S,
    ttl_s: float = DEFAULT_TTL_S,
    cache_dir: Path | None = None,
) -> list[DiscoveredModel]:
    """OpenRouter's public rows via discovery, credential-free.

    Goes through ``available_models`` rather than reading the document directly
    so the SAME stale-while-revalidate, lease and capture-version rules govern
    it as when the picker lists the ``openrouter`` provider — one document, one
    state machine. ``want_id`` is the NAMESPACED spelling (``anthropic/…``) so
    the miss-refetch rule fires for the row we are about to look up; the
    spelling map is applied by ``discovery._lists_id`` on the other side.
    Imported lazily: discovery pulls in httpx and this module is on the
    resolution path of CLI invocations that never need a listing.
    """
    from local_operator.model.discovery import available_models

    rows, _status = available_models(
        "openrouter",
        api_key=None,
        timeout=timeout,
        ttl_s=ttl_s,
        cache_dir=cache_dir,
        want_id=want_id,
    )
    return rows


#: ``(document identity, providers map)`` of the last USABLE projection
#: :func:`models_dev_providers` parsed. Keyed on the file's identity (see
#: :func:`models_dev_document_identity`) rather than on a clock, so a document
#: that is rewritten -- the off-loop capture repair, a refetch, a 304 restamp --
#: is re-read on the very next call, while a paint path that calls this every
#: frame (``cached_available_models`` -> ``with_catalogue_efforts``) stops
#: re-parsing ~140 KB of JSON per call. Only a usable document is remembered:
#: an absent, unreadable or wrong-capture one is never cached, which is what
#: lets the first read after the repair lands see the live ladder.
_providers_memo: tuple[tuple[str, int, int, int], Mapping[str, Any]] | None = None


def models_dev_document_identity(
    cache_dir: Path | None = None,
) -> tuple[str, int, int, int] | None:
    """``(path, mtime_ns, size, inode)`` of the models.dev document, or ``None``.

    A ``stat`` only -- cheap enough for a paint path. Callers key memos on it so
    a memo can never outlive the document it was derived from. ``None`` when the
    document is absent or the cache directory is unreadable.
    """
    try:
        path = _cache_path(PRICE_CATALOGUE_KEY, cache_dir)
        st = os.stat(path)
        return (str(path), st.st_mtime_ns, st.st_size, st.st_ino)
    except OSError:
        return None


def models_dev_providers(
    *, ttl_s: float = DEFAULT_TTL_S, cache_dir: Path | None = None
) -> Mapping[str, Any] | None:
    """The projection's ``providers`` map from DISK ONLY, or ``None``.

    For a caller that is about to price many ids at once (the picker's row
    builder) and must not put a fetch on its path: it reads what is there,
    whatever its age, and NEVER fetches synchronously. A document from a capture
    this reader cannot use reads as absent, and is dropped so the next read
    finds a repairable state — see :func:`_repair_unusable_capture`.
    """
    global _providers_memo
    try:
        identity = models_dev_document_identity(cache_dir)
        memo = _providers_memo
        if identity is not None and memo is not None and memo[0] == identity:
            return memo[1]
        payload = peek_listing(PRICE_CATALOGUE_KEY, cache_dir=cache_dir).payload
        providers = _usable(payload)
        if providers is None and payload is not None:
            _repair_unusable_capture(cache_dir)
        if providers is not None and identity is not None:
            _providers_memo = (identity, providers)
        return providers
    except Exception as exc:  # noqa: BLE001 — a price is never worth a failed paint
        logger.debug("models.dev catalogue unreadable: %s", exc)
        note_unavailable("models.dev catalogue")
        return None


def models_dev_listed_ids(*, cache_dir: Path | None = None) -> Mapping[str, frozenset[str]]:
    """Public model IDs in the disk-only models.dev projection, without repair or fetch.

    Guard uses this read-only view to accept public models that shipped after a
    release without turning telemetry into a free-text channel: only IDs present
    in the public catalogue can pass, and an absent or unusable cache answers an
    empty map rather than scheduling work from the upload path.
    """
    try:
        providers = _usable(peek_listing(PRICE_CATALOGUE_KEY, cache_dir=cache_dir).payload)
    except Exception:  # noqa: BLE001 — optional public catalogue; absence fails closed
        return {}
    if providers is None:
        return {}
    listed: dict[str, frozenset[str]] = {}
    for key, rows in providers.items():
        if not isinstance(key, str) or not isinstance(rows, Mapping):
            continue
        ids = frozenset(model for model in rows if isinstance(model, str) and model)
        if ids:
            listed[key] = ids
    return listed


def models_dev_catalogue_ids(
    provider: str,
    *,
    listed: Mapping[str, frozenset[str]] | None = None,
) -> frozenset[str]:
    """Public models.dev ids mapped to one local provider hosting."""
    keys = _PRICE_CATALOGUE_KEYS.get(provider, ())
    if not keys:
        return frozenset()
    table = listed if listed is not None else models_dev_listed_ids()
    return frozenset().union(*(table.get(key, frozenset()) for key in keys))


def catalogue_effort_ladder(
    provider: str,
    model_id: str,
    *,
    models_dev: Mapping[str, Any] | None = None,
    cache_dir: Path | None = None,
) -> tuple[str, ...] | None:
    """models.dev's thinking ladder for ``provider/model_id``, or ``None``.

    ``None`` means "the catalogue says nothing usable" — the provider is not in
    :data:`CATALOGUE_EFFORT_PROVIDERS`, the document is absent, the id is not
    listed, or its options are a budget rather than named tiers — and the
    caller then falls back to ``model.effort``'s table. DISK ONLY (it never
    fetches) and never raises, because ``build_model_spec`` reaches it from a
    TUI repaint; the picker and the resolver keep the document fresh.
    ``models_dev`` lets a caller that already read the projection skip the read.
    """
    if provider not in CATALOGUE_EFFORT_PROVIDERS:
        return None
    try:
        providers = (
            models_dev if models_dev is not None else models_dev_providers(cache_dir=cache_dir)
        )
        if providers is None:
            return None
        row = _lookup(providers, provider, model_id)
        return row.reasoning_efforts if row is not None else None
    except Exception as exc:  # noqa: BLE001 — a display dial is never worth a failed paint
        logger.debug("models.dev effort ladder unreadable for %s/%s: %s", provider, model_id, exc)
        return None


def with_catalogue_efforts(
    provider: str, rows: list[DiscoveredModel], *, cache_dir: Path | None = None
) -> list[DiscoveredModel]:
    """``rows`` with each SILENT effort ladder filled from models.dev.

    The catalogue twin of ``discovery._borrow_relayed_efforts``, with the same
    rules: only a row whose own listing stated no ladder
    (``reasoning_efforts is None``) is touched, only the ladder is borrowed
    (``reasoning_default_effort`` stays unset, so nothing is seeded on the
    wire), and it is applied at read time, never written back into the
    provider's cached listing. One disk read for the whole list.
    """
    if provider not in CATALOGUE_EFFORT_PROVIDERS or not any(
        row.reasoning_efforts is None for row in rows
    ):
        return rows
    providers = models_dev_providers(cache_dir=cache_dir)
    if providers is None:
        return rows
    result: list[DiscoveredModel] = []
    for row in rows:
        ladder = (
            catalogue_effort_ladder(provider, row.id, models_dev=providers)
            if row.reasoning_efforts is None
            else None
        )
        result.append(dataclasses.replace(row, reasoning_efforts=ladder) if ladder else row)
    return result


def _repair_unusable_capture(cache_dir: Path | None) -> None:
    """Drop a document this reader's capture rejects and refetch it OFF-loop.

    WHY: the picker reads through :func:`models_dev_providers`, which is
    peek-only, so before this a capture bump had no repair path on the surface
    it exists to fix. The drop-and-refetch lived only in
    :func:`_models_dev_providers`, reachable from single-id resolution — and
    that leg is itself gated behind ``configure._needs_enrichment``, so an
    operator whose default model the registry fully describes could open
    ``/model`` for days and keep seeing the rows the stale capture unprices
    (8 of them at the 1→2 bump: gpt-5.3-codex-spark and the grok-4.20 trio
    across two provider spellings). "The fix ships and changes nothing" is
    precisely what the capture stamp exists to prevent, so the picker surface
    needs the same recovery ``discovery._available_models`` performs.

    IT CANNOT STALL A PAINT. Both halves are non-blocking: ``invalidate`` is one
    ``unlink``, and ``_schedule_revalidate`` hands the 4.4 MB GET to a daemon
    thread and returns. The caller is unaffected either way — it already has its
    answer (``None``), which is what an unusable document meant before.

    ORDER IS LOAD-BEARING: the drop must precede the schedule. ``_fetch`` sends
    ``If-None-Match`` from the document on disk, so scheduling against the stale
    one invites a 304, which hands the SAME capture-1 payload back to be
    rewritten — repaired never, re-attempted forever. Dropping first takes the
    ETag with it and makes the refetch unconditional, so the document that lands
    is stamped with the current capture.

    IT CANNOT LOOP. A successful refetch is usable, so this branch is not
    re-entered. A failed one leaves no document, and an absent document is the
    ordinary cold miss the single-id path already owns — this branch needs a
    payload to fire. Between those, ``_schedule_revalidate``'s own in-flight set
    and ``REVALIDATE_BACKOFF_S`` bound an offline machine to one thread per five
    minutes however often the picker repaints.
    """
    invalidate(PRICE_CATALOGUE_KEY, cache_dir=cache_dir)
    _schedule_revalidate(
        PRICE_CATALOGUE_KEY, lambda: _fetch(DEFAULT_TIMEOUT_S, cache_dir), cache_dir
    )


def refresh_models_dev_providers(
    missing: Iterable[tuple[str, str]] = (),
    *,
    timeout: float = DEFAULT_TIMEOUT_S,
    ttl_s: float = DEFAULT_TTL_S,
    cache_dir: Path | None = None,
) -> tuple[Mapping[str, Any] | None, bool]:
    """Read and refresh the models.dev projection through the SWR state machine.

    Intended for live catalogue paths (``ProviderController.live_catalogue``,
    ``GET /v1/models``) after provider listings land: when any newly discovered
    ``(provider, model_id)`` in ``missing`` is absent from a cached projection
    older than :data:`MISS_REFETCH_MIN_AGE_S`, triggers a conditional
    ``If-None-Match`` refetch (0-byte 304 when unchanged, updated projection
    when a release just landed). Never raises; returns ``(providers, fetched)``.
    """
    global _providers_memo
    missing_pairs = tuple(
        (prov, mid) for prov, mid in missing if prov in _PRICE_CATALOGUE_KEYS and mid
    )

    def fetch() -> dict[str, Any]:
        return _fetch(timeout, cache_dir)

    def revalidate() -> dict[str, Any]:
        return _fetch(DEFAULT_TIMEOUT_S, cache_dir)

    def lacks_any(document: Mapping[str, Any], age_s: float) -> bool:
        if not missing_pairs or age_s < MISS_REFETCH_MIN_AGE_S:
            return False
        known = _usable(document)
        return known is not None and any(
            _lookup(known, prov, mid) is None for prov, mid in missing_pairs
        )

    try:
        listing = read_listing(
            PRICE_CATALOGUE_KEY,
            fetch,
            soft_ttl_s=min(SOFT_TTL_S, ttl_s),
            ttl_s=ttl_s,
            cache_dir=cache_dir,
            refetch_if=lacks_any,
            revalidate=revalidate,
        )
        providers = _usable(listing.payload)
        if providers is None and listing.payload is not None:
            # Older capture or unrecognised shape: drop so stale ETag cannot turn
            # the repair into a 304, then refetch unconditionally in this call.
            invalidate(PRICE_CATALOGUE_KEY, cache_dir=cache_dir)
            listing = read_listing(
                PRICE_CATALOGUE_KEY, fetch, soft_ttl_s=0, ttl_s=0, cache_dir=cache_dir
            )
            providers = _usable(listing.payload)
        if providers is None:
            if listing.payload is not None:
                note_unavailable("models.dev catalogue")
            if listing.failed:
                _schedule_revalidate(
                    PRICE_CATALOGUE_KEY, lambda: _fetch(DEFAULT_TIMEOUT_S, cache_dir), cache_dir
                )
            return None, False
        if listing.fetched:
            _providers_memo = None
        return providers, bool(listing.fetched)
    except Exception as exc:  # noqa: BLE001 — live refresh must never fail catalogue reads
        logger.debug("models.dev catalogue refresh failed: %s", exc)
        note_unavailable("models.dev catalogue")
        return None, False


def _models_dev_providers(
    provider: str, model_id: str, timeout: float, ttl_s: float, cache_dir: Path | None
) -> Mapping[str, Any] | None:
    """The projection's ``providers`` map, read through the SWR state machine
    with the ``want_id`` miss rule armed for ``provider/model_id``."""

    def fetch() -> dict[str, Any]:
        # On the calling path: the leg's budget (3 s at most, less when the
        # provider's own listing spent some of the shared deadline).
        return _fetch(timeout, cache_dir)

    def revalidate() -> dict[str, Any]:
        # Off the calling path, where the leg budget is the wrong ceiling: a 4.4 MB
        # download that needs more than 3 s would fail every background attempt
        # and leave the document to the 24 h sync path. Same full ceiling the
        # cold-miss retry below already uses.
        return _fetch(DEFAULT_TIMEOUT_S, cache_dir)

    def lacks_model(document: Mapping[str, Any], age_s: float) -> bool:
        # The `want_id` rule: a usable document old enough to predate the id
        # is refetched once — usually a 0-byte 304 unless the row really did
        # just land, which is the case this exists for. An unusable document
        # is handled by the invalidate-and-re-enter below, not here.
        if age_s < MISS_REFETCH_MIN_AGE_S:
            return False
        known = _usable(document)
        return known is not None and _lookup(known, provider, model_id) is None

    listing = read_listing(
        PRICE_CATALOGUE_KEY,
        fetch,
        soft_ttl_s=min(SOFT_TTL_S, ttl_s),
        ttl_s=ttl_s,
        cache_dir=cache_dir,
        refetch_if=lacks_model,
        revalidate=revalidate,
    )
    providers = _usable(listing.payload)
    if providers is None and listing.payload is not None:
        # A document from an older capture, or one whose shape this reader does
        # not recognise: drop it and refetch IN THIS CALL, the same recovery
        # discovery performs, so the fix is not invisible for a day.
        invalidate(PRICE_CATALOGUE_KEY, cache_dir=cache_dir)
        listing = read_listing(
            PRICE_CATALOGUE_KEY, fetch, soft_ttl_s=0, ttl_s=0, cache_dir=cache_dir
        )
        providers = _usable(listing.payload)
    if providers is None:
        if listing.payload is not None:
            # A document arrived but even the refetch could not be read in this
            # capture: no answer, for a fault rather than for an absent row. (A
            # failed fetch with no document is already reported by read_listing.)
            note_unavailable("models.dev catalogue")
        if listing.failed:
            # COLD MISS THAT FAILED. The first resolution on a machine with no
            # document pays a 4.4 MB download inside a 3 s leg budget, and on a
            # slow link that times out — evidence the budget was too small, not
            # that the network is down. The one case where a failed sync fetch
            # is followed by a background retry, with the full default timeout,
            # so the NEXT resolution finds the document instead of the session
            # running unpriced all day. Backoff-bounded like every other
            # revalidation; a genuinely offline machine gets one thread per
            # five minutes, not one per repaint.
            _schedule_revalidate(
                PRICE_CATALOGUE_KEY, lambda: _fetch(DEFAULT_TIMEOUT_S, cache_dir), cache_dir
            )
        return None
    return providers
