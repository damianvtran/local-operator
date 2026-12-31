"""Live per-provider model discovery, layered OVER the static registry.

``model/registry.py`` only knows the models that were current when it was last
edited, so a user who logs into Anthropic today cannot reach a model released
since: the picker never lists it and there is no way to learn its id in order to
type it. This module asks each provider for its own model list and folds the
answer into the registry.

Three properties are load-bearing, and each exists because the obvious version
of this feature broke in exactly that way:

- **List authority matches the endpoint.** ChatGPT's account-scoped Codex
  catalogue is the user's actual selectable set, so it replaces OpenAI's stale
  static ids when available. Generic compatibility endpoints are often partial
  entitlement snapshots, so those ids are UNIONed instead. In both cases fields
  fall back individually: a lean listing that returns only an id must not erase
  the registry's context window and stop compaction from firing, while a rich
  listing such as Anthropic's ``/v1/models`` supplies the real current limit.
- **Failure and emptiness are different answers.** A transport error yields
  ``None`` ("keep what we had") and a successful listing with no models yields
  ``[]`` ("this provider really has nothing"). Collapsing them turns a flaky
  network into a picker that claims the provider has no models at all.
- **Nothing here raises.** A provider that is down, misconfigured or unreachable
  is a status annotation in the UI, not a failed startup.
  :func:`available_models` degrades to the registry instead of propagating.

Results are cached on disk through
:func:`local_operator.model.catalogue.read_listing`, so the picker opens at
disk speed and a listing outage is invisible for as long as the cache holds.
An ageing document is served and refreshed in the background, and a requested
id missing from a document old enough to be wrong triggers one synchronous
refetch (``want_id``) — together, a model released today is offered today.
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
import math
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal

import httpx

from local_operator.clients.radient_attribution import (
    is_radient_url,
    radient_client_headers,
)
from local_operator.model.catalogue import (
    DEFAULT_TTL_S,
    MISS_REFETCH_MIN_AGE_S,
    SOFT_TTL_S,
    Listing,
    ListingStatSig,
    _cached_sig_for_payload,
    collect_unavailable,
    default_cache_dir,
    invalidate,
    invalidate_documents,
    peek_listing,
    read_listing,
)
from local_operator.model.effort import EFFORT_ORDER
from local_operator.model.ids import id_spellings, normalised_id
from local_operator.model.registry import ModelInfo, static_models
from local_operator.providers.registry import (
    AGGREGATOR_PROVIDERS,
    PROVIDER_REGISTRY,
    ProviderDefinition,
    WireFormat,
    credential_provider_id,
    get_provider_definition,
)
from local_operator.stat_cache import clone_json

logger = logging.getLogger("local_operator.model.discovery")

#: Ceiling on ONE listing, pagination included. A model picker and session start
#: both call this synchronously while the user waits, so an unreachable -- or
#: merely slow -- host must fail in seconds rather than hang on the default socket
#: timeout. ``_fetch_gemini`` spends it as a deadline across its pages rather than
#: per request, because 25 pages x this value is not "seconds".
DEFAULT_TIMEOUT_S = 10.0
#: ChatGPT OAuth tokens are subscription credentials, not OpenAI API keys:
#: ``api.openai.com/v1/models`` rejects them. The account-scoped Codex endpoint
#: is the catalogue used by OpenAI's own client and reports the currently
#: available slugs plus their display metadata and context windows.
OPENAI_CHATGPT_MODELS_URL = "https://chatgpt.com/backend-api/codex/models"
#: The endpoint requires a compatibility version and rejects a versionless
#: request. This describes the catalogue schema parsed below, not this package's
#: release number; using local-operator's current 0.x version would incorrectly
#: hide models whose minimum Codex client version is numerically newer.
OPENAI_MODELS_CLIENT_VERSION = "1.0.0"
OPENAI_OAUTH_PROVIDERS = frozenset({"openai", "openai-device"})
#: Visibility values this catalogue uses for rows that are internal helpers
#: rather than models an operator may select. A DENYLIST rather than the
#: inverse test: this listing may prune the registry, so an unrecognised or
#: renamed value must not be read as "hide every row" and empty the picker.
_OPENAI_CODEX_HIDDEN_VISIBILITY = frozenset({"hide", "hidden", "internal", "none"})

#: Anthropic pins its wire format with a dated header and rejects requests that
#: omit it. Duplicated from the wire client rather than imported, so listing a
#: provider's models does not drag the whole chat-client module into startup.
ANTHROPIC_VERSION = "2023-06-01"

#: Claude Pro/Max OAuth tokens are only accepted alongside this beta opt-in --
#: the same pairing the chat client and the token refresh already use.
ANTHROPIC_OAUTH_BETA = "oauth-2025-04-20"

#: Gemini's ``v1`` surface omits ``inputTokenLimit`` on newer models, and
#: ``v1beta`` is the version the generation client already talks to, so the two
#: agree about which models exist.
GEMINI_API_VERSION = "v1beta"

#: Vertex AI's publisher catalogue endpoint is exposed under ``v1beta1`` and
#: returns ``publishers/google/models/*`` entries (verified live 2026-11-18).
VERTEX_API_VERSION = "v1beta1"
_VERTEX_PUBLISHER_PREFIX = "publishers/google/models/"
#: Substrings identifying non-chat Gemini/Vertex entries in ``publisherModels``
#: (embeddings, speech synthesis, image generation, transcription, live audio,
#: nano-banana). Filtered out so the chat picker offers only text/multimodal
#: generation models.
_VERTEX_NON_CHAT_TOKENS: tuple[str, ...] = (
    "embedding",
    "-tts",
    "-image",
    "-transcribe",
    "-live",
    "nano-banana",
)

#: Hard stop on ``nextPageToken`` following. A provider bug that returns a fresh
#: token forever would otherwise turn opening the picker into an unbounded run of
#: requests; 25 pages of 100 is far more models than any provider serves.
GEMINI_MAX_PAGES = 25

#: OpenAI-compatible gateways very commonly report ``max_tokens: 4096`` as a
#: hardcoded default rather than a real limit. Believing it silently caps a
#: 32k-output model at 4k, so an exact 4096 loses to a larger bundled value.
LYING_MAX_TOKENS = 4096

#: Fraction of the context window above which a LISTING'S advertised output cap
#: is treated as a routing artifact rather than a limit worth seeding a spec
#: with. See :func:`sane_listing_max_tokens` for why the line sits here.
IMPLAUSIBLE_MAX_TOKENS_RATIO = 0.85

#: What an implausible cap is reduced TO, as a fraction of the window. Leaves
#: half the window for prompt and half for output — generous for any real
#: workload, and the reduction is a FLOOR under the request-time clamp in
#: ``providers.clients``, not the number that finally goes on the wire.
REDUCED_MAX_TOKENS_RATIO = 0.5


def sane_listing_max_tokens(max_tokens: int, context_window: int) -> int:
    """A listing's output cap, reduced when it is an implausible share of the window.

    Second line of defence behind the request-time clamp in
    ``providers.clients._effective_max_tokens``. That clamp is the real fix
    because it alone knows the prompt size; this one exists so an absurd number
    never reaches a ``ModelSpec`` in the first place, which protects the paths
    that never build a request body — the picker's displayed limits, any
    provider we never measure, and anything that reads ``max_output_tokens``
    directly.

    Providers count ``prompt + max_tokens`` against the window at admission, so
    a cap at 0.9 of the window leaves 10% for input. OpenRouter advertises
    ``meta/muse-spark-1.3`` as ``context_length: 1048576`` with
    ``top_provider.max_completion_tokens: 943718``, and a real session 400'd at
    ~113k of input on a 1M model.

    The threshold is measured, not guessed. Across the 419 live OpenRouter rows
    that quote both numbers, the ratio distribution has an empty band exactly
    where this line sits:

    * **~80 rows sit at exactly 0.9** — ``x-ai/grok-4.6`` (500000/450000),
      ``x-ai/grok-4.20`` (2000000/1800000), ``openai/gpt-oss-120b``
      (131072/117964). A round 0.9 across unrelated vendors is a gateway
      formula, not 80 independent engineering decisions.
    * **Nothing at all sits above 0.9**, so the guard has no upper tail.
    * **The band 0.80 < r < 0.87 is empty.** Below it sits a dense, plainly
      deliberate Mistral cluster at exactly 0.800 (``mistral-large``
      128000/102400), which must not be touched and is not. Above it the next
      rows are 0.870 (``nvidia/nemotron-3-nano``) and 0.879
      (``meta-llama/llama-3.3-70b``, ``stepfun/step-3.7-flash``). 0.85 splits
      that empty band.

    The 0.87-0.88 rows ARE reduced, and deliberately so rather than as an
    accepted false positive: ``llama-3.3-70b`` at 131072/115200 leaves 15,872
    tokens of prompt on a 128k model, which fails on any real agent turn. After
    the guard it serves 65,536 output tokens with 65,536 of prompt room — a cap
    no ordinary turn reaches, in exchange for a window that is usable at all.
    Every row this reduces has the same shape; none loses output capacity a
    caller could realistically have spent.

    Crucially this takes ``max_tokens`` from a LISTING only, never from the
    bundled registry. 52 shipped rows exceed this ratio legitimately — ``gpt-4o``
    is 128000/128000 and every ``grok-3`` row is 1.0 — because a hand-transcribed
    registry entry states the model's documented maximum rather than a gateway's
    formula. Applying the ratio there would reduce specs that work correctly
    today, which is exactly the regression this must not cause.

    A large cap on a large window is NOT the target and must keep working: a
    model serving 64k output on a 200k window is 0.32 and passes untouched.
    """
    if max_tokens <= 0 or context_window <= 0:
        # Nothing to compare against. Zero is this module's "unknown", and
        # inventing a limit from an unknown is how the -1 sentinel bugs started.
        return max_tokens
    if max_tokens <= int(context_window * IMPLAUSIBLE_MAX_TOKENS_RATIO):
        return max_tokens
    return int(context_window * REDUCED_MAX_TOKENS_RATIO)


#: Stamped into every cached listing document and required when one is read back.
#: Bump it whenever a transport starts capturing a FIELD, or a MEANING, that the
#: previous writer could not express.
#:
#: Version 2 is ``_fetch_anthropic`` reading ``max_input_tokens``, ``max_tokens``
#: and ``capabilities.image_input``, and ``supports_images`` becoming three-state
#: (``null`` = the listing did not say, distinct from ``false``). Without the
#: stamp, a document written by version 1 has a perfectly valid shape full of
#: zeros, is served as a fresh cache hit for the rest of its 24h TTL, and the
#: upgrade that fixed the numbers appears to have done nothing — which is
#: precisely the state the reported ``1.8%/200k`` install was left in.
#: Stamped PER TRANSPORT, because only one of them changed. A single global
#: number invalidated every provider's cache on upgrade — including transports
#: whose payload was already correct — and for an aggregator with no static rows
#: to fall back on, the replacement answer was an EMPTY model list.
#:
#: Version 2 for ``openrouter`` and ``radient`` is ``_row_from_openai_entry``
#: reading ``pricing.input_cache_write`` into ``cache_write_price``. A version-1
#: document parses to rows with a zero write price, which is harmless in itself,
#: but without the bump the real number would stay invisible for a day on every
#: install — the same argument as above. Only the two OpenAI-compatible
#: aggregators quote a write price, so only they pay the one-time refetch — and
#: it is paid ON the calling path: a version-1 document is invalidated and
#: refetched synchronously (up to ``DEFAULT_TIMEOUT_S``) by the first resolution
#: after the upgrade, not in the background. Exactly once per install, which is
#: acceptable; a bump here is not free for the user whose only provider is
#: OpenRouter.
#:
#: Version 3 for ``openrouter`` and ``radient`` is ``_row_from_openai_entry``
#: reading an explicitly quoted ``0`` into ``DiscoveredModel.free`` — a MEANING
#: the version-2 writer could not express, which is exactly the case this stamp
#: is for. A version-2 document parses to rows with ``free=False``, a perfectly
#: valid shape in which the 18 ``:free`` routes render a blank price cell
#: instead of the word ``free``; nothing else could notice, so without the bump
#: the fix would stay invisible for a day on every install. Same one-time
#: synchronous refetch the version-2 bump described, and paid by the same two
#: aggregators, since they are the only transports that quote a price at all.
#:
#: Version 4 for ``openrouter`` and ``radient`` is the modality gate on that
#: same flag (:func:`_bills_in_tokens`). Unlike the version-3 bump this one is
#: not about a field the writer omitted: the document records ``free`` as a
#: COMPUTED boolean, so a version-3 document written by the ungated parser
#: carries ``free: true`` for the two per-song-billed lyria rows and the reader
#: has no modality left to re-judge it with. Without the bump every existing
#: install keeps making the false claim on screen until its listing TTL expires
#: — the fix would ship and change nothing for a day. Same one-time synchronous
#: refetch, paid by the same two aggregators.
#:
#: Version 5 for ``openrouter`` and ``radient`` is ``_row_from_openai_entry``
#: reading ``reasoning.supported_efforts`` and ``reasoning.default_effort``
#: into :attr:`DiscoveredModel.reasoning_efforts` and
#: ``reasoning_default_effort`` — a FIELD the version-4 writer never recorded,
#: which is the plain case for this stamp. A version-4 document parses to rows
#: whose ladder is ``None``, and ``None`` is precisely "the listing said
#: nothing", so the spec builder falls back to ``model.effort``'s table and the
#: install behaves exactly as it does today: nothing crashes and nothing lies,
#: the fix is simply INVISIBLE for up to a day. That invisibility is the whole
#: reason the stamp exists, so the bump is required rather than optional — the
#: reported bug (no effort segment on ``openrouter/google/gemini-3.8-flash``)
#: would appear unfixed on every existing install until its TTL rolled. Same
#: one-time synchronous refetch on the calling path, paid by the same two
#: aggregators, since they are the only transports whose wire carries the field
#: at all (the anthropic/zai/xai/kimi/alibaba/codex documents and models.dev do
#: not, so ``anthropic`` stays at 2 and every default-1 transport stays at 1).
#: Kimi is a correction to that list, and it is about WHICH key rather than
#: whether one exists: its coding-plan listing does carry an effort ladder, under
#: ``think_efforts.valid_efforts`` instead of ``reasoning.supported_efforts``
#: (measured live 2026-10-24 on ``k3.1-pro``: low/high/max, all honoured). This
#: paragraph's argument still holds for the aggregator key it names; see the
#: version 2 ``kimi`` entry below for the bump that correction requires.
#: Version 6 for ``openrouter`` and ``radient`` is ``_row_from_openai_entry``
#: recording :attr:`DiscoveredModel.routed` — a MEANING the version-5 writer
#: could not express, the same case as the version-3 ``free`` bump. A version-5
#: document parses to rows with ``routed=False``, a valid shape in which
#: ``radient/auto`` keeps rendering the word ``free`` (its listing quotes a
#: symmetric zero) and ``openrouter/auto`` keeps rendering a blank cell. Both
#: are the exact wrong labels this change exists to replace, so without the
#: bump the fix would ship and change nothing on screen for up to a day on
#: every install that already has a listing. Same one-time synchronous refetch
#: the earlier bumps describe, paid by the same two aggregators, since they are
#: the only transports that quote a price at all.
#:
#: Version 7 for ``openrouter`` and ``radient``/``radient-key`` is
#: ``_row_from_openai_entry`` reading ``architecture.input_modalities`` (or the
#: legacy ``modality`` string) into ``supports_audio_input`` — a FIELD the
#: version-6 writer never recorded, which is the plain case for this stamp. A
#: version-6 document parses to rows whose ``supports_audio_input`` is
#: ``None``, and ``None`` is precisely "the listing said nothing", so the
#: audio capability this read exists for would stay invisible on every install
#: that already has a listing until its TTL rolled over. Same one-time
#: synchronous refetch the earlier bumps describe, paid by the same two
#: aggregators. Only they are bumped: no other transport's reader starts
#: reading a field its writer could not record (the ChatGPT catalogue's
#: ``input_modalities`` is read for images, not audio, so ``openai``'s stamp
#: does not move).
#:
#: Version 2 for ``kimi`` is ``_row_from_openai_entry`` reading the coding-plan
#: listing's NATIVE capability keys — ``supports_image_in``,
#: ``supports_reasoning`` and ``think_efforts.valid_efforts`` — into
#: :attr:`DiscoveredModel.supports_images`, ``reasoning`` and
#: ``reasoning_efforts``. All three are FIELDS the version-1 writer never
#: recorded, the plain case for this stamp. A version-1 document parses to rows
#: where all three are ``None``, and ``None`` is precisely "the listing said
#: nothing": the ladder falls back to ``model.effort``'s table and the reasoning
#: and image capabilities stay invisible on every install that already has a
#: listing until its TTL rolls — the fix would ship and change nothing for a
#: day. Only Kimi was bumped by that change: no other transport's reader
#: STARTED reading a field its writer could not record there.
#:
#: Version 2 for ``xai`` and ``xai-oauth`` is the xAI transport
#: (:func:`_fetch_xai`) overlaying the Grok CLI proxy catalogue's per-model
#: effort ladder and default onto the api.x.ai rows. Both ids are bumped because
#: the two routes share ONE ``xai.listing`` document (``xai-oauth`` stores its
#: credential under ``xai``); the same one-time refetch is what makes the new
#: fields visible without waiting a day for the TTL.
LISTING_CAPTURE_VERSIONS: dict[str, int] = {
    # Native Muse detail facts were omitted by its v1 writer; only this
    # transport needs a refetch, not every provider's healthy cached listing.
    "meta-muse": 2,
    "anthropic": 2,
    # Version 1 could normalize malformed nonempty /models data to []. The
    # original payload is gone, so it cannot safely authorize an empty native
    # inventory. Only DeepSeek pays the refetch; other caches stay valid.
    "deepseek": 2,
    # Kimi's coding-plan v1 document predates the native capability read
    # (``supports_image_in``, ``supports_reasoning``, ``think_efforts``): a
    # cached row says "no capabilities stated", which is the invisible-fix case
    # this stamp exists for. Only this transport pays the refetch.
    "kimi": 2,
    "openai": 2,
    "openrouter": 7,
    "radient": 7,
    "radient-key": 7,
    # xAI's listing (one ``xai.listing`` document shared by ``xai`` and the
    # ``xai-oauth`` login flavour) now records the per-row effort ladder and
    # default read from the Grok CLI proxy catalogue. A v1 document carries
    # neither, which is the invisible-fix case this stamp exists for, and BOTH
    # ids are bumped together because they write and read the same document: a
    # mismatch would make each route discard the other's.
    "xai": 2,
    "xai-oauth": 2,
}
#: What a transport not named above is stamped with. Version 1 is the original
#: shape; a transport only earns a bump when its own reader starts needing a
#: field its writer did not record.
LISTING_CAPTURE_VERSIONS["bedrock"] = 2  # all-vendor/profile facts, not Claude-only inventory
LISTING_CAPTURE_DEFAULT = 1


def listing_capture_version(provider_id: str) -> int:
    """Capture stamp this provider's cached listing is written and read with."""
    return LISTING_CAPTURE_VERSIONS.get(provider_id, LISTING_CAPTURE_DEFAULT)


#: Providers whose MODEL LISTING is public even though inference is not.
#:
#: Distinct from the registry's ``allows_missing_api_key``, which describes the
#: inference transport (a local server that needs no bearer at all). An
#: aggregator is the opposite shape: the catalogue is a public marketing surface
#: while every completion needs a key. Conflating the two costs the most valuable
#: listing in the tree — OpenRouter serves ~340 models and is the one provider
#: whose catalogue cannot be approximated from the registry, since its entry there
#: is a single placeholder describing the router itself.
PUBLIC_LISTING_PROVIDERS = frozenset({"openrouter", "radient", "radient-key"})

#: What :func:`available_models` managed to do, for the UI to annotate:
#: ``ok`` fetched live now, ``cached`` served a stored document with no fetch
#: needed (fresh enough, or refreshing in the background), ``stale`` a fetch was
#: attempted on this call and FAILED so the stored document is what you got,
#: ``static`` registry only, ``unauthenticated`` needs a credential it was not
#: given, ``empty`` the provider answered and listed nothing.
#:
#: ``cached`` and ``stale`` used to be one value, which is why the picker footer
#: could not tell "fresh enough" from "offline" — the only case a user hunting
#: for a model released this morning actually needs to hear about.
ListingStatus = Literal["ok", "cached", "stale", "static", "unauthenticated", "empty"]

#: The statuses that mean the provider produced NO listing on this call, so a
#: reader asking "which providers did not answer?" may name exactly these.
#:
#: WHY this is a separate vocabulary from ``ListingStatus`` rather than every
#: non-``ok`` value. A status answers "how did we get these rows", and three of
#: its values are NOT failures: ``cached`` served a stored document on purpose
#: (fresh enough under the picker's TTL, or refreshing in the background),
#: ``static`` means the provider has no listing endpoint at all (or a fetch
#: failed with nothing stored, but the registry still offers its bundled rows),
#: and ``unauthenticated`` means the caller never asked for a listing because the
#: provider needs a credential it was not given. Treating the STATUS as the
#: failure signal is what made the desktop picker accuse all 23 providers —
#: including the two aggregators whose 452 rows were on screen — of having "not
#: answered" (D1).
#:
#: ``static`` is deliberately NOT here despite being a non-listing status, because
#: it conflates "no listing endpoint" (a provider that legitimately serves only
#: bundled registry rows) with "a fetch failed and nothing was cached". The
#: desktop route resolves that ambiguity with the row count it already has — a
#: ``static`` provider that contributed ZERO entries gets reported, a ``static``
#: provider whose bundled rows are on screen does not (R1-4/Q1). That is why this
#: set holds only the two statuses whose meaning is unambiguous, and the route
#: owns the one case that needs a second fact.
#:
#: ``unauthenticated`` is likewise reported to the user elsewhere (the TUI
#: footer's access note and ``_catalogue_status``); naming them here too would be
#: one fact in two places, so this set stays the two that only a listing reader
#: can see.
FAILED_LISTING_STATUSES = frozenset({"stale", "empty"})


@dataclasses.dataclass(frozen=True)
class DiscoveredModel:
    """One model as the UI needs it: from a listing, the registry, or both.

    Every numeric field uses ``0`` for "unknown" rather than ``None`` or ``-1``.
    Sentinel negatives were the original source of the ``context_window = -1``
    bug: they survive arithmetic and produce a plausible-looking compaction
    threshold, whereas a zero is falsy and so is caught by the merge's fallback
    at the first read.

    ``supports_images`` is the exception, and deliberately THREE-state: ``None``
    means the listing said nothing, which is a different answer from ``False``
    ("this model does not accept images"). A boolean cannot express the
    difference, and collapsing them costs the distinction in the direction that
    matters: the merge falls back to the registry for an unknown, so an explicit
    ``false`` on the wire would be overruled by a hand-transcribed ``True`` and a
    text-only model would keep advertising vision forever. The provider is the
    authority on its own capabilities; only a silent listing defers to us.

    ``supports_audio_input`` mirrors ``supports_images`` in every respect but
    its sources: the same two encodings, the same three-state meaning, and the
    same rule that a stated denial from the provider outranks any bundled
    guess. It is also the one capability value models.dev contributes (see
    ``prices._row``, the OQ-2 resolution), so a ``None`` here can mean either
    source was silent — which is exactly what the merge defers on.

    ``supports_prompt_cache`` stays a plain boolean because NO listing in the tree
    states it: Anthropic's ``capabilities`` object has no prompt-caching key at
    all, and the OpenAI-compatible wires only imply it through a priced cache-read
    leg. There is no explicit ``false`` to preserve, so there is nothing for a
    third state to carry.

    ``free`` is the second exception to the "``0`` means unknown" rule above, and
    it exists for the same reason ``supports_images`` is three-state: the source
    said something the struct could not otherwise record. Both price legs are
    ``0.0`` for "nobody quoted a price" AND for "the vendor quotes zero", and the
    picker renders those two opposite facts as a blank cell and the word ``free``
    respectively. Only the parser that read the wire knows which it saw, so it
    sets this flag rather than leaving the display to guess from a float.

    ``reasoning_efforts`` is the third, and it is three-state for the reason
    ``supports_images`` is: the listing's silence and its denial are different
    answers. ``None`` means the listing said nothing about efforts and the
    resolution defers to ``model.effort``'s hand-transcribed table; a populated
    tuple is the router's own statement about the request it will accept, and it
    WINS over that table. An empty tuple would read as a denial, and no listing
    in this tree issues one — a ``reasoning`` object carrying ``mandatory`` but
    no ``supported_efforts`` answers a different question and omits ours, so it
    defers too. The parser therefore never produces ``()``: only ``None`` or a
    populated tuple.
    """

    id: str
    name: str = ""
    context_window: int = 0
    # Keep the route's default distinct from its optional override ceiling.
    default_context_window: int | None = dataclasses.field(default=None, kw_only=True)
    max_context_window: int | None = dataclasses.field(default=None, kw_only=True)
    max_tokens: int = 0
    input_price: float = 0.0
    output_price: float = 0.0
    cache_read_price: float = 0.0
    #: $/MTok to WRITE a prompt-cache entry. Zero is "not quoted", and the
    #: consumers then fall back to the input price — which under-states an
    #: Anthropic 5-minute write by 20% (1.25x base), so a quoted number is
    #: worth carrying rather than guessing.
    cache_write_price: float = 0.0
    #: Long-context pricing tier (e.g. Google/Vertex ``context_over_200k``).
    #: ``0`` / ``0.0`` means flat pricing across the whole context window.
    long_context_threshold: int = 0
    long_context_input_price: float = 0.0
    long_context_output_price: float = 0.0
    long_context_cache_read_price: float = 0.0
    long_context_cache_write_price: float = 0.0
    #: The SOURCE stated that both price legs are zero — the model is free at the
    #: point of use, not merely unpriced. Never inferred from the prices
    #: themselves (that is precisely the inference this field exists to replace):
    #: a row is only ``True`` here when a parser read an explicit zero off a wire
    #: or a document. A row that carries a positive price must never set it.
    free: bool = False
    #: The SOURCE stated that this endpoint is a META-ROUTE whose price depends
    #: on the model it dispatches to — a quoted NEGATIVE price, which is how
    #: OpenRouter spells it on ``openrouter/auto`` and Radient on ``auto``.
    #:
    #: The fourth price state, and a sibling of ``free`` rather than a variant
    #: of it: both exist because the wire said something a pair of floats
    #: cannot record. Where ``free`` distinguishes a quoted zero from silence,
    #: this distinguishes "unknowable by construction" from "nobody quoted it",
    #: which the picker renders as ``usage-based`` and a blank cell.
    #:
    #: Never true beside a positive price and never true beside ``free``: a
    #: route that quotes real money is priced, and a router cannot be free at
    #: the point of use when its own listing declines to price it.
    routed: bool = False
    supports_images: bool | None = None
    #: Three-state like ``supports_images`` (see the class docstring): ``None``
    #: means no source stated anything, and a stated ``False`` is the
    #: provider's denial of audio input, which may not be overruled by a
    #: bundled ``True``.
    supports_audio_input: bool | None = None
    # Valid fields explicitly supplied by a native endpoint. This distinguishes
    # zero prices/false flags from omissions through a JSON cache round-trip.
    authoritative_fields: tuple[str, ...] = ()
    supports_tools: bool | None = None
    bedrock_metadata: dict[str, Any] | None = None
    reasoning: bool | None = None
    active_context_window: int | None = None
    supports_prompt_cache: bool = False
    #: The effort ladder the LISTING stated, ASCENDING and normalised to
    #: ``EFFORT_ORDER`` at ingest (see :func:`_effort_ladder`). Three-state —
    #: see the class docstring. Deliberately shares its name with
    #: ``ModelSpec.reasoning_efforts`` even though the two differ in exactly one
    #: way: on the SPEC, ``()`` means "no knob" because the spec is the resolved
    #: answer and has no silence left to record. Nothing may assign one to the
    #: other without going through the resolution that collapses the third state.
    reasoning_efforts: tuple[str, ...] | None = None
    #: The rung the listing says the model runs at when nothing is sent, or
    #: ``None`` when unstated. Only meaningful beside a populated ladder, and
    #: the parser drops it when it is not a member of that ladder — a default
    #: off its own ladder could be neither selected by ``/effort`` nor reached
    #: by ``shift+tab``, so seeding it would strand the band on a level the
    #: cycle can never return to.
    reasoning_default_effort: str | None = None
    #: Native facts are optional: unknown detail is not a fabricated capability.
    family: str | None = None
    release_date: str | None = None
    modalities: dict[str, list[str]] | None = None
    variants: dict[str, dict[str, object]] | None = None
    #: The time-of-use schedule NAME the row's prices are quoted at
    #: (``ModelInfo.time_of_use``), inherited from the registry twin this row was
    #: merged with and never stated by a listing — no provider publishes its
    #: peak/off-peak structure as a per-model field. Carried here because the
    #: DeepSeek and aggregator branches build the picker's entries from a
    #: ``DiscoveredModel`` rather than from the registry row, so a schedule that
    #: stopped at ``ModelInfo`` would never reach the row a user actually reads.
    #: ``None`` (every live-only id, and every provider that has no tariff) means
    #: the row's prices do not vary by time of day.
    time_of_use: str | None = None


class _ListingUnavailable(RuntimeError):
    """Raised inside the ``read_listing`` thunk when a live listing failed.

    ``read_listing`` chooses between a stale document and ``None`` by catching
    an exception from the thunk, so a failed transport has to be re-raised rather
    than returned: handing back an empty payload would overwrite a good cache
    with nothing and then serve that for a full day.
    """


@dataclasses.dataclass(frozen=True)
class _FetchContext:
    """Everything a transport needs, so all transports share one signature."""

    provider_id: str
    base_url: str
    api_key: str | None
    is_oauth: bool
    account_id: str | None
    client: httpx.Client
    timeout: float


# -- scalar coercion ---------------------------------------------------------


def _positive_int(value: object) -> int:
    """``value`` as a usable token count, or ``0`` when it is not one.

    Listings put ints, floats, decimal strings, ``null`` and ``-1`` in these
    fields. Everything that is not a finite positive number collapses to ``0`` so
    that the single ``or static`` fallback in the merge covers all of them at
    once; the registry's own placeholder rows carry ``-1`` and land here too.
    """
    if isinstance(value, bool):
        # bool is an int subclass, and a ``True`` context window is nonsense.
        return 0
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            return 0
    else:
        return 0
    if not math.isfinite(number) or number <= 0:
        return 0
    return int(number)


def _positive_float(value: object) -> float:
    """``value`` as a usable price, or ``0.0`` when it is not one.

    Zero is deliberately indistinguishable from missing: the cost display prints
    the literal word ``free`` when both legs are zero, so a listing that simply
    omits pricing must not be able to claim a paid model costs nothing.
    """
    if isinstance(value, bool):
        return 0.0
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            return 0.0
    else:
        return 0.0
    if not math.isfinite(number) or number <= 0:
        return 0.0
    return number


def _stated_zero_price(value: object) -> bool:
    """Whether ``value`` is a price the wire explicitly quoted as ZERO.

    The counterpart to :func:`_positive_float`, which deliberately collapses
    "absent", "zero" and "nonsense" into one falsy answer. That collapse is right
    for arithmetic and wrong for display, so this reads the one bit it discards:
    did the source actually write a zero here?

    OpenRouter is why the distinction has to be read off the WIRE rather than
    inferred later. Its listing spells three different things in this field, and
    two of them arrive as ``0.0`` once :func:`_positive_float` is done:
    ``"0"`` for a model that is genuinely free at the point of use
    (``google/gemma-4-31b-it:free``), ``"-1"`` for a meta-route whose cost
    depends on which model it picks (``openrouter/auto``), and an absent leg for
    a listing that quoted nothing. Only the first may ever render as ``free``;
    reading a negative as a statement would put that word on a router whose real
    cost is unknowable, which is the one error this column must not make.
    """
    if isinstance(value, bool):
        # bool is an int subclass, and ``False`` is not a quoted price.
        return False
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            return False
    else:
        return False
    return math.isfinite(number) and number == 0.0


def _stated_routed_price(value: object) -> bool:
    """Whether ``value`` is the META-ROUTE sentinel: a NEGATIVE quoted price.

    The fourth thing this field can mean, beside the three
    :func:`_stated_zero_price` enumerates. OpenRouter writes ``"-1"`` on
    ``openrouter/auto`` and Radient writes it on ``auto``: the endpoint is a
    router, so its cost is neither a number nor zero nor unknown — it is
    whatever the model it dispatches to charges, which cannot be known until
    the turn is routed.

    Read off the WIRE for the same reason the stated zero is: only the parser
    that saw the character ``-`` can tell this apart from a listing that
    quoted nothing, since :func:`_positive_float` collapses both to ``0.0``.
    Inferring it downstream by pattern-matching an id would put the label on
    any future model whose name happens to end in ``auto`` and miss every
    router that does not.

    NOT merged with the stated zero into one "unpriced" answer. They render
    differently on purpose — ``free`` is a promise the user can act on and
    ``usage-based`` is a warning that they cannot — and a router quoted at
    ``"0"`` by a server that has not been fixed yet is exactly the row that
    must not read as free.
    """
    if isinstance(value, bool):
        # bool is an int subclass, and ``False`` is not a quoted price.
        return False
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            return False
    else:
        return False
    return math.isfinite(number) and number < 0.0


def _per_million(value: object) -> float:
    """A per-TOKEN price scaled to the per-million unit used everywhere else.

    OpenRouter-style gateways quote ``"0.000003"`` per token, while the registry
    and the whole cost display work in dollars per million tokens. Mixing the two
    misstates a session's cost by six orders of magnitude.
    """
    return _positive_float(value) * 1_000_000.0


def _first_str(*values: object) -> str:
    """The first non-blank string among ``values``, else ``""``.

    Display names hide behind different keys per provider (``name``,
    ``display_name``, ``displayName``). A blank string counts as absent, so a
    provider that sends ``""`` does not beat the registry's real name.
    """
    for value in values:
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _first_positive_int(*values: object) -> int:
    """The first usable token count among ``values``, else ``0``."""
    for value in values:
        number = _positive_int(value)
        if number:
            return number
    return 0


def _stated_bool(value: object) -> bool | None:
    """``value`` as a capability the listing STATED, or ``None`` when it did not.

    Only a real boolean counts as a statement. A listing that sends ``null``, omits
    the key, or answers with an object where a flag belongs has not said anything,
    and the difference matters: a stated ``False`` overrules the registry while an
    absent one defers to it. ``bool(value)`` cannot express that, and it also reads
    ``{}`` as False, which would turn "the key exists but is empty" into a denial.
    """
    return value if isinstance(value, bool) else None


def _effort_ladder(value: object, *, preserve_empty: bool = False) -> tuple[str, ...] | None:
    """A listing's effort list as an ASCENDING ladder, or ``None`` when unstated.

    Sorted HERE, at ingest, rather than at each reader. ``EFFORT_ORDER`` is the
    one place the word order is defined and ``ModelSpec.reasoning_efforts`` is
    contractually ascending — ``next_effort`` indexes it and the loop's retreat
    path walks it downward — so a row that reaches the picker, the merge and the
    spec builder unsorted would be normalised three times and disagree once.
    Sorting also makes a cache round-trip an identity instead of a re-sort.

    Sorted, not reversed, even though every row on the wire arrives strictly
    descending today: a reverse is a bet on the wire's ordering and a sort is
    not.

    DEDUPED on the way through, via the ``set`` the sort reads from. A listing
    that repeats a rung (or states ``High`` beside ``high``, since the words are
    lowercased first) would otherwise put a duplicate on the ladder, and the
    ladder is a CYCLE: ``next_effort`` steps by index, so a repeated rung is a
    ``shift+tab`` that appears not to move. Collapsing here keeps that a
    property of ingest rather than something each reader has to defend against.

    Words outside ``EFFORT_ORDER`` are DROPPED rather than kept or passed
    through. The nearest-rung clamp indexes ``EFFORT_ORDER`` for every rung of
    the ladder it is clamping toward, and an unknown word made that raise —
    on a failover hop, i.e. on the request meant to rescue a turn. Dropping
    costs one rung on a model whose vocabulary grew; keeping costs the turn.
    Extending ``EFFORT_ORDER`` at runtime is not the alternative it looks like:
    its POSITIONS encode the semantic ordering the clamp depends on, and a word
    arriving from a listing carries no information about where it belongs. A new
    rung is a human decision.

    A list that is ENTIRELY unknown words returns ``None`` (unstated), not
    ``()``: ``()`` is a denial this codebase does not want to invent, and the
    table is a better answer than nothing.
    """
    if not isinstance(value, (list, tuple)):
        return None
    # An explicitly empty allowlist is a denial, unlike an unrecognised ladder.
    # Preserve it through disk serialization instead of silently restoring a
    # static effort knob the provider did not offer.
    if not value:
        return () if preserve_empty else None
    known = {
        word.lower() for word in value if isinstance(word, str) and word.lower() in EFFORT_ORDER
    }
    if not known:
        return None
    return tuple(sorted(known, key=EFFORT_ORDER.index))


def _effort_default(value: object, ladder: tuple[str, ...] | None) -> str | None:
    """The listing's default rung, but only when it is ON the stated ladder.

    A default the ladder does not contain can be neither selected by ``/effort``
    nor reached by ``shift+tab``, so seeding it would put a level on the status
    band that the cycle can never return to. No row on the wire violates this
    today (0 of 153 measured); the guard is for the day one does — including the
    day the rung is real but got dropped above as unrankable.
    """
    if not ladder or not isinstance(value, str):
        return None
    lowered = value.lower()
    return lowered if lowered in ladder else None


def _mapping(value: object) -> Mapping[str, object]:
    """``value`` when it is a mapping, else an empty one.

    Nested listing objects (``pricing``, ``top_provider``, ``architecture``) are
    optional and are occasionally ``null``, so without this every read of them
    would need its own guard.
    """
    if isinstance(value, Mapping):
        return value
    return {}


# -- HTTP --------------------------------------------------------------------


def _get_json(
    ctx: _FetchContext,
    url: str,
    *,
    headers: Mapping[str, str],
    # `str | int` rather than `object`: httpx's own parameter type is a mapping of
    # primitives, and widening it here only moved the mismatch to the call site.
    # Every caller passes strings and page sizes, so nothing is lost.
    params: Mapping[str, str | int],
    timeout: float | None = None,
) -> object | None:
    """One GET, decoded, or ``None`` for any answer we cannot use.

    A non-2xx status returns ``None`` rather than raising, because the caller's
    only distinction is failure-versus-listing: a 401 and a 500 both mean "keep
    the registry", and the status is useful solely in the debug log.

    ``timeout`` overrides the context's per-request ceiling, which is what lets a
    paginating transport spend ONE ceiling across several requests instead of
    granting each hop a fresh one. Passed here rather than by rebuilding the
    context, so the single-request transports allocate nothing extra.
    """
    ceiling = ctx.timeout if timeout is None else timeout
    response = ctx.client.get(url, headers=dict(headers), params=dict(params), timeout=ceiling)
    status = int(getattr(response, "status_code", 0))
    if not 200 <= status < 300:
        logger.debug("%s model listing returned HTTP %s for %s", ctx.provider_id, status, url)
        return None
    return response.json()


def _entry_list(body: object, *keys: str) -> list[Mapping[str, object]] | None:
    """The model array inside ``body``, or ``None`` when there is not one.

    ``None`` here has to mean "malformed" rather than "empty": an unrecognised
    envelope must degrade to the registry, whereas a present-but-empty array is a
    real answer the caller is required to preserve. Non-mapping members are
    dropped instead of failing the page, so one junk entry cannot hide a
    provider's entire catalogue.
    """
    entries = _raw_entry_list(body, *keys)
    return (
        [entry for entry in entries if isinstance(entry, Mapping)] if entries is not None else None
    )


def _raw_entry_list(body: object, *keys: str) -> list[object] | None:
    """Retain array provenance before row filtering can turn junk into []."""
    if isinstance(body, list):
        return body
    if isinstance(body, Mapping):
        for key in keys:
            value = body.get(key)
            if isinstance(value, list):
                return value
    return None


# -- transports --------------------------------------------------------------


def _has_image_input(architecture: Mapping[str, object]) -> bool | None:
    """Image support from either OpenRouter modality encoding, or ``None``.

    The current listing exposes ``input_modalities: ["text", "image"]``; the
    older one packs the same fact into ``modality: "text+image->text"``. Both are
    still in the wild across gateways that mirror OpenRouter's schema, and
    reading only one silently marks vision models as text-only.

    A gateway that describes modalities and does not list ``image`` has SAID the
    model is text-only, and that answer beats the registry. One that describes no
    modalities at all — every lean OpenAI-compatible endpoint, which sends an id
    and little else — has said nothing, and returning ``False`` for it would
    downgrade every bundled vision model the moment such a gateway is listed.
    """
    modalities = architecture.get("input_modalities")
    if isinstance(modalities, (list, tuple)):
        return any(isinstance(item, str) and item.strip().lower() == "image" for item in modalities)
    modality = architecture.get("modality")
    if isinstance(modality, str):
        # Only the left of the arrow is INPUT. A model that GENERATES images is
        # not a model you can send an image to.
        return "image" in modality.split("->")[0].lower()
    return None


def _has_audio_input(architecture: Mapping[str, object]) -> bool | None:
    """Audio-input support from either OpenRouter modality encoding, or ``None``.

    :func:`_has_image_input`'s sibling, with the same two encodings and the same
    three-state discipline: a gateway that describes modalities and omits
    ``audio`` has SAID the model is text-only, and one that describes no
    modalities at all has said nothing — returning ``False`` for it would deny
    audio to every model on every lean OpenAI-compatible endpoint, including
    the gpt-audio family a direct-OpenAI install depends on these rows for.
    """
    modalities = architecture.get("input_modalities")
    if isinstance(modalities, (list, tuple)):
        return any(isinstance(item, str) and item.strip().lower() == "audio" for item in modalities)
    modality = architecture.get("modality")
    if isinstance(modality, str):
        # Only the left of the arrow is INPUT, the same rule the image reader
        # documents: a model that GENERATES audio is not one you can send
        # audio to.
        return "audio" in modality.split("->")[0].lower()
    return None


def _bills_in_tokens(architecture: Mapping[str, object]) -> bool:
    """Whether a token price of zero can be this model's WHOLE price.

    A quoted ``0`` per token only means "free" for a model whose product IS
    tokens. OpenRouter prices ``google/lyria-3-pro-preview`` at $0.08 per SONG
    and ``google/lyria-3-clip-preview`` at $0.04 per CLIP, and quotes
    ``{"prompt": "0", "completion": "0"}`` for both — not because they are free
    but because the leg that bills is not denominated in tokens at all. The
    symmetric zero there is a silence about the charge, and reading it as
    ``free`` advertises a paid model as free, the one error
    ``format_price_pair`` exists to prevent.

    The wire carries the discriminator: ``architecture.output_modalities`` is
    ``["text", "audio"]`` on exactly those two rows against ``["text"]`` on all
    19 genuinely-free routes in the live listing. Gating on the modality closes
    the whole class — any future image/audio/video generator priced per artifact
    is covered — rather than naming two ids that go stale.

    ABSENT modalities — the key missing, or an empty list, which is how the
    models.dev projection normalises "said nothing" — default to text
    (permissive), and that direction is deliberate. Every lean
    OpenAI-compatible gateway sends an id and little else, and the same
    reasoning :func:`_has_image_input` documents applies: silence is not a
    statement. The conservative default would strip ``free`` from every
    genuinely-free route on any gateway that omits the field — a large, silent
    regression against a hypothetical one, where the permissive default is wrong
    only for a gateway that both omits modalities AND quotes a token zero for a
    non-token-billed model. OpenRouter, the only transport that quotes zeros at
    all today, states the field on 100% of its rows.
    """
    modalities = architecture.get("output_modalities")
    if isinstance(modalities, (list, tuple)) and modalities:
        return all(isinstance(item, str) and item.strip().lower() == "text" for item in modalities)
    modality = architecture.get("modality")
    if isinstance(modality, str) and "->" in modality:
        # The older encoding packs the same fact to the RIGHT of the arrow.
        # Only the output side decides what the model bills for.
        # Lowercased like the list branch above and like ``_has_image_input``'s
        # own arrow branch: the encoding is the gateway's, not a normalised
        # field, so ``text->TEXT`` must not read as a non-text output and strip
        # ``free`` from a genuinely free model.
        return all(
            part.strip().lower() == "text" for part in modality.split("->")[-1].split("+") if part
        )
    return True


#: Listing ids that ARE a router rather than a model, by aggregator spelling.
#:
#: Deliberately tiny and deliberately here rather than in the renderer. These
#: are not "models we know about" — enumerating those is what the live listing
#: is for — they are the two endpoints whose entire product is dispatching to
#: another model, which is a structural property of the aggregator's API and
#: changes only when the aggregator adds a router.
_META_ROUTE_IDS = frozenset({"auto", "openrouter/auto"})


def is_meta_route_id(model_id: str, provider_id: str) -> bool:
    """Whether ``provider_id``/``model_id`` names a ROUTER rather than a model.

    The id half of :func:`_is_meta_route`, exported for the one caller that
    has no listing row to read a price from: the controller's rescue entry,
    which describes the session's CURRENT model from the registry when a live
    listing could not be had. That path is reached exactly when the router's
    own pricing is unavailable, so the price signal it would prefer does not
    exist there — and it is the path a user on ``radient/auto`` with a cold
    cache actually hits.

    Takes the provider for the same reason :func:`_is_meta_route` does, and it
    is not hypothetical here either: ``ollama/auto`` reaches the rescue entry
    by exactly the same route as ``radient/auto``, so an ungated id test would
    mislabel a local model the user happened to name ``auto``.

    Kept as one exported predicate over one module-private set so the two
    layers cannot drift into disagreeing about what a router is.
    """
    return model_id in _META_ROUTE_IDS and provider_id in AGGREGATOR_PROVIDERS


def _is_meta_route(model_id: str, provider_id: str, pricing: Mapping[str, object]) -> bool:
    """Whether this entry is a ROUTER whose cost depends on where it dispatches.

    Two signals, either of which is sufficient, and the second exists only
    because of a bug the first cannot see through.

    The PRICE is the principled signal: a quoted negative leg means exactly
    this and nothing else (:func:`_stated_routed_price`), it is what OpenRouter
    publishes for ``openrouter/auto``, and it keeps working for any router any
    aggregator adds later without this module being told about it. It needs no
    provider gate — a quoted negative is self-describing wherever it appears.

    The ID is the fallback, and it is gated on the provider being an
    AGGREGATOR. Radient's listing currently declares ``auto`` with
    ``{"prompt": "0", "completion": "0"}``, and a symmetric quoted zero is
    INDISTINGUISHABLE from a genuinely free route by price alone — that is the
    whole reason ``_stated_zero_price`` exists. So for that one shape there is
    no principled signal to read, and the honest options are to name the router
    or to let it keep claiming to be free.

    WHY the gate is load-bearing rather than defensive: this parser serves the
    ``openai-compat`` wire GENERALLY, not just the two aggregators — ollama,
    deepseek, mistral, kimi, xai, zai, alibaba and openai all reach it. On
    Ollama the "listing" is the user's own filesystem, so the id space is
    user-controlled and a local model named ``auto`` is a thing a user can
    simply have. Ungated, that row rendered ``usage-based`` where it had
    correctly read ``free`` — and ``ollama`` is the ONE provider with
    ``allows_missing_api_key``, whose genuine zero is exactly what ``_price``
    exists to preserve. So the mislabel landed on the honest-pricing axis this
    module is most careful about.

    The blast radius was the PRICE CELL ONLY, and the bound is worth stating so
    nobody re-derives it: ``get_model_info`` dispatches the router's 1M row on
    its own aggregator-scoped set, so no session ever ran on wrong metadata —
    a local model kept its real window and its real image capability. A
    cosmetic mislabel on the one column that must not lie, rather than a
    correctness bug in the spec.

    The set is checked against the LISTING id, which is the id as that
    aggregator spells it (``auto`` on Radient, ``openrouter/auto`` on
    OpenRouter). The fallback expires on its own: once the Radient server
    quotes ``"-1"`` (radient-ml/agent-server #8) and cached listings have
    rolled past the capture bump, the price leg carries the row and the id leg
    can be deleted.
    """
    if model_id in _META_ROUTE_IDS and provider_id in AGGREGATOR_PROVIDERS:
        return True
    # BOTH legs, matching the stated-zero rule directly above it: a
    # half-negative row is a listing bug, not a router, and reading one
    # leg would let it suppress a real price on the other.
    return _stated_routed_price(pricing.get("prompt")) and _stated_routed_price(
        pricing.get("completion")
    )


def _row_from_openai_entry(
    entry: Mapping[str, object], provider_id: str = ""
) -> DiscoveredModel | None:
    """One OpenAI-compatible listing entry, or ``None`` when it has no id.

    ``provider_id`` says whose wire this entry came off, which only
    :func:`_is_meta_route`'s router-id fallback needs. It DEFAULTS TO EMPTY and
    that direction is deliberate: ``""`` is not in ``AGGREGATOR_PROVIDERS``, so
    a caller that omits it gets the price-only answer — the conservative one —
    rather than a router label it did not ask for. The alternative, a required
    argument, would fail closed too but at import time for every existing
    caller; this fails closed at the only place the value changes an answer.

    Nothing beyond ``id`` is standardised: OpenRouter nests the real limits under
    ``top_provider`` and the modalities under ``architecture``, while leaner
    gateways send ``id`` alone. Each field therefore reads a list of candidate
    keys and falls through to ``0``/``""`` so the merge can supply the bundled
    value.

    Kimi's coding-plan wire (``api.kimi.com/coding/v1/models``) is the one
    listing that states capabilities under NATIVE keys rather than OpenRouter's:
    ``supports_image_in``, ``supports_reasoning`` and ``think_efforts``. Those
    reads are gated on ``provider_id`` because no other wire in this tree uses
    those names, and a generic ``supports_reasoning`` on a future wire need not
    mean the same thing.
    """
    model_id = _first_str(entry.get("id"))
    if not model_id:
        # An entry with no addressable id cannot be selected, and admitting it
        # would put a blank row in the picker.
        return None

    pricing = _mapping(entry.get("pricing"))
    top_provider = _mapping(entry.get("top_provider"))
    architecture = _mapping(entry.get("architecture"))
    reasoning = _mapping(entry.get("reasoning"))

    # Kimi's coding-plan listing states its capabilities under NATIVE keys, so
    # these reads are gated on the provider: every other provider answers
    # through the OpenRouter/DeepSeek keys it already had.
    #
    # ``think_efforts.default_effort`` is deliberately NOT carried into
    # ``reasoning_default_effort``. The sources DISAGREE about the default: the
    # vendor's API doc (https://platform.kimi.ai/docs/guide/use-reasoning-effort)
    # states ``max``, the coding-plan listing states ``high``, and repeated
    # measurements against ``api.kimi.com/coding/v1/chat/completions`` on
    # ``k3.1-pro`` do not settle it -- one run put omission at the BOTTOM of the
    # ladder (low 16 / max 49 / omitted 116) and another BETWEEN the rungs
    # (low 21 / max 148 / omitted 54). Seeding either stated default is
    # therefore a guess that can move the depth every untouched turn runs at,
    # so auto stays "omit the key": that is today's behaviour and the only
    # choice that asserts nothing.
    kimi = provider_id == "kimi"
    if kimi:
        kimi_images = _stated_bool(entry.get("supports_image_in"))
        kimi_reasoning = _stated_bool(entry.get("supports_reasoning"))
        # Kimi spells the ladder ``think_efforts.valid_efforts``; the normalising
        # rules (sort, dedup, unknown words) stay in ``_effort_ladder``.
        effort_ladder = _effort_ladder(_mapping(entry.get("think_efforts")).get("valid_efforts"))
    else:
        kimi_images = None
        kimi_reasoning = None
        effort_ladder = _effort_ladder(
            reasoning.get("supported_efforts"), preserve_empty=provider_id == "deepseek"
        )

    # Capability statements are three-state throughout: a stated boolean is
    # kept — a stated ``false`` is a denial the registry may not overrule — and
    # an absent key stays ``None`` so the caller can defer to the registry.
    if kimi:
        supports_images = kimi_images
        reasoning_capability = kimi_reasoning
    elif provider_id == "deepseek":
        # DeepSeek's live wire has been seen to state ``supports_images``
        # directly; a non-boolean/absent value defers to the modality arrays.
        stated_images = _stated_bool(entry.get("supports_images"))
        supports_images = (
            stated_images if stated_images is not None else _has_image_input(architecture)
        )
        reasoning_capability = _stated_bool(entry.get("reasoning"))
    else:
        # Every other wire states image input as modality arrays; none states a
        # reasoning boolean, so that capability stays unstated for the merge.
        supports_images = _has_image_input(architecture)
        reasoning_capability = None

    if provider_id == "together":
        # Together AI's /v1/models quotes pricing.input / pricing.output already
        # denominated in USD per 1M tokens (not per-token like OpenRouter's
        # pricing.prompt / pricing.completion).
        input_price = _positive_float(pricing.get("input")) or _per_million(pricing.get("prompt"))
        output_price = _positive_float(pricing.get("output")) or _per_million(
            pricing.get("completion")
        )
        cache_read_price = (
            _positive_float(pricing.get("cached_input"))
            or _positive_float(pricing.get("cache_read"))
            or _per_million(pricing.get("input_cache_read"))
        )
    else:
        input_price = _per_million(pricing.get("prompt"))
        output_price = _per_million(pricing.get("completion"))
        cache_read_price = _per_million(pricing.get("input_cache_read"))
    row = DiscoveredModel(
        id=model_id,
        name=_first_str(entry.get("name"), entry.get("display_name")),
        # OpenRouter also publishes ``input_cache_write_1h`` for the one-hour
        # Anthropic tier; the five-minute rate is the one every write is billed
        # at unless a caller asks otherwise, so that is the one carried.
        cache_write_price=_per_million(pricing.get("input_cache_write")),
        context_window=_first_positive_int(
            entry.get("context_length"),
            entry.get("context_window"),
            entry.get("max_model_len"),
            entry.get("max_context_length"),
            top_provider.get("context_length"),
        ),
        max_tokens=_first_positive_int(
            entry.get("max_tokens"),
            entry.get("max_output_tokens"),
            entry.get("max_completion_tokens"),
            top_provider.get("max_completion_tokens"),
        ),
        input_price=input_price,
        output_price=output_price,
        # BOTH legs, and only when the wire wrote a zero in each. A half-stated
        # row (``prompt: 0`` beside a priced ``completion``) is a model you pay
        # for, and calling it free would understate it by the whole output bill.
        # The modality gate is the same guard one level up: a zero per TOKEN is
        # only a whole price for a model that bills in tokens (see
        # :func:`_bills_in_tokens`).
        # A router is never free, whichever way its listing spells the
        # non-price. The ``routed`` test below claims the row first, so a
        # meta-route quoting ``"0"`` — which is what Radient's listing does
        # for ``auto`` today — drops out of this expression rather than
        # advertising a frontier-model dispatch as costing nothing.
        free=(
            not _is_meta_route(model_id, provider_id, pricing)
            and _stated_zero_price(pricing.get("prompt"))
            and _stated_zero_price(pricing.get("completion"))
            and _bills_in_tokens(architecture)
        ),
        routed=_is_meta_route(model_id, provider_id, pricing),
        cache_read_price=cache_read_price,
        supports_images=supports_images,
        # The audio sibling of the read above: same encodings, same three-state
        # discipline. No DeepSeek carve here — no wire in the tree states an
        # audio-support boolean today, so there is nothing to read; if one
        # starts to, it earns the same carve the image flags have.
        supports_audio_input=_has_audio_input(architecture),
        supports_tools=(
            _stated_bool(entry.get("supports_tools")) if provider_id == "deepseek" else None
        ),
        reasoning=reasoning_capability,
        # A priced cache-read leg is the only machine-readable evidence of prompt
        # caching in these listings; there is no capability flag for it.
        supports_prompt_cache=cache_read_price > 0,
        # The router's own statement about which efforts it accepts for this
        # model, which is the thing that returns 400 when we get it wrong. Only
        # the OpenAI-compatible AGGREGATORS publish it (`_row_from_gemini_entry`
        # and `_fetch_anthropic` are untouched: neither wire carries the field),
        # and it overrules `model.effort`'s table because that table is
        # second-hand by construction and its one extrapolating arm — one
        # transcribed `gpt-5.4` ladder applied to every `gpt-[5-9]` id — is
        # measurably wrong 34 times in BOTH directions against this listing.
        reasoning_efforts=effort_ladder,
        # Only the aggregator wires state a default here. Kimi states one under
        # ``think_efforts.default_effort`` and it is DELIBERATELY not read: it
        # disagrees with the vendor's documented default and with measured
        # omission, and none of the three is settled (see the block above).
        reasoning_default_effort=_effort_default(reasoning.get("default_effort"), effort_ladder),
    )
    if provider_id != "deepseek":
        return row
    # DeepSeek's live /models currently omits all of these. Only PRESENT,
    # valid fields in the established compatibility schema can replace docs.
    fields = [name for name in ("context_window", "max_tokens") if getattr(row, name) > 0]
    for wire, name in (
        ("prompt", "input_price"),
        ("completion", "output_price"),
        ("input_cache_read", "cache_read_price"),
        ("input_cache_write", "cache_write_price"),
    ):
        if _per_million(pricing.get(wire)) > 0 or _stated_zero_price(pricing.get(wire)):
            fields.append(name)
    cache_support = _stated_bool(entry.get("supports_prompt_cache"))
    if cache_support is not None:
        fields.append("supports_prompt_cache")
        row = dataclasses.replace(row, supports_prompt_cache=cache_support)
    return dataclasses.replace(row, authoritative_fields=tuple(fields))


def _serves_account_scoped_catalogue(
    provider_id: str,
    *,
    is_oauth: bool,
    api_key: str | None,
    account_id: str | None,
) -> bool:
    """Whether a listing for ``provider_id`` is ChatGPT's account-scoped one.

    ONE predicate, read by all three places that need the answer: the
    transport that chooses the endpoint, the cache key that isolates the
    document, and the merge that decides whether the listing may prune
    registry ids. They used to be spelled separately and disagreed — the
    prune test omitted ``account_id`` and keyed off the credential-storage id
    rather than the provider actually fetched, so the weakest of the three
    was the only destructive one. An OAuth run with no account scope then
    read the shared API-KEY cache document (``_cache_key`` degrades to the
    unscoped name without an account id) and pruned the registry against a
    listing written under a different credential, taking 11 shipped OpenAI
    ids down to 1 with no request issued. A pre-change document parses
    cleanly too, so an upgrade hit the same path.

    Authority is therefore defined once, by the conditions under which the
    account-scoped request is actually issuable, and every site derives from
    it instead of restating it.
    """
    return bool(
        is_oauth and provider_id in OPENAI_OAUTH_PROVIDERS and api_key and account_id,
    )


def _row_from_openai_codex_entry(entry: Mapping[str, object]) -> DiscoveredModel | None:
    """One selectable model from ChatGPT's account-scoped Codex catalogue.

    This is deliberately separate from the public OpenAI-compatible shape:
    Codex addresses a model by ``slug`` and places modalities at the top level.

    Both the id and the visibility test are deliberately permissive, because
    this listing is now allowed to PRUNE the registry: a schema change at an
    endpoint nobody here controls used to cost "no new models" and would
    otherwise cost the whole OpenAI picker. So ``id`` is accepted as a
    fallback spelling of ``slug`` (as in the public shape), and a row is
    dropped only for a visibility value KNOWN to mean hidden. An unrecognised
    value leaves the row listed: showing one internal helper model is a far
    smaller harm than dropping every row and emptying the picker.
    """
    visibility = _first_str(entry.get("visibility")).casefold()
    if visibility in _OPENAI_CODEX_HIDDEN_VISIBILITY:
        return None
    model_id = _first_str(entry.get("slug")) or _first_str(entry.get("id"))
    if not model_id:
        return None
    return DiscoveredModel(
        id=model_id,
        name=_first_str(entry.get("display_name")),
        context_window=_first_positive_int(
            entry.get("max_context_window"),
            entry.get("context_window"),
        ),
        default_context_window=_positive_int(entry.get("context_window")) or None,
        max_context_window=_positive_int(entry.get("max_context_window")) or None,
        max_tokens=_first_positive_int(
            entry.get("max_tokens"),
            entry.get("max_output_tokens"),
        ),
        supports_images=_has_image_input({"input_modalities": entry.get("input_modalities")}),
    )


def _fetch_openai_oauth(ctx: _FetchContext) -> list[DiscoveredModel] | None:
    """The current ChatGPT/Codex models available to one logged-in account."""
    if not ctx.api_key or not ctx.account_id:
        # The account header is part of the authorization boundary. A token
        # without it cannot safely ask which workspace's models are available.
        return None
    body = _get_json(
        ctx,
        OPENAI_CHATGPT_MODELS_URL,
        headers={
            "Accept": "application/json",
            "Authorization": f"Bearer {ctx.api_key}",
            "ChatGPT-Account-ID": ctx.account_id,
        },
        params={"client_version": OPENAI_MODELS_CLIENT_VERSION},
    )
    if body is None:
        return None
    entries = _entry_list(body, "models")
    if entries is None:
        return None
    rows = [row for row in (_row_from_openai_codex_entry(e) for e in entries) if row is not None]
    if not rows:
        # A 200 that yields nothing selectable is indistinguishable from "this
        # account has no models" at the call site, and the two have very
        # different remedies. The pinned client version is the likeliest cause
        # of a filtered catalogue, so it is named here: without it, a listing
        # filtered by a version this package pins is invisible in the logs.
        logger.warning(
            "openai model listing at %s returned %d entries but no selectable "
            "models (client_version=%s); keeping the bundled catalogue",
            OPENAI_CHATGPT_MODELS_URL,
            len(entries),
            OPENAI_MODELS_CLIENT_VERSION,
        )
    return rows


def _row_from_meta_muse_entry(entry: Mapping[str, object]) -> DiscoveredModel | None:
    """Project the ACTUAL authenticated metadata['muse-code'] dialect.

    Observed 2026-10-12 on /muse-code/models with a device-minted subscription
    key. Full is offered only through this listing, never a marketing alias.
    Contributor routes are not silently enrolled: they have separate terms
    and stay out of this subscription-only integration.
    """
    model_id = _first_str(entry.get("id"))
    if not model_id.startswith("muse-") or model_id.endswith("-contributor"):
        return None
    metadata = _mapping(_mapping(entry.get("metadata")).get("muse-code"))
    if metadata.get("is_hidden") is not False:
        return None
    modalities = _mapping(metadata.get("modalities"))
    output = modalities.get("output")
    if not isinstance(output, list) or "text" not in output:
        return None
    row = _row_from_openai_entry(entry, "meta-muse")
    if row is None:
        return None
    limits = _mapping(metadata.get("limit"))
    variants = _mapping(metadata.get("variants"))
    efforts = tuple(
        level for level in ("minimal", "low", "medium", "high", "xhigh", "max") if level in variants
    )
    inputs = modalities.get("input")
    return dataclasses.replace(
        row,
        name=_first_str(metadata.get("name"), entry.get("name"))
        or model_id.removeprefix("muse-").replace("-", " ").title(),
        family=_first_str(metadata.get("family")) or None,
        release_date=_first_str(metadata.get("release_date")) or None,
        modalities={
            key: [item for item in value if isinstance(item, str)]
            for key, value in modalities.items()
            if key in ("input", "output") and isinstance(value, list)
        },
        variants={level: dict(_mapping(variants[level])) for level in efforts},
        context_window=_positive_int(limits.get("context")),
        max_tokens=_positive_int(limits.get("output")),
        supports_images=isinstance(inputs, list) and "image" in inputs,
        supports_tools=_stated_bool(metadata.get("tool_call")),
        reasoning=_stated_bool(metadata.get("reasoning")),
        reasoning_efforts=efforts,
        authoritative_fields=(
            "context_window",
            "max_tokens",
            "supports_images",
            "supports_tools",
            "reasoning",
            "reasoning_efforts",
        ),
    )


def _fetch_openai_compat(ctx: _FetchContext) -> list[DiscoveredModel] | None:
    """The provider's model catalogue, including subscription-only routes."""
    if ctx.provider_id == "meta-muse":
        if not ctx.api_key or not ctx.is_oauth:
            # Never ask a public/PAYG catalogue and call it plan availability.
            return None
        body = _get_json(
            ctx,
            f"{ctx.base_url.removesuffix('/v1')}/muse-code/models",
            headers={
                "Accept": "application/json",
                "Authorization": f"Bearer {ctx.api_key}",
                "x-api-version": "1.0.0",
            },
            params={},
        )
        if body is None:
            return None
        entries = _entry_list(body, "data", "models")
        if entries is None:
            return None
        rows = [row for entry in entries if (row := _row_from_meta_muse_entry(entry)) is not None]
        # All-junk is an outage, not an authoritative empty subscription.
        recognized = any(
            isinstance(_mapping(entry.get("metadata")).get("muse-code"), Mapping)
            for entry in entries
        )
        return rows if rows or not entries or recognized else None
    if _serves_account_scoped_catalogue(
        ctx.provider_id,
        is_oauth=ctx.is_oauth,
        api_key=ctx.api_key,
        account_id=ctx.account_id,
    ):
        return _fetch_openai_oauth(ctx)
    if ctx.is_oauth and ctx.provider_id in OPENAI_OAUTH_PROVIDERS:
        # An OAuth token for these providers cannot be spent on
        # ``api.openai.com/v1/models`` (it rejects subscription credentials),
        # and without an account scope the Codex catalogue is not askable
        # either. Falling through to the generic wire would spend the token on
        # a request that answers 401 and read as a listing outage; saying "no
        # listing" keeps the bundled catalogue and issues no request.
        return None

    headers = {"Accept": "application/json"}
    if ctx.api_key:
        # Bearer serves both API keys and OAuth access tokens on this wire, so
        # ``is_oauth`` needs no branch here; Anthropic is the wire that differs.
        headers["Authorization"] = f"Bearer {ctx.api_key}"
    if ctx.provider_id in ("radient", "radient-key") or is_radient_url(ctx.base_url):
        headers.update(radient_client_headers())
    body = _get_json(ctx, f"{ctx.base_url}/models", headers=headers, params={})
    if body is None:
        return None
    entries = _entry_list(body, "data", "models")
    if entries is None:
        return None
    if ctx.provider_id == "together":
        # Together's /v1/models mixes chat, embedding, image, rerank, audio,
        # moderation, and raw completion ("language") models in one array. Keep
        # explicit "chat" entries (and entries that omit or leave "type" blank
        # for stub safety), while rejecting non-string type fields.
        entries = [
            entry
            for entry in entries
            if (raw_type := entry.get("type")) is None
            or (isinstance(raw_type, str) and raw_type.strip().casefold() in ("", "chat"))
        ]
    # The provider is threaded in because the ROUTER-id fallback in
    # ``_is_meta_route`` is only valid for an aggregator: this same parser
    # serves every ``openai-compat`` provider, and on Ollama the listing is the
    # user's own filesystem (see R1).
    parsed = (_row_from_openai_entry(entry, ctx.provider_id) for entry in entries)
    rows = [row for row in parsed if row is not None]
    # A native listing may remove models, but filtering [null] or [{}] must
    # not authorize an empty inventory. Preserve the established envelope and
    # partial-row tolerance: usable rows still count, only ALL-junk is outage.
    if ctx.provider_id == "deepseek" and not rows and _raw_entry_list(body, "data", "models"):
        return None
    if ctx.provider_id == "meta":
        rows = [row for row in rows if is_meta_payg_chat_model_id(row.id)]
    return rows


#: xAI's Grok CLI catalogue, the one xAI surface that publishes per-model
#: reasoning metadata. ``api.x.ai/v1/models`` lists the subscription's real ids
#: (12 on 2026-12-31, the image/video products included) with NO capability
#: fields, while this proxy answers four entries (grok-4.7, grok-4.7-build-fast,
#: grok-4.6, grok-4.5) each carrying ``supports_reasoning_effort``,
#: ``reasoning_effort`` and a ``reasoning_efforts`` option list
#: (``[{"id": "xhigh", "value": "xhigh", "label": ..., "default": false}, ...]``).
#: Neither list is enough alone: the proxy is the capability source, api.x.ai is
#: the availability source. Do NOT chat through the proxy — its chat endpoint
#: demands a Grok CLI version header; this read only learns metadata, and the
#: app keeps talking to api.x.ai/v1.
XAI_GROK_CLI_CATALOGUE_URL = "https://cli-chat-proxy.grok.com/v1/models"
XAI_GROK_CLI_TOKEN_HEADER = "X-XAI-Token-Auth"
XAI_GROK_CLI_TOKEN_AUTH = "xai-grok-cli"


def _xai_effort_metadata(
    entry: Mapping[str, object],
) -> tuple[tuple[str, ...], str | None] | None:
    """``(ladder, default)`` from one Grok CLI catalogue entry, or ``None``.

    A rung is read off the option's ``value`` (falling back to ``id``) and the
    default off whichever option is flagged ``"default": true``; the top-level
    ``reasoning_effort`` is the same fact spelled once more and answers when
    nothing is flagged. Normalisation — ascending sort, dedup, dropping words
    outside ``EFFORT_ORDER`` — stays in :func:`_effort_ladder`, and the default
    is validated against the ladder by :func:`_effort_default`, because a
    default off its own ladder can be neither selected nor reached by cycling.
    A stated ``supports_reasoning_effort: false`` denies the knob outright.
    """
    if _stated_bool(entry.get("supports_reasoning_effort")) is False:
        return None
    raw = entry.get("reasoning_efforts")
    if not isinstance(raw, (list, tuple)):
        return None
    values: list[str] = []
    flagged: object = None
    for item in raw:
        if isinstance(item, Mapping):
            word = _first_str(item.get("value"), item.get("id"))
            if word and item.get("default") is True and flagged is None:
                flagged = word
        elif isinstance(item, str):
            word = item.strip()
        else:
            continue
        if word:
            values.append(word)
    ladder = _effort_ladder(values)
    if ladder is None:
        return None
    if flagged is None:
        flagged = entry.get("reasoning_effort")
    return ladder, _effort_default(flagged, ladder)


def _xai_grok_cli_efforts(ctx: _FetchContext) -> dict[str, tuple[tuple[str, ...], str | None]]:
    """Per-id ``(ladder, default)`` from the Grok CLI proxy, or ``{}``.

    Asked with the SUBSCRIPTION's OAuth token only: the proxy is the Grok
    subscription's CLI catalogue, while an xAI API key belongs to api.x.ai
    (which is the host the transport sends it to). Any failure — non-2xx, an
    unrecognised envelope, a timeout — answers ``{}`` and every api.x.ai row
    keeps its unstated ladder, so the offline table answers exactly as before.
    """
    if not ctx.api_key:
        return {}
    try:
        body = _get_json(
            ctx,
            XAI_GROK_CLI_CATALOGUE_URL,
            headers={
                "Accept": "application/json",
                "Authorization": f"Bearer {ctx.api_key}",
                XAI_GROK_CLI_TOKEN_HEADER: XAI_GROK_CLI_TOKEN_AUTH,
            },
            params={},
        )
    except Exception as exc:  # noqa: BLE001 — metadata must never sink the listing
        # A timeout or connection error on the second request would otherwise
        # propagate to `fetch_models`, which treats ANY transport exception as
        # "no listing" and discards the api.x.ai rows already in hand. The
        # overlay is a display dial; losing it costs the table's answer only.
        logger.debug("grok cli effort catalogue unavailable: %s", exc)
        return {}
    if body is None:
        return {}
    entries = _entry_list(body, "data", "models")
    if entries is None:
        return {}
    efforts: dict[str, tuple[tuple[str, ...], str | None]] = {}
    for entry in entries:
        model_id = _first_str(entry.get("id"))
        metadata = _xai_effort_metadata(entry)
        if model_id and metadata is not None:
            efforts[model_id] = metadata
    return efforts


def _fetch_xai(ctx: _FetchContext) -> list[DiscoveredModel] | None:
    """api.x.ai's availability ids with the Grok CLI's effort metadata overlaid.

    The subscription listing is the INVENTORY — every id the credential can use,
    exactly what the generic wire already returned (the twelve ids vs the CLI
    proxy's four is why the ids are never pruned to the proxy's set). The proxy
    only enriches rows it also names; where it is silent the row keeps
    ``reasoning_efforts=None`` ("the listing said nothing"), which is what lets
    ``model.effort``'s table and models.dev answer as before. A proxy that is
    down or refuses the token costs the ladder, never the listing.
    """
    rows = _fetch_openai_compat(ctx)
    if rows is None or not ctx.is_oauth:
        return rows
    efforts = _xai_grok_cli_efforts(ctx)
    if not efforts:
        return rows
    overlaid: list[DiscoveredModel] = []
    for row in rows:
        metadata = efforts.get(row.id)
        if metadata is None:
            overlaid.append(row)
            continue
        ladder, default = metadata
        overlaid.append(
            dataclasses.replace(row, reasoning_efforts=ladder, reasoning_default_effort=default)
        )
    return overlaid


#: The Muse text families the PAYG ``meta`` provider can chat with.
_META_PAYG_CHAT_FAMILIES = ("muse-ember-", "muse-spark-", "muse-wonder-")


def is_meta_payg_chat_model_id(model_id: str) -> bool:
    """Whether Meta's ``GET /v1/models`` id is a chat model ``meta`` may offer.

    The listing (verified 2026-12-09 on a Model API team key) returns bare ids
    with NO capability metadata, and it mixes in products this provider must
    not offer: ``muse-image-1.0`` (image output), ``muse-voice-transcribe-1.0``
    (speech-to-text), ``sam-3.1`` (segmentation) and the Contributor-mode
    variants (``muse-spark-1.3-contributor``), which license the user's prompts
    and outputs for training Meta models -- a term nobody should accept by
    picking a row in ``/model``. So the rule is an allowlist of the three text
    families minus ``-contributor``, never "everything Meta lists".
    """
    lowered = model_id.strip().casefold()
    return lowered.startswith(_META_PAYG_CHAT_FAMILIES) and not lowered.endswith("-contributor")


def _anthropic_models_url(base_url: str) -> str:
    """``/v1/models`` under ``base_url``, without doubling an existing ``/v1``.

    The registry stores Anthropic's base as the bare host because the wire client
    appends ``/v1`` itself, but a user override or a proxy may already include
    it, and ``/v1/v1/models`` 404s.
    """
    if base_url.endswith("/v1"):
        return f"{base_url}/models"
    return f"{base_url}/v1/models"


def _capability_supported(capabilities: Mapping[str, object], name: str) -> bool | None:
    """What Anthropic's ``capabilities`` object says about ``name``, or ``None``.

    Each capability is an OBJECT with its own ``supported`` boolean rather than a
    bare flag (``{"image_input": {"supported": true}}``), because several of them
    carry sub-variants alongside it (``thinking`` lists ``adaptive``/``enabled``,
    ``effort`` lists five tiers). Reading the object's truthiness instead would
    report every listed capability as supported, including the ones explicitly
    marked ``false``.

    All three answers are distinct and all three occur on this wire: the live
    listing marks ``effort.xhigh`` supported on Opus 4.8 and NOT supported on
    Sonnet 4.6, while an older API version omits ``capabilities`` entirely. A
    stated ``false`` overrules the registry; an absent one lets the registry
    answer, so a terse wire cannot downgrade a vision model to text-only.
    """
    return _stated_bool(_mapping(capabilities.get(name)).get("supported"))


def _fetch_bedrock(ctx: _FetchContext) -> list[DiscoveredModel] | None:
    """Amazon Bedrock listing; lazy so botocore loads only when Bedrock lists."""
    from local_operator.providers.bedrock.discovery import fetch

    return fetch(ctx)


def _fetch_anthropic(ctx: _FetchContext) -> list[DiscoveredModel] | None:
    """Anthropic's listing: ids, display names, limits and capabilities.

    The response carries ``max_input_tokens`` (the context window),
    ``max_tokens`` (the output cap) and a ``capabilities`` object per model —
    verified against ``api.anthropic.com/v1/models`` on 2026-08-07, which reported
    1,000,000 / 128,000 for ``claude-opus-5`` while the shipped registry's family
    floor said 200,000. Reading them here is the only way a model released after a
    release of this package gets its real window, and the window is what the
    compaction threshold is derived from.

    Prices are still absent from this listing and are NOT invented: a zero price
    means "unknown" downstream, and the merge restores whatever the registry knows.
    The limits are equally optional — a proxy, an older API version or a future
    schema change may omit them — so each field falls through to ``0`` and lets
    :func:`merge_models` supply the bundled number rather than zeroing the one the
    session runs on.
    """
    headers = {"anthropic-version": ANTHROPIC_VERSION, "Accept": "application/json"}
    if ctx.is_oauth:
        # An OAuth access token sent as ``x-api-key`` is rejected with a 401, and
        # an API key sent as a bearer likewise: the two schemes are not
        # interchangeable, so the caller's ``is_oauth`` has to decide.
        headers["Authorization"] = f"Bearer {ctx.api_key or ''}"
        headers["anthropic-beta"] = ANTHROPIC_OAUTH_BETA
    elif ctx.api_key:
        headers["x-api-key"] = ctx.api_key

    body = _get_json(
        ctx,
        _anthropic_models_url(ctx.base_url),
        headers=headers,
        # The default page is 20 models, which already truncates the catalogue.
        # 1000 is the documented maximum and fits every release in one page, so
        # this endpoint needs no pagination loop.
        params={"limit": 1000},
    )
    if body is None:
        return None
    entries = _entry_list(body, "data")
    if entries is None:
        return None

    rows: list[DiscoveredModel] = []
    for entry in entries:
        model_id = _first_str(entry.get("id"))
        if not model_id:
            continue
        capabilities = _mapping(entry.get("capabilities"))
        rows.append(
            DiscoveredModel(
                id=model_id,
                name=_first_str(entry.get("display_name")),
                context_window=_positive_int(entry.get("max_input_tokens")),
                max_tokens=_positive_int(entry.get("max_tokens")),
                supports_images=_capability_supported(capabilities, "image_input"),
            )
        )
    return rows


def _row_from_gemini_entry(entry: Mapping[str, object]) -> DiscoveredModel | None:
    """One Gemini entry, or ``None`` when it is not a chat model.

    Ids arrive as the resource path ``models/gemini-2.5-pro`` while every other
    part of the system uses the bare id, so the prefix is stripped here rather
    than at each call site.

    The capability filter is deliberately strict: an entry that does not
    advertise ``generateContent`` is dropped, including one that omits the field.
    This listing is dominated by embedding and token-counting models, and
    offering one in the picker yields a model that 400s on every message -- a
    worse outcome than omitting a model whose capabilities the API declined to
    state.
    """
    resource = _first_str(entry.get("name"))
    if not resource:
        return None
    model_id = resource.split("/", 1)[1] if resource.startswith("models/") else resource
    if not model_id:
        return None
    methods = entry.get("supportedGenerationMethods")
    if not isinstance(methods, (list, tuple)) or "generateContent" not in methods:
        return None
    return DiscoveredModel(
        id=model_id,
        name=_first_str(entry.get("displayName")),
        context_window=_positive_int(entry.get("inputTokenLimit")),
        max_tokens=_positive_int(entry.get("outputTokenLimit")),
    )


def _fetch_gemini(ctx: _FetchContext) -> list[DiscoveredModel] | None:
    """Google's paginated listing, filtered to models that can generate text."""
    if not ctx.api_key:
        # Gemini authenticates the listing with a query parameter, so a keyless
        # request is a guaranteed 403. Skipping it keeps the picker responsive for
        # a provider the user has not logged into.
        return None

    url = f"{ctx.base_url}/{GEMINI_API_VERSION}/models"
    rows: list[DiscoveredModel] = []
    seen: set[str] = set()
    page_token = ""
    # ``ctx.timeout`` is a PER-REQUEST ceiling, but this is the only transport that
    # issues more than one request: at the documented 10 s ceiling, a
    # slow-but-alive endpoint handing back a fresh ``nextPageToken`` each time
    # cost 25 x 10 s = 250 s for ONE `resolve_model_info()` -- measured with a stub
    # that always paginates. That call is on the synchronous session-start path and
    # on the TUI's `_cost_for`, so the whole run has to share one ceiling: the
    # deadline is taken once here and each page gets only what is left of it.
    deadline = time.monotonic() + ctx.timeout
    for _ in range(GEMINI_MAX_PAGES):
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            # Same choice as a failed page below, for the same reason: the pages
            # that did arrive are not the catalogue, and passing them off as one
            # silently deletes every model on the pages that did not.
            logger.debug(
                "%s model listing exceeded its %.1fs budget after %d models",
                ctx.provider_id,
                ctx.timeout,
                len(rows),
            )
            return None
        params: dict[str, str | int] = {"key": ctx.api_key, "pageSize": 100}
        if page_token:
            params["pageToken"] = page_token
        body = _get_json(
            ctx,
            url,
            headers={"Accept": "application/json"},
            params=params,
            timeout=remaining,
        )
        if body is None:
            # A failure part-way through pagination fails the WHOLE listing.
            # Returning the pages that did arrive would present a truncated
            # catalogue as authoritative, and the merge cannot tell the
            # difference: a model the user runs today would simply vanish.
            return None
        page = _mapping(body)
        entries = _entry_list(page, "models")
        if entries is None:
            return None
        for entry in entries:
            row = _row_from_gemini_entry(entry)
            if row is not None and row.id not in seen:
                seen.add(row.id)
                rows.append(row)
        next_token = _first_str(page.get("nextPageToken"))
        if not next_token or next_token == page_token:
            # An unchanged token means the server is not advancing. Continuing
            # would re-request the same page until the cap, spending 25 round
            # trips to collect one page of models.
            break
        page_token = next_token
    return rows


def _row_from_vertex_entry(entry: Mapping[str, object]) -> DiscoveredModel | None:
    """One Vertex AI ``publisherModels`` entry, or ``None`` if not a chat Gemini model.

    Vertex AI returns resource names like ``publishers/google/models/gemini-4-neon``
    (optionally suffixed with ``@<version>``) and mixes chat Gemini models with
    embeddings, TTS, image generation, live audio, Imagen, Veo, and analytics
    models. Keep bare ``gemini-*`` generation ids and drop non-chat families so
    the picker offers only selectable chat/multimodal models; metadata and prices
    are layered from ``models.dev`` / the static registry downstream.
    """
    resource = _first_str(entry.get("name"))
    if not resource:
        return None
    if resource.startswith(_VERTEX_PUBLISHER_PREFIX):
        model_id = resource[len(_VERTEX_PUBLISHER_PREFIX) :]
    elif "/" in resource:
        model_id = resource.rsplit("/", 1)[1]
    else:
        model_id = resource
    # Strip any version qualifier (e.g. ``gemini-2.5-pro@default`` -> ``gemini-2.5-pro``).
    if "@" in model_id:
        model_id = model_id.split("@", 1)[0]
    model_id = model_id.strip()
    if not model_id:
        return None
    lowered = model_id.lower()
    if not lowered.startswith("gemini-"):
        return None
    if any(token in lowered for token in _VERTEX_NON_CHAT_TOKENS):
        return None
    return DiscoveredModel(id=model_id)


def _fetch_vertex(ctx: _FetchContext) -> list[DiscoveredModel] | None:
    """Vertex AI's paginated publisher catalogue, filtered to chat Gemini models.

    OAuth and service-account tokens authenticate with ``Authorization: Bearer``
    and require ``x-goog-user-project`` (without a quota project Google returns
    HTTP 403). API keys send ``x-goog-api-key``; if an express/restricted key
    is rejected (401/403), returning ``None`` degrades cleanly to the static
    registry + ``models.dev`` enrichment without surfacing a picker error.
    """
    if not ctx.api_key:
        return None

    url = f"{ctx.base_url}/{VERTEX_API_VERSION}/publishers/google/models"
    headers: dict[str, str] = {"Accept": "application/json"}
    if ctx.is_oauth:
        headers["Authorization"] = f"Bearer {ctx.api_key}"
        project_id = (
            (ctx.account_id or "").strip()
            or (os.environ.get("GOOGLE_CLOUD_PROJECT") or "").strip()
            or (os.environ.get("VERTEX_PROJECT") or "").strip()
        )
        if project_id:
            headers["x-goog-user-project"] = project_id
    else:
        headers["x-goog-api-key"] = ctx.api_key

    rows: list[DiscoveredModel] = []
    seen: set[str] = set()
    page_token = ""
    deadline = time.monotonic() + ctx.timeout
    for _ in range(GEMINI_MAX_PAGES):
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            logger.debug(
                "%s model listing exceeded its %.1fs budget after %d models",
                ctx.provider_id,
                ctx.timeout,
                len(rows),
            )
            return None
        params: dict[str, str | int] = {"pageSize": 100}
        if page_token:
            params["pageToken"] = page_token
        body = _get_json(
            ctx,
            url,
            headers=headers,
            params=params,
            timeout=remaining,
        )
        if body is None:
            return None
        page = _mapping(body)
        entries = _entry_list(page, "publisherModels")
        if entries is None:
            return None
        for entry in entries:
            row = _row_from_vertex_entry(entry)
            if row is not None and row.id not in seen:
                seen.add(row.id)
                rows.append(row)
        next_token = _first_str(page.get("nextPageToken"))
        if not next_token or next_token == page_token:
            break
        page_token = next_token
    return rows


_Transport = Callable[[_FetchContext], list[DiscoveredModel] | None]

#: One transport per wire shape, because the wire -- not the vendor -- decides
#: how a listing is requested and parsed. Keying on ``wire`` rather than on
#: provider ids means a provider added to ``PROVIDER_REGISTRY`` later is
#: discoverable without editing this module, which is the failure mode a
#: hardcoded id list has: the newest provider is always the one that silently
#: gets no listing.
_WIRE_TRANSPORTS: dict[WireFormat, _Transport | None] = {
    # openai, openai-device, kimi, xai, xai-oauth, deepseek, mistral, ollama,
    # openrouter, radient and alibaba all expose OpenAI's ``/models``.
    "openai-compat": _fetch_openai_compat,
    # Anthropic's listing has its own envelope and its own auth scheme.
    "anthropic": _fetch_anthropic,
    # Gemini paginates and authenticates by query parameter.
    "google": _fetch_gemini,
    # The mock wire has no server behind it, so there is nothing to list and a
    # request would have nowhere to go; its registry rows are the whole truth.
    "mock": None,
    # Amazon Bedrock: the endpoint is per Region and derived from the
    # credential (a connection descriptor), so it has no base_url; the
    # transport signs ListInferenceProfiles/ListFoundationModels itself.
    "bedrock": _fetch_bedrock,
}

#: Per-canonical-provider transport overrides for providers that share a chat
#: wire format (``google``) yet expose a distinct model-listing endpoint.
#: Vertex AI lists ``/v1beta1/publishers/google/models`` with Bearer + quota
#: project headers instead of AI Studio's ``/v1beta/models?key=``.
_PROVIDER_TRANSPORTS: dict[str, _Transport] = {
    "google-vertex": _fetch_vertex,
    # xAI, and its ``xai-oauth`` login flavour (which stores under ``xai``, so
    # both resolve to this key): the generic OpenAI-compatible read cannot see
    # effort metadata, so this layers api.x.ai's inventory with the Grok CLI
    # proxy's ladders.
    "xai": _fetch_xai,
}

#: Providers that carry a ``base_url`` for inference (so wire clients know
#: where to post) yet expose no uniform ``/models`` GET listing endpoint.
#: Kept as a named constant derived into :data:`NO_LISTING_PROVIDERS`.
_UNLISTABLE_PROVIDERS: frozenset[str] = frozenset(
    {
        # Google AI Ultra uses a fixed subscription model catalogue over the
        # Interactions wire and exposes no /models GET listing endpoint.
        "google-ai-ultra",
    }
)


def _build_transports() -> dict[str, _Transport | None]:
    """Provider id to transport, derived from the registry at import time.

    A provider with no ``base_url`` maps to ``None`` unless local setup supplies
    its endpoint at runtime: an unconfigured generic server is not permanently
    unlistable. Providers in :data:`_UNLISTABLE_PROVIDERS` map to ``None``, and
    :data:`_PROVIDER_TRANSPORTS` overrides the wire default when a vendor shares
    an inference wire with a different listing API (e.g. Vertex AI vs AI Studio).
    """
    transports: dict[str, _Transport | None] = {}
    for definition in PROVIDER_REGISTRY:
        if definition.wire == "bedrock":
            # Credential-brokered with a per-Region endpoint: listable with no
            # base_url, because the descriptor carries the Region.
            transports[definition.id] = _WIRE_TRANSPORTS.get(definition.wire)
            continue
        if definition.id in _UNLISTABLE_PROVIDERS or (
            not definition.base_url and not definition.local_setup
        ):
            transports[definition.id] = None
            continue
        canonical = credential_provider_id(definition.id)
        if canonical in _PROVIDER_TRANSPORTS:
            transports[definition.id] = _PROVIDER_TRANSPORTS[canonical]
        else:
            transports[definition.id] = _WIRE_TRANSPORTS.get(definition.wire)
    return transports


_TRANSPORTS: dict[str, _Transport | None] = _build_transports()

#: Providers that cannot be listed at all, exposed so a UI can say so without
#: first attempting a request that is guaranteed to fail.
NO_LISTING_PROVIDERS: frozenset[str] = frozenset(
    provider_id for provider_id, transport in _TRANSPORTS.items() if transport is None
)


def _static_rows(provider_id: str) -> dict[str, ModelInfo]:
    """The registry's rows for ``provider_id``, resolving credential aliases.

    ``xai-oauth`` and ``openai-device`` are login flavours of ``xai`` and
    ``openai``, not separate catalogues, and ``store_credentials_as`` is the
    registry's own statement of that. Without following it they would come back
    with no static rows and lose every bundled price and window -- the exact
    regression this module is meant to prevent.
    """
    definition = get_provider_definition(provider_id)
    if definition is None:
        return {}
    return static_models(credential_provider_id(definition.id))


def fetch_models(
    provider_id: str,
    *,
    api_key: str | None,
    is_oauth: bool = False,
    account_id: str | None = None,
    base_url: str | None = None,
    client: httpx.Client | None = None,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> list[DiscoveredModel] | None:
    """``provider_id``'s live model list, or ``None`` when it cannot be had.

    ``None`` covers every failure -- unknown provider, no listing endpoint,
    transport error, non-2xx, unparseable body -- because callers treat all of
    them identically: keep the registry. ``[]`` means the provider answered and
    listed nothing, and the two must never be conflated. An empty list is a
    positive statement that the picker should show registry rows only, whereas
    ``None`` says the question went unanswered.

    Args:
        provider_id: Registry provider id, or a legacy alias.
        api_key: API key or OAuth access token; ``None`` for keyless hosts.
        is_oauth: ``api_key`` is an OAuth access token, which changes the header
            scheme on the Anthropic wire and selects ChatGPT's Codex catalogue
            for OpenAI instead of ``api.openai.com/v1/models``.
        account_id: ChatGPT account scope required by the Codex listing. Other
            providers ignore it.
        base_url: Overrides the registry base (proxies, local gateways).
        client: Reused caller-owned HTTP client; never modified or closed here.
            Injected transports own their total-deadline contract. The default
            owned client bounds every socket read, including header/body trickles.
        timeout: Ceiling in seconds for the whole listing. Google's transport
            paginates and spends it as a single deadline. Most other transports
            issue one request, so for them it is also the per-request ceiling;
            the xAI transport issues a second GET (the Grok CLI proxy overlay)
            on the OAuth route, which the default owned client's
            ``ListingDeadlineTransport`` still bounds by this one ceiling. A
            caller-supplied ``client`` owns the deadline itself, so its two
            xAI requests can each spend up to ``timeout``.
    """
    definition = get_provider_definition(provider_id)
    transport = _TRANSPORTS.get(definition.id) if definition is not None else None
    if definition is None or transport is None:
        return None
    from local_operator.providers.local import resolve_base_url

    if definition.wire == "bedrock":
        # No base_url by design (per-Region endpoint from the credential); the
        # transport builds its own URLs. A sentinel keeps the shared path below.
        resolved_base = "bedrock"
    else:
        resolved_base = resolve_base_url(provider_id, override=base_url).rstrip("/")
    if not resolved_base:
        return None

    owned: httpx.Client | None = None
    try:
        active = client
        if active is None:
            from local_operator.model.deadline import remaining
            from local_operator.model.deadline_http import ListingDeadlineTransport

            ceiling = remaining(timeout)
            if ceiling <= 0:
                raise TimeoutError
            owned = httpx.Client(
                timeout=ceiling,
                transport=ListingDeadlineTransport(time.monotonic() + ceiling),
            )
            active = owned
        if definition.local_setup:
            from local_operator.providers.local_discovery import discover_local

            return discover_local(definition.id, resolved_base, api_key, active, timeout)
        return transport(
            _FetchContext(
                provider_id=definition.id,
                base_url=resolved_base,
                api_key=api_key,
                is_oauth=is_oauth,
                account_id=account_id,
                client=active,
                timeout=timeout,
            )
        )
    except Exception as exc:  # noqa: BLE001 - every failure degrades identically
        # Deliberately broad: transports raise httpx errors, TLS errors, JSON
        # decode errors, and whatever a provider's next schema change produces.
        # All of them mean the same thing to the caller, and a model listing must
        # never be able to abort a session.
        logger.debug("could not list %s models: %s", provider_id, exc)
        return None
    finally:
        if owned is not None:
            # Only a client this function created. Closing the caller's would
            # break the next provider in a batch.
            owned.close()


def merge_models(
    static_rows: Mapping[str, ModelInfo],
    live: list[DiscoveredModel] | None,
    *,
    include_static_only: bool = True,
) -> list[DiscoveredModel]:
    """Fold a listing into the registry without losing known per-model metadata.

    Most provider listings are incomplete entitlement snapshots, so their static
    ids remain reachable by default. A caller with an authoritative account-scoped
    catalogue can set ``include_static_only=False``: listed ids still inherit
    missing specs, but obsolete registry-only ids are not presented as available.
    Live rows always come first because providers list newest-first.
    """
    merged: list[DiscoveredModel] = []
    seen: set[str] = set()

    for row in live or []:
        if row.id in seen:
            # A listing that repeats an id (paginated gateways do) must not
            # produce two identical picker entries.
            continue
        seen.add(row.id)
        merged.append(_merge_one(row, static_rows.get(row.id)))

    if include_static_only:
        for model_id, info in static_rows.items():
            if model_id in seen:
                continue
            seen.add(model_id)
            # Static ids are retained for non-authoritative listings: gateways
            # filter by entitlement and may omit a model the user runs today.
            merged.append(_from_static(model_id, info))

    return merged


def _from_static(model_id: str, info: ModelInfo) -> DiscoveredModel:
    """A registry row as a :class:`DiscoveredModel`, sentinels normalised.

    The registry spells "unknown" as ``-1`` in some rows and ``None`` in others;
    both become ``0`` here so downstream code has one unknown-marker to check
    instead of three.

    ``supports_images`` and ``supports_audio_input`` are carried across
    unchanged, including ``None``: a bundled row that never stated a capability
    has not denied it, and this row is what a registry-only model is resolved
    from. Collapsing either to ``False`` here would hand such a model a denial
    nothing ever wrote down.
    """
    return DiscoveredModel(
        id=model_id,
        name=info.name,
        context_window=_positive_int(info.context_window),
        default_context_window=info.default_context_window,
        max_context_window=info.max_context_window,
        max_tokens=_positive_int(info.max_tokens),
        input_price=_positive_float(info.input_price),
        output_price=_positive_float(info.output_price),
        cache_read_price=_positive_float(info.cache_reads_price),
        cache_write_price=_positive_float(info.cache_writes_price),
        long_context_threshold=_positive_int(info.long_context_threshold),
        long_context_input_price=_positive_float(info.long_context_input_price),
        long_context_output_price=_positive_float(info.long_context_output_price),
        long_context_cache_read_price=_positive_float(info.long_context_cache_reads_price),
        long_context_cache_write_price=_positive_float(info.long_context_cache_writes_price),
        supports_images=_stated_bool(info.supports_images),
        supports_audio_input=_stated_bool(info.supports_audio_input),
        supports_tools=info.supports_tools,
        reasoning=info.reasoning,
        time_of_use=info.time_of_use,
        supports_prompt_cache=bool(info.supports_prompt_cache),
    )


def _merge_one(row: DiscoveredModel, info: ModelInfo | None) -> DiscoveredModel:
    """One live row reconciled with its registry twin, field by field.

    The bias is uniform: the live answer wins only where it is actually the more
    informative one. Every exception below is a bug that happened when the naive
    "live overwrites static" version shipped.
    """
    if info is None:
        # Live-only: a model the registry has never heard of, which is exactly
        # the case this module exists to surface — and exactly the case the
        # output-cap guard is FOR, since there is no bundled value to fall back
        # on and nothing else downstream re-examines the number. muse-spark
        # reaches the spec through this branch.
        sane_max = sane_listing_max_tokens(
            _positive_int(row.max_tokens), _positive_int(row.context_window)
        )
        if sane_max == row.max_tokens:
            return row
        return dataclasses.replace(row, max_tokens=sane_max)

    # Reduced BEFORE the 4096 comparison below, and before it can win over the
    # static value: an implausible live cap is a bad answer whichever branch
    # consumes it. The window used is the one this merge will actually publish,
    # so the ratio is judged against the same pair that ends up on the row.
    #
    # One coincidence worth naming: on an 8192 window a 0.9 cap (7372) reduces to
    # exactly 4096, so a reduced value can LAND ON the lying-default sentinel and
    # hand the branch below to a larger bundled cap. That outcome is correct
    # rather than merely tolerable — a hand-transcribed registry entry states the
    # model's documented maximum, which is better information than either the
    # gateway's formula or this guard's halving.
    merged_window = _positive_int(row.context_window) or _positive_int(info.context_window)
    live_max = sane_listing_max_tokens(_positive_int(row.max_tokens), merged_window)
    static_max = _positive_int(info.max_tokens)
    if live_max == LYING_MAX_TOKENS and static_max > live_max:
        # OpenAI-compat gateways hardcode 4096 in their listing regardless of the
        # model, so an exact 4096 beside a larger bundled cap is read as a
        # default rather than a limit. Believing it truncates long outputs.
        max_tokens = static_max
    else:
        max_tokens = live_max or static_max

    merged = DiscoveredModel(
        id=row.id,
        authoritative_fields=row.authoritative_fields,
        bedrock_metadata=row.bedrock_metadata,
        name=_merge_name(row.name, info.name, row.id),
        # Only a positive live window beats the registry. A listing that omits the
        # field (a lean OpenAI-compatible gateway, or an Anthropic proxy on an API
        # version predating ``max_input_tokens``) must not zero out the number auto
        # compaction derives its threshold from.
        context_window=_positive_int(row.context_window) or _positive_int(info.context_window),
        # A positive route-local answer must never borrow a public API ceiling.
        default_context_window=row.default_context_window,
        max_context_window=row.max_context_window,
        max_tokens=max_tokens,
        # A zero or absent price means "unknown", never "free": the cost display
        # prints the literal word for a genuinely free model, so letting a silent
        # listing win here would advertise a paid model as free.
        input_price=_positive_float(row.input_price) or _positive_float(info.input_price),
        output_price=_positive_float(row.output_price) or _positive_float(info.output_price),
        # The LIVE listing is the only source that can state this, and it only
        # survives when the registry does not then supply a price: the two lines
        # above fall back to the bundled numbers for a silent listing, and a row
        # that ends up quoting $3/15 must not also claim to be free. The
        # registry has no field of its own here — a bundled row cannot say
        # "free", only "priced" or "unknown".
        free=row.free
        and not (_positive_float(info.input_price) or _positive_float(info.output_price)),
        # Same shape and same reason as ``free`` above: only the LIVE listing
        # can state it (no bundled row describes a router's pricing), and it
        # does not survive a registry price. The aggregator templates carry no
        # prices, so in practice this passes straight through — but a future
        # priced row must not be able to quote $3/15 and claim to be
        # unpriceable at the same time, which is the invariant, not the
        # current data.
        routed=row.routed
        and not (_positive_float(info.input_price) or _positive_float(info.output_price)),
        cache_read_price=(
            _positive_float(row.cache_read_price) or _positive_float(info.cache_reads_price)
        ),
        cache_write_price=(
            _positive_float(row.cache_write_price) or _positive_float(info.cache_writes_price)
        ),
        long_context_threshold=(
            _positive_int(row.long_context_threshold) or _positive_int(info.long_context_threshold)
        ),
        long_context_input_price=(
            _positive_float(row.long_context_input_price)
            or _positive_float(info.long_context_input_price)
        ),
        long_context_output_price=(
            _positive_float(row.long_context_output_price)
            or _positive_float(info.long_context_output_price)
        ),
        long_context_cache_read_price=(
            _positive_float(row.long_context_cache_read_price)
            or _positive_float(info.long_context_cache_reads_price)
        ),
        long_context_cache_write_price=(
            _positive_float(row.long_context_cache_write_price)
            or _positive_float(info.long_context_cache_writes_price)
        ),
        # The provider decides its own capabilities WHEN IT SPEAKS: a stated
        # ``false`` is an answer, and OR-ing it against the registry made it
        # unreachable — every bundled Anthropic row carries
        # ``supports_images=True``, so a live ``image_input.supported: false``
        # merged back to True and a text-only model went on advertising vision.
        # A listing that says NOTHING still defers to the registry, which is what
        # keeps a terse wire from downgrading a vision model.
        supports_images=(
            row.supports_images
            if row.supports_images is not None
            else _stated_bool(info.supports_images)
        ),
        # The same contract for audio input: the provider's own statement,
        # including a ``false``, wins; only a silent row defers to the
        # registry, whose hand-transcribed ``True`` is what keeps the gpt-audio
        # family detectable on an ids-only listing.
        supports_audio_input=(
            row.supports_audio_input
            if row.supports_audio_input is not None
            else _stated_bool(info.supports_audio_input)
        ),
        # OR, not three-state: no listing in the tree states prompt caching, so
        # there is no explicit denial to respect — only silence, and silence must
        # not disable ``cache_control`` on the most expensive models we ship.
        supports_prompt_cache=bool(row.supports_prompt_cache or info.supports_prompt_cache),
        # Passed through, and that is not the no-op it reads as: this function
        # CONSTRUCTS a fresh row, so an omitted field silently defaults — the
        # exact class of bug the comments above keep recording. There is nothing
        # to merge against, because the registry has no ladder of its own: no
        # bundled row can state one, so silence here leaves ``None`` and the
        # SPEC BUILDER falls back to ``model.effort``. The merge deliberately
        # does not consult that table itself, so a row stays a faithful record
        # of what the wire said and exactly one function owns the fallback.
        reasoning_efforts=row.reasoning_efforts,
        reasoning_default_effort=row.reasoning_default_effort,
        supports_tools=(
            row.supports_tools if row.supports_tools is not None else info.supports_tools
        ),
        reasoning=row.reasoning if row.reasoning is not None else info.reasoning,
        # From the REGISTRY, never from the listing: no provider publishes its
        # peak/off-peak structure as a per-model field, so a live row cannot state
        # a schedule and must not have one invented for it. This keeps the
        # schedule attached while the price is the bundled one — and it stays
        # attached even if a future listing starts quoting a price, which is the
        # assumption `test_a_live_priced_deepseek_listing_keeps_its_schedule`
        # pins so the day it stops holding the failure is a red test rather than
        # a quiet 2x error (``time_of_use`` describes the PUBLISHED PEAK TABLE the
        # registry prices came from; a live quote's relationship to that table is
        # unknown).
        time_of_use=info.time_of_use,
    )
    # Native facts beat gateway heuristics (including a real 4096 output cap).
    overrides = {field: getattr(row, field) for field in row.authoritative_fields}
    if "input_price" in overrides and "output_price" in overrides:
        overrides["free"] = row.free
    return dataclasses.replace(merged, **overrides)


def _merge_name(live_name: str, static_name: str, model_id: str) -> str:
    """The better display name of the two.

    Live wins normally -- that is how a renamed model gets its new label. Two
    exceptions: a blank live name is no name at all, and a live name equal to the
    id is the very common case of an endpoint echoing its key back, which must
    not replace a real bundled label like "Claude Sonnet 4" with the raw id.
    """
    candidate = live_name.strip()
    if not candidate:
        return static_name
    if candidate == model_id and static_name and static_name != model_id:
        return static_name
    return candidate


def _account_catalogue_scope(provider_id: str, account_id: str | None) -> str | None:
    """The identity whose document an account-scoped listing reader must use.

    A caller that knows the selected account must not have to know each wire's
    scope convention. Kimi uses its OAuth account id; ChatGPT uses the ChatGPT
    account; Meta permits email. An explicit ``credential:...`` scope (Muse's
    derived key identity) is already canonical. Unknown is NOT a licence to
    union accounts: ``None`` selects the legacy unscoped fallback only.
    """
    return account_id if provider_id in OPENAI_OAUTH_PROVIDERS | {"meta-muse"} else None


def _cache_key(
    storage_id: str,
    *,
    account_scoped: bool = False,
    account_id: str | None = None,
    host_scoped: bool = False,
) -> str:
    """Cache document name, isolated by credential scope where required.

    ``.listing`` avoids the incompatible legacy ``<provider>.models.json``
    layout. OpenAI's OAuth catalogue is account-scoped and has a different
    schema from its API-key catalogue, so it gets a hashed account suffix: an
    API-key cache or another workspace must never decide which models this
    account can select. The raw account id is intentionally absent from disk.

    ``storage_id`` is the credential-storage identity rather than the provider
    id, so ``openai-device`` shares one document with ``openai`` — they are one
    logged-in account and listing twice under two names would ask the same
    endpoint for the same answer. ``account_scoped`` is passed in rather than
    re-derived here: :func:`_serves_account_scoped_catalogue` is the single
    place that decides it, and a second spelling of the same test is how the
    scoping and the pruning came to disagree.
    """
    if account_scoped and account_id:
        account_scope = hashlib.sha256(account_id.encode("utf-8")).hexdigest()[:12]
        return f"{storage_id}.oauth.{account_scope}.listing"
    if host_scoped:
        # A provider whose OAuth sign-in is served by a different HOST than its
        # API key (``oauth_base_url``; Kimi's coding plan) returns a genuinely
        # different catalogue per credential kind -- the subscription lists
        # ``k3``, the mainland API-key platform does not. One document for both
        # would let whichever ran last decide what the other kind can select.
        return f"{storage_id}.oauth.listing"
    return f"{storage_id}.listing"


_ROWS_CACHE_MAX = 64
_ROWS_CACHE_LOCK = threading.Lock()
#: (os.fspath(listing_path), expected_capture) -> (stat_sig, immutable rows tuple)
_ROWS_CACHE: OrderedDict[tuple[str, int], tuple[ListingStatSig, tuple[DiscoveredModel, ...]]] = (
    OrderedDict()
)

_RELAYED_LADDERS_CACHE_MAX = 16
_RELAYED_LADDERS_CACHE_LOCK = threading.Lock()
#: os.fspath(openrouter_listing_path) -> (stat_sig, {model_id: reasoning_efforts})
_RELAYED_LADDERS_CACHE: OrderedDict[str, tuple[ListingStatSig, dict[str, tuple[str, ...]]]] = (
    OrderedDict()
)

_BORROWED_ROWS_CACHE_MAX = 32
_BORROWED_ROWS_CACHE_LOCK = threading.Lock()
#: (provider_id, source_path, openrouter_path) -> (source_sig, openrouter_sig, rows)
_BORROWED_ROWS_CACHE: OrderedDict[
    tuple[str, str, str], tuple[ListingStatSig, ListingStatSig, tuple[DiscoveredModel, ...]]
] = OrderedDict()


def clear_rows_cache() -> None:
    """Drop in-process stat-validated listing-row and relayed-effort caches."""
    with _ROWS_CACHE_LOCK:
        _ROWS_CACHE.clear()
    with _RELAYED_LADDERS_CACHE_LOCK:
        _RELAYED_LADDERS_CACHE.clear()
    with _BORROWED_ROWS_CACHE_LOCK:
        _BORROWED_ROWS_CACHE.clear()


def _copy_rows(rows: tuple[DiscoveredModel, ...]) -> list[DiscoveredModel]:
    """Return a fresh list of frozen rows, cloning any nested mutable dict fields.

    ``DiscoveredModel`` is a frozen dataclass whose fields are almost entirely
    immutable primitives/tuples; only ``bedrock_metadata``, ``modalities``, and
    ``variants`` hold dicts. Cloning only those when non-``None`` gives full
    mutation isolation with near-zero cost on aggregator rows (where all three
    are ``None``).
    """
    return [
        (
            dataclasses.replace(
                row,
                bedrock_metadata=(
                    clone_json(row.bedrock_metadata) if row.bedrock_metadata is not None else None
                ),
                modalities=clone_json(row.modalities) if row.modalities is not None else None,
                variants=clone_json(row.variants) if row.variants is not None else None,
            )
            if (
                row.bedrock_metadata is not None
                or row.modalities is not None
                or row.variants is not None
            )
            else row
        )
        for row in rows
    ]


def _cached_rows_for_listing(
    key: str,
    expected_capture: int,
    payload: Mapping[str, object] | None,
    *,
    cache_dir: Path | None,
) -> tuple[list[DiscoveredModel] | None, tuple[str, ListingStatSig] | None]:
    """Parse listing rows once per ``(path, stat_sig, capture)``, returning fresh copies.

    Only caches when ``payload`` is identity-verified against ``catalogue``'s
    live stat-validated cache entry for ``key``, so monkeypatched synthetic
    payloads and mid-flight replacements never collide with cached rows.
    """
    if payload is None:
        return None, None
    token = _cached_sig_for_payload(key, payload, cache_dir=cache_dir)
    if token is None:
        return _rows_from_payload(payload, expected_capture), None
    path_str, sig = token
    cache_key = (path_str, expected_capture)
    with _ROWS_CACHE_LOCK:
        cached = _ROWS_CACHE.get(cache_key)
        if cached is not None and cached[0] == sig:
            _ROWS_CACHE.move_to_end(cache_key)
            return _copy_rows(cached[1]), token
    rows = _rows_from_payload(payload, expected_capture)
    if rows is None:
        with _ROWS_CACHE_LOCK:
            _ROWS_CACHE.pop(cache_key, None)
        return None, None
    frozen_rows = tuple(rows)
    with _ROWS_CACHE_LOCK:
        _ROWS_CACHE[cache_key] = (sig, frozen_rows)
        _ROWS_CACHE.move_to_end(cache_key)
        while len(_ROWS_CACHE) > _ROWS_CACHE_MAX:
            _ROWS_CACHE.popitem(last=False)
    return _copy_rows(frozen_rows), token


def _rows_from_payload(
    payload: Mapping[str, object] | None, expected_capture: int
) -> list[DiscoveredModel] | None:
    """Cached rows, or ``None`` when the document is absent, unrecognised or stale.

    An unrecognised document is treated as no document, so a change to the
    payload shape degrades to the registry rather than to a silently empty model
    list that looks like a provider with nothing to offer.

    A document from an older capture stamp (see :func:`listing_capture_version`)
    is rejected for a different reason: its SHAPE is fine and every field maps,
    so nothing else here could notice that the transport now reads a field the
    writer left at zero.

    Either way the caller drops the document and refetches IN THE SAME CALL. An
    earlier version deferred to "the next call", which was wrong for exactly the
    providers this matters to: the drop happens on a call already served from a
    fresh cache hit, so no fetch ran, and the answer fell back to the registry's
    static rows — of which an aggregator has none. The user saw an empty model
    list and had to invoke twice to get a catalogue.
    """
    if payload is None:
        return None
    # An ABSENT stamp is version 1, not version 0. Documents written before the
    # stamp existed carry no `capture` key at all, and reading that as 0 rejected
    # every one of them for every transport — including the aggregators the
    # per-transport map exists precisely to spare, whose registry has no static
    # rows to answer with. The unstamped shape IS the original shape.
    stamp = _positive_int(payload.get("capture")) or LISTING_CAPTURE_DEFAULT
    if stamp != expected_capture:
        return None
    entries = payload.get("models")
    if not isinstance(entries, list):
        return None
    rows: list[DiscoveredModel] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        model_id = _first_str(entry.get("id"))
        if not model_id:
            continue
        # Computed ONCE and handed to both fields: the default is only valid
        # against its own ladder, so re-deriving it would let the two disagree.
        stored_ladder = _effort_ladder(entry.get("reasoning_efforts"), preserve_empty=True)
        rows.append(
            DiscoveredModel(
                id=model_id,
                name=_first_str(entry.get("name")),
                family=_first_str(entry.get("family")) or None,
                release_date=_first_str(entry.get("release_date")) or None,
                modalities={
                    key: [item for item in value if isinstance(item, str)]
                    for key, value in _mapping(entry.get("modalities")).items()
                    if key in ("input", "output") and isinstance(value, list)
                }
                or None,
                variants={
                    level: dict(_mapping(value))
                    for level, value in _mapping(entry.get("variants")).items()
                    if level in ("minimal", "low", "medium", "high", "xhigh", "max")
                }
                or None,
                authoritative_fields=tuple(
                    field
                    for field in (entry.get("authoritative_fields") or [])
                    if field
                    in {
                        "context_window",
                        "max_tokens",
                        "input_price",
                        "output_price",
                        "cache_read_price",
                        "cache_write_price",
                        "supports_prompt_cache",
                        "supports_images",
                        "supports_audio_input",
                        "supports_tools",
                        "reasoning",
                        "reasoning_efforts",
                        "reasoning_default_effort",
                    }
                ),
                context_window=_positive_int(entry.get("context_window")),
                default_context_window=_positive_int(entry.get("default_context_window")) or None,
                max_context_window=_positive_int(entry.get("max_context_window")) or None,
                max_tokens=_positive_int(entry.get("max_tokens")),
                input_price=_positive_float(entry.get("input_price")),
                output_price=_positive_float(entry.get("output_price")),
                cache_read_price=_positive_float(entry.get("cache_read_price")),
                cache_write_price=_positive_float(entry.get("cache_write_price")),
                long_context_threshold=_positive_int(entry.get("long_context_threshold")),
                long_context_input_price=_positive_float(entry.get("long_context_input_price")),
                long_context_output_price=_positive_float(entry.get("long_context_output_price")),
                long_context_cache_read_price=_positive_float(
                    entry.get("long_context_cache_read_price")
                ),
                long_context_cache_write_price=_positive_float(
                    entry.get("long_context_cache_write_price")
                ),
                # A stored ``false`` and an absent key mean the same thing here
                # (not stated free), so a plain bool is enough — unlike
                # ``supports_images`` below, this field has no third state.
                free=bool(entry.get("free")),
                # Stored as a computed boolean exactly like ``free``, and read
                # back the same way: a stored ``false`` and an absent key both
                # mean "not a router". A document written before this field
                # existed therefore reads as ``false``, which is why the
                # capture stamp is bumped rather than left to the TTL.
                routed=bool(entry.get("routed")),
                # ``null`` in the document is the listing's silence, faithfully
                # stored by ``dataclasses.asdict``. Reading it as False would let
                # a cache round-trip turn "unstated" into a denial, so the same
                # model would resolve differently live than from disk.
                supports_images=_stated_bool(entry.get("supports_images")),
                supports_audio_input=_stated_bool(entry.get("supports_audio_input")),
                supports_tools=_stated_bool(entry.get("supports_tools")),
                bedrock_metadata=(
                    entry.get("bedrock_metadata")
                    if isinstance(entry.get("bedrock_metadata"), dict)
                    else None
                ),
                reasoning=_stated_bool(entry.get("reasoning")),
                active_context_window=_positive_int(entry.get("active_context_window")) or None,
                supports_prompt_cache=bool(entry.get("supports_prompt_cache")),
                # The SAME coercers the parser used, which is what makes the
                # round-trip faithful rather than merely plausible: a stored
                # ``null`` reads back as ``None`` (the listing's silence, which
                # the table then answers) instead of as ``()``, and a stored
                # list re-sorts and re-filters identically. Reading ``null`` as
                # ``()`` would turn silence into a denial and strip the table's
                # answer — the same trap ``supports_images`` documents two
                # fields up, where the cost was a model resolving differently
                # from disk than it did live.
                reasoning_efforts=stored_ladder,
                reasoning_default_effort=_effort_default(
                    entry.get("reasoning_default_effort"), stored_ladder
                ),
            )
        )
    return rows


def invalidate_listing(provider_id: str, *, cache_dir: Path | None = None) -> int:
    """Drop ``provider_id``'s cached listing so the next call refetches.

    For callers reacting to an event that can CHANGE WHAT THE LISTING RETURNS
    but that no TTL can observe -- a login, a re-auth, a logout. The picker's
    15-minute TTL and the hourly background revalidation bound ordinary drift,
    but neither knows that the CREDENTIAL changed: a different account or plan
    can list a different catalogue, and a listing fetched anonymously (or under
    the account just removed) must not decide what the next credential can
    select.

    Keyed on the CREDENTIAL identity, not the provider id, because that is what
    names the documents: ``openai-device`` and ``openai`` are one logged-in
    account sharing one document, and invalidating under the literal id would
    miss it. Returns how many documents were dropped -- 0 is the ordinary answer
    for a provider that was never listed, not an error.
    """
    definition = get_provider_definition(provider_id)
    storage_id = credential_provider_id(definition.id if definition else provider_id)
    return invalidate_documents(storage_id, cache_dir=cache_dir)


def _listing_replaces_static(
    provider_id: str, rows: list[DiscoveredModel] | None, *, account_scoped: bool = False
) -> bool:
    """One inventory policy for live, stale and first-frame cache reads.

    Native DeepSeek publishes the complete set, including a genuine empty
    inventory. Preserve other providers' established union/account semantics.
    An unavailable or invalid payload never gets deletion authority.
    """
    return rows is not None and (
        provider_id in ("deepseek", "meta-muse")
        or (
            provider_id == "bedrock"
            and all((row.bedrock_metadata or {}).get("inventory_complete") is True for row in rows)
        )
        or (account_scoped and bool(rows) and provider_id != "bedrock")
    )


def cached_available_models(
    provider_id: str,
    *,
    account_id: str | None = None,
    cache_dir: Path | None = None,
    base_url: str | None = None,
    values: Mapping[str, Any] | None = None,
    config_dir: Path | None = None,
    allow_shared: bool = True,
) -> tuple[list[DiscoveredModel], ListingStatus]:
    """:func:`_cached_available_models` with models.dev effort ladders applied.

    The disk-only twin of :func:`available_models` must project the same
    ladders, or a picker's cached first frame would show no effort column for a
    Gemini row that its live repaint then fills in (see
    :func:`_with_catalogue_efforts`; the projection is a disk read too).
    """
    rows, status = _cached_available_models(
        provider_id,
        account_id=account_id,
        cache_dir=cache_dir,
        base_url=base_url,
        values=values,
        config_dir=config_dir,
        allow_shared=allow_shared,
    )
    return _with_catalogue_efforts(provider_id, rows, cache_dir), status


def _openrouter_custom_endpoint(definition: ProviderDefinition, resolved_base: str) -> str | None:
    """Return the normalized non-default OpenRouter base URL, or ``None``.

    Shared by :func:`_cached_available_models` and :func:`_available_models` so
    both read and write the exact same endpoint-scoped cache key whenever
    ``OPENROUTER_API_BASE`` / ``OPENROUTER_BASE_URL`` (or an explicit
    ``base_url`` override) redirects OpenRouter away from its public default.
    """
    if definition.id != "openrouter":
        return None
    normalized = resolved_base.rstrip("/")
    default_base = (definition.base_url or "").rstrip("/")
    if not normalized or normalized == default_base:
        return None
    return normalized


def _cached_available_models(
    provider_id: str,
    *,
    account_id: str | None = None,
    cache_dir: Path | None = None,
    base_url: str | None = None,
    values: Mapping[str, Any] | None = None,
    config_dir: Path | None = None,
    allow_shared: bool = True,
) -> tuple[list[DiscoveredModel], ListingStatus]:
    """Every model cached on disk for ``provider_id`` with zero network calls.

    Synchronous, non-blocking, and I/O-isolated: uses :func:`peek_listing` so it
    never acquires fetch leases, spawns background revalidation threads, or
    attempts network requests.

    ``values`` is the caller's ALREADY-READ config mapping, for a caller that
    resolves several local providers in one pass (the catalogue's first frame).
    ``None`` -- every caller with no snapshot to hand over -- keeps the
    per-provider read :func:`.providers.local.provider_settings` does itself, so
    the answer is identical either way.

    Returns:
        ``(models, status)`` where status is ``"cached"`` if a valid cached
        listing was found on disk, or ``"static"`` if no cache exists or the
        cache payload is unusable, in which case the bundled static registry rows
        are returned as fallback.
    """
    if allow_shared and provider_id == "openai" and account_id is None and base_url is None:
        from local_operator.providers import shared_catalogue

        receipt = shared_catalogue.cached(config_dir)
        if receipt is not None:
            return shared_catalogue.rows(receipt), "cached"
    rows = _static_rows(provider_id)
    definition = get_provider_definition(provider_id)
    if definition is None:
        return merge_models(rows, None), "static"

    storage_id = credential_provider_id(definition.id)
    # First paint stays network/credential-value free. The caller supplies ONLY
    # the selected account's metadata scope; never sweep another account's files.
    # OAuth is carried by the selected account's metadata scope. Restricting
    # this to Meta left OpenAI's first frame on the API-key cache, hiding a
    # subscription-only model even after a successful live refresh.
    key = _cache_key(
        storage_id,
        account_scoped=_account_catalogue_scope(storage_id, account_id) is not None,
        account_id=account_id,
        host_scoped=bool(
            _account_catalogue_scope(storage_id, account_id) and definition.oauth_base_url
        ),
    )
    if definition.local_setup:
        from local_operator.providers.local import endpoint_cache_key, resolve_base_url

        try:
            endpoint = resolve_base_url(definition.id, override=base_url, values=values)
        except ValueError:
            # A stored endpoint `normalize_base_url` rejects: reachable by a
            # hand-edited config.yml, because the settings editor validates and
            # the file does not. The frame still has to answer, and with no
            # usable endpoint there is no document NAME to look under, so this
            # provider contributes its SHIPPED rows and nothing else -- exactly
            # what it contributed before every provider was read through here.
            # Deliberately caught rather than re-raised: the read is now the
            # first frame's reader for EVERY provider, so one unconfigured local
            # server emptied the whole catalogue -- review round 2 measured it on
            # the shipped app over loopback as 409 with 0 rows on
            # `command-entities`, 500 on the models route and 502 on the phone,
            # where the previous head answered 200 with 120 rows on all three;
            # reproduced here 2026-09-24 as `assert 409 == 200` in
            # `tests/unit/server/test_desktop_first_frame_catalogue.py`.
            #
            # THE BREADTH IS A KNOWN CONSTRAINT, not an oversight: this catches
            # any `ValueError` raised below, not only the resolver's. The live
            # path's guard for the same call is equally broad
            # (`live_catalogue`'s `_fetch_provider`), and narrowing this one
            # would mean catching a private exception type or re-deriving the
            # resolution here -- the second spelling of the endpoint policy that
            # this reader exists to be the first of. If a future caller adds a
            # `ValueError` to the path below, it will be swallowed into the
            # static rows: teach this guard about it then, rather than assuming
            # it cannot happen.
            return merge_models(rows, None), "static"
        if not endpoint:
            # No endpoint at all -- the generic gateway's preset is empty and
            # nothing was configured. Same answer, for the same reason: an
            # endpoint-scoped document name would name a file nothing writes.
            return merge_models(rows, None), "static"
        key = endpoint_cache_key(key, endpoint)
    elif definition.id == "openrouter":
        from local_operator.providers.local import endpoint_cache_key, resolve_base_url

        endpoint = resolve_base_url(definition.id, override=base_url, values=values)
        custom_openrouter = _openrouter_custom_endpoint(definition, endpoint)
        if custom_openrouter is not None:
            key = endpoint_cache_key(key, custom_openrouter)
    listing = peek_listing(key, cache_dir=cache_dir, copy_payload=False)
    capture = listing_capture_version(storage_id)
    live_rows, _token = _cached_rows_for_listing(key, capture, listing.payload, cache_dir=cache_dir)
    authoritative = _listing_replaces_static(
        storage_id,
        live_rows,
        account_scoped=_account_catalogue_scope(storage_id, account_id) is not None,
    )
    if live_rows is None or (not live_rows and not authoritative):
        return merge_models(rows, None), "static"

    return merge_models(rows, live_rows, include_static_only=not authoritative), "cached"


def offered_model_ids(
    provider_id: str, *, cache_dir: Path | None = None, root: Path | None = None
) -> set[str] | None:
    """The model ids ``provider_id``'s catalogue offers, or ``None`` when that
    question cannot be answered without the network.

    One authority for one question. A caller that is about to REFUSE a
    ``provider``/``model`` pair (a hand-edited record, a typed id, a stale
    picker row) needs the same set the picker painted from, or the two disagree
    in the direction that hurts: a chip the UI offered and the backend refuses.

    ``None`` is a real answer and callers must accept the pair rather than
    refuse it. Two provider shapes cannot be enumerated offline at all: an
    aggregator (OpenRouter, Radient) publishes no static rows, and a local
    endpoint's ids live behind a configured server. For those, "not in the
    set" would mean "we have not looked", and refusing on it kills working
    selections.

    The scope sweep is load-bearing rather than thoroughness. A listing
    document is keyed by CREDENTIAL scope (``credential_provider_id`` plus, for
    an account-scoped catalogue, a per-account hash), so a ChatGPT-login
    OpenAI catalogue is written under a key the plain cache reader does not
    look at -- and a set built only from ``cached_available_models`` would
    refuse exactly the ids that login had just offered. Enumerating the
    provider's own documents is the same sweep ``invalidate_documents``
    documents, for the same reason: one credential identity owns several
    documents and the caller cannot know which one the next read will pick.

    ``root`` is the config root whose shared-catalogue receipt answers for
    ``openai`` (``None``: the ambient one). A runtime switch passes its SESSION's
    root, the same one ``shared_catalogue.prepare_selection`` just refreshed;
    reading the ambient receipt there could miss it and fall back to the static
    rows, refusing the very id the owner had offered.
    """
    definition = get_provider_definition(provider_id)
    if definition is None:
        return None
    from local_operator.model.defaults import default_model_for

    if provider_id == "openai":
        from local_operator.providers import shared_catalogue

        receipt = shared_catalogue.cached(root)
        if receipt is not None:
            # A current account-native set owns this namespace, not an additive
            # sweep of static/unscoped listings or older account incarnations.
            return {row["id"] for row in receipt["models"]}
    storage_id = credential_provider_id(definition.id)
    # The CATALOGUE half: what the shipped registry describes for this provider
    # plus every listing document on disk for it. A DEFAULT model is added below
    # but deliberately does not count toward enumerability -- a provider with one
    # known default and no catalogue is not a provider whose catalogue we have
    # read, and treating it as one would refuse every other id it serves.
    primary_key = _cache_key(storage_id)
    catalogue_ids = set(_static_rows(definition.id))
    directory = cache_dir or default_cache_dir()
    try:
        keys = {primary_key} | {
            document.name[: -len(".json")]
            for document in directory.glob(f"{storage_id}.*listing.json")
        }
    except OSError:  # pragma: no cover - unreadable cache dir
        keys = {primary_key}
    capture = listing_capture_version(storage_id)
    for key in sorted(keys):
        try:
            listing = peek_listing(key, cache_dir=directory, copy_payload=False)
            rows, _token = _cached_rows_for_listing(
                key, capture, listing.payload, cache_dir=directory
            )
        except Exception:  # noqa: BLE001 — an unreadable document is not an answer
            continue
        if rows:
            catalogue_ids |= {row.id for row in rows}
    if not catalogue_ids:
        return None
    default = default_model_for(definition.id)
    return catalogue_ids | ({default} if default else set())


def available_models(
    provider_id: str,
    *,
    api_key: str | None,
    is_oauth: bool = False,
    account_id: str | None = None,
    base_url: str | None = None,
    ttl_s: float = DEFAULT_TTL_S,
    cache_dir: Path | None = None,
    client: httpx.Client | None = None,
    timeout: float = DEFAULT_TIMEOUT_S,
    want_id: str | None = None,
    config_dir: Path | None = None,
    allow_shared: bool = True,
) -> tuple[list[DiscoveredModel], ListingStatus]:
    """Every model a UI should offer for ``provider_id``, plus how it was obtained.

    A provider outage falls back to the registry, so failed discovery never
    prevents selection. A successful authoritative catalogue may intentionally
    replace registry-only ids. This never raises and never blocks longer than
    ``timeout``; a fresh cache skips the request entirely.

    ``ttl_s`` is the HARD TTL beyond which the call blocks on a fetch. A
    document older than ``catalogue.SOFT_TTL_S`` but inside it is served as-is
    and refreshed in the background (stale-while-revalidate), so callers on a
    boot or paint path pay nothing for freshness; a caller that wants a fresher
    answer NOW (the model picker) passes a shorter ``ttl_s``.

    ``want_id`` is the id the caller is about to look up. If it is absent from a
    stored document at least ``catalogue.MISS_REFETCH_MIN_AGE_S`` old, the
    document is refetched ONCE, synchronously, within ``timeout`` — the one
    trigger that beats every TTL for a model released this morning, because it
    fires for exactly the id the user asked for. A young document that lacks the
    id is believed (a typo must not refetch on every resolution), and the
    refetched document is zero seconds old, so a second miss is believed too.

    Returns:
        ``(models, status)``, where status is ``"ok"`` (fetched live just now),
        ``"cached"`` (served a stored document with no fetch needed), ``"stale"``
        (a fetch was attempted and failed; the stored document is what you got),
        ``"static"`` (registry only -- no listing endpoint, or no cache and no
        successful fetch), ``"unauthenticated"`` (the provider needs a credential
        to list and none was supplied) or ``"empty"`` (the provider answered and
        listed no models).
    """
    if (
        allow_shared
        and provider_id == "openai"
        and not api_key
        and not is_oauth
        and not account_id
        and not base_url
    ):
        from local_operator.providers import shared_catalogue

        receipt = shared_catalogue.cached(config_dir)
        if receipt is not None:
            return shared_catalogue.rows(receipt), "cached"
    rows = _static_rows(provider_id)
    if is_oauth and provider_id in OPENAI_OAUTH_PROVIDERS:
        # Scope the outer exception fallback too: a cache error is not evidence
        # that this subscription suddenly has the public API's context limit.
        rows = {
            model_id: info.model_copy(
                update={
                    "context_window": 0,
                    "default_context_window": None,
                    "max_context_window": None,
                }
            )
            for model_id, info in rows.items()
        }
    try:
        listed, status = _available_models(
            provider_id,
            rows,
            api_key=api_key,
            is_oauth=is_oauth,
            account_id=account_id,
            base_url=base_url,
            ttl_s=ttl_s,
            cache_dir=cache_dir,
            client=client,
            timeout=timeout,
            want_id=want_id,
        )
    except Exception as exc:  # noqa: BLE001 - a broken provider is an annotation
        # The layers below already swallow transport failures, so reaching here
        # means a cache or coding fault. Even then the picker has to open: the
        # registry alone is a usable answer, a traceback is not.
        logger.debug("falling back to the static registry for %s: %s", provider_id, exc)
        listed, status = merge_models(rows, None), "static"
    return _with_catalogue_efforts(provider_id, listed, cache_dir), status


def _with_catalogue_efforts(
    provider_id: str, rows: list[DiscoveredModel], cache_dir: Path | None
) -> list[DiscoveredModel]:
    """``rows`` with silent effort ladders filled from models.dev, never raising.

    WHY HERE: every listing consumer (the TUI/desktop picker's
    ``live_catalogue``, the ``/v1/models`` route, the resolver's
    ``info_from_discovered_model`` memo warm) reads through this module, so one
    projection point keeps them agreeing. It is what makes a Gemini model
    released after this build show its real thinking ladder without a release:
    neither Google listing states one (see ``prices.CATALOGUE_EFFORT_PROVIDERS``
    for the gate and why it is narrow). Applied to static fallback rows too, so
    an offline registry row still gets the last-known catalogue ladder. Lazy
    import: ``model.prices`` imports this module.
    """
    try:
        from local_operator.model.prices import with_catalogue_efforts

        return with_catalogue_efforts(provider_id, rows, cache_dir=cache_dir)
    except Exception as exc:  # noqa: BLE001 - a display dial is never worth a listing
        logger.debug("models.dev effort ladders unavailable for %s: %s", provider_id, exc)
        return rows


def _available_models(
    provider_id: str,
    rows: Mapping[str, ModelInfo],
    *,
    api_key: str | None,
    is_oauth: bool,
    account_id: str | None,
    base_url: str | None,
    ttl_s: float,
    cache_dir: Path | None,
    client: httpx.Client | None,
    timeout: float,
    want_id: str | None = None,
) -> tuple[list[DiscoveredModel], ListingStatus]:
    if provider_id == "google-ai-ultra":
        from local_operator.model.google_ai_ultra import MODELS

        # No authenticated quota/list endpoint; the API-key catalogue and its
        # cached capabilities/pricing cannot describe this subscription.
        return [
            dataclasses.replace(row, reasoning_efforts=MODELS[row.id].thinking_levels)
            for row in merge_models(rows, None)
            if row.id in MODELS
        ], "static"
    if provider_id == "meta-muse" and api_key and not account_id:
        # Email-only sign-ins are valid. Callers normally pass normalized
        # email as scope; a direct caller still gets key-isolated cache, never
        # a shared plan catalogue. Only a digest reaches a cache filename.
        account_id = "credential:" + hashlib.sha256(api_key.encode()).hexdigest()
    definition = get_provider_definition(provider_id)
    transport = _TRANSPORTS.get(definition.id) if definition is not None else None
    if definition is None or transport is None:
        return merge_models(rows, None), "static"

    if is_oauth and provider_id in OPENAI_OAUTH_PROVIDERS and not account_id:
        # A missing account cannot authorize Codex and must not read the public
        # API cache simply because its hashed account suffix cannot be formed.
        return merge_models(rows, None), "static"

    # An OAuth credential may be served by a different host than the provider's
    # API-key base (Kimi's coding plan; see ``oauth_base_url``). An explicit
    # caller-supplied base still wins, because that is a deliberate override.
    from local_operator.providers.local import resolve_base_url

    resolved_base = (
        # Bedrock has no base_url (per-Region endpoint from the credential);
        # the same sentinel ``fetch_models`` uses keeps it on the live path.
        "bedrock"
        if definition.wire == "bedrock"
        else resolve_base_url(
            definition.id,
            override=base_url or (definition.oauth_base_url if is_oauth else None),
        )
    )
    if not resolved_base:
        return merge_models(rows, None), "static"

    keyless_listing = definition.allows_missing_api_key or definition.id in PUBLIC_LISTING_PROVIDERS
    if not api_key and not keyless_listing:
        # Reported apart from "static" because it is the one status the user can
        # act on: log in and the listing appears. The keyless exceptions are local
        # servers (Ollama needs no credential at all) and the aggregators, whose
        # catalogue is a public page even though inference is not.
        return merge_models(rows, None), "unauthenticated"

    capture = listing_capture_version(definition.id)

    def fetch_within(ceiling: float) -> dict[str, Any]:
        live = fetch_models(
            definition.id,
            api_key=api_key,
            is_oauth=is_oauth,
            account_id=account_id,
            base_url=resolved_base,
            client=client,
            timeout=ceiling,
        )
        if live is None:
            raise _ListingUnavailable(definition.id)
        return {
            "capture": capture,
            "models": [dataclasses.asdict(row) for row in live],
        }

    from local_operator.model.deadline import remaining

    # Lease waits, a second listing, and price fallback all spend the same
    # foreground resolution budget. Recompute on INVOCATION after any wait.
    listing_deadline = time.monotonic() + remaining(timeout)

    def fetch() -> dict[str, Any]:
        ceiling = remaining(max(0.0, listing_deadline - time.monotonic()))
        if ceiling <= 0:
            raise TimeoutError
        return fetch_within(ceiling)

    def revalidate() -> dict[str, Any]:
        # Off the calling path, so the caller's budget is the wrong ceiling: a
        # background refresh that inherited 2 s failed on every link slower
        # than that, backed off, and left the document to the 24 h sync path.
        # The provider's full default is what an unhurried listing gets, the
        # same choice ``prices._price_catalogue_row`` makes for its retry.
        return fetch_within(DEFAULT_TIMEOUT_S)

    storage_id = credential_provider_id(definition.id)
    # Derived ONCE and reused for both the document name and the pruning
    # decision, so the two cannot disagree about whether this listing is the
    # account's authoritative catalogue.
    account_scoped = _serves_account_scoped_catalogue(
        definition.id,
        is_oauth=is_oauth,
        api_key=api_key,
        account_id=account_id,
    ) or bool(definition.id == "meta-muse" and is_oauth and api_key and account_id)
    # Muse cache isolation is independent of Codex transport dispatch. Adding
    # it to OPENAI_OAUTH_PROVIDERS would send Meta keys to ChatGPT instead.
    key = _cache_key(
        storage_id,
        account_scoped=account_scoped,
        account_id=account_id,
        host_scoped=bool(is_oauth and definition.oauth_base_url),
    )
    if definition.local_setup:
        from local_operator.providers.local import endpoint_cache_key

        key = endpoint_cache_key(key, resolved_base)
    else:
        custom_openrouter = _openrouter_custom_endpoint(definition, resolved_base)
        if custom_openrouter is not None:
            from local_operator.providers.local import endpoint_cache_key

            key = endpoint_cache_key(key, custom_openrouter)
    if definition.wire == "bedrock":
        # Per Region AND per connection: a listing depends on the source
        # Region and on what that identity may list, so one shared document
        # would let whichever connection refreshed last decide what another
        # can select. The first-paint reader (``cached_catalogue``) has no
        # descriptor and reads the unscoped name nothing writes, so it paints
        # the static rows until this scoped refresh lands.
        from local_operator.providers.bedrock.discovery import listing_cache_key

        key = listing_cache_key(api_key)
    # The soft TTL never exceeds the hard one: a picker asking for a 15-minute
    # document wants it fetched NOW, not served-and-refreshed-later.
    soft_ttl_s = min(SOFT_TTL_S, ttl_s)

    def lacks_want_id(document: Mapping[str, object], age_s: float) -> bool:
        # The id the caller is about to resolve is not in a document old enough
        # to predate it: declare the document expired so `read_listing` fetches
        # ONCE, synchronously, under the lease and inside the caller's budget.
        # Not a loop: the refetched document is 0s old, so the next miss for the
        # same id is believed for ten minutes. A young document that lacks the
        # id is right (a typo), and a document this reader cannot map is handled
        # by the invalidate-and-re-enter below rather than here.
        if want_id is None or age_s < MISS_REFETCH_MIN_AGE_S:
            return False
        mapped, _token = _cached_rows_for_listing(key, capture, document, cache_dir=cache_dir)
        return mapped is not None and not _lists_id(mapped, want_id)

    def refetch_if(document: Mapping[str, object], age_s: float) -> bool:
        """``lacks_want_id`` plus Muse's fresh-on-open, decided in the READER.

        A caller that SHORTENS the hard TTL is asking for an answer fresher than
        any reuse window can promise — discovery's own documented meaning for
        ``ttl_s`` ("a caller that wants a fresher answer NOW (the model picker)
        passes a shorter ``ttl_s``", see :func:`available_models`). For Muse
        that request is honoured literally: the authenticated listing is the
        only place a newly eligible id can appear, and the picker-open refresh
        is the documented behaviour (``docs/META_MUSE.md``, "Catalogue freshness
        and existing conversations").

        It lives HERE rather than as a ``ttl_s`` override in the catalogue
        controller, whose ``PICKER_TTL_S`` stays the single statement of picker
        freshness and whose TTL must reach every provider untouched
        (``test_the_picker_ttl_is_the_only_ttl_override``). Everything below
        still bounds it: the cross-process fetch lease, the failure backoff and
        the stale-cache fallback.
        """
        return lacks_want_id(document, age_s) or (
            provider_id == "meta-muse" and ttl_s < DEFAULT_TTL_S
        )

    listing = read_listing(
        key,
        fetch,
        soft_ttl_s=soft_ttl_s,
        ttl_s=ttl_s,
        cache_dir=cache_dir,
        refetch_if=refetch_if,
        revalidate=revalidate,
        deadline=listing_deadline,
        copy_payload=False,
    )
    payload = listing.payload
    live_rows, source_token = _cached_rows_for_listing(key, capture, payload, cache_dir=cache_dir)
    if live_rows is None:
        if payload is not None:
            # A document `read_listing` could read but this reader cannot use:
            # a `models` key that is not an array (a payload-shape change, a
            # truncated write) or a capture older than the transports that will
            # read it. It is written before anything interprets it, so leaving it
            # in place serves the same failure as a FRESH cache hit on every start
            # until the TTL expires: a planted document with a dict `models`
            # produced three consecutive `static` results and zero fetches.
            # Dropping it costs one refetch.
            invalidate(key, cache_dir=cache_dir)
            # RE-ENTER once. Dropping the document without retrying meant the
            # fetch that was supposed to replace it never ran: `read_listing`
            # had already served this call from a fresh hit, so the thunk was
            # never invoked, and the answer fell through to the registry's static
            # rows — of which an aggregator has NONE. Offline that is an empty
            # model list on every start; online it memoises a session booted at
            # default context, no prompt cache and zero prices.
            listing = read_listing(
                key,
                fetch,
                soft_ttl_s=soft_ttl_s,
                ttl_s=ttl_s,
                cache_dir=cache_dir,
                revalidate=revalidate,
                deadline=listing_deadline,
                copy_payload=False,
            )
            payload = listing.payload
            live_rows, source_token = _cached_rows_for_listing(
                key, capture, payload, cache_dir=cache_dir
            )
        if live_rows is None:
            # Neither a listing nor a cache: the registry is all there is.
            return merge_models(rows, None), "static"

    # An authoritative listing may replace the bundled ids -- but only when it
    # actually listed something. A 200 that parses to nothing (a renamed field,
    # an unrecognised visibility value, a catalogue filtered by the pinned
    # client version) would otherwise prune the registry to EMPTY and cache the
    # emptiness for the 24h TTL, leaving the picker with no OpenAI models at
    # all and no request issued to recover. Before this path existed the same
    # answer still offered every bundled id, which is the behaviour to keep:
    # upstream schema drift should cost "no new models", never "no models".
    # DeepSeek documents /models as its complete current inventory, not a partial
    # entitlement snapshot. Keep legacy aliases only for offline fallback/manual
    # selectors; unioning them here resurrects retired models after a good fetch.
    live_rows = _borrow_relayed_efforts(
        provider_id,
        live_rows,
        cache_dir=cache_dir,
        client=client,
        _source_token=source_token,
    )
    authoritative_live = _listing_replaces_static(
        provider_id, live_rows, account_scoped=account_scoped
    )
    merged = merge_models(
        rows,
        live_rows,
        include_static_only=not authoritative_live,
    )
    return merged, _status_of(listing, live_rows)


#: Providers whose model listing RELAYS OpenRouter's catalogue but strips its
#: ``reasoning`` object. Radient's ``/v1/models`` carries the same ids as
#: OpenRouter's (430 of 431 on 2026-11-10, from an authenticated GET) with
#: ``id``/``name``/``pricing``/``context_length`` only, so :func:`_row_from_openai_entry` finds no
#: ``reasoning.supported_efforts`` and every row reads "the listing said
#: nothing". For the models that really do take an effort knob that is a false
#: silence: ``radient/deepseek/deepseek-v4.1-flash`` booted with no ladder, no
#: ``reasoning`` flag and no effort control, while the same id on OpenRouter
#: states none/low/high/max and Radient accepts every one of those rungs
#: (measured live, HTTP 200, reasoning tokens scaling with the rung).
#:
#: The proper fix is Radient passing the object through; until it does, the
#: ladder is borrowed from OpenRouter's listing for the SAME id. Borrowing is
#: deliberately narrow, see :func:`_borrow_relayed_efforts`.
RELAYED_EFFORT_PROVIDERS = frozenset({"radient", "radient-key"})

#: The listing the ladders are borrowed from.
RELAYED_EFFORT_SOURCE = "openrouter"

#: Ceiling for the keyless OpenRouter fetch that warms a cold or expired
#: source document. The fetch runs on its own thread, so this bounds that
#: thread's life, never a caller's wait.
RELAYED_EFFORT_FETCH_TIMEOUT_S = 10.0

#: Minimum gap between two warm attempts for one cache directory, in this
#: process. A warm that failed (OpenRouter blocked or down) must not be retried
#: by every Radient listing read; a warm that succeeded leaves a fresh document
#: and is never asked for again until it ages out.
RELAYED_EFFORT_WARM_BACKOFF_S = 5 * 60

_relayed_warm_lock = threading.Lock()
#: ``time.monotonic()`` of the last warm attempt, keyed by cache directory.
_relayed_warm_last: dict[str, float] = {}
#: Live warm threads, so a test can join one instead of sleeping.
_relayed_warm_threads: dict[str, threading.Thread] = {}


def _warm_relayed_effort_source(cache_dir: Path | None) -> None:
    """Refresh OpenRouter's public listing OFF the caller's path.

    The ladder is a display dial, so it must never cost the Radient read that
    wants it: a synchronous fetch here blocked that read for the whole fetch
    ceiling on a host that reaches Radient but not OpenRouter, outran the
    caller's own ``timeout``, reported the Radient result as degraded through
    ``note_unavailable`` and put the real OpenRouter document into backoff
    (review round 1, MAJOR-1). On a thread of its own none of that can reach
    the caller: a new thread starts with an empty context, so the caller's
    ``collect_unavailable`` sink and foreground deadline are not inherited.

    One attempt per cache directory per :data:`RELAYED_EFFORT_WARM_BACKOFF_S`,
    and at most one thread at a time. The result is only the document on disk:
    the NEXT Radient read peeks it. The cost of that shape, stated: a Radient
    model resolved in the same instant as a cold start keeps an empty ladder
    until its resolution is redone, which is the next process start or the end
    of the metadata memo's bucket, and never a failed or slow start.
    """
    key = str(cache_dir) if cache_dir is not None else ""
    now = time.monotonic()
    with _relayed_warm_lock:
        last = _relayed_warm_last.get(key)
        running = _relayed_warm_threads.get(key)
        if (running is not None and running.is_alive()) or (
            last is not None and now - last < RELAYED_EFFORT_WARM_BACKOFF_S
        ):
            return
        _relayed_warm_last[key] = now

        def run() -> None:
            source_key = _cache_key(RELAYED_EFFORT_SOURCE)
            try:
                with collect_unavailable():
                    available_models(
                        RELAYED_EFFORT_SOURCE,
                        api_key=None,
                        cache_dir=cache_dir,
                        timeout=RELAYED_EFFORT_FETCH_TIMEOUT_S,
                    )
            except Exception as exc:  # noqa: BLE001 — a display dial is never worth a crash
                logger.debug("could not warm %s ladders: %s", RELAYED_EFFORT_SOURCE, exc)
            finally:
                # A failed warm must not stand as OPENROUTER'S failure backoff
                # (review round 2, MAJOR-1): that document's own readers would
                # then be answered ``stale`` for a minute because a Radient read
                # asked for ladders. Only when there is still no document, so a
                # usable stale one is never dropped; ``invalidate`` forgets the
                # backoff and unlinks nothing that exists.
                try:
                    if peek_listing(source_key, cache_dir=cache_dir).payload is None:
                        invalidate(source_key, cache_dir=cache_dir)
                except Exception as exc:  # noqa: BLE001 — bookkeeping only
                    logger.debug("could not clear %s warm backoff: %s", RELAYED_EFFORT_SOURCE, exc)

        thread = threading.Thread(target=run, name="relayed-effort-warm", daemon=True)
        _relayed_warm_threads[key] = thread
    thread.start()


def _relayed_effort_source_rows_with_token(
    *, cache_dir: Path | None, client: httpx.Client | None
) -> tuple[list[DiscoveredModel], tuple[str, ListingStatSig] | None]:
    """OpenRouter's rows plus its live listing stat token, or ``([], None)``."""
    try:
        source_key = _cache_key(RELAYED_EFFORT_SOURCE)
        listing = peek_listing(source_key, cache_dir=cache_dir, copy_payload=False)
        rows, token = _cached_rows_for_listing(
            source_key,
            listing_capture_version(RELAYED_EFFORT_SOURCE),
            listing.payload,
            cache_dir=cache_dir,
        )
        if (not rows or listing.age_s > DEFAULT_TTL_S) and client is None:
            _warm_relayed_effort_source(cache_dir)
        return (rows or []), (token if rows else None)
    except Exception as exc:  # noqa: BLE001 — a display dial is never worth a failed listing
        logger.debug("no %s ladders to borrow: %s", RELAYED_EFFORT_SOURCE, exc)
        return [], None


def _relayed_effort_source_rows(
    *, cache_dir: Path | None, client: httpx.Client | None
) -> list[DiscoveredModel]:
    """OpenRouter's rows, for their ladders; ``[]`` when none are stored.

    A PEEK: the stored document is read with no fetch, no lease, no failure
    memory and no deadline, so this can neither block nor mark anything
    degraded. Any age is used (a ladder changes when a model is re-released, not
    daily). A missing or expired document asks :func:`_warm_relayed_effort_source`
    to refresh it in the background, which is what lets a Radient-only user, who
    never opened OpenRouter, get the ladders from the next read on.

    ``client`` is the caller's injected transport. A caller that injects one is
    deciding what the network does, so no request is started on its behalf; no
    production caller passes one. Never raises.
    """
    rows, _token = _relayed_effort_source_rows_with_token(cache_dir=cache_dir, client=client)
    return rows


_DEFAULT_RELAYED_EFFORT_SOURCE_ROWS = _relayed_effort_source_rows


def _relayed_effort_ladders(
    *, cache_dir: Path | None, client: httpx.Client | None
) -> tuple[dict[str, tuple[str, ...]], tuple[str, ListingStatSig] | None]:
    """Return ``({model_id: ladder}, openrouter_token)`` with stat-keyed caching."""
    if _relayed_effort_source_rows is not _DEFAULT_RELAYED_EFFORT_SOURCE_ROWS:
        ladders = {
            row.id: row.reasoning_efforts
            for row in _relayed_effort_source_rows(cache_dir=cache_dir, client=client)
            if row.reasoning_efforts
        }
        return ladders, None
    source_rows, token = _relayed_effort_source_rows_with_token(cache_dir=cache_dir, client=client)
    if not source_rows:
        return {}, None
    if token is not None:
        path_str, sig = token
        with _RELAYED_LADDERS_CACHE_LOCK:
            cached = _RELAYED_LADDERS_CACHE.get(path_str)
            if cached is not None and cached[0] == sig:
                _RELAYED_LADDERS_CACHE.move_to_end(path_str)
                return cached[1], token
    ladders = {row.id: row.reasoning_efforts for row in source_rows if row.reasoning_efforts}
    if token is not None:
        path_str, sig = token
        with _RELAYED_LADDERS_CACHE_LOCK:
            _RELAYED_LADDERS_CACHE[path_str] = (sig, ladders)
            _RELAYED_LADDERS_CACHE.move_to_end(path_str)
            while len(_RELAYED_LADDERS_CACHE) > _RELAYED_LADDERS_CACHE_MAX:
                _RELAYED_LADDERS_CACHE.popitem(last=False)
    return ladders, token


def _borrow_relayed_efforts(
    provider_id: str,
    live_rows: list[DiscoveredModel],
    *,
    cache_dir: Path | None,
    client: httpx.Client | None,
    _source_token: tuple[str, ListingStatSig] | None = None,
) -> list[DiscoveredModel]:
    """``live_rows`` with a missing effort ladder filled from OpenRouter's row.

    Four rules keep this from inventing anything:

    * Only a SILENT row is touched (``reasoning_efforts is None``). A ladder the
      provider states itself always wins, so the day Radient passes the object
      through this stops mattering by itself. (A stated EMPTY list is read as
      silence by :func:`_effort_ladder` on the wire, so it is borrowed over too;
      Radient states no ``reasoning`` object at all, so this has no live effect.)
    * Never a router. ``auto`` is not a model: its ladder belongs to the route
      and comes from ``configure.ROUTER_EFFORT_LADDERS``, which a borrowed row
      must not shadow.
    * Same id only, exact match. No normalisation and no family guessing: the
      ladders differ inside one vendor (``deepseek-v4.1-flash`` is
      none/low/high/max, ``deepseek-v4-flash`` is none/high/xhigh).
    * Only the LADDER is borrowed. ``reasoning_default_effort`` stays unset, so
      nothing is seeded on the wire: an aggregator route sends an effort key only
      after the user picks a rung (see ``build_model_spec``).

    Applied at read time and never written back to the cached document, so the
    stored Radient listing stays an honest copy of what Radient said and a
    refreshed OpenRouter listing is picked up without a refetch of Radient's.
    """
    if provider_id not in RELAYED_EFFORT_PROVIDERS:
        return live_rows
    silent_ids = {
        row.id
        for row in live_rows
        if row.reasoning_efforts is None and not is_meta_route_id(row.id, provider_id)
    }
    if not silent_ids:
        return live_rows
    ladders, openrouter_token = _relayed_effort_ladders(cache_dir=cache_dir, client=client)
    if not ladders:
        return live_rows
    if _source_token is not None and openrouter_token is not None:
        src_path, src_sig = _source_token
        or_path, or_sig = openrouter_token
        borrow_key = (provider_id, src_path, or_path)
        with _BORROWED_ROWS_CACHE_LOCK:
            cached_borrowed = _BORROWED_ROWS_CACHE.get(borrow_key)
            if (
                cached_borrowed is not None
                and cached_borrowed[0] == src_sig
                and cached_borrowed[1] == or_sig
            ):
                _BORROWED_ROWS_CACHE.move_to_end(borrow_key)
                return _copy_rows(cached_borrowed[2])
        borrowed = tuple(
            (
                dataclasses.replace(row, reasoning_efforts=ladders[row.id])
                if row.reasoning_efforts is None and row.id in silent_ids and row.id in ladders
                else row
            )
            for row in live_rows
        )
        with _BORROWED_ROWS_CACHE_LOCK:
            _BORROWED_ROWS_CACHE[borrow_key] = (src_sig, or_sig, borrowed)
            _BORROWED_ROWS_CACHE.move_to_end(borrow_key)
            while len(_BORROWED_ROWS_CACHE) > _BORROWED_ROWS_CACHE_MAX:
                _BORROWED_ROWS_CACHE.popitem(last=False)
        return _copy_rows(borrowed)
    return [
        (
            dataclasses.replace(row, reasoning_efforts=ladders[row.id])
            if row.reasoning_efforts is None and row.id in silent_ids and row.id in ladders
            else row
        )
        for row in live_rows
    ]


def _status_of(listing: Listing, live_rows: list[DiscoveredModel]) -> ListingStatus:
    """The status a served document earns, from how :func:`read_listing` got it."""
    if listing.fetched:
        return "empty" if not live_rows else "ok"
    if listing.failed:
        return "stale"
    return "cached"


def _lists_id(rows: list[DiscoveredModel], model_id: str) -> bool:
    """Whether ``rows`` already accounts for ``model_id`` under ANY known spelling.

    This answers "could a refetch plausibly list this id?", not "will the lookup
    find a row?" — the two differ, and conflating them put a synchronous listing
    fetch on every process start. Anthropic's ``/v1/models`` lists dated
    snapshots only (``claude-sonnet-4-5-20250929``) while its API accepts the
    undated alias, and ``claude-sonnet-4-5`` is a common configured id. Matched
    exactly or normalised, the alias was a miss against a document that DID
    list its snapshot, so every process older than ``MISS_REFETCH_MIN_AGE_S``
    paid a blocking round trip on boot for a document the refetch could not
    improve — indefinitely, since the refetched document lacked the alias too.

    So a row counts as a hit when the wanted id's LITERAL (normalised) is one
    of the row's :func:`id_spellings` (the id as given, date-stripped, dotted),
    or the row's literal is one of the wanted id's. That covers both directions
    — an alias whose snapshot is listed, and a snapshot whose alias is listed
    (the aggregators' habit) — so neither direction can refetch for a row the
    provider spells differently. The rewrites are the conservative ones
    ``prices._lookup`` already trusts.

    The match is literal-against-spellings on purpose, NOT spellings-against-
    spellings: both sides date-stripped coincide for ANY two snapshots of one
    family, so a document listing only ``claude-opus-4-5-20251101`` counted
    ``claude-opus-4-5-20260315`` as present — the day a new snapshot landed,
    the one trigger built for that case stayed silent, the lookup missed, and
    the memo pinned the fallback for the rest of the day. A literal never loses
    its date, so two dated ids match only when they are the same id.
    """
    if any(row.id == model_id for row in rows):
        return True
    wanted_literal = normalised_id(model_id)
    wanted_spellings = {normalised_id(spelling) for spelling in id_spellings(model_id)}
    for row in rows:
        row_literal = normalised_id(row.id)
        if row_literal in wanted_spellings:
            return True
        if any(normalised_id(spelling) == wanted_literal for spelling in id_spellings(row.id)):
            return True
    return False
