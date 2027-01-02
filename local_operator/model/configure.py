"""Model configuration on top of the new provider layer.

Rewritten for the harness rewrite (docs/REWRITE.md §B). The public surface
legacy code depends on is preserved:

- :class:`ModelConfiguration` (plus ``.spec``, the harness ``ModelSpec``).
- :func:`configure_model` — same signature, returns a ``ModelConfiguration``.
- :func:`validate_model` — same endpoints as the legacy if/elif chain, now a
  per-provider descriptor table.
- :func:`calculate_cost`, ``DEFAULT_TEMPERATURE``, ``DEFAULT_TOP_P``.

New: :func:`create_stream_fn` builds the ``LoopConfig.stream_fn`` from an
:class:`~local_operator.providers.auth_store.AuthStore`, resolving API keys
and dispatching to the right wire client through
:func:`~local_operator.providers.failover.stream_with_failover`.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import functools
import hashlib
import inspect
import json
import logging
import math
import os
import re
import sys
import threading
import time
import uuid
import weakref
from collections import OrderedDict
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Mapping,
    Sequence,
)
from contextlib import AsyncExitStack
from contextvars import ContextVar
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, Optional, cast

from pydantic import BaseModel, SecretStr

from local_operator.env import normalize_http_base_url
from local_operator.harness.request_admission import RequestAdmission
from local_operator.harness.types import (
    AbortSignal,
    ChatRequest,
    ModelSpec,
    StreamEndEvent,
    StreamEvent,
    StreamStartEvent,
    Usage,
    stamp_cache_diagnostics_id,
)
from local_operator.model import tariff
from local_operator.model.catalogue import (
    DEFAULT_TTL_S,
    LISTING_FAILURE_BACKOFF_S,
    collect_unavailable,
    note_unavailable,
)
from local_operator.model.defaults import DEFAULT_MODEL_NAMES as _DEFAULT_MODEL_NAMES
from local_operator.model.defaults import (
    OAUTH_SUGGESTED_MODELS,
    RouteDefaultModel,
    default_model_for,
    local_route_suggestion,
    suggested_model_for,
)
from local_operator.model.effort import (
    AUTO_EFFORT,
    default_effort,
    is_effort_sentinel,
    resolve_configured_effort_in,
    resolve_effort_in,
    supported_efforts,
)
from local_operator.model.ids import (
    id_spellings,
    is_gemini_3_or_later,
    is_gemini_4_or_later,
    is_gemini_model,
)
from local_operator.model.ids import normalised_id as _normalised_id
from local_operator.model.registry import (
    _OPENROUTER_PRICE_OVERRIDES,
    ModelInfo,
    _hosting_qualified_bare_id,
    anthropic_default_model_info,
    anthropic_family_model_info,
    bedrock_family_model_info,
    bedrock_supports_1h_cache,
    get_model_info,
    meta_model_api_family_model_info,
    meta_muse_family_model_info,
    openrouter_default_model_info,
    radient_default_model_info,
    unknown_model_info,
)
from local_operator.model.speed import supports_fast_mode
from local_operator.providers import registry as _provider_registry_mod
from local_operator.providers.openrouter_attribution import (
    openrouter_attribution_headers,
)
from local_operator.providers.registry import (
    env_secret_is_oauth as _env_secret_is_oauth,
)
from local_operator.session.request_observation import (
    RequestSubscriberHolder,
    build_request_final_observation,
)

logger = logging.getLogger("local_operator.model.configure")

#: Quota-latch token of the one-shot "sign in again" notice
#: (``SessionStreamFn._announce_sign_in_required``); discarded when the route
#: returns to the primary so a later expiry in the same session re-announces.
SIGN_IN_REQUIRED_TOKEN = "auth:sign-in-required"

#: Quota-latch token PREFIX of the per-credential "1 of N sign-ins is signed
#: out" notice (``SessionStreamFn._announce_partial_sign_out``); the row id
#: follows it, and the token is dropped once that row is no longer dead.
PARTIAL_SIGN_OUT_TOKEN = "auth-partial:"


def _partial_sign_out_token(row: Any) -> str:
    """``auth-partial:<id>@<dead_at>``: one latch per credential AND verdict.

    The verdict stamp is what makes "re-login, then signed out again" a NEW
    condition even when no preflight happened to see the row live in between:
    a sign-in clears the tombstone, and the next refusal writes a fresh one.
    """
    from local_operator.providers.auth_store import GRANT_DEAD_AT_KEY

    data = getattr(row, "data", None)
    stamp = data.get(GRANT_DEAD_AT_KEY) if isinstance(data, dict) else None
    suffix = f"@{stamp}" if stamp else ""
    return f"{PARTIAL_SIGN_OUT_TOKEN}{row.id}{suffix}"


if TYPE_CHECKING:
    # Import-time cost only for type checkers: the listing clients pull in the
    # whole requests/provider surface, and this module is on the CLI startup
    # path. Nothing here touches them at runtime.
    from typing import Protocol

    from local_operator.clients.openrouter import OpenRouterListModelsResponse
    from local_operator.clients.radient import RadientListModelsResponse
    from local_operator.env import EnvConfig
    from local_operator.model.discovery import DiscoveredModel
    from local_operator.providers.auth_store import AuthStore, OAuthAccess
    from local_operator.providers.clients import WireClient
    from local_operator.providers.codex_funding import CreditHistory
    from local_operator.providers.usage import UsageReport
    from local_operator.providers.usage_cache import UsageCacheStore

    #: Either provider's ``list_models()`` payload. The two schemas are
    #: structurally identical (``data`` of items with ``id``/``description``/
    #: ``pricing``) and both allow extras, so one mapper serves both.
    ListingResponse = OpenRouterListModelsResponse | RadientListModelsResponse

    class ModelListingClient(Protocol):
        """A provider client that can enumerate its models.

        Structural on purpose: ``configure_model`` picks the mapper from the
        hosting name, so pinning the concrete client class here would only
        force a narrowing cast at the branch that already knows which one it
        holds.
        """

        def list_models(self) -> ListingResponse: ...


DEFAULT_TEMPERATURE = 0.2
"""Default temperature value for language models."""
DEFAULT_TOP_P = 0.9
"""Default top_p value for language models."""

# Per-hosting defaults preserved byte-for-byte from the legacy chain so
# existing config files and CLI invocations keep picking the same model.
# Re-exported from ``model.defaults`` (the stdlib-only home) so the preflight
# path can read the map without importing this heavy module. Kept as a name here
# because legacy callers and tests import ``configure.DEFAULT_MODEL_NAMES``.
DEFAULT_MODEL_NAMES = _DEFAULT_MODEL_NAMES

# Sensible ModelSpec fallbacks when the legacy registry knows nothing.
# ``UNKNOWN_MAX_OUTPUT`` is NO LONGER a spec default — seeding a no-data route
# with it is the defect ``build_model_spec`` documents (the 8k stand-in was read
# as a published cap, and the budget clamped every router route to it); see that
# function for the value a no-data route carries now. The constant is kept as
# the documented history its neighbours cite.
UNKNOWN_CONTEXT_WINDOW = 128_000
UNKNOWN_MAX_OUTPUT = 8_192

#: Per-provider FAMILY resolvers for an id the shipped registry does not carry,
#: tried before the flat templates below. A family answer is strictly better where
#: one exists: Anthropic's tiers no longer share a window (Opus 5 serves 1M, Opus
#: 4.5 serves 200k), so a single per-provider template necessarily reports one of
#: them wrongly, and it was the 200k one — a dated snapshot of Opus 5 ran with a
#: 160k compaction threshold on a model with 1M of room.
_FAMILY_MODEL_RESOLVERS: dict[str, Callable[[str], ModelInfo | None]] = {
    "anthropic": anthropic_family_model_info,
    # Bedrock ids are Anthropic ids behind a profile prefix and a version
    # suffix (``us.anthropic.claude-haiku-5-5``); the resolver strips both,
    # asks the Anthropic family, and re-prices for the prefix.
    "bedrock": bedrock_family_model_info,
    # Muse ids reach here when discovery surfaces a tier this build's
    # registry has not been taught (a new Spark point release, Wonder
    # Full). Limits are inherited, prices are not — see the resolver.
    "meta-muse": meta_muse_family_model_info,
    # The PAYG Meta Model API: same tier inheritance, its own (public API)
    # limits, never a contributor id, never a borrowed price.
    "meta": meta_model_api_family_model_info,
}

#: Per-provider fallback templates for an id neither the registry nor a family
#: resolver can describe. Only providers whose whole FAMILY shares a floor belong
#: here: an Anthropic id whose tier cannot be parsed still resolves to the global
#: 128k/8192/no-cache unknown without one — numbers no Claude has ever had. A
#: provider absent from this map keeps the existing behaviour and falls through to
#: ``unknown_model_info``.
_UNKNOWN_MODEL_TEMPLATES: dict[str, ModelInfo] = {
    "anthropic": anthropic_default_model_info,
}


class ModelConfiguration:
    """Configuration for one model on one hosting provider.

    Legacy attributes are unchanged (``hosting``, ``name``, ``instance``,
    ``info``, ``api_key``, sampling knobs); ``spec`` is the new harness
    descriptor consumed by wire clients. ``instance`` is ``None`` in the new
    engine — streaming happens through ``LoopConfig.stream_fn``.
    """

    hosting: str
    name: str
    instance: Any
    info: ModelInfo
    api_key: Optional[SecretStr]
    # ``None`` mirrors the spec's OMIT: no value is sent and the vendor's own
    # default applies. See ``_SAMPLING_POLICY``.
    temperature: Optional[float]
    top_p: Optional[float]
    top_k: Optional[int]
    max_tokens: Optional[int]
    frequency_penalty: Optional[float]
    presence_penalty: Optional[float]
    stop: Optional[list[str]]
    seed: Optional[int]
    spec: ModelSpec

    def __init__(
        self,
        hosting: str,
        name: str,
        instance: Any = None,
        info: ModelInfo | None = None,
        api_key: Optional[SecretStr] = None,
        temperature: Optional[float] = DEFAULT_TEMPERATURE,
        top_p: Optional[float] = DEFAULT_TOP_P,
        top_k: Optional[int] = None,
        max_tokens: Optional[int] = None,
        frequency_penalty: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        stop: Optional[list[str]] = None,
        seed: Optional[int] = None,
        spec: ModelSpec | None = None,
    ) -> None:
        self.hosting = hosting
        self.name = name
        self.instance = instance
        self.info = info or ModelInfo(id=name, name=name, description="Unknown model")
        self.api_key = api_key
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.max_tokens = max_tokens
        self.frequency_penalty = frequency_penalty
        self.presence_penalty = presence_penalty
        self.stop = stop
        self.seed = seed
        self.spec = spec or build_model_spec(hosting, name, self.info)


#: Model families that reject ``temperature``/``top_p`` outright.
#:
#: Anthropic's Claude 5 generation answers HTTP 400 ``` `temperature` is
#: deprecated for this model.``` — and then the same for ``top_p`` once
#: ``temperature`` is dropped, so both have to go together. Verified live
#: against ``api.anthropic.com/v1/messages``: ``claude-opus-5`` and
#: ``claude-sonnet-5`` 400 on either parameter and 200 with neither, while
#: ``claude-opus-4-5``/``claude-sonnet-4-5``/``claude-haiku-4-5`` accept both —
#: hence the generation digit must sit directly after the tier, or the trailing
#: ``-5`` of the 4.5 models would match and silently lose their sampling
#: settings. ``[5-9]|\d{2,}`` reads forward rather than pinning to 5: a future
#: ``claude-opus-6`` is far likelier to keep the deprecation than to revert it,
#: and the two failure directions are not symmetric — a false negative makes
#: the model unusable on every single turn, a false positive only falls back to
#: the provider's own sampling defaults.
#:
#: OpenAI's o-series and ``gpt-5`` reject the same pair on both
#: ``/chat/completions`` and ``/responses``. This is deliberately NOT keyed on
#: the ``reasoning`` flag below even though it overlaps: ``reasoning`` also
#: matches the ``thinking``/``reasoner`` suffixes, and Gemini and DeepSeek
#: happily accept ``temperature`` on those variants. Dropping it there would
#: trade a loud 400 for a silent loss of a real setting, which is the worse
#: bug. Only families with observed rejection belong in this pattern.
# The Claude arm matches ANY tier name at generation 5 and above, not a fixed
# list of them. `opus|sonnet|haiku` was written when those were all there were,
# and `claude-fable-5` — a real tier no such list contained — sailed through it
# and sent `temperature`/`top_p` to an endpoint that rejects the pair. This is
# the same reasoning `_anthropic_family` uses for avoiding tier lists, applied
# to the one place that still had one.
_NO_SAMPLING_PARAMS = re.compile(
    r"claude-[a-z]+-(?:[5-9]|\d{2,})(?!\d)" r"|(?:^|[/:-])o[1-9](?:-|$)" r"|gpt-5"
)

#: Kimi's coding-plan host pins sampling instead of rejecting the keys
#: outright: ``api.kimi.com/coding/v1/chat/completions`` answers HTTP 400
#: ``invalid temperature: only 1 is allowed for this model`` for any other
#: value, and ``invalid top_p: only 0.95 is allowed`` likewise — while
#: OMITTING both keys succeeds. Verified live against ``k3`` and
#: ``k2-thinking`` with temperatures 0.2/0.6/1/absent and top_p 0.9/1/absent.
#:
#: Scoped to the coding-plan model ids rather than folded into
#: :data:`_NO_SAMPLING_PARAMS`, because this is NOT a property of a model
#: family across routes: the mainland ``api.moonshot.cn`` host serves
#: ``kimi-k2-*``/``moonshot-*`` under the same ``kimi`` provider id and
#: accepts the pair. The rule is "any k-numbered coding-host id, now or
#: later": ``k3``, ``k3-256k``, ``k2-thinking`` (the live probe confirmed it
#: pins the pair too) and ``kimi-for-coding*`` all exist only on the coding
#: host, so matching the ``k<digit>``/``kimi-for-coding`` shapes is matching
#: the endpoint that pins the values. Both dashed (``k3-256k``) and dotted
#: (``k3.1-pro``, ``k3.2-flash``) generations pin the pair (live 400 probe on
#: ``temperature=0.7``, 2026-12-24). Anchored at the start: ``kimi-k2-0711-preview``
#: must not match on its ``k2`` fragment.
_KIMI_PINNED_SAMPLING = re.compile(r"^(?:k\d+(?:[.-]|$)|kimi-for-coding)")


#: The per-family SAMPLING POLICY table: what this app may assert about
#: ``temperature``/``top_p``, keyed on the MODEL id.
#:
#: **The defect this table exists to fix.** The app shipped a hardcoded
#: ``temperature=0.2``/``top_p=0.9`` to every provider on every turn. That pair
#: is not a conservative default — it is an INVENTED number asserted over each
#: vendor's own documented one, and a survey of the primary docs found not a
#: single major vendor whose default is anywhere near it (essentially all are
#: 1.0, with top_p 0.95). Several current families reject the parameter with a
#: hard 400, and several more accept it and silently ignore it. The reported
#: symptom was Gemini 3 looping, but that was one visible face of a general bug.
#:
#: **Why OMIT is the default answer rather than a seeded number.** An absent key
#: resolves to whatever the vendor currently considers correct, so a vendor
#: retune reaches users for free and the value can never drift stale. It is also
#: literally what Google's migration guide prescribes ("removing this
#: parameter"), and it drops an assertion this app never earned. Sending an
#: explicit value is not even neutral on aggregators: OpenRouter notes a sent
#: value "may differ from omitting it (for example, it can affect provider-side
#: cache keys)". A row therefore SEEDS a number only where the vendor documents
#: something we cannot obtain by staying silent.
#:
#: **Why the rows are keyed on the model, not the provider.** Same reasoning
#: already argued for :data:`_NO_SAMPLING_PARAMS` below: a sampling contract is
#: a property of the model, and the same weights answer on the direct route, on
#: OpenRouter and on Radient. A provider-keyed rule would fix one route and
#: leave the aggregator routes carrying the bug — which is what users actually
#: hit.
#:
#: **Independent knobs.** ``temperature`` and ``top_p`` are decided separately
#: per row because vendors diverge on them constantly (Qwen documents 0.7 with
#: top_p 0.8; Gemini 2.5 is 1.0/0.95). ``None`` means OMIT.
#:
#: Patterns read FORWARD over the generation digit (``[7-9]|\d{2,3}``) rather
#: than pinning to today's numbers: a newer generation is far likelier to keep a
#: restriction than to revert it, and the failure directions are asymmetric — a
#: false negative is a 400 or a loop on every turn, a false positive only falls
#: back to the vendor's own default. ``[.-]`` matches both spellings vendors
#: ship (``gemini-3-flash`` and ``gemini-3.8-flash``), mirroring
#: ``model/effort.py``; the ``\d{2,3}`` bound and ``(?!\d)`` guard stop an
#: 8-digit snapshot date reading as a generation number, the exact trap
#: ``_EFFORT_TABLE`` documents. Unanchored, so an aggregator prefix
#: (``google/…``) and ``:free``/``-preview``/``-thinking`` suffixes still match.
#:
#: SCOPED TO CHAT/COMPLETION sampling. Every row is derived from a vendor's
#: chat-model documentation, and ``routes/speech.py`` is a second consumer that
#: resolves speech ids (``whisper-1``, ``gpt-4o-mini-tts``) through the same
#: table. Today they all reach the OMIT fallback, which is correct for them, so
#: this is a caveat rather than a defect — but a speech id sharing a prefix with
#: a chat family would inherit reasoning that was never about speech endpoints,
#: and that is the point at which this table needs a speech-aware branch rather
#: than another row.
#:
#: FIRST MATCH WINS, so a narrower row must precede a broader one.
#: A family's sampling rule: the seeded ``temperature``/``top_p`` (``None``
#: meaning "send no key"), plus whether the vendor REJECTS a value it did not
#: ask for.
#:
#: ``rejects`` is a third state rather than a second ``None``, because the two
#: reasons to send nothing have opposite consequences for an explicit override,
#: and conflating them reopens the exact outage this table exists to close:
#:
#: * Vendor IGNORES the value (Gemini 3.x). Our default assertion is pointless,
#:   so we drop it — but a user or agent that deliberately sets one loses
#:   nothing by having it sent, so the escape hatch stays open.
#: * Vendor REJECTS the value (Anthropic ≥4.7: "all other values will be
#:   rejected with a 400 error"; OpenAI GPT-6: "Remove `temperature`,
#:   `top_p`"). An override here is not a preference, it is a turn that fails
#:   EVERY time. A stored agent ``temperature`` is the shape the server's own
#:   API examples advertise, so this is an ordinary path, not an exotic one.
#:
#: Note this cannot be expressed by comparing against a ``(None, None)``
#: sentinel: equal constant tuples are interned to one object, so two such
#: sentinels would be indistinguishable by identity and silently collapse into
#: each other.
class _SamplingPolicy(NamedTuple):
    temperature: Optional[float]
    top_p: Optional[float]
    rejects: bool = False


#: Send neither key and let the vendor's own default apply. An explicit user or
#: agent value STILL RIDES on top of this.
_OMIT_SAMPLING = _SamplingPolicy(None, None)

#: Send neither key, and SUPPRESS an explicit override too — the same judgement
#: :data:`_NO_SAMPLING_PARAMS` already makes for Claude 5+ and the o-series,
#: kept here so each family's rule sits beside the vendor citation for it.
_REJECT_SAMPLING = _SamplingPolicy(None, None, rejects=True)

_SAMPLING_POLICY: tuple[tuple[re.Pattern[str], _SamplingPolicy], ...] = (
    # -- Google ------------------------------------------------------------
    # Resolved ahead of this table via the canonical anchored helpers in
    # ``local_operator.model.ids`` (``is_gemini_4_or_later``,
    # ``is_gemini_3_or_later``, ``is_gemini_model``) so vendor/resource
    # prefixes, ``:variant`` suffixes, and ``@version`` pins classify cleanly
    # while non-Gemini lookalikes such as ``custom/xgemini-4`` are never
    # caught by unanchored ``pattern.search``.
    # -- Anthropic ---------------------------------------------------------
    # "Models released after Claude Opus 4.6 do not support setting
    # temperature. A value of 1.0 will be accepted for backwards compatibility,
    # all other values will be rejected with a 400 error."
    # (https://platform.claude.com/docs/en/api/messages.md). This is a LIVE
    # OUTAGE on 4.7/4.8: the app sent 0.2, which is exactly the rejected case.
    #
    # REJECT, not OMIT: "rejected with a 400" means an override cannot be
    # honoured either. Dropping only our own default would leave a stored agent
    # temperature failing every turn on this family — the same outage, moved
    # from the default path to the override path.
    #
    # The arm starts at 4.7 and reads forward so it cannot reach back over
    # 4.5/4.6, which genuinely honour the pair (see the fallback note below for
    # what actually happens to them). Generation 5+ is already covered by
    # _NO_SAMPLING_PARAMS.
    (re.compile(r"claude-[a-z]+-4[.-](?:[7-9]|\d{2,3})(?!\d)"), _REJECT_SAMPLING),
    # -- OpenAI ------------------------------------------------------------
    # GPT-6 Astra: "Unsupported parameters: Remove `temperature`, `top_p`, and
    # `top_logprobs`."
    # (https://developers.openai.com/api/docs/guides/latest-model.md).
    # Forward-reading over the generation digit, because the pre-existing
    # literal `gpt-5` in _NO_SAMPLING_PARAMS does not match `gpt-6-astra`.
    # UNKNOWN: GPT-5.6 is not covered by primary docs; it keeps the suppression
    # by precaution, which is both the safe direction and the already-shipped
    # behaviour (the literal `gpt-5` arm in _NO_SAMPLING_PARAMS already strips
    # the pair for the 5.x line).
    #
    # REJECT, not OMIT: "Unsupported parameters: Remove ..." is a rejection, so
    # an override must be suppressed rather than forwarded into a 400.
    (re.compile(r"gpt-(?:[5-9]|\d{2,})"), _REJECT_SAMPLING),
    # -- DeepSeek ----------------------------------------------------------
    # V4 runs with thinking ON by default, and "Thinking mode does not support
    # the temperature, top_p, presence_penalty, or frequency_penalty parameters
    # ... setting these parameters will not trigger an error but will also have
    # no effect" (https://api-docs.deepseek.com/guides/thinking_mode). Sending
    # them is pure noise.
    #
    # NOTE for future readers: DeepSeek's older task-table page recommends
    # temperature 0.0 for coding. It predates V4 and thinking mode, and
    # DeepSeek's own coding-agent benchmarks are run at 1.0/0.95 — so that row
    # is stale and must not be revived here.
    (re.compile(r"deepseek"), _OMIT_SAMPLING),
    # -- Moonshot / Kimi ---------------------------------------------------
    # The whole current lineup PINS the pair rather than honouring it: K3
    # "`temperature=1.0`, `top_p=0.95` ... are fixed; omit them from requests",
    # and K2.7 Code "will use a fixed value 1.0. Any other value will result in
    # an error." This generalises what _KIMI_PINNED_SAMPLING below already
    # established live on the coding host (HTTP 400 "invalid temperature: only
    # 1 is allowed for this model") from a host quirk to the family. That
    # narrower provider-keyed rule is retained: it is the one case with a
    # documented ROUTE difference, and it still guards ids like `k3` that carry
    # no vendor name at all.
    #
    # OMIT rather than REJECT, deliberately, even though the CURRENT lineup
    # does reject: this row also catches legacy ids (`kimi-k2-0711-preview`,
    # `moonshot-v1-128k`) that accept the pair, and a mainland-specific policy
    # is UNVERIFIED. Suppressing an override for the whole name-space would
    # take a working setting away from models that honour it, on evidence that
    # only covers the current models. The ids whose rejection IS documented and
    # was observed live keep their hard suppression through
    # _KIMI_PINNED_SAMPLING above, which is scoped to exactly those.
    (re.compile(r"kimi|moonshot"), _OMIT_SAMPLING),
    # -- Alibaba / Qwen ----------------------------------------------------
    # The one vendor publishing a real per-model default table: "Qwen3-Coder
    # series, qwen-max series ... 0.7" temperature, with top_p 0.8. Seeded
    # rather than omitted because those are model-specific numbers that differ
    # from the 1.0 the rest of the industry uses, so silence would not
    # reproduce them.
    #
    # Deliberately the DEFAULT row (0.7/0.8), not Qwen's separate coding row
    # (temperature 0.2): this app runs summarisation, commit messages and
    # compaction through the same spec as its coding turns, and 0.2 is the
    # exact assertion this table exists to stop making. Note that qwen3.8 with
    # thinking on auto-clamps temperature below 0.6 regardless.
    (re.compile(r"qwen|qwq|qvq"), _SamplingPolicy(0.7, 0.8)),
    # -- Z.AI / GLM --------------------------------------------------------
    # Honoured, but RANGE-rejected (temperature [0.0, 1.0], top_p [0.01, 1.0])
    # and silently ignored when `do_sample=false`. The defaults are per-series
    # — 1.0 for GLM-5.x/4.7/4.6 but 0.6 for the GLM-4.5 series
    # (https://docs.z.ai/api-reference/llm/chat-completion) — so any single
    # seeded number would be wrong for one series or the other. Omission is the
    # only answer correct for every series at once, and it also honours their
    # guidance to "recommend choosing only one for tuning".
    (re.compile(r"glm"), _OMIT_SAMPLING),
    # -- Mistral -----------------------------------------------------------
    # Mistral deliberately publishes no static default: it exposes
    # `default_model_temperature` per model card and directs callers to the
    # /models listing. We cannot hardcode what the vendor refuses to fix, and
    # omission lets their served default apply.
    (re.compile(r"mistral|magistral|ministral|codestral|devstral|pixtral"), _OMIT_SAMPLING),
    # -- xAI / Grok --------------------------------------------------------
    # UNKNOWN defaults: xAI's REST reference types both parameters as
    # `number | null` and states no default anywhere. Omission is the only
    # honest option; inventing 1.0 here would repeat the original mistake in a
    # new place.
    (re.compile(r"grok"), _OMIT_SAMPLING),
)

#: Providers whose models are USER-SUPPLIED, whose publisher tuning we must not
#: overrule. Keyed on the PROVIDER because that is genuinely what decides it:
#: the ids are arbitrary (``qwen3:32b``, custom Modelfiles, quantised
#: rebrands), so no id pattern can establish family membership — and the `qwen`
#: row above would otherwise seize a locally-served Qwen whose Modelfile has
#: already been tuned by whoever published it.
#:
#: Ollama's own defaults are temperature 0.8 / top_p 0.9; a model's Modelfile
#: ``PARAMETER temperature`` overrides those, and a per-request value overrides
#: the Modelfile — there is no "unset" sentinel. So sending 0.2/0.9 silently
#: DISCARDED whatever the model's publisher tuned it to (Qwen3 ships 0.7/0.8, a
#: DeepSeek-R1 Modelfile 0.6). We cannot know what the user pulled, so we must
#: not overrule what its publisher set.
_USER_SUPPLIED_MODEL_PROVIDERS = frozenset({"ollama"})

#: OpenAI introduced the public Responses route for the GPT-5 generation. The
#: direct `/v1/models` listing exposes ids but no capability flags, so an
#: uncurated current snapshot still needs a family rule; older registry rows
#: remain explicitly off through ``ModelInfo.supports_responses_api``'s default.
# Keep the established GPT-5 rule, but infer GPT-6 capabilities only for
# documented models and their dated snapshots, not an unknown future variant.
_OPENAI_RESPONSES_API = re.compile(
    r"^(?:gpt-5(?:[.-]|$)|gpt-6(?:-astra|-sol|-luna|\.1-sol|\.1-terra)" r"(?:-\d{4}-\d{2}-\d{2})?$)"
)

#: The DeepSeek-hosted models that run DeepSeek's THINKING MODE, and therefore
#: demand the reasoning echo documented on ``ModelSpec.requires_reasoning_echo``
#: (with the live measurements behind it).
#:
#: A FAMILY rule rather than a set of ids, for two reasons. The dated snapshots
#: are real ids a user can pin -- ``deepseek-v4-flash-0731`` is a shipped row
#: here and ``/models`` lists whatever the vendor currently serves -- and every
#: one of them renders the same thinking-mode template, so a literal set would
#: 400 the moment a new snapshot shipped. And the two legacy rows must stay OFF
#: for the opposite reason: ``deepseek-chat`` is the non-thinking chat model,
#: and ``deepseek-reasoner`` predates this validator -- the R1-era API REJECTED
#: an input ``reasoning_content`` outright, so a placeholder sent there would be
#: the very 400 this capability exists to prevent.
#:
#: The separator accepts a dot as well as a dash: the vendor ships dotted ids
#: (``deepseek-v4.1-flash``) beside hyphenated ones, and a family rule that
#: silently dropped a dotted id would send it a key-less request -- the exact
#: 400 this capability exists to prevent. Anchored, so it must be matched
#: against the FAMILY (see :func:`_served_model_family`) rather than against a
#: route-namespaced id: ``deepseek/deepseek-v4.1-flash`` is the same weights,
#: and an anchored rule applied to the namespaced spelling silently matches
#: nothing at all.
_DEEPSEEK_THINKING_MODELS = re.compile(r"^deepseek-(?:flash|v4)(?:[.-]|$)")


def _served_model_family(model_id: str) -> str:
    """The model's own family name, with any route NAMESPACE removed.

    Aggregators namespace what they route -- OpenRouter lists this family as
    ``deepseek/deepseek-v4.1-flash`` and Radient carries the same
    ``vendor/model`` shape -- and a HuggingFace-style id carries an owner
    prefix too. The validator this capability answers to belongs to the
    weights, not to the namespace, so every family rule here is matched against
    the LAST path segment. Exactly one namespace is dropped (whatever precedes
    the final ``/``): deeper prefixes are all the same idea, and a rule that
    stripped only a known vendor list would stop matching the day a new
    aggregator shipped.

    Only a ``/`` namespace is stripped, and that is a KNOWN limit rather than
    an oversight: ``build_model_spec`` receives the caller's model NAME, not a
    route id, so the harness's own normalised ``provider_smodel`` spelling the
    marker table above documents (``minimax_sminimax-m3``) is not a shape that
    reaches here -- no live caller passes one, and one that did would match
    nothing and silently lose the family rule. Splitting on ``:`` or ``_s`` too
    would be dead code claiming coverage it does not have; if a caller ever
    starts passing a route id, widen this and add its row to the derivation
    table at the same time (review round 1, NIT 2).
    """
    return model_id.rpartition("/")[2]


#: The native endpoint's own effort ladder for the thinking models it hosts
#: natively: it documents none/low/high/max, high by default.
_DEEPSEEK_DIRECT_EFFORTS: tuple[str, ...] = ("none", "low", "high", "max")

#: The ids that ladder is documented for -- the native endpoint's own model
#: list, NOT a family rule: ``deepseek-v4-flash-0731`` is a real id a user can
#: pin on the same endpoint and it ships no ladder at all, so a regex here would
#: offer rungs the route rejects.
_DEEPSEEK_DIRECT_MODELS = frozenset(
    {
        "deepseek-flash",
        "deepseek-v4-pro",
        "deepseek-v4-flash",
        "deepseek-v4-flash-vision-exp",
    }
)


#: The effort ladder an AGGREGATOR ROUTER route (``auto`` / ``openrouter/auto``)
#: offers, and the level it starts on.
#:
#: WHY A ROUTE-KEYED RULE, not an id-keyed ``model.effort`` table row. That
#: table is keyed on the MODEL id precisely so a route cannot change the knob
#: (``anthropic/claude-opus-5`` through an aggregator is the same weights as the
#: direct route). A router's id breaks that premise: ``auto`` is not a model at
#: all, and the same word is a LOCAL model on ``ollama/auto`` (see
#: ``discovery.is_meta_route_id``, which takes the provider for this reason).
#: So the router's ladder belongs to the ROUTE, and the route is exactly what
#: ``registry.AGGREGATOR_ROUTER_MODEL_IDS`` names.
#:
#: WHY THIS VOCABULARY. The router's product is dispatching to a frontier model
#: chosen per request, so the honest ladder is the one the AGGREGATOR documents
#: for the ``reasoning_effort`` parameter it fronts -- the three real depths
#: low/medium/high, which is both OpenAI's canonical value set and the set
#: Radient's own OpenAI-compatible request schema names for the field
#: (``internal/requests/openai.go``: "Constrains reasoning effort (low, medium,
#: high)"), PLUS the ``auto`` sentinel on the aggregators whose server resolves
#: it (see the provider split below). The alternative -- the
#: rungs of whichever model the router selects today (``deepseek/deepseek-v4.1-flash``
#: takes none/low/high/max) -- would pin this table to a selection that is random
#: by design and would offer rungs a future route rejects. A level the selected
#: model does not itself offer is mapped to the nearest rung it does by the
#: aggregator, so an aggregator-wide ladder cannot 400; the current route's own
#: top rung, ``high``, is on both sets, which is what the operator requires the
#: wire to carry.
#:
#: WHY THE LADDER IS SPLIT BY AGGREGATOR, and why the split is load-bearing
#: rather than cosmetic. The two routers front different request schemas.
#: Radient's own OpenAI-compatible schema is now readonly for an explicit
#: ``auto`` sentinel -- the SERVER interprets ``"auto"`` and resolves it to a
#: real depth (see the agent-server ``resolveEffort`` seam) -- so the ladder
#: the harness offers on ``radient``/``radient-key`` carries ``auto`` as its
#: floor AND its default. OpenRouter does NOT: it validates ``reasoning_effort``
#: against an enum it defines and rejects values outside it (measured: openclaw
#: issue #77350; it 400s on an unknown enum member), and it documents no
#: ``auto`` member, so its ladder stays the three canonical rungs and its
#: default stays ``high`` -- the level the route's current model documents.
#: One shared ladder would either 400 every OpenRouter router turn on ``auto``
#: or leave Radient's sentinel unreachable; keyed on the PROVIDER is the only
#: spelling that keeps both routes legal.
#:
#: WHY A ROUTE-KEYED RULE AT ALL, not an id-keyed ``model.effort`` table row:
#: see ``aggregator_router_effort_ladder``.
#: Radient exposes the full ``auto`` + ``EFFORT_ORDER`` ladder because
#: ``agent-server`` accepts every rung on ``radient/auto`` and clamps rungs an
#: underlying routed model does not support (e.g. ``none``/``minimal`` -> ``low``
#: and ``max`` -> ``xhigh`` on Vertex Gemini 4 Neon, ``minimal`` -> ``low`` on
#: Bedrock Terra/Haiku, ``medium`` -> ``high`` on Together DeepSeek).
#: OpenRouter keeps its three canonical rungs.
ROUTER_EFFORT_LADDERS: dict[str, tuple[str, ...]] = {
    "radient": ("auto", "none", "minimal", "low", "medium", "high", "xhigh", "max"),
    "radient-key": ("auto", "none", "minimal", "low", "medium", "high", "xhigh", "max"),
    "openrouter": ("low", "medium", "high"),
}

#: The level each router seeds when the user has set none. Radient seeds
#: ``auto`` -- the sentinel the server resolves, so the harness states the
#: route's own default dispatch intent rather than a depth it chose. OpenRouter
#: seeds ``high``: it has no ``auto`` member, and ``high`` is the level the
#: route's current model documents as its default, so the emitted body states
#: the depth already in force rather than switching reasoning on.
ROUTER_EFFORT_DEFAULTS: dict[str, str] = {
    "radient": "auto",
    "radient-key": "auto",
    "openrouter": "high",
}

#: The fallback for an aggregator router route this table has no provider entry
#: for. ``high`` rather than ``auto`` because an unknown router's schema is not
#: known to accept the sentinel -- failing back to a real rung cannot 400.
ROUTER_EFFORT_FALLBACK: tuple[str, ...] = ("low", "medium", "high")
ROUTER_EFFORT_FALLBACK_DEFAULT: str = "high"


def aggregator_router_effort_ladder(provider: str, model_id: str) -> tuple[str, ...]:
    """The effort ladder for an aggregator ROUTER route, or ``()`` for anything else.

    THE single owner of both the ladder and the "is this the router" test, so
    the builder's ladder and its seed cannot disagree about which route they
    describe. Keyed on the route (provider in ``AGGREGATOR_PROVIDERS``) AND the
    id (in ``registry.AGGREGATOR_ROUTER_MODEL_IDS``), because neither alone is
    enough: the id avoids ``ollama/auto`` and the provider avoids a vendor that
    happens to serve a model literally named ``auto``.

    The ladder is keyed on the PROVIDER too -- see :data:`ROUTER_EFFORT_LADDERS`
    for why Radient's carries the ``auto`` sentinel and OpenRouter's must not.

    ``model_id`` is the CANONICAL id ``build_model_spec`` has already stripped
    its own ``<hosting>/`` prefix from, which is why ``openrouter/auto`` arrives
    intact (the strip deliberately skips aggregator hostings, whose ids
    legitimately begin with their own name).
    """
    from local_operator.model.registry import AGGREGATOR_ROUTER_MODEL_IDS
    from local_operator.providers.registry import AGGREGATOR_PROVIDERS

    if provider in AGGREGATOR_PROVIDERS and model_id in AGGREGATOR_ROUTER_MODEL_IDS:
        return ROUTER_EFFORT_LADDERS.get(provider, ROUTER_EFFORT_FALLBACK)
    return ()


def with_router_sentinels(provider: str, model_id: str, levels: Sequence[str]) -> tuple[str, ...]:
    """A LISTING's effort ladder with the router's sentinels re-prefixed.

    Radient's listing publishes an ``auto`` row whose ``reasoning_efforts`` are
    the ROUTED model's depths (``none/low/high/xhigh/max``, later
    ``minimal..max``, once ``auto`` began routing to Muse Ember) -- a true
    statement about which depths reach upstream, so it still narrows the depth
    rungs. It never lists the ``auto`` sentinel, because the sentinel is not a
    depth: it is the instruction agent-server resolves itself
    (``resolveEffortForBinding``: the binding's ``DefaultAutoEffort``, else
    ``max``). Taking the listing wholesale dropped it, which unseeded the
    router (every born-at-default session OMITTED the field and ran the
    vendor's own default instead of the server's ``max``), clamped an explicit
    ``auto`` to the same omission, and made the desktop validators refuse an
    Auto the picker offered (operator report 2026-12-09).

    THE ONE OWNER of the rule, because every reader of a cached listing ladder
    must apply it: ``build_model_spec`` and the desktop settings-intent
    validators (``server.utils.settings_intents`` cold path and
    ``server.routes.desktop_settings_intents._validate_model``) read the same
    row, and a rule spelled in one of them is the split brain this fixes.

    An EMPTY listing ladder is a stated "no effort knob" and is left empty: a
    sentinel is only re-prefixed onto rungs the listing actually offers.
    Non-router routes, and routers whose ladder carries no sentinel
    (OpenRouter), are returned unchanged.
    """
    ladder = tuple(levels)
    router = aggregator_router_effort_ladder(provider, model_id)
    if not ladder or not router:
        return ladder
    sentinels = tuple(
        level for level in router if is_effort_sentinel(level) and level not in ladder
    )
    return (*sentinels, *ladder)


def aggregator_router_effort_default(provider: str, model_id: str) -> str | None:
    """The level an aggregator ROUTER route seeds, or ``None`` when not a router.

    The sibling of :func:`aggregator_router_effort_ladder`, split out so the seed
    is asked for the same way the ladder is rather than read from a constant the
    builder has to remember to key on the provider itself. ``None`` for every
    non-router route, which is what keeps the ``if router_levels`` branch in
    ``build_model_spec`` the only place a seed is applied on an aggregator.
    """
    from local_operator.model.registry import AGGREGATOR_ROUTER_MODEL_IDS
    from local_operator.providers.registry import AGGREGATOR_PROVIDERS

    if provider in AGGREGATOR_PROVIDERS and model_id in AGGREGATOR_ROUTER_MODEL_IDS:
        return ROUTER_EFFORT_DEFAULTS.get(provider, ROUTER_EFFORT_FALLBACK_DEFAULT)
    return None


def is_switch_into_auto_router(
    current: tuple[str, str] | None, provider: str, model_id: str
) -> bool:
    """A genuine selection change to a router that defaults to server-managed effort.

    A re-pick is not a new choice: it keeps the user's explicit depth for this
    router. Callers must check that the resolved ladder actually offers Auto and
    give any explicitly requested effort precedence.
    """
    return (
        current is not None
        and current != (provider, model_id)
        and aggregator_router_effort_default(provider, model_id) == AUTO_EFFORT
    )


def reasoning_echo_required(provider: str, model_id: str) -> bool:
    """Whether requests to ``(provider, model_id)`` must echo reasoning back.

    THE authoritative statement of the thinking-mode echo rule, and the reason
    it is a function rather than a line inside :func:`build_model_spec`: the
    capability has TWO readers now -- the spec builder, and ``ModelSpec``'s own
    construction-time derivation (``harness/types.py``), which exists because a
    spec built outside the builder silently dropped the flag and turned a
    recoverable refusal into a dead turn. Two spellings of one rule is how the
    two drift, so both call this.

    Family-keyed, not route-keyed: the validator belongs to the WEIGHTS, so the
    same id reached through an aggregator carries the same contract (see
    ``ModelSpec.requires_reasoning_echo`` for why one 200 from a lenient host is
    not evidence about the route). The legacy ``deepseek-chat`` /
    ``deepseek-reasoner`` rows stay OFF: the former does not run thinking mode,
    and the latter predates this validator -- its API rejected an input
    ``reasoning_content`` outright.

    A LOCAL user-operated server is excluded, and that exclusion is load-bearing
    rather than an optimisation. ``build_model_spec`` returns ``local_model_spec``
    for those providers before any rule runs, and this function is now reachable
    from ``ModelSpec``'s construction as well -- so without the check the two
    paths would disagree, which is the whole defect being removed. The reason the
    local route is left alone is not "the vendor is not involved": a server the
    user runs themselves has its own template and its own operator in front of
    it, so a placeholder sentence per assistant turn would be sent on a route
    nobody measured a refusal on.
    """
    from local_operator.providers.local import LOCAL_PROVIDER_IDS

    if provider in LOCAL_PROVIDER_IDS:
        return False
    return bool(_DEEPSEEK_THINKING_MODELS.match(_served_model_family(model_id.casefold())))


def deepseek_effort_ladder(provider: str, model_id: str) -> tuple[str, ...]:
    """The native ladder for a direct-DeepSeek route, or ``()`` when not one.

    The builder's own single spelling of the ladder and of the ids it is
    documented for, so ``build_model_spec`` no longer restates either inline.

    ``()`` is the honest answer for every other route -- including an
    AGGREGATOR route to these same ids, which owns its own effort gate and
    default (see ``build_model_spec``), and the dated snapshots, which the
    endpoint serves with no ladder.

    **Deliberately NOT called from ``ModelSpec``'s construction hook**, and that
    is a review outcome rather than an oversight. The ladder is not only a wire
    input: it decides whether the status band paints an effort segment at all,
    and the cold viewer and the desktop draft preview render specs built by that
    path -- so deriving it there moved a rendered surface for a backend
    resilience fix. It also gave the ladder a SECOND owner that cannot see a
    provider listing, while this function's branches below run behind
    ``build_model_spec``'s listing precedence. One owner, and it is the one that
    can resolve a listing.

    Accepts the ``<hosting>/`` qualified spelling of the id for the same reason
    :func:`build_model_spec` strips it: one string is the ``provider/model``
    spelling of a model NAME, and a caller may hand either form to either
    entry point. Idempotent -- feeding it an already-bare id strips nothing.
    """
    from local_operator.model.registry import _hosting_qualified_bare_id

    bare = _hosting_qualified_bare_id(provider, model_id)
    if bare is not None:
        model_id = bare
    if provider != "deepseek" or model_id not in _DEEPSEEK_DIRECT_MODELS:
        return ()
    return _DEEPSEEK_DIRECT_EFFORTS


#: The per-family REASONING-BOUNDARY MARKER table: the chat-template token a
#: model's provider emits at the head of the content channel, keyed on the MODEL
#: id like :data:`_SAMPLING_POLICY` and for the same reason -- the template
#: belongs to the model, so the same weights leak the same token on the direct
#: route, on OpenRouter and on Radient, and a provider-keyed rule would fix one
#: route and leave the rest carrying the defect.
#:
#: **The defect.** MiniMax M3 served through OpenRouter splits one turn across
#: two channels -- ``reasoning_content`` for the thinking, ``content`` for the
#: answer -- and the closing half of the template's boundary token is emitted at
#: the joint, so the reply the harness assembles begins with ``</mm:think>``
#: welded to a byte-perfect action batch. At the time this row was added the
#: decoder refused a reply that did not START with a JSON value
#: (``_decode_leading_json``, deliberately: it must never guess where a value
#: begins), so the whole turn was billed and discarded as ``malformed-json``.
#: Measured over the sealed campaign (329 rejection artifacts, 17 replies
#: carrying the token, all at offset 0, all CLOSING tags and zero opening tags
#: -- see ``ModelSpec.reasoning_boundary_markers`` for why that asymmetry is an
#: authorship signature rather than prose). The decoder now also reads a
#: decision behind leading junk when it is the reply's ONLY decision, so a
#: tagged reply is no longer lost by omission; the row is kept because it is
#: still the only thing that removes the token, and the reply text is what the
#: model reads back in its own history.
#:
#: **Why an empty fallback rather than a guess.** A token this table does not
#: list is not stripped, so the token stays welded to the head of the reply the
#: context carries -- the DECISION behind it is still read whenever it is the
#: reply's only one, and a reply with no readable decision keeps the ordinary
#: corrective re-prompt it has today. Adding a row is an evidence-backed claim
#: that the model's rendered chat template puts that exact string at the head of
#: the content channel; the cost of being wrong is asymmetric, because a strip
#: REMOVES bytes the model sent. Unanchored and case-insensitive, so an
#: aggregator prefix (``minimax/minimax-m3``) and the harness's own normalised
#: spelling (``minimax_sminimax-m3``, observed in a sealed run's route) both
#: match. FIRST MATCH WINS, so a narrower row must precede a broader one.
#:
#: Deliberately NOT scoped by ``_USER_SUPPLIED_MODEL_PROVIDERS``, unlike
#: sampling: that exemption exists because a per-request sampling value would
#: OVERRULE the publisher's tuning. Nothing here is an assertion about tuning --
#: the token is a property of the model's chat template whichever route renders
#: it -- so a locally-served MiniMax gets the same treatment and keeps it.
_REASONING_BOUNDARY_MARKERS: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    # -- MiniMax -----------------------------------------------------------
    # Matches ``minimax/minimax-m3`` (OpenRouter), a bare ``MiniMax-M3`` and the
    # normalised ``minimax_sminimax-m3``. Only the CLOSING token is declared:
    # zero opening tags were observed in the corpus, and declaring a token
    # nothing emits would be an unmeasured strip rather than an absorbed one.
    (re.compile(r"minimax"), ("</mm:think>",)),
)


def _reasoning_boundary_markers(model_id: str) -> tuple[str, ...]:
    """The boundary markers declared for ``model_id``; empty when unlisted.

    Split out of ``build_model_spec`` so the table's shape is testable on its
    own (the drift pin mutates it and asserts the SPEC moved), and so the
    fallback is one statement rather than one branch per caller.
    """

    lowered = model_id.casefold()
    for pattern, markers in _REASONING_BOUNDARY_MARKERS:
        if pattern.search(lowered):
            return markers
    return ()


def build_model_spec(hosting: str, model_name: str, info: ModelInfo | None = None) -> ModelSpec:
    """Derive a harness ``ModelSpec`` from the model's resolved metadata.

    Resolution goes through :func:`resolve_model_info`, NOT ``get_model_info``.
    They differ by exactly the enrichment: the bare registry lookup returns the
    ``-1`` placeholder for any model it does not ship, which this function then
    normalises to the 128k unknown default. That is how a 1M-context model ended up
    running as a 128k one — the enrichment had already learned the real window and
    the spec was built from a path that never saw it.

    It matters because the spec IS what the session runs on: compaction thresholds
    are derived from ``context_window``, so an under-reported window compacts a
    conversation that had eight times the room, and an absent one disables
    compaction until the provider rejects the request.

    The model NAME is canonicalised here, at the one boundary every path builds a
    spec through — the resume of a stored selection, a fallback hop, ``/model``,
    a tier, the server, ``ModelConfiguration`` — because ``model_id`` is not a
    label: it is what the request body carries (``providers/clients.py
    ::_build_body``, ``"model": request.model.model_id``). A caller that spells
    the name ``<hosting>/<id>``, which is this harness's own ``provider/model``
    selector spelling, would otherwise put a name the provider has never heard of
    on the wire. Measured against ``api.deepseek.com``: ``deepseek-flash`` → HTTP
    200, ``deepseek/deepseek-flash`` → HTTP 400 "The supported API model names are
    deepseek-flash, deepseek-v4-pro, but you passed deepseek/deepseek-flash."
    Canonicalising here also lets every rule below read the real id — the family
    and thinking-mode matches, the effort ladder, ``direct_deepseek``.

    The strip is ONE leading ``<hosting>/`` and only when that prefix names THIS
    hosting (see :func:`~local_operator.model.registry
    ._hosting_qualified_bare_id`), so an aggregator's genuine vendor namespace is
    never rewritten; aggregator and local hostings are excluded outright there,
    because both serve ids that legitimately begin with their own name
    (``openrouter/auto``; ``ollama/hf.co/...``).
    """
    auth_route_default = isinstance(model_name, RouteDefaultModel)
    bare_name = _hosting_qualified_bare_id(hosting, model_name)
    if bare_name is not None:
        model_name = bare_name
    from local_operator.providers.registry import (
        AGGREGATOR_PROVIDERS,
        decision_only_message,
        get_provider_definition,
        is_decision_only,
        is_media_only,
        is_speech_only,
        media_only_message,
        speech_only_message,
    )

    # NORMALISED before anything looks it up, and that is the guard's other half
    # (review round 3, MAJOR 1): ``get_provider_definition`` is a dict keyed by
    # lowercase ids, so a mixed-case spelling used to sail through every
    # decision-only check and build a spec with ``base_url=None`` — the wire's
    # ``set_model`` op takes the frame's string verbatim, and a hand-edited
    # ``config.yml`` is just as easy. Stripping too, because " deepseek" is the same
    # provider as "deepseek" to a human and was a lookup miss to the harness.
    canonical = "test" if hosting.strip().lower() == "noop" else hosting.strip().lower()
    if is_decision_only(canonical) or is_speech_only(canonical) or is_media_only(canonical):
        # THE LAST DOOR, and the one a running session reaches: this function is the
        # single chokepoint every surface that can put a model on a LIVE session
        # builds its spec through — the TUI's ``/model`` (``_cmd_model``), the
        # viewer's routed ``/model`` (``_model_slash_result``), and the wire's
        # ``set_model`` op (``ServingHandle.set_model_effort``) — and the returned
        # spec IS what the next request carries. Refusing here rather than three
        # times over is the same argument the catalogue, the ranking, the resolver
        # and the failover chain already follow: one predicate, at the boundary the
        # value crosses. Both non-chat classes land here — a decision model like
        # TypeSafe's Jev and a speech-only provider like ElevenLabs — and the
        # sentence is picked from the registry so the fact has one wording.
        #
        # Not a picker concern, which is why the catalogue's own filter cannot stand
        # in for it: ``/model <provider>/<id>`` is the documented escape hatch PAST
        # the pickers, and ``ProviderController.provider('typesafe')`` answers with
        # the real definition (it is a shipped provider with a shipped login), so
        # the TUI's unknown-provider gate waves it through.
        if is_media_only(canonical):
            fact = media_only_message(canonical)
        elif is_speech_only(canonical):
            fact = speech_only_message(canonical)
        else:
            fact = decision_only_message(canonical)
        raise ValueError(
            f"{fact} Pick a chat model instead — the " "session stays on the one it is running."
        )
    from local_operator.providers.local import LOCAL_PROVIDER_IDS, local_model_spec

    if canonical in LOCAL_PROVIDER_IDS:
        return local_model_spec(canonical, model_name)
    if info is None:
        try:
            info = resolve_model_info(canonical, model_name)
        except Exception:  # noqa: BLE001 - metadata is never worth a failed start
            info = None

    context_window = UNKNOWN_CONTEXT_WINDOW
    # 0, not ``UNKNOWN_MAX_OUTPUT``: 8192 is a NUMBER and a no-data route must not
    # assert one. ``ModelSpec.max_output_tokens`` defaults to 8192, so a spec built
    # from a placeholder row was indistinguishable from a model that really
    # publishes an 8k cap -- and ``turn_output_budget`` therefore clamped every
    # router route (``radient/auto``, ``radient-key/auto``, ``openrouter/auto``) to
    # 8192, which a reasoning-heavy turn spends entirely on thinking and returns
    # empty at ``stop_reason='length'``. The registry sentinel
    # (``aggregator_router_model_info.max_tokens = -1``) says the SELECTED model's
    # cap is unknown; that fact has to survive into the spec. 0 is already this
    # codebase's no-data value (``turn_output_budget``, ``_effective_max_tokens``)
    # and already renders as "output unknown" in the picker.
    #
    # ``UNKNOWN_MAX_OUTPUT`` itself is untouched and stays exported: it stops
    # being a SPEC default only. This was its last code reader, and the seed it
    # described is the defect, so the constant now survives as the documented
    # history its neighbours cite (``_fill_from_row`` on where a missing cap used
    # to fall back to) rather than as a live default anywhere.
    max_output = 0
    supports_images = True
    # Recorded beside the default rather than folded into it: ``True`` above is
    # the right thing to SEND an undescribed model, not a fact about it. See
    # ``ModelSpec.supports_images_stated`` for the decisions that need the fact.
    supports_images_stated = False
    # The mirror of ``supports_images`` with the OPPOSITE default, and the
    # asymmetry is deliberate (see ``ModelSpec.supports_audio_input``): a wrong
    # ``True`` spends a paid turn the model refuses, so only a stated capability
    # opens the audio door and silence keeps it closed. ``getattr`` for the same
    # stand-in reason the responses flag below documents: a duck-typed stub
    # without the field (``test_naming``'s ``SimpleNamespace``) must keep the
    # safe default rather than raise.
    supports_audio_input = False
    supports_cache = False
    supports_responses_api = False
    if info is not None:
        # Legacy sentinels: -1 means "no data", not a real limit.
        if info.context_window and info.context_window > 0:
            context_window = info.context_window
        if info.max_tokens and info.max_tokens > 0:
            max_output = info.max_tokens
        if info.supports_images is not None:
            supports_images = info.supports_images
            supports_images_stated = True
        stated_audio = getattr(info, "supports_audio_input", None)
        if stated_audio is not None:
            supports_audio_input = bool(stated_audio)
        supports_cache = info.supports_prompt_cache
        supports_responses_api = bool(getattr(info, "supports_responses_api", False))

    definition = get_provider_definition(canonical)
    if canonical == "meta-muse":
        # The subscription endpoint is Responses-only, including a newly
        # discovered model with no bundled row (not a fabricated Full alias).
        supports_responses_api = True
        supports_cache = False
    if canonical == "meta":
        # The PAYG client (``meta_model_api_client``) speaks only the Responses
        # dialect -- stateless ``store: false`` with encrypted reasoning replay,
        # which is what a Zero Data Retention team requires -- so a discovered
        # id with no bundled row must not fall back to Chat Completions.
        # Caching stays as the row states: PAYG publishes a cached-input rate.
        supports_responses_api = True
    if canonical == "openai" and _OPENAI_RESPONSES_API.search(model_name.lower()):
        supports_responses_api = True
        supports_cache = True
    lowered = model_name.lower()
    # The PROVIDER'S OWN listing wins where it speaks; its silence defers to the
    # table. Same shape as `limits_from_listing`: "our transcription is
    # second-hand, go ask" — except that here the entire table is second-hand by
    # construction, so precedence is unconditional rather than a per-row flag
    # that would always be true. Measured against a live 424-row OpenRouter
    # pull: 153 models state a ladder, our table misses 99 of them outright
    # (the reported bug: `google/gemini-3.8-flash` had no effort segment at
    # all), and of the 54 it does cover 34 disagree — all 34 in the one arm
    # that EXTRAPOLATES a family from a single transcribed model page, none in
    # the arms that transcribe a specific one. That is the whole argument for
    # precedence, and it points one way.
    #
    # The consequence to accept is that this can NARROW: `openai/gpt-5.4-pro`
    # stops offering `none`/`low` on the OpenRouter route, because the router
    # says those rungs 400 there. A rung we cannot send is not a rung.
    listing_levels = _listing_effort(canonical, model_name)
    if listing_levels is None:
        # Google's listings state no thinking ladder, and a registry-complete
        # Gemini row never reaches discovery (so the memo above stays cold for
        # it). models.dev's projection is the live second source: it is what
        # lets a model released after this build offer its real ladder
        # (``gemini-4-neon``'s ``xhigh``) instead of the table's conservative
        # family rung set. Same precedence as a listing ladder — it outranks
        # the table — and gated to the providers whose client sends the level
        # (``prices.CATALOGUE_EFFORT_PROVIDERS``).
        listing_levels = _catalogue_effort(canonical, model_name)
    # The native endpoint documents none/low/high/max, high by default. Scope
    # this to the route: aggregators own their own effort gate (and defaults).
    # Both the ladder and the echo rule come from ``model.configure``'s own
    # helpers rather than being spelled here, because ``ModelSpec``'s
    # construction hook derives the ECHO too (see ``harness/types.py``) and two
    # spellings of either rule is how the builder and a directly built spec end
    # up disagreeing about the same model. The LADDER has this one owner on
    # purpose -- it is a rendered input as well as a wire one, and a hook cannot
    # see a provider listing.
    direct_levels = deepseek_effort_ladder(canonical, model_name)
    direct_deepseek = bool(direct_levels)
    # An aggregator ROUTER route owns its own ladder, and it is checked BEFORE
    # the listing and the table for the same reason the deepseek arm is: the
    # route is the only thing that knows the router's capability (Radient's
    # listing does publish an ``auto`` row, but its ladder names the routed
    # model's depths and never the sentinel -- see the re-prefix just below the
    # ladder choice) and no ``model.effort`` row can exist
    # for a word that is a model on another provider. See
    # ``aggregator_router_effort_ladder`` for why the vocabulary is the
    # aggregator's and why this route seeds a default where every other
    # aggregator id must not.
    router_levels = aggregator_router_effort_ladder(canonical, model_name)
    # ``canonical`` gates hosting-restricted table arms: the Gemini 3+ arm's
    # ``thinkingLevel`` key was verified on google/google-vertex only, so a
    # reseller route serving the same id keeps its previous (empty) ladder
    # unless its own listing states one (``EffortSupport.hostings``).
    fallback_levels = router_levels or direct_levels or supported_efforts(model_name, canonical)
    # Whether requests to this model must echo reasoning back on every
    # assistant turn. Keyed on the MODEL FAMILY, on every route, and NOT on
    # ``direct_deepseek`` -- that flag also decides the effort ladder, and the
    # pinned 0731 snapshot runs the same thinking-mode validator while shipping
    # no ladder at all. See ``ModelSpec.requires_reasoning_echo`` for the
    # measurements, including why the earlier route-keyed form was wrong.
    requires_reasoning_echo = reasoning_echo_required(canonical, model_name)
    effort_levels = listing_levels if listing_levels is not None else fallback_levels
    # THE ROUTER'S SENTINEL SURVIVES A LISTING: see ``with_router_sentinels``.
    if listing_levels is not None:
        effort_levels = with_router_sentinels(canonical, model_name, listing_levels)
    # THE LADDER and THE SEED are two separate questions with two different
    # answers, and conflating them is what made two earlier revisions wrong.
    #
    # The ladder: the provider's own listing wins where it speaks (above), the
    # table answers its silence.
    #
    # The seed: NOTHING is seeded on an aggregator route — with ONE exception,
    # the ROUTER, argued in full at the branch below. Not the listing's
    # `default_effort`, and not the table's either. On a direct provider route
    # the table still seeds exactly as it always has.
    #
    # Why the listing's `default_effort` never seeds. The inference that made it
    # look free was that `default_effort` merely describes what happens when you
    # send nothing — so sending it explicitly should be a no-op. Measured on the
    # wire, it is FALSE: `z-ai/glm-5.3` seeded at `max` returned 3.06x the
    # reasoning tokens of omitting the key (n=12 per arm, real 200s), and
    # `mistralai/mistral-small-2603` went from a median 0 reasoning tokens
    # omitted to 167.5 with its stated `high` sent. It is also model-specific
    # (`gemini-3.8-flash` measured 0.93x, a genuine no-op), so no general
    # equivalence can be relied on — which is what a seeding rule would need.
    #
    # Why the TABLE's default does not seed there either, which is the subtler
    # half. That seed rests on Anthropic documenting `effort:"high"` as exactly
    # equivalent to omitting the parameter — but that is a documented fact about
    # ANTHROPIC'S OWN API, and on an aggregator we are not talking to it.
    # OpenRouter interposes its own reasoning gate ahead of the upstream model
    # (it publishes the gate as `reasoning.default_enabled`), and that gate
    # changes the answer. Measured, same prompt, n=10 per arm, real 200s:
    #
    #     anthropic/claude-opus-4.6     omitted   0 reasoning tokens (min 0, max 0)
    #                                   'high'   70                 (min 61, max 73)
    #     anthropic/claude-sonnet-4.6   omitted   0
    #                                   'high'  164                 (min 146, max 176)
    #     anthropic/claude-opus-5       omitted  65   'high'  67.5   <- equivalent here
    #
    # Those counts are PROMPT-DEPENDENT and are not constants of the model. The
    # arms above share one reasoning-demanding prompt, which is what makes them
    # comparable to each other; re-measured on a trivial one-line prompt, QA got
    # 0 for BOTH arms of `opus-4.6` (n=10) and 0 vs 267 on a different demanding
    # prompt. What reproduces is the DIRECTION and the asymmetry — omission
    # yields no reasoning where `high` yields some — and that is the whole basis
    # of the rule below. A future reader re-measuring with a one-liner will see
    # smaller or zero figures on both arms and should not read that as the table
    # being wrong, or "fix" the rule back on the strength of it.
    #
    # So on that route sending `high` does not restate a default, it switches
    # reasoning ON — the same defect measured for listing defaults, arriving
    # through the table instead. We therefore assert the equivalence only on the
    # route whose documentation establishes it, and omit everywhere else.
    # Omitting is the one choice that is safe without a claim: it is what the
    # user gets today if they never touch the dial, and one keystroke sets a
    # real rung.
    #
    # THE ROUTER IS THE ONE EXCEPTION, and the measurements above do not reach
    # it. Every argument in this block is about a NAMED model reached through an
    # aggregator: the seed would be a second-hand claim about a model whose own
    # API we are not talking to, and the aggregator's gate makes omission and a
    # level meaningfully different. The router is not a model — it is one
    # endpoint this module ships a row for, whose PRODUCT is dispatching to a
    # frontier model per request. On ``radient/auto`` there is no upstream model
    # to make a claim about: the level is an instruction to the router, which
    # maps it to whatever the selected route accepts. The operator's decision is
    # that the harness EMITS this level on that route rather than leaving the
    # dial invisible, and ``high`` is the level the current route's own model
    # documents as its default — so the emitted body states the depth already in
    # force on today's route rather than switching reasoning on. The exception is
    # scoped to the router id on an aggregator hosting (see
    # ``aggregator_router_effort_ladder``); every OTHER aggregator id, including
    # a vendor model genuinely named ``auto`` on a non-aggregator hosting, keeps
    # the omit rule above.
    #
    # What this costs, stated plainly: 8 OpenRouter Anthropic rows that boot
    # showing `high` today (`claude-opus-5`, `claude-sonnet-5`, `claude-fable-5*`
    # and their `:batch` twins) now boot showing `auto`. That is wire-neutral —
    # opus-5 measured 65 vs 67.5 tokens — and the band stops asserting a level
    # we cannot substantiate on that route. The direct `anthropic::claude-opus-5`
    # route is untouched and still seeds `high`.
    #
    # The wire delta that remains, stated exactly rather than as "none". On the
    # AGGREGATOR route no model sends a key it was not already sending: the
    # dotted-id repair in `model.effort` gives ~9 Anthropic ids the ladder they
    # should always have had, and they gain that ladder while sending nothing.
    # On the DIRECT Anthropic route those same dotted spellings do newly seed
    # `high` — but there the documented equivalence genuinely applies, because
    # that is the API the documentation describes. It reaches no shipped
    # registry row (all 18 are hyphenated and verified byte-identical to base);
    # it is only reachable by typing a dotted id by hand, which previously got
    # no ladder at all.
    # `AGGREGATOR_PROVIDERS`, not `PUBLIC_LISTING_PROVIDERS`: the question here
    # is whether something sits between us and the model's own API, not whether
    # its catalogue happens to be readable without a key. The two sets are equal
    # today, and this is the one that stays right if they diverge.
    if canonical in AGGREGATOR_PROVIDERS:
        # ...except the ROUTER, which is the one aggregator route this module
        # ships a row for and selects as a route. Its default is a recorded
        # intent rather than a guess about a model behind it (see
        # ``aggregator_router_effort_ladder``), so it seeds a level where an
        # arbitrary aggregator id must seed nothing. The seed is asked of
        # ``aggregator_router_effort_default`` rather than read from a constant,
        # so the ladder and the seed are keyed on the provider in ONE place and
        # cannot disagree: Radient seeds its ``auto`` sentinel, OpenRouter seeds
        # ``high``. The router branch is the consequence of the operator's
        # decision to have the harness EMIT an effort level on this route; the
        # no-seed rule stands for every other aggregator id, which is what this
        # branch and the tests around it still pin.
        if router_levels:
            # Guarded by membership for the same reason the direct branch is: a
            # listing that ever NARROWS the router's ladder must not be sent a
            # level it stopped offering, so seed nothing rather than a rung the
            # resolved ladder no longer carries.
            router_default = aggregator_router_effort_default(canonical, model_name)
            reasoning_effort = router_default if router_default in effort_levels else None
        else:
            reasoning_effort = None
    else:
        # The direct route, i.e. exactly today's behaviour and the one that must
        # not regress: 91 shipped registry rows never fetch a listing, and every
        # direct provider but Anthropic publishes no reasoning field. The
        # membership guard is for a listing that NARROWS below the table's
        # default; seed nothing rather than clamping to a neighbouring rung no
        # source stated.
        table_default = "high" if direct_deepseek else default_effort(model_name, canonical)
        if canonical == "deepseek" and info is not None and info.reasoning_default_effort:
            table_default = info.reasoning_default_effort
        reasoning_effort = table_default if table_default in effort_levels else None
    # A model with an effort ladder reasons BY DEFINITION, whatever its name
    # looks like: `claude-opus-5` matches none of the markers below — it says
    # neither "thinking" nor "reasoner" — so before the ladder existed the
    # status band reported nothing at all for the deepest-reasoning model the
    # app ships with.
    reasoning = bool(effort_levels) or any(
        marker in lowered for marker in ("o1", "o3", "reasoner", "thinking", "deep-research")
    )
    if info is not None and isinstance(getattr(info, "reasoning", None), bool):
        reasoning = bool(info.reasoning)
        if not reasoning:
            effort_levels = ()
            reasoning_effort = None
    # Keyed on the model, not on the provider that fronts it. `claude-opus-5`
    # returns 200 through OpenRouter only because the aggregator strips the
    # parameters before forwarding — the model never honoured them on either
    # route, so omitting them everywhere loses nothing that was ever real,
    # while a provider-keyed rule would keep shipping a value that is provably
    # discarded and would start 400ing the day an aggregator stops normalising.
    supports_sampling_params = _NO_SAMPLING_PARAMS.search(lowered) is None
    # The kimi coding-plan host pins temperature/top_p to fixed values and
    # 400s on any other; omitted keys pass. Unlike _NO_SAMPLING_PARAMS this
    # IS keyed on the provider too, because the same model family accepts the
    # pair on the mainland host — see _KIMI_PINNED_SAMPLING.
    if canonical == "kimi" and _KIMI_PINNED_SAMPLING.match(lowered):
        supports_sampling_params = False
    # The per-family policy. Most of these families accept the pair and then
    # ignore it, or honour it at a value nothing here should be inventing, so a
    # `None` here only means "we stop asserting" and an explicit override still
    # rides. A row marked `rejects` is the stronger case and clears
    # `supports_sampling_params` below; see _SAMPLING_POLICY for each row's
    # citation.
    #
    # A user-supplied model (ollama) never consults the id-keyed table: its ids
    # are arbitrary and its publisher's Modelfile has already set the tuning we
    # would be overwriting.
    #
    # No initial value: every branch below assigns, and seeding this with
    # DEFAULT_TEMPERATURE/DEFAULT_TOP_P left the app-wide constants looking like
    # a live default in the one file whose job is to stop them being one.
    policy: _SamplingPolicy
    if canonical in _USER_SUPPLIED_MODEL_PROVIDERS:
        policy = _OMIT_SAMPLING
    elif is_gemini_4_or_later(model_name):
        # Gemini 4+: Google's Gemini 4 Neon/Hydrogen guides specify that
        # temperature/top_p/top_k are fixed/ignored or rejected with HTTP 400
        # when out of range and instruct callers to remove them. REJECT (not
        # OMIT) so even an explicit stored agent or request override is
        # suppressed instead of leaking onto the wire and breaking cache
        # prefixes or 400ing. Resolved via the canonical anchored recognizer in
        # ``model.ids`` so lookalikes like ``custom/xgemini-4`` are never caught.
        policy = _REJECT_SAMPLING
    elif is_gemini_3_or_later(model_name):
        # Gemini 3+: "For all Gemini 3 models, we strongly recommend keeping
        # the temperature parameter at its default value of 1.0 ... we recommend
        # removing this parameter" (https://ai.google.dev/gemini-api/docs/gemini-3).
        # 3.6+ ignores custom values outright; omitting lets the default apply
        # while explicit overrides still ride on top.
        policy = _OMIT_SAMPLING
    elif is_gemini_model(model_name):
        # Gemini <=2.5 genuinely honours temperature/top_p; seeded with Google's
        # documented per-model defaults (1.0 / 0.95) to preserve a tunable knob.
        policy = _SamplingPolicy(1.0, 0.95)
    else:
        for pattern, matched_policy in _SAMPLING_POLICY:
            if pattern.search(lowered):
                policy = matched_policy
                break
        else:
            # The FALLBACK, and the most consequential row of all. Every vendor
            # default established in the survey is 1.0 or unpublished, and not
            # one is near 0.2 — so asserting the app-wide constant over a model
            # nobody has characterised is the very defect this table fixes.
            # Silence is the honest answer for an unknown model.
            #
            # This is also where Anthropic 4.5/4.6 land. They HONOUR the pair,
            # and deliberately get no row of their own: omitting yields
            # Anthropic's own 1.0, which is exactly what a row would have to
            # seed, so a row would add a maintained constant that could only
            # drift. The 4.7+ arm above is written forward purely so it cannot
            # reach back over them.
            policy = _OMIT_SAMPLING
    sampling_temperature, sampling_top_p = policy.temperature, policy.top_p
    # A vendor that REJECTS an unrequested value cannot honour an override
    # either: forwarding one is a documented HTTP 400 on every turn, which is
    # the same outage this table closes, merely moved onto the override path.
    # `supports_sampling_params` is the existing mechanism for exactly that, so
    # a rejecting row clears it rather than inventing a second suppression.
    if policy.rejects:
        supports_sampling_params = False
    # The provider's own listing may only NARROW what the table decided: a
    # stated allowlist that omits `temperature` is the aggregator telling us
    # it will not forward the key. Silence never widens an OMIT back into a
    # send — see `_listing_forbids_sampling`.
    if _listing_forbids_sampling(canonical, model_name):
        sampling_temperature = sampling_top_p = None
    # A GUARDED read, not `info.name`. `info` is duck-typed here — the legacy
    # public helpers and the tests hand in stand-ins, and `name` is the one
    # attribute name that collides with something that is not a string on almost
    # any object that has one (a `MagicMock`'s `.name` is its own identity, a
    # module's is its import path). Feeding that to a `str` pydantic field raises
    # a ValidationError, which would fail a session start over a display label.
    # Anything that is not already a string is treated as no name at all, which
    # is exactly what the readers fall back from.
    resolved_name = getattr(info, "name", "") if info is not None else ""
    if not isinstance(resolved_name, str):
        resolved_name = ""
    # The shared unknown-model singleton is named "Unknown". That word is a
    # STATUS, not a model: a live listing that fills the window but not the
    # name used to paint the status band ``Unknown`` for every unshipped id
    # (Grok 4.6 was the reported case). Treat it as no name so the band falls
    # back to the selector the operator typed.
    if resolved_name.casefold() == "unknown":
        resolved_name = ""
    resolved_id = getattr(info, "id", None)
    describes_this_model = isinstance(resolved_id, str) and _normalised_id(
        resolved_id
    ) == _normalised_id(model_name)
    if not describes_this_model:
        # The row is not ABOUT this model. Resolution degrades to a placeholder
        # whenever nothing describes the id — `ollama_default_model_info` for a
        # local tag, `anthropic_default_model_info` for an unshipped Claude,
        # `unknown_model_info` for anything else — and every one of those carries
        # a name for the PROVIDER: measured, `resolve_model_info("ollama",
        # "qwen3:32b").name` was "Ollama", so the band would have labelled every
        # local model identically and a user running two of them could not tell
        # which was answering.
        #
        # Compared under `_normalised_id` and NOT by equality, because equality
        # would throw away legitimate names. `_info_from_discovery` matches rows
        # on the normalised id and then writes the LISTING's spelling into
        # `info.id`, so a user who types the id Google's own docs show
        # (`models/gemini-2.5-pro`) resolves a row whose `id` is the bare
        # `gemini-2.5-pro` — the same model, a different string. This is the one
        # comparison in the file that has to agree with that matcher.
        resolved_name = ""
    if resolved_name:
        from local_operator.model.naming import canonical_display_name

        resolved_name = canonical_display_name(canonical, str(model_name), resolved_name)

    spec = ModelSpec(
        provider=canonical,
        model_id=str(model_name),
        auth_route_default=auth_route_default,
        bedrock_metadata=getattr(info, "bedrock_metadata", None),
        context_window=context_window,
        default_context_window=getattr(info, "default_context_window", None),
        max_context_window=getattr(info, "max_context_window", None),
        max_output_tokens=max_output,
        supports_tools=(
            bool(info.supports_tools)
            if info is not None and isinstance(getattr(info, "supports_tools", None), bool)
            else True
        ),
        supports_images=supports_images,
        supports_images_stated=supports_images_stated,
        supports_audio_input=supports_audio_input,
        supports_prompt_cache=supports_cache,
        supports_responses_api=supports_responses_api,
        requires_reasoning_echo=requires_reasoning_echo,
        base_url=_resolve_env_base_url(canonical) or (definition.base_url if definition else None),
        reasoning=reasoning,
        supports_sampling_params=supports_sampling_params,
        temperature=sampling_temperature,
        top_p=sampling_top_p,
        reasoning_efforts=effort_levels,
        reasoning_effort=reasoning_effort,
        # The seed and the restore point are the same value at build time; they
        # diverge as soon as the user picks a level, which is precisely when
        # `/effort auto` needs the original still recorded somewhere.
        reasoning_default_effort=reasoning_effort,
        # Keyed on the model id and NOT gated on the route or the provider: the
        # token is the model's chat template's, so the same weights leak it on
        # every route that renders that template. An unlisted id (and every
        # local-provider spec, which returns above) declares none, which leaves
        # the strict parser and the corrective re-prompt exactly as they were.
        reasoning_boundary_markers=_reasoning_boundary_markers(model_name),
        # Derived from the CANONICAL provider and the model together, because
        # the fast-mode dialect belongs to the route rather than to the model
        # (`model.speed` opens with why). `canonical` and not `hosting`: the
        # same normalisation the rest of this function runs on, so an alias
        # spelling of a provider cannot silently lose the dial.
        #
        # Only the AVAILABILITY is seeded. `fast_mode` starts False on every
        # freshly built spec and is carried by the CONVERSATION, never by
        # inference: fast mode is billed at a premium (Anthropic and OpenAI both
        # charge roughly double), so it is the one dial that must never arrive
        # switched on because a table happened to name the model. `/fast` is an
        # explicit opt-in, and it is now durable within its scope — the
        # `selected_model` journal row stores the dial beside the model and its
        # level, so a reopen restores the operator's choice
        # (`damianvtran/local-operator-ui#1266`) while a NEW conversation still
        # starts at standard speed.
        supports_fast_mode=supports_fast_mode(canonical, model_name),
        display_name=resolved_name,
    )
    # Only the omitted subscription ID carries route evidence without a
    # credential. A bare model name might instead be an API or gateway pick.
    return _openai_subscription_effort(spec, oauth=True) if auth_route_default else spec


# ---------------------------------------------------------------------------
# Selection validation — "could a session actually run on this pair?"
# ---------------------------------------------------------------------------


class ModelSelectionRefused(ValueError):
    """A provider/model pick no session could serve, with a stable ``code``.

    ``code`` is the machine half (the desktop draft route returns it verbatim in
    its 422 body) and ``message`` the sentence a person reads. Both are part of
    a wire contract, so they are composed ONCE, here, and every caller maps the
    exception onto its own transport rather than re-wording it.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def model_unknown_refusal(provider: str, model_id: str) -> ModelSelectionRefused:
    """``model_unknown``: the catalogue here does not offer ``provider``/``model_id``.

    One sentence for the one code, shared by :func:`validate_model_selection`
    (desktop draft, mobile peer switch) and the runtime's ``offered_only``
    switch (a remote create, ``serving._require_offered``), so the two surfaces
    cannot word the same refusal two ways (#3556 round 1, design D3 / review
    m-2). The desktop's 422 body pins this exact text.
    """
    return ModelSelectionRefused("model_unknown", f"'{model_id}' is not a model {provider} serves.")


def require_offered_model(provider: str, model_id: str, *, root: Path | None = None) -> None:
    """Local catalogue check shared by exact routing and read-only mesh readiness."""
    from local_operator.model.discovery import offered_model_ids
    from local_operator.providers.registry import (
        get_provider_definition,
        is_decision_only,
        is_media_only,
        is_speech_only,
        speech_wire_noun,
    )

    if get_provider_definition(provider) is None:
        raise ModelSelectionRefused("provider_unknown", f"'{provider}' is not a known provider.")
    if is_decision_only(provider):
        raise ModelSelectionRefused(
            "provider_decision_only",
            (
                f"'{provider}' serves decision-model calls, not chat completions, "
                "so no session can run on it."
            ),
        )
    if is_speech_only(provider):
        raise ModelSelectionRefused(
            "provider_speech_only",
            (
                f"'{provider}' serves {speech_wire_noun(provider)}, not chat completions, "
                "so no session can run on it."
            ),
        )
    if is_media_only(provider):
        raise ModelSelectionRefused(
            "provider_media_only",
            (
                f"'{provider}' serves generative media (images and video), not chat "
                "completions, so no session can run on it."
            ),
        )
    served = offered_model_ids(provider) if root is None else offered_model_ids(provider, root=root)
    if served is not None and model_id not in served:
        raise model_unknown_refusal(provider, model_id)


def validate_model_selection(
    provider: str,
    model_id: str,
    *,
    usable: Callable[[str], bool] | None = None,
) -> ModelSpec:
    """The spec ``provider``/``model_id`` resolves to, or :class:`ModelSelectionRefused`.

    ONE validator for every route that accepts a pair from outside the session
    that will run it — the desktop draft (``_draft_model_spec``) and a peer's
    remote switch (``peer_set_model``). Two copies would drift, and the drift
    fails in the direction that hurts: a pair one route accepts and the engine
    then fails on at the next turn.

    ``build_model_spec`` alone is NOT a check: measured in an isolated config
    dir, it builds ``nosuchprov/x`` (``base_url=None``) and
    ``deepseek/not-a-model`` without complaint, so a switch onto a typo would
    only fail on the next turn, reading as a network or auth error. The checks,
    in order:

    * the provider is known (``get_provider_definition``, which resolves the
      registry's legacy aliases);
    * it can serve a chat turn at all: not decision-only (such a provider 400s
      every chat completion, and ``offered_model_ids`` cannot catch it — it
      answers ``None`` for it) and not speech-only (ElevenLabs serves
      speech-to-text and no chat route);
    * the catalogue offers the model — ``None`` means "cannot enumerate offline"
      (an aggregator, a local endpoint) and is ACCEPTED, because "we have not
      looked" is not "it does not exist";
    * when ``usable`` is given, the provider has a credential the session could
      run on (``ProviderController.is_usable``: the store, an env key, or a
      provider that needs none). Optional because the desktop draft never
      checked it and its 422 contract must not move;
    * the spec builds.

    Pure apart from the catalogue cache read and the ``usable`` callable, and
    raises before anything is mutated — a refusal cannot half-switch. Callers
    run it OFF the event loop (the catalogue read and, for an unregistered
    model, the metadata resolution are blocking).
    """
    require_offered_model(provider, model_id)
    if usable is not None and not usable(provider):
        raise ModelSelectionRefused(
            "provider_unusable",
            (
                f"no usable credential for '{provider}' in that session's config — "
                f"log in there (/login {provider}) or set its API key first."
            ),
        )
    try:
        return build_model_spec(provider, model_id)
    except Exception as error:  # noqa: BLE001 — a spec we cannot build is a refusal, not a crash
        raise ModelSelectionRefused(
            "model_unavailable", f"'{model_id}' could not be resolved."
        ) from error


# ---------------------------------------------------------------------------
# Validation — legacy endpoints, table-driven
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ValidationDescriptor:
    """Where and how a provider lists its models for validation."""

    url: str
    header_style: str = "bearer"  # bearer | x-api-key | x-goog-api-key | none
    extra_headers: Mapping[str, str] = dataclasses.field(default_factory=dict)


VALIDATION_ENDPOINTS: dict[str, ValidationDescriptor] = {
    "deepseek": ValidationDescriptor("https://api.deepseek.com/v1/models"),
    "together": ValidationDescriptor("https://api.together.xyz/v1/models"),
    "openai": ValidationDescriptor("https://api.openai.com/v1/models"),
    "openrouter": ValidationDescriptor(
        "https://openrouter.ai/api/v1/models",
        extra_headers=openrouter_attribution_headers(),
    ),
    "radient": ValidationDescriptor("https://api.radienthq.com/v1/models"),
    "anthropic": ValidationDescriptor(
        "https://api.anthropic.com/v1/models",
        header_style="x-api-key",
        extra_headers={"anthropic-version": "2023-06-01"},
    ),
    "kimi": ValidationDescriptor("https://api.moonshot.cn/v1/models"),
    "alibaba": ValidationDescriptor(
        "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/models"
    ),
    "google": ValidationDescriptor(
        "https://generativelanguage.googleapis.com/v1/models", header_style="x-goog-api-key"
    ),
    "mistral": ValidationDescriptor("https://api.mistral.ai/v1/models"),
    # Authenticated listing (``GET /v1/models`` answers 401 to a bad key, verified
    # 2026-12-09); costs no inference.
    "meta": ValidationDescriptor("https://api.meta.ai/v1/models"),
    "ollama": ValidationDescriptor("http://localhost:11434/api/tags", header_style="none"),
    "xai": ValidationDescriptor("https://api.x.ai/v1/models"),
    # Validated against the coding-plan base so a key that works here is a key
    # that works for inference; the general `/api/paas/v4` listing would accept
    # keys that cannot spend coding-plan quota.
    "zai": ValidationDescriptor("https://api.z.ai/api/coding/paas/v4/models"),
}


def _check_model_exists_payload(
    hosting: str, model: str, response_data: dict[str, Any] | list[Any]
) -> bool:
    """Check if a model exists in the provider's response data.

    Payload shapes differ per provider (Google nests under ``models`` with
    ``models/`` prefixes; Ollama uses ``name``; Together returns a top-level
    JSON array; the rest use ``data`` with ``id`` or ``name``). Anthropic
    ``-latest`` aliases match by prefix.
    """
    if isinstance(response_data, list):
        models = [m for m in response_data if isinstance(m, Mapping)]
    elif hosting == "google":
        models = response_data.get("models", [])
        return any(m.get("name", "").replace("models/", "") == model for m in models)
    elif hosting == "ollama":
        models = response_data.get("models", [])
        return any(m.get("name", "") == model for m in models)
    else:
        models = response_data.get("data", [])

    if not models:
        return False

    if hosting == "anthropic" and model.endswith("-latest"):
        base_model = model.replace("-latest", "")
        return any(m.get("id", "").startswith(base_model) for m in models)

    for m in models:
        model_id = m.get("id") or m.get("name") or ""
        if model_id == model:
            return True
    return False


def validate_model(hosting: str, model: str, api_key: SecretStr | str) -> bool:
    """Validate that the model exists and the key is accepted.

    Same endpoints and semantics as the legacy chain; network errors raise
    ``requests.exceptions.RequestException`` (callers catch and report).
    """
    # ``requests`` is imported HERE, not at module scope. This module is loaded
    # by ``session_factory._prepare`` on every single session build, but the
    # only thing in it that speaks to ``requests`` is this one interactive
    # credential-validation call. Eagerly, requests costs 53.7 ms / +12.6 MB
    # RSS / +228 modules in a bare interpreter, and even alongside the httpx
    # stack the session already loads it still costs +5.8 ms / +2.9 MB / +127
    # modules — paid by every ``exec`` run that never validates a key.
    # Measured with scripts/bench_base_overhead.py; pinned by
    # tests/unit/test_import_graph.py. Note the whole ``local_operator.clients``
    # package still uses requests, so this defers the cost rather than removing
    # it: any run that reaches a client pays it then.
    import requests

    from local_operator.providers.local import LOCAL_PROVIDER_IDS, resolve_base_url

    if hosting in LOCAL_PROVIDER_IDS:
        key = api_key.get_secret_value() if isinstance(api_key, SecretStr) else str(api_key)
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        response = requests.get(
            resolve_base_url(hosting) + "/models",
            headers=headers,
            timeout=10,
            allow_redirects=False,
        )
        return response.status_code == 200 and _check_model_exists_payload(
            "openai", model, response.json()
        )
    descriptor = VALIDATION_ENDPOINTS.get(hosting)
    if descriptor is None:
        return True

    key = api_key.get_secret_value() if isinstance(api_key, SecretStr) else str(api_key)
    headers: dict[str, str] = dict(descriptor.extra_headers)
    if descriptor.header_style == "bearer":
        headers["Authorization"] = f"Bearer {key}"
    elif descriptor.header_style == "x-api-key":
        headers["x-api-key"] = key
    elif descriptor.header_style == "x-goog-api-key":
        headers["x-goog-api-key"] = key

    url = descriptor.url
    if hosting == "openrouter":
        # Honor OPENROUTER_API_BASE / OPENROUTER_BASE_URL for model validation too
        # so sandboxed or proxied runs never leak validation probes to openrouter.ai.
        from local_operator.env import resolve_openrouter_api_base

        url = f"{resolve_openrouter_api_base()}/models"

    # Byte-compatible call shape: omit the headers kwarg entirely when empty
    # (legacy tests assert the exact call arguments, e.g. ollama).
    response = requests.get(url, headers=headers) if headers else requests.get(url)
    if response.status_code == 200:
        return _check_model_exists_payload(hosting, model, response.json())
    return False


# ---------------------------------------------------------------------------
# Model info via the OpenRouter/Radient listing clients
# ---------------------------------------------------------------------------


def _extra(model: BaseModel, key: str) -> Any:
    """Read a provider field the wire schema does not declare.

    The listing schemas set ``extra="allow"``, so provider fields like
    ``context_length`` and ``top_provider`` land in ``model_extra`` instead of
    becoming declared attributes. Values are whatever JSON the provider sent,
    hence ``Any``.
    """
    return (model.model_extra or {}).get(key)


def _extra_mapping(model: BaseModel, key: str) -> Mapping[str, Any]:
    """Read an undeclared *nested object* out of the listing extras.

    Extras parsed from a live response are plain JSON dicts; a caller that
    hands the schema an already-built pydantic object instead is flattened
    back to a mapping. Anything else (a scalar, a missing key) reads as empty
    so the lookups at the call site stay uniform.
    """
    value = _extra(model, key)
    if isinstance(value, Mapping):
        return value
    if isinstance(value, BaseModel):
        return value.model_dump()
    return {}


class _UnmappableEntry(ValueError):
    """A catalogue entry that validated but whose fields could not be read.

    A subclass of ``ValueError`` on purpose. The legacy public helpers
    (:func:`get_model_info_from_openrouter` and friends) have always raised
    ``ValueError`` for "no usable answer", and callers outside this module catch
    exactly that; a fresh exception hierarchy would break them for no gain.
    Inside the module the subclass is what lets the two causes be told apart —
    "this model is not in this catalogue" is routine, while "this document says
    a context window is a dictionary" is a provider defect worth a warning.
    """


def _info_from_listing(
    listing: ListingResponse, model_name: str, template: ModelInfo, source: str
) -> ModelInfo:
    """Find ``model_name`` in a ``list_models()`` payload and describe it.

    ``listing`` is either provider's ``list_models()`` result: a ``data`` list
    of items carrying ``id``, ``description`` and ``pricing``.

    Beyond price this maps the fields the harness depends on at runtime, all of
    which used to fall through to the "unknown model" template:

    - ``context_window`` — compaction thresholds are derived from it, so an
      unknown (-1) window silently disables compaction for the whole session.
      A model routed through several providers advertises the largest window at
      the top level and the routed one under ``top_provider``; we take the
      smaller so a prompt sized to the window cannot 400 on the provider that
      actually serves it.
    - ``supports_prompt_cache`` — gates cache_control emission; inferred from
      the presence of a cache-read price.
    - ``supports_images`` — gates the snapcompact vision strategy.
    """
    for model in listing.data:
        if model.id != model_name:
            continue
        try:
            mapped = _map_entry(model, template)
        except (TypeError, ValueError, OverflowError) as exc:
            # Validation is NOT a guarantee that the mapping will succeed: the
            # listing schemas set ``extra="allow"``, so a payload whose extra
            # fields are the wrong shape validates cleanly and then blows up
            # inside `float()`/`int()`. All three types are real and reachable
            # from one upstream document:
            #
            #   {"context_length": {"max": 1000}}  -> TypeError
            #   {"context_length": "not-a-number"} -> ValueError
            #   {"context_length": NaN}            -> ValueError, since
            #                                         json.loads accepts the
            #                                         bare literal
            #   {"context_length": Infinity}       -> OverflowError, likewise
            #
            # Letting any of them escape fails session start outright — the
            # exact outcome this module exists to prevent.
            raise _UnmappableEntry(f"{source} entry for {model_name} did not map: {exc}") from exc
        # Warm the effort memo HERE too, not only in `_info_from_discovery`.
        # `configure_model` has two branches and this is the other one: passing
        # a `model_info_client` routes through this function instead, which
        # parses its own payload and never touched the memo — so
        # `build_model_spec` found it cold and fell back to `model.effort`'s
        # table. The same model then resolved a DIFFERENT ladder depending on
        # which constructor the caller used, which is precisely the
        # two-derivations-disagree failure `resolve_effort_in` exists to
        # eliminate, reintroduced one layer up. This branch is live:
        # `server/routes/speech.py` builds a client whenever an OpenRouter key
        # is set, so on that path the reported bug was simply not fixed.
        #
        # `source` is the canonical provider id ("openrouter"/"radient"), which
        # is the key `build_model_spec` reads under.
        _remember_listing_entry_effort(source, model_name, model)
        # Same raw entry, second fact: whether the aggregator's own allowlist
        # names `temperature`. Warmed here so the narrowing never has to reach
        # for the network on a paint path.
        _remember_listing_sampling_support(source, model_name, model)
        return _apply_openrouter_price_overrides(source, model_name, mapped)
    raise ValueError(f"Model not found from {source} models API: {model_name}")


def _map_entry(model: Any, template: ModelInfo) -> ModelInfo:
    """One catalogue entry as a :class:`ModelInfo`, or raise on bad field shapes.

    Split out from the search loop so the conversions live inside ONE guarded
    region. Inline, the guard would have had to wrap the loop, which would make
    a legitimate "not in this catalogue" ValueError indistinguishable from a
    payload that cannot be read.
    """
    info = template.model_copy(deep=True)
    # The template is the PROVIDER's placeholder entry, so its id and name
    # describe the aggregator ("openrouter" / "OpenRouter") rather than the
    # model. Nothing in-tree reads them today, which is exactly why it is
    # worth correcting now: the next reader will reasonably expect
    # `info.id` to identify the model it just resolved.
    info.id = model.id
    info.name = getattr(model, "name", None) or model.id
    # Providers quote price per token here; normalize to per-million.
    info.input_price = float(model.pricing.prompt) * 1_000_000
    info.output_price = float(model.pricing.completion) * 1_000_000
    info.description = model.description

    top = _extra_mapping(model, "top_provider")
    windows = [int(w) for w in (_extra(model, "context_length"), top.get("context_length")) if w]
    if windows:
        info.context_window = min(windows)
    max_out = top.get("max_completion_tokens")
    if max_out:
        info.max_tokens = int(max_out)

    modalities = _extra_mapping(model, "architecture").get("input_modalities") or []
    if modalities:
        info.supports_images = "image" in modalities
        # The same statement answers the audio question: a described list that
        # omits ``audio`` is a denial, and an absent or empty list is silence
        # that leaves the template's ``None`` deferring downstream.
        info.supports_audio_input = "audio" in modalities

    pricing_extra = model.pricing.model_extra or {}
    cache_read = pricing_extra.get("input_cache_read")
    cache_write = pricing_extra.get("input_cache_write")
    # OpenRouter quotes "input_cache_read": "0" for models with no prompt
    # caching; presence alone would flip the flag and change request shape
    # for no benefit. Require a positive price.
    if cache_read is not None and float(cache_read) > 0:
        info.supports_prompt_cache = True
        info.cache_reads_price = float(cache_read) * 1_000_000
        # Providers with implicit caching quote no write price; the read
        # price is the only signal that caching exists at all.
        info.cache_writes_price = (
            float(cache_write) * 1_000_000 if cache_write is not None else info.input_price
        )
    return info


def _remember_listing_entry_effort(provider: str, model_id: str, entry: BaseModel) -> None:
    """Warm the effort memo from a RAW listing entry, as ``_info_from_listing`` sees it.

    The sibling :func:`_remember_listing_effort` takes a ``DiscoveredModel``,
    which discovery has already parsed. This path never builds one — it reads
    the ``list_models()`` payload directly — so the ladder has to be derived
    here instead.

    It is derived through ``discovery._effort_ladder``, NOT by a second reading
    of the same JSON. That function owns the ingest rules (ascending sort,
    unknown words dropped, an entirely-unknown list reported as unstated rather
    than as a denial), and a parallel reading of the field is exactly how the
    two constructors came to disagree in the first place. One parser, two
    callers.

    Never raises: this decorates a model-info resolution that must not fail over
    a display dial, and a cold memo is a correct fallback to ``model.effort``'s
    table rather than an error.
    """
    try:
        from local_operator.model.discovery import _effort_ladder

        reasoning = _extra_mapping(entry, "reasoning")
        ladder = _effort_ladder(reasoning.get("supported_efforts"))
        if ladder:
            _store_listing_effort(provider, model_id, ladder)
    except Exception as exc:  # noqa: BLE001 — a display dial is never worth a failed start
        logger.debug("could not read %s effort ladder for %s: %s", provider, model_id, exc)


def get_model_info_from_openrouter(client: ModelListingClient, model_name: str) -> ModelInfo:
    """Model info from the OpenRouter models listing (legacy-compatible)."""
    from local_operator.model.registry import openrouter_default_model_info

    return _info_from_listing(
        client.list_models(), model_name, openrouter_default_model_info, "openrouter"
    )


def get_model_info_from_radient(client: ModelListingClient, model_name: str) -> ModelInfo:
    """Model info from the Radient models listing (legacy-compatible)."""
    from local_operator.model.registry import radient_default_model_info

    return _info_from_listing(
        client.list_models(), model_name, radient_default_model_info, "radient"
    )


def _has_real_window(info: ModelInfo) -> bool:
    """True when the registry actually knows this model's context window.

    ``-1`` and ``0`` are both "no data" sentinels in the legacy registry, and a
    placeholder entry for an aggregator carries one of them.
    """
    return bool(info.context_window and info.context_window > 0)


def _needs_enrichment(info: ModelInfo) -> bool:
    """True when a live listing could still teach us something about this model.

    The window alone was the gate, and it left nine shipped rows priced at $0
    forever — `google/gemini-2.0-pro-exp-02-05`, `google/gemini-2.0-flash-exp`,
    the `alibaba/qwen2.5-coder-*` pair and five more all carry a real window and
    no price. This module's contract names prices as one of the things enrichment
    fixes, and a row that can never enter the enrichment path can never learn one:
    the status band renders "cost unavailable" for the whole life of the install.

    A second reason to enter costs nothing when the listing turns out to be terse,
    because :func:`_info_from_discovery` takes each field only when the listing
    actually carries it — a priced-lookup that comes back priceless leaves the row
    exactly as it was. What it does cost is one listing call for such a row, which
    is why the gate stays closed for a row that has BOTH: a fully described model
    still does zero HTTP, zero cache reads and zero listing scans.

    This is the INCOMPLETENESS question only. Whether a complete row should be
    re-asked anyway is a different one — see :func:`_listing_can_correct`, which
    is what gates the provider's own listing; this predicate gates the aggregator
    leg, where "we already have an answer" really is the end of it.
    """
    return not _has_real_window(info) or not (info.input_price or info.output_price)


def _listing_can_correct(info: ModelInfo) -> bool:
    """True when the PROVIDER's own listing is worth asking, complete row or not.

    Everything :func:`_needs_enrichment` covers, plus rows whose limits are
    second-hand. ``limits_from_listing`` marks the ones whose window and
    ``max_tokens`` were transcribed out of the provider's listing on a date — the
    ten current-generation Claude rows say so in their header comment. Nothing
    about that transcription is independent knowledge, so the provider can always
    be more right than it is, and skipping the listing pins every session to
    whenever a human last copied the numbers over.

    That clause is not theoretical tidiness: it repairs a regression those rows
    caused the moment they were priced. Until then they entered enrichment through
    the PRICE clause, purely by accident of carrying `0.0` — so pricing them
    silently stopped Anthropic from ever correcting an Opus 5 window again, and a
    live `image_input.supported: false` from ever reaching the compaction
    strategy. The first of those is the exact failure (`1.8%/200k` on a 1M model)
    that the registry header blames for these rows existing at all.

    The cost is bounded and is the cost these rows already had: one listing per
    provider per TTL bucket, disk-cached, memoized per model in
    :func:`_resolve_model_info_cached`. A row that is complete AND first-hand
    still does no I/O at all.
    """
    return _needs_enrichment(info) or info.limits_from_listing


#: Sent as the bearer token when no key can be found. The listing endpoints are
#: PUBLIC catalogue data — verified: `GET https://openrouter.ai/api/v1/models`
#: returns 200 and all 340 models with no Authorization header at all, and 200
#: with a bogus one. The clients nevertheless refuse to construct on an empty
#: key, so a placeholder is what lets a keyless (or OAuth-only) install still
#: learn its real context window. If a provider ever starts gating the
#: catalogue, the request 401s and the whole path degrades to the static entry,
#: which is the same outcome as having no key today.
_PUBLIC_LISTING_TOKEN = "public-catalogue-read"


def _catalogue_api_key(provider: str, *, base: Path | None = None) -> str:
    """An explicit API key for ``provider`` from the provider store or the
    environment, else "".

    Reading ONLY ``os.environ`` was a real defect rather than a shortcut: both
    sanctioned credential flows bypass the environment. ``local-operator
    credential update OPENROUTER_API_KEY`` writes a provider-class ``LOP_PROVIDER_*``
    STORE row (``store_provider_key`` never writes the legacy file — that file has
    no writers left), and the TUI's ``/login`` writes the ``AuthStore``. So the
    users who configured credentials
    the app's own way were exactly the ones this enrichment silently skipped —
    their sessions streamed fine (the stream-time cascade reads those stores)
    while their band showed a 128k window and no cost, forever, with the failure
    recorded only at debug level. Every other key reader in the repo now goes
    through the shared store-first reader; this one was the outlier.

    The env leg goes through ``registry.provider_env_key``, which reads the
    provider-class STORE row first, then the environment — the legacy plaintext
    file it used to consult last is GONE (PR2a) —
    and does so for BOTH forms of ``env_keys`` — ``str | Callable[[], str |
    None]`` — where an ``isinstance(..., str)`` test silently drops the callable
    one. Anthropic is the only provider using it, so the reader that skipped it
    skipped precisely the provider whose listing needs a credential most: its
    catalogue 401s unauthenticated, so enrichment never ran and every unshipped
    Claude id kept the 128k unknown default.

    The OAuth store is NOT read here — see :func:`_catalogue_credential`, which
    layers it underneath this and reports which kind of secret it found.

    ``base`` is threaded from the caller's config root (R4), so a catalogue
    resolve for a host configured at a non-default root reads the store that root
    holds.
    """
    canonical = "test" if provider == "noop" else provider
    try:
        from local_operator.providers.registry import provider_env_key

        value = provider_env_key(canonical, base=base)
        if value:
            return value
    except Exception as exc:  # noqa: BLE001 - a store failure is not fatal here
        logger.debug("could not read %s key for the catalogue: %s", provider, exc)
    return ""


def _catalogue_credential(
    provider: str, *, base: Path | None = None
) -> tuple[str, bool, str | None]:
    """``(secret, is_oauth, account_id)`` for a listing call.

    The OAuth flag selects provider-specific auth, while OpenAI additionally
    requires the stored ChatGPT account id to authorize its current Codex
    catalogue. Explicit keys keep precedence and are not account-scoped.

    Order is env, then the credential file, then the OAuth store — an explicit
    variable is the operator overriding config for one run, which is the same
    precedence every other key reader in the repo uses. That order was inverted in
    practice for Anthropic: the env leg could not see a callable ``env_keys``, so
    a stored OAuth row beat an explicitly exported ``ANTHROPIC_API_KEY``.
    """
    key = _catalogue_api_key(provider, base=base)
    if key:
        return key, _env_secret_is_oauth(key), None
    return _oauth_listing_token(provider, base=base)


#: How long the synchronous listing bridge waits for its borrow thread. The
#: borrow itself is bounded well below classification's budget; this adds thread
#: startup and store teardown, and caps the caller's wait so a stuck daemon thread
#: cannot freeze the event loop it was created to protect.
_LISTING_BORROW_JOIN_S = 1.5


def _borrowed_listing_token(provider: str, *, base: Path | None = None) -> str:
    """A listing credential this device may BORROW from a mesh owner, or ``""``.

    THE MODEL PICKER'S HALF OF THE MESH CREDENTIAL RUNG. ``_oauth_listing_token``
    reads the local store only, so a provider login that exists on the head of a
    mesh leaves a node unable to list that provider's models — the same measured
    gap classification had (``docs/design/mesh-mcp-credentials.md`` §7). The
    borrow helper is the one mechanism: it returns an access token, never copies a
    refresh token, and is a no-op unless local placement says this device is a
    holder.

    Best-effort and silent: every failure is ``""``, no value is printed, logged
    or persisted here, and the caller falls back to its unchanged "no listing"
    shape.

    WHY A THREAD IN THE RUNNING-LOOP CASE: this function is synchronous (the
    catalogue/diagnostics callers are), while the borrow is async by contract.
    ``asyncio.run`` handles the ordinary path; inside a live event loop (the TUI
    can reach a listing call from a handler) it cannot nest, so the borrow runs in
    one short-lived thread with its own loop. The listing path already blocks on
    provider HTTP, so this adds no new blocking pattern.
    """
    try:
        from local_operator.network.credentials.placement import placement_for_store

        # Zero-peer devices pay nothing: no store, no client, no socket, exactly
        # the pre-slice path.
        if placement_for_store(base) is None:
            return ""
        from local_operator.network.credentials import borrowed_provider_key
        from local_operator.providers.registry import credential_provider_id

        storage = credential_provider_id(provider)
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(borrowed_provider_key(storage, base)) or ""

        outcome: list[str] = []

        def _run() -> None:
            try:
                outcome.append(asyncio.run(borrowed_provider_key(storage, base)) or "")
            except BaseException:  # noqa: BLE001 — a listing token is never worth a raise
                outcome.append("")

        worker = threading.Thread(target=_run, daemon=True)
        worker.start()
        from local_operator.model.deadline import remaining

        worker.join(timeout=remaining(_LISTING_BORROW_JOIN_S))
        return outcome[0] if outcome else ""
    except Exception as exc:  # noqa: BLE001 - metadata is never worth a failed start
        logger.debug("could not borrow a %s token for the listing: %s", provider, exc)
        return ""


def _oauth_listing_token(
    provider: str, *, base: Path | None = None
) -> tuple[str, bool, str | None]:
    """The newest stored token and account scope, or ``("", False, None)``.

    Best-effort by construction: an unreadable store, a missing table or a row
    without a token all mean "no listing", never an exception.

    Reached only when the registry could not describe a model, which is once per
    model id per TTL bucket per process — and that is measured as THREE
    constructions per boot on this tree, each opening its own connection to the
    same ``auth.db`` to run one SELECT. So it reads through the process-level
    store instead. The previous per-call open/close was justified by how rarely
    this runs; rarity is a reason the reopen looked cheap, not a reason the
    connection had to be private, and ``list_credentials`` below is a bare read
    with no routing decision attached. ``shared_auth_store`` owns the teardown,
    so this must not close it — which is also why the ``try/finally`` that used
    to wrap ``store.close()`` is gone rather than re-pointed: a ``finally`` that
    called it would close the shared connection under every other reader.

    Failures still degrade to ``("", False, None)``: the accessor can raise (a
    ``config_dir()`` that cannot be resolved, an unwritable parent for a missing
    ``auth.db``), and the ``except`` below keeps that on the "no listing" path
    exactly as the per-call store did.
    """
    try:
        from local_operator.providers.auth_store import shared_auth_store
        from local_operator.providers.registry import credential_provider_id

        storage = credential_provider_id(provider)
        if storage == "google-ai-ultra":
            return "", False, None  # The fixed plan catalogue needs no credentials.
        store = (
            shared_auth_store(db_path=base / "auth.db", config_dir=base)
            if base is not None
            else shared_auth_store()
        )
        rows = store.list_credentials(provider=storage)
        for row in reversed(rows):
            if provider == "meta-muse":
                extractor = store._oauth_key_fn(provider)
                token = extractor(row.data) if extractor is not None else ""
            else:
                token = str(row.data.get("access") or "")
            if token:
                if storage == "google-vertex" and row.credential_type == "oauth":
                    # Vertex AI's publisher catalogue needs the GCP project id in
                    # ``x-goog-user-project``; ``account_id`` stores the email.
                    project_id = (
                        row.data.get("project_id")
                        or row.data.get("org_id")
                        or os.environ.get("GOOGLE_CLOUD_PROJECT")
                        or os.environ.get("VERTEX_PROJECT")
                    )
                    return (
                        token,
                        True,
                        (str(project_id).strip() if project_id else None),
                    )
                account_id = (
                    row.data.get("account_id")
                    or row.data.get("org_id")
                    or (row.data.get("email") if provider == "meta-muse" else None)
                )
                return (
                    token,
                    row.credential_type == "oauth",
                    (str(account_id) if account_id else None),
                )
    except Exception as exc:  # noqa: BLE001 - metadata is never worth a failed start
        logger.debug("could not read a stored %s token for the listing: %s", provider, exc)
    if provider == "openai":
        # A bare borrowed token loses Codex account/auth-kind semantics and a
        # catalogue-purpose bearer could bypass inference budget restrictions.
        # Its replacement is the owner-fetched, scoped metadata reader, never
        # another secret-selection rung.
        return "", False, None
    borrowed = _borrowed_listing_token(provider, base=base)
    if borrowed:
        # The borrow returns a VALUE only (its contract is ``str | None``), so the
        # credential KIND is unknown here. Reporting a plain key is the
        # conservative reading: send it down the key wire, and a token that needed
        # the OAuth wire costs one 401 that falls back to the bundled registry —
        # exactly what "no listing" did before this rung existed. The provider
        # this path was measured for (Radient) does not branch on the flag.
        return borrowed, False, None
    return "", False, None


@dataclasses.dataclass(frozen=True)
class _CredentialScope:
    """Non-secret scope metadata derived from :func:`_catalogue_credential`.

    NEVER stores plaintext secret values: ``has_secret`` is a boolean,
    ``account_id`` is a non-secret account identifier, and ``cred_scope_hash``
    is the opaque SHA-256 scope digest used as a cache key for accountless
    ``meta-muse`` credentials.
    """

    has_secret: bool
    is_oauth: bool
    account_id: str | None
    cred_scope_hash: str | None


#: Bounded non-secret credential-scope cache keyed by ``(provider, abs_base)``.
#: Warm hits on ``resolve_model_info`` and ``cached_model_info_stale_ok`` for
#: ``openai`` / ``meta-muse`` otherwise call ``_catalogue_credential`` on every
#: call (4 broker IPCs + SQLite open + ``deny`` audit append in ``lop serve``)
#: purely to derive the non-secret cache key ``scope``.
_CREDENTIAL_SCOPE_CACHE_MAX = 64
_CREDENTIAL_SCOPE_LOCK = threading.Lock()
_CREDENTIAL_SCOPE_CACHE: OrderedDict[tuple[str, str], tuple[tuple[Any, ...], _CredentialScope]] = (
    OrderedDict()
)

#: Per-``store.db`` memo mapping ``store_path -> ((db_stat, wal_stat), digest)``.
#: ``secrets/store.db`` shares one SQLite WAL with its ``audit`` table, which
#: receives ~1,000 appends/hour from active sessions while zero rows in
#: ``secrets`` change. Hashing only non-secret ``secrets``-table metadata lets
#: unrelated audit writes avoid invalidating ``_CREDENTIAL_SCOPE_CACHE`` while
#: immediately catching any secret add/update/delete/reseal across processes.
_STORE_SECRETS_DIGEST_CACHE: OrderedDict[
    str,
    tuple[
        tuple[tuple[int, int, int, int] | None, tuple[int, int, int, int] | None],
        str,
    ],
] = OrderedDict()

# Defaults captured at module load so any monkeypatched test seam bypasses
# ``_CREDENTIAL_SCOPE_CACHE`` cleanly and runs the exact uncached path.
_DEFAULT_CATALOGUE_API_KEY = _catalogue_api_key
_DEFAULT_CATALOGUE_CREDENTIAL = _catalogue_credential
_DEFAULT_BORROWED_LISTING_TOKEN = _borrowed_listing_token
_DEFAULT_OAUTH_LISTING_TOKEN = _oauth_listing_token
_DEFAULT_PROVIDER_ENV_KEY = _provider_registry_mod.provider_env_key
_DEFAULT_PROVIDER_SECRET_VALUE = _provider_registry_mod.provider_secret_value
_DEFAULT_RESOLVE_ENV_KEY = _provider_registry_mod.resolve_env_key
_DEFAULT_ENV_SECRET_IS_OAUTH = _provider_registry_mod.env_secret_is_oauth


def _is_unpatched_attr(
    module: Any,
    attr: str,
    expected_module: str,
    expected_qualname: str,
) -> bool:
    """True when ``module.<attr>`` still appears to be its original definition."""
    fn = getattr(module, attr, None)
    if fn is None or getattr(fn, "__wrapped__", None) is not None:
        return False
    return (
        getattr(fn, "__module__", None) == expected_module
        and getattr(fn, "__qualname__", None) == expected_qualname
    )


def _credential_scope_seams_patched() -> bool:
    """True when any credential-lookup seam has been monkeypatched.

    Checks already-imported modules via ``sys.modules`` without forcing eager
    imports of ``auth_store`` or ``secrets`` on the CLI import path.
    """
    if (
        _catalogue_credential is not _DEFAULT_CATALOGUE_CREDENTIAL
        or _catalogue_api_key is not _DEFAULT_CATALOGUE_API_KEY
        or _oauth_listing_token is not _DEFAULT_OAUTH_LISTING_TOKEN
        or _borrowed_listing_token is not _DEFAULT_BORROWED_LISTING_TOKEN
        or _env_secret_is_oauth is not _DEFAULT_ENV_SECRET_IS_OAUTH
        or _provider_registry_mod.provider_env_key is not _DEFAULT_PROVIDER_ENV_KEY
        or _provider_registry_mod.provider_secret_value is not _DEFAULT_PROVIDER_SECRET_VALUE
        or _provider_registry_mod.resolve_env_key is not _DEFAULT_RESOLVE_ENV_KEY
        or _provider_registry_mod.env_secret_is_oauth is not _DEFAULT_ENV_SECRET_IS_OAUTH
    ):
        return True
    from local_operator import paths as _paths_mod

    auth_mod = sys.modules.get("local_operator.providers.auth_store")
    if auth_mod is not None:
        if not _is_unpatched_attr(
            auth_mod,
            "shared_auth_store",
            "local_operator.providers.auth_store",
            "shared_auth_store",
        ) or not _is_unpatched_attr(
            auth_mod, "default_db_path", "local_operator.providers.auth_store", "default_db_path"
        ):
            return True
        if getattr(auth_mod, "config_dir", _paths_mod.config_dir) is not _paths_mod.config_dir:
            return True
    access_mod = sys.modules.get("local_operator.secrets.access")
    if access_mod is not None and not _is_unpatched_attr(
        access_mod, "retrieve_secret", "local_operator.secrets.access", "retrieve_secret"
    ):
        return True
    keys_mod = sys.modules.get("local_operator.secrets.keys")
    if keys_mod is not None:
        if not _is_unpatched_attr(
            keys_mod, "store_path", "local_operator.secrets.keys", "store_path"
        ):
            return True
        if getattr(keys_mod, "config_dir", _paths_mod.config_dir) is not _paths_mod.config_dir:
            return True
    return False


def _resolve_scope_config_root(base: Path | None) -> Path | None:
    """Resolve ``base`` to the concrete config directory used by credential stores."""
    if base is None:
        from local_operator import paths as _paths_mod

        return _paths_mod.config_dir()
    if isinstance(base, Path):
        return base
    if isinstance(base, str):
        return Path(base)
    return None


def _file_stat(path: Path) -> tuple[int, int, int, int] | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def _wal_stat(path: Path) -> tuple[int, int, int, int] | None:
    """Stat a SQLite ``-wal`` sidecar, normalising an empty 0-byte WAL to ``None``.

    Opening a cleanly closed WAL-mode database for reading creates a 0-byte
    ``-wal`` file. Normalising 0-byte WALs to ``None`` avoids invalidating a
    freshly populated cache entry on the first read-only open, while any actual
    WAL frame write or checkpoint truncation still changes the stamp.
    """
    st = _file_stat(path)
    if st is None or st[2] == 0:
        return None
    return st


def _auth_db_stamp(
    resolved_base: Path,
) -> tuple[tuple[int, int, int, int] | None, tuple[int, int, int, int] | None]:
    auth_db = resolved_base / "auth.db"
    return (_file_stat(auth_db), _wal_stat(Path(f"{auth_db}-wal")))


def _provider_env_digest(canonical: str) -> str:
    """Non-secret SHA-256 digest of environment inputs affecting credential scope."""
    hasher = hashlib.sha256()
    env_value = _provider_registry_mod.resolve_env_key(canonical) or ""
    hasher.update(b"key:")
    hasher.update(env_value.encode("utf-8", "surrogateescape"))
    # ``env_secret_is_oauth`` checks every env var whose name contains ``OAUTH``.
    # Include a digest of those entries so adding/removing an OAuth env var
    # invalidates immediately without storing raw values in cache keys.
    oauth_vars = sorted((k, v) for k, v in os.environ.items() if "OAUTH" in k.upper())
    for name, value in oauth_vars:
        hasher.update(b"\x00")
        hasher.update(name.encode("utf-8", "surrogateescape"))
        hasher.update(b"=")
        hasher.update(value.encode("utf-8", "surrogateescape"))
    return hasher.hexdigest()


def _secrets_table_digest(resolved_base: Path) -> str | None:
    """Non-secret digest of ``secrets/store.db``'s ``secrets`` table, or ``None`` on bypass/error.

    Reads ZERO secret names or values, requires NO master key, opens ZERO broker
    sockets, and writes ZERO audit rows. Returns ``None`` whenever the store is
    in passphrase-hardened mode (``master.key.wrapped`` present without
    ``master.key``, since lock/unlock state lives only in broker RAM), returns
    ``"absent"`` when ``store.db`` does not exist, or returns ``None`` on any
    SQLite/OS error so callers fail open to uncached :func:`_catalogue_credential`.
    """
    secrets_dir = resolved_base / "secrets"
    key_stat = _file_stat(secrets_dir / "master.key")
    wrapped_stat = _file_stat(secrets_dir / "master.key.wrapped")
    if wrapped_stat is not None and key_stat is None:
        return None
    store_db = secrets_dir / "store.db"
    store_wal = Path(f"{store_db}-wal")
    stat_before = (_file_stat(store_db), _wal_stat(store_wal))
    store_key = os.path.abspath(store_db)
    if stat_before[0] is None:
        with _CREDENTIAL_SCOPE_LOCK:
            _STORE_SECRETS_DIGEST_CACHE.pop(store_key, None)
        return "absent"

    with _CREDENTIAL_SCOPE_LOCK:
        cached_entry = _STORE_SECRETS_DIGEST_CACHE.get(store_key)
        if cached_entry is not None and cached_entry[0] == stat_before:
            _STORE_SECRETS_DIGEST_CACHE.move_to_end(store_key)
            return cached_entry[1]

    import sqlite3

    uri = f"{Path(store_key).as_uri()}?mode=ro"
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=0.2)
        rows = conn.execute(
            "SELECT rowid, updated_at, key_generation, length(ciphertext), substr(nonce, 1, 4) "
            "FROM secrets ORDER BY rowid"
        ).fetchall()
    except (sqlite3.Error, OSError):
        return None
    finally:
        if conn is not None:
            with contextlib.suppress(sqlite3.Error, OSError):
                conn.close()

    hasher = hashlib.sha256()
    for rowid, updated_at, key_generation, ct_len, nonce_prefix in rows:
        hasher.update(f"{rowid}|{updated_at!r}|{key_generation}|{ct_len}|".encode("ascii"))
        if isinstance(nonce_prefix, (bytes, bytearray, memoryview)):
            hasher.update(bytes(nonce_prefix))
        elif nonce_prefix is not None:
            hasher.update(str(nonce_prefix).encode("utf-8", "surrogateescape"))
        hasher.update(b"\n")
    digest = hasher.hexdigest()

    stat_after = (_file_stat(store_db), _wal_stat(store_wal))
    if stat_after == stat_before:
        with _CREDENTIAL_SCOPE_LOCK:
            _STORE_SECRETS_DIGEST_CACHE[store_key] = (stat_before, digest)
            _STORE_SECRETS_DIGEST_CACHE.move_to_end(store_key)
            while len(_STORE_SECRETS_DIGEST_CACHE) > _CREDENTIAL_SCOPE_CACHE_MAX:
                _STORE_SECRETS_DIGEST_CACHE.popitem(last=False)
    return digest


def _has_mesh_placement_files(resolved_base: Path) -> bool:
    """Cheap stat/glob check for mesh placement files (for ``meta-muse`` borrow bypass)."""
    cred_dir = resolved_base / "network" / "credentials"
    try:
        if not cred_dir.exists():
            return False
        return any(cred_dir.glob("*/placement.json"))
    except OSError:
        return True


def _scope_from_credential(
    provider: str, credential: tuple[str, bool, str | None]
) -> _CredentialScope:
    """Derive non-secret scope metadata from a live credential tuple."""
    secret, is_oauth, account_id = credential
    normalized_acct = account_id or None
    cred_scope_hash: str | None = None
    if provider == "meta-muse" and not normalized_acct and secret:
        cred_scope_hash = "credential:" + hashlib.sha256(secret.encode()).hexdigest()
    return _CredentialScope(
        has_secret=bool(secret),
        is_oauth=bool(is_oauth),
        account_id=normalized_acct,
        cred_scope_hash=cred_scope_hash,
    )


def _credential_scope_stamp(
    provider: str, *, base: Path | None = None
) -> tuple[Path, str, tuple[Any, ...]] | None:
    """Return ``(resolved_base, abs_base, stamp)`` when scope caching is eligible, else ``None``.

    Returns ``None`` whenever caching must bypass: unsupported provider,
    monkeypatched test seams, non-path ``base``, ``meta-muse`` with mesh
    placement files present, passphrase-hardened secret store, or unreadable
    ``store.db``. Folds ``master.key`` / ``master.key.wrapped`` stats into the
    stamp so keyfile rotation or hardening invalidates immediately.
    """
    if provider not in ("openai", "meta-muse") or _credential_scope_seams_patched():
        return None
    resolved_base = _resolve_scope_config_root(base)
    if resolved_base is None:
        return None
    # ``meta-muse`` falls back to mesh-borrowed tokens when placement files exist;
    # a remote owner can rotate/revoke without touching local disk, so bypass.
    if provider == "meta-muse" and _has_mesh_placement_files(resolved_base):
        return None
    secrets_dir = resolved_base / "secrets"
    key_stat = _file_stat(secrets_dir / "master.key")
    wrapped_stat = _file_stat(secrets_dir / "master.key.wrapped")
    if wrapped_stat is not None and key_stat is None:
        return None
    secrets_digest = _secrets_table_digest(resolved_base)
    if secrets_digest is None:
        return None
    env_sig = _provider_env_digest(provider)
    auth_stat = _auth_db_stamp(resolved_base)
    stamp = (env_sig, auth_stat, secrets_digest, key_stat, wrapped_stat)
    return resolved_base, os.path.abspath(resolved_base), stamp


def _evict_credential_scope(provider: str, *, base: Path | None = None) -> None:
    """Drop the cached scope entry for ``(provider, base)``, if present."""
    resolved_base = _resolve_scope_config_root(base)
    if resolved_base is None:
        return
    cache_key = (provider, os.path.abspath(resolved_base))
    with _CREDENTIAL_SCOPE_LOCK:
        _CREDENTIAL_SCOPE_CACHE.pop(cache_key, None)


def _cached_credential_scope(
    provider: str, *, base: Path | None = None
) -> tuple[_CredentialScope, tuple[str, bool, str | None] | None]:
    """Return ``(scope_meta, live_credential_or_none)`` with cross-process coherence.

    On a cache hit with an active secret, returns ``(scope_meta, None)`` without
    touching the secret broker or ``auth.db``; callers that only need the cache
    key or paint scope never touch a secret, and an LRU miss in
    :func:`resolve_model_info` resolves the live credential once inside
    :func:`_resolve_model_info_body`. On a cache hit where no credential exists
    at all, returns ``(scope_meta, ("", False, None))`` so even a cold model
    resolution avoids redundant broker IPCs.
    """
    stamp_before_info = _credential_scope_stamp(provider, base=base)
    if stamp_before_info is None:
        cred = _catalogue_credential(provider, base=base)
        return _scope_from_credential(provider, cred), cred

    _resolved_base, abs_base, stamp_before = stamp_before_info
    cache_key = (provider, abs_base)
    with _CREDENTIAL_SCOPE_LOCK:
        cached_entry = _CREDENTIAL_SCOPE_CACHE.get(cache_key)
        if cached_entry is not None and cached_entry[0] == stamp_before:
            _CREDENTIAL_SCOPE_CACHE.move_to_end(cache_key)
            scope_meta = cached_entry[1]
            no_secret_cred = (
                ("", False, None)
                if (
                    not scope_meta.has_secret
                    and not scope_meta.is_oauth
                    and scope_meta.account_id is None
                )
                else None
            )
            return scope_meta, no_secret_cred

    cred = _catalogue_credential(provider, base=base)
    scope_meta = _scope_from_credential(provider, cred)

    # Require strict before == after across EVERY stamp component (env, auth.db,
    # secrets-table digest, master key files) before caching. If ``auth.db`` was
    # initialized on a brand-new root or any concurrent writer updated secrets,
    # auth.db, env, or keys mid-lookup, skip storing this entry so a concurrent
    # login/write can never poison the cache; the next call sees a stable stamp.
    stamp_after_info = _credential_scope_stamp(provider, base=base)
    if (
        stamp_after_info is None
        or stamp_after_info[1] != abs_base
        or stamp_after_info[2] != stamp_before
    ):
        return scope_meta, cred

    with _CREDENTIAL_SCOPE_LOCK:
        _CREDENTIAL_SCOPE_CACHE[cache_key] = (stamp_before, scope_meta)
        _CREDENTIAL_SCOPE_CACHE.move_to_end(cache_key)
        while len(_CREDENTIAL_SCOPE_CACHE) > _CREDENTIAL_SCOPE_CACHE_MAX:
            _CREDENTIAL_SCOPE_CACHE.popitem(last=False)
    return scope_meta, cred


def warm_credential_scope(provider: str, *, base: Path | None = None) -> None:
    """Populate the non-secret credential-scope cache for ``provider`` without HTTP.

    Returns early without invoking :func:`_catalogue_credential` whenever
    caching is ineligible (unsupported provider, patched seams, ``meta-muse``
    with mesh placement files that could perform a live remote borrow RPC,
    passphrase-hardened secret store, or unreadable ``store.db``).
    """
    canonical = "test" if provider.strip().lower() == "noop" else provider.strip().lower()
    if _credential_scope_stamp(canonical, base=base) is None:
        return
    _cached_credential_scope(canonical, base=base)


def _info_from_discovery(
    provider: str,
    model_name: str,
    fallback: ModelInfo,
    *,
    timeout: float | None = None,
    base: Path | None = None,
) -> ModelInfo:
    """Fill ``fallback``'s gaps from the provider's own live model listing.

    Never raises, and never returns worse data than it was given: every field is
    taken only when the listing actually has it. ``local_operator.model.discovery``
    has already merged the listing over the static registry and applied the rules
    that make a listing trustworthy — a zero price is unknown rather than free, a
    ``max_tokens`` of exactly 4096 is a lying OpenAI-compat default, an UNSTATED
    capability defers to the registry while a stated one (including a ``false``)
    is the provider's own answer — so this function is only the projection of that
    answer onto the legacy ``ModelInfo`` shape.

    ``timeout`` overrides ``discovery.DEFAULT_TIMEOUT_S``. It exists because the
    two reasons to call this are not equally urgent. When the registry cannot
    describe the model the answer is REQUIRED — the session runs with no context
    window until it arrives, so the full ceiling is the right budget and the user
    is watching a spinner for it. When the row is complete and is only being
    re-asked in case the provider has since corrected it
    (:func:`_listing_can_correct`), the answer is a bonus: a slow host must cost a
    stale-but-correct number, not the frame. That second call is reachable from a
    repaint, where ten seconds is a frozen keyboard rather than a slow start.

    ``model_name`` is passed through as discovery's ``want_id``: a stored
    document old enough to predate the model is refetched once, inside this
    same ``timeout``, before the lookup below is allowed to miss. That is what
    prices a model released this morning on its FIRST resolution rather than
    after the memo bucket rolls over at midnight.

    Imported lazily. The discovery module pulls httpx and the provider registry,
    and this branch is only reached for a model the registry does not describe;
    putting that on the import path would cost every CLI invocation.
    """
    try:
        from local_operator.model.discovery import DEFAULT_TIMEOUT_S, available_models

        secret, is_oauth, account_id = _listing_credential.get() or _catalogue_credential(
            provider, base=base
        )
        rows, status = available_models(
            provider,
            config_dir=base,
            api_key=secret or None,
            is_oauth=is_oauth,
            account_id=account_id,
            timeout=DEFAULT_TIMEOUT_S if timeout is None else timeout,
            want_id=model_name,
        )
    except Exception as exc:  # noqa: BLE001 — metadata is never worth a failed start
        logger.debug("%s discovery unavailable for %s: %s", provider, model_name, exc)
        note_unavailable(f"{provider} discovery")
        return fallback

    consulted = _leg1_listing_checked.get()
    if (
        consulted is not None
        and not is_oauth
        and not account_id
        and status in ("ok", "cached", "stale")
    ):
        # Leg 1 already inspected this provider's unscoped listing; leg 3
        # (_from_aggregator_catalogue) reads the identical public document and
        # only exists for when leg 1 could not consult it.
        consulted.add(provider)

    if provider == "openai" and is_oauth and status == "static":
        # Offline/missing-account discovery must not reintroduce API limits via
        # available_models' normal static fallback.
        return fallback
    row = next((candidate for candidate in rows if candidate.id == model_name), None)
    if row is None:
        # Exact first, normalised second: the exact hit is what every provider but
        # Google produces, and trying it alone costs one comparison per row.
        wanted = _normalised_id(model_name)
        row = next(
            (candidate for candidate in rows if _normalised_id(candidate.id) == wanted), None
        )
    if row is None:
        logger.debug("%s listing (%s) has no entry for %s", provider, status, model_name)
        return fallback

    return info_from_discovered_model(provider, model_name, row, fallback)


def info_from_discovered_model(
    provider: str, model_name: str, row: "DiscoveredModel", fallback: ModelInfo
) -> ModelInfo:
    """Project an already authenticated listing without another credential lookup.

    The HTTP catalogue and runtime resolution must share field precedence. A
    second fetch here could use a different account than the route's dependency
    and silently replace the inventory the caller was actually authorized for.
    """
    from local_operator.model.discovery import sane_listing_max_tokens

    # Keyed on the id the CALLER asked for, not on ``row.id``: the match above
    # may have gone through id normalisation, and ``build_model_spec`` looks the
    # ladder up under the selector the session was started with.
    _remember_listing_effort(provider, model_name, row)

    info = fallback.model_copy(deep=True)
    info.id = row.id
    info.name = row.name or info.name or row.id
    if provider == "google-vertex" and info.name:
        from local_operator.model.naming import canonical_display_name

        info.name = canonical_display_name(provider, info.id, info.name)
    if row.context_window > 0:
        info.context_window = row.context_window
        info.default_context_window = row.default_context_window
        info.max_context_window = row.max_context_window
    if row.max_tokens > 0:
        # Same guard as the discovery merge, applied here because this is the
        # OTHER path a listing's numbers reach a ``ModelInfo`` by — a row from
        # `available_models` that is written straight onto the info rather than
        # reconciled by `_merge_one`. Judged against the window this info now
        # carries (the row's if it supplied one), so both paths reduce an
        # implausible cap identically. See `sane_listing_max_tokens`.
        info.max_tokens = sane_listing_max_tokens(row.max_tokens, info.context_window or 0)
    if row.input_price > 0:
        info.input_price = row.input_price
    if row.output_price > 0:
        info.output_price = row.output_price
    if row.cache_read_price > 0:
        info.cache_reads_price = row.cache_read_price
        if row.cache_write_price > 0:
            info.cache_writes_price = row.cache_write_price
        elif not info.cache_writes_price:
            # A quoted cache-READ price is the only signal some providers give
            # that prompt caching exists at all; a listing that quotes no write
            # price usually caches implicitly. Falling back to the input price
            # keeps cost estimates from reading as free rather than inventing a
            # number — it under-states an Anthropic 5m write by 20%, which is
            # why a quoted write price above takes precedence.
            info.cache_writes_price = info.input_price
    if row.long_context_threshold > 0 and (
        row.long_context_input_price > 0 or row.long_context_output_price > 0
    ):
        info.long_context_threshold = row.long_context_threshold
        if row.long_context_input_price > 0:
            info.long_context_input_price = row.long_context_input_price
        if row.long_context_output_price > 0:
            info.long_context_output_price = row.long_context_output_price
        if row.long_context_cache_read_price > 0:
            info.long_context_cache_reads_price = row.long_context_cache_read_price
        if row.long_context_cache_write_price > 0:
            info.long_context_cache_writes_price = row.long_context_cache_write_price
    if row.supports_images is not None:
        # The provider's own statement, including a ``false``: ``DiscoveredModel``
        # spells "the listing did not say" as ``None``, so the only thing an
        # OR would add here is the ability to ignore a denial. ``ModelInfo``
        # already carries ``Optional[bool]`` with the same meaning, and
        # ``build_model_spec`` reads ``is not None`` before trusting it.
        info.supports_images = row.supports_images
    if row.supports_audio_input is not None:
        # Same three-state contract as ``supports_images`` above: a stated
        # ``false`` is the provider's denial of audio input, and only silence
        # defers to whatever the registry or catalogue paths supplied.
        info.supports_audio_input = row.supports_audio_input
    if row.supports_tools is not None:
        info.supports_tools = row.supports_tools
    if row.reasoning is not None:
        info.reasoning = row.reasoning
    if provider == "meta-muse":
        # The ladder does NOT ride ModelInfo: a non-scalar field would make the
        # paint path's shallow copy share state with its memo, and the
        # second-hand price leg could then leak an aggregator's route answer
        # onto a direct provider's model (pinned by
        # ``tests/unit/model/test_registry.py`` and ``test_catalogue.py``).
        # The listing read above has already warmed ``_listing_effort`` through
        # :func:`_remember_listing_effort`, which is the channel
        # ``build_model_spec`` and ``context_spec_for_access`` read.
        info.reasoning_default_effort = row.reasoning_default_effort
    elif provider == "deepseek" and row.reasoning_default_effort is not None:
        info.reasoning_default_effort = row.reasoning_default_effort
    info.supports_prompt_cache = info.supports_prompt_cache or row.supports_prompt_cache
    # Presence survives the listing cache: zero-price/false flags and valid
    # small output limits must not turn into static guesses at this last hop.
    native_fields = {
        "context_window": "context_window",
        "max_tokens": "max_tokens",
        "input_price": "input_price",
        "output_price": "output_price",
        "cache_read_price": "cache_reads_price",
        "cache_write_price": "cache_writes_price",
        "supports_prompt_cache": "supports_prompt_cache",
    }
    info.bedrock_metadata = row.bedrock_metadata
    for field in row.authoritative_fields:
        if field in native_fields:
            setattr(info, native_fields[field], getattr(row, field))
    return info


#: Seconds the price-catalogue leg and the aggregator leg may each block. Well
#: under ``discovery.DEFAULT_TIMEOUT_S`` (10.0) because they run BEHIND the
#: provider's own listing on the same synchronous call — two default ceilings
#: would be a 20s session start for one unresolvable model — and because they
#: are reachable from the TUI's 1 Hz poll. Enrichment that cannot be had in
#: three seconds is worth skipping until the next TTL bucket; the row degrades
#: to "cost unavailable", which is the honest pre-existing state.
_AGGREGATOR_TIMEOUT_S = 3.0
_PRICE_CATALOGUE_TIMEOUT_S = _AGGREGATOR_TIMEOUT_S

#: Seconds a NON-BLOCKING listing refresh may take — the case where the registry
#: already has a usable answer and is only checking whether the provider has since
#: corrected it (see :func:`_listing_can_correct`). Short because this path is
#: reachable from a TUI repaint rather than from a spinner: the full
#: ``discovery.DEFAULT_TIMEOUT_S`` there is a frozen keyboard, and the cost of
#: giving up is a number that is stale rather than a number that is missing.
_REFRESH_TIMEOUT_S = 2.0


def _remaining_budget(started: float) -> float:
    """What is left of one resolution's total listing budget, in seconds.

    Resolution can consult up to three listings — the provider's own, the
    keyless price chain (models.dev, then OpenRouter's public listing on a
    models.dev miss), and (for an aggregator's own ids) the aggregator's own
    listing. Given a ceiling each, they compose into their SUM, so a model none
    can describe blocks for all of them. One deadline across the legs keeps the later
    ones free in the common case (the first answers in tens of milliseconds) and
    bounds the pathological one at the single ceiling every caller of this module
    already budgets for.

    Which leg gets STARVED by that is a deliberate priority, not an accident of
    ordering, and inverting it would be a real regression. On a degraded network
    this tends to yield a window but no price, because leg 1 supplies the limits
    and leg 2 is the only source of money for a direct provider. That is the right
    way round: the window is load-bearing — the compaction threshold derives from
    it, and getting it wrong 400s the turn — while a missing price costs a status
    segment that already knows how to say "unavailable".

    Floored just above zero rather than at it: ``httpx`` reads ``timeout=0`` as
    "fail immediately", which is the correct OUTCOME here but arrives as a
    connect error in the log rather than as the deliberate skip it is. A few
    milliseconds says the same thing without the noise.
    """
    from local_operator.model.discovery import DEFAULT_TIMEOUT_S

    return max(0.01, DEFAULT_TIMEOUT_S - (time.monotonic() - started))


def _fill_from_row(info: ModelInfo, row: "DiscoveredModel", *, provider: str = "") -> ModelInfo:
    """``info`` with its HOLES filled from a second-hand catalogue row.

    .. note::
       ``sane_listing_max_tokens`` is imported lazily below for the same reason
       every other reference to ``model.discovery`` in this module is: that
       module pulls httpx and the provider registry, and this file is on the
       CLI's import path.

    Shared by the price-catalogue and aggregator legs, which have the same
    contract: every field is taken ONLY where the direct sources left one. The
    provider's own answer is authoritative where it exists and can legitimately
    differ from what a catalogue exposes — OpenRouter advertises the largest
    window across its routes, which is the wrong number for a specific upstream
    endpoint. ``supports_images`` is not taken at all: it carries a three-valued
    contract (see :func:`_info_from_discovery`) in which a stated ``false`` is
    the PROVIDER's denial, and a second-hand listing has no standing to issue
    one. ``supports_prompt_cache`` is inferred from a quoted cache-read price,
    the same inference :func:`_info_from_discovery` makes and only ever widening.
    """
    from local_operator.model.discovery import sane_listing_max_tokens

    info = info.model_copy(deep=True)
    if not (info.input_price or info.output_price):
        info.input_price = row.input_price
        info.output_price = row.output_price
        if row.cache_read_price > 0:
            info.cache_reads_price = row.cache_read_price
            info.supports_prompt_cache = True
            if row.cache_write_price > 0:
                info.cache_writes_price = row.cache_write_price
            elif not info.cache_writes_price:
                # A catalogue that quotes a read price and no write price. The
                # input price is the closest defensible stand-in — it under-states
                # an Anthropic 5m write by 20% (1.25x base), which is why a quoted
                # write price above wins and this is only the floor.
                info.cache_writes_price = info.input_price
    if (
        not info.long_context_threshold
        and row.long_context_threshold > 0
        and (row.long_context_input_price > 0 or row.long_context_output_price > 0)
    ):
        info.long_context_threshold = row.long_context_threshold
        if row.long_context_input_price > 0:
            info.long_context_input_price = row.long_context_input_price
        if row.long_context_output_price > 0:
            info.long_context_output_price = row.long_context_output_price
        if row.long_context_cache_read_price > 0:
            info.long_context_cache_reads_price = row.long_context_cache_read_price
        if row.long_context_cache_write_price > 0:
            info.long_context_cache_writes_price = row.long_context_cache_write_price
    from local_operator.model.naming import (
        canonical_display_name,
        is_missing_or_echo_name,
    )

    if is_missing_or_echo_name(info.name, info.id) and row.name:
        info.name = row.name
    if provider == "google-vertex" and info.name:
        info.name = canonical_display_name(provider, info.id, info.name)
    if info.supports_audio_input is None and row.supports_audio_input is not None:
        # Three-state contract (prices.py OQ-2): only silence defers; an
        # explicit False/True from the provider's own listing or static row
        # stays untouched, and supports_images is never taken from here.
        info.supports_audio_input = row.supports_audio_input
    if not _has_real_window(info) and row.context_window > 0:
        # A missing window is not cosmetic and not merely a rendering gap: the
        # compaction threshold is derived from it, so an unknown window disables
        # compaction for the session and the turn eventually 400s on the
        # provider's real limit. The band's `311.0k/—` is the visible half.
        info.context_window = row.context_window
    # Independent of the window: an OpenAI-shaped gateway can quote a context
    # length and no completion cap, and the ROW's cap is worth taking where the
    # direct sources left none -- a stated cap NARROWS the ask, and a model with a
    # real 8k limit asked for 131,072 is a 400 or a silent cut.
    #
    # What this comment used to say is the defect that was fixed here: a missing
    # ``max_tokens`` fell back to ``UNKNOWN_MAX_OUTPUT`` (8192) in the SPEC builder,
    # "which truncates a long answer with no error". The fallback is gone -- a
    # no-data route now carries ``0`` and the budget fills it with the policy
    # ceiling (see ``build_model_spec``), so the fill below is no longer a guard
    # against an invented 8k cap; it is how a real, stated cap still reaches the
    # spec. ``None`` and ``-1`` are both "no data" here, same as the window.
    if not (info.max_tokens and info.max_tokens > 0) and row.max_tokens > 0:
        # Guarded like the other two listing paths: this row is second-hand
        # catalogue data (models.dev, or an aggregator's document), so it can
        # carry the same window-fraction formula a provider listing does.
        info.max_tokens = sane_listing_max_tokens(row.max_tokens, info.context_window or 0)
    return info


def _from_price_catalogue(
    provider: str, model_id: str, info: ModelInfo, *, timeout: float | None = None
) -> ModelInfo:
    """Fill a model's price and limit holes from the ranked keyless price chain.

    The second leg of resolution, reached when the registry and the provider's
    own listing together could not finish the job — which for every DIRECT
    provider is the normal outcome rather than a failure: none of them quote money
    in their listing. The chain (``prices.price_row``) is models.dev FIRST, then
    OpenRouter's public listing under the provider's vendor namespace ONLY when
    models.dev has no priced row for the id, then nothing (the registry row the
    caller already holds). Two independent sources because one community JSON is
    a single point of failure — a day-0 gap or an outage there would unprice
    every direct provider at once — and OpenRouter used to be the ONLY source,
    which is how a six-hour-old document ran a session at $0.00 the day
    ``claude-fable-5-1`` shipped. Neither source overrides a price the provider
    itself quoted, and OpenRouter never overrides models.dev. See
    :mod:`local_operator.model.prices` for what each document is and why they
    are trusted for prices and limits but not capabilities.

    Never raises and never returns worse data than it was given. ``timeout`` is
    what the CALLER has left of the whole resolution's budget, capped at this
    leg's own ceiling: it is pure enrichment stacked BEHIND the provider's
    listing and is reachable from the TUI's 1 Hz poll (via
    ``refresh_model_info_background``'s executor thread), where a 10s stall on
    a 4.4 MB cold download is input lag rather than a slow start.
    """
    try:
        from local_operator.model.prices import price_catalogue_row

        budget = (
            _PRICE_CATALOGUE_TIMEOUT_S
            if timeout is None
            else min(_PRICE_CATALOGUE_TIMEOUT_S, timeout)
        )
        row = price_catalogue_row(provider, model_id, timeout=budget)
    except Exception as exc:  # noqa: BLE001 — metadata is never worth a failed start
        logger.debug("price catalogue unavailable for %s/%s: %s", provider, model_id, exc)
        note_unavailable("price catalogue")
        return info
    if row is None:
        logger.debug("price catalogue has no entry for %s/%s", provider, model_id)
        return info
    if not (row.input_price > 0 or row.output_price > 0 or row.context_window > 0):
        # A key with no cost and no limit answers neither question this leg is
        # here for; models.dev carries such stubs for plan catalogues.
        return info
    return _fill_from_row(info, row, provider=provider)


def _from_aggregator_catalogue(
    provider: str, model_id: str, info: ModelInfo, *, timeout: float | None = None
) -> ModelInfo:
    """Describe an AGGREGATOR's own model from its public listing, as a last resort.

    In practice ``openrouter/*`` ids only. The gate is ``AGGREGATOR_PROVIDERS``,
    but the lookup below needs a listing readable with NO credential, and of the
    aggregators only OpenRouter's is public (``PUBLIC_LISTING_PROVIDERS``);
    Radient's needs a key, so a ``radient/*`` id returns ``info`` untouched from
    this leg and relies on leg 1 having read its listing with the credential.
    Leg 1 has normally already priced OpenRouter's ids too; this leg survives
    for the case where leg 1 was unavailable (a credential lookup that raised)
    and the public OpenRouter document can still answer.

    It used to be the ONLY price source for DIRECT providers too, through a
    per-provider namespace map. That map now lives in
    ``prices.OPENROUTER_NAMESPACE`` and is the SECONDARY step of leg 2's chain,
    behind models.dev; a direct-provider id this function is handed is returned
    untouched, so that OpenRouter can never be consulted for one outside the
    chain's ranking.

    Every field is taken ONLY where the direct sources left a hole
    (:func:`_fill_from_row`). Never raises and never returns worse data than it
    was given.
    """
    from local_operator.providers.registry import AGGREGATOR_PROVIDERS

    if provider not in AGGREGATOR_PROVIDERS:
        return info
    try:
        from local_operator.model.discovery import (
            PUBLIC_LISTING_PROVIDERS,
            available_models,
        )

        # Radient's listing needs a key; only a PUBLIC listing can be read here
        # with no credential at all.
        if provider not in PUBLIC_LISTING_PROVIDERS:
            return info
        # Two ceilings, whichever is smaller — see `_from_price_catalogue`.
        budget = _AGGREGATOR_TIMEOUT_S if timeout is None else min(_AGGREGATOR_TIMEOUT_S, timeout)
        rows, _status = available_models(provider, api_key=None, timeout=budget, want_id=model_id)
    except Exception as exc:  # noqa: BLE001 — metadata is never worth a failed start
        logger.debug("aggregator catalogue unavailable for %s/%s: %s", provider, model_id, exc)
        note_unavailable(f"{provider} aggregator catalogue")
        return info

    # Priced rows only. An unpriced aggregator row is a routing stub that can
    # answer neither of the two questions this leg is here for.
    row = next(
        (r for r in rows if r.id == model_id and (r.input_price > 0 or r.output_price > 0)), None
    )
    if row is None:
        logger.debug("aggregator catalogue has no priced entry for %s/%s", provider, model_id)
        return info
    return _fill_from_row(info, row)


#: Aggregator ``vendor/model`` namespace -> shipped direct registry hosting id.
#: Mirrors ``prices.OPENROUTER_NAMESPACE`` in reverse so offline/clock-shifted
#: hosts (where live OpenRouter HTTPS discovery fails TLS verification) can
#: still resolve shipped pricing, cache discounts, and context windows for
#: known vendor models instead of degrading to ``cost_unknown=True`` and 128k /
#: legacy 24-frame cache wipes. Aggregator-owned namespaces (``openrouter/*``,
#: ``radient/*``) are deliberately absent so router ids keep their own rows.
_AGGREGATOR_VENDOR_TO_HOSTING: dict[str, str] = {
    "anthropic": "anthropic",
    "openai": "openai",
    "google": "google",
    "deepseek": "deepseek",
    "mistralai": "mistral",
    "mistral": "mistral",
    "x-ai": "xai",
    "xai": "xai",
    "qwen": "alibaba",
    "alibaba": "alibaba",
    "moonshotai": "kimi",
    "kimi": "kimi",
    "z-ai": "zai",
    "zai": "zai",
    "meta": "meta",
}

#: Dotted version separator (``5.5`` -> ``5-5``) — inverse of
#: ``ids._DOTTED_VERSION_RE`` so OpenRouter's dotted Anthropic ids
#: (``anthropic/claude-sonnet-5.5``) match hyphenated registry rows
#: (``claude-sonnet-5-5``).
_HYPHENATED_VERSION_RE = re.compile(r"(?<=\d)\.(?=\d)")


def _aggregator_vendor_registry_fallback(model_id: str) -> ModelInfo | None:
    """Resolve an aggregator ``vendor/model`` id against the shipped vendor row.

    Returns a copy preserving ``id=model_id`` with ``limits_from_listing=True``
    (so online live aggregator discovery STILL runs and overrides pricing,
    window, capabilities, and effort ladders) and ``supports_responses_api=False``
    (aggregators own their wire dialect). Returns ``None`` for non-namespaced
    ids, aggregator-owned routers, ``:free`` variants (never assign paid vendor
    rates to a zero-dollar free tier), or unshipped vendor ids.
    """
    if "/" not in model_id:
        return None
    vendor, rest = model_id.split("/", 1)
    hosting = _AGGREGATOR_VENDOR_TO_HOSTING.get(vendor.strip().casefold())
    if hosting is None or not rest:
        return None

    base_model, sep, variant = rest.partition(":")
    base_model = base_model.strip()
    if not base_model:
        return None
    # Reject empty trailing ":" (malformed id) and never stamp paid
    # direct-vendor pricing onto a ``:free`` aggregator route.
    if sep:
        variant_norm = variant.strip().casefold()
        if not variant_norm or variant_norm == "free":
            return None

    candidates: list[str] = []
    for candidate in (
        base_model,
        base_model.casefold(),
        _HYPHENATED_VERSION_RE.sub("-", base_model),
        _HYPHENATED_VERSION_RE.sub("-", base_model.casefold()),
        *id_spellings(base_model),
        *id_spellings(base_model.casefold()),
    ):
        if candidate and candidate not in candidates:
            candidates.append(candidate)

    matched: ModelInfo | None = None
    for candidate in candidates:
        try:
            row = get_model_info(hosting, candidate)
        except (ValueError, KeyError):
            row = None
        if row is not None and row is not unknown_model_info:
            matched = row
            break

    if matched is None:
        resolver = _FAMILY_MODEL_RESOLVERS.get(hosting)
        if resolver is not None:
            for candidate in candidates:
                family = resolver(candidate)
                if family is not None:
                    matched = family
                    break

    if matched is None:
        return None

    return matched.model_copy(
        deep=True,
        update={
            "id": model_id,
            "limits_from_listing": True,
            "supports_responses_api": False,
            "recommended": False,
        },
    )


def _apply_openrouter_price_overrides(provider: str, model_id: str, info: ModelInfo) -> ModelInfo:
    # Apply verified OpenRouter live-billing overrides after catalogue/discovery
    # lookups so upstream list prices (e.g. Anthropic's $0.20 cache-read quote
    # vs OpenRouter's live $0.10 wire tariff) never clobber the true 0.04 ratio.
    if provider != "openrouter":
        return info
    base_or_id = model_id.partition(":")[0].strip().casefold()
    or_overrides = _OPENROUTER_PRICE_OVERRIDES.get(base_or_id)
    if not or_overrides:
        return info
    return info.model_copy(update=or_overrides)


def _registry_fallback(provider: str, model_id: str) -> ModelInfo:
    """What the registry can say about ``model_id``, or the best stand-in for it.

    Four answers in descending order of confidence:

    1. The shipped row for exactly this id.
    2. For aggregator providers (``openrouter``, ``radient``, ``radient-key``),
       the shipped vendor row behind ``vendor/model`` when the aggregator's own
       dispatch only returned its blank placeholder — marked
       ``limits_from_listing=True`` so live discovery still wins online, while
       keeping pricing/context/cache-discount ratios accurate on offline or
       clock-shifted hosts.
    3. The model's FAMILY, where the provider has one that can be read out of the
       id — see :func:`anthropic_family_model_info`. This is what keeps a dated
       snapshot of a shipped model (``claude-opus-5-20260112``) on its family's
       real 1M window instead of a family-blind floor.
    4. A per-provider template.

    The global ``unknown_model_info`` is the right answer only for a provider we
    know nothing structural about. For Anthropic it is actively wrong: an unshipped
    Claude id would keep 128k/8192/no-cache — numbers no Claude generation has ever
    had. The template carries the family floor instead, in the same shape
    ``openrouter_default_model_info`` and ``radient_default_model_info`` already use
    for the aggregators.

    The template's id and name are overwritten so a placeholder shared by every
    unknown id of a provider cannot leak its identity ("Anthropic Claude") into a
    band that is meant to name the model the session is running. A family resolver
    owns those two fields itself, because only it knows whether the match was the
    same model under another spelling (keep the real name) or a newer generation
    inheriting limits (the name would be a lie).

    The same overwrite applies to the global ``unknown_model_info`` singleton.
    Returning it as-is is how a live xAI listing that carries a 500k window and
    no display name painted the status band ``Unknown``: discovery copies the
    fallback, fills the window, and keeps the placeholder's name because an
    empty listing name is treated as "no name" rather than "this model is
    called Unknown". The id is this model's; the name must be too.
    """
    try:
        info = get_model_info(provider, model_id)
    except (ValueError, KeyError):
        info = None
    is_aggregator_placeholder = (
        info is openrouter_default_model_info or info is radient_default_model_info
    )
    if info is not None and info is not unknown_model_info and not is_aggregator_placeholder:
        return info

    if is_aggregator_placeholder or provider == "radient-key":
        vendor_fallback = _aggregator_vendor_registry_fallback(model_id)
        if vendor_fallback is not None:
            return _apply_openrouter_price_overrides(provider, model_id, vendor_fallback)
        if info is not None:
            return info

    resolver = _FAMILY_MODEL_RESOLVERS.get(provider)
    family = resolver(model_id) if resolver is not None else None
    if family is not None:
        return family

    template = _UNKNOWN_MODEL_TEMPLATES.get(provider)
    if provider == "bedrock":
        from local_operator.providers.bedrock.models import capabilities_for

        if capabilities_for(model_id).protocol == "anthropic":
            template = anthropic_default_model_info
    if template is not None:
        return template.model_copy(deep=True, update={"id": model_id, "name": model_id})
    if info is not None:
        return info.model_copy(deep=True, update={"id": model_id, "name": model_id})
    return ModelInfo(id=model_id, name=model_id, description="Unknown model")


# Secrets are call-local, never memo keys. Only the existing hashed account
# identity crosses into the metadata memo; token refresh does not change scope.
_listing_credential: ContextVar[tuple[str, bool, str | None] | None] = ContextVar(
    "listing_credential", default=None
)

# Expected non-secret scope when ``resolve_model_info`` enters
# ``_resolve_model_info_cached`` off a scope-cache hit (with ``_listing_credential``
# unset). On an LRU miss, ``_resolve_model_info_body`` verifies that the newly
# fetched live credential still matches this scope; on drift it raises
# ``_CredentialScopeDrifted`` so ``lru_cache`` never memoizes the new
# credential's ``ModelInfo`` under the stale ``scope`` key.
_expected_credential_scope: ContextVar[_CredentialScope | None] = ContextVar(
    "expected_credential_scope", default=None
)


class _CredentialScopeDrifted(Exception):
    """Internal control-flow signal when credentials changed between scope check and LRU miss."""

    def __init__(self, credential: tuple[str, bool, str | None]) -> None:
        super().__init__("credential scope drifted before uncached model info resolution")
        self.credential = credential


# Providers whose unscoped listing leg 1 (_info_from_discovery) already
# consulted during the active _resolve_model_info_body call, so leg 3
# (_from_aggregator_catalogue) does not redundantly re-read the same public
# listing for unpriced router stubs (e.g. radient/auto, openrouter/auto).
_leg1_listing_checked: ContextVar[set[str] | None] = ContextVar(
    "leg1_listing_checked", default=None
)


#: How long a resolution built from a FAILED leg may be reused, in seconds.
#:
#: WHY (PR #2992, review MAJOR-1). The memo below is keyed on a day bucket, and
#: every leg degrades to its fallback instead of raising, so a 401/DNS/5xx/timeout
#: on the first resolution used to be stored as an ordinary answer and served for
#: up to 24 h after the network recovered — a default 128k window and zero prices
#: in place of the listing's real numbers. A degraded answer now lives only this
#: long. It is the listing's own sync failure backoff
#: (``catalogue.LISTING_FAILURE_BACKOFF_S``), so the retry that follows expiry is
#: one the listing will actually attempt rather than answer from its backoff.
DEGRADED_MEMO_TTL_S: float = LISTING_FAILURE_BACKOFF_S

#: ``{memo key: wall-clock expiry}`` for memo entries a failed leg produced. The
#: key is the cached body's own arguments; read and written under the GIL by
#: plain dict operations, the same discipline as ``_paint_memo``.
_degraded_until: dict[tuple[Any, ...], float] = {}

#: ``{memo key: retry generation}``. An expired degraded entry cannot be evicted
#: from ``lru_cache`` on its own, so the next call passes a NEW generation, which
#: is a different cache key and therefore a fresh resolution; the stale entry
#: ages out of the 64-entry bound like any other. Absent (generation 0) for every
#: key that never degraded, which is why the argument is only passed when set.
_degraded_generation: dict[tuple[Any, ...], int] = {}


def _memo_attempt(key: tuple[Any, ...]) -> dict[str, int]:
    """The extra memo-key argument for ``key``: none, or the retry generation."""
    expiry = _degraded_until.get(key)
    if expiry is not None and time.time() >= expiry:
        _degraded_until.pop(key, None)
        _degraded_generation[key] = _degraded_generation.get(key, 0) + 1
    elif expiry is not None:
        # Served from a still-degraded entry: the caller is getting the failed
        # answer again, and a collector around it must hear that just as it would
        # have heard the failure itself.
        note_unavailable("degraded metadata memo")
    generation = _degraded_generation.get(key, 0)
    return {"_attempt": generation} if generation else {}


@functools.lru_cache(maxsize=64)
def _resolve_model_info_cached(
    provider: str,
    model_id: str,
    _bucket: int,
    _scope: str = "",
    _base: Path | None = None,
    *,
    _attempt: int = 0,
) -> ModelInfo:
    """Memoized body of :func:`resolve_model_info`.

    ``_bucket`` is unused by the logic and present only to expire the memo: it
    is part of the cache KEY, so when the caller's bucket advances every entry
    for the previous one becomes unreachable and `lru_cache` evicts it in due
    course. Without it a bare `lru_cache` outlives the disk TTL entirely, and a
    long-lived process (the HTTP server, a scheduler worker) would pin whatever
    metadata it saw at boot for as long as it ran — the disk cache would refresh
    underneath it and nothing would ever read the new numbers.

    ``_attempt`` is likewise key-only: see :data:`_degraded_generation`. A body
    during which any leg reported that it could not answer
    (:func:`catalogue.collect_unavailable`) marks its entry DEGRADED, and
    :func:`resolve_model_info` stops serving it after :data:`DEGRADED_MEMO_TTL_S`.
    """
    with collect_unavailable() as unavailable:
        info = _resolve_model_info_body(provider, model_id, _base)
    if unavailable:
        logger.debug(
            "%s/%s metadata degraded (%s); memoised for %.0fs only",
            provider,
            model_id,
            ", ".join(sorted(set(unavailable))),
            DEGRADED_MEMO_TTL_S,
        )
        _degraded_until[(provider, model_id, _bucket, _scope, _base)] = (
            time.time() + DEGRADED_MEMO_TTL_S
        )
    return info


def _resolve_model_info_body(provider: str, model_id: str, _base: Path | None) -> ModelInfo:
    """The resolution itself, uncached: registry first, then the listing legs."""
    canonical = "test" if provider == "noop" else provider
    started = time.monotonic()
    info = _registry_fallback(canonical, model_id)
    credential = _listing_credential.get()
    listing_token: Any = None
    if credential is None and canonical in ("openai", "meta-muse"):
        # A scope-cache hit in ``resolve_model_info`` computes the memo key
        # without reading secrets; on an ``lru_cache`` miss we resolve the live
        # credential once here so both the OAuth context rule and
        # ``_info_from_discovery`` share it with zero double lookup. If live
        # credentials changed after the scope-cache check, abort before
        # ``lru_cache`` can memoize the new answer under the stale scope key.
        credential = _catalogue_credential(canonical, base=_base)
        expected_scope = _expected_credential_scope.get()
        if expected_scope is not None:
            actual_scope = _scope_from_credential(canonical, credential)
            if actual_scope != expected_scope:
                _evict_credential_scope(canonical, base=_base)
                raise _CredentialScopeDrifted(credential)
        listing_token = _listing_credential.set(credential)
    try:
        oauth = canonical == "openai" and credential is not None and credential[1]
        if oauth:
            # Public API limits are not an offline fallback for a ChatGPT account.
            info = info.model_copy(
                update={
                    "context_window": -1,
                    "default_context_window": None,
                    "max_context_window": None,
                }
            )
        consulted_listings: set[str] = set()
        consulted_token = _leg1_listing_checked.set(consulted_listings)
        try:
            if oauth or canonical == "deepseek" or _listing_can_correct(info):
                # EVERY provider, not just the aggregators. The gate used to be
                # `canonical in LISTING_PROVIDERS`, which left a hole that the model picker
                # turned into a routine path: the picker offers whatever a provider's live
                # listing returns, so a user can now select `anthropic/claude-opus-5` — a
                # real model, absent from the shipped registry — and the session would run
                # with `context_window = -1`. Compaction thresholds derive from the window,
                # so that is not a cosmetic gap: compaction silently never fires and the
                # turn eventually 400s on the provider's real limit.
                #
                # Reached when the registry is missing the window or BOTH prices, and ALSO
                # when its limits are a dated transcription of this very listing — see
                # `_listing_can_correct`. A row that is complete and first-hand still costs
                # nothing: no HTTP call, no cache read, no listing scan. DeepSeek is an
                # exception: /models owns inventory/capabilities even when our documented
                # fallback is complete. Its cached listing must get first refusal.
                #
                # The two cases get different budgets. Missing data is BLOCKING — the
                # session has no context window until the listing answers — so it keeps the
                # full ceiling. A complete row being re-asked for a correction is not: it
                # already has a usable answer, and this path is reachable from a TUI
                # repaint (`subagent_panel.job_stats` resolves a child's model on the paint
                # timer), where a slow provider would otherwise freeze the keyboard for ten
                # seconds per distinct child model. Measured on this branch: 0.007ms warm
                # memo, 45ms warm disk, 222ms cold disk, 10s worst case. Capping the
                # non-blocking case costs a stale-but-correct number, which is exactly what
                # the registry row already is.
                info = _info_from_discovery(
                    canonical,
                    model_id,
                    info,
                    timeout=None if _needs_enrichment(info) else _REFRESH_TIMEOUT_S,
                    base=_base,
                )
            route_context = (
                info.context_window,
                info.default_context_window,
                info.max_context_window,
            )
            if _needs_enrichment(info) and canonical != "deepseek":
                # DeepSeek's missing fields use documented native fallbacks, not an
                # aggregator route's prices or capabilities. Unknown future ids stay
                # unknown until the provider publishes those details.
                # STILL incomplete after the provider's own listing had its turn, which for
                # every DIRECT provider is the normal outcome rather than a failure: none of
                # them quote money in `/v1/models`, and for an id the registry has not been
                # taught about most of them carry no limits either. Without this leg the only
                # way such a model is ever described is a human editing the registry, and the
                # ten current-generation Claude rows plus every shipping `gpt-5.x` show how
                # that goes — they sat at 0.0 with no window on a fully working install.
                # The leg is a ranked chain of two keyless documents (models.dev, then
                # OpenRouter's public listing on a models.dev miss), so no single
                # third-party source can unprice every direct provider at once.
                #
                # The SAME gate as above, deliberately re-evaluated rather than folded in:
                # the provider's own answer must get first refusal, and a model either
                # source fully described must not pay for a second catalogue read.
                #
                # Budgeted against ONE deadline for the whole resolution, not its own fresh
                # ceiling. Two independent budgets compose into their SUM, so adding a
                # leg silently took an unresolvable model's worst case from 10s to 13s —
                # and that model is not the exotic case for the subagent panel, it is the
                # motivating one (a child launched on a `model_spec` override the shipped
                # registry has never heard of). Spending what leg 1 left keeps this leg
                # free for the common case, where leg 1 answers in tens of milliseconds,
                # while guaranteeing the legs can never cost more than the one ceiling
                # callers already budget for.
                info = _from_price_catalogue(
                    canonical, model_id, info, timeout=_remaining_budget(started)
                )
            if _needs_enrichment(info) and canonical not in consulted_listings:
                # Leg 3, for an AGGREGATOR's own ids only (the function refuses direct
                # providers). Normally leg 1 already priced these from the same listing;
                # this is the fallback for when leg 1 could not consult it. Same shared deadline.
                info = _from_aggregator_catalogue(
                    canonical, model_id, info, timeout=_remaining_budget(started)
                )
        finally:
            _leg1_listing_checked.reset(consulted_token)
        if oauth:
            info = info.model_copy(
                update=dict(
                    zip(
                        ("context_window", "default_context_window", "max_context_window"),
                        route_context,
                    )
                )
            )
    finally:
        if listing_token is not None:
            _listing_credential.reset(listing_token)
    if info.supports_images is None or not _has_real_window(info):
        # Every source was silent on something the session acts on, so it will
        # run on the placeholder's defaults for it. Logged per UNCACHED
        # resolution — a degraded answer is memoised only briefly
        # (``DEGRADED_MEMO_TTL_S``), so a cold start may log it a few times; at
        # INFO that is cheap, and silence was the defect: an OSWorld
        # session ran a vision model as text-only for its whole life on a cold
        # listing cache and nothing in its log said the metadata was a stand-in
        # (PR #3071). A log line, not a user notice — the defaults are usually
        # right, and the provider's own refusal is what the user needs to see.
        logger.info(
            "%s/%s: no metadata source described this model (image input %s, "
            "context window %s); using placeholder defaults",
            canonical,
            model_id,
            "unknown" if info.supports_images is None else "stated",
            "unknown" if not _has_real_window(info) else "known",
        )
    return _apply_openrouter_price_overrides(canonical, model_id, info)


def invalidate_model_info_cache() -> None:
    """Drop the in-process metadata memo.

    The memo is keyed on a TTL bucket, so a resolution that degraded for a fixable
    reason — no credential yet, provider briefly down — otherwise stays degraded
    for up to a full bucket (24h by default). A user who logs in or pastes a key
    mid-session has fixed the cause and should not have to restart to see real
    numbers, so the fix path gets a way to say so.
    """
    _resolve_model_info_cached.cache_clear()
    _degraded_until.clear()
    _degraded_generation.clear()
    _paint_refreshing.clear()
    _switch_refreshing.clear()
    _paint_memo.clear()
    # The ladder memo is fed by the same resolution, so it degrades for the same
    # fixable reasons: a listing read with no credential yet states nothing, and
    # leaving that cached would keep the band on the table's answer for a full
    # bucket after the user pasted the key that would have corrected it.
    _effort_memo.clear()
    _catalogue_effort_memo.clear()
    # The sampling-support memo is warmed by the same listing read and degrades
    # for the same fixable reasons, so it is invalidated together with it.
    _sampling_support_memo.clear()
    with _CREDENTIAL_SCOPE_LOCK:
        _CREDENTIAL_SCOPE_CACHE.clear()
        _STORE_SECRETS_DIGEST_CACHE.clear()


def _build_account_scope(provider: str, scope_meta: _CredentialScope, base: Path | None) -> str:
    """Derive the ``_resolve_model_info_cached`` scope key from non-secret credential metadata."""
    from local_operator.model.catalogue import _cache_path, _document_stamp
    from local_operator.model.discovery import _cache_key

    # Meta metadata belongs to the selected subscription account, never
    # the ambient account or Codex's scope/header convention.
    account_id = scope_meta.account_id or scope_meta.cred_scope_hash
    scope = _cache_key(provider, account_scoped=scope_meta.is_oauth, account_id=account_id)
    # Existing file identity changes on a refreshed account document.
    # A daily memo bucket must not hide newly returned limits/efforts;
    # this needs neither a global epoch nor paint-triggered network IO.
    # Binding both account-scoped providers also keeps an explicit
    # resolver's document and first-frame/live catalogue identical.
    scope = f"{scope}:{_document_stamp(_cache_path(scope, None))}"
    if provider == "openai" and scope_meta.is_oauth and not scope_meta.account_id:
        scope = "openai-oauth-unscoped"
    if provider == "openai" and not scope_meta.has_secret:
        from local_operator.providers.shared_catalogue import cached

        receipt = cached(base)
        if receipt is not None:
            # This is ONLY the memo key; never masquerade an opaque scope
            # as an OAuth account/header or an API-key listing document.
            scope = "mesh-catalogue:" + ":".join(
                str(receipt[field])
                for field in (
                    "network_id",
                    "owner_device",
                    "provider",
                    "account_scope",
                    "incarnation",
                    "material_generation",
                    "login_chain_revision",
                    "validator",
                )
            )
    return scope


def resolve_model_info(
    provider: str,
    model_id: str,
    *,
    credential: tuple[str, bool, str | None] | None = None,
    base: Path | None = None,
) -> ModelInfo:
    """A model's real metadata: static registry first, catalogue to fill gaps.

    THE one resolution path, so the numbers a session runs on and the numbers a
    UI prices with cannot disagree. ``_cost_for`` in the TUI used to call
    ``get_model_info`` directly and therefore saw zero prices for every
    aggregator model — the session had already resolved the real ones, and the
    status band still rendered "cost unavailable".

    Memoized in-process because callers are per-turn: the disk cache alone still
    costs a JSON parse (~25ms) per call, which is real latency inside a render.

    The memo's staleness is BOUNDED by one TTL window rather than pinned to the
    disk file's own age, and the distinction is worth being precise about. The
    file expires on AGE — 24h since its own ``fetched_at`` — while the memo
    expires on a wall-clock window aligned to epoch multiples of the TTL, i.e.
    at 00:00 UTC for the default. So when ANOTHER process refreshes the file
    mid-window, this process keeps serving the pre-refresh numbers until its
    window rolls. That is the same order of staleness as the disk cache, which is
    all this needs to be; what it replaces is a bare ``lru_cache`` whose
    staleness was unbounded, pinning boot-time metadata in a server for as long
    as it ran. Bounded at 64 entries because model ids are user-supplied — a
    typo per turn must not grow the map without limit.

    A switch to a DIFFERENT model needs no invalidation: the id is part of the
    key, so it simply misses. :func:`invalidate_model_info_cache` handles the
    other direction, where the SAME key should be re-resolved because the reason
    it degraded (a missing credential) has just been fixed.

    Every caller gets its OWN copy. ``ModelInfo`` is a mutable pydantic model and
    the registry hands out module-level singletons, so handing back the memo entry
    made ``config.info.context_window = ...`` in one session rewrite the shipped
    registry for every later session in the process — the server and the TUI both
    resolve many models in one process. The copy is a few dozen field assignments
    against the ~25ms JSON parse this memo exists to avoid.
    """
    from local_operator.providers.local import LOCAL_PROVIDER_IDS, local_model_info

    if provider in LOCAL_PROVIDER_IDS:
        # Local arbitrary IDs are scoped to a configured endpoint, not the
        # cloud memo's provider/id pair. Paint from the endpoint-scoped cache.
        return local_model_info(provider, model_id)
    bucket = int(time.time() // DEFAULT_TTL_S)
    if provider in ("openai", "meta-muse"):
        if credential is not None:
            scope_meta = _scope_from_credential(provider, credential)
            live_credential: tuple[str, bool, str | None] | None = credential
        else:
            scope_meta, live_credential = _cached_credential_scope(provider, base=base)
        scope = _build_account_scope(provider, scope_meta, base)
        token: Any = _listing_credential.set(live_credential)
        expected_token: Any = _expected_credential_scope.set(
            scope_meta if live_credential is None else None
        )
        try:
            info = _resolve_model_info_cached(
                provider,
                model_id,
                bucket,
                scope,
                base,
                **_memo_attempt((provider, model_id, bucket, scope, base)),
            )
        except _CredentialScopeDrifted as drifted:
            _expected_credential_scope.reset(expected_token)
            _listing_credential.reset(token)
            expected_token = None
            token = None
            fresh_scope_meta = _scope_from_credential(provider, drifted.credential)
            fresh_scope = _build_account_scope(provider, fresh_scope_meta, base)
            retry_token = _listing_credential.set(drifted.credential)
            retry_expected = _expected_credential_scope.set(None)
            try:
                info = _resolve_model_info_cached(
                    provider,
                    model_id,
                    bucket,
                    fresh_scope,
                    base,
                    **_memo_attempt((provider, model_id, bucket, fresh_scope, base)),
                )
            finally:
                _expected_credential_scope.reset(retry_expected)
                _listing_credential.reset(retry_token)
        finally:
            if expected_token is not None:
                _expected_credential_scope.reset(expected_token)
            if token is not None:
                _listing_credential.reset(token)
    else:
        info = _resolve_model_info_cached(
            provider,
            model_id,
            bucket,
            "",
            base,
            **_memo_attempt((provider, model_id, bucket, "", base)),
        )
    # Feed the paint memo from the authoritative answer, so a renderer that
    # resolves AFTER the session does (the common order) paints the real row,
    # and so the background refresh is the only writer on a cold process.
    # Prior-bucket keys are evicted on write rather than left to accrete: the
    # dict has no TTL of its own, and a long-lived process (the server, a
    # scheduler worker) would otherwise gain one dead entry per model per
    # day for its whole lifetime. Evicting on write keeps it bounded by the
    # models resolved in the CURRENT bucket without a background sweeper.
    _paint_memo[(provider, model_id, bucket)] = info
    if len(_paint_memo) > 64:
        stale = [key for key in _paint_memo if key[2] != bucket]
        for key in stale:
            del _paint_memo[key]
    return info.model_copy(deep=True)


#: Keys with a paint-triggered background refresh already in flight, so a 1 Hz
#: poller that misses the paint cache once per tick does not spawn one thread
#: per tick for the same model. Cleared with the memo because a refresh that
#: has landed (or definitively failed) is the reason to stop gating: the next
#: paint miss after an invalidation SHOULD spawn a fresh fetch.
_paint_refreshing: set[tuple[str, str]] = set()
_switch_refreshing: set[tuple[str, str, str]] = set()
_switch_refresh_lock = threading.Lock()

#: What the full resolver last answered, keyed with the same TTL bucket as
#: ``_resolve_model_info_cached``. The paint path reads this dict and NEVER
#: calls the cached body, because the body IS the discovery path — entering it
#: on a cold key would run the very HTTP legs this split exists to keep off the
#: loop. Populated only by :func:`resolve_model_info` (directly or via the
#: background refresh), so a cold process paints registry rows until the first
#: full resolve lands, which the background refresh schedules on the first miss.
_paint_memo: dict[tuple[str, str, int], ModelInfo] = {}


def warm_model_info(provider: str, model_id: str) -> ModelInfo | None:
    """The memoised metadata row a live switch may build from inline, or None.

    WHY. A live ``/model`` builds its spec on the session loop's critical path,
    and the serving handle used to send EVERY build to the default executor
    (``asyncio.to_thread``) because a cold build can run discovery's synchronous
    HTTP legs. On a busy manager that executor is shared with every lane's
    blocking work, and the switch queued behind it: measured with
    ``scripts/bench_model_switch.py --condition busy`` (12 lanes, a 1,000-child
    roster), the build STARTED up to 750 ms after the handler asked for it, for
    a body that takes well under 1 ms once the memo holds the model.

    WHY A ROW AND NOT A BOOLEAN (review round 2, R2-1). This used to be a
    ``model_spec_is_warm`` predicate, and the caller then ran
    ``build_model_spec(provider, model_id)``, which resolves AGAIN through the
    ``lru_cache`` — a different cache keyed differently (by ``base``, capped at
    64 entries) from the ``_paint_memo`` the predicate read. The two disagreed
    in reproducible ways (a base-scoped ``configure_model`` resolve; LRU
    eviction past 64 keys), and each disagreement ran the cold body INLINE on
    the loop. Returning the row and passing it as ``build_model_spec(...,
    info=row)`` means the inline build performs no lookup at all, so "warm" and
    "IO-free" are the same fact by construction rather than by two caches
    happening to agree.

    ``None`` (build off-loop, which resolves normally) whenever the answer could
    involve IO or the row could be stale:

    * ``openai``/``meta-muse`` resolve through ``_catalogue_credential`` on
      every call (a credential-store read that keys the memo), so they never
      have a warm row here;
    * local runtimes resolve through their own endpoint-scoped path;
    * a key that DEGRADED is re-resolved once its short TTL expires
      (``_memo_attempt``), so a model with a degraded marker under ANY
      base/scope in this bucket is never warm;
    * otherwise the row is what the full resolver answered for this exact key
      in the CURRENT TTL bucket — ``_paint_memo`` is written only by
      :func:`resolve_model_info`, after the cached body ran.

    Canonicalised exactly as :func:`build_model_spec` does before it resolves,
    so the row is the one the build would have resolved. A deep copy, the same
    contract :func:`resolve_model_info` keeps: the memo row is shared.
    """
    try:
        from local_operator.providers.local import LOCAL_PROVIDER_IDS

        bare = _hosting_qualified_bare_id(provider, model_id)
        name = bare if bare is not None else model_id
        canonical = "test" if provider.strip().lower() == "noop" else provider.strip().lower()
        # Account-, mesh-, and endpoint-scoped providers cannot safely read the
        # unscoped process-global ``_paint_memo`` (no ``base`` or credential key):
        # callers pass ``base`` into ``cached_model_info_stale_ok`` instead.
        if canonical in ("openai", "meta-muse") or canonical in LOCAL_PROVIDER_IDS:
            return None
        bucket = int(time.time() // DEFAULT_TTL_S)
        # ANY degraded marker for this model in this bucket refuses the row,
        # whatever its scope and base (review round 3, R3-1). ``_paint_memo``
        # is keyed WITHOUT base, but every session start resolves with
        # ``base=config_dir`` (``configure_model``), so a degraded start marks
        # the config_dir-scoped key while writing the shared row; checking only
        # the ``base=None`` key served that 128k/no-cap row to every switch for
        # the rest of the day. An EXPIRED marker still refuses: it is popped
        # only by the re-resolve in ``_memo_attempt``, which rewrites the row,
        # so until then the row is still the degraded answer.
        if any(key[:3] == (canonical, name, bucket) for key in list(_degraded_until)):
            return None
        info = _paint_memo.get((canonical, name, bucket))
        return None if info is None else info.model_copy(deep=True)
    except Exception:  # noqa: BLE001 — "not warm" is always a safe answer
        return None


def cached_model_info_stale_ok(
    provider: str, model_id: str, *, base: Path | None = None
) -> ModelInfo | None:
    """Best local/cached ``ModelInfo`` with ZERO live network IO, or ``None``.

    Supports stale-while-revalidate on live model switches (especially
    ``openai``, ``meta-muse``, and local providers) so switching to a known
    model never blocks 5.5-8.0 s on sync WAN relay RPCs or HTTP discovery:

    1. For ``openai``, checks ``shared_catalogue.source(base, strict=True)`` and
       ``shared_catalogue.approved(base)`` FIRST (before any memo or static row).
       If the root is mesh-borrowed or share-latched, ONLY a validated
       ``shared_catalogue.cached(base)`` receipt may answer — a latched share
       (``approved(base)`` without active ``source``) or missing receipt returns
       ``None`` so ``prepare_selection`` runs the authoritative owner RPC.
    2. Prior-bucket ``_paint_memo`` hit (when not degraded) for non-account,
       non-local providers only (``_paint_memo`` is unscoped across ``base``).
    3. Disk-cached discovery listing via ``cached_available_models`` (zero HTTP,
       uses ``peek_listing`` only; accepts ``status == "cached"``, or
       ``status == "static"`` for non-mesh, non-local providers).
    4. Exact shipped static registry row (``get_model_info`` !=
       ``unknown_model_info``) for non-mesh-borrowed, non-local providers.

    Genuinely unknown model IDs return ``None`` so the caller runs the normal
    off-loop resolution / refusal path.
    """
    from local_operator.providers.local import LOCAL_PROVIDER_IDS

    try:
        bare = _hosting_qualified_bare_id(provider, model_id)
        name = bare if bare is not None else model_id
        canonical = "test" if provider.strip().lower() == "noop" else provider.strip().lower()
        # Reject unknown / decision-only / speech-only / media-only providers.
        if canonical in ("", "unknown"):
            return None

        wanted_norm = _normalised_id(name)

        def _match_row(rows: list[Any]) -> Any | None:
            hit = next((c for c in rows if c.id == name), None)
            if hit is not None:
                return hit
            return next((c for c in rows if _normalised_id(c.id) == wanted_norm), None)

        # 1. Mesh-borrowed or share-latched OpenAI MUST check root-scoped share
        #    state before any memo or static fallback (prevents cross-root leaks
        #    and latched-share static catalogue bypass).
        is_mesh_openai = False
        if canonical == "openai":
            from local_operator.providers import shared_catalogue

            try:
                src = shared_catalogue.source(base, strict=True)
            except TypeError:
                src = shared_catalogue.source(base)
            is_approved = bool(shared_catalogue.approved(base))
            if src is not None or is_approved:
                is_mesh_openai = True
                if src is None:
                    return None
                receipt = shared_catalogue.cached(base)
                if receipt is None:
                    return None
                row = _match_row(shared_catalogue.rows(receipt))
                if row is None:
                    return None
                return info_from_discovered_model(
                    canonical, name, row, _registry_fallback(canonical, name)
                )

        # 2. Prior-bucket in-memory _paint_memo (stale-while-revalidate) only
        #    for providers that are not account-, mesh-, or endpoint-scoped.
        is_scoped_provider = canonical in ("openai", "meta-muse") or canonical in LOCAL_PROVIDER_IDS
        if not is_scoped_provider:
            degraded_keys = set(list(_degraded_until))
            best_bucket = -1
            best_info: ModelInfo | None = None
            for (mp, mm, mb), minfo in list(_paint_memo.items()):
                if mp == canonical and mm == name and mb > best_bucket:
                    if any(dk[:3] == (canonical, name, mb) for dk in degraded_keys):
                        continue
                    # Never let a windowless prior-bucket memo row bypass
                    # Step 3 disk enrichment and completeness gating.
                    if not _has_real_window(minfo):
                        continue
                    best_bucket = mb
                    best_info = minfo
            if best_info is not None:
                return best_info.model_copy(deep=True)

        # 3. Account- or provider-scoped cached discovery document on disk (zero HTTP).
        account_id: str | None = None
        is_oauth_cred = False
        if canonical in ("openai", "meta-muse"):
            try:
                scope_meta, _live_cred = _cached_credential_scope(canonical, base=base)
                is_oauth_cred = scope_meta.is_oauth
                account_id = scope_meta.account_id or scope_meta.cred_scope_hash
            except Exception:  # noqa: BLE001
                account_id = None
                is_oauth_cred = False
        is_openai_oauth = canonical == "openai" and (is_oauth_cred or account_id is not None)
        try:
            from local_operator.model.discovery import cached_available_models

            rows, status = cached_available_models(
                canonical,
                account_id=account_id,
                config_dir=base,
                allow_shared=False,
            )
            if status == "cached" or (
                status == "static" and not is_mesh_openai and canonical not in LOCAL_PROVIDER_IDS
            ):
                row = _match_row(rows)
                if row is not None:
                    from local_operator.model.naming import is_missing_or_echo_name

                    info = info_from_discovered_model(
                        canonical, name, row, _registry_fallback(canonical, name)
                    )
                    found: Any | None = None
                    needs_name = is_missing_or_echo_name(info.name, info.id)
                    if (
                        not is_mesh_openai
                        and canonical not in LOCAL_PROVIDER_IDS
                        and canonical != "deepseek"
                        and (_needs_enrichment(info) or needs_name)
                    ):
                        from local_operator.model import prices

                        # Strictly disk-only enrichment (zero HTTP): fills
                        # context_window, canonical display name, prices and
                        # audio modality from cached models.dev / OpenRouter.
                        # Key on matched ``row.id`` (not raw caller ``name``) so
                        # ``models/...`` or mixed-case caller ids still match
                        # models.dev and OpenRouter's vendor namespace.
                        models_dev = prices.models_dev_providers()
                        found = prices.price_row(
                            canonical, row.id, models_dev=models_dev, openrouter=None
                        )
                        if (
                            found is None
                            or not (found.input_price > 0 or found.output_price > 0 or found.free)
                        ) and canonical in prices.OPENROUTER_NAMESPACE:
                            or_rows, or_status = cached_available_models(
                                "openrouter", config_dir=base, allow_shared=False
                            )
                            if or_status == "cached" and or_rows:
                                found = prices.price_row(
                                    canonical, row.id, models_dev=models_dev, openrouter=or_rows
                                )
                        if found is not None and (
                            found.input_price > 0
                            or found.output_price > 0
                            or found.context_window > 0
                            or found.name
                            or found.max_tokens > 0
                            or found.free
                        ):
                            oauth_ctx = (
                                (
                                    info.context_window,
                                    info.default_context_window,
                                    info.max_context_window,
                                )
                                if is_openai_oauth
                                else None
                            )
                            info = _fill_from_row(info, found, provider=canonical)
                            if oauth_ctx is not None:
                                (
                                    info.context_window,
                                    info.default_context_window,
                                    info.max_context_window,
                                ) = oauth_ctx
                    # Completeness gate: refuse to hand serving.py a bare
                    # windowless placeholder (context_window=-1 -> 128k) or an
                    # unpriced, nameless stub when live resolve_model_info can
                    # refetch models.dev and warm _paint_memo properly.
                    if (
                        not is_mesh_openai
                        and canonical not in LOCAL_PROVIDER_IDS
                        and not is_openai_oauth
                    ):
                        if not _has_real_window(info):
                            return None
                        from local_operator.model import prices

                        still_nameless = is_missing_or_echo_name(info.name, info.id)
                        priced_or_free = bool(
                            info.input_price
                            or info.output_price
                            or row.free
                            or (found is not None and found.free)
                        )
                        if (
                            canonical != "deepseek"
                            and canonical in prices._PRICE_CATALOGUE_KEYS
                            and not priced_or_free
                            and still_nameless
                        ):
                            return None
                    return info
        except Exception:  # noqa: BLE001
            pass

        # 4. Exact shipped static registry row (never fabricates unknown IDs).
        if not is_mesh_openai and canonical not in LOCAL_PROVIDER_IDS:
            try:
                static = get_model_info(canonical, name)
            except (ValueError, KeyError):
                static = None
            if static is not None and static is not unknown_model_info:
                return static.model_copy(deep=True)
        return None
    except Exception:  # noqa: BLE001 — falling back to cold resolution is always safe
        return None


def resolve_model_info_paint(provider: str, model_id: str) -> tuple[ModelInfo, bool]:
    """The paint-safe metadata for a model, plus whether the memo answered.

    Returns ``(info, memo_hit)``. ``memo_hit`` is False on a cold memo — the
    TTL bucket rolled over mid-session, or the model was never fully
    resolved in this process — and then ``info`` is the STATIC registry row.
    The caller uses the flag to decide whether to schedule an off-loop
    refresh: a priced registry row served after a rollover may be staler
    than the discovery answer the band showed until that moment, and
    silently switching to it is the confident-wrong-number failure the
    module's own docstrings rule out.

    The memo is a SEPARATE dict rather than a call into
    ``_resolve_model_info_cached`` because that cached body is itself the
    discovery path — entering it on a cold key runs the synchronous
    ``httpx.Client`` legs (measured 418 ms warm-disk, 10 s + 3 s budgets for
    an unlisted model) on whatever loop called this, and the callers here
    are the Textual loop (the status band's ``message_end`` pricing and the
    1 Hz subagent harvest). A frozen keyboard is a worse failure than a
    segment that reads "cost unavailable" for one tick, which is the
    honest degradation the band already renders for a genuinely
    unpriceable model. The registry fallback is NOT a guess dressed as
    data either: a row with no prices prices as ``None`` exactly as
    discovery failing would.
    """
    bucket = int(time.time() // DEFAULT_TTL_S)
    info = _paint_memo.get((provider, model_id, bucket))
    hit = info is not None
    if info is None:
        info = _registry_fallback(provider, model_id)
    # Keep pydantic's whole-model deep walk off the roster tick: scalar-only
    # providers still take exactly the shallow-copy path. Bedrock carries nested
    # discovery/profile facts, however, and sharing those would let one caller
    # corrupt the memo's capability decisions. Copy only that payload, without
    # normalising unknown models into invented Claude capabilities.
    if info.bedrock_metadata is not None:
        return info.model_copy(update={"bedrock_metadata": deepcopy(info.bedrock_metadata)}), hit
    return info.model_copy(), hit


#: The effort ladder the PROVIDER'S OWN listing stated for a model, keyed the
#: same way (and with the same TTL bucket) as ``_paint_memo``. Written only by
#: :func:`_info_from_discovery`, which has just matched the row, so reading it
#: costs no HTTP call, no cache read and no listing scan.
#:
#: A memo rather than a field on ``ModelInfo``, and that is the load-bearing
#: decision in this feature. ``ModelInfo`` is the REGISTRY ROW type — a pydantic
#: model with legacy consumers and duck-typed stand-ins in tests — and nothing
#: in the shipped registry can state a ladder, so a field there would be
#: permanently ``None`` for every bundled row and would exist only as transport
#: between two functions in this module. More importantly it would have to be
#: filled by :func:`_fill_from_row`, which is the SECOND-HAND catalogue path and
#: deliberately refuses to take capabilities: that function is consulted for a
#: DIRECT provider's model under ``prices.OPENROUTER_NAMESPACE``, so routing the
#: ladder through it would let OpenRouter's answer about its own route decide
#: what ``anthropic/claude-opus-5`` accepts on Anthropic's. Keeping the ladder
#: out of ``ModelInfo`` is what makes that leak unrepresentable rather than
#: merely unwritten.
#:
#: The value is the LADDER ALONE. The listing also states a ``default_effort``
#: and this memo deliberately does not carry it: measured on the wire, sending
#: that default is NOT equivalent to omitting the key (``z-ai/glm-5.3`` at
#: ``max`` returned 2.16x the reasoning tokens of omission, n=12, non-overlapping
#: distributions) and the gap is model-specific, so it describes neither what
#: omission does nor a level that is in force. ``build_model_spec`` is the only
#: reader, and keeping the field out of the memo is what makes seeding it
#: unrepresentable rather than merely not done today — the same discipline the
#: paragraph above applies to keeping the ladder off ``ModelInfo``.
_effort_memo: dict[tuple[str, str, int], tuple[str, ...] | None] = {}

#: Same shape and lifetime as :data:`_effort_memo`, for the aggregator
#: ``supported_parameters`` allowlist. ``True``/``False`` is the listing's own
#: answer; a MISSING key means it said nothing and the curated table decides.
_sampling_support_memo: dict[tuple[str, str, int], bool] = {}


def _listing_effort(provider: str, model_id: str) -> tuple[str, ...] | None:
    """What the provider's listing said this model's effort ladder is.

    ``None`` when the listing said nothing, when it has not been read in this
    TTL bucket, or when anything at all goes wrong — every one of which means
    "the table answers", which is exactly today's behaviour. TOTAL and
    NON-RAISING by contract: this sits on the session-start path and
    ``build_model_spec`` is reachable from a TUI repaint, so a failure here must
    cost a fallback, never a frame or a start.

    Memo-only on purpose. The obvious alternative — read the listing here on a
    miss — would put discovery's synchronous HTTP legs on a paint, which is the
    freeze ``resolve_model_info_paint`` exists to prevent. A cold memo therefore
    degrades to the hand-transcribed table, which is a correct answer rather
    than a guess, and warms as soon as the model is resolved for real.
    """
    try:
        bucket = int(time.time() // DEFAULT_TTL_S)
        return _effort_memo.get((provider, model_id, bucket))
    except Exception:  # noqa: BLE001 — a display dial is never worth a failed start
        return None


#: ``(provider, model_id, document identity) -> ladder or None`` for
#: :func:`_catalogue_effort`. Separate from :data:`_effort_memo` because it must
#: remember a MISS too (``None`` there reads as "never looked"), or every repaint
#: of a model models.dev does not list would re-walk the projection.
#:
#: Keyed on the DOCUMENT (``prices.models_dev_document_identity``), not on a TTL
#: bucket: an earlier revision memoised ``None`` for the whole 24 h bucket even
#: when the ``None`` meant "no usable document yet" -- exactly the state right
#: after a capture bump -- so a long-lived desktop/TUI process pinned the
#: offline table ladder for the day while the picker already showed ``xhigh``.
#: Only an answer read from a usable document is memoised now.
_catalogue_effort_memo: dict[
    tuple[str, str, tuple[str, int, int, int] | None], tuple[str, ...] | None
] = {}


def _catalogue_effort(provider: str, model_id: str) -> tuple[str, ...] | None:
    """models.dev's ladder for ``provider/model_id``, memoised per document.

    Total and non-raising like :func:`_listing_effort`, and DISK ONLY
    (``prices.catalogue_effort_ladder`` never fetches): ``build_model_spec``
    runs on paint paths. A provider outside ``CATALOGUE_EFFORT_PROVIDERS``
    returns ``None`` before any read, so no other provider's spec changes. An
    absent, unreadable or wrong-capture document returns ``None`` WITHOUT being
    remembered, so the first spec built after the document lands is live.
    """
    try:
        from local_operator.model.prices import (
            CATALOGUE_EFFORT_PROVIDERS,
            catalogue_effort_ladder,
            models_dev_document_identity,
            models_dev_providers,
        )

        if provider not in CATALOGUE_EFFORT_PROVIDERS:
            return None
        # Identity BEFORE content: if the document is replaced between the two
        # reads, the memo holds a newer ladder under the older key, which the
        # next identity change retires -- never an older ladder that outlives
        # its document.
        identity = models_dev_document_identity()
        key = (provider, model_id, identity)
        if identity is not None and key in _catalogue_effort_memo:
            return _catalogue_effort_memo[key]
        # Itself memoised on the same identity (a stat per call), so this costs
        # a parse only when the document changed.
        providers = models_dev_providers()
        if providers is None or identity is None:
            # No usable document (absent, unreadable, or a stale capture
            # awaiting its off-loop repair): a transient miss, not an answer
            # about the model, so it is NOT memoised -- the first spec built
            # after the document lands gets the live ladder.
            return (
                catalogue_effort_ladder(provider, model_id, models_dev=providers)
                if providers is not None
                else None
            )
        ladder = catalogue_effort_ladder(provider, model_id, models_dev=providers)
        if len(_catalogue_effort_memo) >= _EFFORT_MEMO_MAX:
            # Same leak ceiling as the listing memo; a dropped entry costs one
            # projection walk on the next spec build.
            _catalogue_effort_memo.clear()
        _catalogue_effort_memo[key] = ladder
        return ladder
    except Exception:  # noqa: BLE001 — a display dial is never worth a failed start
        return None


#: Hard ceiling on :data:`_effort_memo`. Bucket eviction alone does not bound a
#: dict that is written once per model per resolve: a long-lived process (the
#: server, a scheduler worker) resolving hundreds of models inside ONE TTL
#: bucket evicts nothing, because every key it holds is current. Entries are
#: tiny, so this is a leak ceiling rather than a cache-efficiency knob.
_EFFORT_MEMO_MAX = 64


def _store_listing_effort(provider: str, model_id: str, ladder: tuple[str, ...] | None) -> None:
    """The ONE bounded write into :data:`_effort_memo`.

    Both warmers land here — the discovery path, which has a parsed row, and the
    ``list_models()`` path, which has only the raw entry — so the ceiling cannot
    be enforced on one and bypassed by the other.

    Bounded and bucket-evicted: the dict has no TTL of its own, and a long-lived
    process (the server, a scheduler worker) would otherwise gain one dead entry
    per model per day for its whole lifetime.

    The bound is ENFORCED, not merely intended. Dropping stale buckets is the
    cheap half and it does nothing for the case that actually grows — many
    models resolved inside ONE bucket, where every key is current and the sweep
    evicts nothing — so once that sweep has run and the dict is still over the
    ceiling, current-bucket entries are dropped too. They cost a fallback to
    ``model.effort``'s table on the next read and rewarm on the next resolve,
    which is the same degradation a cold memo already has.
    """
    bucket = int(time.time() // DEFAULT_TTL_S)
    _effort_memo[(provider, model_id, bucket)] = ladder
    if len(_effort_memo) > _EFFORT_MEMO_MAX:
        for key in [key for key in _effort_memo if key[2] != bucket]:
            del _effort_memo[key]
        # Insertion order is age order here (a re-remembered key overwrites in
        # place and keeps its original position, which is fine: it is the same
        # model in the same bucket, not a newer fact), so trimming from the
        # front drops the least recently first-seen models.
        for key in list(_effort_memo)[: len(_effort_memo) - _EFFORT_MEMO_MAX]:
            del _effort_memo[key]


def _remember_listing_effort(provider: str, model_id: str, row: "DiscoveredModel") -> None:
    """Stash ``row``'s stated ladder for :func:`_listing_effort` to read."""
    _store_listing_effort(provider, model_id, row.reasoning_efforts)


def _listing_forbids_sampling(provider: str, model_id: str) -> bool:
    """True when the provider's own listing says this model takes no sampling.

    OpenRouter publishes a ``supported_parameters`` ALLOWLIST per model, and 78
    of 425 models omit ``temperature`` from it. That is a genuine per-model fact
    the hand-written table cannot keep up with, so a model the table has never
    heard of still gets the right answer on an aggregator route.

    It may only NARROW, never widen, and that asymmetry is the whole design.
    The listing answers "will the aggregator FORWARD this parameter", not "will
    the model HONOUR it": ``google/gemini-3.8-flash`` lists ``temperature`` as
    supported because OpenRouter forwards it and Google then ignores it. So a
    listing that stays silent can never overturn a curated OMIT row, and only a
    stated absence adds an omission the table missed. Same division of labour as
    :func:`_listing_effort`, where the provider's own answer wins but silence
    defers to the table.

    Memo-only and non-raising for the same reasons as that function: this sits
    on a path reachable from a TUI repaint, so a cold memo must degrade to the
    table rather than reach for the network.
    """
    try:
        bucket = int(time.time() // DEFAULT_TTL_S)
        supported = _sampling_support_memo.get((provider, model_id, bucket))
        # `None` is "the listing said nothing", which defers to the table.
        # Only an explicit allowlist that omits the key is a denial.
        return supported is False
    except Exception:  # noqa: BLE001 — never worth a failed start
        return False


def _remember_listing_sampling_support(provider: str, model_id: str, entry: BaseModel) -> None:
    """Record whether ``entry``'s ``supported_parameters`` allowlist names
    ``temperature``.

    Absent or unparseable leaves the memo untouched, so the curated table keeps
    its answer rather than being overruled by a listing that simply does not
    publish the field (Radient's passthrough semantics are UNVERIFIED, so its
    listing must not be read as a denial).
    """
    try:
        supported = _extra(entry, "supported_parameters")
        if not isinstance(supported, (list, tuple)):
            return
        names = {str(item).lower() for item in supported}
        if not names:
            return
        bucket = int(time.time() // DEFAULT_TTL_S)
        _sampling_support_memo[(provider, model_id, bucket)] = "temperature" in names
        if len(_sampling_support_memo) > _EFFORT_MEMO_MAX:
            for key in [key for key in _sampling_support_memo if key[2] != bucket]:
                del _sampling_support_memo[key]
            for key in list(_sampling_support_memo)[
                : len(_sampling_support_memo) - _EFFORT_MEMO_MAX
            ]:
                del _sampling_support_memo[key]
    except Exception as exc:  # noqa: BLE001 — never worth a failed start
        logger.debug("could not read %s sampling support for %s: %s", provider, model_id, exc)


def refresh_model_info_background(
    provider: str,
    model_id: str,
    *,
    base: Path | None = None,
    executor: Any = None,
    refresh_shared_catalogue: bool = False,
) -> None:
    """Resolve one model off-loop so the NEXT paint/switch sees fresh metadata.

    Fired by the paint path on a miss or by stale-while-revalidate live model
    switches. Single-flight gated per ``(provider, model_id)`` (or
    ``(provider, model_id, str(base))`` when ``base`` is supplied) so bursts do
    not pile up duplicate discovery fetches.

    Fire-and-forget BY CONTRACT: errors are logged and swallowed.
    """
    import asyncio

    if base is None and not refresh_shared_catalogue:
        key = (provider, model_id)
        if key in _paint_refreshing:
            return
        _paint_refreshing.add(key)

        def _refresh() -> None:
            try:
                resolve_model_info(provider, model_id)
            except Exception:  # noqa: BLE001 — a refresh is never worth surfacing
                logger.debug("paint-triggered model refresh failed", exc_info=True)
            finally:
                _paint_refreshing.discard(key)

        def _release() -> None:
            _paint_refreshing.discard(key)

    else:
        skey = (provider.strip().lower(), model_id, str(base) if base is not None else "")
        with _switch_refresh_lock:
            if skey in _switch_refreshing:
                return
            _switch_refreshing.add(skey)

        def _refresh() -> None:
            try:
                if refresh_shared_catalogue and provider.strip().lower() == "openai":
                    from local_operator.providers import shared_catalogue

                    if shared_catalogue.source(base) is not None:
                        try:
                            shared_catalogue.refresh(base, fresh=True)
                        except Exception:  # noqa: BLE001
                            logger.debug(
                                "background shared_catalogue refresh failed", exc_info=True
                            )
                resolve_model_info(provider, model_id, base=base)
            except Exception:  # noqa: BLE001 — a refresh is never worth surfacing
                logger.debug("background model refresh failed", exc_info=True)
            finally:
                with _switch_refresh_lock:
                    _switch_refreshing.discard(skey)

        def _release() -> None:
            with _switch_refresh_lock:
                _switch_refreshing.discard(skey)

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        logger.warning(
            "refresh_model_info_background called off-loop for %s/%s; skipping",
            provider,
            model_id,
        )
        _release()
        return
    try:
        loop.run_in_executor(executor, _refresh)
    except RuntimeError:
        _release()


# ---------------------------------------------------------------------------
# configure_model
# ---------------------------------------------------------------------------


def configure_model(
    hosting: str,
    model_name: str,
    config_dir: Path | None = None,
    model_info_client: ModelListingClient | None = None,
    env_config: EnvConfig | None = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,
    max_tokens: Optional[int] = None,
    frequency_penalty: Optional[float] = None,
    presence_penalty: Optional[float] = None,
    stop: Optional[list[str]] = None,
    seed: Optional[int] = None,
    reasoning_effort: str | None = None,
    reasoning_effort_is_default: bool = False,
) -> ModelConfiguration:
    """Configure a model for ``hosting``.

    Key resolution happens lazily at stream time through the auth store in
    the new engine; this function only records a best-effort ``api_key`` for
    legacy consumers (no interactive prompting — headless-safe). Raises
    ``ValueError`` for missing hosting, unknown hosting, or ollama without a
    model name.
    """
    if not hosting:
        raise ValueError("Hosting is required")

    canonical = "test" if hosting == "noop" else hosting
    from local_operator.providers.registry import get_provider_definition

    definition = get_provider_definition(canonical)
    if definition is None:
        raise ValueError(f"Unsupported hosting platform: {hosting}")

    if definition.local_setup and not model_name:
        raise ValueError(f"Model is required for {canonical} hosting")
    if not model_name:
        model_name = default_model_for(canonical, config_dir=config_dir) or ""

    # Best-effort static key for legacy consumers; the store-first reader tries
    # the provider-class row, then the environment (the legacy plaintext file is
    # no longer a rung, PR2a). The cascade at
    # stream time re-resolves (OAuth refresh, env, stored keys) — see AuthStore.
    api_key: Optional[SecretStr] = None
    if config_dir is not None:
        try:
            from local_operator.providers.registry import provider_env_key

            # The caller's own root (R4): a store configured elsewhere is the
            # one this key must come from.
            static_key = provider_env_key(canonical, base=config_dir)
        except Exception:  # noqa: BLE001 - a store failure must not block config
            static_key = None
        if static_key:
            api_key = SecretStr(static_key)

    model_info: ModelInfo
    if model_info_client is not None:
        if canonical == "openrouter":
            model_info = get_model_info_from_openrouter(model_info_client, model_name)
        elif canonical == "radient":
            model_info = get_model_info_from_radient(model_info_client, model_name)
        else:
            raise ValueError(f"Model info client not supported for hosting: {hosting}")
    else:
        # Aggregators route hundreds of models, so their registry entry is a
        # placeholder (context_window -1, zero prices). Left at that, auto
        # compaction sizes itself off a 128k fallback on a 1M model and cost
        # cannot be reported at all. `resolve_model_info` fills the gap from a
        # disk-cached catalogue: one HTTP call a day, and never a blocked start.
        model_info = resolve_model_info(canonical, model_name, base=config_dir)

    spec = with_local_subscription_effort(
        build_model_spec(canonical, model_name, model_info), config_dir
    )
    if definition.local_setup:
        from local_operator.providers.local import local_model_info

        model_info = local_model_info(canonical, model_name, spec=spec)
    # Sampling rides on the ModelSpec: the loop builds its ChatRequest without
    # temperature/top_p, so the wire clients fall back to ``request.model.*``.
    # Without this copy an agent's stored temperature (and the server's
    # per-request ``options``) would be recorded on the ModelConfiguration and
    # then silently dropped on the way to the provider.
    #
    # ONLY when the caller genuinely passed one. This used to copy
    # unconditionally from parameters defaulting to DEFAULT_TEMPERATURE/
    # DEFAULT_TOP_P, which meant the model's own seed — Google's 1.0/0.95 for
    # Gemini 2.x — was overwritten with the app-wide 0.2/0.9 on the main
    # construction path, making a per-model default impossible to express.
    # ``None`` is the "caller said nothing" sentinel. The override path this
    # serves is an agent record's stored knobs, which reach here via
    # ``_AGENT_SAMPLING_FIELDS`` and already omit the argument entirely unless a
    # value is set, so the sentinel costs them nothing.
    #
    # Deliberately NOT claimed for the server's per-request ``ChatRequest
    # .options``: those routes mutate the SCALAR
    # ``model_configuration.temperature``, while the wire reads the SPEC, and
    # the two are independent fields set once at construction — so that path
    # does not currently reach the provider. It is broken identically before
    # this change and is out of scope here, but the claim does not belong in a
    # comment the next reader will trust. ``bootstrap.py``'s
    # ``sampling_overrides`` seam IS correct and does reach the spec via
    # ``set_model``.
    sampling_overrides: dict[str, float] = {}
    if temperature is not None:
        sampling_overrides["temperature"] = temperature
    if top_p is not None:
        sampling_overrides["top_p"] = top_p
    if sampling_overrides:
        spec = spec.model_copy(update=sampling_overrides)
    # The CONFIGURED default effort (``model_effort``), clamped into THIS spec's
    # ladder — the spec's, not ``model.effort``'s table, because an aggregator
    # listing can NARROW the ladder below the table's (see ``resolve_effort_in``
    # and ``build_model_spec``). A level the chosen model cannot express lands on
    # its nearest rung rather than reaching the wire, where the client's
    # membership re-check would drop it while the status band still named it —
    # the split-brain ``resolve_effort_in``'s docstring documents.
    #
    # ``reasoning_default_effort`` is deliberately NOT touched: that is what
    # ``/effort auto`` restores, and it must stay the MODEL's own documented
    # default, not the configured one. Overwriting it here would make ``auto``
    # mean "the configured default", which is the opposite of the withdrawal the
    # command performs (D4).
    #
    # Only when the caller passed a truthy level: ``None`` is "no opinion" and
    # leaves the spec builder's own seeding (Anthropic's ``high``) alone. The
    # guard also skips a needless ``model_copy`` when the resolved value equals
    # what the spec already carries.
    #
    # ``reasoning_effort_is_default`` says the level is the STANDING
    # ``model_effort`` rather than a per-launch pick, and routes it through
    # ``resolve_configured_effort_in``: a route whose own seed is a sentinel
    # (Radient ``auto``) keeps that seed instead of the configured depth.
    if reasoning_effort:
        clamp = resolve_configured_effort_in if reasoning_effort_is_default else resolve_effort_in
        clamped = clamp(spec.reasoning_efforts, spec.reasoning_default_effort, reasoning_effort)
        if clamped is not None and (
            clamped != spec.reasoning_effort or spec.reasoning_effort_model_only
        ):
            # A choice (even High itself) travels across credential changes.
            spec = spec.model_copy(
                update={"reasoning_effort": clamped, "reasoning_effort_model_only": False}
            )
    # Radient and OpenRouter base URLs are env-overridable via EnvConfig.
    # Anthropic / OpenAI / OpenRouter SDK base-URL env overrides
    # (ANTHROPIC_BASE_URL / OPENAI_BASE_URL / OPENROUTER_API_BASE /
    # OPENROUTER_BASE_URL) are already resolved inside build_model_spec() via
    # credential_provider_id(canonical) so direct calls, configure_model(),
    # auth_route_spec(), and login flavours (anthropic-key, openai-api-key,
    # openai-device) all stay consistent. Applying env_config.openrouter_api_base
    # here preserves explicit EnvConfig dependency injection when callers pass a
    # synthetic EnvConfig without mutating os.environ.
    if canonical == "radient" and env_config is not None:
        base_url = env_config.radient_api_base_url
        if base_url:
            spec = spec.model_copy(update={"base_url": base_url})
    elif canonical == "openrouter" and env_config is not None:
        base_url = normalize_http_base_url(getattr(env_config, "openrouter_api_base", None))
        if base_url:
            spec = spec.model_copy(update={"base_url": base_url})

    # Adopting a spec is the FIRST moment a process knows it is a test surface,
    # and it is earlier than any stream (the wire client is built per request,
    # on the first turn). Gating here is what lets an app that BOOTS on the test
    # hosting never construct a notifier at all: the TUI builds one from
    # `notifications_enabled()` at startup, so suppressing later would leave a
    # notifier alive that had already captured `enabled=True`. It also covers
    # the paths that never build a client at all — a server process adopting a
    # mock spec for a client-driven session, whose machine-wide desktop feed
    # would otherwise banner it from a DIFFERENT process's store.
    #
    # Keyed through `is_mock_provider` rather than on the `test` id so this and
    # `client_for_spec` cannot drift. Both calls are idempotent, so a boot that
    # passes through here and then builds a mock client logs one reason.
    from local_operator.providers.registry import is_mock_provider

    if is_mock_provider(spec.provider):
        from local_operator.tui.notify import suppress_notifications_for_process

        suppress_notifications_for_process(f"mock hosting ({spec.provider}/{spec.model_id})")
    return ModelConfiguration(
        hosting=hosting,
        name=model_name,
        instance=None,
        info=model_info,
        api_key=api_key,
        # The legacy scalar attributes mirror what the spec will actually send,
        # so a reader of ModelConfiguration.temperature sees the value in force
        # rather than a default the spec has already overridden.
        temperature=spec.temperature,
        top_p=spec.top_p,
        top_k=top_k,
        max_tokens=max_tokens,
        frequency_penalty=frequency_penalty,
        presence_penalty=presence_penalty,
        stop=stop,
        seed=seed,
        spec=spec,
    )


def _resolve_env_base_url(canonical: str) -> str | None:
    """Resolve validated ``ANTHROPIC_BASE_URL`` / ``OPENAI_BASE_URL`` /
    ``OPENROUTER_API_BASE`` / ``OPENROUTER_BASE_URL``.

    Keyed through :func:`credential_provider_id` so login flavours
    (``anthropic-key``, ``openai-api-key``, ``openai-device``) honour the same
    SDK base-URL overrides as canonical ``anthropic`` / ``openai`` /
    ``openrouter`` and match
    :func:`local_operator.evaluation.guest_worker._provider_base_url_env`.
    """
    from local_operator.providers.registry import credential_provider_id

    cred_provider = credential_provider_id(canonical)
    if cred_provider == "anthropic":
        return normalize_http_base_url(os.environ.get("ANTHROPIC_BASE_URL"))
    if cred_provider == "openai":
        return normalize_http_base_url(os.environ.get("OPENAI_BASE_URL"))
    if cred_provider == "openrouter":
        return normalize_http_base_url(
            os.environ.get("OPENROUTER_API_BASE")
        ) or normalize_http_base_url(os.environ.get("OPENROUTER_BASE_URL"))
    return None


OPENAI_USE_MAX_CONTEXT_WINDOW = True


def _openai_use_max_context_window(settings: Mapping[str, Any] | None) -> bool:
    """Only an explicit boolean opt-out changes the catalogue's active maximum."""
    providers = settings.get("providers") if isinstance(settings, Mapping) else None
    openai = providers.get("openai") if isinstance(providers, Mapping) else None
    if isinstance(openai, Mapping) and openai.get("use_max_context_window") is False:
        return False
    return OPENAI_USE_MAX_CONTEXT_WINDOW


def _openai_subscription_model(spec: ModelSpec) -> bool:
    return spec.provider == "openai" and spec.model_id == OAUTH_SUGGESTED_MODELS["openai"].id


def at_subscription_effort_default(spec: ModelSpec) -> bool:
    """A dial at this level can be either a portable choice or a route-only seed."""
    return (
        _openai_subscription_model(spec)
        and spec.reasoning_default_effort is not None
        and spec.reasoning_effort == spec.reasoning_default_effort
    )


def with_local_subscription_effort(spec: ModelSpec, config_dir: Path | None) -> ModelSpec:
    """Let startup and drafts share local route evidence without unpinning a literal ID."""
    if config_dir is None or spec.auth_route_default or not _openai_subscription_model(spec):
        return spec
    return _openai_subscription_effort(
        spec,
        oauth=local_route_suggestion(spec.provider, config_dir) == OAUTH_SUGGESTED_MODELS["openai"],
    )


def _openai_subscription_effort(spec: ModelSpec, *, oauth: bool) -> ModelSpec:
    """High belongs to this Codex recommendation, not GPT-6 or the API key."""
    if not _openai_subscription_model(spec):
        return spec
    seed = "high" if oauth and "high" in spec.reasoning_efforts else None
    if seed == spec.reasoning_default_effort:
        return spec
    # Discard only our own seed when the account changes; keep a user dial.
    update: dict[str, Any] = {"reasoning_default_effort": seed}
    if spec.reasoning_effort is None or (
        spec.reasoning_effort_model_only and spec.reasoning_effort == spec.reasoning_default_effort
    ):
        update.update(reasoning_effort=seed, reasoning_effort_model_only=seed is not None)
    return spec.model_copy(update=update)


def auth_route_spec(spec: ModelSpec, access: OAuthAccess | None) -> ModelSpec:
    """Finalize an omitted ID against the credential used on this attempt."""
    if not spec.auth_route_default or access is None:
        return spec
    location = str((access.raw or {}).get("location") or "")
    suggestion = suggested_model_for(
        spec.provider, oauth=access.kind == "oauth", vertex_locations=(location,)
    )
    if suggestion is None or suggestion.id == spec.model_id:
        return spec
    # The curated rows describe the model actually served; don't carry Neon's
    # limits to Express Flash. Keep the user's sampling/effort intent.
    resolved = build_model_spec(
        spec.provider,
        RouteDefaultModel(suggestion.id),
        get_model_info(spec.provider, suggestion.id),
    )
    effort = spec.reasoning_effort
    if spec.reasoning_effort_model_only and effort == spec.reasoning_default_effort:
        effort = None
    if effort is not None:
        effort = resolve_effort_in(
            resolved.reasoning_efforts, resolved.reasoning_default_effort, effort
        )
    return resolved.model_copy(
        update={
            "reasoning_effort_model_only": resolved.reasoning_effort_model_only and effort is None,
            # Carry this attempt's dial, not the original request: a refused
            # priority tier may already have been downgraded for the retry.
            "fast_mode": spec.fast_mode and resolved.supports_fast_mode,
            "temperature": spec.temperature,
            "top_p": spec.top_p,
            "reasoning_effort": effort if effort is not None else resolved.reasoning_effort,
        }
    )


def context_spec_for_access(
    spec: ModelSpec, access: Any, settings: Mapping[str, Any] | None, *, base: Path | None = None
) -> ModelSpec:
    """Resolve limits for the credential actually selected by the dispatch path.

    No wire override exists: Codex's maximum is a local budgeting ceiling.
    Sampling, chosen effort and public API routing stay on the caller's original spec.
    """
    if spec.provider not in ("openai", "meta-muse"):
        return spec
    if access is None and spec.provider == "meta-muse":
        return spec
    if access is None:
        return spec.model_copy(
            update={
                "context_window": UNKNOWN_CONTEXT_WINDOW,
                "default_context_window": None,
                "max_context_window": None,
                "context_metadata_resolved": True,
            }
        )
    # Always resolve the selected route: an unavailable OAuth listing has no
    # positive default/max fields, but switching to an API key must recover
    # the public limit rather than retaining that conservative unknown budget.
    # Codex dispatch's account header is org_id; older records may retain only
    # account_id, so use it only when the wire identity is absent.
    account = access.org_id or access.account_id
    if spec.provider == "meta-muse":
        account = account or access.email
    credential = (access.access_token, access.kind == "oauth", account)
    info = resolve_model_info(spec.provider, spec.model_id, credential=credential, base=base)
    window = (
        info.context_window
        if info.context_window and info.context_window > 0
        else UNKNOWN_CONTEXT_WINDOW
    )
    if (
        spec.provider == "openai"
        and not _openai_use_max_context_window(settings)
        and info.default_context_window
    ):
        window = info.default_context_window
    if spec.provider == "meta-muse":
        # Selected-account native limits/capabilities are authoritative. Do not
        # apply Codex's optional max-budget setting or emit its identity headers.
        update: dict[str, Any] = {
            "context_window": window,
            "context_metadata_resolved": True,
            "max_output_tokens": info.max_tokens,
        }
        # The ladder comes from the LISTING MEMO, never from ModelInfo: a
        # non-scalar field would break the paint path's shallow-copy isolation
        # and could leak a second-hand route's answer onto a direct model (the
        # guards in tests/unit/model/test_registry.py and test_catalogue.py).
        # The resolve above has just read the same document, so the memo is
        # warm wherever the document was.
        ladder = _listing_effort(spec.provider, spec.model_id)
        if ladder is not None:
            update.update(
                {
                    "reasoning_efforts": list(ladder),
                    "reasoning_default_effort": info.reasoning_default_effort,
                }
            )
        # Silence from an unavailable catalogue must preserve the caller's
        # existing ladder; an explicit empty native ladder means no effort.
        if ladder is not None and spec.reasoning_effort not in ladder:
            update["reasoning_effort"] = info.reasoning_default_effort
        for field in ("supports_tools", "supports_images", "supports_audio_input", "reasoning"):
            value = getattr(info, field, None)
            if value is not None:
                update[field] = value
        if getattr(info, "supports_images", None) is not None:
            # The account's own statement replaces whatever the spec defaulted.
            update["supports_images_stated"] = True
        return spec.model_copy(update=update)
    # Even a pinned model can move between a ChatGPT grant and an API key.
    spec = _openai_subscription_effort(spec, oauth=access.kind == "oauth")
    return spec.model_copy(
        update={
            "context_window": window,
            "default_context_window": info.default_context_window,
            "max_context_window": info.max_context_window,
            "context_metadata_resolved": True,
        }
    )


def _openai_api_mode(settings: Mapping[str, Any] | None) -> str:
    """Resolve the direct OpenAI wire route, defaulting safely to Responses."""
    providers = settings.get("providers") if isinstance(settings, Mapping) else None
    openai = providers.get("openai") if isinstance(providers, Mapping) else None
    configured = openai.get("api") if isinstance(openai, Mapping) else None
    # Only the explicit opt-out disables Responses. Old config files have no
    # providers block, and malformed values must not accidentally change route.
    return "chat_completions" if configured == "chat_completions" else "responses"


def _openrouter_api_mode(settings: Mapping[str, Any] | None) -> str:
    """Resolve the OpenRouter wire route, defaulting safely to Chat Completions."""
    providers = settings.get("providers") if isinstance(settings, Mapping) else None
    openrouter = providers.get("openrouter") if isinstance(providers, Mapping) else None
    configured = openrouter.get("api") if isinstance(openrouter, Mapping) else None
    # Only an explicit opt-in enables Responses so existing OpenRouter sessions
    # stay on ``/chat/completions`` unchanged.
    return "responses" if configured == "responses" else "chat_completions"


#: Default for ``providers.anthropic.cache_ttl_1h_min_context_tokens`` when the
#: settings mapping lacks the key (an old config file, a test passing ``{}``).
#: Mirrors ``DEFAULT_CONFIG`` in ``config.py`` rather than importing it: the
#: ``config`` module is the CLI's, and ``_openai_api_mode`` above already takes
#: the same restate-the-default stance for the sibling key.
ANTHROPIC_CACHE_TTL_1H_MIN_CONTEXT_TOKENS = 150_000


def _anthropic_cache_ttl_1h_min_context_tokens(settings: Mapping[str, Any] | None) -> int:
    """Resolve the context size above which Anthropic requests use the 1h TTL.

    Same shape as ``_openai_api_mode``: a missing ``providers`` block (old
    config files) or a malformed value falls back to the default rather than
    silently disabling the feature, because the failure mode of "disabled" is
    a bill that quietly grew rather than an error anyone sees. Only an explicit
    non-negative integer is honoured; ``0`` is the documented off switch.
    """
    providers = settings.get("providers") if isinstance(settings, Mapping) else None
    anthropic = providers.get("anthropic") if isinstance(providers, Mapping) else None
    configured = (
        anthropic.get("cache_ttl_1h_min_context_tokens") if isinstance(anthropic, Mapping) else None
    )
    # ``bool`` is an ``int`` subclass; ``true`` in YAML must not read as 1 token.
    if isinstance(configured, int) and not isinstance(configured, bool) and configured >= 0:
        return configured
    return ANTHROPIC_CACHE_TTL_1H_MIN_CONTEXT_TOKENS


#: Default for ``providers.anthropic.subagent_cache_ttl_1h_min_context_tokens``:
#: ``0``, never 1h for a delegated child. Measured over this harness's own 7-day
#: ledger (2026-10-26), a subagent's 1h writes cost more than the expiries they
#: avoid at EVERY size: about 15M base-equivalent tokens worse than 5m above
#: 150k (345 expiries avoided vs 113M of extra 2x write cost) and about 57M
#: worse below it. Kept configurable because the trade depends on how a
#: workload's children idle; see ``providers/anthropic_cache_ttl.py``.
ANTHROPIC_SUBAGENT_CACHE_TTL_1H_MIN_CONTEXT_TOKENS = 0


def _anthropic_subagent_cache_ttl_1h_min_context_tokens(
    settings: Mapping[str, Any] | None,
) -> int:
    """Resolve the context size above which a SUBAGENT turn uses the 1h TTL.

    Same resolution rule as ``_anthropic_cache_ttl_1h_min_context_tokens``:
    only an explicit non-negative integer is honoured, anything else falls back
    to the default (here ``0``, never).
    """
    providers = settings.get("providers") if isinstance(settings, Mapping) else None
    anthropic = providers.get("anthropic") if isinstance(providers, Mapping) else None
    configured = (
        anthropic.get("subagent_cache_ttl_1h_min_context_tokens")
        if isinstance(anthropic, Mapping)
        else None
    )
    if isinstance(configured, int) and not isinstance(configured, bool) and configured >= 0:
        return configured
    return ANTHROPIC_SUBAGENT_CACHE_TTL_1H_MIN_CONTEXT_TOKENS


#: Decode rate (output tokens per second of streaming) below which a host that
#: keeps serving this conversation is retired from its affinity pin; ``0`` turns
#: the speed check off. Next to the code that reads the key, as the registry
#: requires (``Adding a configuration key`` in AGENTS.md).
#:
#: Why 25: an OpenRouter-routed DeepSeek v4.1 Flash run measured one upstream
#: host at 20.3 tok/s (fit R2 0.99, 63 consecutive requests, 93% of the run's
#: request time) beside 130-172 tok/s on the other two hosts the same run saw.
#: 25 sits just above the slow host and well under the healthy
#: ones, so ordinary host-to-host variance never reaches it; at 25 tok/s a
#: 4,000-token reasoning reply already takes 160 s, which is the point where a
#: cold-prefix move to another host is cheap by comparison. It is a floor on
#: DECODE only -- queueing and prefill are excluded by the estimator itself (see
#: ``SessionStreamFn._score_host_decode_rate``).
# Opt-in until the newly attributable estimator has live evidence across more
# than one model/run. The measured run above motivates trying 25, not imposing
# that floor on every cached OpenRouter model (review round 1, C1).
OPENROUTER_RETIRE_BELOW_TPS = 0.0


def _openrouter_retire_below_tps(settings: Mapping[str, Any] | None) -> float:
    """Resolve ``providers.openrouter.retire_below_tps`` (the decode-rate floor).

    Same shape as ``_anthropic_cache_ttl_1h_min_context_tokens``: a missing
    ``providers`` block (old config files) or a malformed leaf falls back to the
    default (off). Only an explicit finite non-negative number opts into this
    experimental policy; ``0`` also removes learned speed exclusions at the next
    request boundary, preserving cache-miss retirements.
    """
    providers = settings.get("providers") if isinstance(settings, Mapping) else None
    openrouter = providers.get("openrouter") if isinstance(providers, Mapping) else None
    configured = openrouter.get("retire_below_tps") if isinstance(openrouter, Mapping) else None
    # ``bool`` is an ``int`` subclass; ``true`` in YAML must not read as 1 tok/s.
    if (
        isinstance(configured, (int, float))
        and not isinstance(configured, bool)
        and configured >= 0
        and math.isfinite(configured)
    ):
        return float(configured)
    return OPENROUTER_RETIRE_BELOW_TPS


def _openrouter_provider_preferences(settings: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Build the OpenRouter chat-completions ``provider`` routing object.

    Returns ``None`` when the user has expressed NO preference, and the caller
    must then omit ``provider`` from the request body entirely. That default
    path is load-bearing, not cosmetic: any explicit preference can route a
    call away from the host OpenRouter's sticky routing had warmed for this
    conversation (cold DeepSeek prompt cache on long sessions), and ``order``
    disables sticky routing outright. So every unset/default value below means
    "no opinion" and contributes nothing to the dict.

    Same shape as ``_openai_api_mode``/``_anthropic_cache_ttl_1h_min_context_
    tokens``: a missing ``providers`` block (old config files) or a malformed
    leaf is ignored rather than raising, because the settings registry already
    validates writes and a hand-edited config must not break client builds.
    """
    providers = settings.get("providers") if isinstance(settings, Mapping) else None
    openrouter = providers.get("openrouter") if isinstance(providers, Mapping) else None
    if not isinstance(openrouter, Mapping):
        return None
    prefs: dict[str, Any] = {}

    # "" is the registry's "no opinion" member for the two ENUMs (the TUI
    # shows "default" beside the real values as a peer choice).
    sort = openrouter.get("sort")
    if sort in ("price", "throughput", "latency"):
        prefs["sort"] = sort
    for key in ("order", "only", "ignore"):
        value = openrouter.get(key)
        if isinstance(value, list) and value:
            prefs[key] = [str(item) for item in value]
    data_collection = openrouter.get("data_collection")
    if data_collection in ("allow", "deny"):
        prefs["data_collection"] = data_collection
    quantizations = openrouter.get("quantizations")
    if isinstance(quantizations, list) and quantizations:
        prefs["quantizations"] = [str(item) for item in quantizations]

    # The four switches are tri-state at the wire level: the registry stores
    # "" for "no opinion" (ENUM, like ``sort``) and only an explicit
    # opt-in/opt-out ever reaches the body. ``allow_fallbacks`` inverts the
    # sense: OpenRouter's own default is "fall through", so only an explicit
    # off is sent. The bool forms are still honoured — a hand-edited YAML
    # ``zdr: true`` parses as bool True and must keep meaning what it said.
    allow_fallbacks = openrouter.get("allow_fallbacks")
    if allow_fallbacks is False or allow_fallbacks == "false":
        prefs["allow_fallbacks"] = False
    for key in ("require_parameters", "zdr", "enforce_distillable_text"):
        value = openrouter.get(key)
        if value is True or value == "true":
            prefs[key] = True

    # `max_price` is stored verbatim as the user typed it — a JSON string from
    # the TUI editor, a mapping from PATCH/hand-written YAML — so it is parsed
    # here, once, at client build time.
    max_price = openrouter.get("max_price")
    if isinstance(max_price, str) and max_price.strip():
        try:
            parsed = json.loads(max_price)
        except ValueError:
            parsed = None
        if isinstance(parsed, Mapping) and parsed:
            prefs["max_price"] = dict(parsed)
    elif isinstance(max_price, Mapping) and max_price:
        prefs["max_price"] = dict(max_price)

    # The throughput/latency scalars use 0 as "no preference" (a 0 tok/s floor
    # or a 0-second latency ceiling would be nonsense to send).
    throughput = openrouter.get("preferred_min_throughput")
    if isinstance(throughput, (int, float)) and not isinstance(throughput, bool) and throughput > 0:
        prefs["preferred_min_throughput"] = throughput
    latency = openrouter.get("preferred_max_latency")
    if isinstance(latency, (int, float)) and not isinstance(latency, bool) and latency > 0:
        prefs["preferred_max_latency"] = latency

    return prefs or None


# ---------------------------------------------------------------------------
# stream_fn factory
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _SessionTransport:
    """Share connection pools, never conversation routing state.

    A parent may finish before a child. Reference ownership keeps the pool
    usable until the last session closes, with no extra pool per fork.
    """

    http: Any
    owners: int = 1
    # A wire adapter is rebuilt per attempt. Keep consecutive Codex limit
    # observations with the transport, never in global or persisted state.
    codex_credits: CreditHistory = dataclasses.field(default_factory=dict, repr=False)


class _ChildModelRequestCounter:
    """Count provider streams owned by this session's delegated children.

    The runtime's native watchdog samples the count from another thread, so
    keep the shared state to one lock-protected integer rather than walking the
    child-session registry or reading mutable child contexts there.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._count = 0

    def begin(self) -> None:
        with self._lock:
            self._count += 1

    def end(self) -> None:
        with self._lock:
            if self._count <= 0:
                raise RuntimeError("child model request counter underflow")
            self._count -= 1

    @property
    def count(self) -> int:
        with self._lock:
            return self._count


#: The delta event types that carry generated output, matched against the
#: event's own ``type`` string the way ``ttft_ms`` already matches its two: this
#: wrapper is written against the provider stream contract rather than against
#: the wire classes, so a provider added tomorrow is measured the moment it
#: streams. ``reasoning_delta`` is here because reasoning IS output (it is billed
#: as output tokens and it opens the decode window on a thinking model), but its
#: branch in the loop runs first because it carries its own first-reasoning
#: stamp; a text or tool-call delta keeps the pre-existing TTFT meaning
#: untouched.
_OUTPUT_DELTA_TYPES = frozenset({"text_delta", "tool_call_delta", "reasoning_delta"})


def _decode_measure(
    *, decode_us: int, output_deltas: int, output_tokens: int
) -> tuple[int, int, int]:
    """The ``(decode_us, decode_tokens, decode_calls)`` a call earns, or zeros.

    TWO consumers read this rule — the ledger snapshot and the ``Usage`` object the
    seam relays to the frame — and a rule stated twice is a rule that can be stated
    two ways: an eligibility change that moved one and not the other would put a
    rate on the band for calls the ledger counts as unmeasured. ``output_deltas >=
    2`` is the ledger's documented exclusion: a single delta has no window to
    measure, so a rate from one divides by a duration the provider never spent
    generating.
    """
    eligible = decode_us > 0 and output_deltas >= 2 and output_tokens > 0
    return (decode_us, output_tokens, 1) if eligible else (0, 0, 0)


#: Characters per output token for :func:`_estimate_consumer_cut_usage`. The same
#: coarse 4:1 the local context estimators use when no tokenizer is in play
#: (``providers/clients._CHARS_PER_TOKEN``, ``compaction/tokens.py``). Measured on
#: the trace that motivated the guard, it is CONSERVATIVE for looping reasoning:
#: 225,423 characters were billed as 131,072 output tokens (~1.7 chars/token),
#: so the estimate undercounts output by roughly 2x there and never overcounts.
_CUT_CHARS_PER_OUTPUT_TOKEN = 4


def _estimate_consumer_cut_usage(
    request: ChatRequest, final_usage: Usage | None, *, cut_chars: int
) -> Usage:
    """An ESTIMATED ``Usage`` for a call the consumer cut before usage arrived.

    Why: a provider reports usage in the stream's closing frames, so a call the
    loop's degeneration guard cancels has none, and an unreported call is booked
    as UNKNOWN spend -- for a call that billed its whole input plus ~10 KB of
    output, that reads as free (review round 1, m3). Benchmark cost accounting
    sums these usages, so the cut call has to carry a figure.

    The estimator, and what it is not:

    - INPUT: the provider's own partial count when one arrived before the cut
      (some wires send input usage at stream start), else the local request
      estimate ``providers.context.measure_request`` already uses for admission
      sizing (messages tokenized, system blocks and tool schemas at 4 chars per
      token). Not cache-aware: a cached prefix is billed lower, so this can
      overstate input for a warm cache.
    - OUTPUT: the provider's partial count when larger, else the characters
      streamed before the cut divided by :data:`_CUT_CHARS_PER_OUTPUT_TOKEN`
      (counted toward ``reasoning_tokens`` too, since the guard cuts reasoning).
    - PROVENANCE: ``billing_basis="estimated"``, the vocabulary the spend ledger
      already reads as "a figure, never a charge" (``session.channel_spend``).
      NO money is stamped -- neither ``usd_cost`` (a provider receipt) nor
      ``estimated_usd_cost``, which ``model.costs._recorded_cost`` counts as
      RECORDED money and would therefore book this guess as known spend. The
      tokens alone are priced downstream by the ordinary table estimate
      (``cost_summary(recorded_only=False)``, the analytics writer), while
      ``recorded_only=True`` keeps treating the call as unknown. An unpriceable
      model stays unpriced, exactly as for any other call.
    """
    from local_operator.providers.context import measure_request

    estimate = Usage()
    if final_usage is not None:
        estimate = final_usage.model_copy(deep=True)
        # A partial provider frame is not a receipt for the whole call.
        estimate.usd_cost = None
    if not estimate.input_tokens:
        try:
            estimate.input_tokens = int(measure_request(request).tokens)
        except Exception:  # noqa: BLE001 -- an estimate is never worth a broken turn
            logger.debug("consumer-cut input estimate failed", exc_info=True)
    streamed = max(0, int(cut_chars)) // _CUT_CHARS_PER_OUTPUT_TOKEN
    if streamed > estimate.output_tokens:
        estimate.output_tokens = streamed
        estimate.reasoning_tokens = max(estimate.reasoning_tokens, streamed)
    estimate.estimated_usd_cost = None
    estimate.billing_basis = "estimated"
    return estimate


def _stamp_decode_window(
    usage: Any,
    *,
    first_output_at: float | None,
    last_output_at: float | None,
    output_deltas: int,
) -> None:
    """Carry the call's decode window on the ``Usage`` the relay already hands on.

    Called where the usage EVENT is handled rather than in the stream's
    ``finally``, and that is not a detail: the session's ``on_usage`` fires while
    this generator is suspended at ``yield``, so a stamp applied after the loop is
    invisible to the frame's build (measured — the consumer's copy had neither
    value while the same object carried them afterwards). Providers send usage on
    the final chunk, after the deltas, so the window is closed by the time this
    runs; the ledger computes its own value from the SAME rule in the ``finally``,
    so the two cannot disagree about a call.

    The window rides a PRIVATE attribute, which pydantic keeps out of
    ``model_dump``: the channel costs the attach frame zero bytes, where declaring
    it as a field cost 9,648 B and then 7,800 B. Best-effort by construction — a
    frozen usage simply records no window, which every consumer reads as unknown.
    """
    window_us = (
        max(0, int((last_output_at - first_output_at) * 1_000_000))
        if first_output_at is not None and last_output_at is not None
        else 0
    )
    measured_us, measured_tokens, _ = _decode_measure(
        decode_us=window_us,
        output_deltas=output_deltas,
        output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
    )
    if not measured_us:
        return
    try:
        usage._decode_window = (measured_us, measured_tokens)
    except Exception:  # noqa: BLE001 — a frozen usage means "no window", never a raise
        logger.debug("analytics: usage refused the decode window", exc_info=True)


class SessionStreamFn:
    """One conversation's stateful router over a shareable client pool.

    Hard fallback stays pinned for the rest of a user message, so tool loops,
    compaction and naming do not re-send a warm prompt to a provider that just
    rejected it. Optional usage preflight runs once at the message boundary,
    rotates through same-provider OAuth accounts first (including accounts
    under the reserve threshold), then selects the first configured
    provider/model/effort route with working auth and remaining quota.
    """

    USAGE_CHECK_TTL_S = 60.0

    #: Where this call's context first departed from the last accepted prefix, or
    #: "" (see ``_note_cache_prefix``). Declared on the CLASS as well as set in
    #: ``__init__`` because ``_record_usage`` must answer for a stream fn built
    #: without ``__init__`` (the recording cells construct one that way), and a
    #: missing attribute there would break a turn over a diagnostic.
    _cache_first_divergence: str = ""
    #: True when THIS call's snapshot could not be taken. The accepted or absent
    #: start decides whether the older baseline survives (``_note_cache_start``).
    _cache_prefix_failed: bool = False

    # -- cache affinity retirement ------------------------------------------
    #: Consecutive warm turns with no prefix reuse before a host is retired.
    #: TWO, not one: a single miss is ordinary (a host restarts, an entry is
    #: evicted early under load), and retiring on it would churn the pin as
    #: badly as having none. Two CONSECUTIVE misses on a host that is still
    #: being handed a warm prefix is a pattern rather than an accident.
    PROVIDER_STRIKES_TO_RETIRE = 2
    #: A gap longer than this is charged to the CLOCK, not to the host.
    #: Host-side cache entries expire on a documented ~10-minute timer, so a
    #: miss after a long pause says nothing about whether the host caches; 300s
    #: sits well inside that window so an expiry can never be mistaken for
    #: deadness.
    PROVIDER_STRIKE_MAX_GAP_S = 300.0
    #: Below this the prefix is too small for "no reuse" to mean anything —
    #: a short prompt may sit under the host's minimum cacheable block.
    PROVIDER_STRIKE_MIN_PROMPT_TOKENS = 8192
    #: Reuse below max(this, 2% of the previous prompt) counts as no reuse.
    PROVIDER_STRIKE_MIN_CACHED_TOKENS = 1024
    PROVIDER_STRIKE_MIN_CACHED_FRACTION = 0.02
    #: Two strikes only pair into a retirement if they are this close in time.
    #:
    #: Separate from ``PROVIDER_STRIKE_MAX_GAP_S`` above, which bounds the gap
    #: between a turn and ITS PREDECESSOR (was the prefix still plausibly warm
    #: when we sent it?). This one bounds the gap between the two STRIKES, and
    #: without it strike bookkeeping had no clock at all: a cold turn at 09:00
    #: and another at 17:00 paired into a retirement as if they were
    #: consecutive evidence about the same warm prefix (review round 1,
    #: blocker-2). They are not — eight hours apart they are two independent
    #: first misses, each of which the "one miss is ordinary" reasoning behind
    #: ``PROVIDER_STRIKES_TO_RETIRE`` already forgives.
    #:
    #: Sized at twice the per-turn gap so a genuinely consecutive pair (two
    #: turns each inside the warm window) always counts, while anything that
    #: needed an idle stretch in between does not.
    #:
    #: Residual window, noted so it is not re-derived (review round 2,
    #: MINOR-2): turns served by OTHER hosts neither strike nor clear, so a
    #: strike can sit for up to this long while the conversation is busy
    #: elsewhere and then pair with a later miss. Kept anyway — two misses
    #: inside ten minutes are fair evidence about a host regardless of what ran
    #: between them, and tightening it would start forgiving real cache death.
    PROVIDER_STRIKE_PAIR_MAX_GAP_S = 600.0
    #: Hard ceiling on retirements per (conversation, model). ``ignore`` is a
    #: HARD filter on OpenRouter's side, so an unbounded set walks a
    #: conversation toward "no eligible endpoints" — a routing optimisation
    #: must never be able to make a model unreachable. At the cap the harness
    #: stops retiring and keeps serving on whatever remains.
    MAX_RETIRED_PROVIDERS = 3

    # -- decode-throughput retirement ---------------------------------------
    # Cache strikes (above) catch a host that does not CACHE; these catch one that
    # caches fine but DECODES slowly, which nothing else in the harness notices.
    # Measured: an OpenRouter-routed DeepSeek v4.1 Flash run sat 63 consecutive
    # requests on one upstream host at ~20 tok/s (fit R2 0.99) while the two other
    # hosts it saw ran 120-170 tok/s; that host held 93% of the run's request time
    # (110 of 119 min) and every one of its ten slowest requests, because the pin
    # (``order=[host]``) re-selects the host that just served and a good cache
    # score never lets go of it. The floor itself is the
    # ``providers.openrouter.retire_below_tps`` setting (``OPENROUTER_RETIRE_BELOW_TPS``).
    #:
    #: Consecutive qualifying slow turns before the host is retired. THREE, not two
    #: as for the cache: upstream-await rate is a noisier reading than "zero
    #: cached tokens" (network stalls count and buffering can distort the rate;
    #: local consumer processing is explicitly excluded), and the replay of the
    #: measured run shows three still retires the slow host on its 4th request
    #: (absolute run turn 31) -- the extra strike costs about two requests.
    HOST_SLOW_STRIKES_TO_RETIRE = 3
    #: Below this many output tokens a turn carries no decode-rate information and
    #: neither strikes nor clears. The window already starts at the FIRST output
    #: delta, so prefill and queueing are excluded by construction; what is left
    #: to guard against is a short reply whose few deltas arrive in one or two
    #: network bursts, where tokens/window is quantisation noise. 500 tokens is
    #: 25 s at the measured slow rate -- long enough that the window is dominated
    #: by decode -- while still qualifying 53 of that host's 63 requests (the
    #: reasoning-heavy turns are exactly the long ones). Every fast-host turn of
    #: that size measured >= 49 tok/s.
    HOST_SLOW_MIN_OUTPUT_TOKENS = 500
    #: Slow strikes only pair if each is this close to the previous one. Decode
    #: speed is a property of host LOAD, which moves over minutes to hours, so
    #: three slow turns a day apart are three independent readings, not a
    #: pattern. Generous on purpose (the measured run averaged ~100 s between
    #: turns on the slow host, tool time included): the bound exists to forgive
    #: idle gaps, not to demand a tight cadence.
    HOST_SLOW_STRIKE_MAX_GAP_S = 1800.0
    DEFAULT_USAGE_BLOCK_MS = 5 * 60 * 1000

    #: How many blocked accounts the recovery walk may probe at once.
    #:
    #: The walk used to be strictly serial, which on a pool with several
    #: blocked rows is a multi-second network train on the time-to-usable
    #: path (an ``ensure_oauth_fresh`` plus a usage GET per row, one after
    #: another). Probing them concurrently removes the train.
    #:
    #: The bound is what keeps the cure from being worse than the disease,
    #: and it is NOT a tuning knob to be raised casually. Anthropic and
    #: OpenAI rate-limit their usage endpoints **per source IP regardless of
    #: account** (see the module docstring of
    #: :mod:`local_operator.providers.usage_cache`), so an unbounded gather
    #: over N blocked rows is a synchronized burst against one IP — exactly
    #: how this walk used to earn its own 429s, whose backoff then poisoned
    #: the NEXT boot. Three is deliberately small: it collapses the common
    #: 3-5 row pool to one or two waves while keeping the instantaneous
    #: request rate close to what a single interactive ``/usage`` already
    #: costs. Raising it trades a few hundred milliseconds for the 429 storm
    #: this constant exists to prevent.
    USAGE_RECOVERY_PROBE_CONCURRENCY = 3

    def __init__(
        self,
        auth_store: AuthStore,
        settings: Mapping[str, Any] | None,
        session_id: str | None,
        cache_lineage_id: str | None = None,
        *,
        wrap_client: Callable[[Any], Any] | None = None,
        http_client: Any | None = None,
        use_auto_effort: bool = True,
        _transport: _SessionTransport | None = None,
        _child_request_counter: _ChildModelRequestCounter | None = None,
        _counts_as_child_request: bool = False,
    ) -> None:
        import httpx

        from local_operator.providers.context import ContextTokenTracker
        from local_operator.providers.failover import FailoverRouteState

        self._auth_store = auth_store
        self._settings = settings
        # Store the startup intent separately from live/reloaded settings: a
        # classifier must not silently replace an explicit SDK effort choice.
        self._use_auto_effort = use_auto_effort
        # Bound by Session after construction; keeping these on the stream lets
        # every turn read the latest CLI/resolver state without rebuilding
        # clients. Only the parent's spawn value lives here: the session choice
        # and the agent pin are the SESSION's own fields, named (with this one)
        # by ``saver/command.py::saver_choices`` — the two stream copies that
        # nothing assigned are gone (review M1/m1).
        self._saver_parent_value: bool | None = None
        self._session_id = session_id
        self._parent_session_id: str | None = None
        # The Anthropic response id of this conversation's last DIAGNOSED turn,
        # i.e. the ``previous_message_id`` the next turn's cache diagnostics
        # compare against (``ChatRequest.cache_diagnostics``). Instance state,
        # never shared: ``fork`` builds a fresh stream, so a subagent starts its
        # own chain at ``None`` and can never be diffed against its parent's
        # prompt (a guaranteed, meaningless ``system_changed``).
        #
        # PERSISTED through the transcript: every diagnosed turn stamps this
        # value on its usage (``stamp_cache_diagnostics_id``), the transcript
        # writes it into the row, and a resumed ``Session`` hands the newest
        # one back through :meth:`seed_cache_diagnostics` — so a new process
        # continues the chain instead of recording ``baseline`` after an
        # edited instruction file rewrote the prefix (PR #2984 QA Q1). A
        # transcript FORK ignores the rows it copied and starts at ``None``.
        self._cache_diagnostics_previous_id: str | None = None
        #: The last ACCEPTED request's section digests for this chain, and the
        #: one in flight. Only a diagnosed ``message_start`` commits a pending
        #: snapshot (see ``_cache_first_divergence``): a failed attempt never
        #: becomes the baseline the next turn is compared with, exactly as the
        #: provider's own ``previous_message_id`` chain does not advance on one.
        self._cache_prefix_last: Any = None
        self._cache_prefix_pending: Any = None
        #: Where this call's context first departed from the accepted prefix:
        #: ``system[0]``, ``tools``, ``messages[42]:user_team_bridge_message``,
        #: or "" when there is nothing to report (no comparison, or the prefix
        #: is intact). Rides the ``[prompt cache break]`` line only.
        self._cache_first_divergence = ""
        # A wire client is rebuilt per attempt; a local stream identity keeps
        # Google comparisons per conversation (not per inherited routing key).
        self._cache_diagnostics_chain = uuid.uuid4().hex
        # The credential that served the response ``_cache_diagnostics_previous_id``
        # names. Anthropic keeps diagnostics fingerprints per account, so after
        # a mid-session switch to another credential the old id cannot be found
        # and every such call recorded ``previous_message_not_found`` instead of
        # the ``baseline`` it really is. ``None`` = unknown (no chain yet, or a
        # chain seeded from the transcript), which never triggers a reset.
        self._cache_diagnostics_credential_id: int | None = None
        # Whether one of this conversation's turns already ran for at least
        # ``SUBAGENT_LONG_CALL_1H_THRESHOLD_S`` (request start to stream end).
        # Stamped on every later request as ``ChatRequest.cache_after_long_call``
        # so the cache-TTL policy can move a subagent to 1h: the 5m TTL is
        # refreshed at request START, so a call that streams past five minutes
        # expires its own prefix, and long calls cluster within a session (see
        # the constant). Instance state, so a fork starts clean: a child's
        # workload says nothing about its parent's.
        self._had_long_call = False
        # Automation TTL state (``anthropic_cache_ttl.AUTOMATION_LONG_GAP_1H_THRESHOLD_S``).
        # ``_automation`` is set by the entry point that KNOWS the run is
        # non-interactive (``mark_automation``: ``lop exec`` and the SDK), never
        # inferred here, because this stream cannot tell an exec run from a
        # viewer-less interactive runtime. ``_last_turn_started`` is the
        # monotonic start of the previous turn request (or a completed,
        # non-isolated ``cache_keepalive`` ping that read at least 50% of its
        # prompt context from cache, proving it refreshed this conversation's
        # own prefix), and ``_had_long_gap`` latches once a turn starts far
        # enough after that anchor for a 5m prefix to have expired in between.
        # Instance state like ``_had_long_call``: a fork starts clean, and the
        # policy ignores it for subagents anyway.
        self._automation = False
        self._last_turn_started: float | None = None
        self._had_long_gap = False
        self._warm_5m_streak = 0
        # -- Opt-in request observation (local_operator.session.request_observation).
        #
        # ``_observation_root`` is a reference to the ROOT stream of this fork
        # tree; ``None`` means this stream IS the root. The reference (rather
        # than a copied holder value) is what makes a child created BEFORE the
        # parent subscribed still see the later install: it resolves the root
        # holder once per request, at request start, never per delta. ``fork``
        # carries it down, so grandchildren share the same root.
        #
        # ``_request_observers`` holds the subscriber set and is allocated
        # ONLY when someone subscribes -- ``None`` on the root is the whole
        # default fast path: no allocation, no callback, no per-delta check on
        # the ordinary request. ``_request_job_id``/``_request_actor_role``
        # carry the child Session's existing job/role metadata so observation
        # rows can attribute a role without guessing from model names; bound
        # by the subagent fork site, ``None`` for root-owned requests.
        self._observation_root: SessionStreamFn | None = None
        self._request_observers: RequestSubscriberHolder | None = None
        self._request_admission: RequestAdmission | None = None
        # Opt-in per-scope request ceilings (e.g. repair turn, bounded subagent
        # subtree) that compose beneath the root admission policy and inherit
        # across ``fork()`` so descendants charge the same shared counter.
        self._scoped_request_budgets: list[Any] = []
        self._request_job_id: str | None = None
        self._request_actor_role: str | None = None
        # The identity this session's PROVIDER CACHE is keyed under, which is
        # the session id for an ordinary session and the PARENT's id for a fork.
        #
        # Separate from ``_session_id`` on purpose, and the separation is the
        # safety property: ``_session_id`` alone scopes sticky CREDENTIAL
        # selection (``auth_store._set_sticky`` keys on ``(provider,
        # session_id)`` and is passed ``_session_id`` directly, never this
        # value). So a fork sharing a cache key with its parent shares a
        # routing hint and nothing else — in particular it does not share a
        # pinned credential row. Unifying the two would silently make it do so.
        self._cache_lineage_id = cache_lineage_id or session_id
        # Optional narrow seams for dedicated one-shot streams (H3 screening):
        # ordinary session callers pass neither, so the default-None contract
        # keeps them byte-identical. ``http_client`` supplies the dedicated
        # transport; ``wrap_client`` decorates each client the fn builds. The
        # wire decorator is a sanitization/entry seam, NOT the spend boundary:
        # nested sends, redirect hops and mounts inside httpx never re-enter
        # it, so physical reservation lives on a transport proxy UNDER the
        # client (team_bridge.model_boundary._ChargingAsyncTransport).
        self._wrap_client = wrap_client
        if _transport is not None:
            self._transport = _transport
        else:
            if http_client is None:
                from local_operator.providers.clients import STREAM_HTTP_LIMITS

                http_client = httpx.AsyncClient(
                    timeout=httpx.Timeout(600.0, connect=30.0),
                    limits=STREAM_HTTP_LIMITS,
                )
            self._transport = _SessionTransport(http_client)
        self._http = self._transport.http
        self._closed = False
        # Forked child streams share this scalar counter with their root session.
        # The root's own calls never increment it; only forks set the per-stream
        # marker, so unrelated manager work and detached streams stay out.
        self._child_request_counter = _child_request_counter or _ChildModelRequestCounter()
        self._counts_as_child_request = _counts_as_child_request
        # Descendants inherit this stream's shared counter. If this is a root
        # session, its own request calls still never count as child activity.
        self._descendant_request_counter = self._child_request_counter
        self._context_tracker = ContextTokenTracker()
        # Radient Saver (contract §7, §9): this conversation's chain, built on the
        # first turn the gate allows and never shared — a fork starts its own.
        # ``_saver_availability_read`` is the gate's account half: a background
        # read started at enable and after a 402 (§8), re-tried after its own
        # back-off when it timed out, and never awaited on a turn (R-1). The
        # redaction and the spend sink are bound by the owning Session
        # (:meth:`bind_saver`); until then the projection uses the
        # credential-shape floor and records no spend.
        self._saver_chain: Any | None = None
        self._saver_availability_read: Any | None = None
        #: One local sign-in check per session for the `opt_in` notice.
        self._saver_signed_out_checked = False
        self._saver_redaction: Any | None = None
        self._saver_spend: Callable[[Any], None] | None = None
        self._notice_handler: Callable[[str, str], Awaitable[None] | None] | None = None
        # The session's route bridge: called with the pinned fallback target
        # (or None on recovery) so the host can keep its model display and its
        # persisted session state truthful about which model is actually
        # serving requests. Installed by the owning Session, exactly like the
        # notice handler above — the stream owns routing, the session owns
        # ordered event delivery.
        self._route_handler: Callable[[Any, str], Awaitable[None] | None] | None = None
        # Deduped background usage-refresh task when serving immediately from a
        # sticky fallback under ``usageAwareFallback: true`` (GAP-F3).
        self._bg_usage_refresh_task: asyncio.Task[None] | None = None
        self._bg_usage_refresh_started_at: float = 0.0
        self._in_stream_call_preflight: bool = False
        # Optional parent stream mirror callback installed on inherit-model
        # forked children (MEDIUM-1); guarded by selector/epoch/fault gates.
        self._parent_route_mirror: Callable[[], None] | None = None
        # The mesh credential binding recorder, installed by the session factory
        # (``set_credential_binding``): every request boundary notes the
        # credential serving this session, so the durable binding row tracks the
        # account it is actually transacting on. ``None`` wherever it was not
        # wired — every stream built without a session transcript — and then
        # ``_note_serving_binding`` is a single attribute read per request.
        self._credential_binding: Any | None = None
        # The fast-mode refusal bridge, installed by the owning Session like
        # the two above. Called once per selector, the first time a provider
        # refuses a fast request and the driver serves it at standard speed.
        self._fast_refused_handler: Callable[[str, str], Awaitable[None] | None] | None = None
        self._route_state = FailoverRouteState(
            on_change=self._on_route_change,
            on_settle=self._on_route_settle,
            on_fast_refused=self._on_fast_refused,
        )
        # model_id -> the aggregator display name that served this
        # conversation's last turn on that model. Read by ``__call__`` to pin
        # the next request (``ChatRequest.provider_affinity``) and written by
        # ``_record_stream`` from ``StreamEndEvent.served_provider``.
        #
        # Deliberately NOT folded into ``_route_state``: that state is about
        # harness routes and quotas and is CLEARED on a model switch, whereas a
        # cache pin must survive a detour to another model and back — the host
        # still holds this conversation's prefix when we return to it. Keyed by
        # model id for the same reason: two models on one provider are two
        # different prefixes on two different hosts.
        #
        # Memory-only by design: a resumed session re-acquires its pin after a
        # single cold call, which is cheaper than persisting a hint that a
        # 10-minute host-side expiry may already have invalidated.
        self._provider_affinity: dict[str, str] = {}
        # model_id -> {host: consecutive warm turns that returned no prefix
        # reuse}. A pin is only worth holding if the host actually caches, and
        # upstreams differ enormously: one measured 38% of same-host turns
        # cached while its peers managed 99%, and its misses billed at full
        # input price (33x a cache read). Without this the pin would loyally
        # hold a conversation on a cache-dead host, which is worse than the
        # churn it replaces.
        self._provider_strikes: dict[str, dict[str, int]] = {}
        # model_id -> {host: monotonic time of its most recent strike}. Strikes
        # only pair into a retirement when they are close together (see
        # ``PROVIDER_STRIKE_PAIR_MAX_GAP_S``): without a clock on the counter,
        # a cold turn in the morning and another in the afternoon added up to
        # a retirement as though they were consecutive evidence about one warm
        # prefix (review round 1, blocker-2).
        self._provider_strike_at: dict[str, dict[str, float]] = {}
        # model_id -> hosts retired for THIS conversation, sent as
        # `provider.ignore`. Per conversation and per model because cache
        # deadness is observed per prefix, not globally — another session's
        # experience of the same host is not evidence about this one's.
        self._provider_retired: dict[str, set[str]] = {}
        # The last turn's wall clock per model, so an IDLE gap is not charged
        # to the host: a cache entry expires on a timer (~10 min documented),
        # and a miss after a long pause is an expiry, not evidence of a host
        # that does not cache.
        self._provider_last_turn_at: dict[str, float] = {}
        # model_id -> whether the "at the retirement cap" line has been logged
        # already, so it is said once rather than on every later strike.
        self._provider_retire_capped: dict[str, bool] = {}
        # model_id -> {host: its LATEST qualifying decode rate (tok/s)}. The proof
        # that a faster route exists, which the speed retirement demands before it
        # will `ignore` a host: `ignore` is a hard filter, so retiring a host in
        # favour of nothing known turns a slow conversation into OpenRouter's
        # "all providers have been ignored" 404 (single-endpoint model) or a cold
        # prefix for no gain (every host slow -- a slow MODEL, not a slow host).
        # Not cleared by a compaction: speed is not a fact about the prefix.
        self._provider_host_rate: dict[str, dict[str, float]] = {}
        # model_id -> {host: consecutive qualifying turns decoding under the floor}
        # and the monotonic time of the latest one. Separate from the cache
        # strikes because the two evidence streams must not pair: a cache miss
        # and a slow turn are not two readings of the same fact.
        self._provider_slow_strikes: dict[str, dict[str, int]] = {}
        self._provider_slow_strike_at: dict[str, dict[str, float]] = {}
        # model_id -> the subset of ``_provider_retired`` that was retired for
        # SLOWNESS. Kept apart because a compaction wipes cache-based retirements
        # (they were learned against the old prefix) but must not wipe these: how
        # fast a host decodes does not depend on the prefix, and forgetting it
        # would send the conversation back to the slow host for three more turns
        # after every compaction.
        self._provider_retired_slow: dict[str, set[str]] = {}
        # model_id -> hosts whose PIN was released for slowness while no other
        # host had been seen. Releasing is the reversible half of a speed
        # retirement: it stops naming the host (so OpenRouter's own routing is
        # free to land elsewhere and thereby reveal that an alternative exists)
        # without adding it to the hard ``ignore`` filter. It is promoted to a
        # real retirement the first time another host serves this model, and
        # dropped if the host itself later decodes at or above the floor.
        self._provider_slow_released: dict[str, set[str]] = {}
        self._message_boundary_pending = True
        # Frozen for one user-message tool loop: choosing a new effort between
        # tool calls would bust the provider cache and make one task reason at
        # several depths.
        self._message_effort: str | None = None
        # The coarse tier (lo/med/hi) the level above was mapped from, kept so a
        # mid-message model switch can re-fit the SAME judgement onto the new
        # model's ladder instead of re-reading the conversation — see
        # ``_effort_for``.
        self._message_tier: str | None = None
        # A mid-message model switch owes the NEW model a quota check, and this
        # is deliberately not ``_message_boundary_pending``: that flag also gates
        # effort classification, and re-arming it to buy a quota check re-grades
        # the turn from an aside (see ``on_model_changed``).
        #
        # It holds the SELECTOR rather than a bare bool so only the model the
        # switch was made to can spend it — see ``preflight_usage`` (review F10).
        self._quota_recheck_for: str | None = None
        # A re-probe requested from OUTSIDE the turn (``hub op='set_model'`` or
        # a hub steer on a running subagent). A subagent's whole task is ONE
        # user message, so ``begin_message`` never fires again for it and a
        # quota pin placed at its first call was never re-probed: children
        # stayed on the fallback for hours after the primary's quota returned.
        # Its own token for the reason ``_quota_recheck_for`` has one: the
        # message-boundary flag also gates effort CLASSIFICATION, and a hub
        # nudge must not re-grade the turn. See :meth:`request_reprobe`.
        self._reprobe_pending = False
        # Wall-clock ms of the last primary re-check while pinned (a boundary
        # preflight or a mid-turn re-probe); the interval in
        # ``_arm_midturn_reprobe`` counts from the later of this and the pin.
        self._last_reprobe_ms = 0
        self._primary_selector: str | None = None
        self._primary_spec: ModelSpec | None = None
        self._recovery_probe: Any | None = None
        self._usage_checked_selector: str | None = None
        self._usage_checked_at = 0.0
        # Quota is re-probed at EVERY user-message boundary, but the user only
        # needs to hear about a CHANGE in quota standing — not the same "quota
        # low"/"quota exhausted" line echoed on every message they send while
        # the condition simply persists. This latch remembers, per
        # ``provider/model_id`` selector, WHICH quota conditions we have already
        # announced so a steady state stays silent and only a genuine transition
        # (none->low, low->exhausted, or a recurrence after recovery) speaks.
        # The whole selector entry is cleared the moment the selector reads
        # "healthy" again, so a later re-entry into low/exhausted counts as a
        # real new transition and re-announces. Account ROTATION churn is not
        # tracked here at all — it is suppressed outright as an internal
        # implementation detail.
        #
        # The value is a SET of announced condition TOKENS, not a single state
        # string. A single selector can be under more than one distinct quota
        # condition at different times — account-scope low/exhausted
        # (``account:<state>``), model/tier-scope low/exhausted
        # (``model:<state>``), and the tier-cap-spent-but-shared-remains notice
        # (``tier-spent:<state>``) all key on the SAME ``provider/model_id``.
        # If they shared one remembered state string they would alias: announcing
        # one would overwrite another's memory, so a still-holding condition could
        # wrongly re-announce or a genuinely new one be wrongly suppressed. A set
        # per selector lets each condition dedup against ITSELF only, while the
        # healthy edge still resets all of them together (recovery is a fresh
        # start for every condition on that selector).
        self._last_quota_state: dict[str, set[str]] = {}
        # Shared cross-process usage cache for preflight probes, built lazily on
        # the first routing check and reused for the session's lifetime. Its
        # sole job here is to collapse a concurrent PEER process's duplicate
        # fetch of the same account (the per-source-IP 429 storm this fixes) —
        # it never suppresses this process's own per-boundary re-probe. None
        # until first use, and stays None whenever the cache cannot open (a
        # permanent live-fetch miss, never an error). See ``_usage_cache_store``.
        self._usage_cache: "UsageCacheStore | None" = None
        # The operator's opt-out for the cascade's usage-ranked first pick
        # travels through here because this is the one place a session parses
        # ``retry.*``; the store itself defaults to ON and knows nothing about
        # config. Duck-typed (``getattr``) because the test doubles handed in
        # as ``auth_store`` implement only the failover protocol.
        self._push_usage_aware_pick(settings)
        # Forks get independent state and retain only this object's transport.
        # The context tracker can therefore retain a counted boundary without
        # one child's tiny completion overwriting its parent's calibration.

    def _client_for(self, spec: ModelSpec) -> WireClient:
        from local_operator.providers.clients import client_for_spec

        client = client_for_spec(
            spec,
            http_client=self._http,
            openai_api=_openai_api_mode(self._settings),
            codex_credits=self._transport.codex_credits,
            openrouter_api=_openrouter_api_mode(self._settings),
            anthropic_cache_ttl_1h_min_context_tokens=_anthropic_cache_ttl_1h_min_context_tokens(
                self._settings
            ),
            anthropic_subagent_cache_ttl_1h_min_context_tokens=(
                _anthropic_subagent_cache_ttl_1h_min_context_tokens(self._settings)
            ),
            # Resolved here, not inside the client: `client_for_spec` stays
            # settings-free, and `self._settings` is rebound by
            # `apply_settings` on every config change, so an edit applies to
            # the next client build (the providers section is LIVE).
            openrouter_provider_preferences=_openrouter_provider_preferences(self._settings),
        )
        # The wrapper sees every attempt, nested ones included; without it
        # this is the identical client the session path has always built.
        return self._wrap_client(client) if self._wrap_client is not None else client

    def _affinity_enabled(self, request: ChatRequest) -> bool:
        """Whether this request may read or write the cache affinity pin.

        Pinning a conversation to the host that served its last turn is what
        keeps an OpenRouter prompt cache warm — the default route is
        price-weighted load balancing across many upstream hosts and every
        switch bills the whole prefix uncached. It is also, by construction, a
        REFUSAL to let OpenRouter re-shop the call, so each condition below is
        a place where that trade is not ours to make.
        """
        model = request.model
        # OpenRouter only. Radient aggregates too, but its routing was never
        # measured here and shipping an unmeasured pin on it would be guessing
        # on someone else's latency and availability.
        if model.provider != "openrouter":
            return False
        # No server-side prompt cache means nothing to keep warm, so the pin
        # would buy a narrowed host pool and nothing at all.
        if not model.supports_prompt_cache:
            return False
        # A ``:nitro``/``:floor`` variant asks OpenRouter to sort by throughput
        # or price BY DEFINITION. Honouring a sticky pin on top of that would
        # quietly defeat the suffix the user typed. Cheap insurance — the gate
        # below also refuses when `sort` is configured — but the suffix is a
        # per-model opinion that never appears in the settings mapping.
        if ":" in model.model_id:
            return False
        # A naming errand or other isolated one-shot has no warm prefix of its
        # own, so it gains nothing; more importantly, letting one MOVE the pin
        # would drag the real conversation onto whatever host answered an
        # unrelated question.
        if request.isolated:
            return False
        providers = self._settings.get("providers") if isinstance(self._settings, Mapping) else None
        openrouter = providers.get("openrouter") if isinstance(providers, Mapping) else None
        if isinstance(openrouter, Mapping) and openrouter.get("provider_affinity") is False:
            return False
        # The user's own routing opinion wins outright. Any of these four keys
        # expresses a host preference, and `order` disables sticky routing on
        # OpenRouter's side anyway — so a pin would either fight the setting or
        # be silently overridden by it. `_build_body` repeats this check as
        # defence in depth; this one keeps the pin from being WRITTEN at all.
        prefs = _openrouter_provider_preferences(self._settings) or {}
        if prefs.keys() & {"order", "only", "ignore", "sort"}:
            return False
        return True

    def _clear_cache_affinity_evidence(self, reason: str) -> None:
        """Void every strike and retirement this conversation has recorded.

        Called when a compaction REPLACES the conversation's prefix (review
        round 1, blocker-2). Every strike and retirement is a claim about one
        specific prefix — "this host was given these exact tokens and returned
        no reuse". A compaction rewrites the transcript into a summary, so the
        prefix those claims were made about no longer exists and the evidence
        is void: a host barred on the old prefix has never been asked about the
        new one, and `provider.ignore` has no removal path of its own, so
        without this a good host stays barred for the rest of the conversation
        (and for every fork of it) on evidence that expired.

        Cleared for EVERY model, not just the compacting request's: the prefix
        is the conversation's, and a sibling model's retirements were learned
        against that same replaced transcript. Over-clearing costs at most two
        turns of re-discovery; under-clearing permanently bars a host that
        caches, which is the failure this fixes.

        The pins themselves are deliberately LEFT standing. A pin is a
        statement about which host is holding this conversation, and the
        compaction summary is sent to that same host — keeping the conversation
        there across the boundary is the whole point of the feature.

        KNOWN ASYMMETRY, recorded so the next reader does not re-derive it
        (review round 2, MINOR-1): because this wipes the slate, the first cold
        turn after a compaction is strike 1, so a host that then suffers ONE
        ordinary eviction is retired on what is effectively a single genuine
        miss rather than two. Left as is on evidence that cuts against the
        pessimistic reading: the first post-boundary turn is usually WARM, not
        cold — its prefix is the system blocks the host still holds plus the new
        summary, and the floor is ``max(1024, 2%)``, so above a ~1-2k system
        prefix that turn clears the floor and CLEARS the record instead of
        striking it. The blast radius is bounded by ``MAX_RETIRED_PROVIDERS``
        and the next compaction lifts the bar again, so this is strictly better
        than not clearing at all — which is the failure that made the clear
        necessary.
        """
        # Retirements for SLOWNESS are not cache evidence and survive this clear:
        # how fast a host decodes does not depend on the prefix being voided (see
        # ``_provider_retired_slow``). So "is there anything to clear" counts only
        # the cache-derived part, or a conversation holding one slow retirement
        # would log and rebuild this state on every compaction for nothing.
        cache_retired = sum(
            len(hosts - self._provider_retired_slow.get(model_id, set()))
            for model_id, hosts in self._provider_retired.items()
        )
        if not (self._provider_strikes or cache_retired):
            return
        logger.debug(
            "cache affinity: clearing %d strike record(s) and %d retired host(s) — %s",
            len(self._provider_strikes),
            cache_retired,
            reason,
        )
        self._provider_strikes.clear()
        self._provider_strike_at.clear()
        self._provider_retired.clear()
        self._provider_retire_capped.clear()
        for model_id, hosts in self._provider_retired_slow.items():
            if hosts:
                self._provider_retired[model_id] = set(hosts)

    def _apply_cache_affinity(self, request: ChatRequest) -> ChatRequest:
        """Stamp this conversation's host pin and retirements onto a request.

        The pin sits beside ``prompt_cache_key`` because the two are the same
        idea at two levels: the key asks the AGGREGATOR to route stickily, and
        this names the host it actually chose last time. Measured on
        ``deepseek-v4.1-flash``, the key alone does not hold under load (7-9
        host switches over 18 turns, ~57-64% cached share); naming the host cut
        that to 4 switches and ~77%.

        Applied per MODEL, so a mid-turn fallback to another model carries no
        pin from the model it left. The gate refuses isolated requests in BOTH
        directions — see ``_affinity_enabled``.
        """
        if _openrouter_retire_below_tps(self._settings) <= 0:
            # A LIVE off-switch must undo its routing effects, not just stop new
            # scoring (review C2). Speed-only state is independent of cache
            # evidence: keep cache retirements and the current healthy pin.
            for model_id, hosts in self._provider_retired_slow.items():
                self._provider_retired.get(model_id, set()).difference_update(hosts)
            self._provider_retired_slow.clear()
            self._provider_slow_strikes.clear()
            self._provider_slow_strike_at.clear()
            self._provider_slow_released.clear()
            self._provider_host_rate.clear()
        if request.purpose == "compaction":
            # A compaction REPLACES this conversation's prefix, which voids
            # every strike and retirement recorded against the old one (review
            # round 1, blocker-2). Done on the REQUEST rather than after the
            # summary lands because this is the harness's only sighting of the
            # boundary; a compaction that then fails costs at most the two
            # turns of re-discovery, while a missed one bars a good host
            # permanently — `provider.ignore` has no removal path of its own.
            self._clear_cache_affinity_evidence("compaction replaces the cached prefix")
        pin = self._provider_affinity.get(request.model.model_id)
        retired = self._provider_retired.get(request.model.model_id)
        if not (pin or retired) or not self._affinity_enabled(request):
            return request
        update: dict[str, Any] = {}
        if pin:
            update["provider_affinity"] = pin
        # The retired set outlives the pin it replaced: after a host is retired
        # the conversation has no pin until another host serves it, and it must
        # not be routed straight back onto the host it just left.
        if retired:
            update["provider_avoid"] = sorted(retired)
        return request.model_copy(update=update)

    def _score_cache_affinity(
        self,
        request: ChatRequest,
        served: str,
        usage: "Usage | None",
        *,
        now: float,
        model_id: str | None = None,
    ) -> None:
        """Judge whether the host we PINNED is actually caching, and retire it.

        The pin assumes a held host keeps the prefix warm. Measured against
        real endpoints that assumption does not hold uniformly: same-host cache
        share ran 99% on some upstreams and 38% on another, whose misses billed
        at full input price. Holding a conversation on a host like that is
        strictly worse than the load balancing the pin replaced, so affinity
        needs a way to notice and leave.

        Only a turn we ASKED FOR and RECEIVED can strike. A fallback to some
        other host is expected-cold (it was never given this prefix) and says
        nothing about the host we wanted, so charging it a strike would retire
        innocent hosts during exactly the load that caused the fallback.

        ``model_id`` names the model that ACTUALLY served, which on a mid-turn
        failover is not ``request.model`` (review round 1, major-1); the caller
        reads it off the stamped ``Usage``. Defaulted for the direct-call path
        and for tests that score one request in isolation.
        """
        # ONLY a real conversation turn carries evidence about the turn's warm
        # prefix (review round 1, blocker-2). A `compaction` request is a
        # fresh write-once prefix by construction — its own `context_tokens_
        # hint=0` says so — and a `compaction_advisor` call is a cold-ish
        # aside; both MISS by design. Scoring them charged the conversation's
        # host for being cold on prompts it was never given the prefix for,
        # and two adjacent cold-by-design calls retired a host measured at
        # 99.6% cache share. A miss here has to mean "this host does not
        # cache", and outside a turn it does not.
        if request.purpose != "turn":
            return
        model_id = model_id or request.model.model_id
        previous_at = self._provider_last_turn_at.get(model_id)
        self._provider_last_turn_at[model_id] = now
        # Only the host we asked for is on trial (see docstring).
        if request.provider_affinity != served:
            return
        if previous_at is None or (now - previous_at) >= self.PROVIDER_STRIKE_MAX_GAP_S:
            # An idle gap: the entry may simply have expired on the clock.
            return
        prompt_tokens = usage.input_tokens if usage else 0
        if prompt_tokens < self.PROVIDER_STRIKE_MIN_PROMPT_TOKENS:
            # No receipt, missing prompt count, and a short prompt cannot tell
            # whether this host would have reused the warm prefix. Such a turn
            # interrupts consecutive misses just like an absent cache counter.
            self._provider_strikes.get(model_id, {}).pop(served, None)
            self._provider_strike_at.get(model_id, {}).pop(served, None)
            return
        # Unknown evidence cannot establish consecutive misses: the intervening
        # turn could have hit. Discard this host's pending strike without treating
        # the unknown as a measured hit. Replayed receipts safely remain unknown.
        if usage is None or (
            usage._cache_read_reported is not True and usage.cache_read_tokens == 0
        ):
            self._provider_strikes.get(model_id, {}).pop(served, None)
            self._provider_strike_at.get(model_id, {}).pop(served, None)
            return
        cached = usage.cache_read_tokens
        floor = max(
            self.PROVIDER_STRIKE_MIN_CACHED_TOKENS,
            int(prompt_tokens * self.PROVIDER_STRIKE_MIN_CACHED_FRACTION),
        )
        strikes = self._provider_strikes.setdefault(model_id, {})
        strike_at = self._provider_strike_at.setdefault(model_id, {})
        if cached >= floor:
            # Any real reuse clears the record: the host is caching, and past
            # misses under load must not accumulate toward a later retirement.
            strikes.pop(served, None)
            strike_at.pop(served, None)
            return
        count = strikes.get(served, 0) + 1
        previous_strike_at = strike_at.get(served)
        if (
            previous_strike_at is not None
            and (now - previous_strike_at) > self.PROVIDER_STRIKE_PAIR_MAX_GAP_S
        ):
            # The earlier strike is too old to pair with this one, so this is a
            # FIRST strike rather than the second (review round 1, blocker-2).
            # "Two consecutive misses" is only evidence when the two are about
            # the same stretch of conversation; hours apart they are two
            # independent single misses, and a single miss is ordinary.
            count = 1
        strikes[served] = count
        strike_at[served] = now
        if count < self.PROVIDER_STRIKES_TO_RETIRE:
            return
        retired = self._provider_retired.setdefault(model_id, set())
        if served in retired:
            return
        if len(retired) >= self.MAX_RETIRED_PROVIDERS:
            # Logged once per model, not per turn: at the cap this branch is
            # reached on every subsequent strike and would otherwise repeat.
            if not self._provider_retire_capped.get(model_id):
                self._provider_retire_capped[model_id] = True
                logger.debug(
                    "cache affinity: not retiring %s for %s — already at the "
                    "%d-host cap; `ignore` is a hard filter and an unbounded "
                    "set risks leaving no eligible endpoint",
                    served,
                    model_id,
                    self.MAX_RETIRED_PROVIDERS,
                )
            return
        retired.add(served)
        strikes.pop(served, None)
        strike_at.pop(served, None)
        if self._provider_affinity.get(model_id) == served:
            del self._provider_affinity[model_id]
        logger.debug(
            "cache affinity: retiring %s for %s — %d warm turns with no prefix reuse",
            served,
            model_id,
            count,
        )

    def _score_host_decode_rate(
        self,
        request: ChatRequest,
        served: str,
        usage: "Usage | None",
        *,
        decode_us: int,
        output_deltas: int,
        now: float,
        model_id: str | None = None,
    ) -> list[str]:
        """Retire a host that keeps decoding below the configured floor.

        The cache strikes in :meth:`_score_cache_affinity` judge whether a held
        host CACHES; this judges whether it is FAST, and the two are independent
        (the measured slow host cached well, which is exactly why the pin never
        let go of it). Returns the user-facing notice lines for whatever this call
        changed (usually none) -- the caller owns the (async) emission.

        The reading is output tokens divided by accumulated upstream-await time
        BETWEEN the first and last output deltas. Queue/prefill before the first
        delta, trailers after the last, and time this async generator spends
        suspended at ``yield`` (consumer processing) are excluded. The existing
        analytics/band rate intentionally keeps its client-observed wall window;
        displaying that interval and changing routing on it have different risk.
        Await time still includes network stalls and upstream iterator work;
        buffering can overstate speed. This is an opt-in heuristic, not a pure
        GPU decode-rate or live endpoint-availability guarantee.

        What can strike, and what is deliberately refused:

        * Only a real conversation turn (``purpose == "turn"``), for the reason
          the cache scoring states: helper calls differ in size and shape.
        * A turn under :data:`HOST_SLOW_MIN_OUTPUT_TOKENS` is no evidence either
          way -- it neither strikes nor clears, so a short tool-call turn between
          two slow reasoning turns does not forgive the host.
        * A qualifying turn at or above the floor clears the host's strikes:
          this is CONSECUTIVE slowness, and one slow turn in a fast stretch is a
          stall, not a host.

        What retirement needs, and why it is not just "N slow turns":

        * **Proof of a faster route.** The host is added to the hard ``ignore``
          filter only while some OTHER, un-retired host has a measured rate at
          or above the floor. With no measured alternative this will not ignore
          the only host seen, or churn through an all-hosts-slow conversation.
          A historical fast reading can be stale: it does NOT prove that host is
          still eligible/up, so it cannot guarantee avoidance of every all-ignored
          response when upstream availability changes.
        * Absent that proof the host's PIN is merely **released** -- it stops
          being named, so OpenRouter's own routing is free to land elsewhere (and
          is never worse than affinity off) -- and the release is promoted to a
          retirement the first time another host is measured fast. A release adds
          nothing to ``ignore``, so it cannot cause the 404.
        * The cap is the shared :data:`MAX_RETIRED_PROVIDERS`.

        Thrash: each retirement costs one cold prefix on the next host. It needs
        three slow qualifying turns plus a measured-fast alternative, is bounded
        by the cap, and a host retired here stays retired across a compaction
        (see ``_provider_retired_slow``) so the cost is paid once per host.
        """
        model_id = model_id or request.model.model_id
        notices: list[str] = []
        floor = _openrouter_retire_below_tps(self._settings)
        if floor <= 0 or request.purpose != "turn":
            return notices
        output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
        measured_us, measured_tokens, _ = _decode_measure(
            decode_us=decode_us, output_deltas=output_deltas, output_tokens=output_tokens
        )
        if measured_us and measured_tokens >= self.HOST_SLOW_MIN_OUTPUT_TOKENS:
            rate = measured_tokens / (measured_us / 1_000_000.0)
            self._provider_host_rate.setdefault(model_id, {})[served] = rate
            notice = self._strike_slow_host(model_id, served, rate, measured_tokens, floor, now)
            if notice:
                notices.append(notice)
        # Promotion runs on EVERY scored turn, not just the slow host's: the proof
        # a release waits for is a measured-fast reading on some other host, which
        # arrives on that host's turn.
        notices.extend(self._promote_released_hosts(model_id, floor))
        return notices

    def _strike_slow_host(
        self, model_id: str, served: str, rate: float, tokens: int, floor: float, now: float
    ) -> str | None:
        """Fold one qualifying reading for ``served``; retire or release on the Nth.

        Split from :meth:`_score_host_decode_rate` only to keep that method the
        policy statement; the notice text it returns is the user-visible record of
        a retirement or release.
        """
        strikes = self._provider_slow_strikes.setdefault(model_id, {})
        strike_at = self._provider_slow_strike_at.setdefault(model_id, {})
        if rate >= floor:
            strikes.pop(served, None)
            strike_at.pop(served, None)
            # Healthy again: an unpromoted release is lifted and the pin may be
            # re-acquired from this very turn.
            self._provider_slow_released.get(model_id, set()).discard(served)
            return None
        count = strikes.get(served, 0) + 1
        previous_strike_at = strike_at.get(served)
        if (
            previous_strike_at is not None
            and (now - previous_strike_at) > self.HOST_SLOW_STRIKE_MAX_GAP_S
        ):
            # Stale evidence: a first reading, not the next of a run.
            count = 1
        strikes[served] = count
        strike_at[served] = now
        if count < self.HOST_SLOW_STRIKES_TO_RETIRE:
            return None
        retired = self._provider_retired.setdefault(model_id, set())
        released = self._provider_slow_released.setdefault(model_id, set())
        if served in retired or served in released:
            return None
        strikes.pop(served, None)
        strike_at.pop(served, None)
        if self._provider_affinity.get(model_id) == served:
            del self._provider_affinity[model_id]
        faster = self._known_faster_hosts(model_id, served, floor)
        if faster and len(retired) < self.MAX_RETIRED_PROVIDERS:
            retired.add(served)
            self._provider_retired_slow.setdefault(model_id, set()).add(served)
            logger.debug(
                "host speed: retiring %s for %s -- %d consecutive turns decoding under "
                "%.1f tok/s (latest %.1f over %d tokens); %s measured at or above it",
                served,
                model_id,
                count,
                floor,
                rate,
                tokens,
                ", ".join(faster),
            )
            return (
                f"routing away from {served}: it decoded at {rate:.0f} tok/s for "
                f"{count} turns in a row (floor {floor:g}); the next request may "
                "start on a cold prompt cache"
            )
        if faster:
            # A faster host exists but the cap is spent. Logged once per model --
            # at the cap this branch is reached on every later slow run.
            if not self._provider_retire_capped.get(model_id):
                self._provider_retire_capped[model_id] = True
                logger.debug(
                    "host speed: not retiring %s for %s (%.1f tok/s) -- already at the "
                    "%d-host cap; `ignore` is a hard filter and an unbounded set "
                    "risks leaving no eligible endpoint",
                    served,
                    model_id,
                    rate,
                    self.MAX_RETIRED_PROVIDERS,
                )
            return None
        # No measured-fast alternative: release the pin, never `ignore`. See the
        # "proof of a faster route" paragraph of the caller's docstring.
        released.add(served)
        logger.debug(
            "host speed: releasing the pin on %s for %s -- %d consecutive turns "
            "decoding under %.1f tok/s (latest %.1f over %d tokens) and no other "
            "host has been measured at or above the floor, so it is not ignored",
            served,
            model_id,
            count,
            floor,
            rate,
            tokens,
        )
        return (
            f"{served} decoded at {rate:.0f} tok/s for {count} turns in a row "
            f"(floor {floor:g}); no longer pinning it"
        )

    def _known_faster_hosts(self, model_id: str, host: str, floor: float) -> list[str]:
        """Un-retired hosts other than ``host`` last measured at or above ``floor``."""
        retired = self._provider_retired.get(model_id, set())
        rates = self._provider_host_rate.get(model_id, {})
        return sorted(h for h, r in rates.items() if h != host and h not in retired and r >= floor)

    def _promote_released_hosts(self, model_id: str, floor: float) -> list[str]:
        """Turn each released host into a retirement once a faster host is known.

        The release is the reversible half of a speed retirement (see
        :meth:`_score_host_decode_rate`); this is where it earns the hard
        ``ignore``. Bounded by the shared cap, and a host that is no longer slow
        had its release lifted when it was measured, so only hosts still under
        suspicion get here.
        """
        released = self._provider_slow_released.get(model_id)
        if not released:
            return []
        notices: list[str] = []
        retired = self._provider_retired.setdefault(model_id, set())
        for host in sorted(released):
            faster = self._known_faster_hosts(model_id, host, floor)
            if not faster or len(retired) >= self.MAX_RETIRED_PROVIDERS:
                continue
            released.discard(host)
            retired.add(host)
            self._provider_retired_slow.setdefault(model_id, set()).add(host)
            logger.debug(
                "host speed: retiring %s for %s -- released earlier, and %s is now "
                "measured at or above %.1f tok/s",
                host,
                model_id,
                ", ".join(faster),
                floor,
            )
            notices.append(
                f"routing away from {host}: it was slow and {faster[0]} has since "
                f"decoded at or above {floor:g} tok/s; the next request may start on "
                "a cold prompt cache"
            )
        return notices

    def fork(
        self,
        session_id: str,
        *,
        cache_lineage_id: str | None = None,
        inherit_route_state: bool = False,
        primary_selector: str | None = None,
    ) -> "SessionStreamFn":
        """Create a conversation owner sharing transport and parent activity count.

        Route pins, callbacks, effort decisions and usage attribution are local
        to the child. When ``inherit_route_state`` is True (an inherit-model
        child running the parent's primary model with no launch pin), snapshot-
        copy the parent's active failover route state so the child does not
        cold-hit a dead primary or benched intermediate hop; the child still
        owns its own ``FailoverRouteState`` instance and never shares mutable
        state by reference. Cache lineage sharing is opt-in for true transcript
        forks and one-way seeds the child's healthy OAuth sticky credential.
        """
        if self._closed:
            raise RuntimeError("cannot fork a closed session stream")
        child = SessionStreamFn(
            self._auth_store,
            self._settings,
            session_id,
            cache_lineage_id,
            _transport=self._transport,
            _child_request_counter=self._descendant_request_counter,
            _counts_as_child_request=True,
        )
        self._transport.owners += 1
        child._parent_session_id = self._session_id
        child._descendant_request_counter = self._descendant_request_counter
        # The observation carrier is ROOT-scoped, so every fork in the tree
        # resolves the same subscriber holder. This must be the root REFERENCE
        # rather than a copied holder value: a child forked while the root had
        # no subscribers must still be covered when the root subscribes later
        # (the pre-existing-child case), and a literal ``None`` copy could
        # never see the install. Ordinary routing callbacks, credential pins
        # and cache identity stay child-local exactly as before -- only this
        # carrier is shared. ``getattr`` because recorder-style doubles build
        # streams via ``object.__new__`` and never ran ``__init__``; a stream
        # with no carrier reads exactly like a root with no subscribers.
        child._observation_root = getattr(self, "_observation_root", None) or self
        # Inherit active scoped request budgets so any descendant spawned during
        # a bounded repair turn or budgeted subagent shares the same atomic cap.
        # Unenforced ones only count the parent's own check: the child keeps this
        # list for life, long after the parent uninstalls that check. Nor does a
        # budget marked ``inheritable=False`` travel — the warm-evidence-verify
        # gate's enforced budget caps the parent turn's own gate rounds only, so
        # a subagent spawned during the gate starts with a clean slate instead
        # of the gate's already-spent count.
        child._scoped_request_budgets = [
            budget
            for budget in getattr(self, "_scoped_request_budgets", ())
            if getattr(budget, "enforced", True) and getattr(budget, "inheritable", True)
        ]
        if inherit_route_state:
            parent_selector = self._primary_selector
            if (
                primary_selector is None
                or parent_selector is None
                or parent_selector == primary_selector
            ):
                src = self._route_state
                dst = child._route_state
                dst.active = src.active
                dst.primary_retry_at_ms = src.primary_retry_at_ms
                dst.quota_pinned = src.quota_pinned
                dst.activated_at_ms = src.activated_at_ms
                dst.target_retry_at_ms = dict(src.target_retry_at_ms)
                dst.fast_refused = set(src.fast_refused)
                dst.route_epoch_ms = src.route_epoch_ms
                dst.settled_at_ms = src.settled_at_ms
                dst.settled_fault_kind = src.settled_fault_kind
                dst.settled_verified = src.settled_verified
                # Never inherit an in-flight probe flag; the child earns its own probe.
                dst.primary_probe_pending = False
                child._primary_selector = parent_selector or primary_selector
                child._usage_checked_selector = self._usage_checked_selector
                child._usage_checked_at = self._usage_checked_at
                # Install a strictly gated child->parent settled-route mirror.
                parent_ref = weakref.ref(self)

                def _mirror_to_parent() -> None:
                    parent = parent_ref()
                    if parent is None or parent._closed:
                        return
                    parent._mirror_child_route_state(child)

                child._parent_route_mirror = _mirror_to_parent
        if cache_lineage_id:
            # A TRUE transcript fork replays a byte-identical prefix, so the
            # parent's host is genuinely warm for it — the same reasoning that
            # makes the fork inherit ``cache_lineage_id`` in the first place. A
            # fresh delegated prompt (no lineage) shares no prefix and must not
            # inherit a pin that would only narrow its host pool.
            #
            # A COPY, never the parent's dict: the child re-pins on its own
            # ends, and letting that move the parent's pin would hand the
            # parent a host chosen for a conversation it is not having.
            child._provider_affinity = dict(self._provider_affinity)
            # The retirements travel with it, deep-copied for the same reason:
            # they were learned against THIS prefix, which the fork replays, so
            # the child would otherwise re-discover each dead host the
            # expensive way.
            child._provider_retired = {
                model: set(hosts) for model, hosts in self._provider_retired.items()
            }
            # The speed retirements are a subset of the set above, so the child
            # needs the marker with it or its first compaction would forget them;
            # and the measured rates travel so the child's "a faster host exists"
            # guard reads the same facts the parent's does.
            child._provider_retired_slow = {
                model: set(hosts) for model, hosts in self._provider_retired_slow.items()
            }
            child._provider_host_rate = {
                model: dict(rates) for model, rates in self._provider_host_rate.items()
            }
            child._provider_slow_released = {
                model: set(hosts) for model, hosts in self._provider_slow_released.items()
            }
            # One-way seed the child's own AuthStore sticky + valid affinity
            # receipt slots so the forked transcript hits the parent's cached
            # OAuth account on turn 1 without sharing mutable state.
            seed_copy = getattr(self._auth_store, "copy_warm_sticky_seed", None)
            if callable(seed_copy) and self._session_id:
                try:
                    seed_copy(self._session_id, session_id)
                except Exception:  # noqa: BLE001
                    logger.debug("Warm sticky seed copy failed", exc_info=True)
        return child

    def _mirror_child_route_state(self, child: "SessionStreamFn") -> None:
        """Merge a verified settled route from an inherit-model child into parent.

        Enforces all four MEDIUM-1 safety invariants:
        1. ``child._route_state.launch_pin is None`` and matching primary selector.
        2. Only mirrors verified completions (``settled_verified is True``);
           fallback activations must be provider-level faults (``quota`` or
           ``server``), never request/billing/aborted/cancelled faults.
        3. Monotonic epoch/timestamp gate: ignores any stale child settle older
           than the parent's latest route epoch or primary success.
        4. Never mirrors ``quota_pinned=True`` with ``primary_retry_at_ms == 0``;
           always preserves at least a 60s cooldown floor.
        """
        c_state = child._route_state
        p_state = self._route_state
        if c_state.launch_pin is not None:
            return
        if not child._primary_selector or child._primary_selector != self._primary_selector:
            return
        if not c_state.settled_verified:
            return
        if c_state.settled_at_ms <= p_state.route_epoch_ms:
            return
        now_ms = int(time.time() * 1000)
        # Always merge still-active fallback target benches (advisory).
        for key, deadline in c_state.target_retry_at_ms.items():
            if deadline > now_ms:
                p_state.target_retry_at_ms[key] = max(
                    p_state.target_retry_at_ms.get(key, 0), deadline
                )
        if c_state.active is not None:
            if c_state.settled_fault_kind not in ("quota", "server"):
                return
            min_retry = now_ms + 60_000
            retry_at = max(c_state.primary_retry_at_ms, min_retry)
            p_state.active = c_state.active
            p_state.primary_retry_at_ms = max(p_state.primary_retry_at_ms, retry_at)
            p_state.quota_pinned = c_state.quota_pinned
            p_state.activated_at_ms = c_state.activated_at_ms or c_state.settled_at_ms
            p_state.settled_at_ms = c_state.settled_at_ms
            p_state.settled_fault_kind = c_state.settled_fault_kind
            p_state.settled_verified = True
            p_state.route_epoch_ms = max(p_state.route_epoch_ms + 1, c_state.settled_at_ms)
            p_state.cancel_primary_probe()
        elif p_state.active is not None:
            # Child proved primary recovered cleanly after our pin!
            p_state.clear()
            p_state.settled_verified = True
            p_state.settled_at_ms = c_state.settled_at_ms
            p_state.route_epoch_ms = max(p_state.route_epoch_ms + 1, c_state.settled_at_ms)

    def subscribe_requests(self, handler: Callable[[Any], None]) -> Callable[[], None]:
        """Opt this stream's TREE into request-final observation.

        Effective for requests BEGUN while subscribed: the handler set is
        snapshotted at each request's start, so a request already in flight
        follows whatever the snapshot said, and requests that finished before
        the call are never replayed (a caller must install before the work it
        wants observed). Returns an idempotent unsubscribe.

        Installs on the ROOT holder regardless of which stream in the tree is
        asked, because the observed identity is root-tree scoped: a
        subscription is one tree's, never a process-global hook.
        """
        root = getattr(self, "_observation_root", None) or self
        holder = getattr(root, "_request_observers", None)
        if holder is None:
            # Lazily allocated on first install; fork's shared root reference
            # is what lets a child forked earlier reach it.
            holder = RequestSubscriberHolder()
            root._request_observers = holder
        return holder.subscribe(handler)

    def install_request_admission(self, policy: RequestAdmission) -> Callable[[], None]:
        # Use the same root reference as observation so preforked children see
        # a late install and a subtree cannot replace the tree's spend authority.
        root = getattr(self, "_observation_root", None) or self
        if getattr(root, "_request_admission", None) is not None:
            raise RuntimeError("request admission is already installed on this session tree")
        root._request_admission = policy
        active = True

        def uninstall() -> None:
            nonlocal active
            if active:
                root._request_admission = None
                active = False

        return uninstall

    def install_scoped_request_budget(self, budget: Any) -> Callable[[], None]:
        """Attach a scoped request budget to THIS stream and future forks.

        Composes *underneath* the single root ``_request_admission`` policy so
        wall-clock and USD spend limits stay dominant while one turn or child
        subtree can enforce an atomic request ceiling across its descendants.
        """
        budgets = getattr(self, "_scoped_request_budgets", None)
        if budgets is None:
            budgets = []
            self._scoped_request_budgets = budgets
        budgets.append(budget)
        active = True

        def uninstall() -> None:
            nonlocal active
            if active:
                active = False
                idx = next((i for i, item in enumerate(budgets) if item is budget), None)
                if idx is not None:
                    budgets.pop(idx)

        return uninstall

    def bind_request_actor(self, *, job_id: str | None, actor_role: str | None) -> None:
        """Attach the child Session's existing job/role identity to this stream.

        Called by the subagent fork site with the values it already passes to
        the child Session constructor (``job_id``, ``agent_type``) so an
        observation can attribute a request to the delegated role that made
        it without a new agent registry and without guessing from model names.
        Display/attribution metadata only -- never an authorization identity.
        """
        self._request_job_id = job_id
        self._request_actor_role = actor_role

    def _request_observation_target(
        self,
    ) -> tuple[RequestSubscriberHolder, tuple[Callable[[Any], None], ...]] | None:
        """Resolve the observation target ONCE, at request start.

        The single resolution per request is the contract: no per-delta
        observer check exists, and the ``None`` fast path is this method
        returning ``None`` after two tolerant attribute reads (``getattr``:
        recorder rigs build streams via ``object.__new__`` without
        ``__init__``, and a stream with no carrier must read like a root with
        no subscribers). The returned snapshot tuple is what the request's
        final notifies, so subscribing or unsubscribing mid-request cannot
        change which handlers a given request delivers to.
        """
        root = getattr(self, "_observation_root", None) or self
        holder = getattr(root, "_request_observers", None)
        if holder is None:
            return None
        return holder, holder.snapshot()

    def _notify_request_final(
        self,
        target: tuple[RequestSubscriberHolder, tuple[Callable[[Any], None], ...]],
        *,
        request_id: str,
        request: ChatRequest,
        usage: Any,
        upstream_host: str | None,
        ok: bool,
        outcome: str,
        duration_ms: float,
        usage_estimated: bool = False,
    ) -> None:
        """Build and deliver one record; never raises into the request path.

        The whole block is best-effort: an observation bug must not mask the
        provider's outcome or fail a turn the analytics side already recorded
        (the same contract ``_record_usage`` lives under). Handler failures
        are counted on the holder and surfaced on the owning session's
        shutdown receipt.
        """
        try:
            holder, handlers = target
            root = getattr(self, "_observation_root", None) or self
            observation = build_request_final_observation(
                request_id=request_id,
                tree_id=root._session_id,
                session_id=self._session_id,
                parent_session_id=self._parent_session_id,
                job_id=self._request_job_id,
                actor_role=self._request_actor_role,
                request=request,
                usage=usage,
                upstream_host=upstream_host,
                ok=ok,
                outcome=outcome,
                duration_ms=duration_ms,
                usage_estimated=usage_estimated,
            )
            holder.notify(handlers, observation)
        except asyncio.CancelledError:
            # Belt for an OBSERVER-originated CancelledError escaping the
            # build/delivery path (the per-handler loop in ``notify`` isolates
            # its own): the block above is synchronous, so a CancelledError
            # raised here came from observer code — an ambient cancellation of
            # the request is delivered at awaits, and there is none. Counted
            # like any callback failure and never allowed to mask the
            # provider's successful result (review round 1, R5). The request's
            # OWN cancellation accounting is untouched: that is ``ok`` /
            # ``outcome`` on the record, set by the caller.
            try:
                holder, _handlers = target
            except Exception:  # noqa: BLE001 -- counting must not become the failure
                holder = None
            if holder is not None:
                holder.note_delivery_failure("CancelledError escaped the delivery block")
        except Exception:  # noqa: BLE001 -- observation never breaks a turn
            logger.warning("request observation delivery failed", exc_info=True)

    @property
    def routing_settings(self) -> Mapping[str, Any]:
        """The settings mapping THIS stream will actually route on.

        Captured at session build (``session_factory``) and REBOUND by
        :meth:`apply_settings` whenever the process's config watcher sees
        ``config.yml`` change, so it tracks disk within the watcher's poll
        interval. A read-only surface that wants to report what the SESSION
        will do has to read this rather than re-reading the file — the two
        agree by construction now, but this is the one that is authoritative.

        Exposed read-only; :meth:`apply_settings` is the single write door.
        """
        return self._settings if isinstance(self._settings, Mapping) else {}

    def _push_usage_aware_pick(self, settings: Mapping[str, Any] | None) -> None:
        """Push the centrally resolved account policy at construction and hot apply.

        The auth store copies this preference rather than reading session config
        per call. Rebinding the mapping alone can therefore report an applied
        value while selection still uses the old policy. Constructor and hot
        apply MUST share this helper; the resolver owns canonical precedence,
        the reset-soonest default and strict legacy-boolean compatibility.

        Duck typing retains the older failover-store protocol: stores with the
        enum setter receive all three policies, while older hosts receive only
        the headroom compatibility flag. Neither path clears a valid affinity
        lease or unrelated provider/model/effort route state.
        """
        from local_operator.providers.account_policy import (
            effective_account_selection_policy,
        )

        policy = effective_account_selection_policy(settings)
        configure_policy = getattr(self._auth_store, "configure_account_selection_policy", None)
        if callable(configure_policy):
            # Rebind the preference without clearing a still-useful success
            # lease or unrelated provider/model/effort route pins.
            configure_policy(policy)
        else:
            configure_pick = getattr(self._auth_store, "configure_usage_aware_pick", None)
            if callable(configure_pick):
                configure_pick(policy == "headroom")

    def apply_settings(self, values: Mapping[str, Any] | None) -> None:
        """Rebind the settings mapping every routing decision reads.

        Nearly sufficient on its own, because almost nothing here caches a
        DERIVED view: ``RetrySettings.from_settings(self._settings)`` runs per
        model call, ``_openai_api_mode`` per client build, and the effort ladder
        reads ``self._settings["effort"]`` per message. The one exception is
        ``retry.usageAwareAccountPick``, which is PUSHED into the auth store
        rather than pulled from the mapping, so it is re-pushed here — see
        :meth:`_push_usage_aware_pick`.

        Deliberately does NOT touch ``_route_state``, the usage memo, or the
        per-message effort freeze: a pinned hard fallback must survive a
        threshold edit (the provider that just rejected us has not recovered
        because the user typed a number), and a mid-message effort is frozen
        for a reason ``_effort_for`` documents. Those reset on their own
        boundaries.

        Called from ``Session._apply_config_change``. Child sessions subscribe
        to the process config watcher too, publishing the same settings into
        their independently owned streams.
        """
        self._settings = values
        self._push_usage_aware_pick(values)
        from local_operator.providers.failover import RetrySettings

        retry = RetrySettings.from_settings(values)
        if not retry.recovery_probe_enabled:
            probe, self._recovery_probe = self._recovery_probe, None
            if probe is not None:
                probe.cancel()
            self._route_state.notify_probe_wake()
        elif self._route_state.active is not None and self._route_state.probe_eligible:
            self._route_state.probe_interval_ms = retry.recovery_probe_interval_ms
            self._route_state.notify_probe_wake()
            self._ensure_recovery_probe()

    def set_notice_handler(
        self, handler: Callable[[str, str], Awaitable[None] | None] | None
    ) -> None:
        """Install the owning session's event bridge."""
        self._notice_handler = handler

    def set_route_handler(
        self, handler: Callable[[Any, str], Awaitable[None] | None] | None
    ) -> None:
        """Install the owning session's fallback-route bridge.

        Called with the active ``FallbackTarget`` when a fallback pins, and with
        ``None`` when the route returns to the primary — both edges, because a
        model display that only ever learns "fell back" keeps naming the
        fallback after the primary has recovered.
        """
        self._route_handler = handler

    def set_credential_binding(self, recorder: Any | None) -> None:
        """Install the mesh credential binding recorder for this session.

        The plain-store half of the binding's local feed
        (``session/credential_binding.py``): with a recorder installed,
        :meth:`_note_serving_binding` reads the same per-session sticky that
        ``preflight_usage`` reads at its boundary and reports the serving
        credential after every request. Optional by design — a stream built
        without a session transcript (exec preflight, Radient, every 0-peer
        root) never calls it.
        """
        self._credential_binding = recorder

    def restore_fallback(self, selector: str, effort: str | None, primary_selector: str) -> None:
        """Re-pin a fallback route persisted by a previous run of this session.

        A resumed session whose transcript says "requests were being served by
        the fallback" should keep being served by it rather than re-sending the
        first prompt to the provider that was failing when the session closed.
        Pinned WITHOUT a cooldown: the next message boundary's preflight is
        free to probe the primary immediately, so a recovered provider is
        picked back up on the first turn rather than after an arbitrary wait.

        ``primary_selector`` is the SELECTED model this pin belongs to, seeded
        into the preflight's selector memo because that memo starts ``None``:
        without it the first ``preflight_usage`` call reads the primary as "a
        different model than last time" and clears the pin it was just handed,
        making every restore a no-op.

        Set directly rather than through ``activate`` so NEITHER handler fires:
        the transcript replay already shows the original fallback notice
        (re-announcing it on every resume reads as a fresh failure that did not
        happen), and the restoring session sets its own display/persistence
        state from the same entry it restored this pin from — a settle edge
        here would only write that entry back to the transcript it came from.
        """
        from local_operator.providers.failover import (
            FallbackTarget,
            RetrySettings,
            parse_selector,
        )

        self._route_state.active = FallbackTarget(selector, effort)
        self._route_state.quota_pinned = False
        self._route_state.cancel_primary_probe()
        # The same minimum grace the live driver gives a fresh pin (60s):
        # without it the TUI's boot-time quota preflight — which runs seconds
        # after this and probes only that the primary HAS AUTH, not that it
        # recovered — would clear the pin before the first request proved
        # anything, turning every restore into an immediate un-restore. When
        # periodic recovery probing is enabled for an eligible primary, seed
        # its schedule here synchronously without spawning a task; the first
        # async entry into this stream starts the background probe loop.
        now_ms = int(time.time() * 1000)
        self._route_state.activated_at_ms = now_ms
        retry = RetrySettings.from_settings(self._settings)
        primary_provider, _ = parse_selector(primary_selector)
        if (
            retry.recovery_probe_enabled
            and primary_provider
            and primary_provider != "google-ai-ultra"
        ):
            self._route_state.probe_eligible = True
            self._route_state.probe_interval_ms = retry.recovery_probe_interval_ms
            self._route_state.next_probe_at_ms = now_ms + retry.recovery_probe_initial_delay_ms
            self._route_state.primary_retry_at_ms = max(
                now_ms + 60_000, self._route_state.next_probe_at_ms
            )
        else:
            self._route_state.probe_eligible = False
            self._route_state.probe_interval_ms = 0
            self._route_state.next_probe_at_ms = 0
            self._route_state.primary_retry_at_ms = now_ms + 60_000
        self._primary_selector = primary_selector

    def mark_launch_pin(self, selector: str) -> None:
        """Record the model a CHILD was launched on, holding failover to it.

        Called once, at child build, by ``harness/subagent.py`` — and only
        when the launch resolved an explicit ``model_spec`` (a role tier, or a
        resumed child's recorded tier). Parents and inherit-children never
        call it, which is the property the whole pin policy is gated on: the
        same-credential probation, the same-family descent order and the
        strict cross-vendor refusal all read ``_route_state.launch_pin`` and
        stay inert while it is ``None``. A child's run is one message, so
        this build is the only boundary at which the fact can be recorded.
        """
        self._route_state.launch_pin = selector

    def clear_launch_pin(self) -> None:
        """Drop the launch pin: the child now INHERITS rather than owns a model.

        The inverse of :meth:`mark_launch_pin`, used only by ``hub
        op='set_model' model='inherit'``. Left in place, the pin's same-family
        descent and cross-vendor refusal would keep steering an inheriting
        child's failover by a tier it no longer runs on.
        """
        self._route_state.launch_pin = None

    def request_reprobe(self, *, withdraw: bool = False) -> None:
        """Treat the NEXT model call as a quota re-probe boundary.

        Why: a successful fallback stays pinned for the rest of a user message,
        and a running subagent's whole task is one message, so its pin was
        never re-decided while it ran. A hub nudge (``set_model``, ``steer``)
        is the only boundary a running child gets; this arms the preflight's
        gate for it without spending the effort-classification token.

        ``withdraw`` also drops the pinned route outright (the same silent
        clear an explicit ``/model`` re-selection uses): an operator saying
        "go back to the primary" overrides even a transport pin's cooldown, and
        a primary still out of quota simply fails over again on that call. A
        plain steer does NOT withdraw: it re-probes exactly as a new user
        message would, so a transport pin keeps its cooldown.

        Synchronous like :meth:`withdraw_fallback`; the probe itself runs inside
        the next ``preflight_usage``.
        """
        if withdraw:
            self.withdraw_fallback()
        self._reprobe_pending = True

    def _arm_midturn_reprobe(self, now_ms: int | None = None) -> bool:
        """Arm a re-probe when a fallback has been pinned for a full interval.

        Why: ``begin_message`` is the only boundary that re-checks the
        primary, and a run that answers job results, peer messages and wakes
        inside one turn (or a subagent, whose task is one message) never meets
        another. The 2026-12-17 incident rode DeepSeek for ~15 h of one turn
        past the primary's reset. Called between requests only, so a route
        still never changes mid-stream. The interval is the existing
        ``FALLBACK_FAILURE_COOLDOWN_MS``: one primary round trip per 5 min on a
        transport pin, which still also honours ``primary_retry_due()`` inside
        ``preflight_usage``.
        """
        from local_operator.providers.failover import FALLBACK_FAILURE_COOLDOWN_MS

        state = self._route_state
        if state.active is None:
            return False
        now = int(time.time() * 1000) if now_ms is None else now_ms
        since = max(state.activated_at_ms, self._last_reprobe_ms)
        if now - since < FALLBACK_FAILURE_COOLDOWN_MS:
            return False
        logger.info(
            "fallback %s pinned %ds: re-probing primary %s mid-turn",
            state.active.selector,
            (now - state.activated_at_ms) // 1000,
            self._primary_selector,
        )
        self._last_reprobe_ms = now
        self._reprobe_pending = True
        return True

    def route_reprobe_due(
        self, *, now_ms: int | None = None, monotonic_s: float | None = None
    ) -> bool:
        """Whether an active fallback is due for a metered primary re-probe.

        Unlike the ordinary message preflight, a live quota pin still honors
        the 60-second usage memo here: a long tool loop must not probe the
        primary after every tool result. Other pins require both that memo and
        the primary cooldown. Clock injection keeps the boundary deterministic.
        """
        if self._reprobe_pending:
            return False
        route = self._route_state
        if route.active is None:
            return False
        from local_operator.providers.failover import RetrySettings

        retry = RetrySettings.from_settings(self._settings)
        live_quota = retry.usage_aware_fallback and route.quota_pinned
        if not live_quota and not route.primary_retry_due(now_ms):
            return False
        now = time.monotonic() if monotonic_s is None else monotonic_s
        return now - self._usage_checked_at >= self.USAGE_CHECK_TTL_S

    @property
    def route_quota_pinned(self) -> bool:
        """Whether the active fallback was pinned on a QUOTA verdict."""
        return self._route_state.active is not None and self._route_state.quota_pinned

    def set_fast_refused_handler(
        self, handler: Callable[[str, str], Awaitable[None] | None] | None
    ) -> None:
        """Install the owning session's fast-mode refusal bridge.

        Called with ``(selector, provider_message)`` the FIRST time a route
        refuses fast mode for this session's account. The session uses it to
        tell the user and to switch its own dial off, so the band stops
        asserting ``fast`` over requests being served at standard speed.
        """
        self._fast_refused_handler = handler

    def forget_fast_refusal(self) -> None:
        """The user turned fast mode on again: let the next request re-ask.

        Every selector, not just the current one: the entitlement is an
        account fact, and a user who re-arms the dial after buying credits
        expects it to work on whichever model they switch to next.
        """
        self._route_state.forget_fast_refusal()

    async def _on_fast_refused(self, selector: str, message: str) -> None:
        # The provider's own words are the useful half ("Usage credits are
        # required for fast mode."); the clause after names what the session
        # did about it. Warning, not error: the turn is being served. Opens
        # with the feature's `fast mode:` subject like every other line of
        # it, and the fixed text is kept short (design D7): with Anthropic's
        # measured message the line is 129 cells, inside the 140-cell notice
        # budget at the 150-cell reference frame.
        if self._fast_refused_handler is None:
            # NO SESSION TO TELL: a bare stream fn (a subagent's, a harness's)
            # speaks for itself. With a handler installed the OWNING SESSION is
            # the narrator, because it is the only side that knows whether a
            # dial actually moved — and two lines for one refusal is its own
            # defect. See ``Session._on_fast_refused``.
            await self._notice(
                f"fast mode: refused by {selector} — {message.strip().rstrip('.')}; "
                "switched off, serving at standard speed",
                "warning",
            )
            return
        result = self._fast_refused_handler(selector, message)
        if inspect.isawaitable(result):
            await result

    def withdraw_fallback(self) -> None:
        """The user explicitly re-selected a model; drop the pinned fallback route.

        The inverse of :meth:`restore_fallback`. A fallback pin rescues the
        SELECTED model by routing around it; when the user deliberately picks a
        model again — including re-picking the very model a fallback displaced
        them from — the pin's premise is withdrawn and the next request must go
        to the primary.

        Needed because the ordinary clear is selector-driven: ``preflight_usage``
        resets the route only when it sees a DIFFERENT selector than the memoized
        primary. A same-model re-selection never changes the selector, so that
        lazy clear never fires and the session stays glued to the fallback until
        the user switches away and back — the reported stuck-fallback symptom.

        Silent on purpose — :meth:`FailoverRouteState.clear`, not
        ``clear_settled``. The owning Session has already moved its own display
        state and emitted the ``ModelChangeEvent`` for this withdrawal; firing a
        settle edge here would re-persist and re-announce what the session just
        recorded. Hosts without a route capability simply never call this.

        Must stay SYNCHRONOUS for the same reason :meth:`on_model_changed` does:
        ``Session.set_model`` is sync and discards a returned awaitable.
        """
        self._route_state.clear()
        probe, self._recovery_probe = self._recovery_probe, None
        if probe is not None:
            probe.cancel()
        # The selector memo still matches the re-selected model, so preflight
        # would otherwise trust the quota reading that pinned the fallback for
        # the rest of the TTL. Reset the clock so the explicit re-selection gets
        # a fresh probe at the next boundary instead of inheriting the stale
        # verdict.
        self._usage_checked_at = 0.0

    def seed_cache_diagnostics(self, previous_id: str) -> None:
        """Continue a persisted cache-diagnostics chain after a resume.

        ``Session`` calls this at construction with the newest diagnosed id its
        transcript recorded, so the first turn of a resumed process compares
        against the previous process's last turn instead of opening at
        ``previous_message_id: null`` (which recorded a prefix break caused by
        an edited instruction file as ``baseline``; PR #2984 QA Q1). A stale
        id is harmless: the API answers ``previous_message_not_found`` once
        its fingerprint has expired, and that verdict is already handled.

        Never overwrites a live chain: a stream that already diagnosed a turn
        in THIS process holds a fresher id than any transcript row.
        """
        if self._cache_diagnostics_previous_id is None and previous_id:
            self._cache_diagnostics_previous_id = previous_id

    def begin_message(self) -> None:
        """Mark the next model call as a user-message boundary."""
        self._message_boundary_pending = True
        # A switch nobody spent a check on does not carry into the next message:
        # this boundary re-checks whatever model it opens on anyway.
        self._quota_recheck_for = None
        self._message_effort = None
        self._message_tier = None

    def on_model_changed(self, model: ModelSpec) -> None:
        """The session switched model mid-message; re-open the new model's quota check.

        Only called when the provider/model pair genuinely changed — ``/effort``
        and per-request sampling overrides write the spec constantly and must
        not each pay for this (see ``Session.set_model``).

        Must stay SYNCHRONOUS: ``Session.set_model`` is a sync method and
        discards a returned awaitable, which is the right contract for what is
        only a cache invalidation.

        The EFFORT is deliberately not touched here. It is re-fitted at apply
        time against the request's own spec (:meth:`_effort_for`), because the
        model handed to this hook is not guaranteed to be the model the next
        request actually carries — the loop's resolver can fall back — and
        fitting to one while applying to the other is how the two drift
        (review F9).
        """
        # ONLY the quota gate, and it is its OWN token on purpose.
        # ``_message_boundary_pending`` also gates effort CLASSIFICATION, so
        # re-arming that to get a quota check would re-grade the turn from
        # whatever aside happens to be the newest user-role message — the exact
        # defect review F2 found.
        #
        # Without a token of its own the new provider went unchecked for the
        # rest of the turn (review F7): ``preflight_usage``'s body sits behind
        # the boundary token, which the turn's FIRST call already spent, so
        # clearing the memo behind that gate achieved nothing.
        #
        # The token names the SELECTOR it was armed for, because a bare bool is
        # spent by whichever request reaches the preflight first — and that is
        # not necessarily a request on the new model. A call built just before
        # the switch can still be in flight (the loop resolves the spec two
        # yields before it calls the stream, and its resolver may fall back to
        # the run's snapshot), so a bool let a stale call consume the check the
        # new provider was owed, reproducing F7 on a narrower path (review F10).
        self._primary_spec = model
        self._quota_recheck_for = f"{model.provider}/{model.model_id}"

    def _effort_for(self, model: ModelSpec) -> str | None:
        """The frozen auto-effort as a rung ``model`` actually accepts.

        The level chosen at the message boundary is a rung on the ladder of the
        model in force AT THAT MOMENT, and ladders differ between models. A level
        the current model accepts is passed through unchanged; one it does not is
        replaced by re-fitting the same coarse judgement (the classifier's
        lo/med/hi tier) to this model's ladder. What is never done is sending the
        stored level blind, which is an HTTP 400 that reads as the switch having
        broken the session.

        Re-fitting rather than re-classifying is the point (review F2). The
        classifier reads the newest ``role="user"`` message, and mid-turn that is
        very often not the user's prompt: steering, wake, hub, job-result and
        todo-reminder asides all render as user turns. Re-classifying on a switch
        therefore graded the aside — a task opened at ``high`` continued at
        ``low`` after a "hurry up" nudge. The user's own prompt stays the thing
        that decided the depth, which is what freezing was for.

        Called per request rather than on the switch itself so the fit is always
        against the spec being sent (review F9).

        A level the new model ALREADY accepts is kept as-is rather than re-fitted
        (review F11). So a ``med`` prompt frozen as ``low`` on a two-rung ladder
        stays ``low`` on a three-rung one, where re-fitting would say ``medium``.
        That is deliberate: this function exists to keep requests legal, and
        silently deepening a level the user has been shown — and is being billed
        for — because the ladder got finer is a bigger surprise than a level that
        holds steady across a switch.
        """
        if self._message_effort is None:
            return None
        if self._message_effort in model.reasoning_efforts:
            return self._message_effort
        if self._message_tier is None:
            # A level with no tier behind it cannot be re-fitted, and it is not
            # on this model's ladder: dropping it costs one call's depth, where
            # sending it costs the call.
            return None
        from local_operator.model.effort_classifier import map_tier_to_effort

        cfg = self._settings.get("effort", {}) if isinstance(self._settings, Mapping) else {}
        allow_max = (
            bool(cfg.get("allowMax", cfg.get("allow_max", False)))
            if isinstance(cfg, Mapping)
            else False
        )
        return map_tier_to_effort(self._message_tier, model.reasoning_efforts, allow_max=allow_max)

    # -- Radient Saver (contract §6, §7, §9) ------------------------------------

    def bind_saver(
        self,
        *,
        redaction: Any | None = None,
        spend: Callable[[Any], None] | None = None,
    ) -> None:
        """Bind the owning session's redactor and spend sink for Radient Saver.

        Called by ``Session.__init__`` (the same division of labour as the notice
        bridge): the session owns the ``VariableStore`` whose two passes the
        upload must re-apply (§3.1, C-S2-3) and the channel ledger the ``saver``
        spend line lands in. A stream with no owner keeps the shape-table floor.
        """
        self._saver_redaction = redaction
        self._saver_spend = spend
        chain = self._saver_chain
        if chain is not None:
            if redaction is not None:
                from local_operator.saver.chain import upload_redaction

                chain.redaction = upload_redaction(redaction)
            chain.spend = spend

    def _saver_bypassed(self, request: ChatRequest) -> bool:
        """The silent bypasses (§6): nothing is uploaded and no notice is shown."""
        return (
            request.purpose != "turn"
            or request.isolated
            or request.has_one_turn_secrets
            or request.model.provider in {"radient", "radient-key"}
            or not request.messages
        )

    def saver_may_reduce(self, model: ModelSpec) -> bool:
        """Whether a main turn on ``model`` is, or may be, sent Saver-reduced.

        For the cache keep-alive (``compaction/keepalive.py``), whose ping is
        ``purpose="cache_keepalive"`` and so always bypasses the splice: while
        this is true the ping's unreduced prefix is not the one the next turn
        sends. Local only, never a network read: frozen epochs on the chain
        are proof, and otherwise the resolver is asked with the best-case
        availability exactly as :meth:`_saver_splice` asks it before its read.
        A relaunched runtime has no chain yet, so the second half is what
        detects a Saver session there. Over-reporting (signed out, no credit)
        only withholds a ping.
        """
        chain = self._saver_chain
        if chain is not None and getattr(chain, "frozen_ids", None):
            return True
        if model.provider in {"radient", "radient-key"}:
            return False
        from local_operator.saver.gate import (
            Availability,
            configured_mode,
            resolve_saver,
        )

        if configured_mode(self._settings) == "off":
            return False
        session_choice, agent_pin, parent_value = self._saver_choices()
        return resolve_saver(
            self._settings,
            Availability(True, True),
            session_choice=session_choice,
            agent_pin=agent_pin,
            parent_value=parent_value,
        ).on

    def mark_automation(self) -> None:
        """Mark this conversation as a non-interactive run for the cache-TTL policy.

        Called by ``exec_session.run_session`` and the SDK's session builder,
        the two entry points that know nobody idles between this run's calls.
        One-way: an automation run never becomes interactive in-process.
        """
        self._automation = True

    def _observe_turn_gap_detail(self, request: ChatRequest) -> tuple[bool, bool, bool]:
        """Record a turn start; return ``(after_long_gap, gap_was_long, previously_latched)``.

        START to START because the 5m entry is refreshed when a request starts:
        a gap past five minutes is an expiry whether it went into a long
        stream or a long tool. Measured here, before dispatch, so a request
        that ends a long gap can already request the main-thread TTL; when the
        turn completes in ``_record_stream`` with provider usage,
        :func:`anthropic_cache_ttl.update_automation_long_gap` reconciles the
        latch so early small-context gaps (``< 150k``), non-expiring 240-300 s
        gaps that still hit cache, and sessions returning to continuous warm 5m
        hits do not stay permanently pinned to 1h. Turn requests advance the
        anchor unconditionally at dispatch; a completed, non-isolated
        ``cache_keepalive`` ping with a warm cache hit (``>= 50%`` of prompt
        context read from cache, matching the keep-alive loops' circuit
        breaker) advances ``_last_turn_started`` to its ``started_at`` in
        ``_record_stream`` once the hit is proven (failed, incomplete, aborted,
        cold-miss, or partial ``stable_head``-only pings leave the anchor
        untouched so a genuine expiry still trips ``_had_long_gap``). Isolated
        errands and other auxiliary purposes do not refresh this conversation's
        prefix.
        """
        previously_latched = bool(getattr(self, "_had_long_gap", False))
        if request.purpose != "turn" or request.isolated:
            return (previously_latched, False, previously_latched)
        from local_operator.providers.anthropic_cache_ttl import (
            AUTOMATION_LONG_GAP_1H_THRESHOLD_S,
        )

        now = time.monotonic()
        previous = getattr(self, "_last_turn_started", None)
        self._last_turn_started = now
        gap_was_long = previous is not None and now - previous >= AUTOMATION_LONG_GAP_1H_THRESHOLD_S
        if gap_was_long:
            self._had_long_gap = True
            self._warm_5m_streak = 0
        return (bool(getattr(self, "_had_long_gap", False)), gap_was_long, previously_latched)

    def _observe_turn_gap(self, request: ChatRequest) -> bool:
        """Record a turn request's start; whether a long start-to-start gap is active."""
        return self._observe_turn_gap_detail(request)[0]

    def bind_saver_session(self, session: Any) -> None:
        """Read the owning session's live choice without sharing stream state.

        Forks bind their own child session, so a parent's slash command cannot
        silently change a child's upload decision.
        """
        self._saver_session = session

    def _saver_choices(self) -> tuple[bool | None, bool | None, bool | None]:
        from local_operator.saver.command import saver_choices

        # The SESSION's three inputs are named in ONE place (review M1/m1): a
        # second reader here once read a field nothing assigned, so this path
        # spliced while `/saver status` reported off for the same session.
        return saver_choices(getattr(self, "_saver_session", None), stream=self)

    async def _apply_saver(self, request: ChatRequest) -> ChatRequest:
        """Splice this conversation's Saver epochs into ``request``, or return it unchanged.

        Never raises and never fails the turn (§6): every failure path returns
        the request as given. With the gate off this reads one setting and
        returns, so no Saver client, task or socket ever exists.

        Whenever this returns the request UNSPLICED, the chain's frozen set is
        cleared (R-2): the session's prune sweep restricts itself to the
        frontier only while Saver is actually reducing the request, so a flip to
        off, a silent bypass (a Radient-served model) or a 402 gives back
        main's prune exactly.
        """
        spliced = request
        try:
            if not self._saver_bypassed(request):
                spliced = await self._saver_splice(request)
        except Exception as exc:  # noqa: BLE001 — an optimisation must never fail a turn
            # The type only (S-9): never ``exc_info`` or args, which could carry
            # conversation text into a DEBUG log.
            logger.debug("saver: apply failed (%s); sending unreduced", type(exc).__name__)
            spliced = request
        chain = self._saver_chain
        # R2-4: only a MAIN-TURN request may lift the prune restriction. An
        # `aside`, `clearance` or `compaction_advisor` call rides the session's
        # stream fn with `purpose != "turn"`, never touches the chain, and used
        # to clear the ids anyway — a sweep in between then blanked frozen
        # prefix rows, truncating the chain and paying for a re-upload.
        if (
            chain is not None
            and request.purpose == "turn"
            and spliced.frozen_prefix_messages is None
        ):
            chain.frozen_ids = frozenset()
        return spliced

    async def _saver_splice(self, request: ChatRequest) -> ChatRequest:
        from local_operator.saver.gate import (
            Availability,
            configured_mode,
            resolve_saver,
            start_availability_read,
        )

        mode = configured_mode(self._settings)
        if mode == "off":
            return request
        # NO BALANCE READ FOR A MODE THAT CANNOT TURN ON (R-1, S-22). The read
        # sends the user's Radient bearer, so it is only worth making when a
        # signed-in account with credit WOULD resolve on. Asking the resolver
        # that question with a best-case answer keeps this in step with the
        # gate instead of duplicating it: in LO1 `auto` is refused
        # (`auto_unavailable`) and `opt_in` has no session choice wired, so
        # neither reaches the network.
        session_choice, agent_pin, parent_value = self._saver_choices()

        def resolved(best: Availability | None) -> Any:
            return resolve_saver(
                self._settings,
                best,
                session_choice=session_choice,
                agent_pin=agent_pin,
                parent_value=parent_value,
            )

        if not resolved(Availability(True, True)).on:
            # The opt-out guard reads the SAME choice the resolver just used
            # (review m1): it read a field nothing assigned, so `is not False`
            # was always true and a user who typed `/saver off` still got the
            # sign-out notice on every turn.
            if mode == "opt_in" and session_choice is not False:
                await self._saver_signed_out_notice()
            return request
        # The availability read is NEVER awaited on the turn (R-1/S-4/Q1): it
        # runs in the background under its own total deadline, and until it
        # answers "signed in with credit" this turn goes unreduced.
        availability = self._saver_availability_read
        if availability is None or availability.expired():
            availability = start_availability_read()
            self._saver_availability_read = availability
        answered = availability.result()
        owner = getattr(self, "_saver_session", None)  # unbound before Session binds it
        if answered is not None and owner is not None:
            # Publish what the read answered so the badge's cached view converges
            # within one turn. Written as two attribute writes rather than a call
            # into ``saver.command`` on purpose: this is the per-turn path, and an
            # import there pulled the i18n runtime into it.
            owner._saver_availability = answered
            owner._saver_signed_in = answered.signed_in
        decision = resolved(availability.result())
        if not decision.on:
            return request
        chain = self._ensure_saver_chain()
        spliced = await chain.apply(request)
        if chain.needs_availability_refresh:
            # A 402 is the one runtime event that re-reads the balance (§8).
            self._saver_availability_read = None
            chain.needs_availability_refresh = False
        return spliced

    async def _saver_signed_out_notice(self) -> None:
        """Tell an `opt_in` user once per session that Saver needs a sign-in.

        Without a chain nothing else can say it (QA round 7, Q-R7-4): the
        chain's own signed-out notice only fires from a Radient answer, and
        this path never calls Radient. The check is LOCAL — whether exactly one
        Radient login is stored (`tunnels.api.credential_id`, the same rule the
        availability read uses) — so no request and no bearer leave the
        machine. Run off the loop because the credential store is a file.
        """
        if self._saver_signed_out_checked:
            return
        self._saver_signed_out_checked = True
        from local_operator.saver.chain import NOTICE_SIGNED_OUT, notice_message
        from local_operator.tunnels.api import credential_id

        try:
            await asyncio.to_thread(credential_id, None)
            return
        except Exception:  # noqa: BLE001 — no single Radient login: signed out
            pass
        try:
            await self._saver_notice(notice_message(NOTICE_SIGNED_OUT))
        except Exception as exc:  # noqa: BLE001 — a notice must never fail the turn
            logger.debug("saver: signed-out notice failed (%s)", type(exc).__name__)

    def _ensure_saver_chain(self) -> Any:
        chain = self._saver_chain
        if chain is not None:
            return chain
        from local_operator.saver.chain import (
            SaverChain,
            shared_client,
            upload_redaction,
        )
        from local_operator.saver.projection import shape_only_redaction

        # A stream with no session id still gets its own chain; the id is only
        # the correlation header and the turn-binding key, both per-object.
        chain = SaverChain(
            session_id=self._session_id or f"stream-{id(self):x}",
            client=shared_client(),
            redaction=upload_redaction(self._saver_redaction or shape_only_redaction()),
            notice=self._saver_notice,
            spend=self._saver_spend,
        )
        self._saver_chain = chain
        return chain

    async def _saver_notice(self, message: Any) -> None:
        """Deliver one keyed Saver notice through the session's notice bridge.

        The bridge carries ``(text, kind)``; the text is rendered from the
        catalogue in the active locale, and the reason behind it is a closed
        enum — never a server sentence (S-31).
        """
        from local_operator.i18n.messages import render
        from local_operator.i18n.text import active_locale

        text = render(message.code, dict(message.params), locale=active_locale())
        await self._notice(text, "warning")

    async def _notice(
        self,
        text: str,
        kind: str = "warning",
        *,
        code: str = "",
        params: dict[str, Any] | None = None,
        headline: str = "",
    ) -> None:
        if self._notice_handler is None:
            return
        if code or headline:
            try:
                sig = inspect.signature(self._notice_handler)
                param_names = set(sig.parameters)
                has_var_kw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                )
                accepts_code = has_var_kw or {"code", "params"}.issubset(param_names)
                accepts_headline = has_var_kw or "headline" in param_names
            except (TypeError, ValueError):
                accepts_code = False
                accepts_headline = False
            extra: dict[str, Any] = {}
            if code and accepts_code:
                extra["code"] = code
                extra["params"] = dict(params or {})
            if headline and accepts_headline:
                extra["headline"] = headline
            if extra:
                result = cast(Any, self._notice_handler)(text, kind, **extra)
            else:
                result = self._notice_handler(text, kind)
        else:
            result = self._notice_handler(text, kind)
        if inspect.isawaitable(result):
            await result

    async def _announce_quota_change(
        self,
        selector: str,
        token: str,
        text: str,
        kind: str = "warning",
        *,
        code: str = "",
        params: dict[str, Any] | None = None,
        headline: str = "",
    ) -> None:
        """Emit a quota notice once per distinct CONDITION for ``selector``.

        The preflight runs on every user-message boundary, so a persistent
        low/exhausted verdict recurs on every message the user sends — but the
        user only needs to hear about the CHANGE, not the same line echoed
        forever. ``self._last_quota_state`` remembers the SET of condition
        ``token``s already announced for this ``provider/model_id``; we speak
        only when ``token`` is not yet in that set (a genuinely new condition,
        or a recurrence after a healthy edge cleared the whole selector entry),
        then record it. Steady state is silent.

        ``token`` must be distinct per CONDITION, not merely per state: several
        different conditions (account-scope low/exhausted, model-tier-scope
        low/exhausted, tier-cap-spent-but-shared-remains) key on the same
        selector, and a token that only encoded ``health.state`` would alias
        them — one overwriting another's memory. Callers pass a scoped token
        (``account:<state>``, ``model:<state>``, ``tier-spent:<state>``) so each
        condition dedups against itself alone.
        """
        announced = self._last_quota_state.get(selector)
        if announced is not None and token in announced:
            return
        if announced is None:
            announced = set()
            self._last_quota_state[selector] = announced
        announced.add(token)
        await self._notice(text, kind, code=code, params=params, headline=headline)

    async def _announce_pinned_strand(self, selector: str, lead: str, pin: str) -> None:
        """Announce that a STRICT pinned route has no same-family fallback to move to.

        The explicit ``retry.pinnedFallback: same-family`` opt-in refuses
        cross-vendor fallbacks, so "no fallback" for a pinned route must say
        WHY: the generic "no configured model fallback" line reads as
        "configure one", while one may be configured and refused by policy.
        Deduped per condition on a token of its own so it cannot alias the
        quota notices on the same selector.
        """
        await self._announce_quota_change(
            selector,
            "pin:no-same-family",
            f"{lead}; pinned model {pin} will not cross vendors "
            "(retry.pinnedFallback=same-family) — add a same-family target to "
            "retry.fallbackChains, or set retry.pinnedFallback: cross-family",
        )

    def _clear_quota_latch(self, selector: str) -> None:
        """Drop every announced quota condition so a real recurrence re-announces.

        Called on the healthy edge: once quota recovers, the next slide back into
        ANY low/exhausted condition is a genuinely new transition the user should
        hear about, not a duplicate of a verdict we already announced before the
        recovery. Recovery resets all conditions on this selector together —
        dropping the whole entry — because a healthy reading clears the account
        as a whole, so every prior condition on it starts fresh.

        EXCEPT the per-credential partial sign-out tokens: a healthy reading of
        the LIVE account says nothing about the signed-out one, and clearing
        them here re-announced it every fallback episode. They clear only
        when that row's dead-grant verdict does (see
        :meth:`_announce_partial_sign_out`).
        """
        announced = self._last_quota_state.pop(selector, None)
        kept = {t for t in announced or () if t.startswith(PARTIAL_SIGN_OUT_TOKEN)}
        if kept:
            self._last_quota_state[selector] = kept

    def _resolve_primary_spec(self) -> ModelSpec | None:
        if self._primary_spec is not None and (
            self._primary_selector is None
            or f"{self._primary_spec.provider}/{self._primary_spec.model_id}"
            == self._primary_selector
        ):
            return self._primary_spec
        if self._primary_selector:
            from local_operator.providers.failover import parse_selector

            provider, model_id = parse_selector(self._primary_selector)
            if provider and model_id:
                return build_model_spec(provider, model_id)
        return self._primary_spec

    def _ensure_recovery_probe(self) -> None:
        """Start (or wake) the session's async transient-recovery probe loop."""
        from local_operator.providers.failover import RetrySettings

        if self._closed:
            return
        retry = RetrySettings.from_settings(self._settings)
        if (
            self._route_state.active is None
            or not self._route_state.probe_eligible
            or self._route_state.next_probe_at_ms <= 0
            or not retry.recovery_probe_enabled
        ):
            return
        if self._recovery_probe is None:
            from local_operator.providers.recovery_probe import RecoveryProbeController

            self._recovery_probe = RecoveryProbeController(
                route_state=self._route_state,
                auth_store=self._auth_store,
                get_settings=lambda: self._settings,
                get_primary_spec=self._resolve_primary_spec,
                client_for=self._client_for,
                session_id=self._session_id,
            )
        self._recovery_probe.ensure_started()

    async def _on_route_change(self, target: Any, reason: str) -> None:
        effort = f" ({target.effort} effort)" if target.effort else ""
        await self._notice(f"{reason} — falling back to {target.selector}{effort}")
        # On EVERY route change, not only when ``reason`` reads ``auth``: the
        # reason names the walk's highest-ranked error, and quota outranks auth,
        # so a dead primary followed by a hop answering 429 settles as "quota"
        # and would hide the one remedy. The announce checks the store's own
        # dead-grant verdict itself and dedupes on its latch token, so a live
        # primary stays silent and a multi-hop walk still speaks once.
        await self._announce_sign_in_required()
        # A PARTIAL sign-out is the remedy the all-dead notice above skips: a
        # signed-out sibling may hold exactly the quota this fallback replaces.
        await self._announce_partial_sign_out()
        self._ensure_recovery_probe()

    async def _announce_sign_in_required(self) -> None:
        """Tell the user ONCE, in their language, that the primary needs a sign-in.

        The fallback line above only says ``provider failure: auth``. When the
        primary's every stored login is a grant its IdP refused for good (a dead
        refresh token, or Google Cloud session control forcing a Vertex sign-in
        to expire), that is not a failure the user can wait out, and the turn
        silently serving from another model is exactly what made the expired
        Vertex sign-in look like a quota problem. So the exact next step is
        named here, from the store's persisted verdict (no refresh is sent).

        Deduped through the quota latch on its own ``auth:`` token, so a sticky
        fallback does not repeat it every message; the route returning to the
        primary (``_on_route_settle``) discards the token, so a real recurrence
        later in the same session announces again. Never fails the turn: a
        notice is advisory.
        """
        primary = self._primary_selector
        if not primary:
            return
        provider = primary.split("/", 1)[0]
        try:
            from local_operator.i18n.resolve import resolve_language
            from local_operator.providers.failover import (
                dead_grant_context,
                sign_in_required_text,
            )
            from local_operator.providers.oauth.callback_server import (
                REAUTH_REASON_MFA_ENROLLMENT_REQUIRED,
                REAUTH_REASON_MFA_REAUTH_REQUIRED,
            )

            dead, cause, org_name = await asyncio.to_thread(
                dead_grant_context, self._auth_store, provider
            )
            if not dead:
                return
            # The CONFIGURED language, not ``text.active_locale``: only the TUI
            # moves the process locale live, and this also runs in `serve` and
            # `lop exec` (see ``messages.render_resolved``).
            # ``display=True``: this is the copy a person reads, so the two
            # commands are kept whole in an RTL (Urdu) paragraph.
            text = sign_in_required_text(
                provider, cause, locale=resolve_language(), display=True, org_name=org_name
            )
            # For Radient org-MFA dead grants, also tag the NoticeEvent with the
            # non-deferred TUI key so TUI views render the TUI-specific 1-line
            # banner (always ``/login radient``, never ``lop login radient``),
            # while headless/CLI callers still receive ``text``.
            notice_code = ""
            notice_params: dict[str, Any] = {}
            notice_headline = ""
            if cause == REAUTH_REASON_MFA_ENROLLMENT_REQUIRED:
                from local_operator.providers.auth_cli import _sign_in_required_state

                notice_code = (
                    "tui.provider_state.mfa_enrollment_required"
                    if org_name
                    else "tui.provider_state.mfa_enrollment_required_generic"
                )
                if org_name:
                    notice_params = {"org_name": org_name}
                notice_headline = _sign_in_required_state(cause, locale=resolve_language())
            elif cause == REAUTH_REASON_MFA_REAUTH_REQUIRED:
                from local_operator.providers.auth_cli import _sign_in_required_state

                notice_code = (
                    "tui.provider_state.mfa_reauth_required"
                    if org_name
                    else "tui.provider_state.mfa_reauth_required_generic"
                )
                if org_name:
                    notice_params = {"org_name": org_name}
                notice_headline = _sign_in_required_state(cause, locale=resolve_language())
            await self._announce_quota_change(
                primary,
                SIGN_IN_REQUIRED_TOKEN,
                text,
                code=notice_code,
                params=notice_params,
                headline=notice_headline,
            )
        except Exception as exc:  # noqa: BLE001 - a notice must never fail the turn
            logger.debug("sign-in notice failed (%s)", type(exc).__name__)

    async def _announce_partial_sign_out(self) -> None:
        """Tell the operator ONCE per credential that one of several logins is signed out.

        :meth:`_announce_sign_in_required` speaks only when EVERY row is dead,
        so a dead second account beside a live (or exhausted) one was simply
        skipped -- the 2026-12-17 incident, where that account held most of
        the week's quota while sessions sat on a fallback. Latched per
        credential AND dead-grant verdict on ``auth-partial:<id>@<dead_at>``:
        a quota recovery does not clear it (:meth:`_clear_quota_latch`), a
        sign-in again replaces the verdict, so a later sign-out of the same row
        is a new token and announces again even when no call saw the row live.
        Tokens of rows no longer dead are dropped here. Top-level sessions
        only: a forked child shares the account and would repeat the same line
        once per child. The identity goes through the shared display mask
        (``d***@example.com``), never raw.
        """
        primary = self._primary_selector
        if not primary or self._parent_session_id is not None:
            return
        provider = primary.split("/", 1)[0]
        try:
            from local_operator.i18n.resolve import resolve_language
            from local_operator.network.credentials.offers import mask_label
            from local_operator.providers.auth_store import credential_identity
            from local_operator.providers.failover import (
                dead_grant_rows,
                partial_sign_out_text,
            )

            dead, total = await asyncio.to_thread(
                dead_grant_rows, self._auth_store, self._storage_provider(provider)
            )
            dead_tokens = {_partial_sign_out_token(row) for row in dead}
            announced = self._last_quota_state.get(primary)
            if announced is not None:
                for token in [
                    t
                    for t in announced
                    if t.startswith(PARTIAL_SIGN_OUT_TOKEN) and t not in dead_tokens
                ]:
                    announced.discard(token)
            if not dead or len(dead) >= total:
                # None dead, or ALL dead: the whole-provider sign-in notice
                # owns that case and names the same remedy.
                return
            for row in dead:
                identity = mask_label(credential_identity(row) or "") or f"#{row.id}"
                text = partial_sign_out_text(provider, total, identity, locale=resolve_language())
                await self._announce_quota_change(primary, _partial_sign_out_token(row), text)
        except Exception as exc:  # noqa: BLE001 - a notice must never fail the turn
            logger.debug("partial sign-out notice failed (%s)", type(exc).__name__)

    def _log_pin_kept(self, branch: str) -> None:
        """Name the preflight branch that left a fallback pinned.

        These returns were silent, so "why did it not come back" could not be
        answered from runtime.log. Only while a fallback is active: on the
        primary these branches are routine.
        """
        active = self._route_state.active
        if active is None:
            return
        logger.info("fallback %s kept for %s: %s", active.selector, self._primary_selector, branch)

    async def _on_route_settle(self, target: Any, reason: str) -> None:
        """Forward the effective-route edge (fallback pinned / primary back)."""
        mirror = getattr(self, "_parent_route_mirror", None)
        if callable(mirror):
            try:
                mirror()
            except Exception:  # noqa: BLE001
                logger.debug("child->parent route mirror failed on settle", exc_info=True)
        if target is None:
            # The recovery deserves the same narration the failure got: the
            # fallback edge printed "falling back to X", and without this line
            # the model display silently snapping back reads as a glitch, not
            # a recovery. Info, not warning — it is good news. One clause,
            # "back to" — the failure edge's "falling back to" and this pair
            # off the same preposition (design D1).
            await self._notice(f"back to {self._primary_selector}", "info")
            # Re-arm the sign-in notice. Its latch token is otherwise cleared
            # only by a healthy usage reading, and providers without a usage
            # fetcher (google-vertex) never produce one, so the NEXT expiry in
            # this same long-lived session (Workspace session control repeats
            # every 1-24 h) would fall back with no "sign in again" at all.
            # The primary serving again is the proof the sign-in was repaired.
            primary = self._primary_selector
            announced = self._last_quota_state.get(primary) if primary else None
            if announced is not None:
                announced.discard(SIGN_IN_REQUIRED_TOKEN)
        if self._route_handler is None:
            return
        result = self._route_handler(target, reason)
        if inspect.isawaitable(result):
            await result

    def _fallback_targets(self, model: ModelSpec) -> list[Any]:
        from local_operator.providers.failover import (
            RetrySettings,
            expand_fallback_targets,
            resolve_chain,
        )

        retry = RetrySettings.from_settings(self._settings)
        if not retry.enabled or not retry.model_fallback:
            return []
        selector = f"{model.provider}/{model.model_id}"
        chain = resolve_chain(selector, retry.fallback_chains)
        return expand_fallback_targets(selector, chain or [], primary_effort=model.reasoning_effort)

    async def _target_has_auth(self, target: Any) -> bool:
        from local_operator.providers.failover import parse_selector
        from local_operator.providers.registry import get_provider_definition

        provider, model_id = parse_selector(target.selector)
        definition = get_provider_definition(provider)
        if definition is not None and definition.allows_missing_api_key:
            return True
        # Pass read_only=True and model_id so model-scoped quota caps/blocks
        # (e.g. ``anthropic:7d:fable`` or ``model:fable``) are evaluated without
        # mutating session stickiness. Inspect the callable signature so narrow
        # test doubles declaring only ``(provider, session_id)`` keep working
        # without swallowing internal TypeErrors.
        get_key = self._auth_store.get_api_key
        kwargs: dict[str, Any] = {}
        try:
            params = inspect.signature(get_key).parameters
        except (TypeError, ValueError):
            kwargs["read_only"] = True
            if model_id:
                kwargs["model_id"] = model_id
        else:
            accepts_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
            kw_kinds = (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
            if accepts_var_kw or ("read_only" in params and params["read_only"].kind in kw_kinds):
                kwargs["read_only"] = True
            if model_id and (
                accepts_var_kw or ("model_id" in params and params["model_id"].kind in kw_kinds)
            ):
                kwargs["model_id"] = model_id
        try:
            return bool(await get_key(provider, self._session_id, **kwargs))
        except Exception:
            return False

    async def _provider_quota_availability(
        self,
        provider: str,
        model_id: str,
        *,
        reserve_percent: float,
        cache: dict[str, str],
        usage_memo: "dict[str, UsageReport | None] | None" = None,
    ) -> str:
        """Whether ``provider`` still has spendable quota for ``model_id``.

        ``usable`` means at least one account still has remaining > 0
        (healthy *or* reserve — reserve is still spendable). Healthy also
        includes explicitly payable balance-only credits: never require a
        percentage to keep such an account on the route. ``depleted``
        means every account that answered is at 0%. ``unknown`` is fail-open:
        no endpoint, no report, or a fetch error, so the caller must not
        skip the target on a missing signal.

        Cached per provider+model for one preflight walk so a chain that
        lists several models on the same host does not re-hit the usage
        endpoint, while still letting a Fable hop and an Opus hop on the
        same Anthropic pool disagree (their binding windows differ).

        ``usage_memo`` carries the walk's per-account reports, which is a
        LEVEL BELOW that verdict memo: two model-scoped verdicts on one pool
        may differ, but they read the same accounts, and this method
        enumerates every OAuth account of the provider. Without the report
        memo, a chain that lists the walk's own provider re-fetched usage for
        an account the primary probe had just read (measured: two GETs for
        one account in one boundary).
        """
        cache_key = f"{provider}/{model_id}"
        cached = cache.get(cache_key)
        if cached is not None:
            return cached

        from local_operator.providers.usage import (
            fetch_usage,
            usage_health,
            usage_supported,
        )
        from local_operator.providers.usage_cache import fingerprint_secret

        if not usage_supported(provider):
            cache[cache_key] = "unknown"
            return "unknown"

        # Enumerate configured rows before asking for refreshed accesses.
        # ``list_oauth_accesses`` deliberately omits a row whose refresh fails;
        # without this comparison, one omitted/unknown account plus one depleted
        # account looked like proof the WHOLE provider was depleted (review F1).
        # A row whose grant is permanently dead is now RETURNED instead of
        # omitted (so ``/usage`` can name the remedy), carrying no bearer. It
        # is filtered back out below: for this quota question a dead grant is
        # an account that cannot answer, exactly as when it was omitted.
        rows = self._auth_store.list_credentials(provider)
        oauth_rows = [row for row in rows if row.credential_type == "oauth"]
        api_key_rows = [row for row in rows if row.credential_type == "api_key"]

        saw_depleted = False
        saw_unknown = False
        try:
            accesses = await self._auth_store.list_oauth_accesses(provider)
        except Exception:
            accesses = []
            saw_unknown = bool(oauth_rows)
        accesses = [access for access in accesses if not access.credential_invalid]
        # Dropping them here restores the pre-existing arithmetic exactly: the
        # id-set comparison below then reports the same mismatch omission used
        # to produce, so a dead grant still reads as one account that could not
        # answer rather than as proof the provider is empty.
        if {access.credential_id for access in accesses} != {row.id for row in oauth_rows}:
            saw_unknown = True

        for access in accesses:
            try:
                report = await self._cached_account_usage(
                    provider,
                    access.email or access.account_id or f"cred:{access.credential_id}",
                    lambda a=access: fetch_usage(
                        self._http,
                        provider,
                        access_token=a.access_token,
                        account_id=a.account_id,
                        oauth_creds=a.raw,
                    ),
                    usage_memo,
                    credential_id=access.credential_id,
                )
            except Exception:
                saw_unknown = True
                continue
            if report is None:
                saw_unknown = True
                continue
            health = usage_health(report, model_id, reserve_percent=reserve_percent)
            if health.state == "unknown":
                saw_unknown = True
                continue
            if health.state != "depleted":
                cache[cache_key] = "usable"
                return "usable"
            saw_depleted = True

        # Probe the credential the wire cascade would ACTUALLY select now.
        # Usage enumeration includes blocked OAuth rows for visibility, while
        # routing correctly falls through to a healthy API key (review F4).
        # ``read_only`` keeps this quota question from moving stickiness.
        try:
            selected = await self._auth_store.get_oauth_access(
                provider, self._session_id, read_only=True
            )
        except Exception:
            selected = None
            saw_unknown = True
        if selected is not None and selected.kind == "api_key":
            try:
                report = await self._cached_account_usage(
                    provider,
                    fingerprint_secret(selected.access_token),
                    lambda: fetch_usage(self._http, provider, api_key=selected.access_token),
                    usage_memo,
                )
            except Exception:
                report = None
            if report is None:
                saw_unknown = True
            else:
                health = usage_health(report, model_id, reserve_percent=reserve_percent)
                if health.state == "depleted":
                    saw_depleted = True
                elif health.state == "unknown":
                    saw_unknown = True
                else:
                    cache[cache_key] = "usable"
                    return "usable"
            if any(row.id != selected.credential_id for row in api_key_rows):
                # The read-only cascade exposes the winning key, not every
                # lower-priority sibling's secret. A depleted selected key is
                # therefore not proof the provider is empty when another
                # enabled key row exists; fail open and let the stream's
                # credential rotation walk that pool (review F5).
                saw_unknown = True
        elif api_key_rows:
            # An unblocked OAuth row shadows lower API-key rows. The stream
            # reaches them after a provider-side quota error, but preflight
            # cannot safely resolve a lower tier without changing routing.
            # Unknown is fail-open: the key may still hold spendable balance.
            saw_unknown = True

        availability = "depleted" if saw_depleted and not saw_unknown else "unknown"
        cache[cache_key] = availability
        return availability

    async def _first_available_fallback(
        self,
        model: ModelSpec,
        *,
        different_provider: bool = False,
        reserve_percent: float = 10.0,
        quota_cache: dict[str, str] | None = None,
        usage_memo: "dict[str, UsageReport | None] | None" = None,
    ) -> Any | None:
        """The first configured fallback with working auth, bench- and quota-aware.

        "First configured" alone is what replayed the waterfall on every
        message boundary: with the chain's head providers down, each quota
        preflight re-selected the first entry, re-pinned it, and the stream
        walk then re-paid one failure notice and one serial timeout per dead
        target before landing back on the one provider that had actually been
        serving. Targets the stream driver recently benched (see
        ``FailoverRouteState.mark_target_failed``) are therefore passed over
        here, so a session that has settled on a working fallback stays on it.

        A target whose provider is *quota-depleted* is skipped the same way:
        pinning a maxed Kimi/Qwen hop just to watch it fail (or, worse, to
        treat its last 10% as another reason to hop) is how the cascade
        burned past a provider that still had spendable quota. Reserve is
        still usable — only a 0% remaining verdict skips. Unknown/unreachable
        usage fails open, matching preflight's own contract.

        The bench (and the depleted skip) is a preference, not a verdict:
        when EVERY authed candidate is benched or depleted, the first of
        them is returned anyway — returning ``None`` would report "no
        configured fallback" to a user who has several, and the stream
        walk's own retry machinery is the right place to discover which
        bench has expired.

        ``quota_cache`` is the memo of provider+model availability verdicts.
        It belongs to the CALLER's boundary walk, not to one invocation: a
        preflight that rotates through several accounts calls this once per
        rotation step, and a per-call cache re-probed every fallback
        provider's usage endpoint on each of them — a three-account
        Anthropic pool re-asked Kimi three times for one message boundary
        (review F7). The verdicts cannot disagree within a walk anyway: they
        are derived from usage reports fetched over a few hundred
        milliseconds, and ``_provider_quota_availability`` enumerates blocked
        rows too, so the recovery walk lifting a block mid-boundary does not
        change what a re-probe would answer. ``None`` keeps the standalone
        contract for a caller with no walk of its own.
        """
        from local_operator.providers.failover import (
            PINNED_FALLBACK_CROSS_FAMILY,
            RetrySettings,
            order_pinned_targets,
            parse_selector,
        )

        first_benched: Any | None = None
        first_depleted: Any | None = None
        if quota_cache is None:
            quota_cache = {}
        candidates = self._fallback_targets(model)
        pin = self._route_state.launch_pin
        if pin is not None:
            # A PINNED route orders (and, under the strict opt-in, FILTERS)
            # this boundary's candidates exactly as the stream walk does —
            # one predicate, two entry points, so a target activated here is
            # the one the walk would have walked to: same-family first,
            # cross-vendor last under the default. The ``different_provider``
            # preference is ADVISORY beneath the policy: descending to a
            # same-provider sibling model is the point of the pin, so the
            # preference yields rather than forcing the hop across vendors.
            retry = RetrySettings.from_settings(self._settings)
            candidates = order_pinned_targets(
                pin, candidates, strict=retry.pinned_fallback != PINNED_FALLBACK_CROSS_FAMILY
            )
        for target in candidates:
            provider, target_model = parse_selector(target.selector)
            if different_provider and pin is None and provider == model.provider:
                continue
            if not await self._target_has_auth(target):
                continue
            if not self._route_state.target_retry_due(target):
                if first_benched is None:
                    first_benched = target
                continue
            availability = await self._provider_quota_availability(
                provider,
                target_model,
                reserve_percent=reserve_percent,
                cache=quota_cache,
                usage_memo=usage_memo,
            )
            if availability == "depleted":
                if first_depleted is None:
                    first_depleted = target
                continue
            return target
        return first_benched or first_depleted

    @staticmethod
    def _storage_provider(provider: str) -> str:
        from local_operator.providers.registry import credential_provider_id

        return credential_provider_id(provider)

    def _usage_cache_store(self) -> "UsageCacheStore | None":
        """The shared usage cache, built lazily. A cache that cannot open is a
        permanent miss (live fetch), never an error — same contract as the warmer's."""
        if self._usage_cache is None:
            try:
                from local_operator.providers.usage_cache import UsageCacheStore

                self._usage_cache = UsageCacheStore()
            except Exception:  # noqa: BLE001 — no cache = live fetch, never fatal
                return None
        return self._usage_cache

    async def _cached_account_usage(
        self,
        provider: str,
        account_identity: str,
        fetch: "Callable[[], Awaitable[UsageReport | None]]",
        usage_memo: "dict[str, UsageReport | None] | None" = None,
        *,
        credential_id: int | None = None,
    ) -> "UsageReport | None":
        """Route one preflight usage probe through the shared cross-process cache.

        Collapses a concurrent peer's duplicate fetch of the SAME account (the 429
        storm this fixes) while keeping every boundary free to re-probe live —
        ``leased_account_usage`` never serves a fresh row on the fast path. Fails open
        to a live fetch when the cache is unavailable, so routing can never be made
        WORSE than the pre-cache behaviour. See docs/specs/preflight-usage-cache.md.

        ``usage_memo`` is the boundary walk's per-ACCOUNT report memo, and it is the
        layer that stops one boundary asking the same account's usage endpoint twice.
        It is needed IN ADDITION to the two memos the walk already carries, because
        neither covers this:

        * ``attempted_ids`` dedupes credential rows the walk has JUDGED, but the
          rows enumerated by ``_provider_quota_availability`` (a fallback-chain
          question) are not judgements and are deliberately not recorded there.
        * ``quota_cache`` dedupes provider+model VERDICTS, and cannot be widened:
          a Fable hop and an Opus hop on one Anthropic pool legitimately disagree
          because their binding windows differ.

        The underlying per-account REPORT is identical for both, though — it is one
        GET against one account — so memoizing the report is sound where sharing the
        verdict is not. Measured: a reserve-state account on a chain that lists its
        own provider was fetched twice per boundary (once by the primary probe, once
        by ``_provider_quota_availability`` via ``_first_available_fallback``).

        The cross-process cache cannot collapse this. ``leased_account_usage``
        deliberately never serves a fresh row on its fast path so a routing probe can
        notice recovery on its own next boundary; that contract is right ACROSS
        boundaries and is exactly what leaves the duplication WITHIN one.

        A ``None`` result is memoized like any other: every caller treats it as
        fail-open (unknown usage, keep the existing verdict), so replaying it inside
        one boundary reaches the same conservative outcome the re-probe would — while
        a re-probe of an endpoint that failed milliseconds ago is precisely the burst
        that earns a 429. Freshness is unaffected: the memo lives only for this
        boundary walk and is discarded with it.

        ``credential_id`` names the OAuth row being probed. When given, the cached
        report is tagged with ``account_identity`` (the same email / account id /
        ``cred:<id>`` label the panel enumerates accounts by) and the row's
        ``credential_ref``, so the desktop panel can place this reading on that
        account's card. The API-key route passes none: its identity is a secret
        digest, not a label any card shows.
        """
        from local_operator.providers.usage_cache import (
            account_preflight_key,
            credential_ref_for_row,
            leased_account_usage,
        )

        storage = self._storage_provider(provider)
        store = self._usage_cache_store()
        key = account_preflight_key(storage, account_identity)
        # Keyed by the same string the shared cache keys on, so the memo can never
        # conflate two accounts that the cache would keep apart (storage aliasing
        # included: ``openai-device`` and ``openai`` are one pool).
        if usage_memo is not None and key in usage_memo:
            return usage_memo[key]
        identity: str | None = None
        credential_ref: str | None = None
        if credential_id:
            identity = account_identity
            try:
                row = self._auth_store.get_credential(credential_id)
            except Exception:  # noqa: BLE001 -- a tag is a label; the probe still runs
                row = None
            if row is not None:
                credential_ref = credential_ref_for_row(row)
        report = await leased_account_usage(
            store, key, storage, fetch, identity=identity, credential_ref=credential_ref
        )
        if usage_memo is not None:
            usage_memo[key] = report
        return report

    async def _primary_has_auth(self, model: ModelSpec) -> bool:
        from local_operator.providers.failover import FallbackTarget

        return await self._target_has_auth(
            FallbackTarget(f"{model.provider}/{model.model_id}", model.reasoning_effort)
        )

    @staticmethod
    def _write_quota_block(
        auth_store: Any,
        credential_id: int,
        storage: str,
        health: Any,
        block_ms: int,
    ) -> None:
        """Record a quota verdict against a credential, scoped to what it binds.

        A verdict whose ONLY binding windows are model-family caps (Anthropic's
        ``7 day (Fable)`` at 100% beside a healthy shared 5-hour window) stops
        ONE family on the account, not the account: the block is written under
        ``model:<family>`` so requests for other families still resolve to the
        row and spend the shared headroom. The moment a shared window binds
        (``health.scope == "account"``) the account is out for every model and
        the block is account-wide, as before. Writing family verdicts
        account-wide is the defect that made an opus request report "all
        credentials unusable" on a pool whose only spent window was Fable's.
        """
        if health.scope == "model" and health.binding_families:
            for fam in health.binding_families:
                auth_store.block_credential(
                    credential_id,
                    storage,
                    block_scope=f"model:{fam}",
                    block_ms=block_ms,
                )
        else:
            auth_store.block_credential(credential_id, storage, block_ms=block_ms)

    async def resolve_context_model(self, model: ModelSpec) -> ModelSpec:
        """Budget against the same selected credential as dispatch, before compaction."""
        if model.provider not in ("openai", "meta-muse"):
            return model
        import asyncio

        from local_operator.providers.failover import (
            AuthRetryKeyState,
            _resolve_access_for_provider,
        )

        access = await _resolve_access_for_provider(
            self._auth_store,
            model.provider,
            self._session_id,
            AuthRetryKeyState(),
            None,
            read_only=True,
            model_id=model.model_id,
            scoped_blocks=True,
        )
        return await asyncio.to_thread(
            context_spec_for_access,
            model,
            access,
            self._settings,
            base=getattr(self._auth_store, "_config_dir", None),
        )

    RECOVERY_HYSTERESIS_PERCENT: float = 5.0
    PREFLIGHT_QUOTA_COOLDOWN_MS: int = 60_000
    BACKGROUND_USAGE_REFRESH_MIN_GAP_S: float = 15.0

    async def _has_primary_api_key_fallback(self, model: ModelSpec) -> bool:
        """True when primary provider still has a healthy non-OAuth (API-key) tier."""
        try:
            alt = await self._auth_store.get_oauth_access(
                model.provider,
                self._session_id,
                read_only=True,
                model_id=model.model_id,
            )
        except Exception:  # noqa: BLE001
            return False
        return alt is not None and alt.kind != "oauth"

    def _schedule_background_usage_refresh(self, model: ModelSpec) -> None:
        """Refresh usage off the hot turn path when already sticky on a fallback."""
        if self._closed:
            return
        existing = getattr(self, "_bg_usage_refresh_task", None)
        if existing is not None and not existing.done():
            return
        now = time.monotonic()
        if (
            now - getattr(self, "_bg_usage_refresh_started_at", 0.0)
            < self.BACKGROUND_USAGE_REFRESH_MIN_GAP_S
        ):
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._bg_usage_refresh_started_at = now

        async def _refresh() -> None:
            try:
                if self._closed:
                    return
                await self.preflight_usage(
                    model,
                    consume_boundary=False,
                    non_blocking_sticky=False,
                    bypass_boundary=True,
                )
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                logger.debug("background usage refresh failed", exc_info=True)
            finally:
                if self._bg_usage_refresh_task is asyncio.current_task():
                    self._bg_usage_refresh_task = None

        self._bg_usage_refresh_task = loop.create_task(_refresh())

    async def preflight_usage(
        self,
        model: ModelSpec,
        *,
        consume_boundary: bool = True,
        non_blocking_sticky: bool = True,
        bypass_boundary: bool = False,
    ) -> None:
        """Check reliable OAuth quota once per user-message boundary.

        Unknown/unreachable usage fails open. A low account is suppressed only
        when a sibling or configured fallback is ready, so preflight can never
        turn usable reserve capacity into a dead end.
        """
        from local_operator.providers.failover import (
            PINNED_FALLBACK_SAME_FAMILY,
            RetrySettings,
        )

        selector = f"{model.provider}/{model.model_id}"

        if selector != self._primary_selector:
            self._primary_selector = selector
            self._primary_spec = model
            self._route_state.clear()
            probe, self._recovery_probe = self._recovery_probe, None
            if probe is not None:
                probe.cancel()
            self._usage_checked_at = 0.0
        else:
            self._primary_spec = model
            self._ensure_recovery_probe()
        # EITHER gate opens the check: the user-message boundary (the ordinary
        # once-per-message case) or a mid-message model switch, which brings a
        # provider this turn has never checked. The switch needs its own token
        # because the boundary one was already spent by the turn's first call —
        # without it the new provider went unchecked for the rest of the turn
        # (review F7).
        #
        # The switch token is honoured only for the selector it was armed for,
        # and is consumed only by that same selector, so a request still
        # carrying the pre-switch spec can neither open the gate nor spend the
        # check the new model is owed (review F10).
        recheck_due = self._quota_recheck_for == selector
        # A hub-requested re-probe (``request_reprobe``) opens the gate like a
        # message boundary for the QUOTA half only, and resets the memo so the
        # probe is not answered by the reading that placed the pin.
        reprobe = self._reprobe_pending and not bypass_boundary
        if reprobe:
            self._reprobe_pending = False
            self._usage_checked_at = 0.0
        if (
            not bypass_boundary
            and not self._message_boundary_pending
            and not recheck_due
            and not reprobe
        ):
            return
        # The boundary token also gates effort CLASSIFICATION in ``__call__``;
        # a switch-time probe (``consume_boundary=False``) must not spend it,
        # or a mid-turn ``/model`` would silently skip the next request's
        # effort grading.
        if consume_boundary:
            self._message_boundary_pending = False
        if recheck_due and not bypass_boundary:
            self._quota_recheck_for = None
        if self._route_state.active is not None:
            # A boundary re-check counts as the interval's probe, so a chatty
            # session is not re-probed twice (boundary + mid-turn) per window.
            self._last_reprobe_ms = int(time.time() * 1000)

        retry = RetrySettings.from_settings(self._settings)
        # Bypassing the TTL memo and ``primary_retry_at_ms`` cooldown on a
        # quota pin assumes a live usage endpoint can answer definitively and
        # cheaply. When ``usageAwareFallback`` is disabled no usage probe runs,
        # so quota pins must honor both guards just like transport pins.
        live_quota_reprobe = retry.usage_aware_fallback and self._route_state.quota_pinned

        if (
            non_blocking_sticky
            and self._in_stream_call_preflight
            and live_quota_reprobe
            and not reprobe
            and self._route_state.active is not None
            and not self._route_state.primary_probe_pending
            and not self._route_state.primary_retry_due()
        ):
            # GAP-F3: Already sticky on a healthy fallback within its cooldown.
            # Serve this turn immediately without blocking voice/text TTFT on
            # synchronous fetch_usage HTTP; refresh in the background so the
            # NEXT turn probes primary once it recovers past hysteresis.
            self._schedule_background_usage_refresh(model)
            return

        now = time.monotonic()
        if (
            selector == self._usage_checked_selector
            and now - self._usage_checked_at < self.USAGE_CHECK_TTL_S
            and not live_quota_reprobe
        ):
            # The memo dedupes the several requests ONE message makes; a
            # quota-pinned route with live usage probing is re-probed at every
            # boundary regardless, or a session could sit on a fallback for a
            # whole memo window past the primary's recovery.
            return
        self._usage_checked_selector = selector
        self._usage_checked_at = now

        # Credential blocks are scoped to the model family that spent them,
        # so a spent family cap never takes the account out of rotation for
        # models of another family; the reads below are model-scoped.
        if (
            self._route_state.active is not None
            and not self._route_state.primary_retry_due()
            and not live_quota_reprobe
        ):
            # Under ``usageAwareFallback: true``, a quota pin is re-probed at
            # every boundary: the usage endpoint answers definitively and
            # cheaply, and its cooldown can be hours long (a 24h advertised
            # reset), which would otherwise glue the session to a fallback past
            # the primary's window reopening. Transport pins — and quota pins
            # when usage-aware fallback is off — keep the cooldown because
            # recovery is not observable without retrying the primary.
            self._log_pin_kept("primary retry cooldown not yet due")
            return
        if not retry.usage_aware_fallback:
            if self._route_state.active is not None:
                if await self._primary_has_auth(model):
                    # Arm a one-shot probe rather than settling ahead of wire
                    # proof: having an unblocked credential does not guarantee
                    # the primary can serve, and clearing early persists fake
                    # recovery switches on clock skew, stale cache, 429, or 5xx.
                    # Preserve an already-pending probe reason (e.g. background
                    # recovery probe) rather than overwriting it on mid-turn or
                    # message-boundary entry.
                    if not self._route_state.primary_probe_pending:
                        self._route_state.schedule_primary_probe("primary model recovered")
                else:
                    self._route_state.cancel_primary_probe()
            return

        attempted_ids: set[int] = set()
        # One memo for the WHOLE boundary walk. Rotating through this
        # provider's accounts re-enters the loop, and each pass may consult
        # the fallback chain; scoping the memo per call re-probed every
        # fallback provider's usage endpoint once per rotation step (review
        # F7). See ``_first_available_fallback`` for why a verdict is stable
        # across one walk.
        quota_cache: dict[str, str] = {}
        # The per-ACCOUNT report memo for this same walk, one level below the
        # verdict memo above. Two model-scoped verdicts on one pool may
        # legitimately disagree, but they read the SAME accounts, and the
        # rotation/fallback steps each enumerate them again — so the reports
        # are what duplicates. See ``_cached_account_usage`` for why neither
        # ``attempted_ids`` nor ``quota_cache`` can cover this, and why the
        # cross-process cache deliberately does not either. Scoped to the
        # walk and discarded with it, so the next boundary still re-probes
        # live and can notice recovery.
        usage_memo: dict[str, UsageReport | None] = {}
        # The credential this session is ALREADY transacting on, read before
        # the walk resolves anything: every resolve below re-pins the session
        # to whatever row it lands on, so after the first iteration the store's
        # sticky no longer says where the conversation's prompt cache lives.
        # A reserve verdict against THIS row keeps the session on it (see
        # ``_apply_account_health``); against any other row it is a fresh pick
        # the walk may still move. ``None`` on a session's very first boundary
        # — nothing is warm anywhere, so every row is a fresh pick.
        #
        # A LOCAL, threaded through ``_apply_account_health`` like the memos
        # above, never an attribute: this stream fn is shared by a parent and
        # its child sessions (``harness/subagent.py`` hands the child the
        # parent's stream fn), and a mid-turn ``/model`` probe can re-enter
        # here while a walk is suspended at an ``await``. A second entrant
        # would re-read the store sticky — by then the first walk's fresh pick,
        # since every resolve re-pins — and an attribute would hand that pick
        # back to the first walk as "warm", settling it on a reserve account it
        # meant to move off.
        boundary_sticky_id = self._auth_store.session_credential_id(
            model.provider, self._session_id
        )
        while True:
            try:
                access = await self._auth_store.get_oauth_access(
                    model.provider, self._session_id, model_id=model.model_id
                )
            except Exception as exc:  # noqa: BLE001 - preflight fails open
                self._log_pin_kept(f"credential lookup failed ({type(exc).__name__})")
                return
            if access is None:
                storage = self._storage_provider(model.provider)
                rows = self._auth_store.list_credentials(storage)
                # A signed-out (dead-grant) row can never serve and is not
                # "blocked", so letting it into the all-blocked test below made
                # one logged-out sibling veto the recovery of every live row: the
                # pin then stayed with no probe and no notice. Judge recovery
                # over the LIVE rows, and tell the operator about the dead one.
                is_dead = getattr(self._auth_store, "grant_is_dead", None)
                try:
                    dead_ids = (
                        {row.id for row in rows if is_dead(row.id)} if callable(is_dead) else set()
                    )
                except Exception:  # noqa: BLE001 - like ``dead_grant_rows``: none dead
                    dead_ids = set()
                if dead_ids:
                    await self._announce_partial_sign_out()
                rows = [row for row in rows if row.id not in dead_ids]
                if rows and all(
                    self._auth_store.is_blocked_for_model(row.id, storage, model.model_id)
                    for row in rows
                ):
                    # Every account is under a block, but "blocked" is only a
                    # verdict from an earlier probe — quota resets while the
                    # backoff is still on the clock, and a tier-scoped cap can
                    # block an account that still serves other models. Fail over
                    # to another provider only after re-checking the blocks
                    # themselves: exhaust every login first.
                    recovered = await self._recover_blocked_accounts(
                        model, storage, rows, retry, attempted_ids, usage_memo
                    )
                    if recovered is not None:
                        health, shared_remaining, tier_binding, access = recovered
                        if health.state != "healthy" and await self._apply_account_health(
                            model,
                            access,
                            storage,
                            health,
                            shared_remaining,
                            tier_binding,
                            retry,
                            attempted_ids,
                            quota_cache,
                            usage_memo,
                            boundary_sticky_id,
                        ):
                            continue
                        return
                    fallback = await self._first_available_fallback(
                        model,
                        different_provider=True,
                        reserve_percent=retry.usage_reserve_percent,
                        quota_cache=quota_cache,
                        usage_memo=usage_memo,
                    )
                    if fallback is not None:
                        self._route_state.cancel_primary_probe()
                        await self._route_state.activate(
                            fallback,
                            f"{model.provider} credentials temporarily unavailable",
                            cooldown_ms=self.PREFLIGHT_QUOTA_COOLDOWN_MS,
                            quota=True,
                        )
                    else:
                        self._route_state.cancel_primary_probe()
                        if (
                            self._route_state.launch_pin is not None
                            and retry.pinned_fallback == PINNED_FALLBACK_SAME_FAMILY
                        ):
                            # Pinned + the explicit same-family opt-in: a route
                            # with no same-family target ANNOUNCES and stays put;
                            # entering a cross-vendor target is exactly what this
                            # policy exists to prevent.
                            await self._announce_pinned_strand(
                                selector,
                                f"{model.provider} credentials temporarily unavailable",
                                self._route_state.launch_pin,
                            )
                else:
                    self._route_state.cancel_primary_probe()
                    self._log_pin_kept(
                        "no live credential"
                        if not rows
                        else "no credential resolved while some row is unblocked"
                    )
                return

            def _maybe_probe_on_indeterminate() -> bool:
                # HIGH-2: Never strand a session on fallback forever when the
                # primary uses an API key, has no usage endpoint, or returns an
                # indeterminate report — once primary cooldown is due, arm one
                # wire probe matching ``usageAwareFallback: false``.
                if self._route_state.active is not None and self._route_state.primary_retry_due():
                    if not self._route_state.primary_probe_pending:
                        self._route_state.schedule_primary_probe("primary model recovered")
                    return True
                return False

            if access.credential_id in attempted_ids:
                return
            if access.kind != "oauth":
                _maybe_probe_on_indeterminate()
                return
            attempted_ids.add(access.credential_id)

            from local_operator.providers.usage import (
                fetch_usage,
                shared_tier_saturation,
                usage_health,
            )

            report = await self._cached_account_usage(
                model.provider,
                access.email or access.account_id or f"cred:{access.credential_id}",
                lambda a=access: fetch_usage(
                    self._http,
                    model.provider,
                    access_token=a.access_token,
                    account_id=a.account_id,
                ),
                usage_memo,
                credential_id=access.credential_id,
            )
            if report is None:
                if not _maybe_probe_on_indeterminate():
                    self._log_pin_kept("usage report unavailable")
                return
            health = usage_health(
                report,
                model.model_id,
                reserve_percent=retry.usage_reserve_percent,
            )
            if health.state == "healthy":
                from local_operator.providers.failover import parse_selector

                # MEDIUM-4: When already settled on a same-provider reserve hop,
                # require remaining quota to clear reserve + hysteresis before
                # flipping back to primary so boundary noise doesn't ping-pong
                # prompt cache.
                if (
                    self._route_state.active is not None
                    and health.remaining_fraction is not None
                    and parse_selector(self._route_state.active.selector)[0] == model.provider
                ):
                    hysteresis_floor = min(
                        1.0,
                        (
                            min(100.0, max(0.0, float(retry.usage_reserve_percent)))
                            + self.RECOVERY_HYSTERESIS_PERCENT
                        )
                        / 100.0,
                    )
                    if health.remaining_fraction < hysteresis_floor:
                        return
                # Arm a one-shot probe rather than settling ahead of wire proof;
                # ``stream_with_failover`` calls ``clear_settled`` once the
                # primary completes a non-error stream. Also drop the
                # quota-notice latch: recovery means the next slide back to
                # low/exhausted is a real new transition to announce, not a
                # duplicate of what we said before recovery.
                self._clear_quota_latch(selector)
                # Preserve an already-pending probe reason (e.g. background
                # recovery probe) rather than overwriting it on message-boundary
                # usage re-evaluation.
                if not self._route_state.primary_probe_pending:
                    self._route_state.schedule_primary_probe("primary model recovered")
                return
            if health.state == "unknown":
                # Fail-open, indeterminate: NOT a transition. Leave the latch as
                # it stands so an unreadable probe between two low readings does
                # not reset the dedup and let the next low reading re-announce.
                if not _maybe_probe_on_indeterminate():
                    self._log_pin_kept("usage health unknown")
                return

            shared_remaining, tier_binding = shared_tier_saturation(
                report,
                reserve_percent=retry.usage_reserve_percent,
            )
            remaining = (
                ""
                if health.remaining_fraction is None
                else f" ({health.remaining_fraction * 100:.0f}% remaining)"
            )
            condition = "quota exhausted" if health.state == "depleted" else "quota low"
            storage = self._storage_provider(model.provider)
            if health.scope != "account":
                # A model-tier cap (Anthropic's ``7 day (Fable)`` against
                # ``claude-fable-5``) is still per ACCOUNT. Jumping to the
                # next provider here is what skipped three Anthropic logins
                # that still had Fable headroom — the reported cascade that
                # hopped Anthropic → Kimi (10% remaining) → Qwen (maxed) →
                # Grok while Fable quota sat idle. Rotate siblings first;
                # only the last account on this provider may leave it.
                row = self._auth_store.get_credential(access.credential_id)
                siblings = [
                    candidate
                    for candidate in self._auth_store.list_credentials(storage)
                    if candidate.id != access.credential_id
                    and candidate.id not in attempted_ids
                    and (row is None or candidate.credential_type == row.credential_type)
                    and not self._auth_store.is_blocked_for_model(
                        candidate.id, storage, model.model_id
                    )
                ]
                if not siblings and health.state == "depleted":
                    # No UNBLOCKED sibling can take this model, but blocked
                    # rows are earlier verdicts, not facts: a block written
                    # when the account was low (or by an older build that
                    # blocked reserve accounts for days) can be hiding the
                    # ONLY spendable quota for this model. The reported
                    # incident was exactly that — two accounts blocked at
                    # 8%/4% Fable while the one live account read 0% and the
                    # session hopped providers. Probe the blocked rows before
                    # leaving the provider; ``None`` means every account was
                    # re-checked and genuinely cannot serve, which is the
                    # only honest moment to fall back.
                    blocked_rows = [
                        candidate
                        for candidate in self._auth_store.list_credentials(storage)
                        if candidate.id != access.credential_id
                        and candidate.id not in attempted_ids
                        and (row is None or candidate.credential_type == row.credential_type)
                        and self._auth_store.is_blocked_for_model(
                            candidate.id, storage, model.model_id
                        )
                    ]
                    recovered = await self._recover_blocked_accounts(
                        model, storage, blocked_rows, retry, attempted_ids, usage_memo
                    )
                    if recovered is not None:
                        rec_health = recovered[0]
                        if rec_health.state in ("healthy", "reserve"):
                            # A blocked account holds spendable quota for
                            # this model and the walk pinned the session to
                            # it. Settle here: re-walking would let the
                            # sibling-rotation step demote the recovered
                            # account in favour of the depleted one it just
                            # replaced.
                            if rec_health.state == "reserve":
                                await self._notice(
                                    f"{model.provider} blocked account recovered "
                                    f"({rec_health.remaining_fraction * 100:.0f}% remaining) "
                                    f"for {model.model_id} — resuming {model.provider}",
                                    "info",
                                )
                                self._route_state.schedule_primary_probe(
                                    "recovered account has quota"
                                )
                            return
                        # Recovered but depleted for this model: the shared
                        # policy re-blocks and activates the fallback, naming
                        # the quota in its notice. Its True return means a
                        # sibling took over (with several blocked rows the
                        # walk unblocks them one at a time), and discarding
                        # that signal ended preflight with a depleted row
                        # unblocked and no fallback pinned (review F2) — so
                        # re-enter the walk exactly like the other callers.
                        if await self._apply_account_health(
                            model,
                            recovered[3],
                            storage,
                            rec_health,
                            recovered[1],
                            recovered[2],
                            retry,
                            attempted_ids,
                            quota_cache,
                            usage_memo,
                            boundary_sticky_id,
                        ):
                            continue
                        return
                if siblings:
                    # Only reserve or depleted reach here: healthy and unknown
                    # returned above.
                    if health.state == "depleted":
                        self._write_quota_block(
                            self._auth_store,
                            access.credential_id,
                            storage,
                            health,
                            max(60_000, health.reset_after_ms or self.DEFAULT_USAGE_BLOCK_MS),
                        )
                        # Rotating to another same-provider account is an
                        # internal implementation detail — the user's request
                        # is still being served on this provider, just on a
                        # different login. It used to emit a notice per
                        # rotation, which spammed the transcript on every
                        # boundary. Rotate silently.
                        continue
                    if access.credential_id != boundary_sticky_id:
                        # Reserve on a FRESH pick: steer new picks elsewhere.
                        # Same rule and reasoning as the account-scope path in
                        # ``_apply_account_health``.
                        self._demote_fresh_pick(model, access.credential_id)
                        continue
                    # Reserve on the account this session is already
                    # transacting on: stay. Moving would rewrite the
                    # conversation's prompt cache on a sibling that has never
                    # seen it; the reserve verdict is a preference for new
                    # picks. See ``_apply_account_health`` for the numbers.
                    await self._announce_quota_change(
                        selector,
                        f"model:{health.state}",
                        f"{model.provider} {condition}{remaining} for {model.model_id} "
                        "— staying on this account to keep the prompt cache warm",
                        "info",
                    )
                    self._route_state.schedule_primary_probe("primary model still has quota")
                    return
                if health.state == "reserve":
                    # Last account, still holding this model's quota. Same
                    # rule as the account-scope path: reserve is not a
                    # licence to leave the provider. Deduped per condition:
                    # "quota low, continuing" is worth one line on the
                    # transition, not one per message for as long as the account
                    # stays low. ``model:`` scope token — this is the model-tier
                    # branch, and its token must stay distinct from the
                    # account-scope branch's ``account:`` token so the two
                    # conditions cannot alias on this shared selector.
                    await self._announce_quota_change(
                        selector,
                        f"model:{health.state}",
                        f"{model.provider} {condition}{remaining} for {model.model_id} "
                        f"— continuing until {model.provider} quota is exhausted",
                        "info",
                    )
                    if (
                        self._route_state.active is None
                        or health.remaining_fraction is None
                        or health.remaining_fraction >= self.RECOVERY_HYSTERESIS_PERCENT / 100.0
                    ):
                        self._route_state.schedule_primary_probe("primary model still has quota")
                    return
                # The last account's family depletion is still a definite
                # verdict even when no fallback exists. Persist only its binding
                # families; an account-wide block would hide payable shared
                # credits from otherwise runnable models on this same login.
                self._write_quota_block(
                    self._auth_store,
                    access.credential_id,
                    storage,
                    health,
                    max(60_000, health.reset_after_ms or self.DEFAULT_USAGE_BLOCK_MS),
                )
                # HIGH-4: Check whether the primary provider still has a healthy
                # lower-tier API key before jumping to an outer fallback provider.
                if await self._has_primary_api_key_fallback(model):
                    if self._route_state.active is not None:
                        self._route_state.schedule_primary_probe(
                            "primary provider api key available"
                        )
                    return
                fallback = await self._first_available_fallback(
                    model,
                    reserve_percent=retry.usage_reserve_percent,
                    quota_cache=quota_cache,
                    usage_memo=usage_memo,
                )
                if fallback is None:
                    self._route_state.cancel_primary_probe()
                    if (
                        self._route_state.launch_pin is not None
                        and retry.pinned_fallback == PINNED_FALLBACK_SAME_FAMILY
                    ):
                        # Pinned + the same-family opt-in (strict): a fallback
                        # may in fact be configured and refused by the pin
                        # policy, so the generic "no configured model fallback"
                        # line would be false — announce the strand instead of
                        # the generic line.
                        await self._announce_pinned_strand(
                            selector,
                            f"{model.provider} {condition}{remaining} for {model.model_id}",
                            self._route_state.launch_pin,
                        )
                        return
                    # Deduped per condition: the quota is spent and nothing can
                    # take over, but the user only needs that told once per
                    # transition — not on every message while the condition
                    # holds and no fallback appears. ``model:`` scope token,
                    # distinct from the account-scope ``account:`` token.
                    await self._announce_quota_change(
                        selector,
                        f"model:{health.state}",
                        f"{model.provider} {condition}{remaining} for {model.model_id}; "
                        "no configured model fallback is available",
                    )
                    return
                self._route_state.cancel_primary_probe()
                await self._route_state.activate(
                    fallback,
                    f"{model.provider} {condition}{remaining} for {model.model_id}",
                    cooldown_ms=self.PREFLIGHT_QUOTA_COOLDOWN_MS,
                    quota=True,
                )
                return

            if await self._apply_account_health(
                model,
                access,
                storage,
                health,
                shared_remaining,
                tier_binding,
                retry,
                attempted_ids,
                quota_cache,
                usage_memo,
                boundary_sticky_id,
            ):
                continue
            return

    def _note_serving_binding(self, model: ModelSpec) -> None:
        """Note the credential serving ``model`` for the binding recorder, if any.

        Driven off the SAME sticky read ``preflight_usage`` takes at its
        boundary (the precedent is the ``session_credential_id`` read there):
        by the time a request reaches the provider, every resolve has re-pinned
        the session to whatever row it landed on, so the sticky names the
        serving credential — and after the boundary above ran, that is the row
        this request will be served with, which is what "the first serve each
        turn" needs recorded before the turn's first request.

        A NEGATIVE id is a borrow; the store's own sink already reported it
        (the grant ref is the only place the owner's real id is in hand), and
        the recorder skips synthetic ids by construction. This path therefore
        exists for the PLAIN-store direction — an owner device that borrows
        nothing — and costs one dict read when nothing changed. No round trips,
        never a raise; a missing recorder is a single attribute read.
        """
        recorder = self._credential_binding
        if recorder is None:
            return
        credential_id = self._auth_store.session_credential_id(model.provider, self._session_id)
        if credential_id is None:
            return
        recorder.observe_local(provider=model.provider, credential_id=credential_id)

    async def _apply_account_health(
        self,
        model: ModelSpec,
        access: Any,
        storage: str,
        health: Any,
        shared_remaining: float | None,
        tier_binding: bool,
        retry: Any,
        attempted_ids: set[int],
        quota_cache: dict[str, str] | None = None,
        usage_memo: "dict[str, UsageReport | None] | None" = None,
        boundary_sticky_id: int | None = None,
    ) -> bool:
        """Act on a low/depleted account-scope verdict.

        Returns True when the caller should re-resolve credentials (a sibling
        account took over), False when the routing decision is final.

        ``quota_cache`` is the caller's boundary-walk memo of fallback
        availability, threaded through so the chain is probed once per
        boundary rather than once per account rotation (review F7).
        ``usage_memo`` is the same walk's per-account report memo, threaded
        for the same reason one level down: the fallback chain may list this
        walk's own provider, whose accounts have already been read.
        ``boundary_sticky_id`` is the credential the session was sticky to
        when the walk BEGAN — the account its prompt cache is warm on — and
        is walk-local for the reason ``preflight_usage`` gives where it reads
        it; the default ``None`` (nothing warm) is only for callers outside a
        walk.

        The binding windows that produced ``health`` can be scoped to a model
        tier while the shared windows still hold quota (Anthropic's
        ``7 day (Fable)`` at 100% beside an 11%-free 5-hour window, when the
        model being routed never draws on Fable). Taking that account out of
        rotation — and, once every account reports the same shape, failing
        over to another provider — strands real shared headroom. Rotation is
        reserved for accounts whose SHARED windows are genuinely binding; a
        tier-only cap keeps the account in service, and the last account with
        any shared headroom — including remaining under the reserve
        threshold — is always allowed to spend it down to zero before
        a provider fallback is even considered. Reserve is a preference
        between siblings of the same provider, not a hop to the next one —
        and, since the provider's prompt cache is per account, a preference
        for NEW picks only: a session already transacting on a reserve
        account stays there (see the ``on_warm_account`` branch), and only a
        depleted verdict moves it.
        """
        from local_operator.providers.failover import parse_selector

        # Same dedup key the boundary check uses: quota notices out of this
        # method latch on ``provider/model_id`` so a persistent verdict is
        # announced once per transition, not once per message (see
        # ``_announce_quota_change``).
        selector = f"{model.provider}/{model.model_id}"
        threshold = min(100.0, max(0.0, float(retry.usage_reserve_percent))) / 100.0
        # ``None`` means no shared window carried a number — indeterminate, not
        # headroom, so the tier-cap guard stays off and the cautious rotate /
        # failover path runs.
        shared_above_reserve = shared_remaining is not None and shared_remaining > threshold
        remaining = (
            ""
            if health.remaining_fraction is None
            else f" ({health.remaining_fraction * 100:.0f}% remaining)"
        )
        condition = "quota exhausted" if health.state == "depleted" else "quota low"

        row = self._auth_store.get_credential(access.credential_id)
        siblings = [
            candidate
            for candidate in self._auth_store.list_credentials(storage)
            if candidate.id != access.credential_id
            and candidate.id not in attempted_ids
            and (row is None or candidate.credential_type == row.credential_type)
            and not self._auth_store.is_blocked_for_model(candidate.id, storage, model.model_id)
        ]
        fallback = await self._first_available_fallback(
            model,
            # A different effort cannot revive a fully exhausted provider,
            # but it can preserve reserve quota by reducing token spend.
            different_provider=health.state == "depleted",
            reserve_percent=retry.usage_reserve_percent,
            quota_cache=quota_cache,
            usage_memo=usage_memo,
        )
        # A reserve verdict is a preference for NEW picks, never a reason to
        # move a session that is already transacting on the account. The
        # provider's prompt cache is per account: a conversation carrying a
        # 150-500k-token warm prefix that is re-resolved onto a sibling
        # rewrites the whole prefix at cache-write price on an account that
        # has never seen it, and buys nothing for it — the reserve account
        # still HAS quota. Measured on a five-account host: 374 such moves in
        # 30 hours, ~102M cache-write tokens, roughly 38% of every Anthropic
        # cache write, most of them a few seconds after a full cache hit in
        # the same conversation; with three accounts above 90% the demotion
        # expired and re-fired at every boundary, ping-ponging the session
        # between cold caches. So the session under verdict stays put (the
        # store exempts its sticky row from the demotion too, see
        # ``AuthStore._usable_key_rows``) and only a DEPLETED verdict may move
        # it, because at 0% the rewrite is unavoidable. This is the promise
        # the reactive 429 path already keeps (``rotate_sibling``: "sticky
        # preserved"), applied to the preflight.
        #
        # "Already transacting on" is the sticky captured BEFORE this
        # boundary's walk started (``boundary_sticky_id``): the walk's own
        # resolves re-pin the session as they go, so a row the walk only just
        # landed on is a FRESH pick with nothing cached, and demoting it to
        # keep walking (below) is still right. Both callers of this method
        # arrive with a row the walk resolved — the boundary probe and a
        # blocked-row recovery — so the fresh-pick branch is reachable from
        # both.
        on_warm_account = access.credential_id == boundary_sticky_id
        if not siblings and health.state == "reserve":
            # Last account on this provider, still holding spendable quota.
            # Crossing the reserve threshold used to hop to the next chain
            # entry (Kimi at 10% remaining → Qwen maxed → Grok) while this
            # account could still serve. Reserve is a preference BETWEEN
            # siblings of the same provider, not a licence to leave the
            # provider; spend it to zero, then fail over.
            await self._settle_on_reserve_account(
                model,
                fallback,
                f"{model.provider} {condition}{remaining} — continuing until "
                f"{model.provider} quota is exhausted",
                keep_effort=False,
                remaining_fraction=health.remaining_fraction,
            )
            return False

        if not siblings and health.state == "depleted":
            # About to leave the provider on a depleted verdict while other
            # accounts sit under blocks. Blocks are earlier verdicts — an
            # older build's days-long reserve block can be hiding the only
            # spendable quota left (the incident behind this split: two
            # accounts blocked at 8%/4% while the live one read 0%). Probe
            # the blocked rows before the hop; ``None`` means every account
            # was re-checked and genuinely cannot serve.
            #
            # The account under verdict is blocked FIRST: its depletion is a
            # definite reading, and a walk that settles on a recovered
            # sibling returns before the tail of this method — which is
            # where the block used to be written — leaving a spent account
            # in the unblocked pool (review F2's second half).
            self._write_quota_block(
                self._auth_store,
                access.credential_id,
                storage,
                health,
                max(60_000, health.reset_after_ms or self.DEFAULT_USAGE_BLOCK_MS),
            )
            blocked_rows = [
                candidate
                for candidate in self._auth_store.list_credentials(storage)
                if candidate.id != access.credential_id
                and candidate.id not in attempted_ids
                and (row is None or candidate.credential_type == row.credential_type)
                and self._auth_store.is_blocked_for_model(candidate.id, storage, model.model_id)
            ]
            recovered = await self._recover_blocked_accounts(
                model, storage, blocked_rows, retry, attempted_ids, usage_memo
            )
            if recovered is not None:
                rec_health = recovered[0]
                if rec_health.state in ("healthy", "reserve"):
                    # A blocked account holds spendable quota and the walk
                    # pinned the session to it: settle instead of leaving
                    # the provider on the depleted account under verdict.
                    if rec_health.state == "reserve":
                        await self._notice(
                            f"{model.provider} blocked account recovered "
                            f"({rec_health.remaining_fraction * 100:.0f}% remaining) "
                            f"— resuming {model.provider}",
                            "info",
                        )
                        if (
                            self._route_state.active is None
                            or rec_health.remaining_fraction is None
                            or rec_health.remaining_fraction
                            >= self.RECOVERY_HYSTERESIS_PERCENT / 100.0
                        ):
                            self._route_state.schedule_primary_probe("recovered account has quota")
                    return False
                # Recovered but depleted: the shared policy re-blocks and
                # activates the fallback; whether a sibling then takes over
                # decides our return.
                return await self._apply_account_health(
                    model,
                    recovered[3],
                    storage,
                    rec_health,
                    recovered[1],
                    recovered[2],
                    retry,
                    attempted_ids,
                    quota_cache,
                    usage_memo,
                    boundary_sticky_id,
                )
            # HIGH-4: Every OAuth account on this provider is depleted; check
            # whether a lower-tier API key on the same provider can serve before
            # jumping to an outer fallback provider.
            if await self._has_primary_api_key_fallback(model):
                if self._route_state.active is not None:
                    self._route_state.schedule_primary_probe("primary provider api key available")
                return False

        if not siblings and fallback is None:
            from local_operator.providers.failover import PINNED_FALLBACK_SAME_FAMILY

            self._route_state.cancel_primary_probe()
            if (
                self._route_state.launch_pin is not None
                and retry.pinned_fallback == PINNED_FALLBACK_SAME_FAMILY
            ):
                # Pinned + the same-family opt-in (strict): a fallback may be
                # configured and refused by the pin policy, so the generic
                # line below would be false for the one reader it exists for
                # — announce the strand instead.
                await self._announce_pinned_strand(
                    selector,
                    f"{model.provider} {condition}{remaining}",
                    self._route_state.launch_pin,
                )
                return False
            # Deduped per condition: spent with nowhere to fall back is worth
            # one line on the transition, not a repeat on every subsequent
            # message while the account stays spent. ``account:`` scope token,
            # distinct from the model-tier branch's ``model:`` token.
            await self._announce_quota_change(
                selector,
                f"account:{health.state}",
                f"{model.provider} {condition}{remaining}; no configured fallback is available",
            )
            return False

        if tier_binding and shared_above_reserve:
            # The tight window is a scoped tier cap, not the shared pool, and
            # the shared windows still hold reserve. The current model does not
            # draw on that tier, so the account keeps serving: spend the shared
            # headroom down to zero instead of rotating or failing over on a
            # cap that does not gate this request.
            binding = "/".join(health.binding_labels) or "a model-tier window"
            # Route through the dedup helper, not a raw ``_notice``: preflight
            # runs on every message boundary, so a tier cap that stays spent
            # while shared quota holds would echo this "continuing…" line on
            # every message — the exact per-boundary spam this latch exists to
            # kill. The ``tier-spent:`` token must be DISTINCT from the plain
            # ``account:``/``model:`` state tokens: this is a separate condition
            # (tier cap spent but shared remains) that can hold at the same time
            # as, and on the same selector as, a plain low/exhausted verdict, so
            # sharing a token would let the two conditions alias — one masking
            # the other. A distinct token dedups this condition against itself
            # alone.
            await self._announce_quota_change(
                selector,
                f"tier-spent:{health.state}",
                f"{model.provider} {binding} spent; shared quota remains{remaining} "
                "— continuing until shared windows are exhausted",
                "info",
            )
            # Probe-before-settle (no-op when active is None) so recovering from
            # an active fallback through this tier-spent branch also notifies
            # ``on_settle`` once the primary actually serves.
            self._route_state.schedule_primary_probe("primary model still has quota")
            return False

        if health.state == "reserve" and on_warm_account:
            # Reserve on the account this session is already transacting on,
            # with a sibling available: stay anyway. Placed AFTER the
            # tier-spent guard because that verdict is the more specific one
            # (the binding cap does not even gate this model), and after the
            # lone-account rule because that one must also hold when nothing
            # is cached yet. This is the branch the rotation below used to
            # take for every low account, warm or not.
            #
            # ``keep_effort``: the whole point of staying is the warm cache,
            # and a same-provider effort hop would spend part of it — see
            # ``_settle_on_reserve_account``.
            await self._settle_on_reserve_account(
                model,
                fallback,
                f"{model.provider} {condition}{remaining} — staying on this account to "
                "keep the prompt cache warm",
                keep_effort=True,
                remaining_fraction=health.remaining_fraction,
            )
            return False

        # How the account is taken out of the running depends on WHAT the
        # verdict was, and conflating the two is the incident this split
        # comes from. "Depleted" is a fact about the provider: it will 429
        # every request until the spent window resets, so a cross-process
        # SQLite block until that reset merely records reality. "Reserve"
        # is the opposite of unusable — the account still HAS quota, held
        # back so it is there when nothing better remains. Writing a block
        # for it (as this code once did) stood the reserve on its head:
        # accounts at 90% of a seven-day window were blocked for DAYS, one
        # by one, until the last live account genuinely depleted and every
        # session died reporting "all credentials unusable" while three
        # accounts still held quota.
        #
        # So a reserve account is DEPRIORITIZED instead: an in-process,
        # self-expiring routing preference (see
        # ``AuthStore.deprioritize_credential``) that steers this walk and
        # the session's next resolve toward healthier siblings, while the
        # cascade's ignore-demotions second pass still serves the account
        # the moment it is the only thing left. The mark is short-lived on
        # purpose; the preflight re-checks and re-applies it while the
        # preference still holds.
        #
        # A reserve verdict on the session's warm account never reaches this
        # point (it settled above); a reserve verdict here is about a FRESH
        # pick, so demoting it steers new picks — and this walk's next
        # resolve — elsewhere.
        if health.state == "depleted":

            def take_out_of_rotation(credential_id: int) -> None:
                self._write_quota_block(
                    self._auth_store,
                    credential_id,
                    storage,
                    health,
                    max(60_000, health.reset_after_ms or self.DEFAULT_USAGE_BLOCK_MS),
                )

        else:

            def take_out_of_rotation(credential_id: int) -> None:
                self._demote_fresh_pick(model, credential_id)

        if siblings:
            take_out_of_rotation(access.credential_id)
            # Silent: rotating to another same-provider account is an internal
            # implementation detail. The request is still served on the same
            # provider, so the per-rotation notice this used to emit was pure
            # churn on the transcript (once per boundary while quota was low).
            return True

        assert fallback is not None
        fallback_provider, _model_id = parse_selector(fallback.selector)
        if fallback_provider != model.provider:
            take_out_of_rotation(access.credential_id)
        self._route_state.cancel_primary_probe()
        await self._route_state.activate(
            fallback,
            f"{model.provider} {condition}{remaining}",
            cooldown_ms=self.PREFLIGHT_QUOTA_COOLDOWN_MS,
            quota=True,
        )
        return False

    async def _settle_on_reserve_account(
        self,
        model: ModelSpec,
        fallback: Any,
        text: str,
        *,
        keep_effort: bool,
        remaining_fraction: float | None = None,
    ) -> None:
        """Keep serving on an account that is low but still holds quota.

        Shared by the two account-scope reasons to stay — the LAST account on
        the provider, and the account this session's prompt cache is warm on
        — so they cannot drift apart. One ``account:reserve`` line per
        transition (the ``account:`` scope token keeps it distinct from the
        model-tier branch that shares this selector), and the route settles on
        the primary. The two stays alias on that token on purpose: both mean
        "low, still serving here", and a session that crosses from one to the
        other (a sibling blocked or unblocked while this account stays low)
        is not owed a second line for the same standing.

        ``keep_effort`` decides whether a same-provider lower-effort hop the
        chain offers is taken first. On the LAST account it is (``False``):
        nothing else can serve, so trading a one-off cache rewrite for a
        lower per-request spend on every request until the window resets
        is the better side of the bargain. On the WARM account it is not
        (``True``): the session is staying precisely to keep its cache, and
        Anthropic invalidates cached message prefixes when the thinking
        parameters change (system and tools stay cached; the conversation
        does not) — the same reason the auto-effort is frozen per tool loop
        (``_message_effort``). A hop here would rewrite the very prefix the
        stay exists to protect, and a healthy sibling is available, so the
        spend argument is weaker too.
        """
        from local_operator.providers.failover import parse_selector

        if fallback is not None and not keep_effort:
            fallback_provider, _model_id = parse_selector(fallback.selector)
            if fallback_provider == model.provider:
                self._route_state.cancel_primary_probe()
                await self._route_state.activate(
                    fallback,
                    text,
                    cooldown_ms=self.PREFLIGHT_QUOTA_COOLDOWN_MS,
                    quota=True,
                )
                return
        # MEDIUM-4: When already settled on a warm fallback after depletion, do
        # not bounce back to primary on a tiny 1% rolling tick; wait until
        # remaining quota clears the hysteresis floor (>= 5%) or is uncapped.
        if (
            self._route_state.active is not None
            and remaining_fraction is not None
            and remaining_fraction < self.RECOVERY_HYSTERESIS_PERCENT / 100.0
        ):
            return
        await self._announce_quota_change(
            f"{model.provider}/{model.model_id}", "account:reserve", text, "info"
        )
        self._route_state.schedule_primary_probe("primary model still has quota")

    def _demote_fresh_pick(self, model: ModelSpec, credential_id: int) -> None:
        """Deprioritize a reserve row the walk only just resolved onto.

        Keyed by ``model.provider``, not ``storage``: demotions are consulted
        by ``_resolve`` under the provider name the request resolves with.

        The pin is released in the same breath, and it has to be: the resolve
        that found this row pinned the session to it, and the store keeps a
        demoted STICKY row in service on purpose (the warm-cache rule in
        ``AuthStore._usable_key_rows``). Demoting without releasing would hand
        the walk's next resolve the very row it is trying to move off — and
        since ``attempted_ids`` already holds it, the walk would end there
        with the session left on the reserve account it meant to leave.
        Releasing is safe precisely because this row is NOT the boundary's
        original sticky (the walk-local ``boundary_sticky_id``): nothing of
        this conversation is cached on it yet.
        """
        self._auth_store.deprioritize_credential(model.provider, credential_id)
        self._auth_store.release_session_credential(model.provider, self._session_id)

    async def _recover_blocked_accounts(
        self,
        model: ModelSpec,
        storage: str,
        rows: list[Any],
        retry: Any,
        attempted_ids: set[int],
        usage_memo: "dict[str, UsageReport | None] | None" = None,
    ) -> tuple[Any, float | None, bool, Any] | None:
        """Re-check blocked accounts before a provider failover.

        A block is a stale verdict the moment a window resets — and preflight
        takes accounts out of rotation on nothing more than crossing a reserve
        threshold, so a pool that still has spendable quota can look exactly
        like a dead one. Each blocked row is probed with its OWN refreshed
        token (asking the cascade would resolve to whichever credential
        outranks the row, and with a healthy unblocked sibling in the pool
        every probe answered for that sibling — re-blocking rows that held
        the only spendable quota). Refresh failures and unknown/unreachable
        reports leave the row's existing block standing and move on. A
        usable verdict (healthy or reserve) in the wave wins over a depleted
        one: the row's block is lifted, the session is pinned to it, and the
        (health, shared, tier, access) tuple goes back to the caller's
        shared policy. A depleted verdict is returned only when the whole
        wave is genuinely out — which is what re-blocks that row and, if
        nothing later recovers, lets the caller hop. ``None`` means every
        blocked account was re-checked and none gave a verdict — only then
        is a provider fallback honest.

        ``attempted_ids`` is the preflight's record of which credentials this
        message boundary has already judged, and it is BOTH read and written
        here. That is what terminates the walk. A depleted verdict sends the
        caller back into ``_apply_account_health``, which re-blocks the row
        and walks the blocked pool again; without recording the probe, the
        row this frame just cleared is blocked again by the next frame and
        re-enumerated by the one after, so two depleted blocked accounts
        ping-pong A→B→A until the recursion limit kills the turn. Every row
        the walk touches is recorded, whatever the outcome: a refresh failure
        or an unreadable report is still a decision taken about that account
        for this boundary, and re-probing it costs a network round trip to
        reach the same answer. Rows are finite and the set only grows, so
        each recursive step strictly shrinks the candidate pool.

        **Probes run concurrently, in bounded waves, but the VERDICT is still
        decided in row order.** The walk used to be strictly serial, which on
        a pool with several blocked rows is a network train (a refresh plus a
        usage GET per row, one after another) on the time-to-usable path, and
        it is what generated the self-inflicted 429 burst whose backoff then
        poisoned the next boot. Three properties keep the concurrent form
        equivalent to the serial one, and each is load-bearing:

        * **Ordering.** ``asyncio.gather`` preserves result order regardless
          of completion order, and the verdict is selected by scanning that
          ordered list. A usable recovery is preferred over a depleted one
          in the same wave (see the scan below); among equals, the first in
          ROW order wins, not whichever probe happened to answer first —
          which is what makes the choice deterministic and reproducible
          rather than a race between siblings.
        * **Attribution.** Each probe reads its own row's refreshed token and
          builds its own ``OAuthAccess``; nothing is shared between probes, so
          running them together cannot cross a verdict onto another row. This
          is the invariant the serial form protected by construction and the
          one whose breakage would take a healthy credential out of rotation.
        * **Termination.** Every row in a launched wave is recorded in
          ``attempted_ids`` BEFORE that wave starts, so the walk's shrinking
          candidate pool is unchanged. Rows in LATER waves are not reserved:
          once a verdict is found, the remaining waves are never launched, and
          reserving them would mark accounts as judged that were never probed
          — retiring, for this whole boundary, credentials nobody ever looked
          at. The serial walk left them untouched for exactly that reason.

        The wave size is capped by
        :data:`SessionStreamFn.USAGE_RECOVERY_PROBE_CONCURRENCY`; see that
        constant for why an unbounded gather is the wrong shape here.
        """
        import asyncio

        from local_operator.providers.registry import get_provider_definition
        from local_operator.providers.usage import fetch_usage, usage_health

        async def probe(row: Any) -> tuple[Any, dict[str, Any], str] | None:
            """Read one row's own usage, or None when it yields no verdict.

            Every failure mode the serial walk handled with ``continue`` is a
            ``None`` here — refresh failure, missing token, unreachable
            endpoint — so an exception can never escape one probe and cancel
            its siblings' gather. Returns the row alongside its credentials
            and token because the caller needs all three to build the access,
            and re-reading them after the gather would refresh twice.
            """
            try:
                # Probe the row's OWN refreshed token. Clearing the block and
                # re-asking the cascade (the first shape of this walk)
                # attributed the verdict to whatever the cascade returned —
                # with a healthy unblocked sibling in the pool, EVERY probe
                # resolved to that sibling, re-blocked the row just lifted,
                # and the walk ended "nothing recovered" while blocked
                # accounts held spendable quota. Reading the row directly
                # makes the verdict about the row, and leaves the pool's
                # blocks and stickiness untouched until a verdict says
                # otherwise. Concurrent refreshes of DISTINCT rows are safe:
                # ``AuthStore`` holds a per-row refresh lock.
                creds = await self._auth_store.ensure_oauth_fresh(row.id)
            except Exception:
                creds = None
            if creds is None:
                return None  # refresh failed: the block stands
            definition = get_provider_definition(model.provider)
            key_fn = definition.get_api_key if definition is not None else None
            token = key_fn(creds) if key_fn else creds.get("access")
            if not token:
                return None
            try:
                report = await self._cached_account_usage(
                    model.provider,
                    creds.get("email") or creds.get("account_id") or f"cred:{row.id}",
                    lambda t=token, c=creds: fetch_usage(
                        self._http,
                        model.provider,
                        access_token=t,
                        account_id=c.get("account_id"),
                    ),
                    usage_memo,
                    credential_id=row.id,
                )
            except Exception:
                # The serial form let an exception here propagate to
                # preflight's own guard. Inside a gather it would cancel the
                # siblings, so it is contained and read as "no verdict" —
                # the same outcome an unreachable endpoint already produces,
                # and one that leaves the row's block standing.
                return None
            if report is None:
                return None  # unreachable quota endpoint: keep the block
            return report, creds, token

        # Reserve and probe one bounded wave at a time. Slicing (rather than a
        # semaphore over all rows) is what keeps the unprobed tail out of
        # ``attempted_ids``: a semaphore would still have to launch — and so
        # reserve — every row up front.
        pending = [row for row in rows if row.id not in attempted_ids]
        for start in range(0, len(pending), self.USAGE_RECOVERY_PROBE_CONCURRENCY):
            wave = pending[start : start + self.USAGE_RECOVERY_PROBE_CONCURRENCY]
            # Recorded BEFORE the wave's probes run, so every outcome —
            # refresh failure, missing token, unreachable endpoint, unreadable
            # report, or a definite verdict — leaves these rows out of the
            # next enumeration. See the docstring: this is the walk's
            # termination guarantee, not an optimisation.
            for row in wave:
                attempted_ids.add(row.id)
            results = await asyncio.gather(*(probe(row) for row in wave))
            # Row order, not completion order: see the docstring's ordering
            # property. A later row's verdict must never pre-empt an earlier
            # row's just because its request finished first.
            #
            # Prefer a USABLE verdict (healthy/reserve) over a depleted one
            # in the same wave. The serial walk returned the first definite
            # verdict of any kind, then the caller re-entered
            # ``_apply_account_health`` which walked the remaining blocked
            # rows — so a depleted first row never hid a later sibling that
            # still held quota (review F2/F5). Reserving the whole wave in
            # ``attempted_ids`` (required for termination of THIS gather)
            # would make that re-entry skip the rest of the wave, so a
            # depleted-then-healthy pair in one wave would hop providers
            # while the healthy row sat reserved and unconsulted. Scanning
            # the already-paid reports for a usable recovery first produces
            # the same observable (depleted rows stay blocked, the healthy
            # sibling serves) without the ping-pong, and only returns a
            # depleted verdict when the whole wave is genuinely out — which
            # is when the caller is honest to hop.
            first_depleted: tuple[Any, Any, Any, dict[str, Any], str] | None = None
            for row, result in zip(wave, results):
                if result is None:
                    continue
                report, creds, token = result
                health = usage_health(
                    report,
                    model.model_id,
                    reserve_percent=retry.usage_reserve_percent,
                )
                if health.state == "unknown":
                    continue  # unreadable: the block stands, try the next row
                if health.state in ("healthy", "reserve"):
                    return await self._settle_recovered_account(
                        model,
                        storage,
                        row,
                        report,
                        health,
                        creds,
                        token,
                        retry,
                    )
                if first_depleted is None:
                    first_depleted = (row, report, health, creds, token)
            if first_depleted is not None:
                row, report, health, creds, token = first_depleted
                return await self._settle_recovered_account(
                    model,
                    storage,
                    row,
                    report,
                    health,
                    creds,
                    token,
                    retry,
                )
        return None

    async def _settle_recovered_account(
        self,
        model: ModelSpec,
        storage: str,
        row: Any,
        report: "UsageReport",
        health: Any,
        creds: dict[str, Any],
        token: str,
        retry: Any,
    ) -> tuple[Any, float | None, bool, Any]:
        """Apply a definite recovery verdict to the row it was read for.

        Split out of the walk so the concurrent form has exactly ONE place
        that mutates blocks and stickiness, reached only after the verdict has
        been selected in row order. Probes must not write here: two siblings
        settling at once is how a pinned session ends up on the account that
        merely answered first.
        """
        from local_operator.providers.auth_store import OAuthAccess
        from local_operator.providers.usage import shared_tier_saturation

        # A definite verdict about the row just probed. The block is a
        # stale claim this probe has now superseded: lift it and pin the
        # session to the exact credential the usage was read for, then
        # hand the verdict to the caller's shared policy (settle, rotate,
        # or block-again-and-fall-back). A depleted verdict is returned,
        # not swallowed — the policy decides its fate, and the caller's
        # fallback notice must name the quota, not the credential pool.
        # A definite verdict supersedes exactly the blocks that could
        # hide this model: the account-wide backoff and every scoped
        # block whose family gates it. Blocks for OTHER families stay
        # standing — a probe that proves opus serviceable says nothing
        # about a fable weekly that is still spent.
        self._auth_store.clear_blocks_for_model(row.id, storage, model.model_id)
        self._auth_store.pin_session_credential(model.provider, self._session_id, row.id)
        shared_remaining, tier_binding = shared_tier_saturation(
            report,
            reserve_percent=retry.usage_reserve_percent,
        )
        if health.state == "healthy":
            # A recovered account is a healthy edge like the boundary
            # probe's: drop the quota latch so a later re-entry into
            # low/exhausted announces afresh rather than being deduped
            # against the pre-recovery verdict.
            self._clear_quota_latch(f"{model.provider}/{model.model_id}")
            await self._notice(
                f"{model.provider} account quota recovered — resuming {model.provider}",
                "info",
            )
            # Probe-before-settle (no-op when active is None) so an active
            # fallback banner clears via ``on_settle`` only once the recovered
            # primary actually serves a response.
            self._route_state.schedule_primary_probe("primary model recovered")
        access = OAuthAccess(
            access_token=token,
            credential_id=row.id,
            account_id=creds.get("account_id"),
            email=creds.get("email"),
            org_id=creds.get("org_id"),
            kind="oauth",
            raw=creds,
        )
        return health, shared_remaining, tier_binding, access

    async def __call__(
        self,
        request: ChatRequest,
        signal: AbortSignal | None,
        *,
        on_admitted: Callable[[], None] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        root = getattr(self, "_observation_root", None) or self
        policy = getattr(root, "_request_admission", None)
        scoped_budgets: tuple[Any, ...] = tuple(getattr(self, "_scoped_request_budgets", ()))
        admission: tuple[str, AsyncExitStack] | None = None
        scoped_stack: AsyncExitStack | None = None
        request_id: str | None = None
        if policy is not None:
            # An evidence companion pre-assigns its id and durably records it
            # before dispatch; admission must reuse it rather than mint a second
            # id, or the spend gate, the ledger row and that receipt disagree.
            request_id = request._auxiliary_request_id or uuid.uuid4().hex
            finish = policy(request_id)
            exit_stack = AsyncExitStack()
            if finish is not None:
                exit_stack.callback(finish)
            admission = request_id, exit_stack
        if scoped_budgets:
            # Charge active scoped budgets atomically before dispatch, AFTER root
            # admission so spend/USD caps stay dominant. If a later scoped budget
            # refuses, roll back earlier reservations in this call and release root
            # admission cleanup so no ghost charge leaks.
            scoped_id = request_id or request._auxiliary_request_id or uuid.uuid4().hex
            scoped_stack = AsyncExitStack()
            rollbacks: list[Callable[[], None]] = []
            try:
                for budget in scoped_budgets:
                    scoped_finish, scoped_rollback = budget.admit(scoped_id)
                    rollbacks.append(scoped_rollback)
                    scoped_stack.callback(scoped_finish)
            except BaseException:
                for rollback in reversed(rollbacks):
                    rollback()
                if admission is not None:
                    await admission[1].aclose()
                raise

        # A quota/preflight pick must stay coherent until THIS request finishes,
        # without granting an unsuccessful pick a durable cache lease. Store-
        # owned identity cleanup also works when an old generator is closed
        # after a newer boundary replaced it; no ContextVar spans a yield.
        try:
            # Session's dispatch evidence must not commit on refusal, but it
            # still precedes provider preparation even on the no-policy path.
            if on_admitted is not None:
                on_admitted()
            begin = getattr(self._auth_store, "begin_account_request", None)
            end = getattr(self._auth_store, "end_account_request", None)
            boundary = (
                begin(self._session_id, request)
                if callable(begin) and not request.isolated
                else None
            )
            # Requests without a policy keep the original stream call contract.
            stream = (
                self._stream_account_request(request, signal, boundary)
                if admission is None
                else self._stream_account_request(request, signal, boundary, admission=admission)
            )
            try:
                async for event in stream:
                    yield event
            finally:
                try:
                    await stream.aclose()
                finally:
                    if boundary is not None and callable(end):
                        end(self._session_id, boundary)
        finally:
            if scoped_stack is not None:
                await scoped_stack.aclose()
            if admission is not None:
                await admission[1].aclose()

    async def _stream_account_request(
        self,
        request: ChatRequest,
        signal: AbortSignal | None,
        boundary: object | None = None,
        *,
        admission: tuple[str, AsyncExitStack] | None = None,
    ) -> AsyncGenerator[StreamEvent, None]:
        # A session's old hint describes its preceding request, not this one.
        # Only the counted boundary held by this conversation can reconcile it
        # with appended assistant/tool/user content. Cold tokenization stays off
        # the shared event loop; the estimator memoizes settled old messages.
        import asyncio

        from local_operator.providers.anthropic_cache_ttl import cache_role
        from local_operator.providers.clients import _estimate_slope
        from local_operator.providers.context import (
            ContextBinding,
            measure_request,
            model_key,
        )
        from local_operator.providers.failover import stream_with_failover

        preparation_started = time.perf_counter()
        # RADIENT SAVER SEAM (contract §7). Spliced HERE — before the request
        # is measured, admitted, sized and handed to ``stream_with_failover``
        # below — so the context tracker, output sizing and EVERY failover hop,
        # credential rotation or OAuth account switch serialise the SAME reduced,
        # provider-neutral history for their own provider. Never in
        # ``wrap_client``: that is per provider, and a fallback would then send
        # the unreduced history. Bypassed silently for every non-turn purpose,
        # an isolated errand, a one-turn-secret request and a Radient-served
        # session (§6); with the gate off nothing here runs at all.
        request = await self._apply_saver(request)
        measured = await asyncio.to_thread(measure_request, request)
        tracks_context = not request.isolated and request.purpose == "turn"
        binding = ContextBinding(self._context_tracker, measured) if tracks_context else None
        reconciled = (
            self._context_tracker.reconcile(measured, _estimate_slope(request.model))
            if tracks_context
            else None
        )
        hint = reconciled[0] if reconciled is not None else None
        after_long_gap, gap_was_long, previously_latched_long_gap = self._observe_turn_gap_detail(
            request
        )
        request = request.model_copy(
            update={
                # A restored session's scalar remains useful for the optional
                # cache-TTL policy, whose decision is coarse. It cannot admit
                # a request until the counted boundary exists; the provenance
                # field below deliberately stays empty on that first call.
                "context_tokens_hint": (
                    request.context_tokens_hint
                    if request.context_tokens_hint == 0 or not tracks_context
                    else (
                        hint
                        if hint is not None
                        else (
                            request.context_tokens_hint
                            if self._context_tracker.baseline is None
                            else None
                        )
                    )
                ),
                "context_tokens_hint_model": model_key(request) if hint is not None else None,
                "context_tokens_hint_measured": reconciled[1] if reconciled is not None else None,
                "context_binding": binding,
                # Who is asking, for the Anthropic cache-TTL policy: only this
                # stream knows it is a delegated child (``fork`` sets the
                # parent link, the same edge analytics records).
                "cache_role": cache_role(
                    request.purpose if not request.isolated else "isolated",
                    delegated=bool(getattr(self, "_parent_session_id", None)),
                ),
                "cache_after_long_call": self._had_long_call,
                "cache_automation": self._automation,
                "cache_after_long_gap": after_long_gap,
                "preparation_ms": request.preparation_ms
                + (time.perf_counter() - preparation_started) * 1000,
            }
        )

        if request.isolated:
            # Decoration runs alongside the turn, so it must not consume or move
            # any of this session's shared state — see ``ChatRequest.isolated``.
            # Three things are skipped rather than one, and each was a real
            # route by which a title could have degraded a turn:
            #
            # * the message-boundary effort classification, which is CONSUMED by
            #   whoever reaches it first. A naming call arriving before the turn
            #   would spend the boundary, freeze `_message_effort` from its own
            #   prompt, and emit an "auto effort" notice for a request the user
            #   never made.
            # * the quota preflight, which can block a credential and activate a
            #   fallback route for the whole session.
            # * the session's prompt cache key, which identifies a request
            #   PREFIX. The naming call's prefix is a different system block, so
            #   sharing the key buys no hit and dirties the turn's cache entry.
            #
            # The prompt-cache TTL hint needs no guard here: it rides the
            # request itself (``ChatRequest.context_tokens_hint``), stamped by
            # the conversation's owner, and an errand's request is built
            # without one — the client's byte estimate of its tiny body
            # decides, so it never goes out at the 1h write rate.
            async for event in self._account_recording(
                request,
                stream_with_failover(
                    request,
                    self._auth_store,
                    self._settings,
                    self._client_for,
                    signal=signal,
                    session_id=self._session_id,
                ),
                admission,
                signal=signal,
            ):
                yield event
            return

        # Classify only at the user-message boundary, then freeze the chosen
        # effort for every tool-loop request under it. The tiny local linear
        # model is sub-millisecond / zero tokens — an extra "small LLM" call
        # would erase the saving on the short prompts most likely to go low.
        if (
            self._use_auto_effort
            and self._message_boundary_pending
            and request.purpose == "turn"
            and request.effort_override is None
        ):
            from local_operator.model.effort_classifier import auto_effort_for

            last_user = next(
                (message.text for message in reversed(request.messages) if message.role == "user"),
                "",
            )
            self._message_effort, classification = auto_effort_for(
                last_user,
                request.model.reasoning_efforts,
                self._settings,
            )
            # Remembered so a mid-message model switch can re-fit this same
            # judgement onto a different ladder (``_effort_for``).
            self._message_tier = classification.tier if classification is not None else None
            if classification is not None and self._message_effort is not None:
                await self._notice(
                    f"auto effort: {self._message_effort} ({classification.tier}, "
                    f"score {classification.score:.1f})",
                    "info",
                )
        # Fitted to THIS request's spec, every call. The frozen level belongs to
        # the model it was classified against, and mid-turn the model can change
        # under it — by the user's switch, or by the loop's resolver falling back
        # to the run's snapshot. Applying the stored level blind would send a rung
        # the current model may not have (review F9).
        effort = request.effort_override or self._effort_for(request.model)
        # The harness loop steps the effort down one rung when a reasoning
        # model spends its whole output budget thinking and produces nothing
        # (empty ``length`` truncation); that retreat rides on the request as
        # ``effort_ceiling``. The frozen override holds a classification
        # steady — it must not raise the retry back to the rung that just
        # produced silence.
        ceiling = request.effort_ceiling
        ladder = request.model.reasoning_efforts
        if effort is not None and ceiling is not None and ceiling in ladder and effort in ladder:
            if ladder.index(effort) > ladder.index(ceiling):
                effort = ceiling
        if effort is not None:
            # A bare ``model_copy``, deliberately NOT ``ChatRequest.with_model``:
            # this is the per-turn EFFORT fit, so the model is unchanged, the
            # published ceiling the bound was derived from cannot have moved
            # and there is nothing to re-derive. ``with_model`` exists for a
            # request aimed at a DIFFERENT spec -- the failover hops, which all
            # route through it (review R2-n2). If the bound ever becomes
            # effort-aware, this is the second site that has to change with
            # ``with_model`` and the validator (review R2-n3).
            request = request.model_copy(
                update={"model": request.model.model_copy(update={"reasoning_effort": effort})}
            )

        if self._cache_lineage_id and request.prompt_cache_key is None:
            # The transcript directory name is stable for the session, so
            # reusing it helps related turns find reusable cached prefixes without
            # coupling the harness loop to session storage. For a FORK this is
            # the PARENT's id (see ``_cache_lineage_id``): the fork replays a
            # byte-identical transcript, so it really is the same prefix, and a
            # routing/stickiness hint is exactly what should follow it. Without
            # the inheritance a fork's first request routes as a fresh prefix —
            # the same class of regression measured when this key was stripped
            # entirely. It remains a routing hint, never a cache-hit guarantee.
            #
            # Only the OpenAI-shaped wire reads this key
            # (``OpenAICompatClient._build_responses_body``); Anthropic keys its
            # cache on prefix CONTENT, so a fork hits there on byte-identity
            # alone and is unaffected either way.
            request = request.model_copy(update={"prompt_cache_key": self._cache_lineage_id})

        request = self._apply_cache_affinity(request)
        update_boundary = getattr(self._auth_store, "update_account_request", None)
        if boundary is not None and callable(update_boundary):
            from local_operator.providers.account_affinity import endpoint_mode_resolver

            # Snapshot the SAME fitted client factory's actual API decision for
            # preflight. This constructs no request/refresh; a capability flag
            # cannot tell an explicitly selected Chat route from Responses.
            mode_client = self._client_for(request.model)
            update_boundary(
                self._session_id,
                boundary,
                request,
                endpoint_mode=endpoint_mode_resolver(mode_client, request),
            )

        # Helpers may run before the user's first generation. They inherit the
        # established hard-fallback route but must not spend the user-message
        # boundary (which owns quota recovery and auto-effort classification).
        #
        # A recovery re-ask (``same_route_retry``) skips this preflight ON
        # PURPOSE: its job here is to BLOCK a credential and activate a
        # fallback route for the session, which is exactly the route REWRITE
        # a recovery must never perform -- it goes back to the machine that
        # served the failed turn. Nothing is bypassed by skipping it: the
        # account's quota and auth constraints still land on the single wire
        # attempt below (``stream_with_failover`` runs it with retry off, so
        # no rotation, no chain), and an exhausted or disabled pinned route
        # therefore stops the recovery with that failure as its reason
        # instead of re-pointing the call at another credential or model.
        if request.purpose == "turn":
            self._primary_spec = request.model
            self._ensure_recovery_probe()
            # Conversation turns only: an aside, a compaction summary or a
            # helper carries a different prompt, so comparing it with the
            # turn chain would report a break that is by design. Isolated
            # decoration returned above and never reaches here.
            request = request.model_copy(
                update={
                    "cache_diagnostics": True,
                    "cache_diagnostics_previous_id": self._cache_diagnostics_previous_id,
                    "cache_diagnostics_chain": self._cache_diagnostics_chain,
                }
            )
            self._note_cache_prefix(request)
        if request.purpose == "turn" and not request.same_route_retry:
            self._arm_midturn_reprobe()
            self._in_stream_call_preflight = True
            try:
                await self.preflight_usage(request.model)
            finally:
                self._in_stream_call_preflight = False
        current_credential_id = (
            self._auth_store.session_credential_id(request.model.provider, self._session_id)
            if request.cache_diagnostics_previous_id is not None
            and self._cache_diagnostics_credential_id is not None
            else None
        )
        if (
            current_credential_id is not None
            and current_credential_id != self._cache_diagnostics_credential_id
        ):
            # Checked AFTER the preflight, which is what may have moved the
            # session to another account. The previous response lives in the
            # old account's fingerprint store, so comparing against it can only
            # answer ``previous_message_not_found``; restart the chain so this
            # call records ``baseline``, which is what it is.
            #
            # An UNSET sticky (``None``: a released pin, a rotation that cleared
            # it) is "unknown", not "switched": the next resolve usually lands
            # on the same account, and dropping a live chain there loses a real
            # comparison, so only a known different credential resets it.
            self._cache_diagnostics_previous_id = None
            self._cache_diagnostics_credential_id = None
            request = request.model_copy(update={"cache_diagnostics_previous_id": None})
        # The binding boundary (``_note_serving_binding``): after the preflight
        # above has settled and pinned the session's credential, note it for the
        # recorder. Outside the purpose gate on purpose — a helper's request is
        # served on the same credential, and the note is an in-process read that
        # reports nothing when the account has not changed.
        self._note_serving_binding(request.model)
        async for event in self._account_recording(
            request,
            stream_with_failover(
                request,
                self._auth_store,
                self._settings,
                self._client_for,
                signal=signal,
                session_id=self._session_id,
                route_state=self._route_state,
            ),
            admission,
            gap_was_long=gap_was_long,
            previously_latched_long_gap=previously_latched_long_gap,
        ):
            usage = getattr(event, "usage", None)
            if tracks_context and usage is not None:
                self._context_tracker.record(binding.measured if binding else measured, usage)
            if (
                request.cache_diagnostics
                and isinstance(event, StreamStartEvent)
                and event.cache_miss_type is not None
                and event.response_id
            ):
                # Only a DIAGNOSED response advances the chain: the API stores
                # a fingerprint only for requests that opted in, so a fallback
                # turn served elsewhere (or with the latch off) would name an id
                # the comparison cannot find. The latest attempt supersedes,
                # exactly as ``StreamStartEvent`` documents for retries.
                # Advanced on ``message_start`` rather than at stream end on
                # purpose: the API fingerprints the REQUEST when it accepts
                # it, so even a stream that dies afterwards left a comparable
                # entry, and the worst case is a benign
                # ``previous_message_not_found`` on the next turn.
                self._cache_diagnostics_previous_id = event.response_id
                # The resolve that served this response re-pinned the session
                # to its credential, so the sticky names the account holding
                # the fingerprint (read once per diagnosed response).
                self._cache_diagnostics_credential_id = self._auth_store.session_credential_id(
                    request.model.provider, self._session_id
                )
            if request.cache_diagnostics and isinstance(event, StreamStartEvent):
                self._note_cache_start(event)
            elif request.cache_diagnostics and isinstance(event, StreamEndEvent):
                # Google diagnoses on the END: its start carries no id and no
                # comparison (providers/clients.py), and the local prefix
                # verdict is only known once usageMetadata has arrived. A
                # diagnosed end is therefore this provider's acceptance
                # signal, exactly as a diagnosed start is Anthropic's.
                self._note_cache_end(event)
            if (
                request.cache_diagnostics
                and usage is not None
                and self._cache_diagnostics_previous_id
            ):
                # The chain's position travels on the turn's usage so the
                # transcript can persist it and a RESUME can continue the chain
                # (``seed_cache_diagnostics``; PR #2984 QA Q1). The chain value
                # rather than this response's own id: on a turn served by an
                # undiagnosed fallback the chain did not advance, and the row
                # must say what the NEXT turn would have compared against.
                stamp_cache_diagnostics_id(usage, self._cache_diagnostics_previous_id)
            yield event

    @property
    def child_model_requests_in_flight(self) -> bool:
        """Whether any forked child stream is currently awaiting a provider.

        This O(1) read is intended for a parent runtime's watchdog probe. It is
        deliberately narrower than child-job liveness: a child counts only while
        its provider stream is active, so a hung child outside that request is
        not made immune to the parent watchdog.
        """
        return self._descendant_request_counter.count > 0

    def _account_recording(
        self,
        request: ChatRequest,
        stream: AsyncIterator[StreamEvent],
        admission: tuple[str, AsyncExitStack] | None,
        *,
        signal: AbortSignal | None = None,
        gap_was_long: bool = False,
        previously_latched_long_gap: bool = False,
    ) -> AsyncGenerator[StreamEvent, None]:
        # ``signal`` lets the recorder classify an aborted evidence companion
        # as "aborted" (matching its durable receipt) on either path.
        if admission is None:
            return self._record_stream(
                request,
                stream,
                signal=signal,
                gap_was_long=gap_was_long,
                previously_latched_long_gap=previously_latched_long_gap,
            )
        request_id, exit_stack = admission
        recorder = self._record_stream(
            request,
            stream,
            request_id=request_id,
            signal=signal,
            gap_was_long=gap_was_long,
            previously_latched_long_gap=previously_latched_long_gap,
        )
        # If the consumer closes at a yield, settle the existing observation
        # before the cleanup callback checks for a missing final. Also close
        # the upstream iterator on this owned path rather than relying on GC.
        close = getattr(stream, "aclose", None)
        if close is not None:
            exit_stack.push_async_callback(close)
        exit_stack.push_async_callback(recorder.aclose)
        return recorder

    async def _record_stream(
        self,
        request: ChatRequest,
        stream: AsyncIterator[StreamEvent],
        *,
        request_id: str | None = None,
        signal: AbortSignal | None = None,
        gap_was_long: bool = False,
        previously_latched_long_gap: bool = False,
    ) -> AsyncGenerator[StreamEvent, None]:
        """Forward a provider stream unchanged, then record its usage analytics.

        Why the recording lives HERE, wrapping the one place every provider
        call already funnels through: this method sees both the ``ChatRequest``
        (system blocks, tools, messages — the component breakdown) and the
        final ``Usage`` (authoritative provider counts), for turns, tool loops,
        compaction summaries, auto-naming, and every subagent, with no per-call
        wiring anywhere else. A universal view falls out of one wrapper.

        Latency contract: recording happens ONLY after the stream is fully
        consumed (``async for`` completes), so it adds nothing to the response
        the caller is awaiting. TWO pieces of event-loop work happen up front,
        into a scalar snapshot, because the transcript mutates the messages
        after the call returns: reading the request's component character
        lengths, and the canonical context digest
        (:func:`local_operator.analytics.request_fingerprint` — JSON
        canonicalisation plus one sha256). Tokenising, apportioning, and the
        SQLite write all happen on the recorder's background thread. Everything
        is wrapped so a failure in analytics can never break a turn.

        The digest's cost is MEASURED, not assumed: at the 291k-token scale
        (1.16 MB of context) it is 3.5 ms of event-loop time per call and 2.4 MB
        of peak Python allocation — bounded, linear in the context, and accepted
        deliberately rather than moved off the loop. Deferring it to the writer
        thread would be the worse trade it looks like a fix for: the transcript
        is mutated after this returns, so a later read would fingerprint a
        DIFFERENT context and the column would quietly stop describing what was
        sent.
        """
        started_at = time.monotonic()
        # An admitted request's id is the spend gate's; otherwise an evidence
        # companion's pre-assigned id keeps its durable receipt and this
        # ledger row on the same request.
        request_id = request_id or request._auxiliary_request_id or uuid.uuid4().hex
        # Resolved ONCE here, at request start (see
        # ``_request_observation_target``): the ordinary path pays two
        # attribute reads and a ``None`` check per REQUEST, never per delta.
        observation_target = self._request_observation_target()
        first_token_at: float | None = None
        # Stream start to the model's first REASONING fragment. Recorded
        # alongside ``ttft_ms`` rather than folded into it: they are two
        # different waits on the same call -- first thing the model SAID versus
        # the first thing the user could SEE -- and before the harness rendered
        # reasoning at all, the second one was invisible to the ledger as well as
        # to the operator. Same clock and same origin as ``ttft_ms``, so the two
        # are directly comparable and the reasoning gap is a subtraction.
        first_reasoning_at: float | None = None
        # The DECODE WINDOW: the first and last output delta of any kind, and
        # how many there were. Opened at the first delta and closed at the
        # LAST, deliberately not at the stream end: ``duration_ms`` runs to the
        # end of the loop, which carries the finish frame, the usage frame and
        # any consumer backpressure, so a window derived from it measures a
        # request rather than a generation. The trade that makes is stated
        # rather than hidden: this window is narrower than DeepSeek Harness's
        # step-end boundary by the gap between the final delta and the step-end
        # frame, which is not decodable output, so the rate is a slight
        # over-estimate against DSH's and the two are not bit-identical
        # definitions.
        #
        # These are four scalars and one int: no list, no dict, no lock. The
        # loop reads the clock at most once per output delta (the first text
        # delta's pre-existing ``ttft_ms`` read is the only second one, and the
        # first-delta branch reuses ``last_output_at`` for ``first_output_at``
        # rather than taking another).
        output_deltas = 0
        first_output_at: float | None = None
        last_output_at: float | None = None
        outcome = "incomplete"
        # Anthropic cache diagnostics from the LATEST ``StreamStartEvent``
        # (a retried attempt supersedes an abandoned one); ``""`` = undiagnosed.
        cache_miss_type = ""
        cache_missed_tokens = 0
        # Snapshot char lengths BEFORE streaming: cheap (string length reads,
        # sub-millisecond even on a very large context) and safe to hand a
        # background thread, unlike the live message objects.
        try:
            from local_operator.analytics import (
                request_fingerprint,
                snapshot_component_chars,
            )

            component_chars = snapshot_component_chars(request)
            # Beside the component lengths and for the same reason: both are read
            # off the composed request at ONE site per call, before the stream
            # hands anything back, so the record describes the context that was
            # actually sent. The transcript mutates afterwards, which is why this
            # cannot be recomputed later -- and why the digest is the only
            # surviving evidence of what the model was given.
            prompt_hash, message_count = request_fingerprint(request)
        except Exception:  # noqa: BLE001 — analytics must never break a turn
            component_chars = {}
            prompt_hash, message_count = "", 0

        final_usage: Usage | None = None
        upstream_host: str | None = None
        #: The model the upstream says actually served this call, from
        #: ``StreamEndEvent.served_model``. Kept beside the upstream host and for
        #: the same reason: the request names the ROUTE this harness asked for, so
        #: without this the ledger cannot say which family answered.
        served_model = ""
        ok = True
        counted_child_request = self._counts_as_child_request
        if counted_child_request:
            # This is immediately before the first provider-stream await. The
            # child wrapper's finally also runs on early close, failure, and
            # cancellation, keeping concurrent/nested requests balanced.
            self._descendant_request_counter.begin()
        # Routing needs an attributable interval, unlike analytics' existing
        # client-drained first-to-last window. Time ONLY each upstream __anext__:
        # a yield suspends this generator while subscribers/renderers process it,
        # and charging that consumer time to the host can retire fast hosts (C1).
        # Keep the off path untimed; the opt-in path adds two monotonic reads per
        # upstream event and scalar accumulation, no per-event wrapper/container.
        # Measured at this real funnel (30 interleaved CPU-time slope waves,
        # 100 vs 3000 prebuilt output events): opt-in adds 166.8 ns/output delta
        # against the old estimator (~0.83 ms/5000 deltas); off adds 51.9 ns.
        # A counting clock confirms 1 -> 3 reads/output delta only when enabled.
        # These are local microbenchmark conditions, not a zero-work claim.
        measure_host_speed = _openrouter_retire_below_tps(
            getattr(self, "_settings", None)
        ) > 0 and self._affinity_enabled(request)
        provider_wait_s = 0.0
        provider_decode_s = 0.0
        provider_output_started = False
        try:
            # Iterator acquisition is injectable and can itself raise (C3).
            # Protect it too, so child-work accounting and final bookkeeping
            # unwind before the exception propagates, just as for anext failures.
            upstream = stream.__aiter__()
            while True:
                wait_started = time.monotonic() if measure_host_speed else 0.0
                try:
                    event = await anext(upstream)
                except StopAsyncIteration:
                    break
                if measure_host_speed:
                    provider_wait_s += max(0.0, time.monotonic() - wait_started)
                # ONE ``getattr`` for the event type, and it is an ADDITION to
                # this loop rather than a saving — measured, not assumed
                # (``scripts/bench_tps_overhead.py``, interleaved A/B below).
                # The two stamps this dispatch replaces were
                # ``first_token_at is None and getattr(...)``, so they
                # SHORT-CIRCUITED to zero lookups per event once their stamp was
                # set; the decode window cannot do that, because knowing which
                # events are output deltas is the whole measurement. So per
                # event this adds one pydantic field read plus one frozenset
                # membership test, and per OUTPUT delta it adds exactly one
                # ``time.monotonic()`` on top (counted: 1.0006 clock reads per
                # delta, against 0.0008 before). Measured cost: +215 ns/event
                # (best-of-600 slope, 500 -> 5 000 deltas), which is ~1 ms on a
                # 5 000-delta turn against a generation measured in seconds. No
                # allocation, no lock, no I/O in the delta branch.
                event_type = getattr(event, "type", "")
                if measure_host_speed and event_type in _OUTPUT_DELTA_TYPES:
                    # Exclude queue/prefill before the FIRST output, and waits
                    # after the LAST output (usage/end trailers). Non-output
                    # events BETWEEN output deltas still belong to the interval.
                    if provider_output_started:
                        provider_decode_s += provider_wait_s
                    provider_output_started = True
                    provider_wait_s = 0.0
                if event_type == "reasoning_delta":
                    # Matched on the event's own type string, exactly as
                    # ``ttft_ms`` matches its two below: this wrapper is written
                    # against the provider stream contract, and importing the
                    # wire classes here to isinstance them is what the existing
                    # line deliberately avoids.
                    #
                    # The clock is read ONLY when this is the first reasoning
                    # fragment; the decode window's own read below then reuses
                    # it, so a reasoning delta costs exactly one
                    # ``time.monotonic()``.
                    now = time.monotonic() if first_reasoning_at is None else None
                    if now is not None:
                        first_reasoning_at = now
                    output_deltas += 1
                    last_output_at = now or time.monotonic()
                    if first_output_at is None:
                        first_output_at = last_output_at
                elif event_type in _OUTPUT_DELTA_TYPES:
                    if first_token_at is None:
                        first_token_at = time.monotonic()
                    output_deltas += 1
                    last_output_at = time.monotonic()
                    if first_output_at is None:
                        first_output_at = last_output_at
                usage = getattr(event, "usage", None)
                if usage is not None:
                    final_usage = usage
                    # Stamped HERE, before the event is yielded, so the session's
                    # ``on_usage`` and everything it builds can read the window.
                    _stamp_decode_window(
                        usage,
                        first_output_at=first_output_at,
                        last_output_at=last_output_at,
                        output_deltas=output_deltas,
                    )
                if event_type == "start":
                    cache_miss_type = getattr(event, "cache_miss_type", None) or ""
                    cache_missed_tokens = int(getattr(event, "cache_missed_tokens", 0) or 0)
                elif event_type == "end" and not cache_miss_type:
                    # Gemini reports its cache read only at stream end. Keep a
                    # start-frame diagnosis (Anthropic's contract) authoritative.
                    cache_miss_type = getattr(event, "cache_miss_type", None) or ""
                    cache_missed_tokens = int(getattr(event, "cache_missed_tokens", 0) or 0)
                stop_reason = getattr(event, "stop_reason", None)
                if stop_reason is not None:
                    outcome = str(stop_reason)
                if stop_reason in ("error", "aborted") or getattr(event, "error", None):
                    ok = False
                served = getattr(event, "served_provider", None)
                if served:
                    # The aggregator upstream HOST, kept for the observation
                    # separately from the hosting provider: the two are
                    # different facts (a host vs a route), and the failover
                    # re-pin logic below reads the same frame for its own
                    # purpose. One truthy check per event on a value already
                    # read -- captured unconditionally so an aborted/errored
                    # end frame still names the host that was contacted.
                    upstream_host = str(served)
                served_vendor_model = getattr(event, "served_model", None)
                if served_vendor_model:
                    # Same frame and the same rule as the host above: captured even
                    # on an errored or aborted end, because who answered is a fact
                    # about the attempt and the ledger records failed calls too.
                    # Never derived from the request's model id -- that is the
                    # route, not the checkpoint that served it.
                    served_model = str(served_vendor_model)
                if served and stop_reason is not None and stop_reason not in ("error", "aborted"):
                    # Re-pin IMMEDIATELY when the served host differs from the
                    # current pin, with no hysteresis: that host is the one
                    # that now holds this conversation's prefix, while the old
                    # host's entry is already decaying (OpenRouter documents a
                    # ~10-minute sticky expiry, and DeepSeek needs a full
                    # prefix match from token 0). Keeping the older pin would
                    # aim at the colder cache.
                    #
                    # Only on a SUCCESSFUL end: a host that errored or was
                    # aborted mid-stream did not necessarily ingest the prefix.
                    # Wrapped because a routing optimisation must never be able
                    # to break a turn — the same contract as the analytics
                    # recording this loop already does.
                    try:
                        if not request.isolated and self._affinity_enabled(request):
                            event_usage = getattr(event, "usage", None) or final_usage
                            # Key on the model that ACTUALLY served, not the
                            # one the request named (review round 1, major-1).
                            # ``stream_with_failover`` rewrites the request to
                            # a fallback and stamps the serving spec onto
                            # ``Usage.model_id`` for exactly this bug class
                            # (see ``failover._stamped``): reading
                            # ``request.model`` here filed the pin under the
                            # PRIMARY while the host it names belongs to the
                            # fallback, so the primary was later asked for a
                            # host that never served it and the fallback's own
                            # cache evidence was lost. ``None`` means "not
                            # stamped" \u2014 a primary success or a direct call \u2014
                            # and then the request is the honest answer.
                            served_model_id = (
                                getattr(event_usage, "model_id", None) or request.model.model_id
                            )
                            # Score BEFORE re-pinning: the judgement is about
                            # the host this request ASKED for, and the pin is
                            # about to be overwritten with the host that
                            # answered.
                            self._score_cache_affinity(
                                request,
                                str(served),
                                event_usage,
                                now=time.monotonic(),
                                model_id=served_model_id,
                            )
                            # Speed is judged on every served turn, not only the
                            # one we pinned: a host's decode rate is the same
                            # whether or not we asked for it by name. Routing
                            # uses upstream-await time only; analytics above keeps
                            # its existing client-observed wall interval (C1).
                            slow_notices = []
                            if measure_host_speed:
                                slow_notices = self._score_host_decode_rate(
                                    request,
                                    str(served),
                                    event_usage,
                                    decode_us=max(0, int(provider_decode_s * 1_000_000)),
                                    output_deltas=output_deltas,
                                    now=time.monotonic(),
                                    model_id=served_model_id,
                                )
                            if str(served) not in self._provider_retired.get(
                                served_model_id, ()
                            ) and str(served) not in self._provider_slow_released.get(
                                served_model_id, ()
                            ):
                                self._provider_affinity[served_model_id] = str(served)
                            for text in slow_notices:
                                await self._notice(text, "info")
                    except Exception:  # noqa: BLE001 — routing hints never break a turn
                        pass
                yield event
        except BaseException as exc:
            ok = False
            # Store only the exception class, never a message containing a URL,
            # prompt fragment, or credential-bearing provider diagnostic.
            outcome = type(exc).__name__
            raise
        finally:
            if (
                request._evidence_binding is not None
                and request._evidence_binding.expected is not None
                and (outcome == "CancelledError" or (signal is not None and signal.aborted))
            ):
                # The companion's durable receipt calls both cancellation
                # paths aborted; keep the observer and ledger on that outcome.
                ok, outcome = False, "aborted"
            if counted_child_request:
                # Stop representing provider work before the separate analytics
                # handoff; that bookkeeping must not widen the in-flight window.
                self._descendant_request_counter.end()
            # In a ``finally`` so an aborted/failed stream (which still cost
            # input tokens) is recorded too — best-effort and never raising.
            ledger_window_us = (
                max(0, int((last_output_at - first_output_at) * 1_000_000))
                if first_output_at is not None and last_output_at is not None
                else 0
            )
            if final_usage is not None:
                # RE-STAMP, with the COMPLETE window, and this is not belt-and-
                # braces: the event-time stamp closes the window at the last delta
                # the seam had seen when the USAGE FRAME arrived, and a provider
                # may send usage before its final deltas (`text → usage →
                # tool_call_delta…` is an ordinary shape, since tool-call argument
                # deltas count as output). Measured, those two moments disagreed by
                # 3.6x on that shape, and the early value was `None` when usage
                # arrived after a single delta — i.e. the band would have
                # contradicted the ledger about the same call, which is the one
                # invariant §9.3 states. Free to fix: the window rides a PRIVATE
                # attribute, so re-writing it costs the wire nothing, and the
                # event-time value stays as a provisional reading for anything
                # that looked mid-stream. Readers that come later — the frame's own
                # refresh, the turn observer — see this complete one.
                _stamp_decode_window(
                    final_usage,
                    first_output_at=first_output_at,
                    last_output_at=last_output_at,
                    output_deltas=output_deltas,
                )
            # A CONSUMER CUT (the loop's degeneration guard) arrives with no
            # final usage: the provider's usage frame never came. Book it as an
            # ESTIMATE rather than as unknown spend -- see
            # ``_estimate_consumer_cut_usage`` for the estimator and its labels.
            # Only when the consumer actually marked a cut: an ordinary abort or
            # failure keeps today's honest "unknown".
            cut = request.consumer_cut
            cut_chars = cut.output_chars if cut is not None else None
            usage_estimated = cut_chars is not None
            if cut is not None and cut_chars is not None:
                final_usage = _estimate_consumer_cut_usage(
                    request, final_usage, cut_chars=cut_chars
                )
                cut.estimated_usage = final_usage
            duration_ms = (time.monotonic() - started_at) * 1000
            # Lazy, like this file's other ``anthropic_cache_ttl`` reads: a
            # module-dict lookup once per request, never per delta.
            from local_operator.providers.anthropic_cache_ttl import (
                SUBAGENT_LONG_CALL_1H_THRESHOLD_S,
            )

            if (
                ok
                and request.purpose == "turn"
                and not request.isolated
                and duration_ms >= SUBAGENT_LONG_CALL_1H_THRESHOLD_S * 1000
            ):
                # Request start to stream end, the clock the ledger records, and
                # the one that matters: the 5m TTL was refreshed at the start, so
                # this is how long the prefix has already been ageing. Completed
                # turns only; the policy reads it for subagents alone. The span
                # also covers failed failover attempts and their backoff before
                # the serving one; that is accepted because it can only arm
                # early (paying the 1h premium, never losing a cache), and the
                # prefix's write already started ageing at the first attempt.
                self._had_long_call = True
            last_turn_started = getattr(self, "_last_turn_started", None)
            if (
                ok
                and outcome != "incomplete"
                and request.purpose == "cache_keepalive"
                and not request.isolated
                and not usage_estimated
                and final_usage is not None
                and _is_warm_keepalive_cache_hit(final_usage, request.model.provider)
                and (last_turn_started is None or started_at > last_turn_started)
            ):
                # A completed, non-isolated keep-alive with a provider-reported
                # warm cache hit (>= 50% of prompt context read from cache,
                # matching ``Session._in_turn_keepalive_loop`` and
                # ``Session._cache_keepalive_fire``) proves the provider
                # refreshed this conversation's own prompt-cache entry at
                # ``started_at``. Advance the automation gap anchor so a long
                # tool call kept warm by keep-alive pings does not falsely trip
                # ``_had_long_gap`` and trigger a cold 5m -> 1h promotion on
                # the next turn. Failed, incomplete, aborted, cold-miss, or
                # partial ``stable_head``-only (< 50% read) pings leave
                # ``_last_turn_started`` untouched so a genuine expiry still
                # flips ``_had_long_gap``.
                self._last_turn_started = started_at
            if (
                ok
                and outcome != "incomplete"
                and request.purpose == "turn"
                and not request.isolated
                and not usage_estimated
                and final_usage is not None
            ):
                prompt_tokens = _usage_prompt_tokens(final_usage, request.model.provider)
                if prompt_tokens > 0:
                    from local_operator.providers.anthropic_cache_ttl import (
                        AUTOMATION_LONG_GAP_MIN_CONTEXT_TOKENS,
                        update_automation_long_gap,
                    )

                    # Bare ``SessionStreamFn.__new__`` test stubs omit ``__init__``
                    # attributes such as ``_settings`` / ``_had_long_gap`` /
                    # ``_warm_5m_streak``; read defensively so recorder tests
                    # exercising ``_record_stream`` directly never raise.
                    configured_min = _anthropic_cache_ttl_1h_min_context_tokens(
                        getattr(self, "_settings", None)
                    )
                    min_context = (
                        configured_min
                        if configured_min > 0
                        else AUTOMATION_LONG_GAP_MIN_CONTEXT_TOKENS
                    )
                    self._had_long_gap, self._warm_5m_streak = update_automation_long_gap(
                        had_long_gap=bool(getattr(self, "_had_long_gap", False)),
                        previously_latched=previously_latched_long_gap,
                        gap_was_long=gap_was_long,
                        warm_5m_streak=int(getattr(self, "_warm_5m_streak", 0)),
                        prompt_tokens=prompt_tokens,
                        cache_read_tokens=int(final_usage.cache_read_tokens or 0),
                        warm_cache_hit=_is_warm_keepalive_cache_hit(
                            final_usage, request.model.provider
                        ),
                        min_context_tokens=min_context,
                    )
            self._record_usage(
                request,
                component_chars,
                final_usage or Usage(),
                ok and outcome != "incomplete",
                request_id=request_id,
                duration_ms=duration_ms,
                ttft_ms=(
                    (first_token_at - started_at) * 1000 if first_token_at is not None else -1
                ),
                first_reasoning_ms=(
                    (first_reasoning_at - started_at) * 1000
                    if first_reasoning_at is not None
                    else -1
                ),
                outcome=outcome,
                # An estimate is NOT a provider report: the ledger's
                # ``usage_reported`` column stays honest, and ``usage_estimated``
                # is what lets the writer price the estimated tokens anyway.
                usage_reported=final_usage is not None and not usage_estimated,
                usage_estimated=usage_estimated,
                # The decode window, closed here rather than inside the loop:
                # ``first_output_at is None`` means the stream produced no
                # output deltas at all, which is "no window" (0 microseconds),
                # not a zero-length one.
                decode_us=ledger_window_us,
                output_deltas=output_deltas,
                cache_miss_type=cache_miss_type,
                cache_missed_tokens=cache_missed_tokens,
                cache_first_divergence=self._cache_first_divergence,
                served_model=served_model,
                message_count=message_count,
                prompt_hash=prompt_hash,
            )
            # The observation rides AFTER the analytics ledger, alongside it in
            # the same ``finally``: same facts, ONE clock read (``duration_ms``
            # above) shared so the two records cannot disagree, and the whole
            # block skipped -- before any allocation -- when nobody subscribed.
            if observation_target is not None:
                self._notify_request_final(
                    observation_target,
                    request_id=request_id,
                    request=request,
                    usage=final_usage,
                    upstream_host=upstream_host,
                    ok=ok and outcome != "incomplete",
                    outcome=outcome,
                    duration_ms=duration_ms,
                    usage_estimated=usage_estimated,
                )

    def _record_usage(
        self,
        request: ChatRequest,
        component_chars: dict[str, int],
        usage: Usage,
        ok: bool,
        *,
        request_id: str = "",
        duration_ms: float = -1,
        ttft_ms: float = -1,
        first_reasoning_ms: float = -1,
        outcome: str = "unknown",
        usage_reported: bool = True,
        decode_us: int = 0,
        output_deltas: int = 0,
        cache_miss_type: str = "",
        cache_missed_tokens: int = 0,
        cache_first_divergence: str = "",
        usage_estimated: bool = False,
        served_model: str = "",
        message_count: int = 0,
        prompt_hash: str = "",
    ) -> None:
        """Enqueue one call sample. Off the hot path; never raises.

        ``served_model``/``message_count``/``prompt_hash`` describe what the
        provider served and what it was given; all three default to the schema's
        "not recorded" values so a caller that does not know them stays honest
        rather than inventing a claim (see ``CallSnapshot``).

        ``usage_estimated`` marks ``usage`` as the harness's estimate for a call
        the consumer cut (``_estimate_consumer_cut_usage``): it is priced by the
        background writer like any tokens-only call, but its basis is recorded
        as ``estimated`` and ``usage_reported`` stays False, so no reader can
        mistake it for a provider receipt.
        """
        self._log_cache_break(
            usage,
            cache_miss_type,
            cache_missed_tokens,
            provider=request.model.provider,
            first_divergence=cache_first_divergence,
        )
        try:
            import time as _time

            from local_operator.analytics import CallSnapshot, record_call

            # THE ELIGIBILITY PREDICATE, decided once here and deliberately not
            # in the stream loop: ``output_tokens`` is only known from
            # ``final_usage``, which arrives at the end.
            #
            #   * ``decode_us > 0`` — a window must have been measured. A
            #     one-delta call's window is ~0 and its implied rate is absurd
            #     (the whole answer lands in the trailing chunk), which is how a
            #     naive ``output/duration`` headline reaches four figures.
            #   * ``output_deltas >= 2`` — the same exclusion stated as the
            #     property that makes a window meaningful, and the reason a
            #     non-streaming provider's one-frame answer is counted as
            #     EXCLUDED rather than averaged in.
            #   * ``output_tokens > 0`` — nothing was generated, so there is no
            #     rate to report.
            #
            # ``ok`` is NOT tested, and that is load-bearing rather than an
            # oversight (Risk 8): an aborted or failed call's measured
            # generation is a real measurement, and dropping exactly the slow
            # calls would bias every rate upward.
            #
            # Numerator and denominator cover the SAME calls: ``decode_tokens``
            # is the eligible calls' output, never ``SUM(output_tokens)`` over
            # all of them — dividing one population by the other inflates the
            # rate. ``decode_calls`` counts the contributing calls so a report
            # can state its coverage instead of implying it.
            measured_us, measured_tokens, measured_calls = _decode_measure(
                decode_us=decode_us,
                output_deltas=output_deltas,
                output_tokens=int(usage.output_tokens),
            )

            # Cost is NOT priced here (review C1). The snapshot carries the
            # provider, model id, and every token count, which is everything
            # ``cost_for_usage`` needs — so the pricing (including the
            # ``resolve_model_info`` lookup, which can block for seconds on a
            # COLD memo: a TTL rollover, an lru_cache eviction, or a subagent on
            # a registry-unknown model override) runs on the recorder's
            # background thread, next to the SQLite write, and never on the event
            # loop this turn is unwinding on. The same hazard ``subagent_panel``
            # deliberately takes off-thread. It is still the SAME
            # ``cost_for_usage`` the status band uses, so the analytics dollar
            # total cannot disagree with the live band.
            # Serving identity comes off the usage event the failover layer
            # stamped from the on-the-wire request. Falling back to
            # ``request.model`` would reintroduce the bug this exists to
            # close: after a primary→fallback walk the original ChatRequest
            # still names the session primary, so every Grok call was stored
            # as anthropic and priced at Opus rates. Isolated/naming calls
            # disable ``route_state``, so that pin is not an honest source
            # either. Unstamped usage (a test drain, a client that never
            # went through failover) still has ``request.model``.
            serving_provider = getattr(usage, "provider", None) or request.model.provider
            serving_model = getattr(usage, "model_id", None) or request.model.model_id
            from local_operator.providers.registry import credential_provider_id
            from local_operator.session.spend import inference_billing_labels

            # Prefer the credential-stamped relationship while retaining raw-id
            # defaults for direct/old streams. Canonicalizing the provider first
            # would erase login-flavour provenance on those unstamped calls.
            billing_basis, cost_source = inference_billing_labels(
                str(serving_provider or ""), getattr(usage, "usd_cost", None)
            )
            from local_operator.session.channel_spend import BASIS_VALUES

            stamped_basis = getattr(usage, "billing_basis", None)
            if stamped_basis in BASIS_VALUES:
                billing_basis = stamped_basis
                # The final payment relationship owns the source too. In
                # particular, an OpenAI key overrides the old plan default,
                # so its receipt must not keep the plan's catalogue label.
                if billing_basis == "billed":
                    cost_source = (
                        "provider_reported"
                        if getattr(usage, "usd_cost", None) is not None
                        else "catalogue"
                    )
                elif billing_basis == "not_tracked":
                    cost_source = "none"
                else:
                    cost_source = "catalogue"

            # Login flavours (``xai-oauth``, ``openai-device``) are the same
            # billable provider as their storage id. Canonicalize at record
            # time so By-provider does not split one vendor into two rows.
            serving_provider = credential_provider_id(serving_provider)
            context_tokens = usage.context_tokens
            if not context_tokens:
                # Use the serving wire's convention even when an adapter omits
                # context_tokens. OpenAI/Gemini input already includes caches;
                # only Anthropic's disjoint buckets need adding together.
                context_tokens = usage.input_tokens
                if not _cache_tokens_are_inside_input(serving_provider):
                    context_tokens += usage.cache_read_tokens + usage.cache_write_tokens
            record_call(
                CallSnapshot(
                    ts_ms=int(_time.time() * 1000),
                    session_id=self._session_id or "",
                    provider=serving_provider,
                    model_id=serving_model,
                    input_tokens=int(usage.input_tokens),
                    output_tokens=int(usage.output_tokens),
                    cache_read_tokens=int(usage.cache_read_tokens),
                    cache_write_tokens=int(usage.cache_write_tokens),
                    cache_write_1h_tokens=int(getattr(usage, "cache_write_1h_tokens", 0)),
                    openai_long_context=bool(getattr(usage, "openai_long_context", False)),
                    openai_service_tier=getattr(usage, "openai_service_tier", None),
                    reasoning_tokens=int(getattr(usage, "reasoning_tokens", 0)),
                    context_tokens=int(context_tokens or 0),
                    component_chars=component_chars,
                    ok=ok,
                    usd_cost=getattr(usage, "usd_cost", None),
                    billing_basis=billing_basis,
                    account_ref=getattr(usage, "account_ref", None),
                    cost_source=cost_source,
                    request_id=request_id,
                    parent_session_id=getattr(self, "_parent_session_id", "") or "",
                    purpose=request.purpose,
                    duration_ms=duration_ms,
                    ttft_ms=ttft_ms,
                    first_reasoning_ms=first_reasoning_ms,
                    preparation_ms=request.preparation_ms,
                    outcome=outcome,
                    usage_reported=usage_reported,
                    # A failed request with no usage is unknown spend, not a
                    # known zero-dollar call. Keep it visible without pricing
                    # invented token counts on the background writer. The ONE
                    # exception is a consumer-cut estimate: its tokens are a
                    # documented estimate (basis ``estimated``), and leaving it
                    # unpriced is the "cut calls read as free" gap (review m3).
                    priced=not (usage_reported or usage_estimated),
                    # Ineligible writes 0 to all three, so "no window" is one
                    # value on every surface and the coverage count is what
                    # disambiguates it from a measured zero-length window.
                    decode_us=measured_us,
                    decode_tokens=measured_tokens,
                    decode_calls=measured_calls,
                    cache_miss_type=cache_miss_type,
                    cache_missed_tokens=int(cache_missed_tokens),
                    served_model=served_model,
                    message_count=int(message_count),
                    prompt_hash=prompt_hash,
                )
            )
        except Exception:  # noqa: BLE001 — recording is best-effort
            logger.debug("analytics: usage record failed", exc_info=True)

    def _note_cache_start(self, event: Any) -> None:
        """Commit the in-flight prefix snapshot when a start means ACCEPTANCE.

        THE CONDITION IS THE DIAGNOSIS, NOT ``response_id``. Google's stream
        carries no native response id (see ``StreamStartEvent``), so an earlier
        cut that gated this on one left every Google chain uncommitted: each
        break then read ``first_divergence=-`` because there was never a
        baseline (QA round 2 reproduced it against a warm Google cache).

        ``cache_miss_type is None`` means the request was not diagnosed at all —
        a helper turn, the latch off, or a fallback served without the key — and
        then nothing is committed: the provider stored no fingerprint for it, so
        it cannot be the previous request the next turn is compared against.
        """
        if getattr(event, "cache_miss_type", None) is None:
            return
        self._commit_cache_prefix()

    def _commit_cache_prefix(self) -> None:
        """Settle the in-flight snapshot against an ACCEPTED request."""
        if self._cache_prefix_failed:
            # This request WAS accepted, and its own snapshot is missing: the
            # baseline it would have replaced now describes a non-adjacent
            # request. Drop it so the next comparison answers "-" (no
            # comparison), which is the only true statement left.
            self._cache_prefix_last = None
            self._cache_prefix_failed = False
        elif self._cache_prefix_pending is not None:
            self._cache_prefix_last = self._cache_prefix_pending
        self._cache_prefix_pending = None

    def _note_cache_end(self, event: Any) -> None:
        """Commit the prefix baseline from a DIAGNOSED end (Google's shape).

        Google's ``StreamStartEvent`` carries neither a response id nor a
        diagnosis — the local prefix verdict is computed from ``usageMetadata``
        and rides the END event, which the client emits only after a successful
        non-empty stream. Gating the commit on the start alone left every
        Google chain uncommitted (QA round 3), the same failure the ``response_id``
        gate caused on Anthropic-shaped providers in round 2.
        """
        if getattr(event, "cache_miss_type", None) is None:
            return
        self._commit_cache_prefix()

    def _note_cache_prefix(self, request: ChatRequest) -> None:
        """Compare THIS request's context with the last one the provider ACCEPTED.

        WHY IT IS LOCAL. Anthropic names the SECTION that broke a cached prefix
        (``system_changed``, ``messages_changed``) and charges for the rewrite,
        but never says which block or which message moved. One label therefore
        covers causes with nothing in common — a working directory that flipped,
        a bridge card whose excerpt changed, a tools list that re-rendered — and
        the fleet has already paid for two incidents that had to be diagnosed by
        hand from transcripts. This answers the missing half at the one place
        that holds both requests: the stream function, per chain.

        COST AND SCOPE. The digests cover the whole context, so this runs only
        for a conversation turn that carries ``cache_diagnostics`` — the same
        gate as the provider-side comparison it explains. A helper call, an
        aside or a retry never pays it.

        BEST EFFORT, by contract: a snapshot that raises costs the diagnostic,
        never the turn. Nothing here reads a message's text into the label (see
        :func:`local_operator.analytics.message_kind`), and the snapshot itself
        lives only in this object's memory.
        """
        self._cache_first_divergence = ""
        self._cache_prefix_pending = None
        self._cache_prefix_failed = False
        if not getattr(request, "cache_diagnostics", False):
            return
        try:
            from local_operator.analytics import (
                first_prefix_divergence,
                prefix_sections,
            )

            current = prefix_sections(request)
            self._cache_first_divergence = first_prefix_divergence(self._cache_prefix_last, current)
        except Exception:  # noqa: BLE001 — a diagnostic must never break a turn
            logger.debug("cache prefix snapshot failed", exc_info=True)
            # WHETHER THE OLD BASELINE SURVIVES DEPENDS ON THE ACCEPT (see
            # ``_note_cache_start``): this request's own snapshot is lost, but
            # the provider has not yet said whether it took the request. If it
            # never does, the previous accepted request is still the previous
            # one and the old baseline is the truth (review round 2, R2-3); if
            # it does, that baseline describes a request that is no longer
            # adjacent, so it is dropped there.
            self._cache_prefix_failed = True
            return
        self._cache_prefix_pending = current

    def _log_cache_break(
        self,
        usage: Usage,
        miss_type: str,
        missed_tokens: int,
        *,
        provider: str = "",
        first_divergence: str = "",
    ) -> None:
        """One ``[prompt cache break]`` INFO line for a costly diagnosed break.

        Called once per call from ``_record_usage``, so the line is emitted at
        most once per call. It fires only when the API NAMED a divergence
        (``*_changed``, not the baseline/unchanged/pending states and not
        "no comparison") AND the call actually rewrote a large share of its
        context: a small late-prompt change behind a still-hitting breakpoint
        is the API's documented "rare, low impact" case and would be noise.
        The thresholds mirror the benchmark's break classifier (>= 20k written
        and >= half the context), so log counts and ledger analysis agree.
        Google has no write counter: its local prefix comparison supplies the
        loss, bounded by this call's uncached input (which includes cache reads).
        """
        try:
            from local_operator.providers.clients import (
                ANTHROPIC_CACHE_DIAGNOSIS_NO_BREAK,
                GOOGLE_CACHE_DIAGNOSIS_NO_BREAK,
            )

            if (
                not miss_type
                or miss_type in ANTHROPIC_CACHE_DIAGNOSIS_NO_BREAK
                or miss_type in ("previous_message_not_found", "unavailable")
            ):
                return
            if provider in ("google", "google-vertex"):
                if miss_type in GOOGLE_CACHE_DIAGNOSIS_NO_BREAK:
                    # Includes ``unchanged_block_tail``: a healthy read short
                    # by Google's block granularity is never a break.
                    return
                # Google includes cache reads in input and reports no writes.
                # A large NEW suffix is not a lost cache prefix: require both
                # locally diagnosed loss and actual uncached input to qualify.
                if not (miss_type.endswith("_changed") or miss_type == "evicted_or_rerouted"):
                    return
                context = int(usage.input_tokens)
                uncached = max(0, context - int(usage.cache_read_tokens))
                lost = min(uncached, max(0, missed_tokens))
                if lost < 20_000 or lost * 2 < context:
                    return
                logger.info(
                    "[prompt cache break] session=%s type=%s missed_tokens=%d "
                    "uncached=%d context=%d first_divergence=%s",
                    self._session_id or "-",
                    miss_type,
                    int(missed_tokens),
                    uncached,
                    context,
                    first_divergence or "-",
                )
                return
            # Retain Anthropic's write-based threshold and log format verbatim.
            written = int(usage.cache_write_tokens)
            context = int(usage.input_tokens) + int(usage.cache_read_tokens) + written
            if written < 20_000 or written * 2 < context:
                return
            logger.info(
                "[prompt cache break] session=%s type=%s missed_tokens=%d "
                "cache_write=%d context=%d first_divergence=%s",
                self._session_id or "-",
                miss_type,
                int(missed_tokens),
                written,
                context,
                first_divergence or "-",
            )
        except Exception:  # noqa: BLE001 — telemetry must never break a turn
            logger.debug("cache-break log failed", exc_info=True)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        # Cancel and await any background recovery probe BEFORE releasing or
        # closing the shared HTTP transport so an in-flight probe cannot touch
        # a closed client.
        probe, self._recovery_probe = self._recovery_probe, None
        if probe is not None:
            await probe.aclose()
        bg_task = getattr(self, "_bg_usage_refresh_task", None)
        if bg_task is not None and not bg_task.done():
            bg_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await bg_task
        self._bg_usage_refresh_task = None
        mirror = getattr(self, "_parent_route_mirror", None)
        if callable(mirror):
            try:
                mirror()
            except Exception:  # noqa: BLE001
                logger.debug("child->parent route mirror failed on close", exc_info=True)
        # This stream fn's Google comparison chain can never be used again;
        # evict it now instead of leaving it to the module-level LRU bound.
        from local_operator.providers.clients import forget_google_cache_chain

        forget_google_cache_chain(self._cache_diagnostics_chain)
        self._transport.owners -= 1
        if self._transport.owners == 0:
            await self._http.aclose()
        chain, self._saver_chain = self._saver_chain, None
        if chain is not None:
            # Cancels this conversation's in-flight prefetch; the process-wide
            # Saver client stays open for other sessions.
            try:
                await chain.aclose()
            except Exception:  # noqa: BLE001 — teardown, never fatal
                pass
        if self._usage_cache is not None:
            try:
                self._usage_cache.close()
            except Exception:  # noqa: BLE001 — teardown, never fatal
                self._usage_cache = None
            else:
                self._usage_cache = None


def create_stream_fn(
    auth_store: AuthStore,
    settings: Mapping[str, Any] | None = None,
    *,
    session_id: str | None = None,
    cache_lineage_id: str | None = None,
    wrap_client: Callable[[Any], Any] | None = None,
    http_client: Any | None = None,
    use_auto_effort: bool = True,
) -> SessionStreamFn:
    """Build the ``LoopConfig.stream_fn`` for a session.

    Resolves the API key through ``auth_store`` (7-step cascade + OAuth
    refresh), picks the wire client from the request's ``ModelSpec``, and
    wraps the call in credential-rotation + model-fallback failover.

    ``session_id`` rides into the failover layer so the auth store keeps
    credential selection STICKY per session; without it the store round-robins
    on every resolve and multi-credential providers alternate accounts
    mid-conversation (cold cache prefix, alternating identity headers).

    ``cache_lineage_id`` overrides ONLY the provider cache key, defaulting to
    ``session_id``. A ``/fork`` passes its parent's id so the branch keeps the
    warm prefix it inherited byte-for-byte. It is a separate parameter rather
    than a reused ``session_id`` because the two govern different things:
    credential stickiness must stay scoped to the real session (a fork sharing
    a pinned credential row with its parent would be a genuine bug), while the
    cache key is a routing hint whose whole purpose is to follow an identical
    prefix.

    OMITTING ``session_id`` IS ALLOWED BUT COSTS ATTRIBUTION, so it says so out
    loud. Every call this stream function makes is recorded to the shared
    analytics ledger keyed on the session id, and a missing one records under
    the empty string: the spend is counted in the totals but belongs to no
    session, so ``/analytics`` shows an unattributable bucket that reads like a
    broken session. A one-shot probe or a server-side completion with no session
    of its own should pass a stable descriptive id (``"probe-ask-restraint"``)
    rather than nothing. Debug rather than a warning because this is a
    diagnostic about bookkeeping, not a fault the user can act on mid-call.
    """
    if not session_id:
        logger.debug(
            "create_stream_fn called with no session_id: this call's analytics "
            "will be recorded against an empty session id and cannot be attributed"
        )
    return SessionStreamFn(
        auth_store,
        settings,
        session_id,
        cache_lineage_id,
        wrap_client=wrap_client,
        http_client=http_client,
        use_auto_effort=use_auto_effort,
    )


def calculate_cost(
    model_info: ModelInfo,
    input_tokens: int,
    output_tokens: float,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    *,
    moment: datetime | None = None,
) -> float:
    """Cost of a request from per-million token pricing.

    The four token counts are DISJOINT buckets: a token counted as a cache read
    must not also be counted as input. Providers disagree about whether their
    own ``input_tokens`` already contains the cached ones, so the caller
    normalizes that before getting here — :func:`cost_for_usage` is the one that
    knows, and is what every caller should use with a live ``Usage``.

    A cache price of ``None`` means the model has no separate cache rate, and the
    tokens fall back to the base input price rather than being priced at zero:
    they were read, so they were billed at something, and free is the one answer
    that is certainly wrong.

    A time-of-use row (``ModelInfo.time_of_use``) is stored at its PEAK list
    rates, so the four rates are multiplied by the schedule's scale for
    ``moment`` — ALL FOUR, after the ``None`` cache fallbacks above, so a token
    charged at the fallback input rate is scaled exactly as the input rate it
    borrowed. A row with no schedule is unaffected at every moment, which is
    every row but DeepSeek's two live ids today.

    ``moment`` defaults to the wall clock, i.e. **the window in force when this
    is called**. That default is a deliberate one: every caller in-tree that
    omits it is a LIVE caller (the status band, subagent rows, the evaluation
    runner) where "now" is exactly right, and a wrong-by-one-window answer is at
    most 2x in either direction. Defaulting to PEAK instead would be
    systematically wrong for the ~79% of the week that is off-peak — the very
    complaint this models. The durable ledger does NOT rely on this default: it
    passes the call's own recorded timestamp (see
    :func:`tariff.moment_for`).

    Raises:
        ValueError: on any arithmetic failure (keeps the legacy contract).
    """
    try:
        scale = tariff.scale_for(model_info, moment)
        cache_read_price = model_info.cache_reads_price
        if not cache_read_price:
            cache_read_price = model_info.input_price
        cache_write_price = model_info.cache_writes_price
        if not cache_write_price:
            cache_write_price = model_info.input_price
        total_cost = (
            float(input_tokens) * model_info.input_price
            + float(output_tokens) * model_info.output_price
            + float(cache_read_tokens) * cache_read_price
            + float(cache_write_tokens) * cache_write_price
        ) / 1_000_000.0
        return total_cost * scale
    except Exception as e:
        raise ValueError(f"Error calculating cost: {e}") from e


def _cache_tokens_are_inside_input(provider: str) -> bool:
    """True when the provider's ``input_tokens`` already counts its cached tokens.

    The two conventions are real and the difference is money. Anthropic reports
    ``input_tokens`` EXCLUDING ``cache_read_input_tokens`` and
    ``cache_creation_input_tokens``, so the three add up to the context that was
    read; every OpenAI-shaped listing and Gemini report a total prompt count with
    the cached part called out as a SUBSET of it (``prompt_tokens_details.
    cached_tokens``, ``cachedContentTokenCount``). ``clients.py`` normalizes this
    for ``context_tokens`` and deliberately leaves the raw counts alone, which is
    correct — but it means anyone pricing a ``Usage`` has to do the same division.

    Getting it wrong is not a rounding error. Charging an OpenAI turn for
    ``input + cache_read`` double-counts the cached prefix at 11x its real rate;
    dropping Anthropic's cache buckets undercounts a warm agent turn by most of
    its input, since prompt caching is on and the prefix is the bulk of the prompt.

    Keyed on the WIRE FORMAT, not the provider id, so a new Anthropic-wire
    provider (or a new OpenAI-compatible one) gets the right answer without an
    edit here. An unknown provider is treated as OpenAI-shaped because that is
    what every OpenAI-compatible endpoint in the registry is.
    """
    from local_operator.providers.registry import (
        get_provider_definition,
        is_anthropic_messages_wire,
    )

    definition = get_provider_definition(provider)
    # Bedrock's legacy grouping includes native Converse deliberately: BOTH
    # Converse and Anthropic InvokeModel report disjoint cache buckets. This
    # accounting predicate is not authority to select a model's request schema.
    return not (definition is not None and is_anthropic_messages_wire(definition.wire))


def _usage_prompt_tokens(usage: Usage, provider: str) -> int:
    """Best provider-reported total prompt context tokens for ``usage``."""
    if usage.context_tokens and usage.context_tokens > 0:
        return int(usage.context_tokens)
    raw_inp = int(usage.input_tokens or 0)
    read = int(usage.cache_read_tokens or 0)
    write = int(usage.cache_write_tokens or 0)
    serving_provider = usage.provider or provider
    if _cache_tokens_are_inside_input(str(serving_provider)):
        return max(raw_inp, read + write)
    return raw_inp + read + write


def _is_warm_keepalive_cache_hit(usage: Usage, provider: str) -> bool:
    """True when a keep-alive ping read at least half of its prompt context from cache.

    Enforces the same ``>= 50%`` warm-read bar as
    ``Session._in_turn_keepalive_loop`` and ``Session._cache_keepalive_fire``
    (and ``anthropic_cache_ttl``'s cache-break definition). Cross-session
    ``stable_head`` breakpoints (~10-20k tokens shared across sibling sessions
    on the same account) still report ``cache_read_tokens > 0`` even after this
    conversation's own 5m history expired and had to be rewritten; requiring
    ``read * 2 >= total`` prevents a ``stable_head``-only partial read from
    masking a real expiry and suppressing the ``5m -> 1h`` gap promotion.
    """
    read = int(usage.cache_read_tokens or 0)
    if read <= 0:
        return False
    total = _usage_prompt_tokens(usage, provider)
    return total > 0 and read * 2 >= total


# OpenAI's published >272k tier is model-specific, not a generic property of
# OpenAI-compatible wire formats. Restrict inference to documented exact IDs and
# dated snapshots; future and aggregator models must not inherit these prices.
_OPENAI_LONG_CONTEXT_MODELS = re.compile(
    r"^(?:gpt-6\.3-astra|gpt-6\.2-sol|gpt-6-astra|gpt-6\.1-sol|gpt-6\.1-terra|gpt-6-luna|gpt-6-sol|"
    r"gpt-5\.6-sol|gpt-5\.6-terra|gpt-5\.6-luna|gpt-5\.5|gpt-5\.5-pro|"
    r"gpt-5\.4|gpt-5\.4-pro)(?:-\d{4}-\d{2}-\d{2})?$"
)


# https://developers.openai.com/api/docs/pricing publishes Fast rates exactly
# twice Standard for these families, including their long-context rates. Other
# tiers cannot inherit this rule: some have a different premium or no quote.
_OPENAI_FAST_DOUBLE_MODELS = re.compile(
    r"^(?:gpt-6\.3-astra|gpt-6\.2-sol|gpt-6-astra|gpt-6\.1-sol|gpt-6\.1-terra|gpt-6-luna|gpt-6-sol|"
    r"gpt-5\.6-sol|gpt-5\.6-terra|gpt-5\.6-luna)(?:-\d{4}-\d{2}-\d{2})?$"
)
# These two older Fast rows have only a short-context quote and one is 2.5x,
# not 2x. A dated snapshot uses the same published model family rate.
_OPENAI_FAST_OLD_SHORT_MODELS = re.compile(r"^gpt-5\.(4|5)(?:-\d{4}-\d{2}-\d{2})?$")


def cost_for_usage(
    provider: str,
    model_info: ModelInfo,
    usage: Any,
    *,
    moment: datetime | None = None,
) -> float:
    """What one turn's ``Usage`` cost on ``model_info``, in dollars.

    THE money computation. Everything that renders a cost — the parent's status
    band, a subagent row, a subagent page — goes through here, so two surfaces
    can never disagree about what a turn cost.

    ``usage`` is duck-typed rather than annotated ``Usage`` because it also
    arrives rehydrated from a serialized child event, where it is a plain mapping
    with the same field names.

    When ``usage`` carries a provider-reported dollar amount
    (``usd_cost``, e.g. OpenRouter's ``usage.cost``), that is returned verbatim
    and the token arithmetic is skipped entirely. The provider already applied
    per-route pricing, reasoning-token splits, cache discounts and any overrides
    that a single flat table price cannot express, so a reconstruction here can
    only be wronger than the number the provider printed on the bill — and it is
    NEVER scaled by a schedule: the receipt is the provider's own final figure,
    not a published peak rate waiting for a peak/off-peak multiplier.

    ``moment`` is the instant the rates are evaluated at, resolved by
    :func:`tariff.moment_for`: explicit argument, else the usage's own stamp
    (``Usage.at_ms``, or ``CallSnapshot.ts_ms`` in the analytics ledger), else the
    wall clock. It only matters for a row that carries a schedule.

    The caller is responsible for deciding whether ``model_info`` is priced at
    all; this returns 0.0 for a zero-priced model, which is arithmetically true
    and is exactly why a UI must not render it blindly. Raises ``ValueError``
    when a first-party receipt has an unknown or unsupported service tier, or
    an unqualified cache write whose TTL is needed to choose the published rate.
    """
    reported = _usage_cost(usage)
    if reported is not None:
        return reported
    # Login flavours share their canonical provider's accounting, but retain
    # unrelated aggregator identities so their pricing is never inferred here.
    from local_operator.providers.registry import credential_provider_id

    provider = credential_provider_id(provider)
    tier = (
        usage.get("openai_service_tier")
        if isinstance(usage, Mapping)
        else getattr(usage, "openai_service_tier", None)
    )
    long_context = bool(
        usage.get("openai_long_context", False)
        if isinstance(usage, Mapping)
        else getattr(usage, "openai_long_context", False)
    )
    fast_multiplier = 1.0
    # The provider's own USD receipt has already won above. Never turn a
    # first-party call whose final tier is unknown into a confident base price.
    if provider == "openai":
        if tier not in (None, "default", "fast"):
            raise ValueError("OpenAI service tier is not priceable")
        if tier == "fast":
            old_short = _OPENAI_FAST_OLD_SHORT_MODELS.fullmatch(model_info.id)
            if _OPENAI_FAST_DOUBLE_MODELS.fullmatch(model_info.id):
                fast_multiplier = 2.0
            elif old_short and not long_context:
                fast_multiplier = 2.5 if old_short.group(1) == "5" else 2.0
            else:
                raise ValueError("OpenAI Fast tariff is not published for this model/tier")
    read = _usage_field(usage, "cache_read_tokens")
    written = _usage_field(usage, "cache_write_tokens")
    if provider == "openai" and tier in ("default", "fast") and written:
        # Standard and Fast distinguish 30-minute and 12-hour cache writes,
        # but this receipt has no OpenAI TTL provenance. Neither is safe.
        # Unstamped legacy/gateway receipts keep their pre-existing behavior.
        raise ValueError("OpenAI cache write TTL is unknown")
    raw_input = _usage_field(usage, "input_tokens")
    plain = raw_input
    if _cache_tokens_are_inside_input(provider):
        # Subtract, floored at zero: the buckets must stay disjoint, and a
        # provider that reports more cached tokens than prompt tokens is
        # malformed rather than a reason to hand back a negative bill.
        plain = max(0, plain - read - written)
    output = float(_usage_field(usage, "output_tokens"))
    effective_info = model_info
    if (
        provider == "openai"
        and long_context
        and _OPENAI_LONG_CONTEXT_MODELS.fullmatch(model_info.id)
    ):
        # The higher rates apply to the entire request, not just the excess.
        # Scale token buckets rather than catalog rows to retain tariff handling.
        plain *= 2
        read *= 2
        written *= 2
        output *= 1.5
    elif (
        model_info.long_context_threshold
        and (
            # The tier threshold is measured against the FULL prompt. Where
            # cached tokens are reported inside ``input_tokens`` (Google,
            # Vertex, OpenAI-style receipts) the raw input already is the full
            # prompt; Anthropic reports cache reads/writes as disjoint buckets,
            # so a mostly-cached 210k prompt would show only ~10k input and
            # silently miss the >200k tier if we compared raw input alone.
            raw_input
            if _cache_tokens_are_inside_input(provider)
            else raw_input + read + written
        )
        > model_info.long_context_threshold
        and (model_info.long_context_input_price or model_info.long_context_output_price)
    ):
        # Tiered long-context pricing (e.g. Google/Vertex/Anthropic >200k
        # prompt tokens): once crossed the entire request bills at the
        # long-context tier rates (input, output including thinking tokens,
        # and cached content reads/writes).
        lc_input = model_info.long_context_input_price or model_info.input_price
        lc_output = model_info.long_context_output_price or model_info.output_price
        lc_cache_read = model_info.long_context_cache_reads_price
        if lc_cache_read is None:
            lc_cache_read = model_info.cache_reads_price
        lc_cache_write = model_info.long_context_cache_writes_price
        if lc_cache_write is None:
            lc_cache_write = model_info.cache_writes_price
        effective_info = model_info.model_copy(
            update={
                "input_price": lc_input,
                "output_price": lc_output,
                "cache_reads_price": lc_cache_read,
                "cache_writes_price": lc_cache_write,
            }
        )
    price_moment = tariff.moment_for(effective_info, usage, moment)
    cost = calculate_cost(effective_info, plain, output, read, written, moment=price_moment)
    cost *= fast_multiplier
    if provider == "anthropic" or (
        provider == "bedrock" and bedrock_supports_1h_cache(model_info.id)
    ):
        # Bedrock carries the same Messages receipt (``cache_creation`` split)
        # and bills the 1h write at the same 2x base (AWS Price List,
        # 2026-11-18: e.g. Opus 5.5 regional 8.80 = 2 x 4.40).
        # Anthropic's receipt identifies the 1h subset; its documented price is
        # 2x base, not the catalog's ordinary 5m write rate. A malformed subset
        # cannot create more billed tokens than the total write count. Other
        # providers and unknown duration remain on their existing quoted rate.
        one_hour = min(written, _usage_field(usage, "cache_write_1h_tokens"))
        # Use the tier actually billed above: on a >200k request the 1h write
        # surcharge is 2x the long-context input rate, not the base rate.
        write_rate = effective_info.cache_writes_price or effective_info.input_price
        cost += (
            one_hour
            * (2 * effective_info.input_price - write_rate)
            * tariff.scale_for(effective_info, price_moment)
            / 1_000_000.0
        )
    return cost


def _accepted_cost(value: Any) -> float | None:
    """Validate one reported/estimated dollar figure for pricing or folding.

    Coerced and floored so a malformed report (negative, non-numeric) degrades
    to the estimate instead of aborting the pricing path. Shared with
    ``local_operator.session.frontend_state._folded_components`` so the
    receipt fold applies the exact same acceptance rule without allocating a
    mapping per receipt.
    """
    # bool is a Python number but not a provider dollar receipt. Reject it
    # before float coercion, including on the catalogue fallback's second
    # cost_for_usage call, or True/False can re-enter as a $1/$0 bill.
    if value is None or isinstance(value, bool):
        return None
    try:
        cost = float(value)
    except (TypeError, ValueError):
        return None
    # Require finiteness as well as a non-negative sign. ``inf`` is wire-reachable
    # (``json.loads`` accepts the non-standard ``Infinity``/``NaN`` literals by
    # default), passes a bare ``>= 0`` guard, and — because ``inf + x == inf`` —
    # would permanently pin every summed turn/session/child total at infinity with
    # no recovery. Non-finite falls back to the estimate, exactly like negatives.
    return cost if (math.isfinite(cost) and cost >= 0) else None


def _usage_cost(usage: Any) -> float | None:
    """The provider-reported dollar cost on a ``Usage``, or ``None`` when absent.

    Duck-typed for the same reason as :func:`_usage_field`: ``usage`` can be a
    ``Usage`` model or a rehydrated mapping. ``None`` is "not reported" — a
    caller must not collapse it into ``0.0`` ("billed as free"). Coerced and
    floored so a malformed report (negative, non-numeric) degrades to the
    estimate instead of aborting the pricing path.
    """
    usage_type = type(usage)
    if usage_type is dict:
        value = usage.get("usd_cost")
    elif isinstance(usage, BaseModel):
        # Pydantic models (the hot path for folded receipts) are attributes,
        # not a Mapping; checking the ABC's virtual subclass walk first cost a
        # measured ~0.3 us on every receipt field read.
        value = getattr(usage, "usd_cost", None)
    elif isinstance(usage, Mapping):
        value = usage.get("usd_cost")
    else:
        value = getattr(usage, "usd_cost", None)
    return _accepted_cost(value)


def _usage_field(usage: Any, name: str) -> int:
    """One token count off a ``Usage`` or an equivalent mapping, as a count ≥ 0.

    Floored, not merely coerced. ``Usage`` declares plain ``int`` fields with no
    validator and the wire clients coerce with a bare ``int(raw.get(...))``, so a
    provider that spells "unknown" as ``-1`` — a convention ``discovery.py``
    documents meeting in the wild — reaches the arithmetic intact. Both signs of
    that are wrong in a way a user would see: a negative output count bills a
    CREDIT, and a negative cache-read count inflates an OpenAI-shaped bill because
    it is subtracted out of the prompt total. It would also break the one
    invariant the parent's running total depends on — a child whose latest figure
    came back smaller than its last would make the band's number go DOWN.
    """
    usage_type = type(usage)
    if usage_type is dict:
        value = usage.get(name)
    elif isinstance(usage, BaseModel):
        value = getattr(usage, name, 0)
    elif isinstance(usage, Mapping):
        value = usage.get(name)
    else:
        value = getattr(usage, name, 0)
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0
