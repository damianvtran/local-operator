"""Which reasoning-effort levels a model accepts, and which one it starts on.

A leaf module on purpose: three subsystems need this table and none of them
should have to import the others. ``model.configure`` derives the spec from it,
``providers.failover`` re-derives it when a fallback swaps the model out from
under a chosen level, and the TUI reads the RESULT off the spec (never this
table) so no widget carries model-name knowledge — the same division
``supports_sampling_params`` established.

Keyed on the model ID rather than the provider that fronts it, for the reason
``_NO_SAMPLING_PARAMS`` gives: ``anthropic/claude-opus-5`` through OpenRouter is
the same model with the same knob, and a provider-keyed rule would offer the
level on one route and not the other.

The levels are the providers' own, transcribed from their docs rather than
guessed, because a level the provider does not accept is an HTTP 400 on every
turn and a level it silently ignores is a status band asserting a depth of
thought that is not in force:

- Anthropic — https://platform.claude.com/docs/en/build-with-claude/effort
  (read 2026-08-11). ``output_config.effort`` ∈ low|medium|high|xhigh|max, the
  API default is ``high`` on every supporting model, and the doc states that
  sending ``high`` is exactly equivalent to omitting the parameter. ``xhigh``
  and ``max`` are NOT universal: the doc lists them per model, hence three
  ladders rather than one.
- OpenAI — https://developers.openai.com/api/docs/guides/reasoning (read
  2026-08-11) for the value set, and the per-model pages for the subsets
  (``gpt-5.4``: "Reasoning.effort supports: none (default), low, medium, high
  and xhigh").
- Kimi (Moonshot) — https://platform.kimi.ai/docs/guide/use-reasoning-effort
  (read 2026-10-24). The K3 family takes a top-level ``reasoning_effort`` in
  low|high|max, and every rung was honoured live the same day against
  ``api.kimi.com/coding/v1/chat/completions`` on ``k3.1-pro``. The DEFAULT is
  disputed: the doc says ``max``, the coding-plan listing states
  ``think_efforts.default_effort: "high"``, and repeated samples of OMITTING
  the key place it nowhere consistent — bottom of the ladder once (low 16 /
  max 49 / omitted 116), between the rungs another time (low 21 / max 148 /
  omitted 54), and near ``max`` in a median-of-3 run (high 31 / max 482 /
  omitted 396). The family row therefore seeds NO default: ``/effort auto``
  means "omit", today's behaviour, and seeding either stated default would be
  a guess at the depth of every untouched turn.

One cost the same Anthropic page names, and this app pays: effort shapes the
rendered prompt, so changing it between turns does not preserve cached prefixes
from earlier ones. The Anthropic client writes ``cache_control`` breakpoints and
the registry prices cache reads at a tenth of input, so a mid-conversation
change re-bills the prefix uncached on the next turn. The dial ships anyway —
being unable to see or change effort was the reported problem — but a level is
worth choosing once and leaving, and that is why nothing here nudges the user to
cycle mid-task.

- Google Gemini 3 and later. ``generateContent`` takes a named tier as
  ``generationConfig.thinkingConfig.thinkingLevel`` (an earlier revision of this
  docstring said the named tiers were Interactions-API only; that is false).
  Probed live on Vertex 2026-11-19: ``gemini-4-neon`` accepts
  low|medium|high|xhigh and answers 400 ``Thinking level is unsupported:
  THINKING_LEVEL_MINIMAL`` for ``minimal``; ``gemini-3.8-flash`` accepts
  low|medium|high and refuses both ``minimal`` and ``xhigh``. The ladders
  differ per model, so the LIVE source is models.dev's
  ``reasoning_options`` (projected by ``model.prices``, which carried exactly
  those two ladders on the probe date). Offline, Neon gets its documented
  ladder and other Gemini 3+ models get the common rung set, so a model too
  new for the catalogue still gets a working dial. No default is seeded: the
  model's own default applies until the user picks. A rung a model refuses is
  shed by ``GoogleClient`` (one retry without the key), never a failed turn.

- xAI Grok — https://docs.grok.com/developers/model-capabilities/text/reasoning
  (read 2026-12-31). Ladders are per model, not per family:

  * ``grok-5-beta`` (beta): low | medium (default) | high | max (``max`` is
    limited to selected enterprise teams during the beta).
  * ``grok-4.7`` and ``grok-4.6``: low | medium | high (default) | xhigh.
  * ``grok-4.5``: low | medium | high (default); ``xhigh`` is treated as
    ``high`` there, so it is NOT a rung.
  * ``grok-4.3``: none | low (default) | medium — the only Grok that accepts
    ``none``; the docs grant ``high`` only to ``grok-4.5`` and later plus
    ``grok-4.20-multi-agent``.
  * ``grok-4.20-multi-agent``: low | medium | high | xhigh (controls the
    number of agents, not thinking depth alone).
  * ``grok-4.20-0309-reasoning`` does not accept ``reasoning_effort`` at all
    (live HTTP 400 "Model grok-4.20-0309-reasoning does not support parameter
    reasoningEffort"), and pre-4.3 Grok exposes no named tier.

  Verified live against ``api.x.ai/v1/chat/completions`` with an ``xai-oauth``
  token the same day: ``grok-4.7`` at low/high/xhigh and ``grok-4.3``,
  ``grok-4.7-build-fast`` at low/high/xhigh all answered 200 with reasoning
  tokens, and a bogus rung answered 400 "Invalid reasoning effort." Suffixed
  ids (``grok-4.7-build-fast``, dated snapshots) inherit their generation's
  ladder; the table is keyed on the model id so the ``xai`` API-key and
  ``xai-oauth`` login routes offer the same ladder. ``grok-5-beta`` is listed
  so an approved beta account gets its picker before any release here.

Families NOT here offer nothing, which is the honest answer rather than a gap:

- Google Gemini 2.x. Those models express thinking as a token budget
  (``thinkingBudget``), not a named tier, and this client sends no budget, so
  offering "medium" would put a level on the band that never reaches the
  request. They report ``reasoning`` and ``/effort`` says there is nothing to
  pick.
- DeepSeek's reasoner, Grok 4.20-0309-reasoning and pre-4.3 Grok. They reason
  at a depth the API does not expose as a named tier, or expose it under a key
  we have not verified against a live request. An unverified key is a 400 on a
  turn the user did not ask to risk.
"""

from __future__ import annotations

import dataclasses
import re
from typing import Callable, Sequence

#: The shared vocabulary, ASCENDING. Not the cycle order — ``next_effort``
#: indexes the PER-MODEL ladder, which is what ``shift+tab`` walks and what
#: ``/effort`` prints. What this pins is that every ladder below is an ordered
#: subset of one agreed set of words, so a level means the same thing whichever
#: family it came from and the ladders can be compared rung for rung.
#:
#: ``minimal`` is explicitly supported by Meta's Wonder 1.0/Spark 1.3 model
#: reasoning guide. The vocabulary is broader than any one family's ladder.
EFFORT_ORDER: tuple[str, ...] = ("none", "minimal", "low", "medium", "high", "xhigh", "max")

#: The fallback-chain hop vocabulary — narrower than :data:`EFFORT_ORDER`
#: because a chain hop's ``effort`` is a real routing decision written into
#: config, not a per-model ladder rung, and ``none`` is not an option there
#: (see ``providers.failover.CHAIN_EFFORT_LADDER`` for what that costs).
#: Lives here rather than in ``providers.failover`` — a leaf module three
#: subsystems already share — because ``settings_io`` (the TUI startup path)
#: needs to validate a hop's effort at config-write time and must not pull in
#: ``providers.failover``'s module-level ``httpx`` import to do it
#: (``test_import_graph.py`` pins the TUI's first paint against exactly that).
#: ``providers.failover`` re-exports this name so its own callers are
#: unaffected by the move.
SUPPORTED_EFFORTS = frozenset({"minimal", "low", "medium", "high", "xhigh", "max"})

#: A chain's explicit ``auto`` is a reset, not a depth: leave the primary's
#: override behind and use the TARGET's own default (including a router's auto).
#: Keep it separate from the fixed vocabulary/ordinal ladder so cheapest-rung
#: selection, effort cycling and existing fixed-level consumers do not rank it.
#: Absence still means carry/clamp the primary choice; conflating the two would
#: silently change every legacy selector and effort-less mapping in user config.
FALLBACK_EFFORTS = SUPPORTED_EFFORTS | {"auto"}


#: The tier NAMES a ``subagents.models`` row may carry, in the order they are
#: presented. This is the WHOLE set, not merely a presentation order over a free
#: mapping: :func:`local_operator.harness.subagent.read_effort_tier_selectors`
#: drops every other key in ``values.subagents.models``, so a hand-added ``xl:``
#: is inert everywhere (schema, tool-argument validation, launch) rather than
#: honoured by some consumers and not others.
#:
#: Narrowing to the registry set is what keeps ADVERTISED == REBUILDABLE. These
#: are the only keys ``lop config edit`` and the ``/settings`` page can write
#: (``settings_io`` accepts registered keys only), and -- the reason this is a
#: correctness boundary rather than a preference -- the only ones the config
#: watcher's per-registry-key diff can report. A tier outside the set would be
#: read and advertised, but editing it produces no ``changed_keys`` entry, so
#: ``Session._rebuild_effort_tier_tools`` never fires: the schema would promise a
#: tier whose edits the live re-render could not reach until the next session.
#: Widening this tuple therefore means registering the key in
#: ``settings_io.SETTINGS`` in the same change, which is what makes the watcher
#: see it.
#:
#: The order is load-bearing too: the schema rides in the prompt-cache prefix, so
#: it follows this tuple rather than YAML key order, and a reordering edit to
#: ``config.yml`` cannot move the enum.
#:
#: It lives HERE, in the leaf module, rather than in ``harness.subagent`` where
#: it was born, because a second subsystem now needs the same vocabulary at zero
#: import cost: ``teams.TeamMember.tier`` validates against it, and ``teams`` is
#: a data-layer module that must not pull the harness in. ``harness.subagent``
#: re-exports the name, so its own callers are unaffected by the move.
CANONICAL_EFFORT_TIERS: tuple[str, ...] = ("lo", "med", "hi")

#: The keys a ``subagents.models.<tier>`` MAPPING may carry (#2428). A tier was
#: only ever a bare ``provider/model`` selector, so a child launched on it ran at
#: that model's own default reasoning effort and no config could change it. The
#: mapping form ``{model: provider/model, effort: high}`` mirrors a fallback
#: chain hop (``providers.failover.FallbackTarget``) — the repo's existing shape
#: for "a model plus the depth to run it at". Closed on purpose: an unknown key
#: (``temperature``) is refused by name rather than silently ignored.
TIER_MAPPING_KEYS = frozenset({"model", "effort"})

#: The words a tier mapping's ``effort`` accepts, in the order the refusal
#: messages list them. ``auto`` leads because it is the explicit spelling of
#: "no override" (the model's own default, as if ``effort`` were omitted) —
#: the word a fallback-chain hop already uses for that (:data:`FALLBACK_EFFORTS`),
#: so an operator copying a hop into a tier is not refused. Every
#: :data:`EFFORT_ORDER` rung follows, ``none`` included: the launch clamps it
#: to the target's ladder like any other rung.
TIER_EFFORTS: tuple[str, ...] = ("auto", *EFFORT_ORDER)


def parse_tier_mapping(value: object) -> tuple[str, str | None] | None:
    """``(selector, effort)`` for a well-formed tier mapping, else ``None``.

    Lives in this leaf module for the reason :data:`SUPPORTED_EFFORTS` does:
    ``settings_io`` validates the mapping at config-WRITE time and must not drag
    the harness onto the TUI's import graph, while the launch path
    (``harness.subagent.read_effort_tier_targets``) must accept exactly what the
    write accepted — one parser, so the two cannot disagree.

    ``effort`` is optional and is any word of :data:`TIER_EFFORTS`, matched
    case- and whitespace-insensitively and returned lowercased. Absent and
    ``auto`` both mean the model's own default (the bare selector's
    behaviour) and both return ``None``, so no consumer has to know ``auto``
    exists; any other word is an :data:`EFFORT_ORDER` rung the launch path
    clamps to the target's ladder, as a chain hop's effort is. The
    selector is returned stripped and otherwise unjudged: whether it is a
    usable ``provider/model`` (or the ``default`` sentinel) is the tier
    reader's question, answered identically for both forms.
    """
    if not isinstance(value, dict) or not value or set(value) - TIER_MAPPING_KEYS:
        return None
    model = value.get("model")
    if not isinstance(model, str) or not model.strip():
        return None
    effort = value.get("effort")
    if effort is None:
        return model.strip(), None
    if not isinstance(effort, str) or effort.strip().lower() not in TIER_EFFORTS:
        return None
    level = effort.strip().lower()
    return model.strip(), None if level == "auto" else level


def is_effort_sentinel(level: str) -> bool:
    """Whether ``level`` is a sentinel rather than a rankable rung.

    A ladder member outside :data:`EFFORT_ORDER` names no depth: ``auto``
    delegates the level to the server, so it is neither the cheapest nor the
    most expensive rung. Helpers that walk a ladder for "the lowest rung" or
    "one below the current" must SKIP these, or they pick the delegation while
    reading it as a depth.
    """
    return level not in EFFORT_ORDER


def real_rungs(levels: "Sequence[str]") -> list[str]:
    """``levels`` with sentinels removed, preserving order.

    THE one place that answers "what does this ladder actually rank", so the
    three spellings of the cheapest-rung walk (harness ``_lower_effort``,
    session ``_lowest_effort``, and the eval runner's ``_one_rung_lower``) say
    the same thing rather than each re-deriving the rule. ``auto`` leads
    Radient's router ladder but names no depth, so a helper that reads
    ``ladder[0]`` as "the cheapest rung" picks the delegation instead of the
    cheapest level.
    """
    return [level for level in levels if not is_effort_sentinel(level)]


def cheapest_real_rung(levels: "Sequence[str]") -> str | None:
    """The cheapest RANKABLE rung of ``levels``, or ``None`` when it has none.

    ``None`` here is a real answer, not a failure: a ladder of only sentinels
    (or an empty one) ranks nothing, and every caller wants to omit the level
    rather than invent one.
    """
    ranked = real_rungs(levels)
    return ranked[0] if ranked else None


#: What a bare cycle starts on when the model documents no default of its own.
#: The middle of the ladder is the only choice that is not a claim about an
#: undocumented default, and it is one press from either end. The ends are both
#: wrong for a key someone pressed to FIND the control: ``none`` silently
#: lobotomises the model, ``max`` silently multiplies the bill.
#:
#: That argument is about the POSITION in the ladder, not about the word
#: ``medium``: a ladder staged by a listing can omit ``medium`` entirely (Kimi
#: K3 is ``low/high/max``), and ``next_effort`` then takes the middle of that
#: ladder's real rungs. This constant remains the preferred spelling whenever
#: the model states it.
FALLBACK_START = "medium"


@dataclasses.dataclass(frozen=True)
class EffortSupport:
    """The levels one model accepts, and the level it is on when nothing is set.

    ``default`` is ``None`` when the provider documents the default per model
    snapshot rather than per family — OpenAI's is ``none`` on ``gpt-5.4`` and
    ``medium`` on ``gpt-5.5``. Seeding either one across the family would put a
    level on the status band that half the family is not running, so nothing is
    seeded and the band says ``reasoning`` until the user picks.
    """

    levels: tuple[str, ...]
    default: str | None = None
    #: The provider routes this arm was VERIFIED on, or ``None`` for every
    #: route. Most arms are a model family whose effort key every client we
    #: ship spells the same way, so they apply wherever the id appears. An arm
    #: whose wire key was probed on specific hostings only (Gemini's
    #: ``thinkingLevel``, verified on ``google``/``google-vertex``) names them,
    #: so a reseller route (``github-copilot/gemini-3-pro``,
    #: ``radient/google/gemini-3-pro``) keeps offering nothing rather than a
    #: level its client sends under a key nobody verified there. A caller that
    #: passes no provider gets the provider-agnostic answer, unchanged.
    hostings: frozenset[str] | None = None


# Anthropic's three ladders (see the doc link above). Written as generation
# ranges rather than a model list, the way `_NO_SAMPLING_PARAMS` is: a tier list
# is what let `claude-fable-5` slip through the sampling rule, and this table
# would fail the same way — silently, by offering three levels to a model with
# five.
_ANTHROPIC_FULL = EffortSupport(("low", "medium", "high", "xhigh", "max"), default="high")
_ANTHROPIC_NO_XHIGH = EffortSupport(("low", "medium", "high", "max"), default="high")
_ANTHROPIC_BASE = EffortSupport(("low", "medium", "high"), default="high")
# Opus 5.5 and Haiku 5.5 are the Anthropic models whose documented default is
# NOT `high`: "Claude Opus 5.5 and Claude Haiku 5.5 default to medium ...
# Setting `effort` to the model's default (`"medium"` on Claude Opus 5.5 and
# Claude Haiku 5.5, `"high"` on other models) produces exactly the same
# behavior as omitting the `effort` parameter entirely" (effort doc, Opus read
# 2026-09-24, Haiku 2026-11-21; both "support all five effort levels"). The seed
# is SENT as `output_config.effort`, so seeding `high` here runs every turn one
# rung above the model's own default. Haiku 5.5 did exactly that until
# 2026-11-21 by falling through to the 5+ arm: on Bedrock research tasks (n=8,
# lop v0.110.0) `high` cost 1.78x Claude Code where `medium` cost 1.19x, with
# accuracy indistinguishable (list-task F1 0.906 high vs 0.861 medium vs CC
# 0.891, p>0.5, no wrong values) -- the cost of a level nobody chose.
_ANTHROPIC_MEDIUM_DEFAULT = EffortSupport(
    ("low", "medium", "high", "xhigh", "max"), default="medium"
)

# OpenAI. The GPT-5 and GPT-6 ladders are not interchangeable: choosing the
# cheapest rung for a naming errand sent `none` to GPT-6 and got HTTP 400,
# while the user's high-effort turn on the same model worked. GPT-6's model
# page and the live rejection both list low/medium/high/xhigh/max:
# https://developers.openai.com/api/docs/models/gpt-6-astra
# Keep this in the capability policy, not the naming caller, so effort
# selection, failover and every wire route agree. A provider listing still
# outranks this offline fallback in build_model_spec. Later generations inherit
# the newest known family policy, not a claim of verified future API support.
# The o-series predates none/minimal/xhigh and takes the classic three.
_OPENAI_GPT5 = EffortSupport(("none", "low", "medium", "high", "xhigh"))
_OPENAI_GPT6 = EffortSupport(("low", "medium", "high", "xhigh", "max"))
_OPENAI_O_SERIES = EffortSupport(("low", "medium", "high"))

# Kimi's K3 family (see the doc bullet above for the measurements). No default:
# the vendor doc and the coding-plan listing name different defaults and
# measured omission settles neither, so seeding one would guess at the depth of
# every turn nobody touched the dial.
_KIMI_K3 = EffortSupport(("low", "high", "max"))

# Gemini 3+ (see the Google bullet in the module docstring for the probes).
# The INTERSECTION of the probed ladders, not the union: ``xhigh`` is a 400 on
# gemini-3.8-flash, so offering it family-wide would break one model to serve
# another. Keep the verified Neon ladder available even before the models.dev
# capture lands, so the offline picker and a resolving session offer the same
# tiers. A provider listing or models.dev still outranks the offline table.
_GOOGLE_NATIVE_HOSTINGS = frozenset({"google", "google-vertex"})
_GEMINI_3_PLUS = EffortSupport(("low", "medium", "high"), hostings=_GOOGLE_NATIVE_HOSTINGS)
_GEMINI_4_NEON = EffortSupport(("low", "medium", "high", "xhigh"), hostings=_GOOGLE_NATIVE_HOSTINGS)
_GEMINI_HELIUM = EffortSupport(
    ("minimal", "low", "medium", "high", "xhigh"), hostings=_GOOGLE_NATIVE_HOSTINGS
)

# xAI Grok (see the xAI bullet in the module docstring for the doc and live
# probes). Per-model ladders, so no blanket ``grok`` arm: ``grok-4.20-0309-
# reasoning`` 400s on the parameter and pre-4.3 Grok has no named tier.
_XAI_GROK5 = EffortSupport(("low", "medium", "high", "max"), default="medium")
_XAI_GROK_4_7 = EffortSupport(("low", "medium", "high", "xhigh"), default="high")
_XAI_GROK_4_5 = EffortSupport(("low", "medium", "high"), default="high")
_XAI_GROK_4_3 = EffortSupport(("none", "low", "medium"), default="low")
# No default: the docs describe the rungs (the knob controls agent count) and
# do not state which one omission lands on.
_XAI_GROK_MULTI_AGENT = EffortSupport(("low", "medium", "high", "xhigh"))

# Together AI's hosted DeepSeek V4.1 Flash checkpoints accept none/low/high/xhigh/max
# (default high) and reject minimal/medium with HTTP 400 (measured in Radient's
# together.go poc A3/A4; OpenAICompatClient also translates minimal->low and
# medium->high on the wire for defence in depth). Scoped to ``together`` so
# aggregator routes keep their own effort policy.
_TOGETHER_DEEPSEEK_FLASH = EffortSupport(
    ("none", "low", "high", "xhigh", "max"),
    default="high",
    hostings=frozenset({"together"}),
)

#: First match wins, so the narrower Anthropic generations are listed before the
#: forward-reading ``5 and above`` arm. Patterns are ``search``ed against the
#: lowercased id so an aggregator prefix (``anthropic/claude-opus-5``,
#: ``openrouter/openai/gpt-5.4``) resolves to the same support as the bare id.
#:
#: ``[.-]`` for the generation separator, not a bare ``-``, and that is a bug
#: fix rather than tidiness. These arms were written against Anthropic's own
#: dated snapshot ids, which hyphenate (``claude-opus-4-6``); OpenRouter spells
#: the same models with a DOT (``anthropic/claude-opus-4.6``). The module's
#: opening claim — keyed on the model so a route cannot change the knob — was
#: therefore already false by punctuation: 8 Anthropic rows (4.6/4.7/4.8 and
#: their ``:batch`` twins) silently returned no ladder at all on the OpenRouter
#: route, and nothing tested the dotted spelling. Widening the separator repairs
#: them on EVERY route, including the offline one where no listing can help.
#: The ``\d{2,3}`` bound below still does its job across the wider separator:
#: ``claude-opus-4-20250514`` cannot reach a generation arm through ``[.-]``
#: either, which is the regression the tests pin.
_EFFORT_TABLE: tuple[tuple[re.Pattern[str], EffortSupport], ...] = (
    # Nova 2 Lite extended-thinking API, AWS Nova user guide (2026-11-19).
    # High excludes sampling parameters; the native Converse builder owns that.
    (
        re.compile(r"(?:^|[./])amazon\.nova-2-lite-v1:0$"),
        EffortSupport(("none", "low", "medium", "high"), default="none"),
    ),
    # dev.meta.ai/docs/reasoning explicitly names this ladder for Wonder 1.0
    # and Spark 1.3. Full is a product label, not another effort rung or ID.
    (
        re.compile(r"(?:^|/)muse-(?:wonder-1\.0|spark-1\.3)$"),
        EffortSupport(("minimal", "low", "medium", "high", "xhigh", "max")),
    ),
    # dev.meta.ai/docs/muse-ember (read 2026-12-09): "``minimal`` to ``max`` on
    # every version; the default is ``max``" -- a FAMILY-wide default, so it is
    # seeded (sending ``max`` is what omitting the field already does there).
    (
        re.compile(r"(?:^|/)muse-ember-1\.[01]$"),
        EffortSupport(("minimal", "low", "medium", "high", "xhigh", "max"), default="max"),
    ),
    # 4.5: the generation that introduced `effort`, and the ONE arm written as a
    # tier rather than a generation range. The doc lists exactly one 4.5 model as
    # supporting it — `claude-opus-4-5-20251101` — and the repo ships
    # `claude-sonnet-4-5-20250929` and `claude-haiku-4-5-20251001`, which a
    # generation range would have handed a ladder the provider never offered them
    # (an `output_config` key on every turn, unasked for). Forward-reading is the
    # right default for a generation that HAS the feature; it is the wrong one
    # for the generation where it was still being rolled out tier by tier.
    (re.compile(r"claude-opus-4[.-]5(?!\d)"), _ANTHROPIC_BASE),
    # 4.6 and the Mythos preview took `max` but not `xhigh`.
    (re.compile(r"claude-[a-z]+-4[.-]6(?!\d)|claude-mythos-preview"), _ANTHROPIC_NO_XHIGH),
    # 4.7/4.8 and every tier at generation 5 or above take both.
    #
    # `\d{2,3}`, NOT `\d{2,}`: an unbounded run also matches the 8-digit snapshot
    # date in Anthropic's canonical ids, so `claude-opus-4-20250514` and
    # `claude-sonnet-4-20250514` — both shipped registry rows, neither on the
    # doc's supported list — read as "generation 4.7 or later" and sent
    # `output_config: {"effort": "high"}` on every request. Three digits is
    # generous for a generation number and cannot swallow a date.
    (re.compile(r"claude-[a-z]+-4[.-](?:[7-9]|\d{2,3})(?!\d)"), _ANTHROPIC_FULL),
    # Ahead of the 5+ arm, which would otherwise claim them with `high`. Exact
    # tiers, not a 5.5 widening: Sonnet 5.5 documents `high`. `(?!\d)` stops
    # `5-55` and deliberately lets a punctuated suffix through
    # (`claude-opus-5-5-1`, a dated snapshot): same generation, same default.
    (re.compile(r"claude-(?:opus|haiku)-5[.-]5(?!\d)"), _ANTHROPIC_MEDIUM_DEFAULT),
    (re.compile(r"claude-[a-z]+-(?:[5-9]|\d{2,3})(?!\d)"), _ANTHROPIC_FULL),
    (re.compile(r"gpt-5(?!\d)"), _OPENAI_GPT5),
    (re.compile(r"gpt-(?:[6-9]|\d{2,})"), _OPENAI_GPT6),
    (re.compile(r"(?:^|[/:-])o[1-9](?:-|$)"), _OPENAI_O_SERIES),
    # Kimi K3, and the row the coding-plan host actually serves (``k3.1-pro``) is
    # absent from the registry, so this arm is its ONLY offline ladder. The
    # optional ``kimi-`` prefix covers both hosts' spellings — ``k3`` /
    # ``k3.1-pro`` on api.kimi.com, ``kimi-k3`` / ``kimi-k3.1-pro`` on
    # api.moonshot.cn — and ``(?:^|/)`` keeps it off an unrelated id that merely
    # embeds the letters. The generation digit is pinned to 3, so ``kimi-k2*``
    # keeps its empty ladder: Kimi's 2.x rows reason without a named tier.
    # ``kimi-for-coding*`` rides along because the coding-plan listing states the
    # same ``think_efforts`` shape for those rows (the K2.8 Preview alias).
    # ``(?:[.:-]|$)`` also admits the aggregator's batched spelling
    # (``moonshotai/kimi-k3:batch``); ``:`` is route tag, not a different
    # generation, and the same allowance is already made on the Anthropic arms.
    (
        re.compile(r"(?:^|/)(?:kimi-for-coding|(?:kimi-)?k3(?:[.:-]|$))"),
        _KIMI_K3,
    ),
    # The wider ladders are model-specific; don't give other Gemini models
    # minimal/xhigh. Keep Gemini Helium's documented 5-rung ladder available
    # offline before models.dev lands on disk.
    (re.compile(r"(?:^|/)gemini-helium(?:$|[-:@])"), _GEMINI_HELIUM),
    (re.compile(r"(?:^|/)gemini-4-neon$"), _GEMINI_4_NEON),
    # Gemini generation 3 and above, forward-reading so ``gemini-5-*`` works the
    # day it ships. ``(?:^|/)`` anchors on the id (bare, ``models/``-prefixed,
    # or an aggregator's ``google/``, matching how the other arms treat a
    # vendor prefix). ``[1-9]\d{1,2}`` admits two- and three-digit generations
    # and ``(?!\d)`` keeps a run of digits from being read piecemeal; Gemini
    # 2.x (``gemini-2.5-pro``) is excluded on purpose: it takes
    # ``thinkingBudget``, which this client does not send.
    (re.compile(r"(?:^|/)gemini-(?:[3-9]|[1-9]\d{1,2})(?!\d)"), _GEMINI_3_PLUS),
    # xAI Grok, per-model ladders from the xAI bullet above. The anchored
    # ``(?:^|/)`` admits the bare id and an aggregator's ``x-ai/`` spelling,
    # ``[.-]`` both separators, and ``(?!\d)`` lets a suffixed id through
    # (``grok-4.7-build-fast``, ``grok-4.20-multi-agent-0309``) while keeping
    # ``grok-4.30``/``grok-4.70`` out. No ``grok-4`` catch-all: 4.20-0309-
    # reasoning rejects the parameter outright and only the named rows above
    # were documented or probed.
    (re.compile(r"(?:^|/)grok-4[.-]20-multi-agent(?!\d)"), _XAI_GROK_MULTI_AGENT),
    (re.compile(r"(?:^|/)grok-4[.-]7(?!\d)"), _XAI_GROK_4_7),
    (re.compile(r"(?:^|/)grok-4[.-]6(?!\d)"), _XAI_GROK_4_7),
    (re.compile(r"(?:^|/)grok-4[.-]5(?!\d)"), _XAI_GROK_4_5),
    (re.compile(r"(?:^|/)grok-4[.-]3(?!\d)"), _XAI_GROK_4_3),
    # Generation 5 and later: grok-5-beta today, forward-reading so the GA id
    # and later generations keep the documented ladder without an edit.
    (re.compile(r"(?:^|/)grok-(?:[5-9]|\d{2,})(?!\d)"), _XAI_GROK5),
    # Together AI DeepSeek V4.1 Flash checkpoints (1214, 1214-spot, 1017, undated).
    (re.compile(r"(?:^|/)deepseek-v4\.1-flash(?:[-:]|$)"), _TOGETHER_DEEPSEEK_FLASH),
)


def effort_support(model_id: str, provider: str | None = None) -> EffortSupport | None:
    """What ``model_id`` accepts, or ``None`` when it exposes no effort knob.

    ``provider`` is the canonical route. When given, an arm restricted to other
    hostings (see :attr:`EffortSupport.hostings`) answers ``None`` -- first
    match still wins, so a restricted arm never falls through to a broader one.
    """
    lowered = model_id.lower()
    for pattern, support in _EFFORT_TABLE:
        if pattern.search(lowered):
            if (
                provider is not None
                and support.hostings is not None
                and provider not in support.hostings
            ):
                return None
            return support
    return None


def supported_efforts(model_id: str, provider: str | None = None) -> tuple[str, ...]:
    """The levels ``model_id`` accepts, ascending; empty when it accepts none.

    Empty is what makes the control honest on a non-reasoning model: there is
    nothing to cycle, ``/effort`` says so, and no key reaches the wire.
    ``provider`` gates hosting-restricted arms (see :func:`effort_support`).
    """
    if provider == "google-ai-ultra":
        from local_operator.model.google_ai_ultra import MODELS

        model = MODELS.get(model_id)
        return model.thinking_levels if model else ()
    support = effort_support(model_id, provider)
    return support.levels if support is not None else ()


def default_effort(model_id: str, provider: str | None = None) -> str | None:
    """The level ``model_id`` runs at when nothing is set, if it documents one.

    Seeded onto the spec so the band can state a real level from boot rather
    than the word "reasoning". Only safe because the provider says so: for
    Anthropic, sending the model's documented default (``high``, or ``medium``
    on Opus 5.5 and Haiku 5.5) and sending nothing are the same request, so the
    seed changes no behaviour and only stops the band from understating what is
    already happening.
    """
    if provider == "google-ai-ultra":
        from local_operator.model.google_ai_ultra import MODELS

        model = MODELS.get(model_id)
        return model.default_thinking if model else None
    support = effort_support(model_id, provider)
    return support.default if support is not None else None


def resolve_effort(model_id: str, requested: str | None) -> str | None:
    """The level ``model_id`` should run at given a ``requested`` one.

    Kept when the model accepts it; otherwise clamped to the NEAREST rung that
    model has. This is the guard against a level outliving the model it was
    chosen for — ``/model`` switching models, or a fallback swapping Claude for
    a model with a different ladder — where the carried value would either 400
    the turn or be discarded while the band went on claiming it.

    Nearest, not "the target's default", which is what it used to do and which
    silently INVERTED the user's intent in one direction. ``none`` is not a
    level like the others: it is the user saying do not reason. Falling back to
    the default sent a user who had turned reasoning off on an OpenAI model to
    Anthropic's ``high`` on the failover hop — a bill they had explicitly opted
    out of, arriving with no keystroke and no notice. Clamping preserves the
    direction of the request: the floor of the ladder for ``none``, the ceiling
    for ``max`` on a model that stops at ``high``.

    The default is still the answer when NOTHING was requested — the difference
    is that a request is now honoured as far as the target can express it,
    rather than discarded whole.

    Ties break DOWNWARD. A level equidistant between two rungs is a level the
    target cannot express either way, and the cheaper reading is the one the
    user can undo by pressing the key; the expensive one they pay for first.

    Table-backed, and therefore the OFFLINE answer. A caller that already holds
    a resolved ladder — anything reading ``ModelSpec.reasoning_efforts``, which
    may have come from a provider listing rather than from this table — must
    call :func:`resolve_effort_in` with that ladder instead, or the two derive
    different answers for the same model. See its docstring for the split-brain
    this prevents.
    """
    support = effort_support(model_id)
    if support is None:
        return None
    return resolve_effort_in(support.levels, support.default, requested)


def resolve_effort_in(
    levels: tuple[str, ...], default: str | None, requested: str | None
) -> str | None:
    """:func:`resolve_effort`'s clamp against an EXPLICIT ladder.

    The algorithm is the same one and lives here only once, because two callers
    now need it against two different sources of the ladder. ``resolve_effort``
    reads the ladder out of ``_EFFORT_TABLE``; ``failover.spec_for_target``
    holds a ``ModelSpec`` whose ladder the provider's own listing may have
    supplied, and clamping THAT against the table produced a genuine split
    brain: for ``openai/gpt-5.4-pro`` the spec offers ``medium/high/xhigh``
    while the table offers ``none/low/medium/high/xhigh``, so the table's clamp
    could hand back ``low`` — a rung the route rejects — which the wire client
    then drops on the membership re-check. Not a 400, which is worse: a silent
    loss of depth beneath a status band still naming the level.

    Ladder members outside :data:`EFFORT_ORDER` are SKIPPED rather than ranked.
    The nearest-rung clamp indexes ``EFFORT_ORDER`` for every member, and an
    unrankable word made that a ``ValueError`` — raised, in the failover path,
    on the request that was supposed to rescue a turn. Ingest filtering
    (``discovery._effort_ladder``) already drops unknown words before a listing
    ladder reaches a spec, so this is defence in depth on a public function
    whose ladder can also arrive from a caller we do not control. A ladder with
    NO rankable member has nothing to clamp toward, so the default answers — but
    only if the default is ITSELF on the ladder.

    That membership check is the contract of the whole function: every return
    here is a rung this target accepts, and ``default`` is the CALLER's, with
    nothing upstream tying it to ``levels``. ``resolve_effort_in(('turbo',
    'warp'), 'high', 'medium')`` would otherwise answer ``high``, a rung not on
    the ladder it was asked to clamp into. Unreachable through the in-tree
    callers today — ingest filtering means a spec-borne ladder is always
    rankable, and the wire client re-checks membership — but a public helper
    documented to take ladders from a caller we do not control should not hand
    back a level the ladder denies. ``None`` (send nothing) is the honest answer
    when the default is off-ladder.
    """
    if not levels:
        return None
    if not requested:
        return default if default in levels else None
    wanted = requested.lower()
    if wanted in levels:
        return wanted
    if wanted not in EFFORT_ORDER:
        # Not a level at all (stale state, a hand-edited config). Nothing to
        # clamp toward, so the model's own default is the only honest answer —
        # when it is a rung this ladder actually offers.
        return default if default in levels else None
    rank = EFFORT_ORDER.index(wanted)
    rankable = [name for name in levels if name in EFFORT_ORDER]
    if not rankable:
        return default if default in levels else None
    return min(
        rankable,
        key=lambda name: (abs(EFFORT_ORDER.index(name) - rank), EFFORT_ORDER.index(name)),
    )


def resolve_configured_effort_in(
    levels: tuple[str, ...], default: str | None, configured: str | None
) -> str | None:
    """Where the STANDING ``model_effort`` default lands on ``levels``.

    :func:`resolve_effort_in` with one rule in front, and the rule is why this
    is a separate function from the one an explicit pick goes through: a route
    whose OWN seed is a sentinel (Radient's ``auto`` router seeds ``auto``) keeps
    that seed over the configured level. The configured level is a blanket
    preference about DEPTH; picking the router is a choice to let the router's
    server decide the depth (agent-server resolves ``auto`` to the binding's
    ``DefaultAutoEffort``, ``max`` by default). Clamping ``model_effort: xhigh``
    onto that route instead pinned every new Radient ``auto`` conversation at
    ``xhigh`` and hid the Auto rung behind a level nobody picked for it
    (operator report, 2026-12-09: "selecting the radient auto model should
    automatically select auto effort").

    Only the CONFIGURED default takes this rule. An explicit pick (the phone's
    or the desktop draft's rung, ``/effort``) still goes through
    :func:`resolve_effort_in` and wins, so a user who wants a fixed depth on the
    router can still pick one. A non-sentinel seed (Anthropic's ``high``) is
    left to the configured level exactly as before.
    """
    if default is not None and default in levels and is_effort_sentinel(default):
        return default
    return resolve_effort_in(levels, default, configured)


#: The router sentinel a CARRY may hold: the level a conversation born on (or
#: switched to) Radient ``auto`` runs at. Spelled once for
#: :func:`resolve_carried_effort_in`.
AUTO_EFFORT = "auto"


def resolve_carried_effort_in(
    levels: tuple[str, ...],
    default: str | None,
    carried: str | None,
    configured_of: Callable[[], str | None] | None = None,
) -> str | None:
    """Clamp a level CARRIED onto a new model (a switch, a failover hop, a resume).

    :func:`resolve_effort_in` with one rule in front, the counterpart of
    :func:`resolve_configured_effort_in`. That rule lets a router's ``auto``
    seed outrank the standing ``model_effort`` at birth -- so a conversation on
    Radient ``auto`` now HOLDS ``auto``, where it used to hold the configured
    depth (``xhigh``). Carried onto a model whose ladder has no ``auto``,
    ``resolve_effort_in`` reads the word as "no rankable level" and answers the
    TARGET's seed: a default-born Auto conversation switched or failed over to
    Opus ran ``medium``, and to gpt-5.4 sent no effort at all, where a
    conversation opened on that target directly runs the standing ``xhigh``
    (PR #5048 review round 2, MAJOR-2). Here ``auto`` off-ladder means what it
    means at birth -- "the standing default" -- so the target gets
    ``model_effort`` through the same rule a fresh conversation on it gets.

    ``configured_of`` supplies the standing level (tests, callers that hold a
    config); the default reads it from the active config directory without
    creating it. Every other level, and ``auto`` on a ladder that offers it, is
    exactly :func:`resolve_effort_in`.
    """
    if carried and carried.strip().lower() == AUTO_EFFORT and AUTO_EFFORT not in levels:
        configured = (configured_of or _standing_configured_effort)()
        if configured:
            return resolve_configured_effort_in(levels, default, configured)
        return default if default in levels else None
    return resolve_effort_in(levels, default, carried)


def _standing_configured_effort() -> str | None:
    """The active config's ``model_effort`` without materialising the directory.

    Never raises: a carry must not fail on a config it cannot read.
    """
    try:
        from local_operator.paths import config_dir

        root = config_dir()
        if not root.exists():
            return None
        from local_operator.config import ConfigManager

        return configured_effort(ConfigManager(config_dir=root))
    except Exception:  # noqa: BLE001 — a carry is never worth a failed switch
        return None


def configured_effort(config_manager: object) -> str | None:
    """The stored ``model_effort`` default, normalised; ``None`` means "no opinion".

    A thin reader rather than a second config vocabulary: the key is resolved
    through the registry (``settings_io.resolve_key``) so the NAME lives in one
    place, and the value is normalised only as far as stripping and lowercasing.

    An UNKNOWN word is passed through deliberately. ``resolve_effort_in``
    answers an off-vocabulary request with the model's own default, so a
    hand-edited typo degrades to the model default instead of raising. This
    function sits on the BOOT path (``session_factory._prepare``,
    ``bootstrap.resolve_model_configuration``), and a broken config must not be
    able to fail a launch, so it never raises either: a missing key, an
    unreadable file and a non-string value all read as ``None``.

    Empty, absent and whitespace all read as ``None`` — the registry's own
    "no opinion" is the empty string, and the two spellings must not diverge.

    The import is function-local because this module is a deliberate LEAF
    (``re``/``dataclasses`` only): ``settings_io`` is on the CLI path and must
    not be dragged onto the import graph of every module that reads a ladder.
    """
    try:
        from local_operator import settings_io

        setting = settings_io.resolve_key("model_effort")
        if setting is None:  # pragma: no cover - the row is registered
            return None
        raw = settings_io.read_setting(config_manager, setting)  # type: ignore[arg-type]
    except Exception:
        # Any failure — a broken config.yml, a manager that cannot read — means
        # "no configured effort", which is exactly the pre-change behaviour.
        return None
    # A NON-STRING is "no opinion", checked BEFORE the strip/lower (B1).
    # ``str(raw)`` mapped a YAML null — ``model_effort:`` with no value,
    # ``model_effort: null``, ``model_effort: ~`` — onto the word ``"None"``,
    # whose lowercase spelling ``none`` is a REAL rung of :data:`EFFORT_ORDER`.
    # So the plainest spelling of "clear the key" turned reasoning off on every
    # new conversation of any model whose ladder offers ``none``: silently,
    # durably (D6's clause 2 reads the same value back for a later
    # ``/model default``), and against this docstring's own promise that a
    # non-string value reads as ``None``. ``none`` is the one wrong type that is
    # also a rung, which is why this cannot be left to ``resolve_effort_in``'s
    # vocabulary check below.
    if not isinstance(raw, str):
        return None
    return raw.strip().lower() or None


def next_effort(levels: tuple[str, ...], current: str | None) -> str | None:
    """The level one cycle step above ``current``, wrapping at the top.

    ``None`` in (nothing selected) starts at :data:`FALLBACK_START` when the
    model has it, else at the MIDDLE of the ladder's real rungs — never at
    whatever happens to sit at index 0, which on OpenAI is ``none``: a user
    pressing the key to find the control would have turned reasoning OFF with
    their first press.

    That guard used to be spelled ``FALLBACK_START in levels``, falling through
    to ``levels[0]``, and it was insufficient the moment ladders stopped coming
    only from the hand-transcribed table. A provider listing can state a ladder
    with no ``medium`` at all: measured over a live 424-row OpenRouter pull, 45
    of 153 stated ladders start at ``none`` and 8 of those lack ``medium``
    (``mistralai/mistral-small-2603`` is ``('none','high')``), so the fallthrough
    landed the discovery press on precisely the rung the docstring promised it
    would never pick. Skipping ``none`` restored the never-``none`` property,
    but it still picked the CHEAPEST rung (Kimi's ``low/high/max`` answered
    ``low``), which is the same undocumented claim at the other end. The middle
    of the real rungs is the only answer that asserts nothing about a default
    nobody stated; an even count takes the upper middle, so ``low/high/max`` and
    ``none/low/high/max`` both answer ``high``.

    ``none`` stays fully reachable — by cycling round to it, and by an explicit
    ``/effort none``. It is a legitimate choice; it is just not one to make on
    a user's behalf when they pressed a key to find out what the control does.
    A ladder whose ONLY rung is ``none`` still answers ``none``, because there
    is nothing else to offer and refusing to move would be a dead key.
    """
    if not levels:
        return None
    if current is None or current.lower() not in levels:
        if FALLBACK_START in levels:
            return FALLBACK_START
        ranked = [level for level in real_rungs(levels) if level != "none"]
        if ranked:
            # Upper middle on an even count: of the two candidates, one rung
            # above the midpoint is the smaller escalation to make unseen.
            return ranked[len(ranked) // 2]
        return levels[0]
    return levels[(levels.index(current.lower()) + 1) % len(levels)]
