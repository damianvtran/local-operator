"""Compaction settings and trigger-threshold math.

The numbers here are cache-economics, not cosmetics:
- :func:`resolve_threshold_tokens` is the ONE place a compaction trigger is
  derived: ``min(threshold_percent x window, threshold_tokens)``. Two knobs,
  one resolved number, no caller re-deriving it.
- The reserve keeps room for the model's next output + tool calls after a
  compaction; it is floored at 15% of the window so small windows do not
  compact down to nothing. As a trigger input it can only pull the trigger
  EARLIER (see :func:`resolve_threshold_tokens`).
- ``should_compact`` fires strictly *above* the resolved threshold so a
  context sitting exactly on the threshold does not thrash.
- :data:`RECOVERY_BAND` is the anti-thrash hysteresis added after a live
  production dead-loop bug (a pass that shaves just under the line every turn
  sustained an auto-continue dead loop): a compaction pass only counts as
  having created headroom when the residual lands at or below
  ``0.8 x threshold``.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from local_operator.compaction.keepalive import (
    DEFAULT_KEEPALIVE_DAILY_MAX,
    DEFAULT_KEEPALIVE_MAX_CONSECUTIVE,
    DEFAULT_KEEPALIVE_MODE,
)

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_RESERVE_TOKENS",
    "DEFAULT_THRESHOLD_PERCENT",
    "DEFAULT_THRESHOLD_TOKENS",
    "DEFAULT_WIRE_BYTES_BUDGET",
    "DEFAULT_WIRE_BYTES_TRIGGER",
    "LARGE_WINDOW_WIRE_BYTES_TRIGGER",
    "OPENAI_LARGE_WINDOW_WIRE_BYTES_BUDGET",
    "OPENAI_LARGE_WINDOW_WIRE_BYTES_TRIGGER",
    "DEFAULT_IDLE_ENABLED",
    "DEFAULT_IDLE_MIN_GROWTH_TOKENS",
    "DEFAULT_IDLE_THRESHOLD_TOKENS",
    "CompactionSettings",
    "RECOVERY_BAND",
    "WIRE_LANDING_BAND",
    "WIRE_RECOVERY_BAND",
    "cleared_headroom",
    "cleared_wire_headroom",
    "resolve_wire_bytes_budget",
    "resolve_wire_bytes_trigger",
    "wire_bytes_settings_are_default",
    "wire_landing_bytes",
    "compaction_context_tokens",
    "effective_reserve_tokens",
    "resolve_advisor_floor_tokens",
    "resolve_strategy",
    "resolve_threshold_cap_tokens",
    "resolve_threshold_percent",
    "resolve_threshold_tokens",
    "should_compact",
]

#: Reserve floor applied when ``reserve_tokens`` is unset
#: (``DEFAULT_RESERVE_TOKENS``). ``reserve_tokens is None`` — not comparing
#: values against this default — is what marks the reserve as *defaulted*.
DEFAULT_RESERVE_TOKENS = 16384

#: Percentage trigger default: compact once the context passes 80% of the
#: model's context window. Expressed as a FRACTION; ``0.80`` and ``80`` are
#: both accepted in config and mean the same thing (see
#: :func:`resolve_threshold_percent`).
DEFAULT_THRESHOLD_PERCENT = 0.80

#: Absolute trigger default: compact once the context passes 400k tokens even
#: when that is a small fraction of a very large window. Lowered from 600k: a
#: session that grows to 600k is slow and expensive on every request, and the
#: percentage term (80%) already binds first on any window under 500k, so this
#: only changes behaviour for windows above 500k. An explicit
#: ``compaction.threshold_tokens`` is untouched. ``settings_io`` mirrors this
#: number as a literal (importing this package there would pull the whole pass
#: engine into every settings read); a test pins the two together.
DEFAULT_THRESHOLD_TOKENS = 400_000

#: HARD ceiling on the serialized request, in bytes — the number the render
#: seam sheds frames to satisfy. NOT a token figure; see
#: :func:`~.tokens.estimate_wire_bytes` for why the two rulers stay apart.
#:
#: 24 MB is Anthropic's 32 MB Messages-API cap minus 25% headroom for the
#: system prompt, the tool schemas, the ~2.2% JSON envelope, and the growth
#: the NEXT request adds before another guard runs.
#:
#: Calibrated against real traffic rather than guessed: a scan of all **4,738
#: sessions** in a production session store found exactly **one** above 24 MB
#: (the session that wedged on HTTP 413), two above 16 MB, ten above 8 MB, and
#: none above 32 MB. So this budget sheds nothing that works today — it fires
#: only on the shape that was already failing outright.
DEFAULT_WIRE_BYTES_BUDGET = 24_000_000

#: SOFT trigger: fires a real compaction pass (with a summary) well before the
#: hard budget forces amputation. ~2/3 of the hard budget, which on the
#: measured store is above every session but the three largest — the point is
#: that a screenshot-heavy session compacts *properly and early* instead of
#: surviving by shedding frames at the wall.
DEFAULT_WIRE_BYTES_TRIGGER = 16_000_000

#: Soft wire-byte trigger for verified >=10x cache-discount large-window
#: non-OpenAI routes (``context_window >= 1_000_000``, e.g. Anthropic 1M with a
#: 32 MB API cap and 24 MB hard budget). Paired with the 0.85 stale-flush share
#: (17.0 MB), this leaves 15 MB under Anthropic's 32 MB cap and 7 MB under the
#: 24 MB hard budget while stopping premature ~35-frame prefix wipes.
LARGE_WINDOW_WIRE_BYTES_TRIGGER = 20_000_000

#: Hard wire-byte ceiling for verified >=10x cache-discount large-window
#: OpenAI routes (direct or aggregator ``openai/*``, ``context_window >= 400_000``,
#: e.g. GPT-6.2 Sol under OpenAI's 50 MB Responses API cap). Leaves 14 MB under
#: the 50 MB cap.
OPENAI_LARGE_WINDOW_WIRE_BYTES_BUDGET = 36_000_000

#: Soft wire-byte trigger for verified >=10x cache-discount large-window
#: OpenAI routes (direct or aggregator ``openai/*``). Paired with the 0.85
#: stale-flush share (23.8 MB), this leaves 26 MB under OpenAI's 50 MB cap and
#: 8 MB under the 36 MB budget.
OPENAI_LARGE_WINDOW_WIRE_BYTES_TRIGGER = 28_000_000

#: Route-classification thresholds mirroring ``pruning.stale_flush_ceilings_for_route``
#: without importing ``pruning``, ``model``, or ``providers`` at module load time.
_WIRE_HIGH_DISCOUNT_RATIO = 0.10
_WIRE_HIGH_DISCOUNT_RATIO_EPSILON = 1e-9
_WIRE_LARGE_WINDOW_MIN = 1_000_000
_WIRE_OPENAI_LARGE_WINDOW_MIN = 400_000
_WIRE_OPENAI_PROVIDERS = frozenset({"openai", "openai-device", "openai-api-key"})

# --- Idle / pre-wake compaction defaults (see ``compaction/idle.py``) -------
#
# Mirrored as literals in ``settings_io`` for the reason DEFAULT_THRESHOLD_TOKENS
# is; ``tests/unit/test_settings_io.py::_consumer_defaults`` pins the pairs.

#: Idle passes are on by default. They cannot fire without the parked
#: advisor's explicit "compact now", and only while
#: the prompt cache is still warm, so the default cost of being on is one
#: cache-READ advisor call per qualifying idle gap.
DEFAULT_IDLE_ENABLED = True

#: Context size an idle pass starts being considered at (the effective figure
#: is ``min(this, 0.6 * T_eff)`` so small windows scale; see
#: ``idle.idle_threshold_for``). 200k because post-compaction contexts measured
#: 135-287k (avg 188.5k, n=27 markers across the live session store; architect
#: audit for this PR): a lower absolute line would sit inside the floor that
#: ordinary passes already leave, and only the growth gate below would stop an
#: idle pass refiring on a context that was just compacted.
DEFAULT_IDLE_THRESHOLD_TOKENS = 200_000

#: Growth required since the last pass (or the last idle-advisor decline)
#: before another idle pass may be considered: ``min(this, 0.25 * T_eff)``. It
#: is THE anti-thrash rule. With the measured 135-287k post-pass floor a 200k
#: threshold alone would refire straight after every pass that landed above
#: it; demanding 60k of NEW material guarantees each idle pass has fresh
#: history to fold, and the pass itself refuses unless at least G/2 tokens
#: would be summarized, so the reclaim always pays for the cold rewrite of the
#: shortened prefix (1.25x input price on a 5m write, 2x on 1h) against an
#: advisor cost of ~0.1x C (a cache read of the warm prefix).
DEFAULT_IDLE_MIN_GROWTH_TOKENS = 60_000


class CompactionSettings(BaseModel):
    """Compaction knobs, mirrored from ``config.yml`` ``values.compaction.*``.

    Two knobs decide WHEN a pass fires — ``threshold_percent`` (fraction of
    the model's context window) and ``threshold_tokens`` (absolute ceiling) —
    and :func:`resolve_threshold_tokens` is the only thing that combines them.
    ``reserve_tokens`` is ``None`` when unset: that provenance (not the value)
    marks the reserve as defaulted, and only an explicit reserve constrains
    the trigger.
    """

    enabled: bool = True
    strategy: Literal["auto", "context-full", "snapcompact", "off"] = Field(
        default="auto",
        description=(
            "Compaction mechanism. 'auto' picks snapcompact for vision models,"
            " else context-full (see resolve_strategy); 'off' disables."
        ),
    )
    reserve_tokens: int | None = Field(
        default=None,
        description=(
            "Min headroom kept after compaction. None = defaulted (the 15%"
            " proportional floor). An EXPLICIT reserve also caps the trigger at"
            " window - reserve, so it can only make compaction fire earlier."
        ),
    )
    keep_recent_tokens: int = Field(
        default=20000, description="Tokens of recent history kept verbatim across a compaction."
    )
    threshold_percent: float = Field(
        default=DEFAULT_THRESHOLD_PERCENT,
        description=(
            "Percentage trigger, as a fraction of the model context window."
            " 0.80 and 80 both mean 80%. Out of range (<= 0 or > 100) falls back"
            " to 0.80 with a warning."
        ),
    )
    threshold_tokens: int = Field(
        default=DEFAULT_THRESHOLD_TOKENS,
        description=(
            "Absolute token trigger. The resolved trigger is the SMALLER of"
            " this and the percentage trigger. Non-positive falls back to"
            " 400000 with a warning."
        ),
    )
    auto_continue: bool = Field(
        default=True,
        description="Schedule a continuation prompt after a successful post-turn pass.",
    )
    mid_turn_enabled: bool = Field(
        default=True, description="Allow threshold compaction at safe tool-loop boundaries."
    )
    # What a RESUMED context is rebuilt from (#3448). ``"full"`` is the
    # historical replay — marker, every verbatim preserved user turn, the
    # carried tier and the whole kept window — and stays the default so every
    # existing session replays byte-identically. ``"card"`` is an opt-in cost
    # trade: the pass stores a short resume card (objective, last actions with
    # outcomes, open items, next step) and replay seats it, plus a small tail
    # of the kept window, INSTEAD of the preserved turns and the full kept
    # window. The price is a guarantee, not only tokens: the operator's
    # verbatim turns (``extract_preserved_user_turns``) stop surviving a
    # resume, so a constraint stated long ago reaches the model only as the
    # summary's paraphrase. The loss is ONE-WAY for the session: the next
    # pass after a card resume harvests preserved turns from the live context,
    # which no longer holds the older ones, so switching back to "full" cannot
    # restore them. Text strategy only — a snapcompact archive's image
    # frames have no card equivalent, so a snapcompact pass never writes one.
    # The LIVE context after a pass is untouched in both modes; only what
    # ``replay_entries(mode="context")`` rebuilds from disk differs.
    resume_replay: Literal["full", "card"] = Field(
        default="full",
        description=(
            "How a resumed session rebuilds context after a compaction. 'full'"
            " re-injects the summary, every preserved user turn verbatim and the"
            " whole kept window. 'card' replays the summary, a short resume card"
            " and a small recent tail instead: far fewer tokens, but the"
            " operator's earlier turns no longer survive verbatim, and switching"
            " back to 'full' does not restore them for this session. Text"
            " strategy only; snapcompact passes always replay in full."
        ),
    )
    # ``None`` — not 0 — is the ordinary-session default, and the distinction
    # is the whole feature. A chat session's images are attachments the user
    # pasted: each one is distinct evidence and there is no "newer view of the
    # same thing" to supersede it, so pruning them would throw away content.
    # A screen-driving surface (the evaluation runner, a browser-driving
    # session) sees the SAME surface again every turn, and there the old
    # frames are dead weight: the old pilot measured 3 visible frames as the
    # only configuration that scored above zero, and every-frame-kept as 0.0
    # at $262. So the knob is opt-in per surface, and ``None`` means the frame
    # prune is not even consulted — ``run_compaction_pass`` with the defaults
    # is byte-identical to a pass without it, which a test pins.
    #
    # EXTENDED, not reversed: ``None`` now means "never prune frames for
    # size-of-CONTEXT reasons", and a byte shed engages underneath it when the
    # request would otherwise be REFUSED outright (``wire_bytes_budget``). The
    # argument above assumes pruning frames costs the user content for no
    # forced reason, which is exactly right up to the wall; at the wall the
    # alternative is not "keep every frame", it is losing the whole session —
    # a session that 413s loses all 42 frames, while the shed keeps 28. The
    # default and the distinct-attachments reasoning are both untouched, and a
    # session under budget still performs no work here at all.
    keep_recent_frames: int | None = Field(
        default=None,
        description=(
            "Screenshots kept verbatim across a compaction pass; older ones are"
            " replaced by a short notice. None = never prune frames (ordinary"
            " sessions, where images are distinct attachments). Screen-driving"
            " surfaces opt in with a small count."
        ),
    )

    # --- Transport size budget (BYTES, not tokens) --------------------------
    #
    # These two are the only knobs in this model measured in bytes, and the
    # separation is deliberate: the token thresholds above answer "how much of
    # the context WINDOW is occupied", these answer "will the HTTP request be
    # accepted". A screenshot-heavy session can sit at 15% of a 1M window and
    # still be over a provider's request cap, because a flat per-image token
    # charge (correct for billing) is blind to base64 length. Never compare a
    # value here against a token figure.
    #
    # Registered in ``settings_io.SETTINGS`` so an operator on a provider with
    # a different cap can move them without editing code.
    wire_bytes_budget: int = Field(
        default=DEFAULT_WIRE_BYTES_BUDGET,
        description=(
            "Hard ceiling on the serialized request in BYTES. Older screenshots"
            " are shed from the rendered history (never from the transcript) to"
            " stay under it. Non-positive disables the shed."
        ),
    )
    wire_bytes_trigger: int = Field(
        default=DEFAULT_WIRE_BYTES_TRIGGER,
        description=(
            "Soft trigger in BYTES: a compaction pass fires once the serialized"
            " request passes this, so a screenshot-heavy session summarises"
            " early instead of shedding frames at the hard budget."
            " Non-positive disables the byte trigger."
        ),
    )

    # --- Speculative compaction advisor (BETA, off by default) -------------
    #
    # Every field below is optional with an inert default, so a config written
    # before this feature validates unchanged AND resolves to byte-identical
    # behaviour: with ``advisor_enabled`` false nothing reads the rest.
    #
    # The advisor exists because the shipped trigger is a SIZE trigger and the
    # thing that actually hurts is a cut landing inside a live task. The
    # operator has explicitly asked to retain capacity up to the trigger ceiling
    # when genuinely needed, so the advisor's answer to a cut landing inside a
    # live task is NOT to lower the ceiling further; it is a semantic second
    # opinion that may only pull the trigger earlier, and only down to
    # ``advisor_floor_tokens``.
    advisor_enabled: bool = Field(
        default=False,
        description=(
            "BETA. Ask the model, off the turn's critical path, whether the"
            " context is at a natural task boundary and worth compacting early."
            " The advice can only make a pass fire EARLIER, never later, and"
            " never below advisor_floor_tokens."
        ),
    )
    advisor_every_n_turns: int = Field(
        default=20,
        description=(
            "Turns between advisor calls. The advisor reads the whole context,"
            " so it is cheap only as a prompt-cache READ; asking every turn"
            " would multiply that by the turn count for advice that changes"
            " slowly."
        ),
    )
    advisor_floor_tokens: int = Field(
        default=200_000,
        description=(
            "Hard floor on the advisor-lowered trigger. The advisor may pull"
            " the trigger down to this and no further, so a confidently wrong"
            " hint costs an early pass, never a compaction treadmill."
        ),
    )
    advisor_trigger_tokens: int = Field(
        default=300_000,
        description=(
            "Context size below which the advisor is not consulted at all."
            " Under it there is no problem to solve and the call would be pure"
            " cost."
        ),
    )
    advisor_min_confidence: float = Field(
        default=0.6,
        description="Hints below this self-reported confidence are discarded, not repaired.",
    )
    advisor_timeout_s: float = Field(
        default=30.0,
        description=(
            "Total budget for one advisor call. Nothing awaits the call, so"
            " this bounds the background task rather than a turn."
        ),
    )
    advisor_max_calls: int = Field(
        default=200,
        description=(
            "Ceiling on advisor calls per session, so a very long run cannot"
            " drift. 0 means NO CALLS (the advisor is off), not 'unlimited' —"
            " deliberately unlike the sibling knobs, where 0 disables a"
            " restriction. This one IS the restriction, so the fail-closed"
            " reading is the safe one: a config that zeroes a spend ceiling"
            " must not thereby remove it."
        ),
    )
    advisor_cooldown_turns: int = Field(
        default=60,
        description=(
            "Turns the advisor is suppressed for after an advisor-triggered"
            " pass. Anti-thrash: the pass just moved the boundary it would be"
            " asked to judge."
        ),
    )

    # --- Idle / pre-wake compaction (see ``compaction/idle.py``) -----------
    #
    # A session that ends a turn above the idle threshold and then sits idle
    # (waiting on a wake, or on the operator) pays a full re-read of its
    # context on the next request, at cache-WRITE price once the provider
    # cache has expired. An idle pass, run shortly before the cache TTL lapses
    # and only on the parked advisor's say-so, lets that next request start on
    # a reduced context instead. Independent of the beta ``advisor_enabled``
    # switch: the parked advisor is a different call asking a different
    # question ("is it safe to fold now that nobody is working?").
    #
    # There is deliberately NO switch for the parked advisor (an
    # ``idle_advisor`` key was removed in PR #3753 review round 1, D2/U5): an
    # idle pass ALWAYS requires its explicit "compact now". Compacting a
    # session nobody is watching, without a model judging whether the moment
    # is safe and what must survive verbatim, is the "lose material
    # information" risk the feature was asked not to take, and a second
    # "advisor off" row only duplicated ``idle_enabled=false`` under a label
    # that read as "idle passes without the advisor". ``idle_enabled`` is the
    # one off switch.
    idle_enabled: bool = Field(
        default=DEFAULT_IDLE_ENABLED,
        description=(
            "Compact an idle session shortly before its prompt cache expires,"
            " so the next wake or message starts on a smaller context. Every"
            " pass needs the parked advisor's yes; never runs for subagents."
        ),
    )
    idle_threshold_tokens: int = Field(
        default=DEFAULT_IDLE_THRESHOLD_TOKENS,
        description=(
            "Context size from which an idle pass is considered (capped at 60%"
            " of the effective compaction threshold)."
        ),
    )
    idle_min_growth_tokens: int = Field(
        default=DEFAULT_IDLE_MIN_GROWTH_TOKENS,
        description=(
            "New context required since the last compaction or idle decline"
            " before another idle pass (capped at 25% of the effective"
            " threshold). The anti-thrash rule."
        ),
    )
    # Prompt-cache keep-alive (``compaction/keepalive.py``). Beside the idle
    # keys because it answers the same question from the other side: idle
    # compaction shrinks a parked prefix before the cache lapses, the
    # keep-alive keeps it from lapsing at all for the sessions that are
    # always about to be used again.
    keepalive_mode: Literal["off", "chief_of_staff", "always_on"] = Field(
        default=DEFAULT_KEEPALIVE_MODE,
        description=(
            "Re-read an idle session's 1-hour prompt cache shortly before it"
            " expires, so the next message starts warm. chief_of_staff: only"
            " the chief-of-staff session; always_on: also the Team Bridge"
            " session; off: never. Never subagents, never while Radient Saver"
            " reduces the session; pings continue while the chief of staff is"
            " paused."
        ),
    )
    keepalive_max_consecutive: int = Field(
        default=DEFAULT_KEEPALIVE_MAX_CONSECUTIVE,
        ge=0,
        description=(
            "Keep-alive requests per idle gap (one every 55 minutes) before the"
            " cache is let go. 0 sends none."
        ),
    )
    keepalive_daily_max: int = Field(
        default=DEFAULT_KEEPALIVE_DAILY_MAX,
        ge=0,
        description="Keep-alive requests per session in any 24 hours. 0 sends none.",
    )

    @model_validator(mode="before")
    @classmethod
    def _migrate_legacy_keys(cls, data: Any) -> Any:
        """Read the superseded ``max_threshold_tokens`` key as ``threshold_tokens``.

        ``max_threshold_tokens`` was a ceiling applied on top of a separate
        absolute trigger. Under the single ``min(percent x window, tokens)``
        rule the absolute knob IS the ceiling, so two keys meant one thing —
        the exact "two competing notions of when to compact" that let a
        resolved trigger disagree with itself. A config carrying the old key
        keeps working (silently dropping a user's explicit ceiling is how a
        session sails past a provider's real serving limit), and the warning
        names the rename so it can be fixed once.
        """
        if not isinstance(data, dict) or "max_threshold_tokens" not in data:
            return data
        data = dict(data)  # never mutate the caller's config dict
        legacy = data.pop("max_threshold_tokens")
        if "threshold_tokens" in data:
            logger.warning(
                "values.compaction.max_threshold_tokens is superseded by threshold_tokens; "
                "ignoring the legacy key because threshold_tokens is set as well"
            )
        else:
            data["threshold_tokens"] = legacy
            logger.warning(
                "values.compaction.max_threshold_tokens is superseded by "
                "threshold_tokens (same meaning: the absolute trigger ceiling); "
                "reading it as threshold_tokens: %s — rename it in config.yml",
                legacy,
            )
        return data


#: Settings whose out-of-range values have already been reported, so a
#: misconfigured session warns once instead of on every turn (the trigger is
#: resolved at every tool-loop boundary).
_WARNED: set[str] = set()


def _warn_once(key: str, message: str, *args: Any) -> None:
    """``logger.warning`` de-duplicated per (setting, value) for the process."""
    if key in _WARNED:
        return
    _WARNED.add(key)
    logger.warning(message, *args)


def resolve_threshold_percent(settings: CompactionSettings) -> float:
    """Validated percentage trigger as a fraction in ``(0, 1]``.

    Two spellings are accepted on purpose: ``0.80`` (the field default, a
    fraction) and ``80`` (what a key named ``*_percent`` invites a user to
    write). Values above 1 are read as percentages, values at or below 1 as
    fractions. Without this, ``threshold_percent: 80`` would resolve to 8000%
    of the window (a trigger that never fires) or ``threshold_percent: 0.8``
    to 0.8% (a session that compacts every turn) depending on which spelling
    the code picked.

    Anything outside ``(0, 100]`` — zero, negative, 250 — falls back to the
    documented default with a warning rather than breaking the session, the
    same posture the config coercion takes for an invalid block.
    """
    raw = float(settings.threshold_percent)
    if raw <= 0.0 or raw > 100.0:
        _warn_once(
            f"threshold_percent={raw}",
            "values.compaction.threshold_percent=%s is out of range (0 < p <= 100); "
            "using the default %s",
            raw,
            DEFAULT_THRESHOLD_PERCENT,
        )
        return DEFAULT_THRESHOLD_PERCENT
    return raw / 100.0 if raw > 1.0 else raw


def resolve_threshold_cap_tokens(settings: CompactionSettings) -> int:
    """Validated absolute trigger in tokens (positive)."""
    raw = int(settings.threshold_tokens)
    if raw <= 0:
        _warn_once(
            f"threshold_tokens={raw}",
            "values.compaction.threshold_tokens=%s is not a positive token count; "
            "using the default %s",
            raw,
            DEFAULT_THRESHOLD_TOKENS,
        )
        return DEFAULT_THRESHOLD_TOKENS
    return raw


def effective_reserve_tokens(window_tokens: int, settings: CompactionSettings) -> int:
    """Reserve that actually applies for a given context window.

    ``max(floor(window * 0.15), settings.reserve_tokens ?? DEFAULT_RESERVE_TOKENS)``
    — the configured reserve is a floor, never a ceiling: small windows get at
    least 15% so the post-compaction context is not squeezed to nothing.
    """
    reserve = settings.reserve_tokens
    if reserve is None:
        reserve = DEFAULT_RESERVE_TOKENS
    return max(int(window_tokens * 0.15), reserve)


def resolve_threshold_tokens(window_tokens: int, settings: CompactionSettings) -> int:
    """Context size at which compaction triggers for this window — THE rule.

    ``min(threshold_percent x window, threshold_tokens)``, clamped to
    ``[1, window - 1]``.

    ``min`` is deliberate: the EARLIER of the two thresholds wins, because the
    two knobs guard different failure modes and each is only meaningful on one
    side of the window-size range.

    - The percentage keeps a small-context model compacting in proportion to
      what it can actually hold: 80% of a 200k window is 160k, and an absolute
      400k trigger there could never fire at all.
    - The absolute ceiling stops a very large window from letting one session
      grow to a size that is slow and expensive on every single request even
      though it technically still fits: at 400k of a 1M window every turn is
      re-sending 400k tokens.

    Which is why a resolved trigger must never be re-derived by a caller. A
    session on a 1M-context model was observed compacting at ~235k — a
    defensive ceiling on top of a second absolute trigger had collapsed to
    23% of the window — throwing away three quarters of its usable context
    per pass, and every one of those unnecessary passes was also an
    opportunity for a compaction bug (the snapcompact image-replay path) to
    destroy the session's history outright.

    An EXPLICIT ``reserve_tokens`` (never the 16384 default, whose provenance
    is ``reserve_tokens is None``) additionally caps the trigger at
    ``window - effective_reserve_tokens``, so a user who demands more
    post-compaction headroom than the percentage leaves gets it. It can only
    pull the trigger earlier; a reserve at or above the window is impossible
    to honour and is ignored rather than resolving to "never compact".
    """
    if window_tokens <= 0:
        return 0
    percent = resolve_threshold_percent(settings)
    trigger = min(int(window_tokens * percent), resolve_threshold_cap_tokens(settings))
    if settings.reserve_tokens is not None:
        reserve = effective_reserve_tokens(window_tokens, settings)
        if 0 < reserve < window_tokens:
            trigger = min(trigger, window_tokens - reserve)
    return max(1, min(trigger, window_tokens - 1))


def resolve_advisor_floor_tokens(window_tokens: int, settings: CompactionSettings) -> int:
    """Lowest trigger the compaction advisor is allowed to ask for.

    Lives beside :func:`resolve_threshold_tokens` because it is the same kind
    of number and must be derived in the same one place. It is a FLOOR, not a
    trigger: :func:`should_compact` takes ``min(threshold, this)``, so the
    advisor moves the trigger down to it and can never move it up.

    Clamped into ``[1, resolve_threshold_tokens(...)]``. The upper clamp is
    what guarantees the "earlier only" posture even when a config sets
    ``advisor_floor_tokens`` above the ordinary trigger (which would otherwise
    read as "compact later when the advisor is on" — a second, competing
    trigger). A non-positive floor is meaningless and falls back to the
    ordinary trigger, i.e. the advisor changes nothing.
    """
    threshold = resolve_threshold_tokens(window_tokens, settings)
    floor = int(getattr(settings, "advisor_floor_tokens", 0) or 0)
    if floor <= 0:
        return threshold
    return max(1, min(floor, threshold))


def should_compact(
    context_tokens: int,
    window_tokens: int,
    settings: CompactionSettings,
    *,
    advisory_ok: bool = False,
    wire_bytes: int = 0,
    model: Any | None = None,
    cache_read_to_write_ratio: float | None = None,
) -> bool:
    """Whether the current context exceeds the compaction threshold.

    Strictly greater-than so a context exactly on the threshold is stable.

    ``window_tokens <= 0`` (unknown window) disables the TOKEN term only. It is
    not a short-circuit for the whole function, because the byte term does not
    depend on knowing the window: a request over the provider's size cap is
    refused whether or not the harness could resolve a context length for the
    route. Guarding both was how an image-heavy session on a model with no
    published window kept 413-ing with the byte trigger configured and inert —
    the one configuration where the backstop is the ONLY trigger there is.

    ``advisory_ok`` is the compaction advisor's ONLY entry point into the
    trigger, and it is deliberately a parameter of THIS function rather than a
    second predicate beside it. The advisor answers "is now a good moment?";
    it does not answer "should we compact?", and a separate
    ``advisor_should_compact()`` would be exactly the trigger drift this
    module's docstring forbids — two functions free to disagree about when a
    pass is due, which is how a 1M-context session ended up firing at 23% of
    its window.

    So an accepted hint lowers the threshold to
    ``min(threshold, resolve_advisor_floor_tokens(...))`` and nothing else.
    That is the same posture an explicit ``reserve_tokens`` already has in
    :func:`resolve_threshold_tokens`: an additional input that can only pull
    the trigger EARLIER, never later, and never past a floor. Every other
    property of the trigger — monotonicity in ``context_tokens`` (which the
    session's cheap upper-bound pre-gate depends on), the strict inequality,
    the disabled/off short-circuit — is untouched, so a future reader citing
    this as precedent should carry those constraints too.

    ``wire_bytes`` is the second input with that posture, and it is here for
    the same reason ``advisory_ok`` is: it is a different QUESTION about the
    same decision ("will the request be accepted?" beside "does the context
    fit the window?"), and a separate ``should_compact_for_size()`` beside
    this one would be exactly the trigger drift the module docstring forbids.
    So it is OR-ed into the one resolved answer, where it can only pull the
    trigger EARLIER.

    The byte term is what makes an image-heavy session compact at all. Its
    token estimate is honest and small — 42 screenshots read as 154,690
    tokens, 15.5% of a 1M window — while the serialized request is 34 MB,
    past the provider's cap. No token threshold can see that, because the
    per-image token charge is flat by design (see
    :func:`~.tokens.estimate_wire_bytes`).

    Monotonicity is preserved in BOTH numeric arguments, which the session's
    cheap upper-bound pre-gate depends on: raising either can only turn a
    ``False`` into a ``True``. Bytes are exact and cheap, so the pre-gate can
    pass the real figure rather than a bound.

    With ``advisory_ok`` false and ``wire_bytes`` 0 (their defaults, and what
    every caller but the plan gate passes) the function is byte-identical to
    its previous form.
    """
    if not settings.enabled or settings.strategy == "off":
        return False
    if window_tokens > 0:
        threshold = resolve_threshold_tokens(window_tokens, settings)
        if advisory_ok and getattr(settings, "advisor_enabled", False):
            threshold = min(threshold, resolve_advisor_floor_tokens(window_tokens, settings))
        if context_tokens > threshold:
            return True
    byte_trigger = resolve_wire_bytes_trigger(
        settings,
        model=model,
        context_window=window_tokens if window_tokens > 0 else None,
        cache_read_to_write_ratio=cache_read_to_write_ratio,
    )
    return byte_trigger > 0 and wire_bytes > byte_trigger


def _is_openai_provider(model: Any | None) -> bool:
    """Whether ``model`` names a first-party OpenAI route without importing ``providers``."""
    if model is None:
        return False
    provider = str(getattr(model, "provider", "") or "").strip().casefold()
    return provider in _WIRE_OPENAI_PROVIDERS


def _is_openai_model_route(model: Any | None) -> bool:
    """Whether ``model`` targets an OpenAI model (first-party or aggregator ``openai/*``)."""
    if _is_openai_provider(model):
        return True
    if model is None:
        return False
    model_id = str(getattr(model, "model_id", "") or "").strip().casefold()
    return model_id.startswith("openai/")


def _is_verified_high_discount_large_window_route(
    *,
    model: Any | None = None,
    context_window: int | None = None,
    cache_read_to_write_ratio: float | None = None,
) -> tuple[bool, bool]:
    """Return ``(is_large_high_discount, is_openai)`` using the verified route gate.

    Mirrors :func:`~local_operator.compaction.pruning.stale_flush_ceilings_for_route`:
    requires finite ``0.0 < cache_read_to_write_ratio <= 0.10`` plus either an
    OpenAI model route (first-party or aggregator ``openai/*``) with
    ``context_window >= 400_000`` or any route with ``context_window >= 1_000_000``.
    Unverified, unpriced, small-window, or low-discount routes fail closed to
    ``(False, False)``.
    """
    if (
        context_window is None
        or cache_read_to_write_ratio is None
        or not math.isfinite(cache_read_to_write_ratio)
        or not (
            0.0
            < cache_read_to_write_ratio
            <= _WIRE_HIGH_DISCOUNT_RATIO + _WIRE_HIGH_DISCOUNT_RATIO_EPSILON
        )
    ):
        return (False, False)
    if _is_openai_model_route(model) and context_window >= _WIRE_OPENAI_LARGE_WINDOW_MIN:
        return (True, True)
    if context_window >= _WIRE_LARGE_WINDOW_MIN:
        return (True, False)
    return (False, False)


def _wire_setting_is_default(settings: Any, field: str, default: int) -> bool:
    """Whether ``field`` on ``settings`` was left at its default (not explicitly set)."""
    if not hasattr(settings, field):
        return True
    fields_set = getattr(settings, "model_fields_set", None)
    if isinstance(fields_set, (set, frozenset)) and field in fields_set:
        return False
    raw = getattr(settings, field, default)
    try:
        return int(raw) == default
    except (TypeError, ValueError):
        return True


def wire_bytes_settings_are_default(settings: Any) -> bool:
    """Whether BOTH wire-byte settings are at their unset defaults.

    Used to decide whether provider-aware stale-flush wire share headroom may
    apply: an operator who explicitly configured either ``wire_bytes_budget`` or
    ``wire_bytes_trigger`` keeps the conservative legacy share (0.65).
    """
    return _wire_setting_is_default(
        settings, "wire_bytes_budget", DEFAULT_WIRE_BYTES_BUDGET
    ) and _wire_setting_is_default(settings, "wire_bytes_trigger", DEFAULT_WIRE_BYTES_TRIGGER)


def resolve_wire_bytes_budget(
    settings: CompactionSettings,
    *,
    model: Any | None = None,
    context_window: int | None = None,
    cache_read_to_write_ratio: float | None = None,
) -> int:
    """THE hard byte ceiling, resolved in one place.

    Same discipline as :func:`resolve_threshold_tokens`: one resolver, no
    caller re-deriving the number from the settings model. A non-positive
    value means "no byte ceiling" and is returned as ``0`` so every caller can
    test it the same way; a garbage value falls back to the default rather
    than disabling the guard silently, because a typo here is the difference
    between a session that recovers and one that 413s forever.

    When ``wire_bytes_budget`` is left at its unset default and the caller
    supplies a verified >=10x cache-discount large-window OpenAI route (direct
    or aggregator ``openai/*``, ``context_window >= 400_000``), resolves to
    :data:`OPENAI_LARGE_WINDOW_WIRE_BYTES_BUDGET` (36 MB under OpenAI's 50 MB
    cap). Every other route — and every explicit user override — stays on
    :data:`DEFAULT_WIRE_BYTES_BUDGET` (24 MB) or the configured value.
    """
    raw = getattr(settings, "wire_bytes_budget", DEFAULT_WIRE_BYTES_BUDGET)
    is_default = _wire_setting_is_default(settings, "wire_bytes_budget", DEFAULT_WIRE_BYTES_BUDGET)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        logger.warning("compaction.wire_bytes_budget is not an integer; using the default")
        value = DEFAULT_WIRE_BYTES_BUDGET
        is_default = True
    if is_default:
        is_large, is_openai = _is_verified_high_discount_large_window_route(
            model=model,
            context_window=context_window,
            cache_read_to_write_ratio=cache_read_to_write_ratio,
        )
        if is_large and is_openai:
            return OPENAI_LARGE_WINDOW_WIRE_BYTES_BUDGET
        return DEFAULT_WIRE_BYTES_BUDGET
    return value if value > 0 else 0


def resolve_wire_bytes_trigger(
    settings: CompactionSettings,
    *,
    model: Any | None = None,
    context_window: int | None = None,
    cache_read_to_write_ratio: float | None = None,
) -> int:
    """THE soft byte trigger, resolved in one place.

    Clamped to the hard budget: a trigger ABOVE the ceiling would mean the
    render seam amputates frames before a proper compaction pass ever fires,
    which inverts the whole design — the soft trigger exists so the session
    summarises with a model call instead of surviving by amputation. Returns
    ``0`` when the byte trigger is disabled.

    When ``wire_bytes_trigger`` is left at its unset default and the caller
    supplies a verified >=10x cache-discount large-window route:

    - OpenAI routes (direct or aggregator ``openai/*``, ``context_window >= 400_000``)
      resolve up to :data:`OPENAI_LARGE_WINDOW_WIRE_BYTES_TRIGGER` (28 MB);
    - non-OpenAI large windows (``context_window >= 1_000_000``) resolve up to
      :data:`LARGE_WINDOW_WIRE_BYTES_TRIGGER` (20 MB).

    Still strictly clamped to the resolved hard budget so an explicit smaller
    ``wire_bytes_budget`` is always honoured.
    """
    raw = getattr(settings, "wire_bytes_trigger", DEFAULT_WIRE_BYTES_TRIGGER)
    is_default = _wire_setting_is_default(
        settings, "wire_bytes_trigger", DEFAULT_WIRE_BYTES_TRIGGER
    )
    try:
        value = int(raw)
    except (TypeError, ValueError):
        logger.warning("compaction.wire_bytes_trigger is not an integer; using the default")
        value = DEFAULT_WIRE_BYTES_TRIGGER
        is_default = True
    if is_default:
        is_large, is_openai = _is_verified_high_discount_large_window_route(
            model=model,
            context_window=context_window,
            cache_read_to_write_ratio=cache_read_to_write_ratio,
        )
        if is_large:
            value = (
                OPENAI_LARGE_WINDOW_WIRE_BYTES_TRIGGER
                if is_openai
                else LARGE_WINDOW_WIRE_BYTES_TRIGGER
            )
    if value <= 0:
        return 0
    budget = resolve_wire_bytes_budget(
        settings,
        model=model,
        context_window=context_window,
        cache_read_to_write_ratio=cache_read_to_write_ratio,
    )
    return min(value, budget) if budget > 0 else value


def compaction_context_tokens(provider_reported: int | None, local_estimate: int) -> int:
    """Context size used for trigger checks.

    ``max(provider_reported, local_estimate)``: provider usage is ground
    truth, but it is *floored by the local estimate* because a compression
    hook can deflate what the provider sees while real stored history grows
    unbounded — trusting the provider alone would then never trigger.
    """
    if provider_reported is None:
        return local_estimate
    return max(provider_reported, local_estimate)


#: A compaction pass counts as having created headroom only when the residual
#: context lands at or below ``RECOVERY_BAND * threshold``. Below the band the
#: pass barely helped and scheduling an auto-continue (or re-firing) would
#: thrash the prompt cache; see the live dead-loop bug it guards against.
RECOVERY_BAND = 0.8


def cleared_headroom(residual_tokens: int, threshold_tokens: int) -> int:
    """Headroom a compaction pass created, negative when it failed to clear.

    ``threshold - residual``; callers pair this with :data:`RECOVERY_BAND`
    (residual must be ``<= RECOVERY_BAND * threshold``) before scheduling an
    auto-continue, so marginal passes never sustain a dead loop.
    """
    return threshold_tokens - residual_tokens


#: The byte-side twin of :data:`RECOVERY_BAND`, and it exists because that
#: constant CANNOT cover the byte trigger. ``RECOVERY_BAND`` is defined on
#: tokens against the token threshold; a pass fired by byte pressure can leave
#: the token residual comfortably inside the token band while the request is
#: still over the byte budget — the token side would then say "headroom
#: created", schedule an auto-continue, and the next turn would fire the byte
#: trigger again on a context nothing had shrunk. That is precisely the live
#: dead-loop ``RECOVERY_BAND`` was added for, arrived at through the new
#: trigger, so the guard has to be restated in the new trigger's own units.
#:
#: Same 0.8 ratio, same meaning: a pass counts as having created byte headroom
#: only when the residual request lands at or below ``0.8 x`` the soft byte
#: trigger.
#:
#: This is the ACCEPTANCE line only. Where a pass AIMS is
#: :data:`WIRE_LANDING_BAND`, which is lower: the cut and capture elision used
#: to aim here as well, and a pass that lands exactly on the acceptance line
#: is back at the trigger three screenshots later.
WIRE_RECOVERY_BAND = 0.8


def cleared_wire_headroom(
    residual_bytes: int,
    settings: CompactionSettings,
    *,
    model: Any | None = None,
    context_window: int | None = None,
    cache_read_to_write_ratio: float | None = None,
) -> bool:
    """Whether a pass created real BYTE headroom, for the auto-continue gate.

    Returns ``True`` when the byte trigger is disabled, so a session that
    never opted into byte pressure keeps exactly the token-only behaviour it
    has today — this must not become a second veto on ordinary text sessions.

    Otherwise the residual must sit at or below
    ``WIRE_RECOVERY_BAND * trigger``. A pass that shaved a screenshot or two
    and is still near the trigger has NOT recovered, and scheduling a
    continuation on it re-enters the same pass next turn.
    """
    trigger = resolve_wire_bytes_trigger(
        settings,
        model=model,
        context_window=context_window,
        cache_read_to_write_ratio=cache_read_to_write_ratio,
    )
    if trigger <= 0:
        return True
    return residual_bytes <= WIRE_RECOVERY_BAND * trigger


#: Where a byte-fired pass AIMS, as a share of the soft byte trigger: the size
#: the byte-aware cut and capture elision land the kept window at. A separate
#: number from :data:`WIRE_RECOVERY_BAND` because the two answer different
#: questions and sharing one constant made the landing as shallow as the
#: acceptance line allows:
#:
#: - ``WIRE_RECOVERY_BAND`` is the ACCEPTANCE line ("did this pass create any
#:   real headroom?", read by the auto-continue gate). It has to tolerate a
#:   pass the cut's protections stopped short, so it sits high.
#: - This is the TARGET. Whatever is left between it and the trigger is all
#:   the room the session has before the next byte-fired pass, and every pass
#:   rewrites the prompt prefix, so that room is what sets how often the
#:   prompt cache is lost.
#:
#: Aiming at the acceptance line left ``0.2 x 16 MB = 3.2 MB``, which is fewer
#: than three 1280x720 PNG screenshots (median 1.24 MB as base64 on the
#: episode below). Measured on three recorded long screen-driving episodes
#: (local-operator 18af15e938a8): 25 / 18 / 11 byte-fired passes, the first at
#: only ~35k-71k tokens of a 400k token threshold; prompt-cache share of input
#: fell from 99-100% on the request before a pass to 18-20% on the request
#: after, and those first-after-pass requests carried 76-89% of each episode's
#: uncached input.
#:
#: Sized by replaying the longest of those episodes (361 tool turns, 121
#: screenshots) through the real gate, cut walk and elision, varying only
#: this share. A replay, not a live run:
#:
#: ====== ====== ================== ================= ================
#: share  passes screenshots between room left, median raw frames kept
#: ====== ====== ================== ================= ================
#: 0.8    25     4 (min 3)          3.9-4.3 MB        10
#: 0.625  17     6 (min 5)          6.5-6.8 MB        8
#: 0.5    14     7-8 (min 7)        8.3-8.5 MB        6
#: 0.375  11     9.5-10 (min 9)     10.2-10.6 MB      4-5
#: 0.25   9-10   11 (min 10)        12.3-12.6 MB      3
#: ====== ====== ================== ================= ================
#:
#: (0.8 reproduces the 25 passes the episode recorded.) On this replay the
#: saving flattens while the raw frames a pass keeps go on falling:
#: 0.8 -> 0.5 removes 11 passes for 4 frames,
#: 0.5 -> 0.25 removes 4-5 more for another 3. Half the trigger is where a
#: pass keeps as much image history as the room it buys, and it is past the
#: steep part of that curve; a lower share is a reasonable retune if live
#: sessions show six raw frames is more than they use.
#:
#: Superseded captures are elided first and the cut only moves for the
#: shortfall (see ``cutpoint.advance_cut_to_wire_band``), and the newest frame
#: and user-attached images are never traded for the target, so a lower
#: target costs older raw frames (they move into the archive), not the
#: current observation.
#:
#: MUST stay at or below ``WIRE_RECOVERY_BAND``: a pass that lands exactly on
#: target and is then judged "no headroom" would have its auto-continue
#: suppressed, the dead loop that constant exists to prevent.
#: :func:`wire_landing_bytes` enforces the relation rather than trusting it.
WIRE_LANDING_BAND = 0.5


def wire_landing_bytes(
    settings: CompactionSettings,
    *,
    model: Any | None = None,
    context_window: int | None = None,
    cache_read_to_write_ratio: float | None = None,
) -> int:
    """Byte size a byte-fired pass aims to leave the request at; 0 = disabled.

    The ONE definition of the landing target for the two places that must
    agree on it, the byte-aware cut and capture elision at the commit. ``0``
    when the byte trigger is disabled, so a session that never opted into
    byte pressure does no byte-side work at all.

    Clamped to the acceptance band so retuning either constant alone can never
    produce a pass that hits its target and still fails
    :func:`cleared_wire_headroom`.
    """
    trigger = resolve_wire_bytes_trigger(
        settings,
        model=model,
        context_window=context_window,
        cache_read_to_write_ratio=cache_read_to_write_ratio,
    )
    if trigger <= 0:
        return 0
    return int(min(WIRE_LANDING_BAND, WIRE_RECOVERY_BAND) * trigger)


def resolve_strategy(
    settings: CompactionSettings, model: Any
) -> Literal["context-full", "snapcompact"]:
    """Concrete strategy for one model: ``snapcompact`` iff the setting says
    so, or ``auto`` and the model reads images; else ``context-full``.

    ``model`` is duck-typed (only ``supports_images`` and
    ``supports_images_stated`` are read) so this module never imports harness
    types; ``strategy == "off"`` is gated by the caller (:func:`should_compact`)
    and resolves to ``context-full`` here.

    ``auto`` needs a STATED image capability, not the spec's default: the
    archive is replayed as image frames, so a model nothing described that
    turns out to be text-only would lose the archived middle of its
    conversation for good — the refusal degrade strips the frames, and nothing
    is left in their place (PR #3071 QA Q2). A stand-in without the
    ``supports_images_stated`` attribute keeps the old reading.
    """
    if settings.strategy == "snapcompact":
        return "snapcompact"
    if (
        settings.strategy == "auto"
        and getattr(model, "supports_images", False)
        and getattr(model, "supports_images_stated", True)
    ):
        return "snapcompact"
    return "context-full"
