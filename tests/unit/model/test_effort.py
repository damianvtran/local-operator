"""Which reasoning-effort levels each model offers, and how they cycle.

The table these exercise is transcribed from the providers' own docs (see
``local_operator.model.effort``), so the tests below are about the two things
transcription cannot guarantee on its own: that the RIGHT ladder reaches the
right model — an over-generous one is an HTTP 400 on every turn, a stingy one
silently withholds a level the user is paying for — and that a level can never
outlive the model it was chosen for.
"""

from __future__ import annotations

from typing import Any

import pytest

from local_operator.config import ConfigManager
from local_operator.model.configure import build_model_spec
from local_operator.model.effort import (
    EFFORT_ORDER,
    configured_effort,
    default_effort,
    next_effort,
    resolve_effort,
    resolve_effort_in,
    supported_efforts,
)


class TestTheLadderIsPerModel:
    """ "A supported effort level for the current model" — the set is not global."""

    @pytest.mark.parametrize(
        ("model_id", "levels"),
        [
            # Anthropic's three ladders, from the effort doc's per-level model
            # lists: 4.5 got neither extension, 4.6 got `max` only, and 4.7
            # onwards plus every generation-5 tier got both.
            ("claude-opus-4-5-20251101", ("low", "medium", "high")),
            ("claude-sonnet-4-6", ("low", "medium", "high", "max")),
            ("claude-opus-4-7", ("low", "medium", "high", "xhigh", "max")),
            ("claude-opus-5", ("low", "medium", "high", "xhigh", "max")),
            # A tier no list in this repo enumerates. The pattern reads the
            # GENERATION, which is what stopped `claude-fable-5` slipping past
            # the sampling rule the same way.
            ("claude-fable-5", ("low", "medium", "high", "xhigh", "max")),
            # OpenAI: gpt-5.4's model page states none/low/medium/high/xhigh.
            ("gpt-5.4", ("none", "low", "medium", "high", "xhigh")),
            ("gpt-5.5", ("none", "low", "medium", "high", "xhigh")),
            # GPT-6's model page and a live Codex 400 agree: none/minimal
            # are invalid, and max is supported. The offline generation
            # fallback must not silently inherit GPT-5's incompatible floor.
            ("gpt-6-astra", ("low", "medium", "high", "xhigh", "max")),
            ("openai/gpt-6-astra", ("low", "medium", "high", "xhigh", "max")),
            ("gpt-6-new-tier", ("low", "medium", "high", "xhigh", "max")),
            ("gpt-7-preview", ("low", "medium", "high", "xhigh", "max")),
            ("gpt-10", ("low", "medium", "high", "xhigh", "max")),
            # The o-series predates the extended vocabulary.
            ("o3", ("low", "medium", "high")),
            ("o4-mini", ("low", "medium", "high")),
        ],
    )
    def test_each_family_gets_its_own_documented_set(
        self, model_id: str, levels: tuple[str, ...]
    ) -> None:
        assert supported_efforts(model_id) == levels

    @pytest.mark.parametrize(
        "model_id",
        [
            "gpt-4.1",  # no reasoning at all
            "claude-3-5-sonnet-20241022",  # predates the effort parameter
            "gemini-2.5-pro",  # thinks, but not through a named tier we can send
            "deepseek-reasoner",  # reasons at a depth the API does not expose
        ],
    )
    def test_a_model_without_the_knob_offers_nothing(self, model_id: str) -> None:
        """Empty, not a default set. A level offered here would be a level the
        request cannot carry, which is a status band asserting a depth of
        thought that is not in force."""
        assert supported_efforts(model_id) == ()
        assert default_effort(model_id) is None

    def test_the_aggregator_prefix_resolves_to_the_same_model(self) -> None:
        """The ladder is a property of the MODEL, not of the route to it —
        the rule `supports_sampling_params` already follows."""
        assert supported_efforts("anthropic/claude-opus-5") == supported_efforts("claude-opus-5")
        assert supported_efforts("openrouter/openai/gpt-5.4") == supported_efforts("gpt-5.4")

    def test_every_level_named_is_a_level_the_ladder_knows(self) -> None:
        """The cycle order is the shared vocabulary; a family that invented a
        word outside it would cycle into a value nothing can sort."""
        for model_id in ("claude-opus-5", "gpt-5.4", "o3", "claude-sonnet-4-6"):
            assert set(supported_efforts(model_id)) <= set(EFFORT_ORDER)
            ranks = [EFFORT_ORDER.index(level) for level in supported_efforts(model_id)]
            assert ranks == sorted(ranks), model_id


class TestTheSpecCarriesIt:
    """``build_model_spec`` is the one place the ladder is derived."""

    def test_anthropic_boots_on_its_documented_default(self) -> None:
        """`high` is seeded rather than left blank because Anthropic documents
        sending it as identical to omitting the parameter — so the band states
        a real level from the first frame without changing the request."""
        spec = build_model_spec("anthropic", "claude-opus-5")
        assert spec.reasoning_effort == "high"
        assert spec.reasoning_efforts == ("low", "medium", "high", "xhigh", "max")

    @pytest.mark.parametrize(
        ("hosting", "model_id"),
        [("anthropic", "claude-opus-5-5"), ("openrouter", "anthropic/claude-opus-5.5")],
    )
    def test_opus_5_5_boots_on_medium_its_documented_default(
        self, hosting: str, model_id: str
    ) -> None:
        """The doc: "defaults to `high` (`medium` on Claude Opus 5.5)". The seed is
        SENT as `output_config.effort`, so the forward-reading 5+ arm's `high`
        would run every turn on the suggested default model one rung too high."""
        assert default_effort(model_id) == "medium"
        assert supported_efforts(model_id) == ("low", "medium", "high", "xhigh", "max")
        spec = build_model_spec(hosting, model_id)
        # The direct route seeds the table default; an aggregator route seeds
        # nothing by design (see `build_model_spec`), so it must not gain `high`.
        assert spec.reasoning_effort == ("medium" if hosting == "anthropic" else None)
        # Its neighbours keep `high`: the arm is exact, not a 5.x widening.
        assert default_effort("claude-opus-5") == "high"
        assert default_effort("claude-opus-5-55") != "medium"
        # Review round 2, NIT 3, decided: a punctuated suffix after 5.5 is the
        # same model generation (a snapshot, a point release), so it inherits
        # 5.5's documented default rather than falling through to the 5+ arm.
        assert default_effort("claude-opus-5-5-1") == "medium"
        assert default_effort("claude-opus-5.5-20260901") == "medium"

    @pytest.mark.parametrize(
        ("hosting", "model_id", "seeded"),
        [
            ("anthropic", "claude-haiku-5-5", "medium"),
            ("anthropic", "claude-haiku-5-5-20261101", "medium"),
            ("anthropic", "claude-haiku-5.5-20261101", "medium"),
            ("bedrock", "ca.anthropic.claude-haiku-5-5", "medium"),
            ("bedrock", "global.anthropic.claude-haiku-5-5", "medium"),
            # An aggregator route seeds nothing by design (see `build_model_spec`);
            # what matters is that it does not gain `high` either.
            ("openrouter", "anthropic/claude-haiku-5.5", None),
        ],
    )
    def test_haiku_5_5_boots_on_medium_its_documented_default(
        self, hosting: str, model_id: str, seeded: str | None
    ) -> None:
        """The doc: "Claude Opus 5.5 and Claude Haiku 5.5 default to medium", and
        sending the default equals omitting it. Haiku 5.5 used to fall through to
        the 5+ arm and SEND `high` on every turn -- measured on Bedrock at 1.78x
        Claude Code's cost against 1.19x at `medium`, accuracy indistinguishable."""
        assert default_effort(model_id) == "medium"
        assert supported_efforts(model_id) == ("low", "medium", "high", "xhigh", "max")
        assert build_model_spec(hosting, model_id).reasoning_effort == seeded

    @pytest.mark.parametrize(
        ("model_id", "expected"),
        [
            # The neighbours the widened arm must not reach.
            ("claude-haiku-4-5-20251001", None),
            ("claude-haiku-5", "high"),
            ("claude-sonnet-5-5", "high"),
            ("claude-sonnet-5.5", "high"),
            ("claude-haiku-5-55", "high"),
            ("claude-fable-5-2", "high"),
        ],
    )
    def test_the_medium_arm_stays_exact_to_its_two_tiers(
        self, model_id: str, expected: str | None
    ) -> None:
        assert default_effort(model_id) == expected

    def test_openai_boots_with_no_level_claimed(self) -> None:
        """OpenAI's default is per snapshot — `none` on gpt-5.4, `medium` on
        gpt-5.5 — so seeding either would put a level on the band that half the
        family is not running."""
        spec = build_model_spec("openai", "gpt-5.4")
        assert spec.reasoning_effort is None
        assert spec.reasoning_efforts == ("none", "low", "medium", "high", "xhigh")

    def test_a_ladder_makes_a_model_a_reasoning_model(self) -> None:
        """`claude-opus-5` matches none of the name markers — it says neither
        "thinking" nor "reasoner" — so before the ladder the band reported
        nothing at all for the deepest-reasoning model the app ships with."""
        assert build_model_spec("anthropic", "claude-opus-5").reasoning is True
        assert build_model_spec("openai", "gpt-4.1").reasoning is False

    def test_a_model_without_a_ladder_carries_neither_field(self) -> None:
        spec = build_model_spec("openai", "gpt-4.1")
        assert spec.reasoning_efforts == ()
        assert spec.reasoning_effort is None


class TestALevelCannotOutliveItsModel:
    """The guard behind `/model`, `/reload` and every fallback hop."""

    def test_a_shared_level_carries_across(self) -> None:
        assert resolve_effort("gpt-5.4", "medium") == "medium"

    def test_a_level_above_the_targets_ceiling_clamps_to_the_ceiling(self) -> None:
        """`xhigh` on a model whose ladder stops at `high` is a 400 on the very
        request a fallback was supposed to rescue."""
        assert resolve_effort("claude-opus-4-5-20251101", "xhigh") == "high"
        assert resolve_effort("claude-opus-4-5-20251101", "max") == "high"

    def test_none_clamps_to_the_floor_rather_than_escalating_to_the_default(self) -> None:
        """`none` is not a level like the others — it is the user saying do not
        reason. Resolving it to the target's default sent someone who had turned
        reasoning OFF on an OpenAI model to Anthropic's `high` on a failover hop:
        a bill they had explicitly opted out of, with no keystroke and no notice.
        The floor of the target's ladder is the nearest thing it can express."""
        assert resolve_effort("claude-opus-5", "none") == "low"
        assert resolve_effort("o3", "none") == "low"
        assert resolve_effort("gpt-6-astra", "none") == "low"
        assert resolve_effort("gpt-6-astra", "minimal") == "low"
        assert resolve_effort("gpt-6-astra", "max") == "max"

    def test_an_unrecognised_value_still_falls_back_to_the_default(self) -> None:
        """Stale state or a hand-edited config: there is no rung to clamp
        toward, so the model's own default is the only honest answer."""
        assert resolve_effort("claude-opus-5", "turbo") == "high"

    def test_a_model_without_a_ladder_drops_it_entirely(self) -> None:
        assert resolve_effort("gpt-4.1", "high") is None

    def test_nothing_requested_means_the_models_own_default(self) -> None:
        assert resolve_effort("claude-opus-5", None) == "high"
        assert resolve_effort("gpt-5.4", None) is None


class TestTheCycleOrder:
    """``shift+tab`` walks the ladder upward and wraps."""

    def test_it_steps_up_one_rung_at_a_time(self) -> None:
        levels = supported_efforts("claude-opus-5")
        assert next_effort(levels, "low") == "medium"
        assert next_effort(levels, "medium") == "high"
        assert next_effort(levels, "high") == "xhigh"
        assert next_effort(levels, "xhigh") == "max"

    def test_the_top_wraps_to_the_bottom(self) -> None:
        """A cycle with a dead end is a control the user has to reason about."""
        levels = supported_efforts("claude-opus-5")
        assert next_effort(levels, "max") == "low"

    def test_a_full_cycle_visits_every_level_once(self) -> None:
        levels = supported_efforts("gpt-5.4")
        seen = []
        current = levels[0]
        for _ in range(len(levels)):
            seen.append(current)
            current = next_effort(levels, current)
        assert seen == list(levels)
        assert current == levels[0]

    def test_from_unset_it_starts_in_the_middle_not_at_index_zero(self) -> None:
        """On OpenAI index 0 is `none`: a user pressing the key to FIND the
        control would have turned reasoning off with their first press."""
        assert next_effort(supported_efforts("gpt-5.4"), None) == "medium"
        assert next_effort(supported_efforts("claude-opus-5"), None) == "medium"

    def test_from_unset_it_lands_on_the_middle_of_the_real_rungs(self) -> None:
        """The `medium`-only guard was insufficient once ladders stopped coming
        only from the table.

        A provider listing can state a ladder with no `medium` at all: over a
        live 424-row OpenRouter pull, 45 of 153 stated ladders start at `none`
        and 8 of those lack `medium` — `mistralai/mistral-small-2603` is
        `('none','high')`. The old fallthrough to `levels[0]` landed the very
        first `shift+tab` on `none`, silently turning reasoning OFF on a press
        the user made to discover the control, with the status band as the only
        receipt. That is precisely what the guard exists to prevent.

        Skipping `none` fixed that, but it still answered the CHEAPEST rung:
        Kimi's `low/high/max` landed on `low` for a press that selected nothing
        (design review D-01). The middle rung is the only answer that asserts
        nothing about a default the provider did not state; an even count takes
        the upper middle.
        """
        assert next_effort(("none", "high"), None) == "high"
        assert next_effort(("none", "low"), None) == "low"
        assert next_effort(("none", "low", "high"), None) == "high"
        # `medium` still wins when the ladder has it, including one starting at
        # `none` — 37 of those 45 ladders are safe for this reason.
        assert next_effort(("none", "low", "medium", "high"), None) == "medium"

    def test_a_ladder_without_medium_starts_on_its_middle_rung(self) -> None:
        """Kimi's stated ladder is `low/high/max`; design review D-01 measured
        that the first press landed on `low`, the cheapest rung, for a user who
        had not chosen anything — an undocumented claim about the default, one
        rung below the middle.
        """
        assert next_effort(("low", "high", "max"), None) == "high"
        assert next_effort(("none", "low", "high", "max"), None) == "high"

    def test_none_stays_reachable_by_cycling_and_when_it_is_the_only_rung(self) -> None:
        """Skipping `none` is about the DISCOVERY press, not about denying it.

        `none` is a legitimate choice — it is just not one to make on a user's
        behalf. It stays reachable by cycling round to it and by an explicit
        `/effort none`, and a ladder offering nothing else still answers it
        rather than leaving the key dead.
        """
        assert next_effort(("none", "high"), "high") == "none"
        assert next_effort(("none",), None) == "none"

    def test_a_none_only_ladder_answers_none_from_every_entry_state(self) -> None:
        """The one branch whose behaviour contradicts the function's headline promise.

        `next_effort` promises never to hand a user `none` on a discovery press,
        and a `('none',)` ladder is the documented exception: there is nothing
        else to offer, so answering anything else would mean inventing a rung
        the model rejects, and answering nothing would leave the key dead.

        Pinned from ALL THREE entry states because they take three different
        code paths — the unset fallback, the wrap arithmetic, and the
        unrecognised-current reset — and the promise-contradicting answer has to
        be the deliberate one on each, not an accident of one of them. No live
        row has this shape today (0 of 21 distinct ladders in a 424-row pull),
        which is exactly why prose alone was holding it.
        """
        assert next_effort(("none",), None) == "none"
        assert next_effort(("none",), "none") == "none"
        # A level the model no longer supports resets the cycle, and the reset
        # lands on `none` here for want of anywhere else to land.
        assert next_effort(("none",), "high") == "none"

    def test_a_level_the_model_no_longer_supports_restarts_the_cycle(self) -> None:
        """Stale state cannot wedge the key: an unrecognised current value is
        treated as unset rather than raising or sticking."""
        assert next_effort(supported_efforts("o3"), "xhigh") == "medium"

    def test_an_empty_ladder_cycles_to_nothing(self) -> None:
        assert next_effort((), "high") is None


#: Every Anthropic model the effort doc lists as supporting the parameter, read
#: from https://platform.claude.com/docs/en/build-with-claude/effort on
#: 2026-08-11. Transcribed here rather than derived from the table under test,
#: which is the whole point: the table is an interpretation of this list, and a
#: test that re-derived it could only ever agree with itself.
_DOC_SUPPORTED = {
    # Added from the same page read 2026-09-24: "Claude Opus 5.5 supports all
    # five effort levels, and `medium` is the default".
    "claude-opus-5-5",
    # Added from the same page read 2026-09-29: "Claude Sonnet 5.5 supports all
    # five effort levels, and `high` is the default on the Claude API".
    "claude-sonnet-5-5",
    # Added from the same page read 2026-11-20: "Claude Haiku 5.5 supports all
    # five effort levels, and `medium` is the default".
    "claude-haiku-5-5",
    "claude-fable-5",
    "claude-mythos-5",
    "claude-mythos-preview",
    "claude-opus-5",
    "claude-opus-4-8",
    "claude-opus-4-7",
    "claude-opus-4-6",
    "claude-sonnet-5",
    "claude-sonnet-4-6",
    "claude-opus-4-5-20251101",
}


def test_no_shipped_anthropic_row_gets_a_ladder_the_doc_does_not_grant_it() -> None:
    """Closure over the REGISTRY, not over ids the table is known to route.

    The parametrized cases above pin the author's reading; this pins the
    contract, and it is the assertion that was missing when `\\d{2,}` in the
    4.7+ arm swallowed the 8-digit snapshot date in `claude-opus-4-20250514`
    and handed two shipped rows — one of them `recommended` — a five-rung
    ladder plus an `output_config` key on every single request.

    It also fails forward: a registry row added ahead of the table shows up
    here rather than in a provider's 400.
    """
    from local_operator.model.registry import anthropic_models

    over_granted = sorted(
        model_id
        for model_id in anthropic_models
        if supported_efforts(model_id) and model_id not in _DOC_SUPPORTED
    )
    assert over_granted == [], over_granted


def test_a_snapshot_date_is_not_read_as_a_generation_number() -> None:
    """The specific shape that broke it, kept as its own case because the
    registry closure above would go quiet the day those rows are retired."""
    assert supported_efforts("claude-opus-4-20250514") == ()
    assert supported_efforts("claude-sonnet-4-20250514") == ()
    # …while the forward-reading intent survives: a real generation 4.10 would
    # still be read as 4.7-or-later.
    assert supported_efforts("claude-opus-4-10") == ("low", "medium", "high", "xhigh", "max")


class TestTheDottedSpellingReachesTheSameLadder:
    """The route invariant the module's own docstring claims, actually held.

    ``effort.py`` opens by saying the table is keyed on the model rather than
    the provider fronting it, so ``anthropic/claude-opus-5`` through OpenRouter
    is the same model with the same knob. That was false by PUNCTUATION: the
    arms were written against Anthropic's hyphenated snapshot ids and OpenRouter
    spells the same generations with a dot, so eight rows silently lost their
    ladder on the aggregator route and nothing tested the dotted spelling.
    """

    @pytest.mark.parametrize(
        ("dotted", "hyphenated"),
        [
            ("anthropic/claude-opus-4.5", "claude-opus-4-5"),
            ("anthropic/claude-opus-4.6", "claude-opus-4-6"),
            ("anthropic/claude-sonnet-4.6", "claude-sonnet-4-6"),
            ("anthropic/claude-opus-4.7", "claude-opus-4-7"),
            ("anthropic/claude-opus-4.8", "claude-opus-4-8"),
            # The `:batch` twins route to the same model and must agree with it.
            ("anthropic/claude-opus-4.6:batch", "claude-opus-4-6"),
        ],
    )
    def test_a_dot_and_a_hyphen_name_the_same_generation(
        self, dotted: str, hyphenated: str
    ) -> None:
        assert supported_efforts(dotted) == supported_efforts(hyphenated)
        assert supported_efforts(dotted) != ()
        assert default_effort(dotted) == default_effort(hyphenated)

    def test_the_wider_separator_still_cannot_swallow_a_snapshot_date(self) -> None:
        """The `\\d{2,3}` bound is what keeps `claude-opus-4-20250514` — a
        shipped registry row that is NOT on the doc's supported list — from
        reading as "generation 4.7 or later" and sending an effort key on every
        request. Widening the separator to `[.-]` must not reopen that door,
        from either spelling."""
        assert supported_efforts("claude-opus-4-20250514") == ()
        assert supported_efforts("claude-sonnet-4-20250514") == ()
        assert supported_efforts("claude-opus-4.20250514") == ()


class TestTheRadientRouterLadder:
    """The unrankable ``auto`` sentinel's behaviour across all three rung helpers.

    ``auto`` is deliberately NOT in :data:`EFFORT_ORDER` -- it is not a depth, it
    delegates the level to the server -- so every helper that ranks a rung has to
    have a defined answer for it. These are those answers, pinned once for the
    Radient router ladder (``configure.ROUTER_EFFORT_LADDERS``) rather than
    discovered by whichever call site happens to exercise them first.
    """

    #: The ladder the Radient router route builds, spelled here so the assertions
    #: read as the exact tuple the source ships.
    LADDER = ("auto", "none", "minimal", "low", "medium", "high", "xhigh", "max")

    def test_the_cycle_moves_up_out_of_the_sentinel(self) -> None:
        """A press on the dial from ``auto`` steps to ``none`` -- the sentinel is
        the floor of the cycle (index 0), and ``next_effort`` uses ``index+1``,
        which is safe on an unrankable member."""
        assert next_effort(self.LADDER, "auto") == "none"

    def test_a_bare_press_starts_on_a_real_rung(self) -> None:
        """Nothing selected starts on ``medium`` -- a real rung, never ``auto``,
        for the same reason ``none`` is skipped: the discovery press must land on
        a depth, not on a delegation it cannot see."""
        assert next_effort(self.LADDER, None) == "medium"

    def test_the_clamp_keeps_the_sentinel_because_the_route_accepts_it(self) -> None:
        """``auto`` is a MEMBER of this ladder, so a carried ``auto`` is kept
        rather than clamped away -- the membership check runs before the ranking
        that skips unrankable words."""
        assert resolve_effort_in(self.LADDER, "auto", "auto") == "auto"

    def test_an_off_vocabulary_request_falls_back_to_the_ladder_default(self) -> None:
        """A typo clamps to the ladder's own default, ``auto`` -- which the route
        accepts, so the fallback is a real answer rather than a dropped level."""
        assert resolve_effort_in(self.LADDER, "auto", "turbo") == "auto"

    def test_a_rankable_request_is_kept_or_clamped_to_a_real_rung(self) -> None:
        """Every real level on Radient's 8-rung ladder is honoured verbatim; on
        a narrower sentinel-led ladder the clamp skips ``auto`` and lands on the
        nearest real rung."""
        for rung in self.LADDER:
            assert resolve_effort_in(self.LADDER, "auto", rung) == rung
        # Narrower sentinel-led ladder: `xhigh` clamps to `high`, never `auto`.
        assert resolve_effort_in(("auto", "low", "medium", "high"), "auto", "xhigh") == "high"


class TestClampingAgainstAnExplicitLadder:
    """``resolve_effort_in`` — the clamp a caller aims at its OWN ladder.

    Extracted because the ladder can now come from a provider's listing rather
    than from the table, and a failover hop that clamps against the table while
    the spec offers something else is a silent loss of depth beneath a status
    band still naming the level.
    """

    def test_it_clamps_within_the_ladder_it_was_given(self) -> None:
        """Not within the table's ladder for the same model. `gpt-5.4-pro` on
        OpenRouter takes only medium/high/xhigh, so a carried `low` must land on
        `medium` — the table would have kept `low`, a rung the route rejects."""
        assert resolve_effort_in(("medium", "high", "xhigh"), "medium", "low") == "medium"

    def test_an_unrankable_rung_is_skipped_rather_than_raised(self) -> None:
        """The bug this hardening exists for: the requested word was guarded but
        every LADDER member was fed to `EFFORT_ORDER.index` unguarded, so a
        vocabulary this build does not know raised `ValueError` — on the
        failover hop, i.e. on the request that was meant to rescue the turn."""
        assert resolve_effort_in(("low", "turbo", "high"), "high", "medium") == "low"

    def test_a_wholly_unrankable_ladder_falls_back_to_the_default(self) -> None:
        """Nothing to clamp toward at all, so the caller's own default is the
        only honest answer — never an exception."""
        assert resolve_effort_in(("turbo", "warp"), "turbo", "medium") == "turbo"

    def test_an_empty_ladder_is_a_model_with_no_knob(self) -> None:
        assert resolve_effort_in((), None, "high") is None

    def test_the_table_backed_wrapper_still_answers_identically(self) -> None:
        """`resolve_effort` is now a thin wrapper, so one algorithm serves both
        callers and they cannot drift apart."""
        for requested in ("none", "low", "medium", "xhigh", "max", "turbo", None):
            assert resolve_effort("claude-opus-5", requested) == resolve_effort_in(
                supported_efforts("claude-opus-5"), default_effort("claude-opus-5"), requested
            )


class TestConfiguredEffort:
    """``configured_effort`` — the one reader of the ``model_effort`` key.

    The registered key is the only vocabulary; this function just resolves it
    and normalises the value. What matters most here is the property a rewrite
    is most likely to lose: it sits on the BOOT path (``_prepare`` and
    ``bootstrap.resolve_model_configuration``), so it must NEVER raise. A
    broken, missing or hand-edited config degrades to "no opinion" — exactly
    the behaviour before the key existed — rather than failing a launch.
    """

    @staticmethod
    def _stored(tmp_path, value: Any) -> ConfigManager:
        """A manager holding ``value`` at the key, as a hand-edit would.

        ``set_config_value`` rather than the ``write_setting`` facade, because
        the facade VALIDATES: a mis-cased or off-vocabulary value can only get
        into the file by hand, which is the case this reader has to survive.
        """
        manager = ConfigManager(tmp_path)
        manager.set_config_value("model_effort", value)
        return manager

    def test_absent_key_is_no_opinion(self, tmp_path) -> None:
        assert configured_effort(ConfigManager(tmp_path)) is None

    def test_empty_and_whitespace_are_no_opinion(self, tmp_path) -> None:
        """The registry's own "no opinion" is the empty string, and the reader
        must agree with the schema rather than inventing a second spelling."""
        assert configured_effort(self._stored(tmp_path, "")) is None
        assert configured_effort(self._stored(tmp_path, "   ")) is None

    def test_a_level_is_normalised_to_lowercase(self, tmp_path) -> None:
        assert configured_effort(self._stored(tmp_path, "High")) == "high"

    def test_an_unknown_word_is_passed_through(self, tmp_path) -> None:
        """Deliberately NOT validated away: ``resolve_effort_in`` answers an
        off-vocabulary request with the model's own default, so a typo degrades
        to the model default instead of raising on the boot path — and the
        settings page can still show the user the odd token they stored."""
        assert configured_effort(self._stored(tmp_path, "turbo")) == "turbo"

    def test_it_never_raises(self) -> None:
        """A manager that cannot answer, and the crudest wrong type, both mean
        "no configured effort". This is the one property a boot path cannot
        compromise on."""
        assert configured_effort(None) is None
        assert configured_effort(object()) is None

    def test_a_yaml_null_is_no_opinion_not_the_none_rung(self, tmp_path) -> None:
        """B1: ``model_effort:`` with no value, ``model_effort: null`` and
        ``model_effort: ~`` all parse to Python ``None``, and ``str(None)``
        lowercases to ``"none"`` — a REAL rung of ``EFFORT_ORDER``.

        So the plainest spelling of "clear the key" silently turned reasoning
        OFF for every new conversation of any model whose ladder offers it, and
        durably: D6's clause 2 reads the same value back, so a later
        ``/model default`` re-persists it. This docstring's own promise — "a
        missing key, an unreadable file and a non-string value all read as
        ``None``" — was exactly the case that failed. Read through the FILE,
        because a YAML null is how a hand edit spells it.
        """
        for stored in ("model_effort:\n", "model_effort: null\n", "model_effort: ~\n"):
            (tmp_path / "config.yml").write_text(
                "version: 0.0.0\nvalues:\n  hosting: anthropic\n"
                "  model_name: claude-opus-5\n  " + stored
            )
            assert configured_effort(ConfigManager(tmp_path)) is None, stored

    def test_a_null_stored_effort_leaves_the_boot_on_the_model_default(self, tmp_path) -> None:
        """The consequence, composed the way ``session_factory._prepare``
        composes it: the reader's answer goes through ``resolve_effort_in``
        against the model's own ladder.

        A null used to arrive there as the literal REQUEST ``none``, which clamps
        onto the nearest rung instead of degrading to the documented default —
        ``low`` on ``claude-opus-5``, reasoning at its floor, with no warning
        anywhere (the boot clamp is silent by design and the band names the rung
        in force, which is why nothing contradicted it on screen)."""
        (tmp_path / "config.yml").write_text(
            "version: 0.0.0\nvalues:\n  hosting: anthropic\n"
            "  model_name: claude-opus-5\n  model_effort:\n"
        )
        spec = build_model_spec("anthropic", "claude-opus-5")
        resolved = resolve_effort_in(
            spec.reasoning_efforts,
            spec.reasoning_default_effort,
            configured_effort(ConfigManager(tmp_path)),
        )
        assert resolved == "high"

    def test_other_non_string_types_are_no_opinion(self, tmp_path) -> None:
        """The mirror half of B1: an ``int`` read as ``'3'`` and a ``bool`` as
        ``'true'``/``'false'``. Both were harmless only by accident — they are
        off-vocabulary, so ``resolve_effort_in`` happened to reject them — and
        neither is a level this key should answer with. ``none`` was the one
        wrong type that is also in the vocabulary, which is why the guard has to
        be a TYPE check rather than the vocabulary check downstream."""
        assert configured_effort(self._stored(tmp_path, 3)) is None
        assert configured_effort(self._stored(tmp_path, True)) is None


class TestKimiK3:
    """Kimi's K3 family, whose ladder was verified live rather than transcribed.

    https://platform.kimi.ai/docs/guide/use-reasoning-effort (read 2026-10-24)
    documents low/high/max with ``max`` as the default, and every rung was
    honoured live against ``api.kimi.com/coding/v1/chat/completions`` on
    ``k3.1-pro``. The DEFAULT is disputed — the coding-plan listing says
    ``high``, and repeated measurements of omission land in different places
    (below the rungs in one, between them in another, near ``max`` in a third)
    — so the table seeds NO default and ``/effort auto`` keeps meaning "omit",
    today's behaviour.
    """

    @pytest.mark.parametrize(
        "model_id",
        [
            # api.kimi.com/coding/v1 spellings.
            "k3",
            "k3-256k",
            "k3.1-pro",
            "k3.1-pro-highspeed",
            # api.moonshot.cn spellings, plus the coding-plan alias rows whose
            # listing states the same ``think_efforts`` shape.
            "kimi-k3",
            "kimi-k3.1-pro",
            "kimi-for-coding",
            "kimi-for-coding-highspeed",
            # An aggregator prefix is route, not model.
            "moonshotai/kimi-k3.1-pro",
            # OpenRouter's batched spelling of the same row (``:batch`` is a
            # route tag; the generation is still 3).
            "moonshotai/kimi-k3:batch",
        ],
    )
    def test_the_k3_family_gets_the_documented_ladder(self, model_id: str) -> None:
        assert supported_efforts(model_id) == ("low", "high", "max")
        assert default_effort(model_id) is None

    @pytest.mark.parametrize(
        "model_id",
        [
            "kimi-k2",
            "kimi-k2.6",
            "kimi-k2-0905-preview",
            "moonshotai/kimi-k2-thinking",
            # A ``:batch`` suffix must not smuggle the 3.x ladder onto a 2.x row.
            "kimi-k2:batch",
        ],
    )
    def test_the_kimi_2x_rows_keep_their_empty_ladder(self, model_id: str) -> None:
        """The generation digit is pinned to 3 on purpose: Kimi's 2.x rows reason
        without a named tier, and handing them a ladder is an HTTP 400 on every
        turn."""
        assert supported_efforts(model_id) == ()
        assert default_effort(model_id) is None

    def test_a_listed_row_beats_the_table_and_seeds_nothing(self) -> None:
        """The listing is the provider's own statement and wins; with the same
        ladder and no default from either source, the spec boots on ``auto``
        (omit) rather than on the listing's stated ``high``."""
        from local_operator.model.configure import info_from_discovered_model
        from local_operator.model.discovery import DiscoveredModel
        from local_operator.model.registry import ModelInfo

        row = DiscoveredModel(
            id="k3.1-pro",
            name="K3.1 Pro",
            supports_images=True,
            reasoning=True,
            reasoning_efforts=("low", "high", "max"),
        )
        info = info_from_discovered_model(
            "kimi", "k3.1-pro", row, ModelInfo(id="k3.1-pro", name="K3.1 Pro", description="")
        )
        spec = build_model_spec("kimi", "k3.1-pro", info)

        assert spec.reasoning_efforts == ("low", "high", "max")
        assert spec.reasoning_effort is None
        assert spec.reasoning_default_effort is None


# ---------------------------------------------------------------------------
# The standing default yields to a router's sentinel seed (operator report
# 2026-12-09: "selecting the radient auto model should automatically select
# auto effort")
# ---------------------------------------------------------------------------

_RADIENT_AUTO = ("auto", "minimal", "low", "medium", "high", "xhigh", "max")


def test_the_configured_level_yields_to_a_sentinel_seed() -> None:
    from local_operator.model.effort import resolve_configured_effort_in

    assert resolve_configured_effort_in(_RADIENT_AUTO, "auto", "xhigh") == "auto"


def test_an_explicit_pick_still_wins_over_a_sentinel_seed() -> None:
    from local_operator.model.effort import resolve_effort_in

    # Picks go through ``resolve_effort_in``, which keeps an on-ladder level.
    assert resolve_effort_in(_RADIENT_AUTO, "auto", "xhigh") == "xhigh"


def test_a_non_sentinel_seed_keeps_the_configured_level() -> None:
    from local_operator.model.effort import resolve_configured_effort_in

    # Anthropic seeds ``high``; ``model_effort: xhigh`` still applies there.
    assert (
        resolve_configured_effort_in(("low", "medium", "high", "xhigh", "max"), "high", "xhigh")
        == "xhigh"
    )
    # And a sentinel the ladder does not carry cannot be returned.
    assert resolve_configured_effort_in(("low", "high"), "auto", "max") == "high"


def test_a_carried_auto_means_the_standing_level_off_the_router() -> None:
    """PR #5048 review round 2, MAJOR-2: the carry counterpart of the birth rule."""
    from local_operator.model.effort import resolve_carried_effort_in

    opus = ("low", "medium", "high", "xhigh", "max")
    standing = lambda: "xhigh"  # noqa: E731
    assert resolve_carried_effort_in(opus, "medium", "auto", standing) == "xhigh"
    # No standing level: the target's own seed, as before.
    assert resolve_carried_effort_in(opus, "medium", "auto", lambda: None) == "medium"
    # On a ladder that offers it, ``auto`` is kept.
    assert resolve_carried_effort_in(_RADIENT_AUTO, "auto", "auto", standing) == "auto"
    # Any other level is plain ``resolve_effort_in``.
    assert resolve_carried_effort_in(opus, "medium", "low", standing) == "low"
    assert resolve_carried_effort_in(("low", "high"), "high", "turbo", standing) == "high"


class TestGeminiHeliumOfflineLadder:
    """Gemini Helium exposes its 5-rung thinking ladder offline on Google hostings."""

    @pytest.mark.parametrize("hosting", ["google-vertex", "google"])
    @pytest.mark.parametrize(
        "model_id",
        [
            "gemini-helium",
            "models/gemini-helium",
            "gemini-helium-20261218",
            "google/gemini-helium:batch",
            "publishers/google/models/gemini-helium@default",
        ],
    )
    def test_gemini_helium_offers_five_rungs_and_no_default_on_google_hostings(
        self, hosting: str, model_id: str
    ) -> None:
        assert supported_efforts(model_id, hosting) == (
            "minimal",
            "low",
            "medium",
            "high",
            "xhigh",
        )
        assert default_effort(model_id, hosting) is None

    @pytest.mark.parametrize("hosting", ["openrouter", "radient", "github-copilot"])
    def test_gemini_helium_offline_ladder_stays_scoped_to_google_native_hostings(
        self, hosting: str
    ) -> None:
        assert supported_efforts("google/gemini-helium", hosting) == ()
        assert default_effort("google/gemini-helium", hosting) is None


class TestXaiGrok:
    """xAI Grok's per-model effort ladders, on both the API-key and OAuth routes.

    Transcribed from https://docs.grok.com/developers/model-capabilities/text/reasoning
    (read 2026-12-31) and probed live against ``api.x.ai/v1/chat/completions``
    the same day (grok-4.7 low/high/xhigh 200 with reasoning tokens, bogus rung
    400 "Invalid reasoning effort."). ``grok-4.20-0309-reasoning`` rejects the
    parameter outright (HTTP 400), and pre-4.3 Grok has no named tier, so
    neither may match any arm.
    """

    @pytest.mark.parametrize("provider", ["xai", "xai-oauth"])
    @pytest.mark.parametrize(
        ("model_id", "levels", "default"),
        [
            ("grok-4.7", ("low", "medium", "high", "xhigh"), "high"),
            ("grok-4.6", ("low", "medium", "high", "xhigh"), "high"),
            # Suffixed ids inherit their generation's ladder.
            ("grok-4.7-build-fast", ("low", "medium", "high", "xhigh"), "high"),
            ("grok-4.7-latest", ("low", "medium", "high", "xhigh"), "high"),
            ("x-ai/grok-4.7", ("low", "medium", "high", "xhigh"), "high"),
            ("grok-4.5", ("low", "medium", "high"), "high"),
            ("grok-4.5-latest", ("low", "medium", "high"), "high"),
            # `xhigh` is treated as `high` on 4.5, so it is NOT a rung there.
            ("grok-4.3", ("none", "low", "medium"), "low"),
            # Controls the agent count; the docs state no default.
            ("grok-4.20-multi-agent-0309", ("low", "medium", "high", "xhigh"), None),
            ("grok-4.20-multi-agent", ("low", "medium", "high", "xhigh"), None),
            # Beta ladder, listed so an approved account gets its picker.
            ("grok-5-beta", ("low", "medium", "high", "max"), "medium"),
            ("grok-5", ("low", "medium", "high", "max"), "medium"),
        ],
    )
    def test_each_grok_row_gets_its_documented_ladder(
        self, provider: str, model_id: str, levels: tuple[str, ...], default: str | None
    ) -> None:
        assert supported_efforts(model_id, provider) == levels
        assert default_effort(model_id, provider) == default

    @pytest.mark.parametrize("provider", ["xai", "xai-oauth"])
    @pytest.mark.parametrize(
        "model_id",
        [
            # 400s on the parameter ("does not support parameter reasoningEffort").
            "grok-4.20-0309-reasoning",
            "grok-4.20-0309-non-reasoning",
            # Pre-4.3 Grok: no named tier.
            "grok-3",
            "grok-3-latest",
            "grok-2-vision-1212",
            "grok-4",
            "grok-4-fast-reasoning",
            # A digit run after the generation is a different version, not a suffix.
            "grok-4.30",
            "grok-4.70",
        ],
    )
    def test_rows_without_a_documented_knob_offer_nothing(
        self, provider: str, model_id: str
    ) -> None:
        assert supported_efforts(model_id, provider) == ()
        assert default_effort(model_id, provider) is None

    @pytest.mark.parametrize("provider", ["xai-oauth", "xai"])
    @pytest.mark.parametrize(
        ("model_id", "levels", "effort"),
        [
            ("grok-4.7", ("low", "medium", "high", "xhigh"), "high"),
            ("grok-4.6", ("low", "medium", "high", "xhigh"), "high"),
            ("grok-4.7-build-fast", ("low", "medium", "high", "xhigh"), "high"),
            ("grok-4.5", ("low", "medium", "high"), "high"),
            ("grok-4.3", ("none", "low", "medium"), "low"),
            ("grok-4.20-multi-agent-0309", ("low", "medium", "high", "xhigh"), None),
            ("grok-4.20-0309-reasoning", (), None),
            ("grok-5-beta", ("low", "medium", "high", "max"), "medium"),
        ],
    )
    def test_the_spec_seeds_the_documented_default_on_the_direct_routes(
        self,
        provider: str,
        model_id: str,
        levels: tuple[str, ...],
        effort: str | None,
    ) -> None:
        from local_operator.model.registry import ModelInfo

        spec = build_model_spec(
            provider,
            model_id,
            ModelInfo(id=model_id, name=model_id, description=""),
        )
        assert spec.reasoning_efforts == levels
        assert spec.reasoning_effort == effort
        assert spec.reasoning_default_effort == effort

    @pytest.mark.parametrize("provider", ["xai-oauth", "xai"])
    def test_the_reported_repro_now_builds_a_ladder_without_explicit_info(
        self, provider: str
    ) -> None:
        # ``build_model_spec("xai-oauth", "grok-4.7").reasoning_efforts`` used to
        # be ``()`` with no default; the registry row is complete, so this makes
        # no listing request.
        spec = build_model_spec(provider, "grok-4.7")
        assert spec.reasoning_efforts == ("low", "medium", "high", "xhigh")
        assert spec.reasoning_effort == "high"
        assert spec.reasoning_default_effort == "high"

    def test_a_listed_row_wins_over_the_table_and_the_seed_follows_the_ladder(self) -> None:
        from local_operator.model import configure as configure_mod
        from local_operator.model.configure import info_from_discovered_model
        from local_operator.model.discovery import DiscoveredModel
        from local_operator.model.registry import ModelInfo

        fallback = ModelInfo(id="grok-4.7", name="Grok 4.7", description="")
        row = DiscoveredModel(
            id="grok-4.7",
            reasoning_efforts=("low", "medium"),
            reasoning_default_effort="medium",
        )
        try:
            info = info_from_discovered_model("xai-oauth", "grok-4.7", row, fallback)
            spec = build_model_spec("xai-oauth", "grok-4.7", info)
        finally:
            configure_mod._effort_memo.clear()
        assert spec.reasoning_efforts == ("low", "medium")
        # The listing's default does NOT seed by design (the memo carries the
        # ladder only), and the table's `high` is not on the narrowed ladder, so
        # the spec honestly boots on no level rather than an unreachable rung.
        assert spec.reasoning_effort is None
        assert spec.reasoning_default_effort is None

    def test_a_listed_row_with_the_table_ladder_keeps_the_table_default(self) -> None:
        from local_operator.model import configure as configure_mod
        from local_operator.model.configure import info_from_discovered_model
        from local_operator.model.discovery import DiscoveredModel
        from local_operator.model.registry import ModelInfo

        fallback = ModelInfo(id="grok-4.7", name="Grok 4.7", description="")
        row = DiscoveredModel(
            id="grok-4.7",
            reasoning_efforts=("low", "medium", "high", "xhigh"),
            reasoning_default_effort="high",
        )
        try:
            info = info_from_discovered_model("xai-oauth", "grok-4.7", row, fallback)
            spec = build_model_spec("xai-oauth", "grok-4.7", info)
        finally:
            configure_mod._effort_memo.clear()
        assert spec.reasoning_efforts == ("low", "medium", "high", "xhigh")
        assert spec.reasoning_effort == "high"
        assert spec.reasoning_default_effort == "high"
