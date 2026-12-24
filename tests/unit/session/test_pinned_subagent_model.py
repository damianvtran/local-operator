"""A pinned subagent tier fails the launch loudly instead of inheriting.

The incident these pin: a reviewer role bound to a cross-family model through
its ``effort`` tier launched, the model 403'd, the author retried at a
different tier that resolved to nothing, and the "independent" review ran on
the author's own model and approved a wrong fix. Three seams close it:

* ``_resolve_subagent_model(strict=True)`` raises ``SubagentModelUnavailable``
  for a tier that is named but unresolvable — the launch path is strict, the
  session-naming path is not.
* the ``task`` tool names the tier and says not to retry elsewhere;
* ``SubagentStartEvent.model`` states the model a child really runs on, and a
  pinned child that dies of access names its pinned model in the error.
"""

from __future__ import annotations

import pytest
import yaml

from local_operator.harness.subagent import (
    SubagentModelUnavailable,
    _describe_child_failure,
)
from local_operator.harness.types import (
    AbortSignal,
    AgentEvent,
    ChatRequest,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    SubagentStartEvent,
    TextContent,
    ToolContext,
)
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from local_operator.tools.builtin import execute_task

MODEL = ModelSpec(
    provider="openrouter",
    model_id="qwen/qwen3.8-max",
    context_window=100_000,
    max_output_tokens=4_096,
)


class OneShotStream:
    def __init__(self) -> None:
        self.requests: list[ChatRequest] = []

    def __call__(self, request: ChatRequest, signal: AbortSignal | None):
        self.requests.append(request)

        async def gen():
            yield StreamTextDelta(delta="child did the work")
            yield StreamEndEvent(stop_reason="stop")

        return gen()


def make_session(tmp_path) -> Session:
    return Session(
        model=MODEL,
        stream_fn=OneShotStream(),
        tools=[],
        transcript=Transcript(tmp_path / "sess"),
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable", "env"],
    )


def write_tiers(config_dir, **tiers: object) -> None:
    """Write ``values.subagents.models`` verbatim.

    Values are ``object`` rather than ``str`` on purpose: the guards under test
    exist for selectors YAML produced as something other than a string
    (``lo: 0``, ``lo: []``), and a ``str``-only helper is why those guards went
    untested through round 1 (review R2-F8).
    """
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "config.yml").write_text(
        yaml.safe_dump({"values": {"subagents": {"models": tiers}}})
    )


def write_model_choice_config(config_dir, models: object, *, choice: str = "model") -> None:
    """``write_tiers`` plus the policy key, for the arms that need the field advertised.

    ``write_tiers`` omits ``model_choice``, which takes the shipped ``operator``
    default — the arm where no tier is offered to the delegating model at all,
    so the ``effort`` property is DELETED from both schemas. Any test that reads
    that property has to say so explicitly.
    """
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "config.yml").write_text(
        yaml.safe_dump({"values": {"subagents": {"model_choice": choice, "models": models}}})
    )


async def wait_for(predicate, timeout: float = 5.0) -> None:
    import asyncio

    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() > deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.01)


# ---------------------------------------------------------------------------
# strict resolution
# ---------------------------------------------------------------------------


def test_strict_launch_fails_on_a_tier_with_no_model(tmp_path, monkeypatch):
    """The exact shape of the incident: ``effort='hi'`` is asked for, nothing
    is configured at ``subagents.models.hi``. The launch must raise, not
    inherit the parent's model."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    write_tiers(tmp_path / "config", lo="openrouter/moonshotai/kimi-k3")
    session = make_session(tmp_path)

    with pytest.raises(SubagentModelUnavailable) as caught:
        session._launch_subagent(label="review", prompt="review it", effort="hi")
    assert caught.value.tier == "hi"
    assert "no model configured at subagents.models.hi" in caught.value.reason
    # No job row for a child that would have run on the wrong model.
    assert not session.jobs.list()


def test_strict_launch_fails_on_a_malformed_selector(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    write_tiers(tmp_path / "config", hi="just-a-model-no-provider")
    session = make_session(tmp_path)

    with pytest.raises(SubagentModelUnavailable) as caught:
        session._launch_subagent(label="review", prompt="review it", effort="hi")
    assert caught.value.tier == "hi"
    assert "lacks provider/model" in caught.value.reason


def test_unconfigured_tier_refusal_names_the_mesh_fix(tmp_path, monkeypatch):
    """A mesh node with ``subagents: {}`` refused every tier-pinned role, and
    its delegating model, told only "no model configured", fell back to
    ``model=inherit`` or to whole sessions. The message the ``task`` tool
    returns must name the fix; ``reason`` stays the bare fact the desktop
    ``/effective`` contract keys on."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    (tmp_path / "config").mkdir(parents=True)
    (tmp_path / "config" / "config.yml").write_text(yaml.safe_dump({"values": {"subagents": {}}}))
    session = make_session(tmp_path)

    with pytest.raises(SubagentModelUnavailable) as caught:
        session._launch_subagent(label="review", prompt="review it", effort="hi")
    assert caught.value.reason == "no model configured at subagents.models.hi"
    # The command runs as printed: a bare ``definitions push`` is refused
    # (``peer_required``, review round 1 m1).
    assert str(caught.value) == (
        "effort tier 'hi' is unavailable: no model configured at subagents.models.hi. "
        "To fix: run `lop network definitions push --all-peers` on the operator's device "
        "(the one that signs for the operator; only it sends the subagent tier models "
        "to mesh nodes), or set subagents.models.hi on this device"
    )


def test_unconfigured_tier_refusal_on_a_node_keeping_its_own_map_skips_the_push(
    tmp_path, monkeypatch
):
    """Review m3 / QA Q-2: #3869 never installs over a node's own tier map, so
    the launch refusal there gives the readiness row's own-map remedy, not a
    push that changes nothing."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    write_tiers(tmp_path / "config", lo="openrouter/moonshotai/kimi-k3")
    session = make_session(tmp_path)

    with pytest.raises(SubagentModelUnavailable) as caught:
        session._launch_subagent(label="review", prompt="review it", effort="hi")
    assert caught.value.reason == "no model configured at subagents.models.hi"
    assert caught.value.remedy == (
        "To fix: set subagents.models.hi on this device, or clear its subagents.models "
        "and subagents.model_choice (whichever are set) to receive the operator's tiers; "
        "it keeps its own tier map, so `lop network definitions push` does not replace it"
    )


def test_malformed_tier_refusal_does_not_offer_the_push(tmp_path, monkeypatch):
    """A present-but-wrong value is fixed by correcting it; a push would not."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    write_tiers(tmp_path / "config", hi="just-a-model-no-provider")
    session = make_session(tmp_path)

    with pytest.raises(SubagentModelUnavailable) as caught:
        session._launch_subagent(label="review", prompt="review it", effort="hi")
    assert caught.value.remedy == ""
    assert "lop network definitions push" not in str(caught.value)


def test_strict_launch_refuses_a_non_string_selector(tmp_path, monkeypatch):
    """Q-1's regression guard, made deletable-only-with-a-failure (review
    R2-F8). A truthy non-string selector must be a NAMED refusal: without the
    ``isinstance`` check the value flows into ``str.partition`` (or a
    ``str()`` coercion) and a ``ModelSpec`` gets built out of a list."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    write_tiers(tmp_path / "config", hi=["openrouter/moonshotai/kimi-k3"])
    session = make_session(tmp_path)

    with pytest.raises(SubagentModelUnavailable) as caught:
        session._launch_subagent(label="review", prompt="review it", effort="hi")
    assert caught.value.tier == "hi"
    assert "lacks provider/model" in caught.value.reason
    # The refusal names the offending VALUE, so an operator can find it.
    assert "subagents.models.hi=" in caught.value.reason
    assert not session.jobs.list()


def test_a_falsy_non_string_selector_is_malformed_not_unconfigured(tmp_path, monkeypatch):
    """Review R2-F7. ``hi: 0`` is a key the operator WROTE, so it must draw the
    same "lacks provider/model" refusal the tool-argument path
    (``effort_tier_rejection``) gives it -- not the quiet "not configured"
    branch, which would put the two user-facing surfaces back into
    disagreement about the same key."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    write_tiers(tmp_path / "config", hi=0)
    session = make_session(tmp_path)

    with pytest.raises(SubagentModelUnavailable) as caught:
        session._launch_subagent(label="review", prompt="review it", effort="hi")
    assert "lacks provider/model" in caught.value.reason
    assert "no model configured" not in caught.value.reason


#: ``(selector, classification)`` -- every shape ``config.yml`` can hand the
#: two refusal surfaces, and the ONE verdict both must reach for it. Split by
#: what the operator did rather than by Python truthiness: a key that is absent
#: or blank is "unconfigured" (and stays quiet on the lenient path), and a key
#: that is present with an unusable value is "malformed" however falsy it is.
SELECTOR_CLASSIFICATIONS: list[tuple[object, str]] = [
    (0, "malformed"),
    (False, "malformed"),
    ([], "malformed"),
    ({}, "malformed"),
    (5, "malformed"),
    (True, "malformed"),
    (["openrouter/kimi"], "malformed"),
    ({"provider": "openrouter", "model": "kimi"}, "malformed"),
    ("no-provider-here", "malformed"),
    # The two half-selectors, which are the same defect on opposite sides of
    # the separator and must not be classified differently (review R3-F11).
    # ``"/kimi"`` is the one that escaped the table's own promise to enumerate
    # every shape: the launch checked only the model half, so it accepted a
    # selector the schema refused and built ``ModelSpec(provider='')``.
    ("/kimi", "malformed"),
    ("anthropic/", "malformed"),
    (None, "unconfigured"),
    ("", "unconfigured"),
    ("   ", "unconfigured"),
]


def _classify(message: str) -> str:
    """The verdict a refusal carries, independent of its wording.

    The two surfaces phrase the unconfigured case differently on purpose --
    the launch says "no model configured at ...", the tool-argument path says
    "not configured at ..." inside a sentence that also names the working
    tiers -- so this matches on the CLASSIFICATION both must agree on, not on
    text neither promises the other. ``lacks provider/model`` is checked first
    because it is the narrower verdict.
    """
    if "lacks provider/model" in message:
        return "malformed"
    if "configured at subagents.models" in message:
        return "unconfigured"
    return f"unrecognised: {message}"


@pytest.mark.parametrize("selector,expected", SELECTOR_CLASSIFICATIONS)
def test_both_refusal_surfaces_classify_a_selector_the_same(
    tmp_path, monkeypatch, selector, expected
):
    """The invariant this PR exists to hold, asserted directly (review R2-F7).

    ``effort_tier_rejection`` refuses a tool ARGUMENT before a launch exists;
    ``_resolve_subagent_model(strict=True)`` refuses the LAUNCH. They read the
    same key through the same reader, so for any value ``config.yml`` can
    carry they must tell the operator the same story about it -- the drift
    that motivated this change was two surfaces naming one key differently.
    """
    from local_operator.harness.subagent import effort_tier_rejection

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    # A second, WORKING tier is load-bearing: with nothing usable configured,
    # ``effort_tier_rejection`` short-circuits on "no tiers are configured"
    # and never reaches the per-key verdict this test compares.
    write_tiers(tmp_path / "config", hi=selector, lo="openrouter/moonshotai/kimi-k3")
    session = make_session(tmp_path)

    rejection = effort_tier_rejection("hi")
    assert rejection is not None, "an unusable selector must never validate"
    with pytest.raises(SubagentModelUnavailable) as caught:
        session._launch_subagent(label="review", prompt="review it", effort="hi")

    assert _classify(rejection) == expected
    assert _classify(caught.value.reason) == expected


def test_a_tier_outside_the_registry_set_never_launches(tmp_path, monkeypatch):
    """The launch half of the reader's narrowing (review R1-F2). A hand-added
    ``xl:`` is not advertised by the schema because the config watcher's
    per-registry-key diff could never re-render it; leaving it launchable
    through a role pin would make the schema and the launch path disagree in
    exactly the direction this PR exists to close."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    write_tiers(tmp_path / "config", xl="openrouter/moonshotai/kimi-k3")
    session = make_session(tmp_path)

    with pytest.raises(SubagentModelUnavailable) as caught:
        session._launch_subagent(label="review", prompt="review it", effort="xl")
    assert caught.value.tier == "xl"
    assert "no model configured at subagents.models.xl" in caught.value.reason
    assert not session.jobs.list()


def test_a_padded_selector_resolves_to_a_clean_provider(tmp_path, monkeypatch):
    """Q-1: ``lop config edit`` preserves surrounding whitespace verbatim, so
    a padded selector was advertised by the schema (which stripped) but the
    strict launch path (which did not) built ``ModelSpec(provider='  openai')``
    and died on the first provider call. The strip now lives once in
    ``read_effort_tier_selectors``, so both consumers see the same value."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    write_tiers(tmp_path / "config", hi="  openrouter/moonshotai/kimi-k3  ")
    session = make_session(tmp_path)

    spec = session._resolve_subagent_model("task", "hi")
    assert spec is not None
    assert spec.provider == "openrouter"
    assert spec.model_id == "moonshotai/kimi-k3"


@pytest.mark.asyncio
async def test_strict_launch_resolves_the_sentinel_to_the_session_model(tmp_path, monkeypatch):
    """``hi: default`` is HONOURED, not refused.

    The other half of the pre-fix repro: before the sentinel existed, the only
    ways to say "run this tier on the session model" were an absent key or an
    empty one, and both of those draw ``lacks provider/model`` / ``not
    configured`` from this very path and raise. The sentinel is a tier the
    operator CONFIGURED, so it resolves — and because resolution returns a
    spec rather than ``None``, the row is stamped ``owns_model`` and names the
    model on both label fields the panel and the cost accounting read.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    write_tiers(tmp_path / "config", hi="default")
    session = make_session(tmp_path)

    job_id = session._launch_subagent(label="review", prompt="review it", effort="hi")
    job = session.jobs.get(job_id)
    assert job is not None
    resolved = f"{MODEL.provider}/{MODEL.model_id}"
    assert job.model_label == resolved
    assert job.requested_model_label == resolved
    assert job.owns_model is True
    assert job.effort == "hi"
    await session.dispose()


@pytest.mark.asyncio
async def test_repointing_the_session_model_moves_every_pin_on_a_sentinel_tier(
    tmp_path, monkeypatch
):
    """The sentinel resolves at LAUNCH, so it follows the session.

    Recording the model into the config at write time would freeze whichever
    model happened to be current then; resolving per launch is what makes a
    later default change move every pin on the tier. Two sessions with
    different models, one config, two different answers.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    write_tiers(tmp_path / "config", hi="default")
    other = ModelSpec(
        provider="anthropic",
        model_id="claude-sonnet-5-5",
        context_window=200_000,
        max_output_tokens=8_192,
    )

    first = make_session(tmp_path)
    first_job = first.jobs.get(first._launch_subagent(label="a", prompt="go", effort="hi"))
    assert first_job is not None
    assert first_job.model_label == f"{MODEL.provider}/{MODEL.model_id}"

    second = Session(
        model=other,
        stream_fn=OneShotStream(),
        tools=[],
        transcript=Transcript(tmp_path / "sess2"),
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    second_job = second.jobs.get(second._launch_subagent(label="b", prompt="go", effort="hi"))
    assert second_job is not None
    assert second_job.model_label == "anthropic/claude-sonnet-5-5"
    await first.dispose()
    await second.dispose()


def test_absent_and_empty_still_remove_the_tier_not_inherit_it(tmp_path, monkeypatch):
    """The distinction the sentinel exists to draw, pinned from both sides.

    Nothing already configured changes behaviour: an absent key and an empty
    one keep refusing a named tier at the launch, which is the loud failure
    #635 installed. Only the explicit sentinel resolves.

    Synchronous ON PURPOSE, unlike its two neighbours above: the refusal it
    exercises is raised by ``_resolve_subagent_model`` BEFORE the job manager
    is reached, so no event loop is required — and that ordering is itself the
    property under test (a refused tier must not leave a job row behind).
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    session = make_session(tmp_path)
    for tiers in ({}, {"hi": ""}):
        write_tiers(tmp_path / "config", **tiers)
        with pytest.raises(SubagentModelUnavailable) as caught:
            session._launch_subagent(label="review", prompt="review it", effort="hi")
        assert caught.value.tier == "hi"


@pytest.mark.asyncio
async def test_switching_the_session_model_re_renders_the_tier_descriptions(tmp_path, monkeypatch):
    """M1: the schema bakes the resolved label at BUILD, so ``/model`` must re-render it.

    The tier description is the one surface this feature exists to make honest,
    and the re-point is its motivating case: after ``/model B`` the enum still
    advertised A as the model a ``default`` tier runs on while the launch
    resolved B — routing correct, disclosure stale, until an unrelated config
    edit happened to rebuild. Rebuilt in place, so the provider-visible tool
    order (part of the prompt-cache prefix) is untouched.
    """
    from local_operator.tools.registry import create_tools

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    write_model_choice_config(tmp_path / "config", {"hi": "default"})
    session = make_session(tmp_path)
    session.refresh_tools(create_tools(session._build_tool_context(), enabled=["task"]))

    def description() -> str:
        (task_tool,) = [tool for tool in session._tools if tool.name == "task"]
        return task_tool.parameters["properties"]["effort"]["description"]

    assert f"{MODEL.provider}/{MODEL.model_id}" in description()
    session.set_model(
        ModelSpec(
            provider="anthropic",
            model_id="claude-sonnet-5-5",
            context_window=200_000,
            max_output_tokens=8_192,
        )
    )
    assert "anthropic/claude-sonnet-5-5" in description()
    assert f"{MODEL.provider}/{MODEL.model_id}" not in description()
    await session.dispose()


@pytest.mark.asyncio
async def test_the_label_names_the_model_the_child_runs_under_a_pinned_fallback(
    tmp_path, monkeypatch
):
    """MINOR 1: the advertised name is the model the pin resolves to, fallback or not.

    ``session_model_label`` used to be ``effective_model_label``, which under a
    pinned provider fallback is the FALLBACK — while the launch resolves a
    sentinel tier to ``self.model`` (the SELECTED spec) and pins the child's
    routing to it. The disclosure therefore named a model the child would not
    run on, in exactly the state where a delegating model is judging cost and
    quality, and the inherit line named the fallback for a child that would run
    the selected spec. PR #1861's cross-vendor fallback is the announced
    pattern, so the disclosure has to name the route the child will serve on —
    in fallback as in normal routing.
    """
    from local_operator.tools.builtin import _operator_choice_task_rejection
    from local_operator.tools.registry import create_tools

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    write_model_choice_config(tmp_path / "config", {"hi": "default"})
    session = make_session(tmp_path)
    session._active_fallback = ModelSpec(
        provider="anthropic",
        model_id="claude-sonnet-5-5",
        context_window=200_000,
        max_output_tokens=8_192,
    )
    assert session.effective_model_label == "anthropic/claude-sonnet-5-5", "premise"

    selected = f"{MODEL.provider}/{MODEL.model_id}"
    context = session._build_tool_context()
    assert context.session_model_label == selected

    (task_tool,) = create_tools(context, enabled=["task"])
    description = task_tool.parameters["properties"]["effort"]["description"]
    assert f"hi → default (session model: {selected})" in description
    assert "claude-sonnet-5-5" not in description

    # The refusals read the SAME published label, so they name the same model.
    refusal = _operator_choice_task_rejection("hi", context.session_model_label)
    assert f"({selected})" in refusal
    assert "claude-sonnet-5-5" not in refusal

    # ...and that label is what the child really runs: the disclosure is not
    # asserted against a second hand-rolled guess.
    job = session.jobs.get(session._launch_subagent(label="r", prompt="p", effort="hi"))
    assert job is not None
    assert job.model_label == selected
    await session.dispose()


@pytest.mark.asyncio
async def test_the_rebuild_covers_the_reclaim_arm_and_spares_the_knob_arm(tmp_path, monkeypatch):
    """MINOR 2: both halves of the M1 contract, pinned by CALL COUNT.

    (a) the same-pair explicit reclaim re-renders — the branch easiest to lose
        with a green suite, because it fires for a label that moved while the
        pair did not;
    (b) a same-pair KNOB change (``/effort``, the server's per-request sampling
        overrides) does NOT — those run on every call and must not each pay a
        full ``create_tools``.

    A refactor that hoisted the rebuild to the top of ``set_model`` would fail
    (b) while (a) stayed green, which is why both halves are asserted here.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    write_model_choice_config(tmp_path / "config", {"hi": "default"})
    session = make_session(tmp_path)

    calls = {"n": 0}
    original = session._rebuild_effort_tier_tools

    def spy() -> None:
        calls["n"] += 1
        original()

    monkeypatch.setattr(session, "_rebuild_effort_tier_tools", spy)

    # (b) same pair, not explicit: the /effort and sampling-override path.
    session.set_model(MODEL)
    assert calls["n"] == 0

    # (a) same pair, explicit, with a fallback pinned: the reclaim.
    session._active_fallback = ModelSpec(
        provider="anthropic",
        model_id="claude-sonnet-5-5",
        context_window=200_000,
        max_output_tokens=8_192,
    )
    session.set_model(MODEL, explicit=True)
    assert calls["n"] == 1
    await session.dispose()


@pytest.mark.asyncio
async def test_a_wrong_cased_sentinel_still_resolves_at_launch(tmp_path, monkeypatch):
    """Q2 from the launch side: ``DEFAULT`` is the sentinel, not an unset tier.

    The refusal path is pinned in the schema tests; this is the half that
    actually routes — the whole failure mode the change corrects is a spelling
    that looked like a decision and behaved like a deletion.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    write_model_choice_config(tmp_path / "config", {"hi": "DEFAULT"})
    session = make_session(tmp_path)

    job = session.jobs.get(session._launch_subagent(label="review", prompt="p", effort="hi"))
    assert job is not None
    assert job.model_label == f"{MODEL.provider}/{MODEL.model_id}"
    assert job.owns_model is True
    await session.dispose()


@pytest.mark.asyncio
async def test_no_effort_still_inherits_the_parent(tmp_path, monkeypatch):
    """The ordinary case must be untouched: a plain child with no tier and no
    config at all launches on the parent's model."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    session = make_session(tmp_path)

    job_id = session._launch_subagent(label="sub", prompt="go")
    assert session.jobs.get(job_id) is not None
    await session.dispose()


def test_lenient_resolution_still_inherits_for_naming(tmp_path, monkeypatch, caplog):
    """Session naming prefers ``lo`` but has a sound fallback of its own; it
    must keep getting ``None`` (inherit) rather than an exception when the
    tier is unset -- and SILENTLY, because "no subagents.models at all" is the
    default configuration and a warning on every naming call for a default
    is noise (review R1). A malformed selector still warns."""
    import logging

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    session = make_session(tmp_path)
    with caplog.at_level(logging.WARNING):
        assert session._resolve_subagent_model("task", "lo") is None
        assert session._resolve_subagent_model("task", "lo", strict=False) is None
    assert not [r for r in caplog.records if "subagent model tier" in r.getMessage()]

    write_tiers(tmp_path / "config", lo="no-provider-here")
    with caplog.at_level(logging.WARNING):
        assert session._resolve_subagent_model("task", "lo") is None
    assert [r for r in caplog.records if "lacks provider/model" in r.getMessage()]


@pytest.mark.asyncio
async def test_resume_refuses_a_tier_that_broke_since_launch(tmp_path, monkeypatch):
    """A resume is a second launch (review R2): a child launched on ``hi``
    whose tier has since been removed must NOT come back on the parent's
    model with the panel still saying ``hi``. The refusal lands in the same
    ``(None, reason)`` slot every other resume refusal uses."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    write_tiers(tmp_path / "config", hi=f"{MODEL.provider}/{MODEL.model_id}")
    session = make_session(tmp_path)
    job_id = session._launch_subagent(label="review", prompt="review it", effort="hi")
    await wait_for(lambda: (j := session.jobs.get(job_id)) is not None and j.status == "completed")

    # The tier disappears between launch and resume.
    (tmp_path / "config" / "config.yml").write_text("values: {}\n")
    new_id, reason = session.subagent_comms.resume(job_id, "carry on")
    assert new_id is None
    assert reason is not None and "effort tier 'hi' is unavailable" in reason
    await session.dispose()


@pytest.mark.asyncio
async def test_start_event_names_the_model_the_child_runs_on(tmp_path, monkeypatch):
    """A consumer of the stream (the Axis runner) can state which model a
    delegated review ran on from ``subagent_start`` alone."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    write_tiers(tmp_path / "config", hi="openrouter/moonshotai/kimi-k3")
    session = make_session(tmp_path)
    events: list[AgentEvent] = []
    session.subscribe(events.append)

    session._launch_subagent(label="review", prompt="review it", effort="hi")
    await wait_for(lambda: any(isinstance(e, SubagentStartEvent) for e in events))
    [start] = [e for e in events if isinstance(e, SubagentStartEvent)]
    assert start.model == "openrouter/moonshotai/kimi-k3"
    # And the wire form carries it, since exec --json is model_dump.
    assert start.model_dump(mode="json")["model"] == "openrouter/moonshotai/kimi-k3"
    await session.dispose()


# ---------------------------------------------------------------------------
# the task tool's wording
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_wait_names_the_model_a_task_child_ran_on(tmp_path, monkeypatch):
    """The parent model's own view: ``wait`` reports the harness-recorded
    model of a settled task child in its header, so a launcher can state
    which model produced a delegated verdict instead of assuming it."""
    from local_operator.tools.builtin import execute_wait

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    write_tiers(tmp_path / "config", hi=f"{MODEL.provider}/{MODEL.model_id}")
    session = make_session(tmp_path)
    job_id = session._launch_subagent(label="review", prompt="review it", effort="hi")
    await wait_for(lambda: (j := session.jobs.get(job_id)) is not None and j.status == "completed")

    context = ToolContext(jobs=session.jobs, subagent_comms=session.subagent_comms)
    result = await execute_wait("call-1", {"job_id": job_id, "wait_ms": 1000}, None, None, context)
    text = "".join(block.text for block in result.content if isinstance(block, TextContent))
    assert f"[completed] model={MODEL.provider}/{MODEL.model_id}" in text
    await session.dispose()


@pytest.mark.asyncio
async def test_task_tool_tells_the_model_not_to_retry_on_another_tier(tmp_path, monkeypatch):
    """The launch-time backstop. ``hi`` IS configured here, so the tool's own
    argument validation lets it through, and the launcher's refusal stands in
    for the case validation cannot see (a selector that no longer builds)."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    write_tiers(tmp_path / "config", hi="anthropic/claude-opus-5")

    def launcher(label, prompt, *, agent="task", effort=None, model=None):
        raise SubagentModelUnavailable("hi", "no model configured at subagents.models.hi")

    context = ToolContext(subagent_launcher=launcher)
    result = await execute_task(
        "call-1", {"label": "review", "prompt": "review it", "effort": "hi"}, None, None, context
    )
    text = "".join(block.text for block in result.content if isinstance(block, TextContent))
    assert result.is_error
    assert "effort tier 'hi' is unavailable" in text
    assert "Do NOT retry at a different effort tier" in text
    assert "subagents.models.hi" in text
    # This call passed ``effort``, so dropping it is a real alternative.
    assert "launch without 'effort'" in text


@pytest.mark.asyncio
async def test_task_tool_does_not_offer_inherit_for_a_role_pinned_tier(tmp_path, monkeypatch):
    """QA round 1, Q-1: a role-pinned launch passed no ``effort``, so "launch
    without 'effort'" is no action (the pin refuses again) and reads as the
    ``model=inherit`` workaround the sessions guide rules out."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    write_tiers(tmp_path / "config", hi="anthropic/claude-opus-5")

    def launcher(label, prompt, *, agent="task", effort=None, model=None):
        raise SubagentModelUnavailable("hi", "no model configured at subagents.models.hi")

    context = ToolContext(subagent_launcher=launcher)
    result = await execute_task(
        "call-1",
        {"label": "design", "prompt": "review it", "agent": "designer"},
        None,
        None,
        context,
    )
    text = "".join(block.text for block in result.content if isinstance(block, TextContent))
    assert result.is_error
    assert "Do NOT retry at a different effort tier" in text
    assert "launch without 'effort'" not in text and "inherits" not in text, text
    assert "pinned by the role or its roster slot" in text


# ---------------------------------------------------------------------------
# a pinned child that dies of access
# ---------------------------------------------------------------------------


def test_pinned_child_auth_failure_names_the_pinned_model():
    spec = ModelSpec(
        provider="openrouter", model_id="meta/muse-spark-1.2", context_window=1, max_output_tokens=1
    )
    rendered = (
        "authentication failed (HTTP 403): This model requires you to complete "
        "18+ age confirmation."
    )
    out = _describe_child_failure(rendered, spec)
    assert out.startswith(rendered)
    assert "pinned model openrouter/meta/muse-spark-1.2 is unavailable" in out
    assert "do not re-run it at another effort tier" in out


def test_pinned_child_transient_failure_is_left_alone():
    """A 5xx on a pinned child should be retried on the SAME model; the
    suffix would argue against that, so it must not appear."""
    spec = ModelSpec(
        provider="openrouter", model_id="moonshotai/kimi-k3", context_window=1, max_output_tokens=1
    )
    rendered = "transient provider error (HTTP 502): upstream unavailable"
    assert _describe_child_failure(rendered, spec) == rendered


def test_unpinned_child_failure_is_left_alone():
    rendered = "authentication failed (HTTP 401): bad key"
    assert _describe_child_failure(rendered, None) == rendered


# ---------------------------------------------------------------------------
# the operator's choice vs. the harness honouring a tier it was GIVEN
# ---------------------------------------------------------------------------


def test_a_role_pin_is_honoured_under_the_operator_default(tmp_path, monkeypatch):
    """``subagents.model_choice`` gates CHOOSING a tier, never honouring one.

    The sequence here is the one that matters: the shipped default is in force
    (the key is absent, so it reads ``operator``), and the session still launches
    a ``reviewer`` on the model the OPERATOR pinned it to. A gate in the shared
    resolver would break this — and would break it for callers that are not the
    model at all (session naming's ``lo`` preference, ``hub op='resume'``'s
    re-resolution of a recorded tier) — which is why the refusal lives at the
    tool-argument boundary instead.

    The pin is written through the real writer with NO validation context, which
    is what an operator's own surface (and ``/v1/desktop/profiles``) does. That
    absence is the contract: a call that cannot be shown to come from a model is
    the operator's, so it may name a tier.
    """
    from local_operator.agents import AgentRegistry
    from local_operator.harness.subagent import read_model_choice
    from local_operator.tools.agent_tool import AgentParams, write_profile

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    write_tiers(tmp_path / "config", hi="anthropic/claude-opus-5")
    assert read_model_choice() == "operator", "this test is about the shipped default"

    registry = AgentRegistry(tmp_path / "agents")
    write_profile(
        registry,
        AgentParams(
            op="create",
            name="reviewer",
            description="Reviews a diff",
            instructions="Review it.",
            effort="hi",
        ),
        creating=True,
        scope="global",
    )
    session = make_session(tmp_path)
    session.agent_registry = registry

    spec = session._resolve_subagent_model("reviewer", None, strict=True)
    assert spec is not None
    assert (spec.provider, spec.model_id) == ("anthropic", "claude-opus-5")
    # And an explicit launch argument still outranks the pin, as before.
    override = session._resolve_subagent_model("task", "hi", strict=True)
    assert override is not None and override.model_id == "claude-opus-5"


def test_a_recorded_tier_still_re_resolves_strictly_under_the_operator_default(
    tmp_path, monkeypatch
):
    """A resumed child's recorded tier is honoured — and still strictly checked.

    ``SubagentComms.resume`` calls ``_resolve_subagent_model(agent, effort,
    strict=True)`` with the tier RECORDED on the job, which is a tier the
    operator's own launch created. Refusing it under the default would make
    ``model_choice=operator`` silently convert every resumed child onto the
    parent's model while its panel still displayed ``hi`` — the substitution the
    strict path exists to prevent. The unconfigured case is asserted beside it
    so "honoured" cannot quietly mean "no longer checked".
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    write_tiers(tmp_path / "config", hi="anthropic/claude-opus-5")
    session = make_session(tmp_path)

    spec = session._resolve_subagent_model("task", "hi", strict=True)
    assert spec is not None and spec.model_id == "claude-opus-5"

    with pytest.raises(SubagentModelUnavailable) as caught:
        session._resolve_subagent_model("task", "med", strict=True)
    assert caught.value.tier == "med"


# ---------------------------------------------------------------------------
# the launch result line names the model the child will run on
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_task_result_names_the_model_each_child_will_run_on(tmp_path, monkeypatch):
    """The line the delegating model reads back states the model, both ways.

    This is the half of the incident that no gate closes: the operator's own
    tier pin is legitimate, and what made it expensive was that nothing in the
    loop said a child had moved onto that model until the bill. The result of
    the call that MADE the delegation is the one place the delegating model is
    guaranteed to read.
    """
    from local_operator.config import ConfigManager
    from local_operator.tools.builtin import execute_task

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    ConfigManager(tmp_path / "config").set_config_value(
        "subagents", {"model_choice": "model", "models": {"hi": "anthropic/claude-opus-5"}}
    )
    session = make_session(tmp_path)
    session.jobs.set_max_running(1)  # the second child parks behind capacity

    context = session._build_tool_context()
    assert context.session_model_label == f"{MODEL.provider}/{MODEL.model_id}"
    result = await execute_task(
        "call-1",
        {
            "context": "goal",
            "tasks": [
                {"label": "inherit", "prompt": "go"},
                {"label": "pinned", "prompt": "go", "effort": "hi"},
            ],
        },
        None,
        None,
        context,
    )
    text = "".join(block.text for block in result.content if isinstance(block, TextContent))

    inherited = f"on this session's model ({MODEL.provider}/{MODEL.model_id})"
    assert f"- inherit (task) {inherited}: job " in text
    assert "- pinned (task) on anthropic/claude-opus-5: job " in text
    # The PARKED row is truthful too: it has no runner yet, so its label can
    # only come from registration.
    details = result.details or {}
    parked = session.jobs.get(details["jobs"][1]["job_id"])
    assert parked is not None and parked.queued
    assert parked.model_label == "anthropic/claude-opus-5"
    await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("selector", "expected", "owns_model"),
    [
        ("inherit", "openai/gpt-6.1", False),
        (None, "openai/gpt-6.1", False),
        ("anthropic/claude-sonnet-5-5", "anthropic/claude-sonnet-5-5", True),
    ],
    ids=["explicit-inherit", "no-role", "explicit-pin"],
)
async def test_initial_receipt_names_selected_child_not_parent_fallback(
    tmp_path, monkeypatch, selector, expected, owns_model
):
    """A parent's temporary fallback must not masquerade as the selected model
    inherited by a fresh child in the receipt that precedes its own route."""
    config_dir = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config_dir))
    write_model_choice_config(config_dir, {})
    # Credentials are outside this label regression; the scripted provider
    # needs only the validated pin spec, never a real API key.
    monkeypatch.setattr(
        "local_operator.mobile.peer_model.validate_subagent_selection",
        lambda provider, model_id: ModelSpec(
            provider=provider, model_id=model_id, context_window=100_000
        ),
    )
    stream = OneShotStream()
    selected = ModelSpec(provider="openai", model_id="gpt-6.1", context_window=100_000)
    session = Session(
        model=selected,
        stream_fn=stream,
        tools=[],
        transcript=Transcript(tmp_path / "sess"),
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    session._active_fallback = ModelSpec(
        provider="radient", model_id="auto", context_window=100_000
    )
    assert session.model is selected
    assert session.effective_model_label == "radient/auto", "negative-control premise"
    try:
        task = {"label": "provenance", "prompt": "go"}
        if selector is not None:
            task["model"] = selector
        result = await execute_task(
            "call-receipt",
            {"context": "goal", "tasks": [task]},
            None,
            None,
            session._build_tool_context(),
        )
        assert not result.is_error, result.content
        assert result.details is not None
        job = session.jobs.get(result.details["jobs"][0]["job_id"])
        assert job is not None
        receipt_label = job.model_label
        text = "".join(block.text for block in result.content if isinstance(block, TextContent))
        assert job.owns_model is owns_model
        # Capture before yielding to the runner, then independently check its
        # actual request so changing inheritance to the fallback cannot pass.
        await wait_for(lambda: job.status == "completed")
        assert stream.requests
        assert (
            f"{stream.requests[0].model.provider}/{stream.requests[0].model.model_id}" == expected
        )
        assert receipt_label == expected
        assert expected in text
        assert "radient/auto" not in text
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_nested_initial_receipt_uses_immediate_parents_selected_model(tmp_path, monkeypatch):
    """The ancestor's route and middle child's route are independent of the
    selected model handed to the middle child's own inheriting worker."""
    import asyncio

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    release = asyncio.Event()
    requests = []

    def stream(request, signal):
        requests.append(request)

        async def gen():
            if request.messages[-1].text == "hold manager":
                await release.wait()
            yield StreamTextDelta(delta="done")
            yield StreamEndEvent(stop_reason="stop")

        return gen()

    root = Session(
        model=ModelSpec(provider="openai", model_id="gpt-6.1", context_window=100_000),
        stream_fn=stream,
        tools=[],
        transcript=Transcript(tmp_path / "sess"),
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    root._active_fallback = ModelSpec(
        provider="anthropic", model_id="claude-sonnet-5-5", context_window=100_000
    )
    try:
        manager_id = root._launch_subagent(label="manager", prompt="hold manager")
        await wait_for(
            lambda: (record := root.subagent_comms._record(manager_id)) is not None and record.child
        )
        manager = root.subagent_comms._record(manager_id).child
        assert manager.model_label == "openai/gpt-6.1"
        manager._active_fallback = ModelSpec(
            provider="radient", model_id="auto", context_window=100_000
        )
        worker_id = manager._launch_subagent(label="worker", prompt="go", model="inherit")
        worker = manager.jobs.get(worker_id)
        assert worker is not None
        receipt_label = worker.model_label
        assert worker.owns_model is False
        await wait_for(lambda: worker.status == "completed")
        assert len(requests) == 2
        assert f"{requests[-1].model.provider}/{requests[-1].model.model_id}" == "openai/gpt-6.1"
        assert receipt_label == "openai/gpt-6.1"
    finally:
        release.set()
        await root.dispose()


@pytest.mark.asyncio
async def test_a_resume_in_operator_mode_restamps_the_recorded_tier_on_the_new_row(
    tmp_path, monkeypatch
):
    """The LAST place a recorded tier is honoured, driven end to end.

    Pinning the resolver directly (above) proves the resolution; it does not
    prove the ROW. A resume is the one path that re-launches a child from a
    RECORDED tier under a policy that refuses new pins, so a refactor that
    re-resolved on another line, or dropped the tier from the record, would
    leave the resolver's unit test green while the resumed child ran on the
    session's model under a row that said otherwise. Asserted on the row's
    ``model_label`` because that is what the panel, the cost accounting and the
    parent's launch line read.
    """
    from local_operator.config import ConfigManager

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    ConfigManager(tmp_path / "config").set_config_value(
        "subagents",
        {"model_choice": "operator", "models": {"hi": "anthropic/claude-opus-5"}},
    )
    session = make_session(tmp_path)
    job_id = session._launch_subagent(label="rev", prompt="review it", effort="hi")

    def settled() -> bool:
        row = session.jobs.get(job_id)
        return row is not None and row.status == "completed"

    await wait_for(settled)

    first = session.jobs.get(job_id)
    assert first is not None
    assert first.model_label == "anthropic/claude-opus-5"
    assert first.owns_model is True

    new_id, error = session.subagent_comms.resume(job_id, "carry on")

    assert error is None and new_id is not None
    resumed = session.jobs.get(new_id)
    assert resumed is not None
    # Honoured, not re-chosen by the model: the recorded tier still decides, and
    # the new row says so rather than defaulting to the session's model.
    assert resumed.model_label == "anthropic/claude-opus-5"
    assert resumed.owns_model is True
    assert resumed.effort == "hi"
    await session.dispose()


@pytest.mark.asyncio
async def test_a_launch_line_without_a_job_manager_says_nothing_about_models(tmp_path, monkeypatch):
    """A host that keeps no job rows must not get an invented model.

    The reduced hosts (and this file's own ``ToolContext``) hand ``task`` a
    launcher and nothing else, so the label is unknown rather than inherited —
    and the line falls back to exactly the shape it had before this field
    existed, which is what keeps those hosts' assertions honest.
    """
    from local_operator.tools.builtin import execute_task

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))

    def launcher(label, prompt, *, agent="task", effort=None, model=None):
        return f"job-{label}"

    context = ToolContext(subagent_launcher=launcher, session_model_label="test/m")
    result = await execute_task("call-1", {"label": "x", "prompt": "go"}, None, None, context)
    text = "".join(block.text for block in result.content if isinstance(block, TextContent))
    assert "- x (task): job job-x" in text
    assert "on " not in text


# ---------------------------------------------------------------------------
# the resolution read is FRESH and never silently substitutes
# ---------------------------------------------------------------------------


def test_a_role_pin_written_after_the_session_starts_reaches_the_next_spawn(tmp_path, monkeypatch):
    """R1: the launch read is FRESH, not up to a refresh interval stale.

    The write lands through a SECOND registry — the shape the requirement is
    about (another lop process, an import, a sync): a write through the
    SESSION's own registry primes its memory by contract, so the
    discriminating case is the cross-process one, where the session's cached
    view would serve the pre-write world until the interval elapsed.
    """
    from local_operator.agents import AgentRegistry
    from local_operator.tools.agent_tool import AgentParams, write_profile

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    write_tiers(tmp_path / "config", hi="anthropic/claude-opus-5")
    registry = AgentRegistry(tmp_path / "agents")
    session = make_session(tmp_path)
    session.agent_registry = registry

    # No designer row yet: the packaged seed (which pins nothing by design)
    # resolves and the child inherits — the documented default keeps working.
    assert session._resolve_subagent_model("designer", None, strict=True) is None

    # Another process pins the role NOW, through the real writer.
    other_process = AgentRegistry(tmp_path / "agents")
    write_profile(
        other_process,
        AgentParams(
            op="create",
            name="designer",
            description="Designs",
            instructions="Design it.",
            effort="hi",
        ),
        creating=True,
        scope="global",
    )

    spec = session._resolve_subagent_model("designer", None, strict=True)
    assert spec is not None
    assert (spec.provider, spec.model_id) == ("anthropic", "claude-opus-5")


def test_an_unreadable_registry_refuses_the_launch_instead_of_silently_inheriting(
    tmp_path, monkeypatch
):
    """R1: "the registry could not be read" is NOT "no role of that name".

    The old swallow sent this down the seed path (a seed carries no operator
    pin) and the child inherited the session model with no trace — the silent
    substitution the strict tier path refuses one layer up. Both read layers
    are covered: the completeness gate and a lookup that dies after it.
    """
    from local_operator.session.errors import ProfileRegistryUnavailable

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))

    class _CompletenessGateFails:
        def require_complete_metadata(self):
            raise ProfileRegistryUnavailable()

        def get_agent_by_name(self, name):  # pragma: no cover - must not be reached
            raise AssertionError("lookup must not run under a failed gate")

    class _LookupDiesAfterTheGate:
        def require_complete_metadata(self):
            return None

        def get_agent_by_name(self, name):
            raise OSError("interrupted mount")

    for unreadable in (_CompletenessGateFails(), _LookupDiesAfterTheGate()):
        session = make_session(tmp_path)
        session.agent_registry = unreadable

        with pytest.raises(SubagentModelUnavailable) as caught:
            session._resolve_subagent_model("reviewer", None, strict=True)
        assert "agent registry could not be read" in caught.value.reason
        # And the LAUNCH goes through the same refusal with no job row.
        with pytest.raises(SubagentModelUnavailable):
            session._launch_subagent(label="review", prompt="review it", agent="reviewer")
        assert not session.jobs.list()


# ---------------------------------------------------------------------------
# per-tier reasoning effort (#2428)
# ---------------------------------------------------------------------------


def test_a_bare_tier_still_runs_at_the_models_own_default(tmp_path, monkeypatch):
    """The unchanged half: a bare ``provider/model`` tier carries no effort, so
    the child keeps whatever ``build_model_spec`` seeds (Opus 5.5 documents
    ``medium``). Pinned so the mapping form below is visibly additive."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    write_tiers(tmp_path / "config", hi="anthropic/claude-opus-5-5")
    session = make_session(tmp_path)

    spec = session._resolve_subagent_model("task", "hi", strict=True)
    assert spec is not None
    assert spec.reasoning_effort == "medium"


def test_a_tier_mapping_carries_its_reasoning_effort(tmp_path, monkeypatch):
    """#2428: ``hi: {model, effort}`` resolves the same model as the bare
    selector and runs it at the configured depth rather than the model default."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    write_tiers(tmp_path / "config", hi={"model": "anthropic/claude-opus-5-5", "effort": "xhigh"})
    session = make_session(tmp_path)

    spec = session._resolve_subagent_model("task", "hi", strict=True)
    assert spec is not None
    assert (spec.provider, spec.model_id) == ("anthropic", "claude-opus-5-5")
    assert spec.reasoning_effort == "xhigh"


def test_a_tier_effort_is_clamped_to_the_target_ladder(tmp_path, monkeypatch):
    """A level the model does not offer is clamped to its nearest rung, as a
    fallback-chain hop's effort is, never sent blind (a 400 at the first call)."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    # Opus 4.5's ladder stops at ``high``.
    write_tiers(tmp_path / "config", hi={"model": "anthropic/claude-opus-4-5", "effort": "max"})
    session = make_session(tmp_path)

    spec = session._resolve_subagent_model("task", "hi", strict=True)
    assert spec is not None
    assert spec.reasoning_effort == "high"


def test_an_auto_tier_effort_runs_at_the_models_own_default(tmp_path, monkeypatch):
    """R1-3: ``effort: auto`` is the explicit spelling of "no override" (the
    word a chain hop uses), so it resolves exactly like an omitted effort:
    Opus 5.5's own documented default, ``medium``."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    write_tiers(tmp_path / "config", hi={"model": "anthropic/claude-opus-5-5", "effort": "auto"})
    session = make_session(tmp_path)

    spec = session._resolve_subagent_model("task", "hi", strict=True)
    assert spec is not None
    assert (spec.provider, spec.model_id) == ("anthropic", "claude-opus-5-5")
    assert spec.reasoning_effort == "medium"


def test_a_caller_may_borrow_a_tiers_model_without_its_effort(tmp_path, monkeypatch):
    """R1-2: the supplement renderer reads ``hi`` for its MODEL; it is not a
    delegated role and its token cap counts reasoning, so it asks for the model
    at its own default. Every other caller still gets the tier's effort."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    write_tiers(tmp_path / "config", hi={"model": "anthropic/claude-opus-5-5", "effort": "max"})
    session = make_session(tmp_path)

    bare = session._resolve_subagent_model("task", "hi", apply_tier_effort=False)
    assert bare is not None
    assert (bare.provider, bare.model_id) == ("anthropic", "claude-opus-5-5")
    assert bare.reasoning_effort == "medium"
    tiered = session._resolve_subagent_model("task", "hi")
    assert tiered is not None
    assert tiered.reasoning_effort == "max"


def test_a_sentinel_tier_mapping_runs_the_session_model_at_its_effort(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    write_tiers(tmp_path / "config", lo={"model": "default", "effort": "low"})
    opus = ModelSpec(
        provider="anthropic",
        model_id="claude-opus-5-5",
        context_window=200_000,
        max_output_tokens=4_096,
        reasoning_efforts=("low", "medium", "high", "xhigh", "max"),
        reasoning_effort="high",
        reasoning_default_effort="medium",
    )
    session = Session(
        model=opus,
        stream_fn=OneShotStream(),
        tools=[],
        transcript=Transcript(tmp_path / "sess"),
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable", "env"],
    )

    spec = session._resolve_subagent_model("task", "lo", strict=True)
    assert spec is not None
    assert (spec.provider, spec.model_id) == ("anthropic", "claude-opus-5-5")
    assert spec.reasoning_effort == "low"
    # The parent's own spec is untouched.
    assert session.model.reasoning_effort == "high"


@pytest.mark.parametrize(
    "value",
    [
        {"model": "anthropic/claude-opus-5-5", "effort": "extreme"},
        {"model": "anthropic/claude-opus-5-5", "effort": 3},
        {"model": "anthropic/claude-opus-5-5", "effort": "high", "temperature": 0.2},
        {"effort": "high"},
    ],
)
def test_a_malformed_tier_mapping_is_a_named_refusal(tmp_path, monkeypatch, value):
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    write_tiers(tmp_path / "config", hi=value)
    session = make_session(tmp_path)

    with pytest.raises(SubagentModelUnavailable) as caught:
        session._launch_subagent(label="review", prompt="review it", effort="hi")
    assert "subagents.models.hi=" in caught.value.reason
    assert not session.jobs.list()


@pytest.mark.asyncio
async def test_a_role_pinned_to_an_effort_tier_sends_that_effort(tmp_path, monkeypatch):
    """The real launch path end to end: a ROLE pinned to ``hi`` launches, and
    the child's own provider request carries the tier's effort."""
    from local_operator.agents import AgentRegistry
    from local_operator.tools.agent_tool import AgentParams, write_profile

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    write_tiers(tmp_path / "config", hi={"model": "anthropic/claude-opus-5-5", "effort": "high"})
    registry = AgentRegistry(tmp_path / "agents")
    write_profile(
        registry,
        AgentParams(
            op="create",
            name="reviewer",
            description="Reviews a diff",
            instructions="Review it.",
            effort="hi",
        ),
        creating=True,
        scope="global",
    )
    session = make_session(tmp_path)
    session.agent_registry = registry
    stream = session._stream_fn
    assert isinstance(stream, OneShotStream)

    session._launch_subagent(label="review", prompt="review it", agent="reviewer")
    await wait_for(lambda: bool(stream.requests))
    [request] = stream.requests
    assert request.model.model_id == "claude-opus-5-5"
    assert request.model.reasoning_effort == "high"
    await session.dispose()


# ---------------------------------------------------------------------------
# the inherit sentinel: a role that pins the LAUNCHING SESSION's model
# ---------------------------------------------------------------------------


def install_coder_seed(registry) -> None:
    """The packaged ``coder`` seed, installed as an ordinary role row.

    The seed is the PUBLISHED definition of the role (the Agent Hub serves
    these names straight from the packaged files), so a test that wants the
    role to carry the inherit pin installs the seed rather than hand-writing a
    row: the row is a copy of the seed, and a copy is what a teammate pulling
    the role actually gets.
    """
    from local_operator.agent_profiles import install_seed

    assert install_seed("coder", registry=registry, scope="global") is not None


def test_a_role_pinning_the_session_model_runs_on_it_even_when_the_launch_passes_a_tier(
    tmp_path, monkeypatch
):
    """The absolute pin: a launch tier does not move it.

    The incident this closes, measured on this machine: 143 coder launches ran
    on a tier a delegating model passed (``effort="hi"``) instead of the
    launching session's model. The tier is CONFIGURED here, so the launch would
    have succeeded either way — what is asserted is WHICH model the child runs
    on, and the layer the receipt names as the decider.
    """
    from local_operator.agents import AgentRegistry

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    write_model_choice_config(
        tmp_path / "config", {"hi": "anthropic/claude-sonnet-5-5"}, choice="model"
    )
    registry = AgentRegistry(tmp_path / "agents")
    install_coder_seed(registry)
    session = make_session(tmp_path)
    session.agent_registry = registry

    spec, source = session._resolve_subagent_selection("coder", "hi", strict=True)
    assert spec is not None
    assert (spec.provider, spec.model_id) == (MODEL.provider, MODEL.model_id)
    # The deciding layer is the ROLE, not the tier that was passed: the receipt
    # has to name the layer that actually decided, or a reader would look for
    # the tier the caller passed and find the child somewhere else entirely.
    assert source == "role_inherit"

    # And with no tier at all the answer is the same model, by the same layer.
    spec, source = session._resolve_subagent_selection("coder", None, strict=True)
    assert spec is not None
    assert (spec.provider, spec.model_id) == (MODEL.provider, MODEL.model_id)
    assert source == "role_inherit"


def test_an_operator_override_moves_the_inherit_sentinel_but_a_delegating_pick_cannot(
    tmp_path, monkeypatch
):
    """The sentinel is the session's default for delegations, not a wall the
    OPERATOR cannot cross.

    ``SubagentComms.operator_set_model`` resolves the picked model with
    ``operator_override=True`` so ``/model`` on an inherit-pinned role (the
    packaged ``coder`` seed is one) lands on the pick instead of the session's
    own model; a delegating model's pick still cannot move it.
    """
    from local_operator.agents import AgentRegistry

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    write_model_choice_config(
        tmp_path / "config", {"hi": "deepseek/deepseek-flash"}, choice="model"
    )
    registry = AgentRegistry(tmp_path / "agents")
    install_coder_seed(registry)
    session = make_session(tmp_path)
    session.agent_registry = registry
    picked = ModelSpec(provider="deepseek", model_id="deepseek-flash")
    monkeypatch.setattr(
        "local_operator.mobile.peer_model.validate_peer_selection", lambda p, m: picked
    )

    # A delegating model's pick stays pinned to the session's model.
    spec, source = session._resolve_subagent_selection(
        "coder", None, strict=True, model="deepseek/deepseek-flash"
    )
    assert spec is not None
    assert (spec.provider, spec.model_id) == (MODEL.provider, MODEL.model_id)
    assert source == "role_inherit"

    # The operator naming a model directly moves even the sentinel.
    spec, source = session._resolve_subagent_selection(
        "coder", None, strict=True, model="deepseek/deepseek-flash", operator_override=True
    )
    assert spec is not None
    assert (spec.provider, spec.model_id) == (picked.provider, picked.model_id)
    assert source == "explicit_model"


@pytest.mark.asyncio
async def test_a_role_pinning_the_session_model_launches_on_it_and_is_never_refused(
    tmp_path, monkeypatch
):
    """The real launch path: the child's own request carries the session's model.

    The strict path REFUSES a tier that names a model nothing is configured at,
    so the sentinel's being resolvable is worth asserting on its own: a role
    that pins the session's model must not die at the launch for a tier it
    never asked for.
    """
    from local_operator.agents import AgentRegistry

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    write_model_choice_config(
        tmp_path / "config", {"hi": "anthropic/claude-sonnet-5-5"}, choice="model"
    )
    registry = AgentRegistry(tmp_path / "agents")
    install_coder_seed(registry)
    session = make_session(tmp_path)
    session.agent_registry = registry
    stream = session._stream_fn
    assert isinstance(stream, OneShotStream)

    session._launch_subagent(label="code", prompt="write it", agent="coder", effort="hi")
    await wait_for(lambda: bool(stream.requests))
    [request] = stream.requests
    assert (request.model.provider, request.model.model_id) == (
        MODEL.provider,
        MODEL.model_id,
    )
    await session.dispose()


@pytest.mark.asyncio
async def test_the_launch_receipt_says_the_passed_tier_was_not_applied(tmp_path, monkeypatch):
    """No silent substitution: the result names the model, the layer, and the
    tier that was dropped.

    A receipt that read as though the caller's pick had taken effect would be
    the substitution by another name — the delegating model would believe its
    ``effort="hi"`` bought a model it did not get, and would keep buying it.
    """
    from local_operator.agents import AgentRegistry
    from local_operator.tools.builtin import execute_task

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    write_model_choice_config(
        tmp_path / "config", {"hi": "anthropic/claude-sonnet-5-5"}, choice="model"
    )
    registry = AgentRegistry(tmp_path / "agents")
    install_coder_seed(registry)
    session = make_session(tmp_path)
    session.agent_registry = registry

    result = await execute_task(
        "call-1",
        {"label": "code", "prompt": "write it", "agent": "coder", "effort": "hi"},
        None,
        None,
        session._build_tool_context(),
    )
    text = "".join(block.text for block in result.content if isinstance(block, TextContent))
    # The model the child WILL run on, the deciding layer, and the value that
    # was passed and not applied — all three, on the one line the delegating
    # model reads back.
    assert f"on {MODEL.provider}/{MODEL.model_id}" in text
    assert "selection: role_inherit" in text
    assert "effort='hi'" in text
    assert "NOT applied" in text
    await session.dispose()
