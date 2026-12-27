"""Tests for the template renderer and system-prompt block builder."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import pytest

from local_operator.harness.types import AgentTool, ToolContext

# Taken at import, before the autouse fixture pins the module attribute.
from local_operator.prompts_api import (
    CHANNEL_ASK,
    CHANNEL_HUB,
    CHANNEL_NONE,
    TOOL_INVENTORY_HEADING,
)
from local_operator.prompts_api import (  # noqa: E402
    _host_is_headless_node as _REAL_HOST_IS_NODE,
)
from local_operator.prompts_api import (
    assemble_system_block_sections,
    build_system_blocks,
    render_string,
    render_template,
    render_tool_inventory_block,
    split_inventory_sections,
    split_system_block_sections,
    split_tail_sections,
)
from local_operator.tools import builtin


@pytest.fixture(autouse=True)
def _force_browser_available(monkeypatch):
    """The inventory assertion spans the full default surface including
    ``browser``, whose builder is gated on a reachable CMUX browser that CI
    lacks; force the predicate so the ordering test is deterministic.

    The app's browser host is forced OFF for the same reason, and explicitly:
    it is a THIRD term of the same ``createIf`` gate, so a developer with the
    desktop app running would otherwise flip every host-diagnosis assertion in
    this file from a probe that has nothing to do with the test. Tests that
    need it ON say so themselves.

    ``console`` is the same story one capability over, with the OPPOSITE polarity
    and for a reason of its own: it is forced ON here, not OFF. The default surface
    this file asserts the order of
    (``test_inventory_block_matches_default_tool_order``, against
    ``DEFAULT_TOOL_NAMES``) CONTAINS ``console`` — the tool is absent rather than
    hidden where the app cannot serve it, so what the gate decides is whether that
    assertion sees the full default surface or a subset one tool lighter that
    depends on whether the developer happens to be running the desktop app.
    Nothing console-specific is asserted in THIS file: the note's three states
    (host has the app, host has no app, role not given the tool) belong to
    ``test_prompts_console_flags.py``, which sets the gate itself in both
    directions. A reader who "fixed" this line to ``False`` would break the
    ordering assertion, which is why the comment now says which way it is forced.

    ``generate_image`` is ``console``'s story again (image-generation restore,
    2026-10-08): its builder is createIf-gated on the machine having SOME image
    provider credential (``imagegen.availability.image_provider_reachable``) and
    the ordering assertion spans ``DEFAULT_TOOL_NAMES``, which now contains it.
    A CI runner has no stored image credential, so an unforced predicate would
    decide the expected list by machine — the exact dependence this fixture
    exists to remove (``scripts/real_tool_surface`` binds the same predicate for
    the context-budget guard).
    """
    monkeypatch.setattr(builtin, "cmux_browser_available", lambda: True)
    monkeypatch.setattr(builtin, "ui_browser_advertisable", lambda: False)
    monkeypatch.setattr(builtin, "ui_console_advertisable", lambda: True)
    from local_operator.tools import image_tool

    monkeypatch.setattr(
        image_tool.image_availability, "image_provider_reachable", lambda *args, **kwargs: True
    )
    # Node-ness is pinned OFF for the same reason the app's host is: run on a
    # headless mesh node, the no-browser note would flip to its node variant
    # from a probe that has nothing to do with the test. Tests that need it ON
    # say so themselves.
    import local_operator.prompts_api as prompts_api_module

    monkeypatch.setattr(prompts_api_module, "_host_is_headless_node", lambda: False)


if TYPE_CHECKING:
    from local_operator.harness.wake import WakeSchedule


def _tool(name: str, description: str, hidden: bool = False) -> AgentTool:
    async def _noop(*_args, **_kwargs):  # pragma: no cover — never executed here
        raise AssertionError("not called")

    return AgentTool(name=name, description=description, hidden=hidden, execute=_noop)


class _FakeSchedulerForBlocks:
    """Minimal scheduler so create_tools includes wake for ordering checks."""

    @property
    def schedules(self) -> list["WakeSchedule"]:
        return []

    async def update(self, schedules: list["WakeSchedule"]) -> None:
        pass


class _FakeMonitorSchedulerForBlocks:
    """Minimal monitor scheduler (the Runtime_checkable protocol's surface).

    ``monitor`` is createIf-gated on ``ToolContext.monitor_scheduler`` exactly
    as ``wake`` is on ``wake_scheduler``, and ToolContext's runtime_checkable
    protocol means every member must exist for the context to validate.
    """

    @property
    def monitors(self) -> list[Any]:
        return []

    async def update(self, monitors: list[Any]) -> None:
        pass

    async def create(self, request: Any, *, cwd: str) -> dict[str, Any]:
        return {}

    async def cancel(self, monitor_id: str) -> dict[str, Any]:
        return {}

    def index_rows(self) -> list[dict[str, Any]]:
        return []


class _FakeJobsForBlocks:
    """Minimal job manager so create_tools includes task/wait/jobs."""

    def get(self, job_id: str, *, registrant_id: str | None = None) -> Any:
        return None

    def list(self, *, registrant_id: str | None = None) -> list[Any]:
        return []

    async def cancel(self, job_id: str, *, registrant_id: str | None = None) -> bool:
        return False


class _FakeCommsForBlocks:
    """Minimal comms so create_tools includes hub for ordering checks."""

    def is_child(self, job_id: str | None) -> bool:
        return False


async def _fake_ask_for_blocks(questions: list[Any]) -> dict[str, list[str]] | None:
    """Minimal ask hook so create_tools includes ask for ordering checks."""
    return None


async def _notify_door_for_blocks() -> str:
    return "Notified."


async def _music_journal_for_blocks(record: dict[str, object]) -> None:
    """Presence-only ``music_job_v1`` journal door: the music trio's createIf
    reads that it is bound, and an ordering test never calls it."""


async def _quiet_door_for_blocks() -> None:
    """Minimal quiet-end door so create_tools includes no_reply for ordering
    checks (docs/design/quiet-turns.md §4; presence-only, like the ask hook
    above — the ordering assertion spans the FULL surface)."""
    return None


def _plugin_authority_for_blocks(
    plugin: str, op: str, add_account: bool, optional_bundles: tuple[str, ...]
) -> str:
    """Supply the owner host's capability without authorizing any setup."""
    return "not_requested"


# ---------------------------------------------------------------------------
# render_string / render_template engine
# ---------------------------------------------------------------------------


def test_plain_variable() -> None:
    assert render_string("Hello {{name}}!", {"name": "World"}) == "Hello World!"


def test_missing_variable_renders_empty() -> None:
    assert render_string("a{{missing}}b", {}) == "ab"


def test_if_true_and_false() -> None:
    assert render_string("{{#if flag}}on{{/if}}", {"flag": True}) == "on"
    assert render_string("{{#if flag}}on{{/if}}", {"flag": False}) == ""
    assert render_string("{{#if flag}}on{{/if}}", {}) == ""
    # truthy non-bool values activate the branch
    assert render_string("{{#if x}}y{{/if}}", {"x": "text"}) == "y"


def test_nested_if() -> None:
    template = "{{#if a}}A{{#if b}}B{{/if}}{{/if}}"
    assert render_string(template, {"a": True, "b": True}) == "AB"
    assert render_string(template, {"a": True, "b": False}) == "A"
    assert render_string(template, {}) == ""


def test_each_over_strings() -> None:
    template = "{{#each items}}- {{this}}\n{{/each}}"
    assert render_string(template, {"items": ["x", "y"]}) == "- x\n- y\n"


def test_each_over_dicts_exposes_keys() -> None:
    template = "{{#each tools}}{{name}}={{value}} {{/each}}"
    out = render_string(template, {"tools": [{"name": "a", "value": 1}, {"name": "b", "value": 2}]})
    assert out == "a=1 b=2 "


def test_each_missing_or_empty_renders_nothing() -> None:
    assert render_string("[{{#each items}}x{{/each}}]", {}) == "[]"
    assert render_string("[{{#each items}}x{{/each}}]", {"items": []}) == "[]"


def test_unclosed_block_raises() -> None:
    with pytest.raises(ValueError):
        render_string("{{#if x}}never closed", {"x": True})


def test_stray_closing_tag_raises() -> None:
    # RT-20/RT-33: a closer with no opener is a build bug, not silent text.
    for template in ("{{/if}}", "text {{/each}}", "{{#if x}}{{/each}}{{/if}}"):
        with pytest.raises(ValueError):
            render_string(template, {"x": True})


def test_nested_each_inside_if() -> None:
    # RT-33: block nesting composes; the each body re-renders per item.
    template = "{{#if show}}[{{#each items}}{{this}},{{/each}}]{{/if}}"
    assert render_string(template, {"show": True, "items": [1, 2]}) == "[1,2,]"
    assert render_string(template, {"show": False, "items": [1, 2]}) == ""


def test_dotted_path_lookup() -> None:
    # RT-33: dotted paths resolve through nested dicts; a missing hop -> empty.
    assert render_string("{{a.b.c}}", {"a": {"b": {"c": "deep"}}}) == "deep"
    assert render_string("{{a.x.c}}", {"a": {"b": {"c": "deep"}}}) == ""


def test_system_md_loads_and_renders() -> None:
    text = render_template("system.md", {})
    assert "Local Operator" in text
    assert "<skills>" in text
    assert "skill://<name>" in text
    assert "skill://<name>/<relpath>" in text


def test_system_md_states_harness_identity() -> None:
    """The prompt must tell the agent it IS the local-operator harness, run as
    ``lop``, so a question about the harness/itself is answered rather than
    treated as an unknown third-party tool. Asserts the behaviour contract, not
    exact wording — reword freely, but keep the identity and the command name.
    """
    text = render_template("system.md", {})
    assert "harness" in text
    # The standard command name must be named so the agent can tell a user how
    # to run/update it.
    assert "`lop`" in text


def test_system_md_requires_owned_browser_cleanup_before_final_response() -> None:
    """Long-lived interactive sessions do not dispose between turns, so the
    packaged invariant must make normal cleanup the agent's responsibility.

    Rendered with ``has_browser`` because the browser sections are gated: the
    invariant only has to reach a session that actually has the tool.
    """
    text = render_template("system.md", {"has_browser": True})
    assert "action=close" in text
    assert "BEFORE the final response" in text
    assert "Never close another" in text
    assert "session teardown is a fallback" in text


def test_browser_prose_is_gated_on_the_tool_being_present() -> None:
    """~1,500 characters of browser instruction must not ship to a host whose
    `browser` builder returned None — and the two halves must not both ship.

    The setup playbook ("the extension can be set up in a minute") is the
    mirror image of the usage prose, so exactly one of them is correct for any
    given session.

    Asserts the TEMPLATE's branching only. The wiring — what
    ``build_system_blocks`` actually passes — is pinned separately below,
    because a test that hand-writes the flags cannot observe a caller that
    passes the wrong ones.
    """
    usage = "Browser work goes through the `browser` tool"
    setup = "When the `browser` tool is NOT in your tool list"

    with_browser = render_template("system.md", {"has_browser": True, "no_browser": False})
    assert usage in with_browser
    assert setup not in with_browser

    without = render_template("system.md", {"has_browser": False, "no_browser": True})
    assert usage not in without
    assert setup in without
    # The gating is only worth doing if it actually removes weight.
    assert len(without) < len(with_browser)


def test_system_md_teaches_eval_digest_pipeline() -> None:
    """The prompt must steer multi-step work into one ``eval`` that prints a
    compact digest, with full output kept fetchable via ``spill://`` — the
    token-efficiency guidance. Contract, not wording.
    """
    text = render_template("system.md", {})
    assert "eval" in text
    assert "spill://" in text


def test_system_md_points_scratch_work_at_the_scratchpad() -> None:
    """The pointer must name the scheme, say what it is FOR, and name the guide
    explicitly — guides are selected semantically per task, so a bare "read the
    notes guide" would be unresolvable on a turn that did not select one.
    """
    # Normalized: the source is hard-wrapped, so an asserted phrase may
    # straddle a line break.
    text = " ".join(render_template("system.md", {}).split())
    assert "`scratchpad://`" in text
    assert "read scratchpad://" in text
    assert "guide://scratchpad" in text
    # It rides the cached prefix of every call, so the paragraph stays small:
    # the guide carries the detail.
    assert text.count("scratchpad://") <= 6


def test_system_md_names_the_places_scratch_must_not_land_in() -> None:
    """The pointer said where scratch BELONGS and never named the two places a
    session actually drops it instead: the user's working directory, and ``/tmp``.

    The second is the measured one — a session wrote its generator to
    ``/tmp/lopost.py`` and its render passes under ``mktemp -d
    /tmp/lopost-XXXXXX`` — and the reason is a fact about the host rather than a
    preference: macOS's ``com.apple.tmp_cleaner`` prunes ``/tmp`` after three
    days, so a session can outlive its own scratch there.

    Contract, not wording: both traps named, the pruning reason stated, the
    paragraph scoped to TEXT scratch — the store refuses a binary, so an
    unqualified "scratch" promises a home it cannot keep — and the pointer to
    the guide kept, because the guide is where a binary's own home is answered.

    The text scope is asserted as the SCOPE it is (the paragraph says which kind
    of scratch it is talking about, and where the rest is answered) and not by
    the absence of the word "binary": a paragraph can stay silent on binaries
    and still promise them a home, so an absence assertion is one no regression
    can fail.
    """
    # Normalized: the source is hard-wrapped, so an asserted phrase may
    # straddle a line break.
    text = " ".join(render_template("system.md", {}).split())
    paragraph = text[text.index("Text scratch of your own") : text.index("Keep the todo list")]
    assert "not the working directory" in paragraph
    assert "`/tmp`" in paragraph
    assert "three days" in paragraph
    # TEXT scratch, said so: the store is text, and the guide's bullet is the
    # only place a binary's home is answered — so this paragraph must keep
    # pointing there rather than leave the reader to assume the store holds it.
    assert paragraph.startswith("Text scratch of your own")
    assert "guide://scratchpad" in paragraph


def test_system_md_frames_the_web_as_a_verification_surface() -> None:
    """Verification must not be defined as a closed set of LOCAL actions.

    The first working principle used to enumerate verification as "run the
    command, read the file, search the workspace" — three members, all local
    and complete-sounding. An agent following it faithfully never reaches the
    web, because by the definition it was handed it has already verified. That
    is why lookups only happened when a user asked for them explicitly.
    Contract, not wording: the enumeration must keep a web member.
    """
    # Normalized: the source is hard-wrapped at 79 columns, so any asserted
    # phrase may straddle a line break.
    text = " ".join(render_template("system.md", {}).split())
    # The persona paragraph enumerates the toolset and states when to use it.
    # Both halves carried the closed-local framing, and this one is read FIRST
    # — a later bullet asking for web research argues uphill against a persona
    # that already scoped tool use to "the machine's state".
    assert "workspace/web search" in text
    assert "or something you would otherwise recall" in text
    # The working principle's own enumeration of what verifying means.
    assert "search the workspace, look it up on the web" in text


def test_system_md_teaches_when_to_research_without_making_it_reflexive() -> None:
    """The research bullet has to carry four clauses that pull against each
    other, so all four are pinned as behaviour.

    Naming the tools alone would produce an agent that searches on every task —
    a latency and token cost paid on work that never needed it. The trigger is
    deliberately self-observational ("you notice you are guessing") rather than
    a topic list, because a topic list invites keyword matching and generalises
    to nothing outside it. The last clause exists so a result informs the work
    without becoming it.
    """
    text = " ".join(render_template("system.md", {}).split())
    # 1. The tools are named as the answer to stale knowledge.
    assert "`web_search`/`web_fetch`" in text
    # 2. Staleness is the stated reason, not a preference.
    assert "cutoff" in text
    # 3. Not reflexive: a trigger the agent evaluates against itself, plus an
    #    explicit brake. Stated trigger-then-brake so the agent learns what
    #    fires the search before it learns what suppresses it.
    assert "when guessing" in text
    assert "not on every task" in text
    # 4. Results inform, never dictate, are never copied wholesale, and — the
    #    clause that is easy to miss — never bound the options considered. An
    #    agent can honour "never the answer" and still weigh only the three
    #    approaches a search surfaced.
    assert "inputs, not answers" in text
    assert "not answers or limits on your options" in text


@pytest.mark.parametrize(
    "flags",
    [
        {},
        {"no_workspace": True, "has_workspace": False, "no_web": True, "has_web": False},
    ],
    ids=["workspace", "mcp-only"],
)
def test_system_md_stops_research_at_sufficiency_and_fans_out_only_needed_calls(
    flags: dict[str, bool],
) -> None:
    """Research economy: a stopping rule and a fan-out criterion, in every arm.

    A paired cost run against Claude Code on the same short research tasks
    measured ~91 tool calls here against ~60 there, at equal accuracy: sibling
    searches and fetches batched speculatively ("Parallelize independent work:
    batch calls" read as "fire everything that might help") and claims
    re-verified after a read source already supported them. Contract:
    - parallelism survives, but only for calls needed whatever the others
      return — the criterion that excludes speculative fan-out while keeping
      independent file reads concurrent on long coding tasks;
    - one read source settles a claim, with exactly three reopeners (conflict,
      staleness, a task that requires more) so dates and status are not taken
      from one stale page. The third used to read "corroboration is
      requested", and a paired long-task research run showed the economy rule
      outranking the task's own per-item citation requirement: asked to cite,
      for each of 28 PEPs, a fetched page showing that PEP's header, the agent
      cited one aggregate index for all 28 (1/28 cites, both reps). A paired
      probe showed that "the task requires more, e.g. per-item sources" alone
      did not move it (the index "lists each PEP's header fields", so it
      counted as a per-item source: 0/28), while also saying what per item
      means — the item's own page, not an index — did (15 per-PEP pages
      fetched before the probe's spend cap). A task's stated sources are part
      of the claim;
    - "cross-check other sources" is gone from the truncation rule, which keeps
      its paging instruction (PR #4375 B1).
    The savings are unproven until a live paired run; this pins the wording.
    """
    text = " ".join(render_template("system.md", dict(flags)).split())
    assert "**Parallelize only calls needed whatever the others return**" in text
    assert "batch calls" not in text
    assert (
        "Start with a fast overview, then drill down into every gap, anomaly or large "
        "contributor until the full task is verified complete; per item means its own "
        "page, not an index."
    ) in text
    assert "corroboration is requested" not in text
    assert (
        "Page through a capped or truncated result before calling a list or count complete."
    ) in text
    assert "cross-check other sources" not in text


def test_system_md_makes_deciding_the_default_and_asking_the_exception() -> None:
    """The ask paragraph used to open on the capability and never state a brake.

    "When a decision is the user's to make, use `ask`" reads as permission and
    leaves the antecedent — which decisions ARE the user's — entirely to the
    model, which resolves it generously while mid-task and uncertain. Measured
    over 600 local sessions that produced 156 calls, 35 of them in one session
    on fully authorized work, dominated by research results reported back as
    questions. Contract: the paragraph must establish deciding as the default
    and name the alternatives to asking BEFORE it describes the picker, because
    a brake stated after the affordance argues uphill against it.
    """
    text = " ".join(render_template("system.md", {}).split())
    # The inversion: the agent's own judgement is the default path.
    assert "Deciding is your job; `ask` is the exception" in text
    # Restraint has to be actionable, so the alternatives are named as concrete
    # moves — including spending a subagent, which is the user's stated
    # preference for how an agent should reach a defensible answer alone.
    assert "resolve the question yourself" in text
    assert "`reviewer`, `architect`, or `designer` subagent" in text
    # The cost that is invisible from inside the model: a question hands back
    # the work the delegation existed to absorb.
    assert "spends their attention on work" in text


def test_system_md_enumerates_the_cases_that_still_warrant_asking() -> None:
    """A brake with no trigger overshoots into an agent that will not stop at a
    genuinely irreversible fork — a worse failure than the one being fixed, and
    a silent one. So the cases that DO warrant a question are enumerated.

    Four, not three. Review found that a closed set of three put three shipped
    guides outside it while the prompt said "three cases only": the mobile guide
    asks how the portal password should be delivered, and the teams guide asks
    for a roster. Neither is something the user *has*, and neither is research
    an agent can do — the answer does not exist until they state it.
    """
    text = " ".join(render_template("system.md", {}).split())
    assert "destructive or irreversible" in text
    assert "two plausible readings" in text
    assert "only the user has" in text
    # The fourth case, and the reason it cannot be researched away.
    assert "genuinely theirs to state" in text
    assert "does not exist until they say it" in text
    # The counterpart: the categories an agent must settle on its own rather
    # than escalate. Without naming them, "genuinely ambiguous" stretches to
    # cover any question the model finds hard.
    assert "Which library, which layout" in text


def test_system_md_denies_the_ambiguity_escape_hatch_to_technical_forks() -> None:
    """Measured leak, not a hypothetical one.

    An earlier draft of this change said only "two readings lead to materially
    different work". Probed against the live model on a real transcript case
    (two valid ways to make a query fast), it asked anyway and justified itself
    by quoting that clause back: two implementation options were read AS the
    ambiguity. The distinction has to be stated explicitly — ambiguity is not
    knowing what was ASKED, not having found several ways to build it — or the
    exception swallows the rule it is an exception to.
    """
    text = " ".join(render_template("system.md", {}).split())
    # The clause is anchored to the REQUEST's wording, not to the work.
    assert "the words of the request have two plausible readings" in text
    # And the leak is closed by name.
    assert "not that you have found several ways to build it" in text
    assert "Two technical approaches is your choice; take the reversible one" in text
    # The tie-breaker that keeps a close call from becoming a question anyway:
    # uncertainty is discharged into a reversible choice plus a note, which is
    # the behaviour the picker was being misused to get.
    assert "take the reversible one" in text


def test_system_md_treats_a_standing_instruction_as_authorization() -> None:
    """The largest single class of wasted calls was re-confirming the request
    already in flight, including the obvious steps inside it.

    The clause has to cover three distinct shapes, so all three are pinned:
    re-confirming what was asked, re-asking what the conversation settled, and
    requesting permission to continue. The last sentence handles the mid-task
    discovery, which is where the pattern actually fires — an agent finds
    something unexpected and reads its own surprise as grounds to stop, when
    the user has no more information about it than the agent does.
    """
    text = " ".join(render_template("system.md", {}).split())
    assert "already given is standing authorization" in text
    assert "Do not stop to confirm what was already asked for" in text
    assert "do not ask permission to continue" in text
    assert "a reason to fix it and report it" in text


def test_system_md_never_lets_authorization_reach_a_destructive_step_by_implication() -> None:
    """The dangerous direction of this whole change, caught in review.

    Two clauses were individually reasonable and jointly a hole: the trigger
    said "destructive or irreversible and not already authorized", while
    standing authorization was defined to cover "the obvious steps inside it
    and the ones a stated workflow implies". An irreversible step could then be
    authorized BY IMPLICATION and fall outside the trigger — "…and clean up
    afterwards" reaching a `DROP TABLE`. The Safety rules require EXPLICIT
    approval, and under an auto-approving host this paragraph is the only brake
    left, so the two must not disagree.

    Pinned as three separate properties because each closes the hole alone and
    a future edit is likely to touch only one: the trigger demands explicit
    approval, implication is denied reach over destructive steps, and the
    mid-task "fix it rather than ask" instruction carries its own carve-out.
    """
    text = " ".join(render_template("system.md", {}).split())
    assert "the user has not explicitly approved that action" in text
    assert "never extends to a destructive or irreversible step by implication" in text
    # Approval is per-action and named, with the concrete example that shows
    # what "by implication" looked like when it was still reachable.
    assert "approval for the specific action, named" in text
    assert "does not authorize dropping a database" in text
    # The mid-task discovery clause is where the hole would otherwise reopen:
    # "finding a problem is a reason to fix it" must not license an
    # irreversible fix.
    assert "Fix it and report it when the fix is reversible; ask first when it is not" in text


def test_system_md_domain_expert_autonomy_rides_ask_arm_only() -> None:
    """Domain-expert autonomy, passive-click brake, and zero-legwork-offload
    guidance live inside ``{{#if has_ask}}`` so top-level ask-holding sessions
    get them while child subagents (which never hold ``ask``) pay 0 extra wire
    tokens."""
    top = " ".join(render_template("system.md", {"has_ask": True, "no_ask": False}).split())
    for phrase in (
        "You are the domain expert",
        "owning every task/feature end-to-end through release, full-auto by default",
        "consult specialist subagents",
        "clearly right and reversible, decide and act",
        "never ask for a passive click",
        'Never search for, ask for, or wait on a feature/service/domain/security/platform "owner"',
        "seek peer permission",
        "ask humans operational/codebase/ownership info unless opted in",
        "Never offload legwork",
        "app/service naming",
        "launch interactive auth yourself and hand off only an unavoidable browser/2FA click",
        (
            "On overlapping PRs/branches/sessions, collaborate as peers — "
            "never take over edits or wait for permission"
        ),
    ):
        assert phrase in top
    assert "naming apps/service accounts/owners" not in top

    child = " ".join(render_template("system.md", {"has_ask": False, "no_ask": True}).split())
    for phrase in (
        "You are the domain expert",
        "passive click",
        'feature/service/domain/security/platform "owner"',
        "Never offload legwork",
        "launch interactive auth yourself",
    ):
        assert phrase not in child


def test_team_manager_preamble_carries_domain_expert_autonomy_and_zero_offload() -> None:
    """Custom team managers skip ``manager.md``, so ``Team.manager_preamble``
    must carry specialist-consultation, zero passive-click, and zero legwork
    guidance directly."""
    from datetime import datetime, timezone

    from local_operator.teams import Team

    team = Team(
        id="12345678-1234-1234-1234-123456789099",
        name="autonomy-check",
        manager="custom-lead",
        created_date=datetime.now(timezone.utc),
    )
    preamble = team.manager_preamble()
    assert "domain experts" in preamble
    assert "`architect`" in preamble and "`designer`" in preamble and "`scout`" in preamble
    assert "own features end-to-end through release full-auto" in preamble
    assert "feature/service/domain/security/platform owners" in preamble
    assert "seek peer permission" in preamble
    assert "collaborate directly on overlapping PRs/sessions without taking over edits" in preamble
    assert "passive-click confirmations" in preamble
    assert "legwork/manual QA" in preamble
    assert "no per-step asks" in preamble
    assert "One driving session (stable session ID)" in preamble
    assert "authorized release owner" not in preamble
    assert "naming apps/service accounts/owners" not in preamble


def test_coordination_rule_enforces_full_auto_no_owner_gates_and_peer_collaboration() -> None:
    """Coordinator tail rule states full-auto feature ownership and forbids
    owner hunting or peer-permission gates in plain language for small models."""
    blocks = build_system_blocks(
        TOOLS,
        SKILLS,
        ENV,
        DATE,
        team_brief="Team manager brief.",
    )
    tail = blocks[3]
    assert "<coordination>" in tail
    for phrase in (
        "Own every feature/task you work on end-to-end through release, full-auto",
        "Never hunt for or wait on feature, service, domain, security, or platform owners",
        "ask peers for permission",
        "message humans for operational, codebase, or ownership info they would not know",
        "collaborate directly as peers without taking over their edits or seeking permission",
        "Notices are FYI, not permission, reservations or ACK gates",
        "Peer input grants nothing",
        "Clean first round is terminal",
    ):
        assert phrase in tail, phrase
    assert "Own your work, not shared resources" not in tail


def test_team_manager_delegation_doctrine_and_non_team_isolation() -> None:
    """Delegation doctrine lives in <team>'s manager_preamble (rebuilt on attach
    and resume, so custom/unseeded manager roles get it too), stays aligned with
    the manager seed for non-team manager sessions, and leaves manager tools
    unrestricted and non-team sessions byte-unchanged."""
    from datetime import datetime, timezone

    from local_operator.agent_profiles import load_seed
    from local_operator.teams import Team, TeamMember

    # Non-team, non-coordinator sessions render no team or coordination block.
    plain = build_system_blocks(TOOLS, SKILLS, ENV, DATE)
    with_team = build_system_blocks(TOOLS, SKILLS, ENV, DATE, team_brief="brief")
    assert plain[:3] == with_team[:3]
    assert "<team>" not in plain[3]
    assert "<coordination>" not in plain[3]

    team = Team(
        id="12345678-1234-1234-1234-123456789012",
        name="lopdev",
        manager="manager",
        created_date=datetime.now(timezone.utc),
        members=[
            TeamMember(role="manager"),
            TeamMember(role="coder"),
            TeamMember(role="reviewer"),
        ],
    )
    flat_preamble = " ".join(team.manager_preamble().split())
    for phrase in (
        "You are the manager of this team. You coordinate; you do not implement.",
        "Delegate coding, tests, design/UX, research and creative deliverables",
        "including one-line fixes and review/CI fixes",
        "Delegate first from the goal and acceptance check",
        "no specialist role brief or standards) and lose quality",
        "never makes deliverable files yours to edit",
        "git/CI/release ops and non-code tasks",
    ):
        assert phrase in flat_preamble, phrase

    # Standalone manager seed carries the aligned doctrine for non-team manager runs.
    seed = load_seed("manager")
    assert seed is not None
    flat_seed = " ".join(seed.instructions.split())
    assert "going in" in flat_seed and "bare" in flat_seed
    assert "never makes deliverable files yours to edit" in flat_seed

    # A roster slot duplicating the manager must not list `- manager` twice.
    lines = team.roster_lines()
    assert sum(1 for line in lines if line == "- manager" or line.startswith("- manager:")) == 1
    assert "- coder" in lines and "- reviewer" in lines

    # Nested teams with kind="team" and role="manager" are teammates, not the manager slot.
    nested = Team(
        id="12345678-1234-1234-1234-123456789099",
        name="org",
        manager="manager",
        created_date=datetime.now(timezone.utc),
        members=[TeamMember(role="manager", kind="team")],
    )
    assert "- manager (team)" in nested.roster_lines()


def test_system_md_release_ownership_and_irreversible_scope_ride_ask_arm_only() -> None:
    """Concrete destructive examples, narrow trust-boundary phrasing, and
    end-to-end reversible delivery guidance stay inside ``{{#if has_ask}}`` so
    child subagents (``no_ask``) pay 0 extra wire bytes."""
    top = " ".join(render_template("system.md", {"has_ask": True, "no_ask": False}).split())
    for phrase in (
        "(delete, stateful replace, pay, external submit)",
        "(a missing credential, a new trust boundary)",
        "An authorized ship, deploy, migration, or cleanup covers its reversible in-model steps",
        "no per-step asks; stop only for unapproved destructive steps or real API/policy refusals",
    ):
        assert phrase in top

    child = " ".join(render_template("system.md", {"has_ask": False, "no_ask": True}).split())
    for phrase in (
        "(delete, stateful replace, pay, external submit)",
        "(a missing credential, a new trust boundary)",
        "An authorized ship, deploy, migration, or cleanup covers its reversible in-model steps",
        "no per-step asks",
    ):
        assert phrase not in child


def test_compaction_summary_renders_optional_sections() -> None:
    full = render_template(
        "compaction_summary.md",
        {"transcript": "TRANS", "previous_summary": "PREVSUMMARY", "files": "a.py"},
    )
    assert "## Goal" in full
    assert "TRANS" in full
    assert "PREVSUMMARY" in full
    assert "<files>" in full and "a.py" in full

    bare = render_template("compaction_summary.md", {"transcript": "TRANS"})
    assert "Previous summary" not in bare
    assert "<files>" not in bare
    assert "TRANS" in bare


# ---------------------------------------------------------------------------
# build_system_blocks
# ---------------------------------------------------------------------------

TOOLS = [
    _tool("bash", "Run a shell command."),
    _tool("read", "Read a file."),
    _tool("secret", "Hidden thing.", hidden=True),
]
SKILLS = "## Skills\n\n- demo: A demo skill."
ENV = "cwd: /tmp/project\nOS: Darwin"
DATE = "2026-08-04"


def test_blocks_isolate_volatile_content() -> None:
    # Fixed arity, cache-layout order: [instructions, inventory, env, skills].
    # The per-turn volatile skills block rides LAST so a selection change can
    # never invalidate the conversation prefix after it.
    blocks = build_system_blocks(TOOLS, SKILLS, ENV, DATE)
    assert len(blocks) == 4


def test_bridge_clause_is_membership_gated_and_costs_nothing_when_absent() -> None:
    """Coordination prose appears ONLY in a session that holds `bridge`.

    Operator constraint (Team Bridge discoverability, conditional half): a solo
    or signed-out user has no bridge, so the clause must be ABSENT rather than
    empty — the prompt has to be byte-identical to one that never knew the
    clause existed, with no blank line where a sentence used to be.

    The flag is a SINGLE, membership-gated one like ``has_notify``: it reads the
    tool list, not visibility, because a hidden-but-callable `bridge` still
    coordinates. There is deliberately no ``no_bridge`` negation — the tool is
    either there (usage prose) or absent (no clause at all).
    """
    # ``sessions`` is held on both sides because the clause is INLINE on the
    # peer-sessions sentence (its paragraph's line break is gated on that
    # paragraph existing — ``TOOL_GATED_PROSE_FLAGS``); every session that can
    # hold ``bridge`` is a top-level one that holds ``sessions`` too.
    peers = [*TOOLS, _tool("sessions", "Sessions.")]
    solo = build_system_blocks(peers, SKILLS, ENV, DATE)[0]
    assert "guide://team-bridge" not in solo

    bridged = build_system_blocks([*peers, _tool("bridge", "Agent bridge.")], SKILLS, ENV, DATE)[0]
    assert "guide://team-bridge" in bridged
    assert "never a second channel for the same ask" in bridged
    assert "(`guide://team-bridge`), as a peer;" in bridged

    # INLINE: excising the clause must restore the exact absent bytes, which is
    # what proves the marker adds nothing of its own when the flag is false.
    start = bridged.index(" Coordination with another person's agent")
    end = bridged.index("same ask.", start) + len("same ask.")
    assert bridged[:start] + bridged[end:] == solo

    # The explicit override renders the other arm without a tool list, the way
    # ``has_notify`` does, so a test never has to fabricate a bridge runtime.
    bridge_prompt = build_system_blocks(TOOLS, SKILLS, ENV, DATE, has_bridge=True)[0]
    solo_prompt = build_system_blocks(TOOLS, SKILLS, ENV, DATE, has_bridge=False)[0]
    assert "guide://team-bridge" in bridge_prompt
    assert "guide://team-bridge" not in solo_prompt


def test_the_system_prompt_names_user_run_bang_receipts() -> None:
    """The model must be able to tell a command the USER ran (bang-mode) from
    one it issued itself: a `! <command>` user message + bash call + result is
    user-produced context, never the model's own earlier action.

    Bang-mode receipts only arise on interactive operator hosts (where ``ask``
    is in the session's tool set); headless/child tool lists without ``ask``
    omit the rule.
    """
    interactive_blocks = build_system_blocks(
        [*TOOLS, _tool("ask", "Ask the user.")],
        SKILLS,
        ENV,
        DATE,
        interactive=True,
        channel=CHANNEL_ASK,
    )
    assert "bang-mode" in interactive_blocks[0]
    assert "the USER ran directly" in interactive_blocks[0]

    blocks = build_system_blocks(TOOLS, SKILLS, ENV, DATE, interactive=True, channel=CHANNEL_ASK)
    assert "bang-mode" not in blocks[0]
    instructions, inventory, env_block, skills = blocks

    # block 0: stable instructions only
    assert "Local Operator" in instructions
    assert "demo" not in instructions
    assert DATE not in instructions
    assert "Darwin" not in instructions

    # block 1: tool NAMES only — the descriptions are already in the provider
    # tools array, and repeating them here cost ~9,995 chars per request.
    assert "- bash" in inventory
    assert "- read" in inventory
    assert "Run a shell command." not in inventory
    assert "secret" not in inventory
    assert "demo" not in inventory
    assert DATE not in inventory and "Darwin" not in inventory

    # block 2: date + env only
    assert DATE in env_block
    assert "Darwin" in env_block
    assert "demo" not in env_block

    # last block: the skills listing verbatim, and then the interactivity block
    # — which now rides the tail for an ATTACHED session too, so this pins both
    # the verbatim listing and the order they appear in. The body is the QUEUED
    # one because that is the shipped default since 2026-10-03: a session built
    # without touching the flag runs the queue, so that is the composition a real
    # session pays for. (The blocking arm is pinned in the pair test below.)
    assert skills.startswith(SKILLS)
    assert skills == f"{SKILLS}\n\n{ATTACHED_INTERACTIVITY_QUEUED}"


def test_model_label_rides_the_env_block_not_the_stable_head() -> None:
    # The running-model line must be visible to the model, and it belongs in the
    # env block (index 2) rather than the byte-stable head, because it can change
    # mid-session (a /model switch, a failover fallback) and must not invalidate
    # the cached conversation prefix.
    blocks = build_system_blocks(TOOLS, SKILLS, ENV, DATE, model_label="anthropic/claude-opus-4-8")
    instructions, inventory, env_block, _skills = blocks
    assert "Model: anthropic/claude-opus-4-8" in env_block
    # Not in the stable head/inventory — those must stay model-agnostic.
    assert "claude-opus-4-8" not in instructions
    assert "claude-opus-4-8" not in inventory


def test_model_label_absent_by_default_and_when_blank() -> None:
    # Sessions/hosts that pass no label (or a blank one) must not grow a dangling
    # "Model:" line — the feature is additive.
    for label in ("", "   "):
        blocks = build_system_blocks(TOOLS, SKILLS, ENV, DATE, model_label=label)
        assert "Model:" not in blocks[2]
    assert "Model:" not in build_system_blocks(TOOLS, SKILLS, ENV, DATE)[2]


def test_model_label_does_not_perturb_the_stable_prefix() -> None:
    # Two different model labels must leave blocks 0 and 1 byte-identical, so a
    # switch never busts the prompt-cache prefix.
    a = build_system_blocks(TOOLS, SKILLS, ENV, DATE, model_label="anthropic/x")
    b = build_system_blocks(TOOLS, SKILLS, ENV, DATE, model_label="zai/y")
    assert a[:2] == b[:2]
    # Arity is still fixed with the label present.
    assert len(a) == 4


def test_no_skills_keeps_fixed_arity_with_placeholder() -> None:
    # The block list is fixed-arity: an empty selection emits the constant
    # placeholder, never drops the block (breakpoint derivation counts
    # blocks).
    blocks = build_system_blocks(TOOLS, "", ENV, DATE, interactive=True, channel=CHANNEL_ASK)
    assert len(blocks) == 4
    assert "- bash" in blocks[1]
    assert blocks[2].startswith(f"Today is {DATE}.")
    assert blocks[3] == f"<skills/>\n\n{ATTACHED_INTERACTIVITY_QUEUED}"


def test_block_zero_and_one_are_byte_stable_across_turns() -> None:
    """Different per-turn inputs must not perturb the stable prefix — that is
    the whole point of the split (prompt-cache stability, >=90% cache rate)."""
    b0, b1 = build_system_blocks(TOOLS, SKILLS, ENV, DATE)[:2]
    b0_again, b1_again = build_system_blocks(TOOLS, "different skills", "other env", "2027-01-01")[
        :2
    ]
    assert b0 == b0_again
    assert b1 == b1_again


def test_skills_only_ever_appear_in_their_own_block() -> None:
    blocks = build_system_blocks(TOOLS, SKILLS, ENV, DATE)
    for index, block in enumerate(blocks):
        if index == 3:
            continue  # the skills block itself (last, volatile)
        assert "demo: A demo skill." not in block


def test_env_and_date_never_in_the_stable_head() -> None:
    # The stable head (instructions, inventory) must stay byte-stable; env
    # and date ride in their own block (index 2), skills last.
    blocks = build_system_blocks(TOOLS, SKILLS, ENV, DATE)
    for block in blocks[:2]:
        assert DATE not in block
        assert "Darwin" not in block


def test_inventory_block_matches_default_tool_order(monkeypatch: pytest.MonkeyPatch) -> None:
    # RT-33: block-1 ordering follows DEFAULT_TOOL_NAMES, which keeps the
    # inventory byte-stable against provider tool-array ordering.
    from local_operator.tools import video_tool
    from local_operator.tools.registry import DEFAULT_TOOL_NAMES, create_tools

    # The video pair is createIf-gated on a provider credential the way every
    # other tool here is gated on a stub-able door — and a bare CI host holds
    # none, so without this stub the pair is missing from a context that is
    # otherwise fully capable and the ORDER assertion below reds (round-2
    # review V8). Presence-only, same rule as the gates charted above.
    monkeypatch.setattr(video_tool, "video_provider_reachable", lambda *a, **k: True)
    # The audio pair's gates read the machine's audio credentials the same way,
    # and they are TWO predicates (sound effects have no OpenAI path), so both
    # are stubbed — presence-only, exactly as above.
    from local_operator.tools import audio_tool

    monkeypatch.setattr(audio_tool.audio_availability, "voiceover_reachable", lambda *a, **k: True)
    # ``guard`` (Radient Guard, slice L2b) is createIf-gated on the machine's
    # cached Team membership plus an org-raised consent store, which a bare CI
    # host does not hold: presence-only, as above (review R1-1).
    from local_operator.tools import guard_tool

    monkeypatch.setattr(guard_tool, "_gate", lambda: (True, False))
    monkeypatch.setattr(
        audio_tool.audio_availability, "sound_effect_reachable", lambda *a, **k: True
    )
    # `artifact_data` is createIf-gated on a stored anthropic OAuth grant, which
    # a bare CI host does not hold — presence-only stub, same rule as above.
    from local_operator.tools import artifact_data_tool

    monkeypatch.setattr(artifact_data_tool, "anthropic_grant_stored", lambda *a, **k: True)
    # The music trio is gated on a persisted Radient login a bare CI host does
    # not hold (plus the jobs/journal doors below) — presence-only stub.
    from local_operator.tools import music_tool

    monkeypatch.setattr(music_tool, "radient_available", lambda *a, **k: True)
    # `computer` is createIf-gated on a live companion host.json discovery
    # record a bare CI host does not hold — presence-only stub.
    from local_operator.computer_use import state as computer_use_state

    monkeypatch.setattr(computer_use_state, "advertisable", lambda *a, **k: True)
    # `places` is createIf-gated on Radient sign-in (like `music`) and the
    # session's broker door below — presence-only stub, never invoked here.
    from local_operator.places import tool as places_tool

    monkeypatch.setattr(places_tool, "places_radient_available", lambda *a, **k: True)

    tools = create_tools(
        ToolContext(
            cwd=".",
            wake_scheduler=_FakeSchedulerForBlocks(),
            monitor_scheduler=_FakeMonitorSchedulerForBlocks(),
            subagent_launcher=lambda label, prompt, *, agent="task", **kwargs: "job-x",
            jobs=_FakeJobsForBlocks(),
            subagent_comms=_FakeCommsForBlocks(),
            # `ask` is createIf-gated on the HOOK that answers it, and on that
            # alone (#868) — so `ask_user` below is what keeps the tool in this
            # fully-capable inventory. `has_ui` is set only to describe a host
            # that drives a frontend state store; it no longer gates any tool.
            has_ui=True,
            ask_user=_fake_ask_for_blocks,
            # `agent` is createIf-gated on a registry to persist roles into;
            # only its PRESENCE is read here, since this test is about the
            # ORDER of a fully-capable inventory.
            agent_registry=object(),
            team_registry=object(),
            # ``patience`` is createIf-gated on the proactive CLASS (design
            # §8.2.5) beside the scheduler, and only its PRESENCE is read here
            # — this test is about the ORDER of a fully-capable inventory.
            action_class="proactive",
            # ``ask_withdraw`` (design §12) is createIf-gated on the session's
            # queue door, bound in production exactly while the queued engine
            # is live — presence-only here, like the registries above.
            withdraw_ask=lambda *args, **kwargs: {"ok": True},
            # Presence-only, same rule as the two above: `project`/
            # `project_delete` are createIf-gated on a store being attached.
            project_registry=object(),
            # `code_requests` is createIf-gated on the session's own DIRECTORY
            # (its derived index lives beside the transcript) — context DATA,
            # presence-only here like the registries above, and never read
            # because the tool is not called by an ordering test.
            session_dir="/stub-session",
            # ``no_reply`` (docs/design/quiet-turns.md §4) is createIf-gated on
            # the quiet-end door a real session binds per turn — presence-only
            # here, same rule as the gates above, so the assertion below sees
            # the fully-capable inventory DEFAULT_TOOL_NAMES describes.
            quiet_end=_quiet_door_for_blocks,
            # H5d's ``bridge`` is createIf-gated on the signed-in session's
            # bridge runtime — presence-only here, same rule as the gates
            # above, so the inventory below includes it and the assertion
            # compares like-for-like against DEFAULT_TOOL_NAMES.
            bridge_runtime=object(),
            # ``skill`` (a deferred default since the profile-proposals change)
            # is createIf-gated on the profile root every real session carries;
            # presence-only here, same rule as the gates above.
            memory_config_dir="/stub-profile-root",
            # ``notify`` (docs/design/notifications-inbox.md §3.2) is
            # createIf-gated on the inbox door a top-level session binds —
            # presence-only here, same rule as the gates above.
            notify_inbox=_notify_door_for_blocks,
            # The music trio also needs the session's ``music_job_v1`` journal
            # door — presence-only, never called by an ordering test.
            journal_music_job=_music_journal_for_blocks,
            journal_music_reference=_music_journal_for_blocks,
            # ``integrations`` is createIf-gated on ``ask_user`` (above), the
            # session's consent seam, and a Team Integrations client door (or a
            # persisted bridge login a bare CI host does not hold) — both
            # presence-only here (the factory field is typed Callable, hence the
            # lambda), never called by an ordering test.
            integration_consent=object(),
            integrations_client_factory=lambda: object(),
            # Presence-only: `plugins` is listed when the owner host binds its
            # setup authority; rendering the inventory never asks it to act.
            plugin_setup_authority=_plugin_authority_for_blocks,
            # `places` also checks for a session broker/provider when `session_id`
            # is set — presence-only provider door, never called by this order test.
            places_broker_provider=lambda: object(),
        )
    )
    blocks = build_system_blocks(tools, "", ENV, DATE)
    lines = [line for line in blocks[1].splitlines() if line.startswith("- ")]
    expected = list(DEFAULT_TOOL_NAMES)  # schedulers attached -> wake + monitor included
    assert [line.split(":")[0][2:] for line in lines] == expected


def test_inventory_names_monitor_only_when_a_scheduler_is_attached() -> None:
    """The inventory names `monitor` when a monitor scheduler is present and
    NOT when it is absent — the createIf gate, observed from the prompt.

    `wake` has carried the same contract; this is its monitor twin, and it is
    asserted both ways because a gate that never excludes is not a gate.
    """
    from local_operator.tools.registry import create_tools

    def inventory(context: ToolContext) -> str:
        tools = create_tools(context)
        blocks = build_system_blocks(tools, "", ENV, DATE)
        return "\n".join(line for line in blocks[1].splitlines() if line.startswith("- "))

    base: dict[str, Any] = {
        "cwd": ".",
        "subagent_launcher": lambda label, prompt, *, agent="task", **kwargs: "job-x",
        "jobs": _FakeJobsForBlocks(),
        "subagent_comms": _FakeCommsForBlocks(),
    }
    without = inventory(ToolContext(**base))
    with_scheduler = inventory(
        ToolContext(**base, monitor_scheduler=_FakeMonitorSchedulerForBlocks())
    )
    assert not any(line.startswith("- monitor") for line in without.splitlines())
    assert any(line.startswith("- monitor") for line in with_scheduler.splitlines())


def test_system_md_teaches_wake_vs_monitor_and_the_no_action_norm() -> None:
    """The harness-owned sentences: the wake-vs-monitor split and R14.

    Unconditional prose, like the wake sentence beside it — no template flag
    pair, because a missing tool just costs a line (design §13.1).
    """
    text = render_template("system.md", {})
    flat = " ".join(text.split())
    assert "`monitor` watches a read-only call for changes" in flat
    assert "reports only deltas" in flat
    assert "needing no reply or action: call `no_reply` and write nothing" in flat


def test_system_md_cues_on_demand_tool_references() -> None:
    """The ``tool://`` cue (audit C3): the reference exists, when to reach for
    it (op-based tools whose ops take different fields — the systemic
    op-ambiguity finding), and where the listing is. Every scheme's how/when
    cue lives in this section; the read description carries only the bare
    scheme list."""
    flat = " ".join(render_template("system.md", {}).split())
    assert "accepted inputs are unclear" in flat
    assert "`tool://<name>`" in flat
    assert "`read tool://` lists tools" in flat


def test_system_md_scopes_the_peer_gate_to_spawning_and_names_restart_cutoffs() -> None:
    """C1: listing or inspecting peer sessions needs no permission — only
    spawning does; the old sentence gated all three under "when the user
    asked". C4: restart/update must stay in the enumerated incident cause
    list — the earlier "a restart or update that cut a turn off" wording was
    compressed away, but the list stays cause-agnostic: a held-delivery card
    does not end a turn."""
    flat = " ".join(render_template("system.md", {}).split())
    assert "list or inspect sessions any time, and to spawn one only when the user asked" in flat
    assert "cause (limits/auth/provider/network/context/restart/update) and the recovery" in flat
    # The tool-first steer: `sessions` owns list/inspect/resume/stop/peek and
    # is the default route; the messaging negative stays, and `lop exec` is the
    # CLI fallback for a human's terminal — NOT a blanket ban, which would
    # contradict the delegating-session allowance docs/EXEC.md still ships.
    assert "Default to the tools" in flat
    assert "never shell out to `lop send`, cmux, or another multiplexer" in flat
    assert "`lop exec` is the fallback for a human's terminal" in flat
    assert "not a way around `sessions`" in flat
    assert "Never shell out to `lop send`, `lop exec`" not in flat


def test_inventory_does_not_repeat_descriptions_the_tools_array_carries() -> None:
    """The inventory is an ANCHOR ("these tools exist"), not a second copy of
    the tool descriptions.

    Regression guard for the reduction: ``tool.description`` is serialized
    verbatim into the provider tools array for every tool, so emitting it here
    too shipped the same bytes twice on every request — measured at 9,995
    characters (~3,600 billed tokens) across the 24-tool default surface. A
    future change that "helpfully" restores the descriptions must fail here.
    """
    descriptive = [
        _tool("bash", "Run a shell command."),
        _tool("read", "Read a file."),
        _tool("browser", "Drive the user's real browser."),
    ]
    inventory = build_system_blocks(descriptive, SKILLS, ENV, DATE)[1]
    for tool in descriptive:
        assert f"- {tool.name}" in inventory
        assert tool.description not in inventory
    # The header stays: it is what makes the bare list legible as an inventory.
    assert inventory.startswith("## Available tools")


def test_a_tool_without_a_description_still_appears_in_the_inventory() -> None:
    """MCP allows an optional description; a callable tool must not vanish.

    Skipping these made sense while a line was `- name: description` (the line
    would have trailed a bare colon). Now that the line is just the name, the
    filter would hide a real tool from the only list that says what exists.
    """
    tools = [_tool("bash", "Run a shell command."), _tool("mcp__notion_search", "")]
    inventory = build_system_blocks(tools, SKILLS, ENV, DATE)[1]
    assert "- mcp__notion_search" in inventory
    # Hidden is still the thing that removes a tool from the list.
    hidden = [*tools, _tool("secret", "", hidden=True)]
    assert "secret" not in build_system_blocks(hidden, SKILLS, ENV, DATE)[1]


def test_inventory_explains_a_missing_browser_instead_of_leaving_a_hole(monkeypatch) -> None:
    """The browser builder is createIf-gated on a reachable cmux, so on a host
    without one the model can only see an ABSENCE — and an absence reads as
    "arrange your own". A real session answered a screenshot request by writing
    a playwright script and downloading a Chromium that could not carry the
    user's logins. The inventory says the capability is missing and why.

    Both probes are forced OFF here (the autouse fixture forces cmux ON for the
    ordering test): this case is specifically the HOST having no backend, which
    is what makes the "no cmux CLI is reachable" diagnosis true. A host that
    HAS a backend gets a different note — see the role-restricted test below.
    """
    monkeypatch.setattr(builtin, "cmux_browser_available", lambda: False)
    monkeypatch.setattr(builtin, "bridge_browser_advertisable", lambda: False)
    blocks = build_system_blocks(TOOLS, SKILLS, ENV, DATE)

    inventory = blocks[1]
    assert "NO browser tool" in inventory
    assert "playwright" in inventory
    assert "never install or script a browser engine" in inventory.lower()
    # The note is a capability statement, not a fake inventory entry: the
    # ordering test reads every "- " line as a tool name.
    assert not any(line.startswith("- ") and "browser" in line for line in inventory.splitlines())


def test_headless_node_gets_the_node_managed_browser_note(monkeypatch) -> None:
    """On a headless mesh node the absence note names the ONE sanctioned path
    (`lop browser setup --node`, operator-authorised), the new-session rule, and
    keeps the "never" for every other engine — and drops the user-machine
    diagnosis, which talks about hosts a node does not have."""
    import local_operator.prompts_api as prompts_api_module

    monkeypatch.setattr(builtin, "cmux_browser_available", lambda: False)
    monkeypatch.setattr(builtin, "bridge_browser_advertisable", lambda: False)
    monkeypatch.setattr(prompts_api_module, "_host_is_headless_node", lambda: True)
    inventory = build_system_blocks(TOOLS, SKILLS, ENV, DATE)[1]
    assert "NO browser tool. This is a headless node" in inventory
    assert "`lop browser setup --node`" in inventory
    assert "operator's authorisation" in inventory
    assert "start a new one after" in inventory
    assert "Never install or script any other browser engine" in inventory
    assert "playwright" in inventory
    assert "no browser host is connected on this host" not in inventory
    # Round 1 (U1, U2, U3): the note says how a site is approved there (#3938),
    # how long setup runs, and what counts as the operator's authorisation.
    assert "on their own device and sign" in inventory
    assert "900" in inventory and "background" in inventory
    assert "naming this node" in inventory
    # Round 2 (U14): the operator's standing instruction for visual testing
    # counts too, quoted with its date; (U18) no "signed decision" jargon.
    assert "standing operator instruction" in inventory
    assert "visual or end-to-end testing" in inventory
    assert "signed decision" not in inventory
    # The note still strips cleanly as a note (prompt-section split).
    assert split_inventory_sections(inventory)["notes"].startswith("This session has NO browser")


def test_user_machine_note_no_longer_claims_only_cmux_can_host() -> None:
    """The old note said "browser automation here runs through the cmux
    terminal" — false since the desktop app and the extension host browsers."""
    import local_operator.prompts_api as prompts_api_module

    note = prompts_api_module._NO_BROWSER_NOTE  # noqa: SLF001
    assert "runs through the cmux terminal" not in note
    assert "the desktop app's tab, a paired extension or a cmux panel" in note
    assert "never install or script a browser engine" in note


def test_host_is_headless_node_never_raises(monkeypatch) -> None:
    """A probe that raises answers "not a node": the stricter user-machine note."""
    from local_operator.browser_bridge import node_host

    def boom() -> bool:
        raise RuntimeError("probe failed")

    monkeypatch.setattr(node_host, "is_headless_node", boom)
    _REAL_HOST_IS_NODE.cache_clear()
    try:
        assert _REAL_HOST_IS_NODE() is False
    finally:
        _REAL_HOST_IS_NODE.cache_clear()


def test_inventory_note_is_absent_when_a_browser_tool_exists() -> None:
    """Never tell the model a browser is unavailable while one would answer."""
    tools = [*TOOLS, _tool("browser", "Drive the user's real browser.")]

    inventory = build_system_blocks(tools, SKILLS, ENV, DATE)[1]
    assert "NO browser tool" not in inventory
    assert "playwright" not in inventory


def test_build_system_blocks_wires_the_browser_flags_it_renders_with(monkeypatch) -> None:
    """Pins the WIRING, not the template's branching.

    The template test above hand-writes the flags, so it cannot see a caller
    that passes the wrong ones. Three mutations at the render call were tried
    against the template-only test and ALL of them stayed green: hardcoding
    ``has_browser=True`` (usage prose ships to a browserless host), inverting
    the flags (the two sections swap), and passing ``{}`` (BOTH sections
    vanish silently — `{{#if}}` on a missing key drops its body with no
    marker, and several call sites in this tree already render with ``{}``).

    This test kills all three, because it goes through the real entry point
    with a real tool list and asserts on what actually ships.
    """
    usage = "Browser work goes through the `browser` tool"
    setup = "no browser host is connected"

    # Browser present: usage prose, no playbook, no inventory note.
    with_browser = build_system_blocks(
        [*TOOLS, _tool("browser", "Drive the user's real browser.")], SKILLS, ENV, DATE
    )
    assert usage in with_browser[0]
    assert setup not in with_browser[0]
    assert "browser tool" not in with_browser[1].split("## Available tools")[1].split("\n\n")[0]

    # Host genuinely has no backend: an interactive session (with ``ask``) gets
    # the setup playbook and no usage prose, while the inventory note still
    # ships. A headless session without ``ask`` omits the interactive
    # ``guide://browser`` setup block from block 0 so autonomous workers do not
    # waste turns trying to run interactive browser setup with no user.
    monkeypatch.setattr(builtin, "cmux_browser_available", lambda: False)
    monkeypatch.setattr(builtin, "bridge_browser_advertisable", lambda: False)
    interactive_without = build_system_blocks(
        [*TOOLS, _tool("ask", "Ask the user.")], SKILLS, ENV, DATE
    )
    assert usage not in interactive_without[0]
    assert setup in interactive_without[0]
    assert "NO browser tool" in interactive_without[1]

    headless_without = build_system_blocks(TOOLS, SKILLS, ENV, DATE)
    assert usage not in headless_without[0]
    assert setup not in headless_without[0]
    assert "follow `guide://browser` with the user" not in headless_without[0]
    assert "NO browser tool" in headless_without[1]

    # A missing flag must never be how a section disappears: whichever way an
    # interactive host is configured, exactly one of the two sections is present.
    for blocks in (with_browser, interactive_without):
        assert (usage in blocks[0]) != (setup in blocks[0])


def test_rendering_system_md_without_flags_still_ships_a_browser_section() -> None:
    """`{{#if}}` has no else, so the pair of flags is easy to half-supply — and
    a missing key drops its body with no marker in the output.

    `render_template("system.md", {})` therefore used to produce a prompt with
    NEITHER browser section, ~1.5k chars lighter than anything a session
    ships. Product code always passes both, but a dozen probe and test call
    sites render with `{}` and would silently measure a prompt that does not
    exist. Deriving the missing member makes the half-satisfied state
    unreachable rather than merely unused.
    """
    usage = "Browser work goes through the `browser` tool"
    setup = "no browser host is connected"

    bare = render_template("system.md", {})
    assert (usage in bare) != (setup in bare), "neither section shipped"
    # Derivation must not override an explicit caller.
    explicit = render_template("system.md", {"has_browser": True, "no_browser": False})
    assert usage in explicit and setup not in explicit


def test_system_md_never_ships_both_browser_sections_for_any_flag_input() -> None:
    """The two sections are mutually exclusive claims; NO input may ship both.

    Regression guard for a defect a defaulting fix introduced: merging
    `{"has_browser": False, "no_browser": True}` under the caller's dict fixed
    the empty case but made a caller who supplied only `has_browser=True`
    inherit `no_browser=True`, so the prompt asserted "Browser work goes
    through the `browser` tool" AND "no browser host is connected...
    set it up with the user" — 686 characters contradicting the paragraph
    above them.

    It defeated an existing test WITHOUT touching it: the caller at
    `test_system_md_requires_owned_browser_cleanup_before_final_response`
    renders exactly `{"has_browser": True}`, passed before on a coherent
    prompt, and passed after on an incoherent one. So this asserts the
    invariant over every combination, including the half-supplied ones a
    single-case test cannot see.
    """
    usage = "Browser work goes through the `browser` tool"
    setup = "no browser host is connected"

    # Every representable input: absent, half-supplied either way, and both.
    values: list[dict[str, Any]] = [{}]
    for key in ("has_browser", "no_browser"):
        values += [{key: True}, {key: False}]
    for a in (True, False):
        for b in (True, False):
            if not (a and b):  # (True, True) is refused; asserted below
                values.append({"has_browser": a, "no_browser": b})

    for data in values:
        text = render_template("system.md", data)
        assert not (usage in text and setup in text), f"both sections shipped for {data}"

    # Half-supplying tool presence must not flip the host claim: this is the
    # exact case the defaulting fix regressed.
    only_has = render_template("system.md", {"has_browser": True})
    assert usage in only_has and setup not in only_has

    # And the one pair with no meaning is refused rather than rendered — a
    # session cannot hold the browser tool on a host with no backend.
    with pytest.raises(ValueError, match="cannot both be true"):
        render_template("system.md", {"has_browser": True, "no_browser": True})


def test_a_restricted_role_is_not_told_the_host_lacks_a_browser(monkeypatch) -> None:
    """`reviewer`, `scout`, `manager` and `architect` seeds omit `browser`.

    Their tool list therefore has no browser on a host that has one. Telling
    such a child "no browser host is connected... do that setup with
    the user" is factually wrong and actionably wrong — it invites a read-only
    subagent to walk the operator through an install it cannot use. It is also
    the exact inversion of the principle stated for the no-browser note:
    claiming a capability is absent while one would answer is worse than
    saying nothing.

    The no-install rule still has to reach it (the playwright dead end is just
    as available to a restricted child), so what changes is the diagnosis, not
    the prohibition.
    """
    monkeypatch.setattr(builtin, "cmux_browser_available", lambda: True)
    monkeypatch.setattr(builtin, "bridge_browser_advertisable", lambda: False)

    instructions, inventory = build_system_blocks(TOOLS, SKILLS, ENV, DATE)[:2]

    # The false claims must be absent.
    assert "no browser host is connected" not in instructions
    assert "NO browser tool" not in inventory
    assert "no cmux CLI is reachable" not in inventory
    # The prohibition must still be present, with the true diagnosis.
    assert "was not given the browser tool" in inventory
    assert "A browser IS available on this host" in inventory
    assert "never install or script a browser engine" in inventory.lower()
    # And it must not advertise a tool it does not have.
    assert not any(line.startswith("- browser") for line in inventory.splitlines())


def test_a_restricted_role_is_told_the_HOST_has_a_browser_on_the_app_only_host(
    monkeypatch,
) -> None:
    """The same diagnosis for the third host, and the case the predicate missed.

    `createIf` has three host terms; `_host_browser_backend_available` had two,
    so on a host where the app answers and nothing else does the gate put the
    tool in every ordinary session's list while a restricted child got the
    note saying no browser host is connected — a claim the note's own sibling
    rule names as worse than saying nothing, and one the rewritten no_browser
    copy would then invite the child to "set up".
    """
    monkeypatch.setattr(builtin, "cmux_browser_available", lambda: False)
    monkeypatch.setattr(builtin, "bridge_browser_advertisable", lambda: False)
    monkeypatch.setattr(builtin, "ui_browser_advertisable", lambda: True)

    instructions, inventory = build_system_blocks(TOOLS, SKILLS, ENV, DATE)[:2]

    assert "no browser host is connected" not in instructions
    assert "NO browser tool" not in inventory
    assert "was not given the browser tool" in inventory
    assert "A browser IS available on this host" in inventory
    # The app-only host is a host the predicate must have SEEN, not merely one
    # whose absence happened to be harmless: with the term removed the same
    # render falls back to the setup playbook.
    assert not any(line.startswith("- browser") for line in inventory.splitlines())


def test_inventory_note_follows_membership_not_visibility() -> None:
    """A hidden tool is still callable; claiming it does not exist is worse
    than saying nothing."""
    tools = [*TOOLS, _tool("browser", "Drive the user's real browser.", hidden=True)]

    assert "NO browser tool" not in build_system_blocks(tools, SKILLS, ENV, DATE)[1]


def test_env_block_handles_empty_env_details() -> None:
    blocks = build_system_blocks(TOOLS, "", "", DATE)
    assert blocks[2] == f"Today is {DATE}."


# ---------------------------------------------------------------------------
# user custom instructions
# ---------------------------------------------------------------------------


def test_user_instructions_ride_the_stable_head_block() -> None:
    """Custom instructions are as stable as the persona, so they belong in
    block 0 — not the volatile tail, where a long file would be re-sent
    ahead of every skills/goal change."""
    blocks = build_system_blocks(
        TOOLS, SKILLS, ENV, DATE, user_instructions="- Use conventional commits."
    )

    assert len(blocks) == 4
    assert "- Use conventional commits." in blocks[0]
    assert "<user_instructions>" in blocks[0]
    for block in blocks[1:]:
        assert "conventional commits" not in block


def test_user_instructions_are_delimited_from_the_packaged_persona() -> None:
    # The model must be able to tell operator preference apart from the
    # packaged rules; without the tag a long file reads as a continuation.
    blocks = build_system_blocks(TOOLS, "", ENV, DATE, user_instructions="- Prefer tabs.")

    head = blocks[0]
    assert "## User's custom instructions" in head
    assert head.index("You are Local Operator") < head.index("<user_instructions>")
    assert "</user_instructions>" in head


def test_absent_user_instructions_leave_the_head_byte_identical() -> None:
    # Nobody who has not set the file may pay for the feature.
    baseline = build_system_blocks(TOOLS, SKILLS, ENV, DATE)[0]

    assert build_system_blocks(TOOLS, SKILLS, ENV, DATE, user_instructions="")[0] == baseline
    assert build_system_blocks(TOOLS, SKILLS, ENV, DATE, user_instructions="   \n ")[0] == baseline


def test_user_instructions_keep_the_head_stable_across_turns() -> None:
    instructions = "- Always ask before force-pushing."
    first = build_system_blocks(TOOLS, SKILLS, ENV, DATE, user_instructions=instructions)[0]
    second = build_system_blocks(
        TOOLS, "other skills", "other env", "2027-01-01", user_instructions=instructions
    )[0]

    assert first == second


# ---------------------------------------------------------------------------
# the language line (SYS1)
# ---------------------------------------------------------------------------

_LANGUAGE_LINE = (
    "The user's preferred language is French (fr). Reply in that language by "
    "default; if the conversation context clearly establishes another language, "
    "follow that instead."
)


def test_language_line_rides_the_stable_head_block() -> None:
    """The model is told the user's language in the cache-anchored head.

    Model-facing English, parameterised by the one backend language setting —
    it belongs with the persona, not the tail, where it would be re-sent ahead
    of every volatile change and could drift mid-session.
    """
    blocks = build_system_blocks(TOOLS, SKILLS, ENV, DATE, language_line=_LANGUAGE_LINE)

    assert len(blocks) == 4
    assert _LANGUAGE_LINE in blocks[0]
    for block in blocks[1:]:
        assert "preferred language" not in block


def test_absent_language_line_leaves_the_head_byte_identical() -> None:
    # A caller that renders no session-shaped prompt (the context-budget
    # benchmark) pays nothing for the feature.
    baseline = build_system_blocks(TOOLS, SKILLS, ENV, DATE)[0]

    assert build_system_blocks(TOOLS, SKILLS, ENV, DATE, language_line="")[0] == baseline
    assert build_system_blocks(TOOLS, SKILLS, ENV, DATE, language_line="   \n ")[0] == baseline


def test_language_line_is_the_only_delta_in_the_head() -> None:
    # "No other prompt content changes": removing the line and its separator
    # from the composed head reproduces the head built without one, exactly.
    without = build_system_blocks(TOOLS, SKILLS, ENV, DATE)[0]
    with_line = build_system_blocks(TOOLS, SKILLS, ENV, DATE, language_line=_LANGUAGE_LINE)[0]

    assert with_line.replace("\n\n" + _LANGUAGE_LINE, "") == without


def test_language_line_precedes_custom_instructions() -> None:
    # A hand-written "always answer in X" preference must be able to override
    # the default; later text wins, and the custom-instructions section is the
    # LAST thing in the head.
    head = build_system_blocks(
        TOOLS,
        SKILLS,
        ENV,
        DATE,
        language_line=_LANGUAGE_LINE,
        user_instructions="- Always answer in German.",
    )[0]

    assert head.index(_LANGUAGE_LINE) < head.index("<user_instructions>")


def test_language_line_keeps_the_head_stable_across_turns() -> None:
    line = build_system_blocks(TOOLS, SKILLS, ENV, DATE, language_line=_LANGUAGE_LINE)[0]
    again = build_system_blocks(
        TOOLS, "other skills", "other env", "2027-01-01", language_line=_LANGUAGE_LINE
    )[0]

    assert line == again


def test_credentials_ride_the_volatile_tail_as_names_only() -> None:
    """A newly stored key must invalidate only the tail, and the value must
    never appear in any block."""
    blocks = build_system_blocks(
        TOOLS, SKILLS, ENV, DATE, credentials=["GITHUB_TOKEN", "DEPLOY_KEY"]
    )
    assert len(blocks) == 4
    tail = blocks[3]
    assert "<session-credentials>" in tail
    assert "`GITHUB_TOKEN`" in tail
    assert "`DEPLOY_KEY`" in tail
    # The discoverability sentence: the live failure was a model that never
    # connected "I just added the API key" with this block, because nothing
    # told it the names below are where to look.
    assert "added a key or credential" in tail
    assert "list_variables" in tail
    for block in blocks[:3]:
        assert "GITHUB_TOKEN" not in block
    # Idle sessions pay nothing: no names means no block.
    idle = build_system_blocks(TOOLS, SKILLS, ENV, DATE)
    assert "<session-credentials>" not in idle[3]


def test_agent_brief_rides_the_volatile_tail() -> None:
    """A /agent attach must not invalidate the cached persona prefix, and it
    must land AFTER the team brief — the later, more specific instruction."""
    blocks = build_system_blocks(
        TOOLS,
        SKILLS,
        ENV,
        DATE,
        team_brief="[team: release]\nYou coordinate.",
        agent_brief="[role: reviewer]\nYou review.",
    )
    assert "<agent>" in blocks[3]
    assert "[role: reviewer]" in blocks[3]
    assert blocks[3].index("<team>") < blocks[3].index("<agent>")
    for block in blocks[:3]:
        assert "role: reviewer" not in block
    idle = build_system_blocks(TOOLS, SKILLS, ENV, DATE)
    assert "<agent>" not in idle[3]


def test_team_brief_rides_the_volatile_tail() -> None:
    """A /team attach must not invalidate the cached persona prefix."""
    blocks = build_system_blocks(
        TOOLS, SKILLS, ENV, DATE, team_brief="[team: release]\nYou coordinate."
    )
    assert "<team>" in blocks[3]
    assert "[team: release]" in blocks[3]
    for block in blocks[:3]:
        assert "team: release" not in block
    idle = build_system_blocks(TOOLS, SKILLS, ENV, DATE)
    assert "<team>" not in idle[3]
    # Same names keep the head byte-stable.
    again = build_system_blocks(
        TOOLS, "other skills", "other env", "2027-01-01", credentials=["GITHUB_TOKEN", "DEPLOY_KEY"]
    )
    assert blocks[0] == again[0]
    assert blocks[1] == again[1]


#: The two `<interactivity>` bodies, VERBATIM. Asserting the WHOLE text rather
#: than a substring is deliberate: these blocks are constants that ride the
#: persisted system-prompt tail, and a future edit that reintroduces a claim
#: about who is looking has to change one of these literals and say why
#: (design: docs/design/attached-interface-signal.md §3.2, "Exact bytes").
ATTACHED_INTERACTIVITY = """<interactivity>
An interface is attached to this session, so a question you ask WILL be
presented to the operator: `ask` puts it on that surface and waits for the
answer, parked for hours if necessary.

- Ask when the answer is genuinely the operator's to give, and not otherwise.
- The question is presented even if nobody is looking at this exact moment. It
  waits; it is not lost. A slow answer is not a refusal, and it is not a reason
  to decide on the operator's behalf.
- Write for a reader who may answer minutes later: say what you need and what
  you will do with it.
</interactivity>"""

UNATTACHED_INTERACTIVITY = """<interactivity>
No interface is attached to this session right now, so a question you ask cannot
be presented to anyone until a surface attaches: it waits, unread, and the turn
may block for hours.

- Prefer to PROCEED with what you have, or finish the turn with a clear
  statement of what you would have asked, over calling `ask`.
  Except an authorization or decision only the operator can give: that is
  either an open `ask` or an open question stated in your closing — never an
  unstated hold.
- That statement is a decision you already took and the fact that would change
  it, not a question left hanging.
- Do not take an irreversible or destructive action to avoid asking; when the
  choice genuinely needs a person, stop and say so — that is cheaper than a
  wrong guess.
- The operator will read this conversation when they return, so write for
  someone catching up, not for someone watching live.
</interactivity>"""

#: The same two bodies when ``ask`` QUEUES (design ``docs/design/ask-nonblocking.md``
#: §2.1/§6; the prompt half of the flip's §9.3). Literals for the same reason as
#: the pair above, and one more of their own: the queued bodies say the OPPOSITE
#: of the blocking ones about the same call — the receipt is not the answer, and
#: the turn does not park — so an edit that quietly changed the mode's story has
#: to change one of these literals and say why.
ATTACHED_INTERACTIVITY_QUEUED = """<interactivity>
An interface is attached to this session, so a question you ask WILL be
presented to the operator: `ask` queues it and returns at once, and the answer
arrives later as a turn of its own.

- Ask when the answer is genuinely the operator's to give, and not otherwise.
- A receipt is not consent: until the answer arrives, do not run anything the
  ask was meant to authorise.
- Do not idle on it. Continue with work that does not depend on the answer; if
  nothing else remains, end the turn without repeating the visible ask.
- The question is presented even if nobody is looking at this exact moment. It
  waits; it is not lost. A slow answer is not a refusal, and it is not a reason
  to decide on the operator's behalf.
- Write for a reader who may answer minutes later: say what you need and what
  you will do with it.
</interactivity>"""

UNATTACHED_INTERACTIVITY_QUEUED = """<interactivity>
No interface is attached to this session right now, so a question you ask is
queued: it is kept durably, it is shown when a surface attaches, and it never
blocks this turn.

- Prefer to PROCEED with what you have, or finish the turn with a clear
  statement of what you would have asked, over calling `ask`.
  Except an authorization or decision only the operator can give: that is
  either an open `ask` or an open question stated in your closing — never an
  unstated hold.
- That statement is a decision you already took and the fact that would change
  it, not a question left hanging.
- Do not take an irreversible or destructive action to avoid asking; when the
  choice genuinely needs a person, `ask` — a queued ask is durable and waits for
  them — or stop and say so.
- A receipt is not consent: the answer arrives later, as a turn.
- The operator will read this conversation when they return, so write for
  someone catching up, not for someone watching live.
</interactivity>"""


def test_a_detached_session_is_not_told_the_operator_is_unavailable() -> None:
    """The negative block states what was MEASURED and nothing more.

    It is the model's foreknowledge that a question cannot be presented, which
    is why it is emitted before a question is asked rather than after a gate
    expires. What it must NOT do is claim a person's absence: the retired
    wording said a screen had nobody watching it, and that is the sentence the
    incident turned on — a focused, visible app whose machine-wide record could
    not NAME the conversation was reported as unattended — and the sentence
    models repeated into ``hub`` messages.
    """
    detached = build_system_blocks(
        [], "", "env", "2026-01-01", interactive=False, channel=CHANNEL_ASK
    )

    assert detached[-1].endswith(UNATTACHED_INTERACTIVITY_QUEUED)
    # Belt and braces on the two claims this block may never make again, in
    # either casing: a reader of this file should not have to diff literals to
    # find out that the text says nothing about a screen.
    lowered = detached[-1].lower()
    assert "nobody is watching a screen" not in lowered
    assert "nobody is at a screen" not in lowered
    assert "screen" not in lowered


def test_an_attached_session_is_told_a_question_will_be_presented() -> None:
    """Silence was read as the opposite of what it meant.

    An attached session used to emit no block at all, so a model with a mounted
    pane in front of it had only the negative text's vocabulary to reason from
    and reasoned its way to "probably nobody is attached". The positive body is
    a deliberate, permanent cost on every request of an attached session; it is
    the counterweight that makes "is an interface attached" answerable at all.
    """
    attached = build_system_blocks(
        [], "", "env", "2026-01-01", interactive=True, channel=CHANNEL_ASK
    )

    assert attached[-1].endswith(ATTACHED_INTERACTIVITY_QUEUED)
    # The positive text says the question WAITS; it never claims the operator is
    # looking at this moment, which is the fact the block cannot know.
    assert "screen" not in attached[-1].lower()


def test_the_queued_interactivity_bodies_replace_the_blocking_claim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same two measured facts, and the OPPOSITE claim about the same call.

    The blocking bodies tell a model its question parks the turn ("parked for
    hours" / "may block for hours"). With the queue on, neither is true, and a
    model told both would learn neither — so the mode selects a body, and the
    selection is pinned in both directions rather than only where it changes.
    """
    from local_operator.asks import policy

    monkeypatch.setattr(policy, "NONBLOCKING_ASK", True)
    attached = build_system_blocks(
        [], "", "env", "2026-01-01", interactive=True, channel=CHANNEL_ASK
    )
    detached = build_system_blocks(
        [], "", "env", "2026-01-01", interactive=False, channel=CHANNEL_ASK
    )
    assert attached[-1].endswith(ATTACHED_INTERACTIVITY_QUEUED)
    assert detached[-1].endswith(UNATTACHED_INTERACTIVITY_QUEUED)
    assert "parked for hours" not in attached[-1]
    assert "may block for hours" not in detached[-1]
    # The KILL-SWITCH arm still ships the old bytes, byte for byte: the switch
    # is real (an operator who needs the blocking path back reads text that
    # describes it), so the other arm must remain reachable and unchanged.
    monkeypatch.setattr(policy, "NONBLOCKING_ASK", False)
    inline = build_system_blocks([], "", "env", "2026-01-01", interactive=True, channel=CHANNEL_ASK)
    assert inline[-1].endswith(ATTACHED_INTERACTIVITY)
    # ...and the DETACHED body on the same arm, so neither blocking literal is
    # left unpinned once the queued pair becomes the default: the kill switch
    # has to restore BOTH, or an operator who takes it gets half the old voice.
    inline_detached = build_system_blocks(
        [], "", "env", "2026-01-01", interactive=False, channel=CHANNEL_ASK
    )
    assert inline_detached[-1].endswith(UNATTACHED_INTERACTIVITY)


def test_the_shipped_default_renders_the_queued_arm() -> None:
    """The DEFAULT IS THE QUEUE, asserted WITHOUT touching the flag.

    Deliberately monkeypatch-free: a test that set the flag explicitly would
    pass under either default, which is exactly what the flip must not be able
    to do. This is the cell that fails if anyone flips the constant back, and
    it fails by naming the fact rather than the render, so the reader knows
    which direction moved.
    """
    from local_operator.asks import policy

    assert policy.enabled() is True, (
        "the queued ask is the SHIPPED default (asks.policy.NONBLOCKING_ASK, "
        "flipped 2026-10-03): LOP_ASK_NONBLOCKING=0 is the kill switch, and "
        "tests/conftest.py scrubs it, so this module must read True here."
    )
    text = build_system_blocks([], "", "env", "2026-01-01", interactive=True, channel=CHANNEL_ASK)[
        -1
    ]
    assert text.endswith(ATTACHED_INTERACTIVITY_QUEUED)
    assert "parked for hours" not in text


def test_the_queue_does_not_move_the_hub_or_no_channel_bodies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A queued ask changes where a QUESTION goes, not where a hub message goes.

    The ``hub`` bodies describe a delegated child's channel to the session that
    spawned it, and the no-channel bodies name no tool at all; neither has an
    ask in it to re-describe. Pinned so a later edit to the ask mode cannot
    quietly rewrite the population every child session renders.
    """
    from local_operator.asks import policy

    monkeypatch.setattr(policy, "NONBLOCKING_ASK", True)
    child = build_system_blocks([], "", "env", "2026-01-01", interactive=True, channel=CHANNEL_HUB)
    nothing = build_system_blocks(
        [], "", "env", "2026-01-01", interactive=False, channel=CHANNEL_NONE
    )
    assert child[-1].endswith(CHILD_ATTACHED_INTERACTIVITY)
    assert nothing[-1].endswith(NO_CHANNEL_UNATTACHED_INTERACTIVITY)


def test_system_md_ships_the_ask_paragraph_for_the_process_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The paragraph a session reads must describe the mode that session is in.

    Both arms are asserted, and the arms are MUTUALLY EXCLUSIVE by content —
    "if the user answers nothing" is the blocking instruction to decide
    immediately, and the queued arm replaces it with "wait for the timeout notice,
    because the call did not answer". A prompt that carried both would be telling
    the model to do two different things in the same breath.
    """
    from local_operator.asks import policy

    monkeypatch.setattr(policy, "NONBLOCKING_ASK", False)
    inline = " ".join(render_template("system.md", {}).split())
    assert "If the user answers nothing, take your own recommendation" in inline
    assert "Treat every `ask` as QUEUED" not in inline

    monkeypatch.setattr(policy, "NONBLOCKING_ASK", True)
    queued = " ".join(render_template("system.md", {}).split())
    assert "Treat every `ask` as QUEUED" in queued
    assert "a receipt is never consent" in queued
    # The urgent case resolves WITH the expertise reachable without the operator
    # (design §9.2): an urgent ask whose deadline passed is not "carry on and
    # see", and this is the paragraph the model reads before it ever asks.
    assert "delegate the question to a `task` subagent" in queued
    assert "If the user answers nothing" not in queued
    # The restraint half is mode-independent and must survive both arms: the
    # brake is the thing the two modes may never disagree about.
    for text in (inline, queued):
        assert "Deciding is your job; `ask` is the exception" in text


def test_the_ask_flag_pair_refuses_both_members_and_stating_neither_true() -> None:
    """Both arms true is the one impossible state, and SO IS NEITHER TRUE.

    ``{{#if}}`` has no ``else``, so a half-supplied pair fails SILENTLY in both
    directions; this pair's failure mode is the worst of the three, because the
    two bodies contradict each other rather than merely omitting prose. The
    both-false case is its mirror image and was open until this change: it
    rendered NEITHER body, dropping the whole paragraph that tells the model
    what a call to ``ask`` does and when the answer arrives — a prompt with no
    ask instruction at all, and only a length delta to notice it by. The
    browser and console pairs keep both-false as a legitimate third state (a
    role whose allowlist omits the tool); this pair has no such state, so the
    refusal belongs to the ask pair alone.
    """
    with pytest.raises(ValueError, match="ask_queued and ask_inline"):
        render_template("system.md", {"ask_queued": True, "ask_inline": True})
    with pytest.raises(ValueError, match="cannot both be false"):
        render_template("system.md", {"ask_queued": False, "ask_inline": False})
    # The pair still derives from one member, and an omitted pair still comes
    # from the process mode: neither of those may start raising.
    inline = render_template("system.md", {"ask_inline": True})
    assert "If the user answers nothing" in inline
    assert "Treat every `ask` as QUEUED" not in inline


def test_interactivity_costs_the_same_whatever_the_attach_churn() -> None:
    """O(1) IN THE NUMBER OF ATTACH/DETACH EVENTS, measured not asserted.

    The defect this avoids is a row (or a message) per transition: a user who
    reattaches fifty times would pay fifty times, which is exactly the token
    accumulation the operator called out. Because the statement is recomputed
    per turn rather than appended, the block is byte-identical no matter how
    many transitions preceded it.
    """
    first = build_system_blocks([], "", "env", "2026-01-01", interactive=False, channel=CHANNEL_ASK)
    # Fifty transitions' worth of rebuilds, alternating, as a live session does.
    for index in range(100):
        build_system_blocks(
            [], "", "env", "2026-01-01", interactive=bool(index % 2), channel=CHANNEL_ASK
        )
    last = build_system_blocks([], "", "env", "2026-01-01", interactive=False, channel=CHANNEL_ASK)

    assert last == first
    assert len(last[-1]) == len(first[-1])

    # The ATTACHED body churns the same way, and it is the one that now rides
    # every request of an attached session: the probe re-reads per turn, so
    # focus changes and reattaches that leave Tier A unchanged must cost the
    # same bytes, and therefore write no ``session-state`` row.
    attached_first = build_system_blocks(
        [], "", "env", "2026-01-01", interactive=True, channel=CHANNEL_ASK
    )
    for _ in range(100):
        build_system_blocks([], "", "env", "2026-01-01", interactive=True, channel=CHANNEL_ASK)
    attached_last = build_system_blocks(
        [], "", "env", "2026-01-01", interactive=True, channel=CHANNEL_ASK
    )

    assert attached_last == attached_first
    assert attached_last[-1].endswith(ATTACHED_INTERACTIVITY_QUEUED)


#: The child's two bodies, VERBATIM, for the same reason as the pair above.
#: ``CHANNEL_HUB`` is what a delegated child states about itself: the interface
#: belongs to the session that delegated it, and the child's route to the operator
#: is ``hub``. Naming ``ask`` here was round 1's BLOCKER — no child has it.
CHILD_ATTACHED_INTERACTIVITY = """<interactivity>
An interface is attached to the session this run was delegated from, so a
question you cannot settle yourself belongs to the operator: `hub` to that
session carries it there, and it waits for them — parked if necessary.

- Raise it through `hub` when the answer is genuinely the operator's to give,
  and not otherwise.
- Your question reaches the operator even if nobody is looking at this exact
  moment. It waits; it is not lost. A slow answer is not a refusal, and it is
  not a reason to decide on the operator's behalf.
- Write for a reader who may answer minutes later: say what you need and what
  you will do with it.
</interactivity>"""

CHILD_UNATTACHED_INTERACTIVITY = """<interactivity>
No interface is attached to the session this run was delegated from right now,
so a question raised through `hub` cannot be presented to the operator until a
surface attaches: it waits, unread.

- Prefer to PROCEED with what you have, or finish the turn with a clear
  statement of what you would have asked, over stalling on a question.
  Except an authorization or decision only the operator can give: if you have
  not surfaced it, state it in your closing as an open question (what you need,
  what you did meanwhile) — never an unstated hold.
- That statement is a decision you already took and the fact that would change
  it, not a question left hanging.
- Do not take an irreversible or destructive action to avoid asking; when the
  choice genuinely needs a person, stop and say so — that is cheaper than a
  wrong guess.
- The operator will read this conversation when they return, so write for
  someone catching up, not for someone watching live.
</interactivity>"""
#: The no-channel bodies, VERBATIM: an interface the block can see and this
#: process cannot use. The measured fact is still stated (silence reads as
#: "probably nobody there"), and the consequence deliberately stops short of
#: "WILL be presented", which nothing here can do. The wording of the cause
#: matches the ``ask`` refusal's own diagnosis of a missing hook.
NO_CHANNEL_ATTACHED_INTERACTIVITY = """<interactivity>
An interface is attached to the session this run belongs to, but this run has no
way to put a question in front of the operator: no ask hook is wired into this
session, and it holds no channel to one that is.

- For a new question, say what you would have asked in your report — the question
  and the fact that would change your answer — and proceed on the best reading you have.
- Stating the question is not losing it: the operator reads this conversation
  when they return.
- Write for a reader who may answer minutes later: say what you need and what
  you will do with it.
</interactivity>"""

NO_CHANNEL_UNATTACHED_INTERACTIVITY = """<interactivity>
No interface is attached to the session this run belongs to right now, and this
run has no way to put a question in front of the operator.

- Prefer to PROCEED with what you have, or finish the turn with a clear
  statement of what you would have asked, over stalling on a question.
  Except an authorization or decision only the operator can give: if you have
  not surfaced it, state it in your closing as an open question (what you need,
  what you did meanwhile) — never an unstated hold.
- That statement is a decision you already took and the fact that would change
  it, not a question left hanging.
- Do not take an irreversible or destructive action to avoid asking; when the
  choice genuinely needs a person, stop and say so — that is cheaper than a
  wrong guess.
- The operator will read this conversation when they return, so write for
  someone catching up, not for someone watching live.
</interactivity>"""


def test_a_host_with_no_probe_is_told_nothing_about_attachment() -> None:
    """THE THIRD STATE: nobody measured, so the block says nothing at all.

    ``exec`` runs, scheduled runs and plain CLI sessions install no runtime probe,
    and the fail-open ``is_interactive()`` default (which the PARK decision needs)
    would have told every one of them that an interface is attached. A block is a
    claim about what was measured; with no measurement the honest block is no
    block, which is also the byte-shape those hosts had before the positive arm
    existed — so nothing they carry changes (round 1, MINOR 6 / QA Q3).
    """
    for tools in ([], [_tool("ask", "Ask the user.")], [_tool("hub", "Message the parent.")]):
        unmeasured = build_system_blocks(tools, "", "env", "2026-01-01")
        assert "<interactivity>" not in unmeasured[-1]
        # ...and the extreme case reads the same way: even WITH a live ask hook,
        # an unmeasured attachment is not asserted.
        assert (
            "<interactivity>"
            not in build_system_blocks(tools, "", "env", "2026-01-01", channel=CHANNEL_ASK)[-1]
        )


def test_a_delegated_child_is_told_the_route_it_actually_has() -> None:
    """A child renders the PARENT's attachment answer and its OWN channel.

    Two facts, and round 1 found both wrong on a real child: the positive body
    told it a question "you ask WILL be presented ... `ask` puts it on that
    surface" when its inventory holds no ``ask`` (``build_ask_tool`` refuses
    without a hook) and the surface belongs to the session that delegated it, and
    neither body named ``hub``, the one channel it does have.
    """
    child_tools = [_tool("hub", "Message the parent."), _tool("bash", "Run a shell command.")]

    attached = build_system_blocks(
        child_tools, "", "env", "2026-01-01", interactive=True, channel=CHANNEL_HUB
    )
    assert attached[-1].endswith(CHILD_ATTACHED_INTERACTIVITY)
    assert "`ask`" not in attached[-1]
    assert "attached to this session" not in attached[-1]

    detached = build_system_blocks(
        child_tools, "", "env", "2026-01-01", interactive=False, channel=CHANNEL_HUB
    )
    assert detached[-1].endswith(CHILD_UNATTACHED_INTERACTIVITY)
    assert "`ask`" not in detached[-1]


def test_a_session_with_no_channel_promises_no_presentation() -> None:
    """NEITHER ``ask`` NOR ``hub``: the fact is stated, the promise is not.

    Reachable on a served session with no ask hook (``lop -p`` through the owned
    runtime) — a live probe with no way to put a question on the surface it
    reports. The block may not inherit the positive body's "WILL be presented",
    because nothing here can present one.
    """
    attached = build_system_blocks(
        [_tool("bash", "Run a shell command.")],
        "",
        "env",
        "2026-01-01",
        interactive=True,
        channel=CHANNEL_NONE,
    )
    assert attached[-1].endswith(NO_CHANNEL_ATTACHED_INTERACTIVITY)
    body = attached[-1]
    assert "`ask`" not in body and "`hub`" not in body
    assert "WILL be presented" not in body

    detached = build_system_blocks(
        [],
        "",
        "env",
        "2026-01-01",
        interactive=False,
        channel=CHANNEL_NONE,
    )
    assert detached[-1].endswith(NO_CHANNEL_UNATTACHED_INTERACTIVITY)


def test_an_unstated_channel_is_read_off_the_tool_inventory() -> None:
    """``channel=None`` falls back to membership, the way ``tools`` is already read.

    The rule the inventory block follows, applied to the one fact here that is
    equally derivable: ``build_ask_tool`` is gated on the host's ask hook, so
    "holds ``ask``" IS "this session can present a question". It never infers
    ``hub``, because a TOP-LEVEL session holds that tool too (it is how its own
    children reach it) and inferring it would render a parent the child's
    "delegated from" sentence.
    """
    with_ask = build_system_blocks(
        [_tool("ask", "Ask the user.")], "", "env", "2026-01-01", interactive=True
    )
    assert with_ask[-1].endswith(ATTACHED_INTERACTIVITY_QUEUED)

    parent_with_hub = build_system_blocks(
        [_tool("hub", "Message a subagent.")], "", "env", "2026-01-01", interactive=True
    )
    assert parent_with_hub[-1].endswith(NO_CHANNEL_ATTACHED_INTERACTIVITY)
    assert "delegated from" not in parent_with_hub[-1]


def test_the_goal_block_is_withheld_once_the_goal_is_done() -> None:
    """UI review round 1: a finished objective kept riding as the standing one.

    `mark_done` keeps the goal's TEXT on purpose — the chip strikes through WHAT
    was done and the history names it — so a block gated on the text alone told
    the model, every turn, to keep pursuing work the judge had just declared
    complete. The text is for the SURFACES; the prompt is instructions, and
    "pursue this" must not be the same sentence as "this was achieved".
    """
    from local_operator.prompts_api import build_system_blocks

    active = build_system_blocks(TOOLS, SKILLS, ENV, DATE, goal="ship it", goal_status="active")
    assert "The user's standing objective for this session:\nship it" in active[3]

    # The pre-lifecycle case: no status recorded, and the fold calls that active.
    unset = build_system_blocks(TOOLS, SKILLS, ENV, DATE, goal="ship it")
    assert "ship it" in unset[3]

    done = build_system_blocks(TOOLS, SKILLS, ENV, DATE, goal="ship it", goal_status="done")
    assert "ship it" not in done[3], "a settled goal is not an objective to pursue"
    assert "<goal>" not in done[3]


# ---------------------------------------------------------------------------
# Section-granular state deltas
# ---------------------------------------------------------------------------


def test_the_open_asks_reminder_is_a_section_of_its_own() -> None:
    """SA-D3: an authoritative tail section, rendered only when something is open.

    Three properties the delta machinery depends on, each cheapest to pin here:
    the argument is the ONLY way the section appears (``""`` is byte-identical
    to a tree without this feature, which is what keeps the start-context budget
    unchanged); the marker sits exactly where the renderer appends it; and the
    section is NOT advisory — a reminder may never be suppressed as "already
    visible", because the settle advice IS the state.
    """
    from local_operator.prompts_api import (
        ADVISORY_TAIL_SECTIONS,
        STATE_SECTION_HEADINGS,
        build_system_blocks,
    )

    without = build_system_blocks(TOOLS, SKILLS, ENV, DATE, interactive=True, channel=CHANNEL_NONE)
    empty = build_system_blocks(
        TOOLS, SKILLS, ENV, DATE, interactive=True, channel=CHANNEL_NONE, open_asks=""
    )
    assert empty[3] == without[3]
    assert "<open-asks>" not in empty[3]

    body = (
        'As of the user\'s message at 17:42 EDT:\n- a-b782 — asked 17:42 EDT, 1 question: "Ship?"'
    )
    tail = build_system_blocks(
        TOOLS,
        SKILLS,
        ENV,
        DATE,
        interactive=True,
        channel=CHANNEL_NONE,
        open_asks=body,
        credentials=["FOO"],
    )[3]
    assert tail.index("<open-asks>") > tail.index("<interactivity>")
    assert tail.index("<open-asks>") < tail.index("<session-credentials>")
    section = f"<open-asks>\n{body}\n</open-asks>"
    assert section in tail
    assert split_tail_sections(tail)["open_asks"] == section

    assert STATE_SECTION_HEADINGS["open_asks"] == "Open asks"
    assert "open_asks" not in ADVISORY_TAIL_SECTIONS


def test_tail_splits_into_sections_built_by_the_real_renderer() -> None:
    """The fold's invariant — ``assemble(split(text)) == text`` — over the real
    composition, exhaustive over which pieces are present.

    A missing piece moves where the NEXT piece's join separator sits, which is
    the boundary arithmetic a split can get wrong, and the texts come from
    :func:`build_system_blocks` itself so a marker that drifts from the
    renderer fails here rather than in a resumed session.
    """
    cases: list[tuple[dict[str, Any], set[str]]] = [
        ({}, {"knowledge"}),
        ({"goal": "ship it"}, {"knowledge", "goal"}),
        ({"team_brief": "brief"}, {"knowledge", "team", "coordination"}),
        ({"coordinator": True}, {"knowledge", "coordination"}),
        ({"agent_brief": "role"}, {"knowledge", "agent"}),
        ({"interactive": True, "channel": CHANNEL_NONE}, {"knowledge", "interactivity"}),
        ({"credentials": ["FOO"]}, {"knowledge", "credentials"}),
        ({"open_asks": "<open-asks>\n- a-1\n</open-asks>"}, {"knowledge", "open_asks"}),
        (
            {
                "interactive": True,
                "channel": CHANNEL_NONE,
                "open_asks": "<open-asks>\n- a-1\n</open-asks>",
            },
            {"knowledge", "interactivity", "open_asks"},
        ),
        (
            {"open_asks": "<open-asks>\n- a-1\n</open-asks>", "credentials": ["FOO"]},
            {"knowledge", "open_asks", "credentials"},
        ),
        ({"goal": "ship it", "team_brief": "brief"}, {"knowledge", "goal", "team", "coordination"}),
        (
            {"team_brief": "brief", "interactive": True, "channel": CHANNEL_NONE},
            {"knowledge", "team", "coordination", "interactivity"},
        ),
        (
            {"interactive": True, "channel": CHANNEL_NONE, "credentials": ["FOO"]},
            {"knowledge", "interactivity", "credentials"},
        ),
        (
            {
                "goal": "ship it",
                "team_brief": "brief",
                "agent_brief": "role",
                "interactive": True,
                "channel": CHANNEL_NONE,
                "open_asks": "<open-asks>\n- a-1\n</open-asks>",
                "credentials": ["FOO"],
            },
            {
                "knowledge",
                "goal",
                "team",
                "agent",
                "coordination",
                "interactivity",
                "open_asks",
                "credentials",
            },
        ),
    ]
    for kwargs, expected in cases:
        tail = build_system_blocks(TOOLS, SKILLS, ENV, DATE, **kwargs)[3]
        sections = split_tail_sections(tail)
        assert set(sections) == expected, kwargs
        assert sections["knowledge"] == SKILLS, kwargs
        if "team_brief" in kwargs:
            assert sections["team"] == f"<team>\n{kwargs['team_brief']}\n</team>", kwargs
        assert assemble_system_block_sections(3, sections) == tail, kwargs


def test_inventory_splits_the_capability_notes_off_the_name_list() -> None:
    """``tools`` is the heading and name list; the notes are their own section,
    so a change to the list does not re-ship ~918 chars of absence notes."""
    alone = [_tool("bash", "run commands")]
    with_notes = render_tool_inventory_block(alone, host_has_browser=False, host_has_console=False)
    sections = split_inventory_sections(with_notes)
    assert list(sections) == ["tools", "notes"]
    assert sections["tools"] == f"{TOOL_INVENTORY_HEADING}\n\n- bash"
    assert assemble_system_block_sections(1, sections) == with_notes

    covered = [_tool("bash", "run"), _tool("browser", "browse"), _tool("console", "shell")]
    without_notes = render_tool_inventory_block(
        covered, host_has_browser=True, host_has_console=True
    )
    assert split_inventory_sections(without_notes) == {"tools": without_notes}


def test_the_knowledge_argument_splits_into_its_own_pieces() -> None:
    """``knowledge`` keeps the selected listing; the MCP catalogue and the
    recommendation blocks are their own sections — the fleet replay measures the
    residual re-sends exactly there: a late classification answer re-renders the
    block and only the recommendations move, but fusing them re-shipped the
    whole listing."""
    listing = (
        "Guides are procedures for this harness. If one matches your task, you "
        "MUST read `guide://<name>` before acting.\n<guides>\n- g: d\n</guides>\n\n"
        "Skills provide domain-specific instructions and workflows. Read these "
        "selected skills: `skill://x`.\n<skills>\n- s: d\n</skills>"
    )
    catalogue = "<mcps>Find MCP tools: `mcp://?search=terms`; list: `mcp://`.</mcps>"
    recs = "<resource_recommendations>\nRecommend `skill://a`.\n</resource_recommendations>"
    tail = build_system_blocks(
        TOOLS, "\n\n".join([listing, catalogue, recs]), ENV, DATE, team_brief="brief"
    )[3]
    sections = split_tail_sections(tail)
    assert set(sections) == {"knowledge", "mcps", "recs", "team", "coordination"}
    assert sections["knowledge"] == listing
    assert sections["mcps"] == catalogue
    assert sections["recs"] == recs
    assert assemble_system_block_sections(3, sections) == tail

    # Only the recommendations moved: the diff the delta computes must name
    # exactly that section, not the listing it used to be fused to.
    updated = recs.replace("Recommend `skill://a`.", "Recommend `skill://b`.")
    changed = {
        name: text
        for name, text in split_tail_sections(tail.replace(recs, updated)).items()
        if sections.get(name) != text
    }
    assert changed == {"recs": updated}


def test_an_unrecognised_or_empty_block_stays_addressable() -> None:
    """Every block index carries a section map, even when nothing splits: a
    fallback is CORRECT, just not granular, and ``""`` states an empty block
    (``"(empty)"`` on the wire), which a delta must be able to say."""
    assert split_tail_sections("old goal") == {"knowledge": "old goal"}
    assert split_inventory_sections("my tools") == {"tools": "my tools"}
    assert split_system_block_sections(2, "Today is 2026-08-04.") == {
        "environment": "Today is 2026-08-04."
    }
    assert split_system_block_sections(9, "custom") == {"session": "custom"}
    for index, name in ((1, "tools"), (2, "environment"), (3, "knowledge")):
        assert split_system_block_sections(index, "") == {name: ""}
        assert assemble_system_block_sections(index, {name: ""}) == ""


def test_marker_shaped_content_degrades_granularity_but_never_bytes() -> None:
    """Content that looks like a section boundary must not break the join, or
    the resume fold would rewrite history when it replays these maps."""
    texts = [
        "<skills/>\n\n<team>\nbrief quoting\n\n<goal>\nmarkup\n</goal>\n</team>",
        "<skills/>\n\n<team>\na brief with no closing tag",
        "\n\n<team>\nleading marker, no knowledge piece",
    ]
    for text in texts:
        sections = split_tail_sections(text)
        assert assemble_system_block_sections(3, sections) == text, text


# ---------------------------------------------------------------------------
# Tool-gated prose (TOOL_GATED_PROSE_FLAGS): prose about a tool ships only
# with the tool, and a session holding every tool keeps its exact bytes.
# ---------------------------------------------------------------------------

from local_operator.prompts_api import (  # noqa: E402
    CAPABILITY_CLASS_FLAGS,
    TOOL_GATED_PROSE_FLAGS,
)

_GATED_TOOL_NAMES = sorted(
    {name for names in TOOL_GATED_PROSE_FLAGS.values() for name in names}
    | {name for names in CAPABILITY_CLASS_FLAGS.values() for name in names}
)


def _gated_blocks(names: list[str], **kwargs: Any) -> list[str]:
    from local_operator.harness.intent import apply_intent_schema
    from local_operator.prompts_api import build_system_blocks

    tools = [_tool(name, f"{name} tool") for name in names]
    for tool in tools:
        # The production shape (``apply_intent_schema`` runs on every tool), so
        # the schema-derived ``has_intent`` keeps the ``i`` rule like a session.
        tool.parameters = apply_intent_schema(tool.parameters)
    return build_system_blocks(
        tools,
        skills_block="",
        env_details="env",
        date_str="2026-01-01",
        host_has_browser=True,
        host_has_console=True,
        **kwargs,
    )


def test_a_session_holding_every_gated_tool_renders_the_ungated_bytes() -> None:
    """The byte-identity guarantee: with every gated tool held, block 0 equals
    the render a caller gets by never mentioning the flags at all (absent
    means True: the template's historical, unconditional prose)."""
    from local_operator.prompts_api import TOOL_GATED_PROSE_FLAGS, render_template

    gated = _gated_blocks(_GATED_TOOL_NAMES)[0]
    plain = render_template(
        "system.md",
        {"has_browser": False, "no_browser": False, "has_console": False, "no_console": False},
    )
    stated = render_template(
        "system.md",
        {
            "has_browser": False,
            "no_browser": False,
            "has_console": False,
            "no_console": False,
            **{flag: True for flag in TOOL_GATED_PROSE_FLAGS},
        },
    )
    assert plain == stated
    # build_system_blocks appends its own sections AFTER the template render, so
    # the gated session's head must begin with the whole ungated render (its
    # trailing blank lines normalised to the one before the state section).
    assert gated.startswith(plain.rstrip("\n") + "\n\n## Session state updates")
    for marker in (
        "## Library",
        "Keep the todo list honest",
        "Subagents: `task` delegates",
        "Other `lop` sessions:",
        "Session tags (`tags`)",
        "`eval` persists Python state",
        "Reach for `ask` only when",
        "Once that bar is met, `ask` is the only channel",
        "nobody — use `ask` when the user must decide.",
        "`wake` schedules a follow-up",
    ):
        assert marker in gated, marker
    assert "No `ask` tool in this session" not in gated


def test_absent_tools_drop_their_prose_and_keep_the_deciding_guidance() -> None:
    head = _gated_blocks(["read", "bash"])[0]
    for absent in (
        "## Library",
        "Keep the todo list honest",
        "Subagents: `task` delegates",
        "Other `lop` sessions:",
        "Session tags (`tags`)",
        "`eval` persists Python state",
        "`wake` schedules a follow-up",
        "`no_reply` and write nothing",
        "Reach for `ask` only when",
        "Treat every `ask` as QUEUED",
    ):
        assert absent not in head, absent
    assert "No `ask` tool in this session: decide yourself, state assumptions, and execute" in head
    assert "Deciding is your job" in head
    assert "Authorization never extends to a destructive or irreversible step" in head
    # No stray blank-line runs where whole paragraphs dropped out. Scoped to the
    # gated region: the role-restricted browser/console arm below ``###
    # Resources`` has its own (pre-existing) blank line.
    assert "\n\n\n" not in head[: head.index("### Resources")]


def test_a_deferred_tool_counts_as_held_for_its_prose() -> None:
    """Deferred = callable via ``read tool://<name>``, so its usage prose stays."""
    head = _gated_blocks(["read", "library", "todo"], deferred_tools=("library", "todo"))[0]
    assert "## Library" in head
    assert "Keep the todo list honest" in head


def test_has_ask_and_no_ask_cannot_both_be_true() -> None:
    from local_operator.prompts_api import render_template

    with pytest.raises(ValueError, match="has_ask and no_ask"):
        render_template("system.md", {"has_ask": True, "no_ask": True})


#: A sentence end glued to the next sentence: ``.``/``)``/a closing backtick
#: straight into a capital or an opening backtick, with the separating space
#: dropped (``…`guide://agents`.Coordination…``). The space checks below cannot
#: see that failure, because a MISSING space leaves no double, leading or
#: trailing one (PR #4326 review R3).
_GLUED_JOIN = re.compile(r"[.)`][A-Z`]")


def _join_defects(text: str) -> list[str]:
    """Every badly joined line in the gated inline region of a rendered system.md."""
    # The gated inline joins all live between these headings; the safety list
    # above them indents its continuation lines on purpose.
    region = text[text.index("## Tools") : text.index("### Resources")]
    defects = []
    for line in region.splitlines():
        if "  " in line or line.startswith(" ") or line.endswith(" "):
            defects.append(f"spacing: {line!r}")
        if glued := _GLUED_JOIN.search(line):
            defects.append(f"glued at {glued.start()}: {line!r}")
    return defects


def test_every_gated_flag_combination_joins_its_sentences_cleanly() -> None:
    """REGRESSION (#4318 review R3): the inline peer sentences carried their
    separating spaces unconditionally, so ``has_bridge`` without
    ``has_sessions`` rendered a line starting with a space (or a double space
    after the subagents sentence). Every combination of the tool-gated flags,
    plus ``has_bridge`` and ``has_notify`` which share those lines, must join
    with single spaces: no double space, no leading or trailing space, and no
    sentence glued to the next one."""
    import itertools

    from local_operator.prompts_api import render_template

    flags = [*sorted(TOOL_GATED_PROSE_FLAGS), "has_bridge", "has_notify"]
    base = {"has_browser": False, "no_browser": False, "has_console": False, "no_console": False}
    for combo in itertools.product([False, True], repeat=len(flags)):
        text = render_template("system.md", {**base, **dict(zip(flags, combo, strict=True))})
        assert _join_defects(text) == [], combo


def test_the_join_check_sees_a_dropped_separator() -> None:
    """Negative control for the check above: forcing the bridge sentence's
    conditional space off (``has_bridge_joins=False``) while the subagents
    sentence precedes it glues the two, and only the glued-join pattern sees
    it, since no spacing rule is broken."""
    from local_operator.prompts_api import render_template

    base = {"has_browser": False, "no_browser": False, "has_console": False, "no_console": False}
    glued = render_template(
        "system.md",
        {**base, "has_subagents": True, "has_bridge": True, "has_bridge_joins": False},
    )
    defects = _join_defects(glued)
    assert defects and all(defect.startswith("glued at") for defect in defects), defects
    assert any(".Coordination with" in defect for defect in defects), defects


def test_wake_and_ask_clauses_render_only_with_their_tools() -> None:
    """REGRESSION (#4318 review R4): the todo paragraph told every session to
    "arm a wake or monitor" and the notify sentence named ``ask``, whether or
    not either tool was held."""
    from local_operator.prompts_api import render_template

    base = {"has_browser": False, "no_browser": False, "has_console": False, "no_console": False}
    wake = (
        "; arm a monitor (or one wake) only\n"
        "when waiting on a real external event — never loop wakes over blocked work."
    )
    ask_clause = ", or what you `ask`"

    held = render_template("system.md", {**base, "has_notify": True})
    assert wake in held and ask_clause in held

    bare = render_template(
        "system.md", {**base, "has_notify": True, "has_wake_monitor": False, "has_ask": False}
    )
    assert "arm a monitor" not in bare
    assert "Re-check each `block`ed item before finishing." in bare
    assert "state it in your first closing on that gate" in bare
    assert ask_clause not in bare
    assert "healthy checks, progress. Nothing actionable means `no_reply`." in bare


def test_background_job_completion_guidance_is_gated_on_wait_tool() -> None:
    """Spec §2.3: model-facing job-completion clarification renders ONLY when
    the session holds ``wait`` (never describing ``wait`` to roles lacking it)."""
    guidance = (
        "Starting a required job is not finishing it. Do other independent work, "
        "then wait for its result and verify it before answering. If the user "
        "asked only to start the job, report the job ID instead."
    )

    def _tools_region_defects(head: str) -> list[str]:
        end_marker = "### Resources" if "### Resources" in head else "### Deciding and asking"
        region = head[head.index("## Tools") : head.index(end_marker)]
        defects: list[str] = []
        for line in region.splitlines():
            if "  " in line or line.startswith(" ") or line.endswith(" "):
                defects.append(f"spacing: {line!r}")
            if glued := _GLUED_JOIN.search(line):
                defects.append(f"glued at {glued.start()}: {line!r}")
        return defects

    for tools_with_wait in (
        ["wait"],
        ["jobs", "wait"],
        ["bash", "jobs", "wait"],
        ["task", "wait"],
        ["read", "eval", "wait"],
    ):
        head = _gated_blocks(tools_with_wait)[0]
        assert guidance in head, tools_with_wait
        assert _tools_region_defects(head) == [], tools_with_wait

    # Deferred ``wait`` still counts as held.
    deferred_head = _gated_blocks(["read", "bash", "wait"], deferred_tools=("wait",))[0]
    assert guidance in deferred_head

    # Roles lacking ``wait`` (including ``jobs``-only or ``bash``-only) omit it.
    for tools_without_wait in (
        ["read", "bash"],
        ["read", "bash", "jobs"],
        ["read", "grep"],
        ["mcp__bd_search"],
    ):
        head = _gated_blocks(tools_without_wait)[0]
        assert guidance not in head, tools_without_wait
        assert _tools_region_defects(head) == [], tools_without_wait


# ---------------------------------------------------------------------------
# Operator-gated items must never be parked silently
#
# Incident: a manager closed turns with "Nothing needs you right now" while
# approval items that only the operator could give sat parked as "intentional
# holds", with no `ask` queued and no mention in the closing. Two prompt
# defects made that the path of least resistance: the "Prefer to PROCEED ...
# over calling `ask`" bullet had no exception for decisions that are the
# operator's alone, and the todo guidance accounted for `block`ed items "with a
# wake armed" — which reads as sufficient for an operator wait. The tests below
# pin the carve-out in EVERY variant of the bullet, and the system.md rule.
# ---------------------------------------------------------------------------

_OPERATOR_ONLY_CARVE_OUT = "Except an authorization or decision only the operator can give"


def _proceed_bullet_variants() -> dict[str, str]:
    """Every detached body that carries the PROCEED bullet, via the real selector.

    Going through ``_interactivity_block`` (not the constants) means a variant
    added to the selector later is picked up here without editing this list.
    """
    from local_operator.prompts_api import CHANNEL_ASK, CHANNEL_HUB, CHANNEL_NONE
    from local_operator.prompts_api import _interactivity_block as block

    return {
        "ask (blocking)": block(False, CHANNEL_ASK, queued_ask=False),
        "ask (queued)": block(False, CHANNEL_ASK, queued_ask=True),
        "hub (subagent)": block(False, CHANNEL_HUB, queued_ask=False),
        "none": block(False, CHANNEL_NONE, queued_ask=False),
    }


def _proceed_bullet(body: str) -> str:
    return body.split("Prefer to PROCEED", 1)[1].split("\n- ", 1)[0]


@pytest.mark.parametrize("variant", sorted(_proceed_bullet_variants()))
def test_every_proceed_bullet_exempts_operator_only_decisions(variant: str) -> None:
    bullet = _proceed_bullet(_proceed_bullet_variants()[variant])
    # The carve-out sits inside the PROCEED bullet itself, not in a later bullet
    # a model could read as a separate, optional point.
    assert _OPERATOR_ONLY_CARVE_OUT in bullet, variant
    assert "unstated hold" in bullet, variant
    # What "stated" means must be concrete: the closing, where the operator reads.
    assert "in your closing" in bullet, variant


def test_proceed_carve_out_only_offers_ask_where_the_run_holds_one() -> None:
    """A run with no ask hook must not be told to `ask` (it cannot)."""
    variants = _proceed_bullet_variants()
    for name in ("ask (blocking)", "ask (queued)"):
        assert "open `ask`" in _proceed_bullet(variants[name]), name
    for name in ("hub (subagent)", "none"):
        bullet = _proceed_bullet(variants[name])
        assert "`ask`" not in bullet, name
        assert "if you have not surfaced it" in " ".join(bullet.split()), name


@pytest.mark.parametrize("has_ask", [True, False])
@pytest.mark.parametrize("has_wake", [True, False])
def test_todo_prompt_surfaces_an_operator_block_once(has_ask: bool, has_wake: bool) -> None:
    rendered = render_template(
        "system.md",
        {
            "has_todo": True,
            "has_ask": has_ask,
            "no_ask": not has_ask,
            "has_wake_monitor": has_wake,
        },
    )
    todo = " ".join(rendered.split("Keep the todo list honest", 1)[1].split("\n\n", 1)[0].split())
    assert "use `todo` only for 6+ items or multi-stage work" in todo
    assert "always batch `todo` calls in the same turn as real tool work" in todo
    assert "(never a solo `todo` turn)" in todo
    assert "for requests with 3+ distinct requirements" not in todo
    assert "operator-only decision not yet raised with the operator" in todo
    assert "Do not repeat an unchanged decision already raised with the operator." in todo
    assert "Re-check each `block`ed item" in todo
    assert (
        "arm a monitor (or one wake) only when waiting on a real external event"
        " — never loop wakes over blocked work" in todo
    ) == has_wake
    assert ("a wake is no substitute" in todo) == (has_ask and has_wake)
    if has_ask:
        assert "use `ask` once, now" in todo
        assert "closing" not in todo
    else:
        assert "state it in your first closing on that gate" in todo
        assert "`ask`" not in todo

    # The rule belongs to the todo paragraph: no todo tool, no `block`.
    assert "Re-check each `block`ed item" not in render_template(
        "system.md", {"has_todo": False, "has_ask": has_ask, "no_ask": not has_ask}
    )
