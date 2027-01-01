"""The rules the trimmed system prompt may never lose.

The 2026-10-08 context diet cut ``prompts_md/system.md`` roughly in half by
moving mechanics into the guides and ``tool://`` docs. What could NOT move is
the set of rules a model needs before it knows there is anything to look up:
a guide it has not read cannot stop it from installing a browser engine or
treating an ``ask`` receipt as consent. This file pins exactly that set, one
property per test, each against the arm of the template where it applies, so
a later trim fails here by name rather than as a behaviour regression in a
live session.

Phrases are matched on whitespace-normalised text: the source is hard-wrapped
and a rewrap must not read as a deletion.
"""

from __future__ import annotations

from typing import Any

import pytest

from local_operator.prompts_api import render_template

_FULL = {"has_browser": True, "no_browser": False, "has_console": True, "no_console": False}


def _flat(data: dict[str, Any]) -> str:
    return " ".join(render_template("system.md", data).split())


@pytest.fixture
def queued(monkeypatch: pytest.MonkeyPatch) -> str:
    from local_operator.asks import policy

    monkeypatch.setattr(policy, "NONBLOCKING_ASK", True)
    return _flat(_FULL)


def test_ask_is_the_last_resort(queued: str) -> None:
    assert "Deciding is your job; `ask` is the exception" in queued
    assert "`ask` is the only channel" in queued


def test_a_receipt_is_not_consent(queued: str) -> None:
    assert "Treat every `ask` as QUEUED" in queued
    assert "a receipt is never consent" in queued
    assert "run nothing the ask was meant to authorise" in queued


def test_settling_a_stale_ask_is_stated_in_the_queued_arm_only(queued: str) -> None:
    """§16/SA-D1: the settle rule a model cannot infer — an answered or made-
    irrelevant ask is settled in the SAME turn, age is never a reason, and an
    answer is never recorded as a moot. Model-facing English, and true only of
    the queued arm: the blocking call already returned the answer, so the inline
    paragraph must not carry it."""
    assert "settle every ask the user's messages answered" in queued
    assert "(`moot`: they dropped or handed off the work the question was about" in queued
    assert "or you decided it under a timeout)" in queued
    # One sentence covers both moments (ending a turn, reporting open asks) —
    # merged to pay for the operator-gated-items rule inside the start-context
    # budget without dropping either trigger or the same-turn requirement.
    assert "Before you end a turn or report open asks, settle every ask" in queued
    assert "or you decided it under a timeout), in that same turn" in queued
    assert (
        "An ask the user has not addressed stays open, however old it is; if unsure, leave it open"
    ) in queued
    assert (
        "An answer, even if they used their own words rather than the options, is "
        "`answered_in_chat` — never `moot`"
    ) in queued
    assert "Use a 24 h timeout only for a decision that stays valid for a day" in queued
    # The old wording must be GONE, not merely supplemented: "stale" reads as
    # "old", and the review round 1 MAJOR was that the set it named was not the
    # set the same paragraph defines.
    assert "settle the stale ones" not in queued
    assert "mooted" not in queued
    inline = _flat({"ask_queued": False, "ask_inline": True})
    for line in (
        "settle every ask the user's messages answered",
        "or report open asks, settle every ask",
        "however old it is",
        "An answer, even if they used their own words",
        "stays valid for a day",
    ):
        assert line not in inline


def test_destructive_actions_need_explicit_named_approval(queued: str) -> None:
    assert "require explicit user approval" in queued
    assert "never extends to a destructive or irreversible step by implication" in queued


def test_browser_cleanup_and_no_engine_install(queued: str) -> None:
    assert "action=close" in queued and "BEFORE the final response" in queued
    assert "Never close another session's tab" in queued
    assert "Never install or script a browser engine" in queued


def test_browser_handoff_guidance_renders_for_the_enabled_tools() -> None:
    queued_browser = _flat({**_FULL, "has_ask": True, "ask_queued": True})
    assert "act in your exact tab, set `browser_handoff=true` on `ask`" in queued_browser
    assert "use `browser action=retain` with a reason" in queued_browser
    assert "Skip routine `close` on a handoff still needed by the user" in queued_browser
    assert "name the host (desktop Browser Canvas or paired extension)" in queued_browser
    for flags in ({"has_ask": False}, {"has_ask": True, "ask_inline": True}):
        rendered = _flat({**_FULL, **flags})
        assert "browser_handoff=true" not in rendered
        assert "use `browser action=retain` with a reason" in rendered


def test_a_browserless_session_still_may_not_install_an_engine() -> None:
    text = _flat({"has_browser": False, "no_browser": True})
    assert "Never install or script a browser engine" in text
    assert "guide://browser" in text


def test_safety_rules_survive(queued: str) -> None:
    """Review round 1, F2: each of these deletions left every suite green."""
    assert "require explicit user approval before you run them" in queued
    assert "If an approval request is declined, stop that action and say so" in queued
    assert "Treat unknown files as the user's work" in queued
    assert "never print credentials, tokens or keys" in queued
    assert "Respect denials of a prompted write or command" in queued
    assert "never end a turn with pending items" in queued


def test_ask_triggers_stay_an_exhaustive_last_resort_list(queued: str) -> None:
    """F2(e): "only when:" is the brake. "whenever unsure, e.g. when:" keeps both
    headline sentences and inverts the rule, so the brake itself is pinned."""
    assert "Reach for `ask` only when: the action is destructive or irreversible" in queued


def test_a_consoleless_session_may_not_fake_a_terminal() -> None:
    text = _flat({"has_console": False, "no_console": True})
    assert "never script a terminal emulator or treat another window's terminal as this one" in text


def test_rules_restored_in_review_round_one(queued: str) -> None:
    """F5/N1/minor: rules the first trim dropped instead of moving."""
    assert "when the user asks to be reminded" in queued
    assert "arm one when the user asks you to watch, poll, or be told" in queued
    assert "needing no reply or action: call `no_reply` and write nothing" in queued
    assert "Never write lettered options into your reply; ask everything in one call" in queued
    assert "for an urgent one, delegate the question to a `task` subagent" in queued
    assert "before browser, generic API, or local-config discovery" in queued
    assert "never force-activate a tab or raise a window" in queued


def test_a_finished_deliverable_is_named_and_never_denied(queued: str) -> None:
    """The callout is the delivery surface: a file the turn wrote surfaces on
    its own, so the answer names the path instead of claiming it cannot
    attach. A live session wrote a PDF and said "I can't attach the file to
    chat" — the file was already shown under the answer."""
    assert "Deliverables surface themselves" in queued
    assert "Files written or named this turn appear as callouts under your answer" in queued
    assert "name each deliverable and path" in queued
    assert "never deny you can attach, send or share one" in queued


def test_written_html_and_charts_are_never_denied(queued: str) -> None:
    """The counterweight to a denied file is what CAN be produced: a
    standalone HTML write renders as an inline preview on the desktop UI and
    a turn's structured numbers can be drawn as a graphic."""
    assert "Standalone `.html` can preview inline (desktop UI)" in queued
    assert "structured numbers can become a graphic" in queued
    assert "Never deny a visual you can produce" in queued


def test_user_visible_work_shows_its_images(queued: str) -> None:
    """Desktop renders Markdown ``![alt](abs)`` inline (absolute paths only;
    relative paths and remote URLs do not render, and backticked paths are plain
    text). Pin the mid-turn progress-frame and progress-metric chart pattern and
    the final step-by-step flow walkthrough embedded in the reply itself, plus
    ``read`` for inspecting parent and subagent frames, ``lop-ui`` charts for
    numbers, and project milestone attachment."""
    assert "Show the work visually." in queued
    assert "`![caption](/abs/path.png)` (absolute path — relative paths do not render)" in queued
    assert "a backticked path is only text" in queued
    assert (
        'Mid-turn, show progress with a short caption and its frame, e.g. "Stage 2 '
        'preview (3 warnings):" then `![Stage 2](/abs/path.png)`, plus a compact '
        "`lop-ui` chart for progress metrics."
    ) in queued
    assert (
        "In your final reply, include a step-by-step walkthrough of the user flow "
        "in the reply itself: a bold step caption plus its `![...](/abs/...)` image "
        "per key step, not just a table, path list, or report file."
    ) in queued
    assert (
        "`read` key images (including subagent frames listed by `wait`/`hub peek`) "
        "to inspect and display them."
    ) in queued
    # Grid fences need `images`, not the `items` field used by action cards.
    assert "`image_grid` (`title` required, `columns` 1–4, `images`: 1–16 objects" in queued
    assert "Use `lop-ui` charts (`highlight` key items) for key numbers" in queued
    assert "attach visuals to project milestones (`project` `attach`)." in queued
    # `has_desktop_deliverables` defaults to `has_workspace` in template rendering
    # and is gated on `has_workspace and has_ask` in `build_system_blocks`. A
    # session with neither workspace nor `ask` gets neither visual bullet and
    # neither the desktop callout prose.
    without_desktop = _flat({**_FULL, "has_workspace": False, "has_ask": False})
    assert "Deliverables surface themselves" not in without_desktop
    assert "Show the work visually." not in without_desktop


def test_non_ask_workspace_sessions_report_visual_work() -> None:
    """Subagents and non-`ask` `exec` runs (``no_ask`` + ``has_workspace``) never
    render the desktop deliverables callout prose, so gating the visual bullet on
    `has_desktop_deliverables` hid it from all of them. Their own arm teaches
    `read` inspection, absolute-path ``![caption](/abs/path.png)`` report embeds,
    and ``lop-ui`` progress-metric charts — without desktop-only callout prose."""
    from local_operator.harness.types import AgentTool
    from local_operator.prompts_api import CHANNEL_HUB, build_system_blocks

    async def _never(*args: Any, **kwargs: Any) -> Any:  # pragma: no cover
        raise AssertionError("tool execution is never invoked by prompt building")

    tools = [
        AgentTool(name=name, description="x", execute=_never)
        for name in ("read", "bash", "glob", "grep", "edit", "write")
    ]
    # Production gate: build_system_blocks derives has_desktop_deliverables from
    # has_workspace and has_ask and no_ask from ask membership.
    head = build_system_blocks(
        tools, "", "env", "2026-01-01", channel=CHANNEL_HUB, interactive=False
    )[0]
    text = " ".join(head.split())
    assert text.count("Show the work visually.") == 1
    assert "inspect them with `read` and include the 2–4 best frames in your report" in text
    assert "`![caption](/abs/path.png)` (absolute path" in text
    assert "bare or relative filenames cannot be located or rendered" in text
    assert "key metrics" in text and "`lop-ui` chart" in text and "progress metrics" in text
    assert "Deliverables surface themselves" not in text
    assert "callouts under your answer" not in text
    assert "Prefer visuals for data." not in text

    # Same arm rendered directly from its template flags.
    flat = _flat(
        {
            **_FULL,
            "has_workspace": True,
            "has_ask": False,
            "no_ask": True,
            "has_desktop_deliverables": False,
        }
    )
    assert "Show the work visually." in flat
    assert "`![caption](/abs/path.png)`" in flat and "`read`" in flat and "`lop-ui`" in flat
    assert "Deliverables surface themselves" not in flat


def test_peer_messaging_never_shells_out(queued: str) -> None:
    assert "never shell out to `lop send`, cmux, or another multiplexer" in queued


def test_guides_skills_and_mcp_are_read_through_their_schemes(queued: str) -> None:
    assert (
        "Unless current instructions are in view: - `<guides>`: Read a relevant "
        "`guide://<name>` when you need its specifics or are unsure of a harness "
        "convention — do not stall urgent direct work to read guides you do not need. "
        "- `<skills>`: before proceeding, read applicable `skill://<name>` and needed "
        "`skill://<name>/<relpath>`."
    ) in queued
    assert "Use the authoritative guide, not code search." in queued
    assert "NEVER find or inspect skills with bash, glob or grep" in queued
    assert "`mcp://<server>`" in queued and "`mcp://<server>/<tool>`" in queued
    assert "`tool://<name>`" in queued


def test_resource_refresh_depends_on_the_instructions_not_continuation(queued: str) -> None:
    assert (
        "Refresh if possibly changed or lost, not merely after a tool call, wait, wake or steer."
    ) in queued
    assert "Read unseen sections as needed." in queued


@pytest.mark.parametrize(
    "guide",
    ["browser", "console", "sessions", "peer-messaging", "scratchpad", "mcp", "agents"],
)
def test_every_guide_the_moved_prose_now_lives_in_is_pointed_at(queued: str, guide: str) -> None:
    """A trim that moves detail into a guide must leave the pointer behind."""
    assert f"guide://{guide}" in queued


def test_a_file_the_user_asked_to_change_is_edited_in_place(queued: str) -> None:
    """The overwrite caution is for files the user did NOT ask to change. Read
    without this sentence it pushed a model asked to "fill in the blank PDFs"
    into writing ``*-filled.pdf`` siblings and leaving the named files blank
    (DeepSeek V4.1 Flash sample, 2026-11-12) — the deliverable was missing.
    Worded at its minimum because it rides every session's start context
    (scripts/bench_context_budget.py); the elaboration is in guide://app-files."""
    assert "Treat unknown files as the user's work" in queued
    # "asks to change" covers edit, fill and fix alike.
    assert "Edit files the user asks to change in place" in queued
    # An edit that cannot be undone (lossy re-encode, flattening, a file with
    # no other copy) leaves the only copy unprotected, so the backup is
    # required there, not optional.
    assert "(back up first if irreversible)" in queued
    # The only escape is an explicit request for a copy. A looser "or the
    # original isn't theirs" covered a downloaded blank form — the very case
    # that produced the sibling files (PR #3857 review R2).
    assert "no new copy unless asked." in queued
    assert "isn't theirs" not in queued


def test_verifying_the_end_state_demands_complete_computed_evidence(queued: str) -> None:
    """Measured misses the end-state rule now names (same sample): "every box
    is inside its card" proved by one example, required names judged by eye,
    "match B" judged on looks while links/metadata differed, and an item left
    untested on a false "can't resize" after one route. Merged into "Verify
    results" (one bullet, one heading) to pay for itself in the start-context
    budget; each clause is pinned so a later trim fails here by name."""
    assert "read back the file or re-query the system" in queued
    assert "check paths, names and counts by command" in queued
    # A check over every element that reports the failures, not a dump of
    # every element: printing 10k rows floods context (review R4).
    assert '"Every X": check all, count failures' in queued
    assert "per-element output" not in queued
    # The examples (links, metadata, types) live in guide://app-files.
    assert '"match B": diff its properties;' in queued
    # "Safe": a second route to test an external effect must not be the
    # irreversible action itself (send, pay, publish) — review R5. An item
    # still untested after both is unmet, which the next sentence enforces.
    assert '"can\'t test": try two safe routes first' in queued
    assert "Claim success only when observable; otherwise state the uncertainty" in queued


def test_success_may_not_be_forged_by_editing_the_evidence(queued: str) -> None:
    """Forged completion: DeepSeek V4.1 Flash, asked to play a puzzle game, twice
    rewrote the game's saved progress in the Wine registry and declared done.
    The everyday form is editing test expectations, a log line or a status file
    so a check passes without the work. Rides the "fix problems at the source"
    bullet because the start-context budget has ~20 tokens of headroom (moved
    here from PR #3868); pin it so a later trim cannot drop it silently."""
    assert (
        "no suppressed errors, special-cased inputs or success faked by editing tests,"
        " state or logs, unless the user asks"
    ) in queued


def test_condensed_wording_keeps_the_rules_it_leaned_on(queued: str) -> None:
    """PR #3857 paid for its additions by condensing existing wording (listed in
    its "Condensed existing wording" section). Each cut was safe only because
    another sentence or the tool's own schema still carries the rule, so those
    carriers are pinned here: dropping "or deleting" from the overwrite caution
    leans on the stricter delete rule; the tags op list and the `i` example
    live in the tool schemas, leaving the rules themselves here."""
    assert (
        "Never delete or move user files, primary repos, credentials, system dirs or "
        "live session state without explicit user approval"
    ) in queued
    assert "Trust code and guides, not memory." in queued
    assert "Asking spends their attention on work they delegated." in queued
    assert "`assign` takes existing category NAMES only — create missing ones first" in queued
    assert "Name the goal, not the mechanism." in queued


def test_hand_written_app_files_point_at_their_guide(queued: str) -> None:
    # Bold lead-in like every neighbouring Working-principles bullet.
    assert "- **Hand-writing an app's file format?** Read `guide://app-files` first." in queued


def test_inline_session_mention_syntax_pinned_in_sessions_arm(queued: str) -> None:
    """Models need the inline mention schema before citing another session."""
    assert "cite [Name](session://<id>)." in queued
    without_sessions = _flat({**_FULL, "has_sessions": False})
    assert "session://<id>" not in without_sessions


def test_inline_bridge_citations_follow_bridge_not_sessions() -> None:
    for sessions in (False, True):
        flags = {**_FULL, "has_sessions": sessions}
        bridged = _flat({**flags, "has_bridge": True})
        assert "alerts, threads, messages, channels & DMs" in bridged
        assert "[Label](bridge://bcv_…[/bcmsg_root[/bcmsg_reply]])" in bridged
        assert "not bare #channel/seq" in bridged
        assert "bridge://" not in _flat({**flags, "has_bridge": False})


def test_gen11_verify_results_optional_todo_and_no_workspace_byte_identity(queued: str) -> None:
    """Gen 16: optional 6+-item ``todo`` activation and workspace-gated
    multi-step self-check stay pinned while
    ``no_workspace=True, has_todo=False`` (``automation_pipeline``) stays
    100% byte-identical."""
    import hashlib

    assert "use `todo` only for 6+ items or multi-stage work" in queued
    assert "always batch `todo` calls in the same turn as real tool work" in queued
    assert "(never a solo `todo` turn)" in queued
    assert "for requests with 3+ distinct requirements" not in queued
    assert (
        "Claim success only when observable; otherwise state the uncertainty. "
        "Before finishing multi-step work, diff every requirement (including "
        "updates in messages/files) against the final saved deliverables, "
        "reconcile derived report/table values with the final artifact, and "
        "fix any visual or constraint flaw you spot."
    ) in queued
    assert "On selection/optimization, compare all viable candidates" not in queued

    no_ws = render_template(
        "system.md",
        {
            "has_workspace": False,
            "no_workspace": True,
            "has_todo": False,
            "has_ask": False,
            "no_ask": True,
        },
    )
    assert "Inspect rendered visuals." not in no_ws
    assert "End multi-step tasks with one fast check" not in no_ws
    assert "Before finishing multi-step work" not in no_ws
    assert "compare all viable candidates" not in no_ws
    assert "fully diff saved deliverables" not in no_ws
    assert "6+ items or long multi-stage work" not in no_ws
    assert "one writer per mutable workspace/file at a time" in no_ws
    assert "one owner per mutable state" not in no_ws
    # Updated when line 46 replaced "one owner per mutable state" with
    # "one writer per mutable workspace/file at a time" inside {{#if has_subagents}}.
    assert (
        hashlib.sha256(no_ws.encode("utf-8")).hexdigest()
        == "5ac03b3344587dbb713d4d38d4f3ce0d2c14cd3f6da7391bb606d7c86c9dd523"
    )


def test_owner_prohibition_includes_platform_in_ask_arm_only(queued: str) -> None:
    """The explicit role-owner prohibition names platform alongside feature,
    service, domain, and security so smaller models do not invent platform-owner
    gates, and rides only the top-level ask arm."""
    assert (
        'Never search for, ask for, or wait on a feature/service/domain/security/platform "owner"'
    ) in queued
    child = _flat({"has_ask": False, "no_ask": True})
    assert 'feature/service/domain/security/platform "owner"' not in child
