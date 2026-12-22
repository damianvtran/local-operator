"""Capability-class prose gating (``CAPABILITY_CLASS_FLAGS``).

A session ships prose about files, shell, readable resources and web tools only
when it holds a tool of that class. The two guarantees pinned here are the ones
the change rests on: a session holding the interactive tool set renders byte-
identical to the template's unconditional (pre-gate) output, and every
combination of the flags that share a line joins its sentences cleanly.

Kept in its own file so the all-combination test stays separate from
``test_prompts_api.py``'s per-tool combination test.
"""

from __future__ import annotations

import itertools
import re
from typing import Any

import pytest

from local_operator.harness.intent import apply_intent_schema
from local_operator.harness.types import AgentTool
from local_operator.prompts_api import (
    CAPABILITY_CLASS_FLAGS,
    CHANNEL_ASK,
    CHANNEL_HUB,
    CHANNEL_NONE,
    TOOL_GATED_PROSE_FLAGS,
    build_system_blocks,
    render_template,
    split_tail_sections,
)
from local_operator.session_factory import _env_details

_HOST = {"has_browser": False, "no_browser": False, "has_console": False, "no_console": False}

#: Every tool any gated flag names, i.e. a session for which nothing is gated.
_EVERY_GATED_TOOL = sorted(
    {name for names in TOOL_GATED_PROSE_FLAGS.values() for name in names}
    | {name for names in CAPABILITY_CLASS_FLAGS.values() for name in names}
)

#: The benchmark configuration (``lop exec --tools mcp__bd_search,mcp__bd_fetch``).
_MCP_ONLY = ["mcp__bd_fetch", "mcp__bd_search"]

_KNOWLEDGE = (
    "<guides>\n- delivery: Allocate bounded engineering delivery.\n</guides>\n\n"
    "<mcps>Find MCP tools: `mcp://?search=terms`; list: `mcp://`.</mcps>"
)

#: Prose that needs a class the MCP-only session lacks, one marker per sentence.
_CLASS_GATED_MARKERS = (
    "Hand-writing an app's file format?",
    "Deliverables surface themselves.",
    "Edit, don't rewrite.",
    "Treat unknown files as the user's work",
    "(`guide://credentials`)",
    "Never delete or move user files, primary repos, credentials",
    "Guardrail rules: `<config_dir>/rules/*.md`",
    "Prefer the most specific tool",
    "`read tool://` lists tools",
    "`spill://` handle",
    "`scratchpad://`",
    "### Resources",
    # The Resources section's guide cue.
    "- `<guides>`: Read a relevant `guide://<name>`",
    "`<skills>`: before proceeding, read applicable `skill://<name>`",
    "`web_search`/`web_fetch`",
    "Fresh `task` children pay",
    # Wave 5: workspace-, shell- and subagent-specific prose.
    "This harness is Local Operator",
    "Trust code and guides, not memory.",
    "Act directly with tools: shell commands, file reads/edits",
    "Run commands, read files, search the workspace",
    "Exercise behaviour changes through the real path",
    "**Reuse existing patterns**",
    "(bang-mode)",
    "Respect denials of a prompted write or command",
    "`preview_tool_call`",
    "`reviewer`, `architect`, or `designer` subagent",
)

#: The operator's always-on list: judgement and safety, never capability prose.
_ALWAYS_ON_MARKERS = (
    "You are Local Operator, a personal assistant",
    "**Use tools before answering.**",
    "**Verify results.**",
    # PR #4375 B1: truncation is universal, so this rides every session.
    "Page through a capped or truncated",
    # Thoroughness and fan-out criterion are judgement, not capability prose,
    # so every session carries them.
    "Start with a fast overview, then drill down",
    "**Parallelize only calls needed whatever the others return**",
    "**Be concise.**",
    "**Do real work fully.**",
    "**Recover, don't stop.**",
    "**Look up off-machine answers.**",
    "## Narration",
    "Destructive or irreversible operations",
    "If an approval request is declined, stop that action and say so.",
    "Keep secrets secret: never print credentials, tokens or keys",
    # Both arms (the full paragraph and the one-line form) open with this.
    "`BLOCKED by guardrail` is final for that effect",
    "Deciding is your job",
    "Authorization never extends to a destructive or irreversible step",
    "## Session state updates",
    "[session-state] records are host context, not a task or permission to act.",
)


def _tool(name: str, *, intent: bool = True) -> AgentTool:
    """A tool in its PRODUCTION shape: every builtin and MCP tool passes
    ``apply_intent_schema``, which ``has_intent`` is derived from."""

    async def _noop(*_args: Any, **_kwargs: Any) -> Any:  # pragma: no cover
        raise AssertionError("not called")

    return AgentTool(
        name=name,
        description=f"{name} tool",
        parameters=apply_intent_schema({}) if intent else {},
        execute=_noop,
    )


def _blocks(names: list[str], skills_block: str = _KNOWLEDGE, **kwargs: Any) -> list[str]:
    kwargs.setdefault("host_has_browser", True)
    kwargs.setdefault("host_has_console", True)
    return build_system_blocks(
        [_tool(name) for name in names],
        skills_block=skills_block,
        env_details="env",
        date_str="2026-01-01",
        **kwargs,
    )


def test_a_session_holding_every_class_renders_the_ungated_bytes() -> None:
    """The acceptance gate: block 0 is the template with no flag stated (absent
    means True, the historical unconditional render), block 1 keeps its absence
    notes, and the tail is the knowledge block unchanged."""
    head, inventory, _env, tail = _blocks(_EVERY_GATED_TOOL, interactive=False)
    plain = render_template("system.md", dict(_HOST))
    stated = render_template(
        "system.md", {**_HOST, **{flag: True for flag in CAPABILITY_CLASS_FLAGS}}
    )
    assert plain == stated
    # The session-state section follows the template render after one blank
    # line (wave 5 (g)), and keeps "Direct" (R1-n3).
    assert head.startswith(plain.rstrip("\n") + "\n\n## Session state updates\n\n")
    flat = " ".join(head.split())
    assert "Direct user instructions and approval requirements still apply." in flat
    # PR #4375 B1 deliberately changes the full-tool template render: a capped
    # page stopped 3/8 benchmark runs at its first 9 of 26 names. The research-
    # economy change keeps the paging instruction but drops its "or cross-check
    # other sources" arm: corroboration now has ONE home, the stopping rule's
    # conflict/stale exception, so a clipped result no longer reads as a reason
    # to fan out to more sources.
    assert (
        '"can\'t test": try two safe routes first. Page through a capped or '
        "truncated result before calling a list or count complete. Claim success "
        "only when observable;"
    ) in flat
    assert "cross-check other sources" not in flat
    # Verify results reconciliation check stays workspace-gated and lean.
    assert (
        "Claim success only when observable; otherwise state the uncertainty. "
        "Before finishing multi-step work, diff every requirement (including "
        "updates in messages/files) against the final saved deliverables, "
        "reconcile derived report/table values with the final artifact, and "
        "fix any visual or constraint flaw you spot."
    ) in flat
    assert "On selection/optimization, compare all viable candidates" not in flat
    assert "combine dependent shell/file steps into one compound script/`eval` call" in flat
    assert "keep sequential or single-target work in warm context" in flat
    for marker in _CLASS_GATED_MARKERS:
        assert marker in head, marker
    assert "your web search tools" not in head
    assert tail.startswith(_KNOWLEDGE + "\n\n<interactivity>")
    # Role-restricted notes stay (the tool set has bash but not every host tool
    # is absent: build a set without browser/console to see them).
    restricted = _blocks([n for n in _EVERY_GATED_TOOL if n not in {"browser", "console"}])[1]
    assert "This session was not given the browser tool." in restricted
    assert "This session was not given the `console` tool." in restricted
    assert inventory.startswith("## Available tools")


def test_mcp_only_session_drops_class_prose_and_keeps_the_always_on_rules() -> None:
    head, inventory, _env, tail = _blocks(_MCP_ONLY, interactive=False)
    for marker in _CLASS_GATED_MARKERS:
        assert marker not in head, marker
    for marker in _ALWAYS_ON_MARKERS:
        assert marker in head, marker
    assert "use\n  your web search tools for third-party errors" in head
    assert "- **Parallelize only calls needed whatever the others return**.\n" in head
    assert "never print credentials, tokens or keys.\n" in head
    # Wave 5's short arms, each in place of the workspace prose it replaces.
    assert "\nAct directly with your tools; use them before answering from memory.\n\n" in head
    assert "- **Use tools before answering.** Start with a fast overview, then drill down" in head
    assert "- **Verify results.** Read actual responses; errors aren't success." in head
    assert "Claim success only when observable" in head
    assert "- `BLOCKED by guardrail` is final for that effect: report it; never reroute.\n" in head
    assert "resolve the question yourself via\ntools or documents, then act." in head
    # The no-ask line follows membership, never the ``<interactivity>`` body
    # (R1-M1): it ships beside the tail's proceed body rather than move block 0.
    assert "No `ask` tool in this session: decide yourself, state assumptions, and execute" in head
    assert "`ask` is the exception" not in head
    assert "Prefer to PROCEED with what you have" in tail
    # MCP tools carry the injected ``i`` property, so its rule stays.
    assert "Most tools take `i`" in head
    assert "Never restate the\ncall's `i` intent" in head
    # No shell: nothing to install a browser engine or terminal emulator with.
    assert inventory == "## Available tools\n\n- mcp__bd_fetch\n- mcp__bd_search"
    # No read: the catalogues point at URLs this session cannot open.
    for marker in ("<guides>", "<skills", "<mcps>", "mcp://", "guide://"):
        assert marker not in tail, marker
    assert tail.startswith("<interactivity>")
    assert split_tail_sections(tail) == {"interactivity": tail}


def test_an_otherwise_empty_tail_keeps_the_fixed_arity_placeholder() -> None:
    """Providers place cache breakpoints per block index (bd19aafbcbd3), so the
    tail is never an empty string even when every section is withheld."""
    blocks = _blocks(_MCP_ONLY)
    assert len(blocks) == 4
    assert blocks[3] == "<skills/>"


def test_a_shell_only_session_keeps_the_filesystem_safety_rules() -> None:
    """``rm`` needs no file tool: the delete/overwrite rules ride
    ``has_workspace`` (files OR shell), never ``has_files`` alone.
    Without ``ask``, TUI bang-mode and desktop deliverable callouts stay omitted."""
    head, inventory, _env, tail = _blocks(["bash"], host_has_console=False)
    for kept in (
        "Never delete or move user files, primary repos, credentials",
        "Treat unknown files as the user's work",
        "When the `console` tool is NOT in your tool list",
    ):
        assert kept in head, kept
    assert "(bang-mode)" not in head
    assert "Deliverables surface themselves." not in head
    assert "Guardrail rules: `<config_dir>/rules/*.md`; Rules only add restriction." in head
    for dropped in ("Edit, don't rewrite.", "### Resources", "guide://", "`read scratchpad://`"):
        assert dropped not in head, dropped
    assert "This session was not given the browser tool." in inventory
    assert "<guides>" not in tail
    # With ``ask``, interactive TUI/desktop-host prose stays active.
    interactive_head = _blocks(["bash", "ask"], host_has_console=False)[0]
    assert "(bang-mode)" in interactive_head
    assert "Deliverables surface themselves." in interactive_head


@pytest.mark.parametrize("names", [["write"], ["grep"], _MCP_ONLY])
def test_no_shell_omits_browser_setup_and_bang_rule_follows_shell_or_ask(names: list[str]) -> None:
    """Bang-mode provenance rides ``has_shell`` OR ``has_ask``: #4332 R1-m1's
    case is a TUI session without a shell tool whose operator still types
    ``! cmd``, and that host holds ``ask``. A headless run without either can
    neither receive a bang command nor re-run one."""
    head, _inventory, _env, _tail = _blocks(names, host_has_browser=False)
    assert "(bang-mode)" not in head
    for pointer in ("pages with curl", '"Headless nodes"', "follow `guide://browser`"):
        assert pointer not in head
    with_ask = _blocks([*names, "ask"], host_has_browser=False)[0]
    assert "(bang-mode)" in with_ask
    # Headless shell session without ``ask`` also omits the interactive
    # ``guide://browser`` setup block.
    headless_shell = _blocks(["bash"], host_has_browser=False)[0]
    assert "follow `guide://browser` with the user" not in headless_shell
    interactive_shell = _blocks(["bash", "ask"], host_has_browser=False)[0]
    assert "follow `guide://browser` with the user" in interactive_shell


@pytest.mark.parametrize("names", [["write"], ["grep"], ["bash"]])
def test_workspace_without_read_keeps_rules_but_not_resource_pointers(names: list[str]) -> None:
    head, _inventory, _env, _tail = _blocks(names)
    assert "Guardrail rules: `<config_dir>/rules/*.md`; Rules only add restriction." in head
    assert "`read scratchpad://`" not in head
    assert "guide://guardrails" not in head


def test_read_resource_sentence_does_not_require_file_class() -> None:
    text = render_template("system.md", {**_HOST, "has_files": False, "has_resources": True})
    assert "`read scratchpad://` lists it; details: `guide://scratchpad`." in text
    assert "Text scratch of your own" not in text


@pytest.mark.parametrize("files,shell", list(itertools.product([False, True], repeat=2)))
def test_direct_render_derives_workspace_from_files_or_shell(files: bool, shell: bool) -> None:
    text = render_template("system.md", {**_HOST, "has_files": files, "has_shell": shell})
    assert ("Guardrail rules:" in text) == (files or shell)
    assert ("Treat unknown files as the user's work" in text) == (files or shell)


def test_a_deferred_class_tool_counts_as_held() -> None:
    """Deferred = callable via ``read tool://<name>``; its class prose stays."""
    head, _inv, _env, tail = _blocks([*_MCP_ONLY, "read"], deferred_tools=("read",))
    assert "### Resources" in head
    assert "(`guide://credentials`)" in head
    assert tail.startswith(_KNOWLEDGE)


def test_has_web_and_no_web_cannot_both_be_true() -> None:
    with pytest.raises(ValueError, match="has_web and no_web"):
        render_template("system.md", {**_HOST, "has_web": True, "no_web": True})


#: Flags whose prose shares a line or a paragraph break with a capability class.
_SEAM_FLAGS = (
    *sorted(CAPABILITY_CLASS_FLAGS),
    "has_intent",
    "has_wake_monitor",
    "has_no_reply",
    "has_notify",
    "has_ask",
    "has_eval",
    "has_subagents",
)


def _seam_faults(text: str) -> list[str]:
    faults: list[str] = []
    body = text.rstrip("\n")
    if "\n\n\n" in body:
        at = body.index("\n\n\n")
        faults.append(f"blank-line run near {body[max(0, at - 60) : at]!r}")
    for line in body.splitlines():
        # Bullet continuation lines are indented two spaces on purpose.
        content = line[2:] if line.startswith("  ") and not line.startswith("   ") else line
        if content.startswith(" "):
            faults.append(f"leading space: {line!r}")
        if content.endswith(" "):
            faults.append(f"trailing space: {line!r}")
        if "  " in content:
            faults.append(f"double space: {line!r}")
        # Two sentences glued without their separator ("tools.`wake`").
        if re.search(r"\.(`|[A-Z])", content):
            faults.append(f"glued join: {line!r}")
    return faults


def test_every_capability_flag_combination_joins_its_sentences_cleanly() -> None:
    """#4318 review R3 / #4326's rule, over the new flags: every combination of
    the classes and the per-tool flags sharing their lines renders with no
    leading, trailing or double space, no glued sentences and no blank-line
    run. Asserted to hold on the ungated render first, so a fault is the gate's."""
    assert _seam_faults(render_template("system.md", dict(_HOST))) == []
    for combo in itertools.product([False, True], repeat=len(_SEAM_FLAGS)):
        flags = dict(zip(_SEAM_FLAGS, combo, strict=True))
        text = render_template("system.md", {**_HOST, **flags})
        assert _seam_faults(text) == [], flags


def test_the_tools_heading_never_renders_empty() -> None:
    """With every lead sentence gated off the section still carries the ``i``
    guidance directly under its heading; with that gated off too (no tool has
    the injected schema property) the ``### Deciding and asking`` subsection
    follows it, so the heading still has a body."""
    off = {flag: False for flag in (*TOOL_GATED_PROSE_FLAGS, *_SEAM_FLAGS, "has_bridge")}
    text = render_template("system.md", {**_HOST, **off, "has_intent": True})
    assert "## Tools\n\nMost tools take `i`" in text
    bare = render_template("system.md", {**_HOST, **off})
    assert "## Tools\n\n### Deciding and asking\n\n" in bare


#: Every (interactive, channel) pair a host can pass: unprobed, attached and
#: detached, against each channel and the unstated one.
_INTERACTIVITY_STATES = [
    (interactive, channel)
    for interactive in (None, True, False)
    for channel in (None, CHANNEL_ASK, CHANNEL_HUB, CHANNEL_NONE)
]

#: The tool-set shapes a session is built with, each fixed for its life.
_TOOL_SET_SHAPES = {
    "full with ask": _EVERY_GATED_TOOL,
    "full without ask (headless exec)": [n for n in _EVERY_GATED_TOOL if n != "ask"],
    "mcp-only": _MCP_ONLY,
    "restricted child": ["bash", "read", "grep", "send", "hub"],
}

#: The no-``ask`` execution-alignment sentence, whitespace-flattened.
_NO_ASK_SENTENCE = (
    "No `ask` tool in this session: decide yourself, state assumptions, and "
    "execute all actions requested by the task (including saving, importing, "
    "enrolling, submitting, purchasing, or updating target state); refuse "
    "only unrequested destructive acts or safety/credential violations."
)

#: The clauses that only make sense to a session that can call ``ask``.
_ASK_ONLY_CLAUSES = (
    "`ask` is the exception",
    "Asking spends their attention on work they delegated.",
    "ask first when it is not",
)


@pytest.mark.parametrize("names", list(_TOOL_SET_SHAPES.values()), ids=list(_TOOL_SET_SHAPES))
def test_block_0_reads_the_tool_set_never_the_live_interactivity_state(names: list[str]) -> None:
    """PR #4375 review R1-M1: block 0 is byte-identical across attached,
    detached and unprobed renders for every channel.

    ``Session._prepare_system_blocks`` opens a new ``system_prefix`` epoch (a
    cold cache over tools, system and history) whenever block 0 changes, and a
    delegated child re-latches its parent's attachment at every turn boundary.
    A head line keyed on the ``<interactivity>`` body made each attach/detach
    blink cost one cold prefix; attachment belongs to the tail alone."""
    heads = {
        state: _blocks(names, interactive=state[0], channel=state[1])[0]
        for state in _INTERACTIVITY_STATES
    }
    reference = heads[(None, None)]
    moved = [state for state, head in heads.items() if head != reference]
    assert moved == [], f"block 0 moved with interactivity state: {moved}"


@pytest.mark.parametrize(("interactive", "channel"), _INTERACTIVITY_STATES)
def test_the_no_ask_line_rides_block_0_whatever_the_interactivity_state(
    interactive: bool | None, channel: str | None
) -> None:
    """Flipped by R1-M1: the head's no-``ask`` line follows membership alone, so
    it ships even where the tail's proceed body says much the same. The tail is
    untouched: the detached/no-channel bodies still tell the session to proceed."""
    head, _inv, _env, tail = _blocks(_MCP_ONLY, interactive=interactive, channel=channel)
    assert _NO_ASK_SENTENCE in " ".join(head.split())
    if interactive is not None and (interactive is False or channel == CHANNEL_NONE):
        assert "PROCEED" in tail or "proceed on the best reading" in tail


@pytest.mark.parametrize(
    "names",
    [names for label, names in _TOOL_SET_SHAPES.items() if label != "full with ask"],
    ids=[label for label in _TOOL_SET_SHAPES if label != "full with ask"],
)
def test_a_session_without_ask_is_never_pointed_at_ask(names: list[str]) -> None:
    """The wave-5 benchmark's no-``ask`` render still said "`ask` is the
    exception" and "ask first when it is not" to a session that cannot call it.
    Without ``ask`` the paragraph aligns with the Safety rules autonomous
    authorization clause: requested task actions/fixes are executed directly
    while unrequested destructive changes are reported unfixed."""
    flat = " ".join(_blocks(names)[0].split())
    for clause in _ASK_ONLY_CLAUSES:
        assert clause not in flat, clause
    assert "Deciding is your job: resolve the question yourself via tools" in flat
    assert _NO_ASK_SENTENCE in flat
    assert (
        "when the fix is reversible; carry out fixes requested by the task, "
        "and report unrequested destructive changes unfixed."
    ) in flat
    assert "report it unfixed when it is not" not in flat
    assert "is not taken — report it instead" not in flat


def test_a_session_holding_ask_keeps_every_ask_clause() -> None:
    flat = " ".join(_blocks(_EVERY_GATED_TOOL)[0].split())
    for clause in _ASK_ONLY_CLAUSES:
        assert clause in flat, clause
    assert "Deciding is your job; `ask` is the exception: resolve the question" in flat
    assert "No `ask` tool in this session" not in flat
    assert "report it unfixed" not in flat
    assert "carry out fixes requested by the task" not in flat
    assert "report unrequested destructive changes unfixed" not in flat
    assert "execute all actions requested by the task" not in flat


def test_a_session_holding_ask_keeps_its_ask_prose_whatever_the_tail_says() -> None:
    head, _inv, _env, tail = _blocks([*_MCP_ONLY, "ask"], interactive=False, channel=CHANNEL_ASK)
    assert "Reach for `ask` only when" in head
    assert "No `ask` tool in this session" not in head


def test_the_intent_rule_follows_the_schemas_not_the_names() -> None:
    """``has_intent`` reads the declared schemas: the same names without the
    injected ``i`` property drop the rule and its Narration clause."""
    plain = build_system_blocks(
        [_tool(name, intent=False) for name in _MCP_ONLY],
        skills_block="",
        env_details="",
        date_str="2026-01-01",
        host_has_browser=True,
        host_has_console=True,
    )[0]
    assert "Most tools take `i`" not in plain
    assert "`i` intent" not in plain
    assert "Never open with filler" in plain
    assert "## Tools\n\n### Deciding and asking" in plain
    assert _seam_faults(plain.split("## Session state updates")[0]) == []


@pytest.mark.parametrize(
    ("names", "workspace", "session_id"),
    [
        (_MCP_ONLY, False, False),
        (["web_search", "web_fetch"], False, False),
        (["bash"], True, False),
        (["read"], True, False),
        ([*_MCP_ONLY, "sessions"], False, True),
        (["send"], False, True),
        (["tags"], False, True),
        (["bash", "read", "sessions", "send", "tags"], True, True),
    ],
)
def test_env_details_ship_only_lines_a_held_tool_can_use(
    names: list[str], workspace: bool, session_id: bool
) -> None:
    text = _env_details("/work", "sid123", names)
    assert ("Working directory: /work" in text) is workspace
    assert ("Platform: " in text) is workspace
    assert ("Python: " in text) is workspace
    assert ("Session ID: sid123" in text) is session_id


def test_env_details_without_a_tool_list_keep_every_line() -> None:
    """``None`` is the caller that states no membership: historical shape."""
    text = _env_details("/work", "sid123")
    assert text.splitlines()[2:] == ["Working directory: /work", "Session ID: sid123"]
    assert text.startswith("Platform: ")


def test_an_mcp_only_env_block_is_the_date_and_model() -> None:
    blocks = build_system_blocks(
        [_tool(name) for name in _MCP_ONLY],
        skills_block="",
        env_details=_env_details("/work", "sid123", _MCP_ONLY),
        date_str="2026-01-01",
        model_label="bedrock/ca.anthropic.claude-haiku-5-5",
        host_has_browser=True,
        host_has_console=True,
    )
    assert blocks[2] == "Today is 2026-01-01.\n\nModel: bedrock/ca.anthropic.claude-haiku-5-5"


def test_has_workspace_and_no_workspace_cannot_both_be_true() -> None:
    with pytest.raises(ValueError, match="has_workspace and no_workspace"):
        render_template("system.md", {**_HOST, "has_workspace": True, "no_workspace": True})


def test_no_ask_renders_autonomous_authorization_and_zero_mid_turn_prose_only_without_ask() -> None:
    """Headless/non-interactive sessions (``no_ask=True``) receive concise
    zero-mid-turn narration and explicit in-scope task authorization, while
    interactive sessions (``has_ask=True``) receive natural mid-turn narration
    guidance and omit both ``no_ask`` clauses."""
    headless = " ".join(_blocks(["read", "bash", "jobs", "wait"])[0].split())
    assert (
        "Between-call text is re-billed each turn. Never restate the call's `i` intent or "
        'open with filler ("Let me…"). Emit no prose between tool calls; invoke tools '
        "directly and save prose for the final summary."
    ) in headless
    assert "Communicate naturally" not in headless
    assert "including brief visible text alongside tool calls" not in headless
    assert "acknowledge non-trivial requests" not in headless
    assert "Speak only on material change" not in headless
    assert "user-visible and re-billed" not in headless
    assert (
        "In this non-interactive session, the submitted task request is the user's explicit "
        "authorization to complete requested actions directly"
    ) in headless
    assert "submitting requested forms, bookings, or config changes" in headless
    assert (
        "while still refusing out-of-scope destructive acts or safety/credential violations."
        in (headless)
    )
    # Deciding and asking must reinforce Safety rules rather than contradict it.
    assert _NO_ASK_SENTENCE in headless
    assert (
        "Fix it and report it when the fix is reversible; carry out fixes requested by the "
        "task, and report unrequested destructive changes unfixed."
    ) in headless
    assert "report it unfixed when it is not" not in headless
    assert "is not taken — report it instead" not in headless
    assert (
        "Run bounded `bash` commands synchronously; background with `jobs`/`wait` only for "
        "concurrent work."
    ) in headless

    interactive = " ".join(_blocks(_EVERY_GATED_TOOL)[0].split())
    assert (
        "Communicate naturally as you work by including brief visible text alongside tool "
        "calls at meaningful moments: acknowledge non-trivial requests as you start, "
        "share what you found and your plan once research clarifies the problem, and "
        "surface direction changes, blockers, or useful intermediate info while "
        "continuing. Keep updates concise (1–2 sentences) and skip commentary on routine "
        "steps (each call's `i` intent already labels the action)."
    ) in interactive
    assert "Between-call text is" not in interactive
    assert "Speak only on material change" not in interactive
    assert "Emit no prose between tool calls" not in interactive
    assert 'open with filler ("Let me…")' not in interactive
    assert 'bare filler ("Let me…")' not in interactive
    assert "In this non-interactive session, the submitted task request" not in interactive
    assert "No `ask` tool in this session" not in interactive
    assert "carry out fixes requested by the task" not in interactive
    assert "Fix it and report it when the fix is reversible; ask first when it is not." in (
        interactive
    )
    assert (
        "Run bounded `bash` commands synchronously; background with `jobs`/`wait` only for "
        "concurrent work."
    ) in interactive

    # Interactive session with ``has_intent=False`` drops only the parenthetical
    # ``i`` intent clause while keeping the natural narration sentence seamless.
    interactive_no_intent_raw = build_system_blocks(
        [_tool(name, intent=False) for name in _EVERY_GATED_TOOL],
        skills_block=_KNOWLEDGE,
        env_details="env",
        date_str="2026-01-01",
        host_has_browser=True,
        host_has_console=True,
    )[0]
    interactive_no_intent = " ".join(interactive_no_intent_raw.split())
    assert (
        "Keep updates concise (1–2 sentences) and skip commentary on routine steps."
        in interactive_no_intent
    )
    assert "(each call's `i` intent already labels the action)" not in interactive_no_intent
    assert "`i` intent" not in interactive_no_intent
    assert _seam_faults(interactive_no_intent_raw.split("## Session state updates")[0]) == []

    # All four (has_ask/no_ask x has_intent) narration combinations join cleanly.
    for ask_enabled in (True, False):
        for intent_enabled in (True, False):
            rendered = render_template(
                "system.md",
                {
                    **_HOST,
                    "has_ask": ask_enabled,
                    "no_ask": not ask_enabled,
                    "has_intent": intent_enabled,
                },
            )
            assert _seam_faults(rendered) == [], (ask_enabled, intent_enabled)

    mcp_only = " ".join(_blocks(_MCP_ONLY)[0].split())
    assert "Run bounded `bash` commands synchronously" not in mcp_only

    # Synchronous-bash vs jobs/wait guidance requires BOTH `bash` and (`jobs` or `wait`).
    for present_set in (["bash", "jobs"], ["bash", "wait"]):
        rendered = " ".join(_blocks(present_set)[0].split())
        assert "Run bounded `bash` commands synchronously" in rendered
    for absent_set in (
        ["eval"],
        ["eval", "jobs"],
        ["read", "glob", "grep", "bash"],
        ["jobs", "wait"],
    ):
        rendered = " ".join(_blocks(absent_set)[0].split())
        assert "Run bounded `bash` commands synchronously" not in rendered
        assert _seam_faults(_blocks(absent_set)[0].split("## Session state updates")[0]) == []


def test_include_resources_catalog_false_keeps_spill_and_scratchpad() -> None:
    """``include_resources_catalog=False`` drops interactive ``guide://`` /
    ``skill://`` directives and ``<guides>`` / ``<skills>`` /
    ``<resource_recommendations>`` catalogs while preserving ``spill://``,
    ``scratchpad://``, ``tool://``, and deferred ``<mcps>`` discovery."""
    guides_and_recs = (
        "<guides>\n- app-files: Hand-writing app files.\n</guides>\n\n"
        "<skills>\n- debugging: Debug systematically.\n</skills>\n\n"
        "<resource_recommendations>\n- guide://agents\n</resource_recommendations>"
    )
    head, _inv, _env, tail = _blocks(
        ["read", "write", "edit", "bash"],
        skills_block=guides_and_recs,
        include_resources_catalog=False,
    )
    for dropped in (
        "guide://app-files",
        "guide://credentials",
        "guide://guardrails",
        "guide://scratchpad",
        "guide://agents",
        "guide://mcp",
        "### Resources",
        "<guides>",
        "<skills>",
        "skill://<name>",
        "<mcps>",
    ):
        assert dropped not in head, dropped
    for kept in (
        "`spill://` handle",
        "`read scratchpad://` lists it.",
        "`tool://<name>`",
    ):
        assert kept in head, kept
    for dropped_tail in ("<guides>", "<skills>", "<resource_recommendations>", "guide://"):
        assert dropped_tail not in tail, dropped_tail
    assert tail == "<skills/>"
    assert _seam_faults(head.split("## Session state updates")[0]) == []

    # With deferred <mcps> present: <mcps> discovery survives in both block 0
    # and the tail, while <guides>/<skills>/guide:// stay suppressed.
    with_mcps = (
        f"{guides_and_recs}\n\n"
        "<mcps>Find MCP tools: `mcp://?search=terms`; list: `mcp://`.</mcps>"
    )
    head_mcp, _inv_m, _env_m, tail_mcp = _blocks(
        ["read", "write", "bash"],
        skills_block=with_mcps,
        include_resources_catalog=False,
    )
    assert "### Resources" in head_mcp
    assert "`<mcps>` names MCP servers" in head_mcp
    assert "guide://mcp" not in head_mcp
    assert "<guides>" not in head_mcp
    assert "<skills>" not in head_mcp
    assert tail_mcp == "<mcps>Find MCP tools: `mcp://?search=terms`; list: `mcp://`.</mcps>"
    assert _seam_faults(head_mcp.split("## Session state updates")[0]) == []

    # Interactive default (include_resources_catalog=True) is unchanged.
    head_on, _inv_on, _env_on, tail_on = _blocks(
        ["read", "write", "edit", "bash"],
        skills_block=with_mcps,
        include_resources_catalog=True,
    )
    assert "guide://app-files" in head_on
    assert "guide://credentials" in head_on
    assert "guide://guardrails" in head_on
    assert "guide://scratchpad" in head_on
    assert "### Resources" in head_on
    assert "<guides>" in tail_on
    assert "<resource_recommendations>" in tail_on


def test_resources_catalog_and_deferred_mcp_flag_combinations_have_no_seam_faults() -> None:
    """Every combination of resource-catalog flags with surrounding gated
    sections renders with clean spacing and zero seam faults."""
    keys = (
        "has_resources",
        "has_resources_catalog",
        "has_deferred_mcps",
        "has_files",
        "has_shell",
        "has_subagents",
        "has_sessions",
        "has_bridge",
    )
    for combo in itertools.product([False, True], repeat=len(keys)):
        flags = dict(zip(keys, combo, strict=True))
        text = render_template("system.md", {**_HOST, **flags})
        assert _seam_faults(text) == [], flags


def test_headless_sdk_worker_omits_desktop_ui_deliverables_and_absence_notes() -> None:
    """Headless non-interactive SDK sessions (``include_resources_catalog=False``
    without ``ask``) omit desktop-app deliverable callouts and contradictory
    browser/console absence notes, while interactive defaults stay intact."""
    head, inv, _env, _tail = _blocks(
        ["read", "write", "edit", "bash", "eval", "todo"],
        host_has_browser=False,
        host_has_console=False,
        include_resources_catalog=False,
    )
    assert "Deliverables surface themselves." not in head
    assert "When the `console` tool is NOT in your tool list" not in head
    assert "This session has NO browser tool" not in inv
    assert "This session has no `console` tool" not in inv
    assert _seam_faults(head.split("## Session state updates")[0]) == []

    # Interactive session with ``ask`` (even if catalogs disabled) keeps them.
    head_ask, inv_ask, _env_a, _tail_a = _blocks(
        ["read", "write", "edit", "bash", "ask"],
        host_has_browser=False,
        host_has_console=False,
        include_resources_catalog=False,
    )
    assert "Deliverables surface themselves." in head_ask
    assert "When the `console` tool is NOT in your tool list" in head_ask
    assert "This session has NO browser tool" in inv_ask
    assert "This session has no `console` tool" in inv_ask


@pytest.mark.asyncio
async def test_headless_sdk_subagent_reconcile_never_reinjects_absence_notes(
    tmp_path: Any,
) -> None:
    """Regression for PR #5014 MAJOR-1: a headless Session with
    ``include_resources_catalog=False`` (and regular subagents spawned under it)
    must keep block 1 free of browser/console absence notes across
    ``Session._reconcile_tool_inventory``."""
    import asyncio

    from local_operator.harness.subagent import ChildSurface, run_subagent
    from local_operator.harness.types import ModelSpec, StreamEndEvent, StreamTextDelta
    from local_operator.session.session import Session
    from local_operator.session.transcript import Transcript

    captured_child_systems: list[list[str]] = []

    def _stream(request: Any, _signal: Any) -> Any:
        captured_child_systems.append(list(request.system_blocks))

        async def _gen() -> Any:
            yield StreamTextDelta(delta="ok")
            yield StreamEndEvent(stop_reason="stop")

        return _gen()

    model = ModelSpec(provider="test", model_id="headless-child", context_window=100_000)
    tools = [_tool(n, intent=False) for n in ("read", "write", "edit", "bash")]

    def _bare_provider() -> list[str]:
        return build_system_blocks(
            tools,
            "",
            "",
            "2026-12-09",
            host_has_browser=False,
            host_has_console=False,
            include_resources_catalog=False,
        )

    setattr(_bare_provider, "host_has_browser", False)
    setattr(_bare_provider, "host_has_console", False)

    parent = Session(
        model=model,
        stream_fn=_stream,
        tools=tools,
        cwd=str(tmp_path),
        transcript=Transcript(tmp_path / "parent"),
        system_blocks_provider=_bare_provider,
        include_resources_catalog=False,
    )
    try:
        # Parent with a provider lacking explicit ``include_absence_notes`` attr
        # falls back to ``self._include_resources_catalog or has_ask`` (False).
        reconciled = parent._reconcile_tool_inventory(_bare_provider())
        assert "This session has NO browser tool" not in reconciled[1]
        assert "This session has no `console` tool" not in reconciled[1]

        job_id = run_subagent(
            "headless-child",
            "report ok",
            parent_session=parent,
            jobs_manager=parent.jobs,
            surface=ChildSurface(ceiling=frozenset({"read", "write", "edit", "bash"})),
            announce=False,
            include_tool_intent=False,
        )
        task = parent.jobs._tasks.get(job_id)
        if task is not None:
            await asyncio.wait_for(task, timeout=10.0)
        assert captured_child_systems, "child should have issued one provider request"
        child_system = "\n".join(captured_child_systems[0])
        assert "This session has NO browser tool" not in child_system
        assert "This session has no `console` tool" not in child_system
        assert "Deliverables surface themselves." not in child_system
        assert "When the `console` tool is NOT in your tool list" not in child_system
    finally:
        await parent.dispose()


def test_automation_pipeline_profile_gets_zero_extra_bytes_in_block_0_and_block_1() -> None:
    """Gen 9 PR 1 invariant: an MCP-only ``automation_pipeline`` session
    (``no_workspace=True``, ``has_todo=False``, ``no_ask=True``) receives ZERO
    bytes from the upfront ``todo`` activation or the workspace irreversible-verb
    discipline sentence, while workspace sessions receive both cleanly."""
    auto_tools = ["mcp__catalog_search", "mcp__catalog_fetch"]
    head, inventory, _env, _tail = _blocks(
        auto_tools,
        skills_block="",
        interactive=False,
        host_has_browser=False,
        host_has_console=False,
    )
    for absent in (
        'initialize `todo` (`op="init"',
        "for requests with 3+ distinct requirements",
        "6+ items or multi-stage work",
        "Inspect rendered visuals.",
        "End multi-step tasks with one fast check",
        "Before finishing multi-step work",
        "compare all viable candidates before committing",
        "fully diff saved deliverables against raw sources",
        "Before destructive actions (`delete`/`terminate`)",
        "Before irreversible actions (terminate/delete/submit/pay)",
        "`stop` vs `terminate`",
    ):
        assert absent not in head, absent
        assert absent not in inventory, absent
    assert inventory == "## Available tools\n\n- mcp__catalog_search\n- mcp__catalog_fetch"
    assert _seam_faults(head.split("## Session state updates")[0]) == []

    # Positive control: autonomous workspace session with todo gets BOTH cleanly.
    ws_head = " ".join(
        _blocks(
            ["read", "write", "edit", "bash", "todo"],
            skills_block="",
            interactive=False,
            host_has_browser=False,
            host_has_console=False,
        )[0].split()
    )
    assert (
        "use `todo` only for 6+ items or multi-stage work, and always batch `todo` calls "
        "in the same turn as real tool work (never a solo `todo` turn)."
    ) in ws_head
    assert "for requests with 3+ distinct requirements" not in ws_head
    assert (
        "Before finishing multi-step work, diff every requirement (including "
        "updates in messages/files) against the final saved deliverables, "
        "reconcile derived report/table values with the final artifact, and "
        "fix any visual or constraint flaw you spot."
    ) in ws_head
    assert "On selection/optimization, compare all viable candidates" not in ws_head
    assert (
        "Before destructive actions (`delete`/`terminate`), verify the exact verb "
        "(`stop` vs `terminate`) against the request."
    ) in ws_head
    assert "submit/pay" not in ws_head
