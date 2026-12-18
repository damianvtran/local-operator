"""``local_operator.sdk`` — same machinery, explicit roots, additive surface.

What these tests defend, in the order the task names it:

* **It is the same machinery, not a parallel one.** ``open_session`` builds
  through ``session_factory.create_session``; the tool surface it reaches is
  compared against ``tools.registry.create_tools`` for the same allow-list;
  the event stream is driven by a real turn through the mock provider
  (``hosting="test"``), not by a stub loop. The import guard keeps the engine
  off ``local_operator.sdk``'s own import graph (function-local discipline).
* **Isolation is explicit and default-safe.** The scoping test proves the
  ambient environment is overridden and restored; the tripwire tests prove the
  uid-default roots and an un-redirected cache are refused by default; the
  spawn test proves the child environment is built from ``SessionRoots`` (HOME,
  the two overrides, ``CMUX_*``/``LOP_*`` stripped) rather than inherited.
* **PR 1 is additive.** The pinned-surface test fixes ``__all__`` and the four
  public signatures; nothing here touches exec/TUI/mobile/server code paths —
  the surface is exercised only through the SDK's own entry points.

Fixtures use ``tmp_path`` roots with ``allow_volatile=True``: pytest's tmp_path
lives under ``$TMPDIR``, which the durable rule refuses by design, and the
refusal itself is covered in ``tests/unit/session/test_spec.py``. Every test
that expects construction gives the session a scratch ``HOME`` the way a
launchd episode does, so the cache check passes the honest way.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest

from local_operator import sdk
from local_operator.config import ConfigManager as _RealConfigManager
from local_operator.session.spec import (
    ApprovalPolicy,
    SessionIsolationError,
    SessionRoots,
    SessionSpec,
    SessionSpecError,
)

REPO = Path(__file__).resolve().parents[2]

_PROBE = """
import json, importlib, sys
importlib.import_module(sys.argv[1])
print(json.dumps(sorted(sys.modules)))
"""


def _imported_modules(target: str) -> set[str]:
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE, target],
        capture_output=True,
        text=True,
        cwd=str(REPO),
    )
    assert proc.returncode == 0, f"importing {target} failed:\n{proc.stderr[-3000:]}"
    return set(json.loads(proc.stdout.strip().splitlines()[-1]))


@pytest.fixture
def scratch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SessionRoots:
    """A scratch home in the shape the isolation contract expects.

    ``HOME`` is redirected (the reliable method — a cache built from the real
    home is refused by the tripwire otherwise), the config dir lives under the
    scratch home, and a DECOY ambient root is exported so the scoping test can
    prove the SDK overrides it rather than agreeing with it.

    The agent-shell markers are stripped here because this shell carries them
    (the harness sets them on every agent-run command) and the ordinary caller
    path is what most tests exercise; the guard tests set them back, which is
    where the refusal belongs.
    """
    from local_operator import agent_shell

    home = tmp_path / "home"
    root = home / ".local-operator"
    agent_home = home / "local-operator-home"
    work = home / "work"
    for directory in (root, agent_home, work):
        directory.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "decoy-config"))
    monkeypatch.setenv("LOCAL_OPERATOR_HOME", str(tmp_path / "decoy-home"))
    monkeypatch.delenv(agent_shell.AGENT_SHELL_ENV, raising=False)
    monkeypatch.delenv(agent_shell.MAY_DELEGATE_ENV, raising=False)
    monkeypatch.delenv(agent_shell.ALLOW_NESTED_SESSION_ENV, raising=False)
    return SessionRoots(config_dir=root, agent_home=agent_home, cwd=work, allow_volatile=True)


def _mock_spec(**overrides: Any) -> SessionSpec:
    values: dict[str, Any] = {"hosting": "test", "model": "mock"}
    values.update(overrides)
    return SessionSpec(**values)


async def _never_gate(tool_name: str, description: str) -> bool:  # pragma: no cover
    """An attach-refused callback gate: reaching it at all is the failure."""
    raise AssertionError("a refused attach spec's gate must never be consulted")


# --- same machinery --------------------------------------------------------------


def test_importing_the_sdk_leaves_the_engine_off_the_graph() -> None:
    """The import contract: heavy imports are function-local, re-exports lazy.

    A fresh subprocess (pytest has everything imported in-process). The banned
    set is exactly what a naive module-scope re-export would drag in — the
    composition root, the runtime package, the event types, the provider stack.
    """
    modules = _imported_modules("local_operator.sdk")
    for banned in (
        "local_operator.session_factory",
        "local_operator.session.session",
        "local_operator.session.runtime.launch",
        "local_operator.session.runtime.serving",
        "local_operator.harness.types",
        "local_operator.harness.approval",
        "local_operator.providers",
        "local_operator.mcp",
    ):
        offenders = sorted(m for m in modules if m == banned or m.startswith(banned + "."))
        assert not offenders, f"{banned} is back on local_operator.sdk's import path"
    assert "local_operator.session.spec" in modules
    assert "local_operator.paths" in modules


@pytest.mark.asyncio
async def test_open_session_builds_through_the_factory_and_scopes_the_roots(
    scratch: SessionRoots,
) -> None:
    """Own mode: a real in-process session against exactly the declared roots.

    Asserts on the resolved store path (the apparatus's own proof method — a
    read of config would only say what it should be, not what it resolved to)
    and on the ambient decoy being back afterwards.
    """
    from local_operator import paths

    seen: dict[str, Any] = {}
    async with sdk.open_session(_mock_spec(), roots=scratch) as session:
        # The SDK hands back ``SessionProtocol``; the concrete-only members this
        # test reads (transcript_path, tool_inventory, the gate accessor) are
        # widened here rather than declared on the protocol, which deliberately
        # does not carry them.
        session = cast(Any, session)
        seen["config_dir"] = paths.config_dir().resolve()
        seen["agent_home"] = paths.agent_home_dir().resolve()
        seen["transcript"] = Path(session.transcript_path)
        assert session.owns_runtime is True, "own mode must run the loop in this process"
        assert session.outcome_is_synchronous is True

    assert seen["config_dir"] == scratch.config_path
    assert seen["agent_home"] == scratch.agent_home_path
    # config_dir/sessions/<id>/transcript.jsonl — the session DIRECTORY is
    # created at construction; the transcript file itself is lazy (the first
    # write), which `test_a_real_turn_streams_on_the_same_engine` asserts.
    assert seen["transcript"].parent.parent.parent == scratch.config_path
    assert seen["transcript"].parent.exists()

    # The scoped environment is restored: the decoy is what the environment
    # says again, and the session's root is NOT baked into the process.
    assert paths.config_dir().resolve() == Path(os.environ["LOCAL_OPERATOR_CONFIG_DIR"]).resolve()
    assert "decoy-config" in str(paths.config_dir())


def _seed_lopdev(roots: SessionRoots) -> None:
    """A team this root holds, so team resolution has something to resolve."""
    from local_operator.teams import TeamEditFields, TeamMember, TeamRegistry

    TeamRegistry(roots.config_path).create_team(
        TeamEditFields(
            name="lopdev",
            manager="manager",
            members=[TeamMember(role="coder")],
            instructions="ship it",
            project="local-operator",
        )
    )


@pytest.mark.asyncio
async def test_open_session_refuses_the_team_profile_pair_with_the_shared_sentence(
    scratch: SessionRoots,
) -> None:
    """Q-MAJOR-3 (#2050's re-review): the pair is refused, not silently split.

    Once ``to_runner_args`` forwards the team, ``resolve_startup`` sees it and
    the #2014 rule fires for the SDK exactly as it does for ``lop exec`` — the
    same shared sentence, re-raised as the spec surface's own error type.
    """
    _seed_lopdev(scratch)
    with pytest.raises(SessionSpecError, match="cannot be combined with --team"):
        async with sdk.open_session(_mock_spec(team="lopdev", profile="reviewer"), roots=scratch):
            pass


@pytest.mark.asyncio
async def test_open_session_attaches_a_named_team(scratch: SessionRoots) -> None:
    """Team-only used to be dropped silently; now it is the session's team.

    The attach rides the same post-open ``session.attach_team`` exec uses, so
    ``active_team`` is the registry row the name resolved to — not a string the
    SDK kept to itself.
    """
    _seed_lopdev(scratch)
    async with sdk.open_session(_mock_spec(team="lopdev"), roots=scratch) as session:
        session = cast(Any, session)
        assert session.active_team is not None
        assert session.active_team.name == "lopdev"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("team", "workstream", "marked"),
    [
        (None, False, True),
        ("lopdev", False, False),
        (None, True, False),
    ],
)
async def test_open_session_marks_only_solo_sessions_as_cache_automation(
    scratch: SessionRoots, team: str | None, workstream: bool, marked: bool
) -> None:
    """The 5m-until-a-long-gap cache TTL is for solo runs only. A team's
    manager idles while its subagents work, so a team-led session keeps the
    ordinary main-thread policy (agent review round 1, MAJOR-1), as does a
    ``workstream`` spec."""
    _seed_lopdev(scratch)
    spec = _mock_spec(team=team, workstream=workstream)
    async with sdk.open_session(spec, roots=scratch) as session:
        assert cast(Any, session)._stream_fn._automation is marked


@pytest.mark.asyncio
@pytest.mark.parametrize(("team", "marked"), [("lopdev", False), (None, True)])
async def test_a_resumed_session_is_marked_only_when_it_restores_no_team(
    scratch: SessionRoots, team: str | None, marked: bool
) -> None:
    """``SessionSpec(resume=…)`` names no team, yet the constructor's
    attachment restore re-attaches the stored one, so the gate must read the
    live session (agent review round 2, MAJOR-1: resumed team jobs netted
    -3.89M base-equivalent when marked). A resumed solo session stays marked."""
    _seed_lopdev(scratch)
    async with sdk.open_session(_mock_spec(team=team), roots=scratch) as first:
        first = cast(Any, first)
        # One mock turn: the transcript (what ``resume`` looks up) is lazy.
        await first.prompt("seed")
        session_id = first.session_id
    async with sdk.open_session(_mock_spec(resume=session_id), roots=scratch) as resumed:
        resumed = cast(Any, resumed)
        assert (resumed.active_team is not None) is (team is not None)
        assert resumed._stream_fn._automation is marked


@pytest.mark.asyncio
async def test_open_session_refuses_a_team_this_root_does_not_hold(scratch: SessionRoots) -> None:
    """A missing team is refused by name — the other silent-drop half of Q-MAJOR-3."""
    with pytest.raises(SessionSpecError, match="No team named"):
        async with sdk.open_session(_mock_spec(team="nobody-here"), roots=scratch):
            pass


@pytest.mark.asyncio
async def test_tool_surface_matches_create_tools_for_the_same_allow_list(
    scratch: SessionRoots,
) -> None:
    """The construction-half of the design's §7 parity: same reach, same names.

    ``create_tools(context, enabled=…)`` is the function the session's own
    inventory is built by; comparing the live session against it for the same
    allow-list is what "same tool surface" means at this layer. Names compare
    as a SET: the session builds in its canonical order (which the prompt cache
    depends on), create_tools in the caller's order — the surface is the set,
    and both equal the declaration.
    """
    from local_operator.tools.registry import create_tools

    allow = ("read", "grep", "bash")
    async with sdk.open_session(_mock_spec(tools=allow), roots=scratch) as session:
        session = cast(Any, session)
        expected = {
            tool.name for tool in create_tools(session._build_tool_context(), enabled=list(allow))
        }
        assert set(session.tool_inventory) == expected == set(allow)
        assert session.unresolved_declared_tools() == (), "every declared name must resolve"


@pytest.mark.asyncio
@pytest.mark.parametrize("policy_only", [False, True])
async def test_mcp_only_declaration_never_builds_excluded_builtins(
    scratch: SessionRoots, monkeypatch: pytest.MonkeyPatch, policy_only: bool
) -> None:
    from local_operator.tools.registry import TOOL_BUILDERS

    built: list[str] = []
    # Record rather than raising: capability merges deliberately catch builder
    # failures. Both the initial and late capability passes must stay empty.
    for name in TOOL_BUILDERS:
        monkeypatch.setitem(TOOL_BUILDERS, name, lambda ctx, name=name: built.append(name))
    tools = ("mcp__fixture_search",)
    spec = _mock_spec(
        tools=None if policy_only else tools, approvals=ApprovalPolicy.declared(tools)
    )
    async with sdk.open_session(spec, roots=scratch) as session:
        cast(Any, session)._merge_capability_tools()
    assert built == []


@pytest.mark.asyncio
async def test_late_named_capability_arrives_on_cold_open_and_resume(scratch: SessionRoots) -> None:
    spec = _mock_spec(tools=("read", "ask"))
    for resumed in (False, True):
        async with sdk.open_session(spec, roots=scratch) as session:
            live = cast(Any, session)
            assert set(live.tool_inventory) == {"read"}
            live.set_ask_handler(_never_gate)  # Presence gates construction; never called.
            assert set(live.tool_inventory) == {"read", "ask"}
            if not resumed:
                await live.prompt("seed")  # The mock provider creates a resumable transcript.
                spec = spec.with_resume(live.session_id)


@pytest.mark.asyncio
async def test_the_default_surface_is_the_same_set_as_create_tools(scratch: SessionRoots) -> None:
    """An unrestricted SDK session reaches the same surface a session built
    anywhere else with the same context reaches — the full default registry
    plus the capability tools the context gates in."""
    from local_operator.tools.registry import create_tools

    async with sdk.open_session(_mock_spec(), roots=scratch) as session:
        session = cast(Any, session)
        expected = {tool.name for tool in create_tools(session._build_tool_context())}
        assert set(session.tool_inventory) == expected


@pytest.mark.asyncio
async def test_a_real_turn_streams_on_the_same_engine(scratch: SessionRoots) -> None:
    """The event stream, driven by a real turn through the mock provider.

    ``subscribe first, prompt once`` — the exec order. The events asserted are
    the ones the whole apparatus keys on: ``agent_start`` opens a turn and
    ``agent_end`` is its terminal outcome; ``provider_turn_start`` is the
    acceptance boundary supervisors (like the benchmark) rely on.
    """
    async with sdk.open_session(_mock_spec(), roots=scratch) as session:
        session = cast(Any, session)
        stream = sdk.events(session)
        await session.prompt("hello from the sdk test")
        types = []
        while not stream._queue.empty():
            types.append(stream._queue.get_nowait().type)
        await stream.aclose()
    assert "agent_start" in types and "agent_end" in types
    assert "provider_turn_start" in types
    assert types.index("agent_start") < types.index("agent_end")
    assert Path(session.transcript_path).exists(), "a completed turn has written the transcript"


@pytest.mark.asyncio
async def test_a_declared_inventory_narrows_block_zero_not_just_block_one(
    scratch: SessionRoots,
) -> None:
    """REGRESSION: the factory's block provider closed over the PRE-narrowing
    tool list, so a session declared to three tools still shipped the browser
    playbook (and library/todo/subagent/ask prose) in block 0 while block 1 said
    the tool was not given. Block 0 must follow the session's live tool set —
    before the first turn, so the frozen prefix carries the narrowed shape."""
    declared = ("read", "web_search", "web_fetch")
    async with sdk.open_session(
        _mock_spec(approvals=ApprovalPolicy.declared(list(declared))), roots=scratch
    ) as session:
        session = cast(Any, session)
        assert set(session.tool_inventory) == set(declared)
        blocks = await session._prepare_system_blocks()
        head = blocks[0]
        for absent in (
            "Browser work goes through the `browser` tool",
            "Interactive terminal work (a TUI, REPL, installer, prompt)",
            "## Library",
            "Keep the todo list honest",
            "Subagents: `task` delegates",
            "Other `lop` sessions:",
            "Session tags (`tags`)",
            "`eval` persists Python state",
            "call\n`no_reply` and write nothing",
            "Reach for `ask` only when",
            "Once that bar is met, `ask` is the only channel",
        ):
            assert absent not in head, f"block 0 still carries prose for an absent tool: {absent!r}"
        assert "No `ask` tool in this session: decide yourself" in head
        # The deciding-yourself guidance is judgement, not tool usage: it stays.
        assert "Deciding is your job" in head
        assert "An instruction already given is standing authorization." in head
        # Block 0 and block 1 no longer contradict each other about the browser.
        assert "`read` elided output at its `spill://` handle" in head


@pytest.mark.asyncio
async def test_an_undeclared_session_keeps_the_tool_gated_prose(scratch: SessionRoots) -> None:
    """The control for the test above: the same SDK path without a declaration
    holds library/todo/task/eval, so their prose is still rendered."""
    async with sdk.open_session(_mock_spec(), roots=scratch) as session:
        session = cast(Any, session)
        held = set(session.tool_inventory)
        assert {"library", "todo", "task", "eval"} <= held
        head = (await session._prepare_system_blocks())[0]
        assert "## Library" in head
        assert "Keep the todo list honest" in head
        assert "Subagents: `task` delegates" in head
        assert "`eval` persists Python state" in head


# --- approval policy -------------------------------------------------------------


@pytest.mark.asyncio
async def test_approval_policies_map_to_the_pinned_semantics(scratch: SessionRoots) -> None:
    """The mapping table from ``ApprovalPolicy``'s docstring, enforced.

    The gate object is read the way the loop reads it for a turn
    (``Session._tool_approval_gate``), so this pins the wiring a call would
    meet, not just the value object: refuse raises the TYPED refusal (never a
    bare ``False`` rendered as "user denied"); auto approves; a declared
    inventory answers its own members and refuses the rest the honest way; a
    callback is consulted verbatim.
    """
    from local_operator.harness.approval import ApprovalUnavailableError

    async with sdk.open_session(_mock_spec(approvals=ApprovalPolicy.refuse()), roots=scratch) as s:
        s = cast(Any, s)
        with pytest.raises(ApprovalUnavailableError):
            await s._tool_approval_gate()("bash", "write something")

    async with sdk.open_session(_mock_spec(approvals=ApprovalPolicy.auto()), roots=scratch) as s:
        s = cast(Any, s)
        assert await s._tool_approval_gate()("bash", "write something") is True

    policy = ApprovalPolicy.declared(["read", "grep"])
    async with sdk.open_session(_mock_spec(approvals=policy), roots=scratch) as s:
        s = cast(Any, s)
        assert set(s.tool_inventory) == {"read", "grep"}
        gate = s._tool_approval_gate()
        assert await gate("read", "open a file") is True, "the declaration stands as approval"
        with pytest.raises(ApprovalUnavailableError):
            await gate("write", "write something")


@pytest.mark.asyncio
async def test_callback_policy_is_consulted_verbatim(
    scratch: SessionRoots, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str] = []

    async def callback(tool_name: str, description: str) -> bool:
        asked.append(tool_name)
        return tool_name == "read"

    async with sdk.open_session(
        _mock_spec(approvals=ApprovalPolicy.callback(callback)), roots=scratch
    ) as session:
        session = cast(Any, session)
        gate = session._tool_approval_gate()
        assert await gate("read", "x") is True
        assert await gate("bash", "x") is False
    assert asked == ["read", "bash"]


@pytest.mark.asyncio
async def test_declared_policy_and_spec_tools_must_agree(scratch: SessionRoots) -> None:
    """One bound, stated once: agreement passes, disagreement refuses.

    The policy's own list is the declaration when ``spec.tools`` is unset (the
    design's example spelling); when both name a list and they differ, that is
    two sources of truth for a security control, refused before construction.
    """
    policy = ApprovalPolicy.declared(["read", "grep"])
    async with sdk.open_session(
        _mock_spec(tools=("read", "grep"), approvals=policy), roots=scratch
    ) as session:
        session = cast(Any, session)
        assert set(session.tool_inventory) == {"read", "grep"}

    with pytest.raises(SessionSpecError, match="different inventories"):
        async with sdk.open_session(
            _mock_spec(tools=("read",), approvals=ApprovalPolicy.declared(["read", "grep"])),
            roots=scratch,
        ):
            pass


@pytest.mark.asyncio
async def test_open_session_respect_tool_deferral_keeps_deferred_schemas_off_wire(
    scratch: SessionRoots,
) -> None:
    """``SessionSpec(tools=..., respect_tool_deferral=True)`` narrows reach
    without un-deferring built-in ``DEFERRED_TOOLS`` like ``team``; default
    ``respect_tool_deferral=False`` preserves pinning."""
    # Default False: explicitly declaring ``team`` pins its schema onto the wire.
    async with sdk.open_session(
        _mock_spec(tools=("read", "team"), approvals=ApprovalPolicy.auto()),
        roots=scratch,
    ) as pinned_session:
        s_pinned = cast(Any, pinned_session)
        assert "team" in set(s_pinned.tool_inventory)
        assert "team" not in s_pinned.deferred_tool_names()
        assert "team" in {t.name for t in s_pinned._wire_tools()}

    # Opt-in True: subset allowlist keeps ``team`` callable in inventory while
    # withholding its schema from the Turn-1 wire array.
    async with sdk.open_session(
        _mock_spec(
            tools=("read", "team"),
            respect_tool_deferral=True,
            approvals=ApprovalPolicy.auto(),
        ),
        roots=scratch,
    ) as deferred_session:
        s_def = cast(Any, deferred_session)
        assert "team" in set(s_def.tool_inventory)
        assert "team" in s_def.deferred_tool_names()
        wire_names = {t.name for t in s_def._wire_tools()}
        assert "read" in wire_names
        assert "team" not in wire_names


@pytest.mark.asyncio
async def test_open_session_include_tool_intent_toggle_covers_native_mcp_and_subagents(
    scratch: SessionRoots, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``SessionSpec(include_tool_intent=False)`` strips injected ``i`` from
    native tools (including capability-merged ``task``/``jobs``/``wait``), MCP
    bridged tools, rendered ``system.md`` (``has_intent=False``), and delegated
    children — while preserving real tool parameters named ``i`` and leaving
    the default ``include_tool_intent=True`` untouched."""
    from local_operator.harness.intent import INTENT_FIELD, intent_is_injected
    from local_operator.harness.subagent import _build_child_session
    from local_operator.mcp.manager import McpLoadResult, McpManager

    def _fake_discover_and_connect(self: McpManager) -> McpLoadResult:
        self._configs = {"demo": cast(Any, type("Cfg", (), {"preload_tools": True})())}
        self._build_tool(
            "demo",
            {
                "name": "ping",
                "description": "Ping demo",
                "inputSchema": {
                    "type": "object",
                    "properties": {"host": {"type": "string"}},
                    "required": ["host"],
                },
            },
            deferred=False,
        )
        self._build_tool(
            "demo",
            {
                "name": "index",
                "description": "Pick row i",
                "inputSchema": {
                    "type": "object",
                    "properties": {INTENT_FIELD: {"type": "integer", "description": "Row index"}},
                    "required": [INTENT_FIELD],
                },
            },
            deferred=False,
        )
        self._rebuild_agent_names()
        self._tools_by_server["demo"] = list(self._tool_by_origin.values())
        tools = self.get_tools()
        return McpLoadResult(tools=tools, errors={})

    async def _async_discover(self: McpManager) -> McpLoadResult:
        return _fake_discover_and_connect(self)

    monkeypatch.setattr(McpManager, "discover_and_connect", _async_discover)

    # 1) include_tool_intent=False: zero injected `i` across native + MCP + child,
    # real MCP `i` param preserved, and `has_intent` prose dropped from system.md.
    async with sdk.open_session(
        _mock_spec(
            tools=("read", "bash", "task", "jobs", "wait", "mcp__demo_ping", "mcp__demo_index"),
            approvals=ApprovalPolicy.auto(),
            include_tool_intent=False,
        ),
        roots=scratch,
    ) as session_off:
        s_off = cast(Any, session_off)
        tool_map = {t.name: t for t in s_off._tools}
        assert {"read", "bash", "task", "jobs", "wait", "mcp__demo_ping", "mcp__demo_index"} <= set(
            tool_map
        )
        for tool in s_off._tools:
            assert intent_is_injected(tool.parameters) is False, tool.name
        assert INTENT_FIELD not in tool_map["read"].parameters["properties"]
        assert INTENT_FIELD not in tool_map["task"].parameters["properties"]
        assert INTENT_FIELD not in tool_map["mcp__demo_ping"].parameters["properties"]
        assert tool_map["mcp__demo_index"].parameters["properties"][INTENT_FIELD] == {
            "type": "integer",
            "description": "Row index",
        }
        blocks_off = await s_off._prepare_system_blocks()
        assert "Most tools take `i`" not in blocks_off[0]
        assert "`i` intent" not in blocks_off[0]

        child_inherited = await _build_child_session(
            label="inherited-off",
            prompt="check",
            parent_session=s_off,
            model_spec=None,
            job_id="job-off",
        )
        try:
            assert child_inherited._include_tool_intent is False
            for tool in child_inherited._tools:
                assert intent_is_injected(tool.parameters) is False, tool.name
        finally:
            await child_inherited.dispose()

        # Reverse override (parent=False -> child=True): inherited MCP tools,
        # mcp:// detail/search inline schemas, and deferred fallback align to
        # include_tool_intent=True while preserving tool-owned `i` and never
        # mutating the parent's cached MCP tool schemas.
        child_reverse = await _build_child_session(
            label="override-on",
            prompt="check",
            parent_session=s_off,
            model_spec=None,
            job_id="job-override-on",
            include_tool_intent=True,
        )
        try:
            assert child_reverse._include_tool_intent is True
            rev_map = {t.name: t for t in child_reverse._tools}
            assert intent_is_injected(rev_map["read"].parameters) is True
            assert intent_is_injected(rev_map["mcp__demo_ping"].parameters) is True
            assert intent_is_injected(rev_map["mcp__demo_index"].parameters) is False
            assert rev_map["mcp__demo_index"].parameters["properties"][INTENT_FIELD] == {
                "type": "integer",
                "description": "Row index",
            }
            assert child_reverse._skill_resolver is not None
            ping_doc = child_reverse._skill_resolver("mcp://demo/ping")
            assert ping_doc is not None and "Input schema: " in ping_doc
            ping_schema = json.loads(ping_doc.split("Input schema: ", 1)[1].splitlines()[0])
            assert intent_is_injected(ping_schema) is True
            search_doc = child_reverse._skill_resolver("mcp://?search=ping")
            assert search_doc is not None and "Input schema: " in search_doc
            search_schema = json.loads(search_doc.split("Input schema: ", 1)[1].splitlines()[0])
            assert intent_is_injected(search_schema) is True
            assert child_reverse._fallback_tool_resolver is not None
            deferred_ping = child_reverse._fallback_tool_resolver("mcp__demo_ping")
            assert deferred_ping is not None
            assert intent_is_injected(deferred_ping.parameters) is True
            # Parent's shared MCP tools stay unmutated (still zero-intent).
            assert intent_is_injected(tool_map["mcp__demo_ping"].parameters) is False
            for parent_tool in s_off.mcp_manager.get_server_tools("demo"):
                assert intent_is_injected(parent_tool.parameters) is False
        finally:
            await child_reverse.dispose()

    # 2) Default include_tool_intent=True: native + MCP tools carry injected `i`,
    # system.md carries `has_intent` rules, and explicit child override
    # `include_tool_intent=False` strips `i` on the child (including mcp://
    # detail/search inline schemas and deferred lookups) without mutating parent.
    async with sdk.open_session(
        _mock_spec(
            tools=("read", "bash", "mcp__demo_ping", "mcp__demo_index"),
            approvals=ApprovalPolicy.auto(),
        ),
        roots=scratch,
    ) as session_on:
        s_on = cast(Any, session_on)
        tool_map_on = {t.name: t for t in s_on._tools}
        assert intent_is_injected(tool_map_on["read"].parameters) is True
        assert intent_is_injected(tool_map_on["mcp__demo_ping"].parameters) is True
        assert intent_is_injected(tool_map_on["mcp__demo_index"].parameters) is False
        blocks_on = await s_on._prepare_system_blocks()
        assert "Most tools take `i`" in blocks_on[0]

        child_override = await _build_child_session(
            label="override-off",
            prompt="check",
            parent_session=s_on,
            model_spec=None,
            job_id="job-override-off",
            include_tool_intent=False,
        )
        try:
            assert child_override._include_tool_intent is False
            for tool in child_override._tools:
                assert intent_is_injected(tool.parameters) is False, tool.name
            # Child mcp:// reads and searches must not leak parent's injected `i`,
            # while still preserving genuine server-declared `i` parameters.
            assert child_override._skill_resolver is not None
            ping_doc = child_override._skill_resolver("mcp://demo/ping")
            assert ping_doc is not None and "Input schema: " in ping_doc
            ping_schema = json.loads(ping_doc.split("Input schema: ", 1)[1].splitlines()[0])
            assert intent_is_injected(ping_schema) is False
            assert INTENT_FIELD not in ping_schema["properties"]

            index_doc = child_override._skill_resolver("mcp://demo/index")
            assert index_doc is not None and "Input schema: " in index_doc
            index_schema = json.loads(index_doc.split("Input schema: ", 1)[1].splitlines()[0])
            assert intent_is_injected(index_schema) is False
            assert index_schema["properties"][INTENT_FIELD] == {
                "type": "integer",
                "description": "Row index",
            }

            search_ping = child_override._skill_resolver("mcp://?search=ping")
            assert search_ping is not None and "Input schema: " in search_ping
            search_ping_schema = json.loads(
                search_ping.split("Input schema: ", 1)[1].splitlines()[0]
            )
            assert intent_is_injected(search_ping_schema) is False
            assert INTENT_FIELD not in search_ping_schema["properties"]

            search_index = child_override._skill_resolver("mcp://?search=index")
            assert search_index is not None and "Input schema: " in search_index
            search_index_schema = json.loads(
                search_index.split("Input schema: ", 1)[1].splitlines()[0]
            )
            assert search_index_schema["properties"][INTENT_FIELD] == {
                "type": "integer",
                "description": "Row index",
            }

            assert child_override._fallback_tool_resolver is not None
            deferred_ping = child_override._fallback_tool_resolver("mcp__demo_ping")
            assert deferred_ping is not None
            assert intent_is_injected(deferred_ping.parameters) is False
            assert INTENT_FIELD not in deferred_ping.parameters["properties"]

            # Parent's shared MCP tools remain untouched.
            assert intent_is_injected(tool_map_on["mcp__demo_ping"].parameters) is True
            parent_ping = next(
                t for t in s_on.mcp_manager.get_server_tools("demo") if t.name == "mcp__demo_ping"
            )
            assert intent_is_injected(parent_ping.parameters) is True
        finally:
            await child_override.dispose()


# --- isolation tripwires ----------------------------------------------------------


@pytest.mark.asyncio
async def test_default_and_cache_tripwires_refuse(
    scratch: SessionRoots, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The uid-default roots, and an un-redirected cache, refuse by default.

    These are the two halves of the incident class the design's §4 exists for:
    a session that "just happens" to target the operator's real store, and one
    that looks isolated while its cache still reads the real home. Both fail
    BEFORE construction — asserted here by the store not existing.
    """
    from local_operator.session import spec as spec_mod

    fake_uid = tmp_path / "fake-uid-home"
    monkeypatch.setattr(spec_mod, "uid_home_dir", lambda: fake_uid)

    with pytest.raises(SessionIsolationError, match="DEFAULT config dir"):
        async with sdk.open_session(
            _mock_spec(),
            roots=SessionRoots(
                config_dir=fake_uid / ".local-operator",
                agent_home=tmp_path / "ah",
                cwd=tmp_path,
                allow_volatile=True,
            ),
        ):
            pass
    assert not fake_uid.exists(), "the refusal must come before anything is written"

    with pytest.raises(SessionIsolationError, match="DEFAULT"):
        async with sdk.open_session(
            _mock_spec(),
            roots=SessionRoots(
                config_dir=tmp_path / "cfg",
                agent_home=fake_uid / "local-operator-home",
                cwd=tmp_path,
                allow_volatile=True,
            ),
        ):
            pass

    # The cache: HOME is this uid's real home, and the cache root lands under
    # it while the session roots point elsewhere.
    monkeypatch.setenv("HOME", str(fake_uid))
    with pytest.raises(SessionIsolationError, match="cache resolves"):
        async with sdk.open_session(
            _mock_spec(),
            roots=SessionRoots(
                config_dir=tmp_path / "cfg2",
                agent_home=tmp_path / "ah2",
                cwd=tmp_path,
                allow_volatile=True,
            ),
        ):
            pass

    # ... and the opt-in makes it representable: allow_ambient is the deliberate
    # spelling of "yes, the operator's own store".
    async with sdk.open_session(
        _mock_spec(),
        roots=SessionRoots(
            config_dir=fake_uid / ".local-operator",
            agent_home=fake_uid / "local-operator-home",
            cwd=tmp_path,
            allow_volatile=True,
            allow_ambient=True,
        ),
    ) as session:
        assert session.session_id


# --- the agent-shell guard (the CLI's policy, applied to SDK creation) ------------


@pytest.mark.asyncio
async def test_the_agent_shell_guard_refuses_creation_and_the_escape_stamps(
    scratch: SessionRoots, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same policy the CLI applies: no silent top-level sessions, ever.

    A command an agent's ``bash`` tool started may not open sessions unless its
    session holds ``task`` (the allowance) or the documented QA escape waived
    the refusal — and a session opened under either is STAMPED, so it stays out
    of the operator's picker/sidebar/phone list. The stamp is written by
    ``session_factory._prepare`` (the one place every session gets its
    directory), which is exactly why the SDK cannot drift from exec on it.
    """
    from local_operator import agent_shell
    from local_operator.resume import ORIGIN_AGENT_SHELL, session_origin

    monkeypatch.setenv(agent_shell.AGENT_SHELL_ENV, "1")

    with pytest.raises(sdk.SessionOpenRefused):
        async with sdk.open_session(_mock_spec(), roots=scratch):
            pass
    with pytest.raises(sdk.SessionOpenRefused):
        await sdk.deliver("any-id", roots=scratch, errand=sdk.PromptErrand(text="hi"))
    with pytest.raises(sdk.SessionOpenRefused):
        await sdk.spawn_session(_mock_spec(), roots=scratch, errand=sdk.PromptErrand(text="hi"))

    # The QA escape waives the refusal — and the session it opens is stamped.
    monkeypatch.setenv(agent_shell.ALLOW_NESTED_SESSION_ENV, "1")
    async with sdk.open_session(_mock_spec(), roots=scratch) as session:
        session = cast(Any, session)
        origin = session_origin(Path(session.transcript_path).parent)
    assert origin == ORIGIN_AGENT_SHELL

    # So does the delegation allowance.
    monkeypatch.delenv(agent_shell.ALLOW_NESTED_SESSION_ENV)
    monkeypatch.setenv(agent_shell.MAY_DELEGATE_ENV, "1")
    async with sdk.open_session(_mock_spec(), roots=scratch) as session:
        session = cast(Any, session)
        assert session_origin(Path(session.transcript_path).parent) == ORIGIN_AGENT_SHELL


# --- spawn / deliver (runtime-hosted) ---------------------------------------------


@pytest.mark.asyncio
async def test_spawn_session_mints_warms_delivers_and_scopes_the_child_env(
    scratch: SessionRoots, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A NEW session: viewer-style id, a warm engage carrying the birth sample,
    then the errand — over the one engagement router, with the child's
    environment built from the roots rather than inherited.

    The environment snapshot is taken INSIDE the scoped call, because that is
    the environment ``launch._spawn_runtime`` copies into the child; the decoys
    prove the strip and the restore.
    """
    import local_operator.session.runtime.launch as launch_mod

    monkeypatch.setenv("LOP_SHOULD_BE_STRIPPED", "1")
    monkeypatch.setenv("CMUX_SHOULD_BE_STRIPPED", "1")
    # Deterministic for the notification arm: earlier tests in this process may
    # have suppressed notifications stickily (the mock provider's rule), and
    # this test's claim is about what the SDK does from a clean posture.
    monkeypatch.delenv("LOCAL_OPERATOR_NO_NOTIFICATIONS", raising=False)

    calls: list[tuple[Any, ...]] = []
    snapshots: list[dict[str, str]] = []

    async def fake_engage(session_id, cwd, work, *, config_dir, **kwargs):
        calls.append((session_id, cwd, work, config_dir, kwargs))
        snapshots.append(dict(os.environ))
        return launch_mod.EngageOutcome(session_id=session_id, detail="accepted")

    monkeypatch.setattr(launch_mod, "engage_runtime", fake_engage)

    spec = SessionSpec(
        hosting="openrouter", model="deepseek/deepseek-v4.1-flash", birth_effort="high"
    )
    outcome = await sdk.spawn_session(
        spec, roots=scratch, errand=launch_mod.PromptErrand(text="go")
    )

    assert len(calls) == 2, "a new session warms first (birth sample), then delivers"
    session_id = calls[0][0]
    assert outcome.session_id == session_id == calls[1][0]
    assert len(session_id) == 12 and all(c in "0123456789abcdef" for c in session_id)

    warm = calls[0][2]
    assert isinstance(warm, launch_mod.WarmErrand)
    assert warm.initial_model.provider == "openrouter"
    assert warm.initial_model.model_id == "deepseek/deepseek-v4.1-flash"
    assert warm.initial_model.reasoning_effort == "high"
    assert warm.model_selection_override is True
    assert calls[1][2].text == "go"
    assert calls[0][3] == scratch.config_path

    snapshot = snapshots[0]
    assert snapshot["LOCAL_OPERATOR_CONFIG_DIR"] == str(scratch.config_path)
    assert snapshot["LOCAL_OPERATOR_HOME"] == str(scratch.agent_home_path)
    assert snapshot["HOME"] == str(scratch.agent_home_path)
    assert snapshot["LOCAL_OPERATOR_NO_NOTIFICATIONS"] == "1"
    assert not [k for k in snapshot if k.startswith(("CMUX_", "LOP_"))]

    # Restored after the spawn: the caller's environment is its own again.
    assert os.environ.get("LOP_SHOULD_BE_STRIPPED") == "1"
    assert os.environ.get("CMUX_SHOULD_BE_STRIPPED") == "1"
    assert "decoy-config" in (os.environ.get("LOCAL_OPERATOR_CONFIG_DIR") or "")


@pytest.mark.asyncio
async def test_spawn_notifications_true_lets_the_child_inherit(
    scratch: SessionRoots, monkeypatch: pytest.MonkeyPatch
) -> None:
    import local_operator.session.runtime.launch as launch_mod

    snapshots: list[dict[str, str]] = []

    async def fake_engage(session_id, cwd, work, *, config_dir, **kwargs):
        snapshots.append(dict(os.environ))
        return launch_mod.EngageOutcome(session_id=session_id, detail="accepted")

    monkeypatch.setattr(launch_mod, "engage_runtime", fake_engage)
    # The mock provider suppresses notifications for this PROCESS, stickily, the
    # moment a mock session is built — and earlier tests in the same pytest
    # process built one. Clearing the switch first is what makes this test
    # answer the SPEC's decision rather than the fixture history's; with
    # notifications=True the SDK leaves the launcher's posture alone.
    monkeypatch.delenv("LOCAL_OPERATOR_NO_NOTIFICATIONS", raising=False)
    await sdk.spawn_session(
        SessionSpec(hosting="test", model="mock", notifications=True),
        roots=scratch,
        errand=launch_mod.PromptErrand(text="go"),
    )
    assert "LOCAL_OPERATOR_NO_NOTIFICATIONS" not in snapshots[-1]


@pytest.mark.asyncio
async def test_spawn_resume_skips_the_warm_step(
    scratch: SessionRoots, monkeypatch: pytest.MonkeyPatch
) -> None:
    import local_operator.resume as resume_mod
    import local_operator.session.runtime.launch as launch_mod

    monkeypatch.setattr(
        resume_mod, "resolve_resume_id", lambda config_dir, requested: "abc123def456"
    )
    calls: list[tuple[Any, ...]] = []

    async def fake_engage(session_id, cwd, work, *, config_dir, **kwargs):
        calls.append((session_id, cwd, work, config_dir, kwargs))
        return launch_mod.EngageOutcome(session_id=session_id, detail="accepted")

    monkeypatch.setattr(launch_mod, "engage_runtime", fake_engage)
    spec = SessionSpec().with_resume("some-id")
    outcome = await sdk.spawn_session(
        spec, roots=scratch, errand=launch_mod.PromptErrand(text="go")
    )

    assert len(calls) == 1, "a resumed conversation keeps its own saved selection"
    assert calls[0][0] == outcome.session_id == "abc123def456"
    assert isinstance(calls[0][2], launch_mod.PromptErrand)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides",
    [
        {"agent_name": "reviewer-bot"},
        {"train": True},
        {"workstream": True},
        {"team": "release"},
        {"profile": "reviewer"},
        {"tools": ("read",)},
        {"name": "nightly"},
        {"goal": "finish"},
        {"respect_tool_deferral": True},
        {"include_tool_intent": False},
        {"include_resources_catalog": False},
        {"completion_verification": "auto"},
        {"completion_verification_strategy": "finisher"},
        {"completion_verification_effort": "high"},
        {"completion_screenshot_provider": lambda: None},
        {"approvals": ApprovalPolicy.auto()},
        {"yolo": True, "approvals": ApprovalPolicy.auto()},
        {"mcp_ready_timeout_s": None},
        {"mcp_ready_timeout_s": 5.0},
    ],
)
async def test_spawn_refuses_state_the_spawn_contract_cannot_deliver(
    scratch: SessionRoots, monkeypatch: pytest.MonkeyPatch, overrides: dict[str, Any]
) -> None:
    """Loud refusal, never silent dropping: the runtime child is composed from
    its environment, and post-open attachment state has no sanctioned channel
    to a NEW child. The message names the composition that does work."""
    import local_operator.session.runtime.launch as launch_mod

    engaged: list[Any] = []

    async def fake_engage(*args, **kwargs):  # pragma: no cover — must not run
        engaged.append(args)
        return launch_mod.EngageOutcome(session_id="x", detail="?")

    monkeypatch.setattr(launch_mod, "engage_runtime", fake_engage)
    with pytest.raises(SessionSpecError, match="post-open state"):
        await sdk.spawn_session(
            _mock_spec(**overrides), roots=scratch, errand=launch_mod.PromptErrand(text="go")
        )
    assert not engaged


@pytest.mark.asyncio
async def test_spawn_refuses_a_half_model_pair_or_an_orphan_birth_effort(
    scratch: SessionRoots, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The birth sample is all-or-nothing (a half pair would crash the spawn or
    be dropped silently — both refuted in ``_model_sample``'s docstring)."""
    import local_operator.session.runtime.launch as launch_mod

    async def fake_engage(*args, **kwargs):  # pragma: no cover — must not run
        raise AssertionError("engage must not be reached")

    monkeypatch.setattr(launch_mod, "engage_runtime", fake_engage)
    with pytest.raises(SessionSpecError, match="state both, or neither"):
        await sdk.spawn_session(
            _mock_spec(hosting="test", model=None),
            roots=scratch,
            errand=launch_mod.PromptErrand(text="go"),
        )
    with pytest.raises(SessionSpecError, match="birth_effort"):
        await sdk.spawn_session(
            _mock_spec(hosting=None, model=None, birth_effort="high"),
            roots=scratch,
            errand=launch_mod.PromptErrand(text="go"),
        )


@pytest.mark.asyncio
async def test_deliver_resolves_the_id_against_the_scoped_root(
    scratch: SessionRoots, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``deliver`` = one engage against an existing id, resolved against THIS
    root (so a scratch store can never resolve the operator's sessions)."""
    import local_operator.resume as resume_mod
    import local_operator.session.runtime.launch as launch_mod

    resolved: list[tuple[Path, str]] = []

    def fake_resolve(config_dir: Path, requested: str) -> str:
        resolved.append((Path(config_dir), requested))
        return "abc123def456"

    monkeypatch.setattr(resume_mod, "resolve_resume_id", fake_resolve)
    calls: list[tuple[Any, ...]] = []

    async def fake_engage(session_id, cwd, work, *, config_dir, **kwargs):
        calls.append((session_id, cwd, work, config_dir, kwargs))
        return launch_mod.EngageOutcome(session_id=session_id, detail="accepted")

    monkeypatch.setattr(launch_mod, "engage_runtime", fake_engage)
    errand = launch_mod.SteerErrand(text="course correct")
    outcome = await sdk.deliver("@latest", roots=scratch, errand=errand)

    assert resolved == [(scratch.config_path, "@latest")]
    assert len(calls) == 1
    assert calls[0][0] == outcome.session_id == "abc123def456"
    assert calls[0][1] == str(scratch.cwd_path)
    assert calls[0][2] is errand
    assert calls[0][3] == scratch.config_path


# --- single-root invariant --------------------------------------------------------


@pytest.mark.asyncio
async def test_one_root_per_process_unless_opted_out(scratch: SessionRoots, tmp_path: Path) -> None:
    """Two live roots in one process is the failure the contract refuses.

    Refused for a second ``open_session`` and for a spawn/deliver targeting the
    other root while one is live; ``allow_multi_root=True`` is the deliberate
    escape; once the first root's session is closed, the process may move on.
    """
    import local_operator.session.runtime.launch as launch_mod

    other = SessionRoots(
        config_dir=tmp_path / "other" / ".local-operator",
        agent_home=tmp_path / "other",
        cwd=tmp_path / "other",
        allow_volatile=True,
    )
    for directory in (other.config_path, other.agent_home_path, other.cwd_path):
        directory.mkdir(parents=True, exist_ok=True)

    async with sdk.open_session(_mock_spec(), roots=scratch):
        with pytest.raises(SessionIsolationError, match="one SessionRoots per process"):
            async with sdk.open_session(_mock_spec(), roots=other):
                pass
        with pytest.raises(SessionIsolationError):
            await sdk.deliver("x", roots=other, errand=launch_mod.PromptErrand(text="hi"))
        with pytest.raises(SessionIsolationError):
            await sdk.spawn_session(
                SessionSpec(resume="abc123def456"),
                roots=other,
                errand=launch_mod.SteerErrand(text="hi"),
            )
        async with sdk.open_session(_mock_spec(), roots=other, allow_multi_root=True):
            pass

    async with sdk.open_session(_mock_spec(), roots=other):
        pass


@pytest.mark.asyncio
async def test_a_delivery_in_flight_holds_its_root_against_another(
    scratch: SessionRoots, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2, cross-root: a delivery is a live root while it runs.

    The reproduced interleave: ``gather(deliver(A), open_session(B))`` used to
    run BOTH — B was not refused (a delivery never registered its root) and
    A's engage then read B's environment mid-flight. Registration is one
    synchronous step before the first await, so a second, different-root
    operation must now be refused while the delivery is in flight — and the
    delivery's engage must always read its OWN root.
    """
    import local_operator.resume as resume_mod
    import local_operator.session.runtime.launch as launch_mod

    other = SessionRoots(
        config_dir=tmp_path / "other" / ".local-operator",
        agent_home=tmp_path / "other",
        cwd=tmp_path / "other",
        allow_volatile=True,
    )
    for directory in (other.config_path, other.agent_home_path, other.cwd_path):
        directory.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(
        resume_mod, "resolve_resume_id", lambda config_dir, requested: "held12345678"
    )
    entered = asyncio.Event()
    release = asyncio.Event()
    seen: list[str | None] = []

    async def held_engage(session_id, cwd, work, *, config_dir, **kwargs):
        seen.append(os.environ.get("LOCAL_OPERATOR_CONFIG_DIR"))
        entered.set()
        await release.wait()
        return launch_mod.EngageOutcome(session_id=session_id, detail="accepted")

    monkeypatch.setattr(launch_mod, "engage_runtime", held_engage)
    delivery = asyncio.create_task(
        sdk.deliver("held12345678", roots=scratch, errand=launch_mod.SteerErrand(text="hold"))
    )
    await entered.wait()
    assert seen == [str(scratch.config_path)], "the engage must read its own root"

    with pytest.raises(SessionIsolationError, match="one SessionRoots per process"):
        async with sdk.open_session(_mock_spec(), roots=other):
            pass

    release.set()
    outcome = await delivery
    assert outcome.session_id == "held12345678"


@pytest.mark.asyncio
async def test_overlapping_same_root_scopes_restore_the_environment_exactly(
    scratch: SessionRoots, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2, same-root half: interleaved scopes compose; nothing leaks.

    Two deliveries on the SAME root may overlap (one root, two scopes) and may
    exit out of order: A holds its scope, B enters, then A exits while B is
    still in flight. Under a save/restore pair the earlier exit restores
    values captured before the sibling entered — the sibling then reads
    pre-scope values mid-flight and the later exit leaks scope values past
    both. Asserted: mid-flight the live scope's values still hold; after both
    close, EVERY tracked key is exactly its pre-scope value.
    """
    import local_operator.resume as resume_mod
    import local_operator.session.runtime.launch as launch_mod

    monkeypatch.setenv("CMUX_WORKSPACE_ID", "ws-original")
    monkeypatch.setenv("LOP_MOBILE_CHILD_SESSION", "child-original")
    monkeypatch.delenv("LOCAL_OPERATOR_NO_NOTIFICATIONS", raising=False)
    tracked = (
        "HOME",
        "LOCAL_OPERATOR_CONFIG_DIR",
        "LOCAL_OPERATOR_HOME",
        "LOCAL_OPERATOR_NO_NOTIFICATIONS",
        "CMUX_WORKSPACE_ID",
        "LOP_MOBILE_CHILD_SESSION",
    )
    before = {key: os.environ.get(key) for key in tracked}

    monkeypatch.setattr(
        resume_mod, "resolve_resume_id", lambda config_dir, requested: "inter1234567"
    )
    entered = [asyncio.Event(), asyncio.Event()]
    release = [asyncio.Event(), asyncio.Event()]
    calls = 0

    async def held_engage(session_id, cwd, work, *, config_dir, **kwargs):
        nonlocal calls
        index = calls
        calls += 1
        entered[index].set()
        await release[index].wait()
        return launch_mod.EngageOutcome(session_id=session_id, detail="accepted")

    monkeypatch.setattr(launch_mod, "engage_runtime", held_engage)
    errand = launch_mod.SteerErrand(text="hold")

    task_a = asyncio.create_task(sdk.deliver("a", roots=scratch, errand=errand))
    await entered[0].wait()
    task_b = asyncio.create_task(sdk.deliver("b", roots=scratch, errand=errand))
    await entered[1].wait()

    # Non-LIFO, the order a save/restore pair gets wrong: the FIRST scope
    # exits while the second is still in flight.
    release[0].set()
    await task_a
    mid = {key: os.environ.get(key) for key in tracked}
    assert mid["LOCAL_OPERATOR_CONFIG_DIR"] == str(scratch.config_path)
    assert mid["LOCAL_OPERATOR_HOME"] == str(scratch.agent_home_path)
    assert mid["HOME"] == str(scratch.agent_home_path)
    assert mid["CMUX_WORKSPACE_ID"] is None, "a live scope's strip must survive its sibling"
    assert mid["LOP_MOBILE_CHILD_SESSION"] is None
    assert mid["LOCAL_OPERATOR_NO_NOTIFICATIONS"] == "1"

    release[1].set()
    await task_b
    after = {key: os.environ.get(key) for key in tracked}
    assert after == before, "both scopes closed: every key returns to its pre-scope value"


# --- attach mode ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_attach_returns_the_viewer_and_cold_ids_get_a_remedy(
    scratch: SessionRoots, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator import session_factory

    calls: list[dict[str, Any]] = []

    class FakeViewer:
        owns_runtime = False

        def __init__(self) -> None:
            self.disposed = 0

        async def dispose(self) -> None:
            self.disposed += 1

    viewer = FakeViewer()

    async def fake_create(session_args, *managers, **kwargs):
        calls.append(dict(kwargs))
        return viewer

    monkeypatch.setattr(session_factory, "create_session", fake_create)
    spec = SessionSpec().with_resume("abc123def456")
    async with sdk.open_session(spec, roots=scratch, mode="attach") as attached:
        assert attached is viewer
    assert viewer.disposed == 1, "the viewer's side is released on exit"
    assert calls[0]["has_ui"] is True

    class ColdOwner:
        owns_runtime = True

        def __init__(self) -> None:
            self.disposed = 0

        async def dispose(self) -> None:
            self.disposed += 1

    cold = ColdOwner()

    async def fake_cold(session_args, *managers, **kwargs):
        return cold

    monkeypatch.setattr(session_factory, "create_session", fake_cold)
    with pytest.raises(SessionSpecError, match="no live runtime"):
        async with sdk.open_session(spec, roots=scratch, mode="attach"):
            pass
    assert cold.disposed == 1, "a cold build must not be left owning the id"

    with pytest.raises(SessionSpecError, match="needs spec.resume"):
        async with sdk.open_session(_mock_spec(), roots=scratch, mode="attach"):
            pass

    with pytest.raises(SessionSpecError, match="does not attach teams"):
        async with sdk.open_session(
            SessionSpec(team="release").with_resume("abc"), roots=scratch, mode="attach"
        ):
            pass

    with pytest.raises(SessionSpecError, match="respect_tool_deferral"):
        async with sdk.open_session(
            SessionSpec(respect_tool_deferral=True).with_resume("abc"),
            roots=scratch,
            mode="attach",
        ):
            pass

    with pytest.raises(SessionSpecError, match="include_tool_intent"):
        async with sdk.open_session(
            SessionSpec(include_tool_intent=False).with_resume("abc"),
            roots=scratch,
            mode="attach",
        ):
            pass

    with pytest.raises(SessionSpecError, match="include_resources_catalog"):
        async with sdk.open_session(
            SessionSpec(include_resources_catalog=False).with_resume("abc"),
            roots=scratch,
            mode="attach",
        ):
            pass

    with pytest.raises(SessionSpecError, match="completion_verification"):
        async with sdk.open_session(
            SessionSpec(completion_verification="auto").with_resume("abc"),
            roots=scratch,
            mode="attach",
        ):
            pass

    with pytest.raises(SessionSpecError, match="completion_verification_strategy"):
        async with sdk.open_session(
            SessionSpec(completion_verification_strategy="finisher").with_resume("abc"),
            roots=scratch,
            mode="attach",
        ):
            pass

    with pytest.raises(SessionSpecError, match="completion_verification_effort"):
        async with sdk.open_session(
            SessionSpec(completion_verification_effort="high").with_resume("abc"),
            roots=scratch,
            mode="attach",
        ):
            pass

    with pytest.raises(SessionSpecError, match="completion_screenshot_provider"):
        async with sdk.open_session(
            SessionSpec(completion_screenshot_provider=lambda: None).with_resume("abc"),
            roots=scratch,
            mode="attach",
        ):
            pass


@pytest.mark.asyncio
async def test_open_session_include_resources_catalog_and_sync_bash_without_jobs(
    scratch: SessionRoots, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``SessionSpec(include_resources_catalog=False)`` suppresses interactive
    ``<guides>``/``<skills>``/``<resource_recommendations>`` catalogs and
    ``guide://``/``skill://`` directives while keeping ``read('spill://...')``,
    ``read('scratchpad://...')``, and deferred ``<mcps>`` discovery functional.
    Separately, omitting ``jobs`` from the tool surface strips ``background``
    from ``bash``'s schema and sets ``allow_background_jobs=False``."""
    from local_operator.harness.subagent import _build_child_session
    from local_operator.harness.types import Message, TextContent
    from local_operator.mcp.manager import McpLoadResult, McpManager
    from local_operator.tools.spill import get_store

    # 1) Preloaded-only MCP + include_resources_catalog=False + no `jobs`:
    # zero guides/skills/recs/<mcps>, bash omits `background`, spill:// &
    # scratchpad:// reads still work end-to-end.
    async def _preload_only_discover(self: McpManager) -> McpLoadResult:
        self._configs = {"desktop": cast(Any, type("Cfg", (), {"preload_tools": True})())}
        self._build_tool(
            "desktop",
            {
                "name": "ping",
                "description": "Ping desktop",
                "inputSchema": {"type": "object", "properties": {}},
            },
            deferred=False,
        )
        self._rebuild_agent_names()
        self._tools_by_server["desktop"] = list(self._tool_by_origin.values())
        return McpLoadResult(tools=self.get_tools(), errors={})

    monkeypatch.setattr(McpManager, "discover_and_connect", _preload_only_discover)
    # Prevent ambient host MCP files (~/.claude.json) from injecting extra servers.
    monkeypatch.setattr(
        "local_operator.mcp.config.load_all_mcp_configs",
        lambda cwd, boundary=None: (
            {"desktop": cast(Any, type("Cfg", (), {"preload_tools": True})())},
            {},
        ),
    )

    async with sdk.open_session(
        _mock_spec(
            tools=("read", "write", "bash", "mcp__desktop_ping"),
            approvals=ApprovalPolicy.auto(),
            include_tool_intent=False,
            include_resources_catalog=False,
        ),
        roots=scratch,
    ) as sess_off:
        s_off = cast(Any, sess_off)
        await s_off._transcript.append_message(
            Message(role="user", content=[TextContent(text="Create a PDF report and debug it.")])
        )
        blocks_off = await s_off._prepare_system_blocks(commit_state=False)
        for forbidden in (
            "<guides>",
            "<skills>",
            "<resource_recommendations>",
            "<mcps>",
            "guide://",
            "skill://",
            "### Resources",
        ):
            assert forbidden not in blocks_off[0], forbidden
            assert forbidden not in blocks_off[3], forbidden
        assert "`spill://` handle" in blocks_off[0]
        assert "`read scratchpad://` lists it." in blocks_off[0]

        # `bash` omits `background` and sets allow_background_jobs=False when `jobs` is absent.
        bash_off = next(t for t in s_off._tools if t.name == "bash")
        assert "background" not in bash_off.parameters.get("properties", {})
        tool_ctx = s_off._build_tool_context()
        assert tool_ctx.allow_background_jobs is False

        # Real `read` on scratchpad:// and spill:// still works end-to-end.
        read_tool = next(t for t in s_off._tools if t.name == "read")
        write_tool = next(t for t in s_off._tools if t.name == "write")
        w_res = await write_tool.execute(
            "w1", {"path": "scratchpad://notes.txt", "content": "hello pad"}, None, None, tool_ctx
        )
        assert not w_res.is_error
        r_pad = await read_tool.execute(
            "r1", {"path": "scratchpad://notes.txt"}, None, None, tool_ctx
        )
        assert not r_pad.is_error and "hello pad" in r_pad.text

        meta = get_store().write("line-alpha\n" * 600, tool_name="bash")
        assert meta is not None
        r_spill = await read_tool.execute(
            "r2", {"path": f"spill://{meta.digest}?q=line-alpha"}, None, None, tool_ctx
        )
        assert not r_spill.is_error and "line-alpha" in r_spill.text

        # Delegated child inherits include_resources_catalog=False.
        child = await _build_child_session(
            label="child-no-catalog",
            prompt="check",
            parent_session=s_off,
            model_spec=None,
            job_id="job-no-catalog",
        )
        try:
            assert child._include_resources_catalog is False
            child_blocks = await child._prepare_system_blocks(commit_state=False)
            assert "<guides>" not in child_blocks[3]
            assert "guide://" not in child_blocks[0]
        finally:
            await child.dispose()

    # 2) Deferred MCP server (preload_tools=False) + include_resources_catalog=False:
    # <mcps> discovery is preserved while <guides>/<skills> stay suppressed.
    monkeypatch.setattr(
        "local_operator.mcp.config.load_all_mcp_configs",
        lambda cwd, boundary=None: (
            {"lazy_svc": cast(Any, type("Cfg", (), {"preload_tools": False})())},
            {},
        ),
    )

    async def _deferred_discover(self: McpManager) -> McpLoadResult:
        self._configs = {"lazy_svc": cast(Any, type("Cfg", (), {"preload_tools": False})())}
        self._rebuild_agent_names()
        return McpLoadResult(tools=[], errors={})

    monkeypatch.setattr(McpManager, "discover_and_connect", _deferred_discover)

    async with sdk.open_session(
        _mock_spec(
            tools=("read", "bash", "jobs"),
            approvals=ApprovalPolicy.auto(),
            include_resources_catalog=False,
        ),
        roots=scratch,
    ) as sess_deferred:
        s_def = cast(Any, sess_deferred)
        await s_def._transcript.append_message(
            Message(role="user", content=[TextContent(text="Inspect services")])
        )
        blocks_def = await s_def._prepare_system_blocks(commit_state=False)
        assert "<mcps>" in blocks_def[3]
        assert "`<mcps>` names MCP servers" in blocks_def[0]
        assert "<guides>" not in blocks_def[3]
        assert "guide://" not in blocks_def[0]
        # With `jobs` present, `bash` keeps `background` and allow_background_jobs=True.
        bash_on = next(t for t in s_def._tools if t.name == "bash")
        assert "background" in bash_on.parameters.get("properties", {})
        assert s_def._build_tool_context().allow_background_jobs is True

    # 3) Interactive default (include_resources_catalog=True) preserves guides/skills.
    async with sdk.open_session(
        _mock_spec(tools=("read", "bash", "jobs"), approvals=ApprovalPolicy.auto()),
        roots=scratch,
    ) as sess_default:
        s_on = cast(Any, sess_default)
        blocks_on = await s_on._prepare_system_blocks(commit_state=False)
        assert "guide://app-files" in blocks_on[0]
        assert "### Resources" in blocks_on[0]
        assert "<guides>" in blocks_on[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "approvals",
    [
        ApprovalPolicy.refuse(),
        ApprovalPolicy.auto(),
        ApprovalPolicy.declared(["read"]),
        ApprovalPolicy.callback(_never_gate),
    ],
    ids=["refuse", "auto", "declared", "callback"],
)
async def test_attach_refuses_every_non_default_approval_policy(
    scratch: SessionRoots,
    monkeypatch: pytest.MonkeyPatch,
    approvals: ApprovalPolicy,
) -> None:
    """A policy attach cannot install must be refused, never silently inert.

    ``mode="attach"`` returns before ``_install_approval_policy``, so the only
    policy it may accept is the default ``refuse()`` (the preset of a spec
    that never mentioned approvals). Every other enum value is refused BEFORE
    any construction — one parametrized case per preset, because a check that
    only works for one of them is exactly the bug this test pins — and the
    private preflight is exercised directly, which is where the fix lives.
    """
    from local_operator import session_factory

    created: list[dict[str, Any]] = []

    class FakeViewer:
        owns_runtime = False

        async def dispose(self) -> None:
            pass

    async def fake_create(session_args, *managers, **kwargs):
        created.append(dict(kwargs))
        return FakeViewer()

    monkeypatch.setattr(session_factory, "create_session", fake_create)
    spec = SessionSpec(resume="abc123def456", approvals=approvals)

    if approvals == ApprovalPolicy.refuse():
        async with sdk.open_session(spec, roots=scratch, mode="attach") as attached:
            assert isinstance(attached, FakeViewer)
        assert created, "the default policy must leave attach usable"
        return

    with pytest.raises(SessionSpecError, match="Offending fields: approvals"):
        sdk._refuse_attach_extras(spec)
    with pytest.raises(SessionSpecError, match="approval policies"):
        async with sdk.open_session(spec, roots=scratch, mode="attach"):
            pass
    assert not created, "the refusal must land before any construction"


@pytest.mark.asyncio
async def test_attach_in_a_root_without_hosting_names_both_blockers(
    scratch: SessionRoots,
) -> None:
    """Q-2 (QA round 1): the attach remedy must survive a hosting-less root.

    ``create_session``'s cold-attach fall-through hits the hosting preflight
    BEFORE the viewer check can produce "no live runtime is serving …", so in
    a root with nothing to start a runtime with, the refusal must still say
    BOTH facts — the id has no live runtime, and this root cannot start one —
    not just the lower-level "Hosting platform is not configured."
    """
    with pytest.raises(SessionSpecError, match="no live runtime is serving") as raised:
        async with sdk.open_session(
            SessionSpec().with_resume("abc123def456"), roots=scratch, mode="attach"
        ):
            pass
    message = str(raised.value)
    assert "cannot start" in message
    assert "Hosting platform is not configured" in message, "the cause stays in the message"


# --- events adapter ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_events_stream_delivers_unsubscribes_and_survives_handler_errors() -> None:
    class FakeSession:
        def __init__(self) -> None:
            self.handlers: list[Any] = []
            self.unsubscribed = 0

        def subscribe(self, handler: Any) -> Any:
            self.handlers.append(handler)

            def unsubscribe() -> None:
                self.unsubscribed += 1

            return unsubscribe

    session = FakeSession()
    stream = sdk.events(session)
    handler = session.handlers[0]
    handler("one")
    handler("two")
    assert await stream.__anext__() == "one"
    assert await stream.__anext__() == "two"

    await stream.aclose()
    assert session.unsubscribed == 1
    with pytest.raises(StopAsyncIteration):
        await stream.__anext__()
    await stream.aclose()  # idempotent
    assert session.unsubscribed == 1, "close must not unsubscribe twice"

    # The async-with spelling.
    session2 = FakeSession()
    async with sdk.events(session2) as stream2:
        session2.handlers[0]("x")
        assert await stream2.__anext__() == "x"
    assert session2.unsubscribed == 1


# --- pinned surface ---------------------------------------------------------------


def test_public_surface_is_pinned() -> None:
    """Additive-stable means the names and shapes are pinned by a test.

    ``__all__`` exactly; every name resolves (the PEP 562 table stays
    complete); the re-export identity holds; and the four entry points keep
    their parameter names and kinds, which callers write against.
    """
    assert sdk.__all__ == [
        "AgentEvent",
        "ApprovalPolicy",
        "AuxiliaryUsageReceipt",
        "PublicResearchPolicy",
        "auxiliary_usage",
        "raw_public_evidence",
        "EngageOutcome",
        "Errand",
        "EventHandler",
        "MarkdownSchema",
        "PeerMessageErrand",
        "PromptErrand",
        "RequestAdmission",
        "RequestAdmissionRefused",
        "SessionEventStream",
        "SessionIsolationError",
        "SessionOpenRefused",
        "SessionRoots",
        "SessionSpec",
        "SessionSpecError",
        "SteerErrand",
        "ViewerSessionProtocol",
        "VerifierEvidence",
        "VerifierEvidenceItem",
        "WakeErrand",
        "WarmErrand",
        "decode_output",
        "deliver",
        "events",
        "format_event_trace",
        "open_session",
        "spawn_session",
        "trace_events",
        "SessionProtocol",
    ]
    for name in sdk.__all__:
        assert getattr(sdk, name) is not None, name
    with pytest.raises(AttributeError):
        sdk.no_such_export  # noqa: B018

    from local_operator.harness.request_admission import (
        RequestAdmission,
        RequestAdmissionRefused,
    )
    from local_operator.session.runtime.launch import PromptErrand as Direct

    assert sdk.PromptErrand is Direct
    assert sdk.RequestAdmission is RequestAdmission
    assert sdk.RequestAdmissionRefused is RequestAdmissionRefused

    def params(func: Any) -> list[tuple[str, str]]:
        return [(p.name, p.kind.name) for p in inspect.signature(func).parameters.values()]

    P = "POSITIONAL_OR_KEYWORD"
    K = "KEYWORD_ONLY"
    # The private evaluation flag has a separate owner/transport test; it
    # isn't a compatibility commitment on the stable SDK signature.
    assert [p for p in params(sdk.open_session) if p[0] != "warm_tool_prefix"] == [
        ("spec", P),
        ("roots", K),
        ("mode", K),
        ("allow_multi_root", K),
        ("verbose", K),
    ]
    assert params(sdk.spawn_session) == [
        ("spec", P),
        ("roots", K),
        ("errand", K),
        ("deadline_s", K),
        ("allow_multi_root", K),
    ]
    assert params(sdk.deliver) == [
        ("session_id", P),
        ("roots", K),
        ("errand", K),
        ("deadline_s", K),
        ("allow_multi_root", K),
    ]
    assert params(sdk.events) == [("session", P)]
    assert params(sdk.format_event_trace) == [("event", P)]
    assert params(sdk.trace_events) == [("session", P), ("logger", K), ("stream", K)]


# --- output contract enforcement ---------------------------------------------------


@pytest.mark.asyncio
async def test_open_session_applies_the_output_contract_through_the_session_method(
    scratch: SessionRoots,
) -> None:
    """A spec's ``output_*`` fields reach the SAME post-open method exec
    installs them with, before the first turn — and the contract is announced
    in the session's system blocks (otherwise every first attempt is a coin
    flip)."""
    async with sdk.open_session(
        _mock_spec(
            output_format="json",
            output_schema={"type": "object", "required": ["name"]},
            output_retries=1,
        ),
        roots=scratch,
    ) as session:
        concrete = cast(Any, session)
        contract = concrete._output_contract
        assert contract is not None
        assert contract.format == "json"
        assert contract.max_attempts == 2
        blocks = await concrete._prepare_system_blocks(commit_state=False)
        assert contract.system_block() in blocks
        assert any('"required"' in block for block in blocks)


@pytest.mark.asyncio
async def test_open_session_refuses_a_contract_it_cannot_build(scratch: SessionRoots) -> None:
    """The common ``OutputContract`` validation, surfaced as ``SessionSpecError``
    (the spec surface's own error class) rather than a bare ValueError."""
    from local_operator.output_contract import MarkdownSchema

    with pytest.raises(SessionSpecError, match="MarkdownSchema applies to format"):
        async with sdk.open_session(
            _mock_spec(output_format="json", output_schema=MarkdownSchema()), roots=scratch
        ):
            pass


@pytest.mark.asyncio
async def test_spawn_refuses_output_enforcement_with_a_named_remedy(
    scratch: SessionRoots, monkeypatch: pytest.MonkeyPatch
) -> None:
    import local_operator.session.runtime.launch as launch_mod

    async def fake_engage(*args, **kwargs):  # pragma: no cover — must not run
        raise AssertionError("engage must not be reached")

    monkeypatch.setattr(launch_mod, "engage_runtime", fake_engage)
    with pytest.raises(SessionSpecError, match="cannot carry output enforcement"):
        await sdk.spawn_session(
            _mock_spec(output_format="json"),
            roots=scratch,
            errand=launch_mod.PromptErrand(text="go"),
        )


@pytest.mark.parametrize("timeout", [None, 5.0])
def test_attach_refuses_a_first_prompt_mcp_wait_it_could_never_apply(timeout: Any) -> None:
    """The wait runs in the OWNER's turn loop; a viewer's value would be inert."""
    with pytest.raises(SessionSpecError, match="mcp_ready_timeout_s"):
        sdk._refuse_attach_extras(SessionSpec(resume="abc123def456", mcp_ready_timeout_s=timeout))
    # The default is what a spec that never mentioned it carries: accepted.
    sdk._refuse_attach_extras(SessionSpec(resume="abc123def456"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("overrides", "policy", "bound"),
    [
        ({}, "all", 30.0),
        ({"mcp_ready_timeout_s": 4}, "all", 4.0),
        ({"mcp_ready_timeout_s": None}, "off", None),
    ],
)
async def test_open_session_hands_the_first_prompt_mcp_wait_to_the_session(
    scratch: SessionRoots, overrides: dict[str, Any], policy: str, bound: float | None
) -> None:
    """Shape only: the SDK sets the session's first-turn MCP policy; the wait
    itself is the session's gate (``test_declared_mcp_ready.py`` pins it, and
    ``tests/e2e/test_sdk_first_prompt_mcp_ready_e2e.py`` drives it for real)."""
    async with sdk.open_session(_mock_spec(**overrides), roots=scratch) as session:
        session = cast(Any, session)
        assert session._first_turn_mcp_wait == policy
        assert session._first_turn_mcp_timeout_s == bound


def test_attach_refuses_output_enforcement() -> None:
    """An attach spec that carried enforcement would be inert by construction:
    the viewer never installs owner-side state. Refused, never silently set."""
    with pytest.raises(SessionSpecError, match="the owning runtime decides"):
        sdk._refuse_attach_extras(SessionSpec(resume="abc123def456", output_format="json"))


def test_the_output_contract_helpers_are_lazy_reexports() -> None:
    """``decode_output``/``MarkdownSchema`` resolve through the PEP 562 table
    to the contract module's own objects (identity, not a copy)."""
    from local_operator import output_contract

    assert sdk.decode_output is output_contract.decode_output
    assert sdk.MarkdownSchema is output_contract.MarkdownSchema


# SDK4 pins keyed consumption at the public API, not the presence of a key near
# a raise. A fake factory isolates credentials/providers; the SDK's validation,
# scoping, attachment, declaration and disposal branches remain executable.
_SDK4_NAMESPACE = "wire.errors.sdk_startup"
_SDK4_CASES = (
    "attach_hosting_unconfigured",
    "attach_runtime_missing",
    "profile_attach_failed",
    "tool_inventory_mismatch",
)
_SDK4_OPAQUE = "  producer {opaque} 'quoted' %(token)s Ω\n"


@pytest.fixture
def sdk4_boundary(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from local_operator import agents, config, exec_startup, session_factory
    from local_operator.i18n import resolve

    # Our local --basetemp is a durable, session-owned scratchpad. CI may use
    # TMPDIR, so volatile is explicitly allowed for that fixture portability.
    # HOME changes only inside the Python fixture, never for git/gh/keychain.
    home = tmp_path / "sdk4-home"
    root = home / "config"
    work = home / "work"
    agent_home = home / "agents"
    for directory in (root, work, agent_home):
        directory.mkdir(parents=True, exist_ok=True)
    payload = b"values:\n  language: en\n"
    (root / "config.yml").write_bytes(payload)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.setenv("LOCAL_OPERATOR_HOME", str(agent_home))
    for name in tuple(os.environ):
        if name.startswith("CMUX_") or name in (
            "XPC_FLAGS",
            "LOP_LANG",
            "LOP_I18N",
            "LANG",
            "LC_ALL",
            "LC_MESSAGES",
        ):
            monkeypatch.delenv(name, raising=False)
    from local_operator import agent_shell

    for name in (
        agent_shell.AGENT_SHELL_ENV,
        agent_shell.MAY_DELEGATE_ENV,
        agent_shell.ALLOW_NESTED_SESSION_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    roots = SessionRoots(config_dir=root, agent_home=agent_home, cwd=work, allow_volatile=True)
    state = SimpleNamespace(
        values={"language": "en"},
        reads=0,
        managers=0,
        calls=[],
        disposed=0,
        profile_calls=[],
        inventory_calls=[],
        case=None,
    )

    class Manager:
        def __init__(self, *, config_dir):
            assert config_dir == root
            state.managers += 1

        def get_config(self):
            state.reads += 1
            return SimpleNamespace(values=state.values)

    class Session:
        @property
        def owns_runtime(self):
            return state.case == "attach_runtime_missing"

        async def dispose(self):
            state.disposed += 1

        def attach_agent_profile(self, profile):
            state.profile_calls.append(profile)
            return state.case != "profile_attach_failed"

        def set_tool_inventory(self, inventory, *, unattended):
            state.inventory_calls.append((tuple(inventory), unattended))

        def set_approval_handler(self, gate):
            state.approval_handler = gate

        def set_first_turn_mcp_wait(self, timeout_s):
            state.mcp_ready_timeout_s = timeout_s

        def exempt_owed_reply(self):
            state.owed_reply_exempt = True

    state.session = Session()
    state.cause = session_factory.HostingNotConfiguredError(_SDK4_OPAQUE)

    async def factory(args, manager, registry, **kwargs):
        assert os.environ["LOCAL_OPERATOR_CONFIG_DIR"] == str(root)
        assert os.environ["LOCAL_OPERATOR_HOME"] == str(agent_home)
        state.calls.append(kwargs)
        if state.case == "attach_hosting_unconfigured":
            raise state.cause
        return state.session

    monkeypatch.setattr(config, "ConfigManager", Manager)
    monkeypatch.setattr(agents, "AgentRegistry", lambda **kwargs: object())
    monkeypatch.setattr(exec_startup, "resolve_startup", lambda args: None)
    monkeypatch.setattr(session_factory, "create_session", factory)
    monkeypatch.setattr(resolve, "config_value", lambda *args: pytest.fail("implicit config read"))
    state.roots = roots
    state.config_bytes = payload
    return state


def _sdk4_spec(case):
    if case.startswith("attach_"):
        return SessionSpec(resume="sdk4-'Ω-{id}-%(x)s"), "attach"
    if case == "profile_attach_failed":
        return SessionSpec(profile="sdk4-'Ω-{role}-%(x)s"), "own"
    return SessionSpec(tools=("read",), approvals=ApprovalPolicy.declared(["grep"])), "own"


def _sdk4_params(case, spec):
    if case == "attach_hosting_unconfigured":
        return {"resume": repr(spec.resume), "error": _SDK4_OPAQUE}
    if case == "attach_runtime_missing":
        return {"resume": repr(spec.resume)}
    if case == "profile_attach_failed":
        return {"profile": repr(spec.profile)}
    return {"spec_tools": str(spec.tools), "policy_tools": str(spec.approvals.tools)}


def _sdk4_english(case, spec):
    # The baseline f-strings, copied from 4c780f7f, are deliberately independent
    # of generated functions: this oracle catches punctuation/quoting drift.
    if case == "attach_hosting_unconfigured":
        return (
            f"no live runtime is serving {spec.resume!r}, and this root cannot start "
            f"one: {_SDK4_OPAQUE} Configure hosting for this root (its config.yml), then "
            "engage the id with spawn_session()/deliver() and attach once a runtime exists."
        )
    if case == "attach_runtime_missing":
        return (
            f"no live runtime is serving {spec.resume!r}; open it with "
            "mode='own' to run it in this process, or engage it first with "
            "spawn_session()/deliver() and attach once a runtime exists."
        )
    if case == "profile_attach_failed":
        return f"Could not attach profile {spec.profile!r}"
    return (
        f"spec.tools {spec.tools} and ApprovalPolicy.declared({spec.approvals.tools}) "
        "name different inventories; state the run's reach once"
    )


async def _sdk4_assert_refusal(state, case, expected):
    from local_operator.i18n import text

    state.case = case
    state.reads = state.disposed = 0
    state.calls.clear()
    state.profile_calls.clear()
    state.inventory_calls.clear()
    spec, mode = _sdk4_spec(case)
    active = text.active_locale()
    with pytest.raises(SessionSpecError) as caught:
        async with sdk.open_session(spec, roots=state.roots, mode=mode):
            pytest.fail("startup refusal yielded a session")
    error = caught.value
    assert type(error) is SessionSpecError and isinstance(error, ValueError)
    assert not hasattr(error, "code") and not hasattr(error, "params")
    assert str(error) == expected and error.args == (expected,)
    assert error.__cause__ is (state.cause if case == "attach_hosting_unconfigured" else None)
    assert state.disposed == (1 if case == "attach_runtime_missing" else 0)
    assert len(state.calls) == 1 and state.calls[0]["has_ui"] == (mode == "attach")
    assert state.profile_calls == ([spec.profile] if case == "profile_attach_failed" else [])
    assert state.inventory_calls == []
    assert text.active_locale() == active
    assert (state.roots.config_path / "config.yml").read_bytes() == state.config_bytes


@pytest.mark.asyncio
@pytest.mark.parametrize("case", _SDK4_CASES)
async def test_sdk4_baseline_english_contract(sdk4_boundary, case):
    spec, _ = _sdk4_spec(case)
    await _sdk4_assert_refusal(sdk4_boundary, case, _sdk4_english(case, spec))


@pytest.mark.asyncio
@pytest.mark.parametrize("case", _SDK4_CASES)
async def test_sdk4_catalogue_marker_reaches_public_exception(sdk4_boundary, monkeypatch, case):
    from local_operator.i18n import messages

    spec, _ = _sdk4_spec(case)
    params = _sdk4_params(case, spec)
    marker = "SDK4-MARKER Ω %(literal)s " + " | ".join("{" + p + "}" for p in params)
    original = messages._lookup
    monkeypatch.setattr(
        messages,
        "_lookup",
        lambda locale, namespace, code: (
            marker if code == f"{_SDK4_NAMESPACE}.{case}" else original(locale, namespace, code)
        ),
    )
    expected = "SDK4-MARKER Ω %(literal)s " + " | ".join(params.values())
    await _sdk4_assert_refusal(sdk4_boundary, case, expected)
    assert sdk4_boundary.reads == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("case", _SDK4_CASES)
@pytest.mark.parametrize(
    "mutation", ["literal", "wrong_key", "wrong_parameter", "prefix", "suffix", "catalogue_marker"]
)
async def test_sdk4_execution_oracle_rejects_broken_consumers(
    sdk4_boundary, monkeypatch, case, mutation
):
    import ast
    import textwrap

    from local_operator.i18n import messages

    # Compile JUST the current function in memory; never copy sdk.py or edit a
    # consumer on disk. Controls corrupt executable data flow, not an AST count.
    source = textwrap.dedent(inspect.getsource(sdk._build_session))
    tree = ast.parse(source)
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
            calls = [
                n
                for n in ast.walk(node.exc)
                if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr == case
            ]
            if calls:
                found.append((node, calls[0]))
    assert len(found) == 1, "one executable keyed raise must exist for this refusal"
    raised, keyed = found[0]
    spec, _ = _sdk4_spec(case)
    if mutation == "literal":
        raised.exc.args[0] = ast.Constant(_sdk4_english(case, spec))
    elif mutation == "wrong_key":
        keyed.func.attr = (
            "profile_attach_failed" if case != "profile_attach_failed" else "attach_runtime_missing"
        )
        keyed.keywords = [
            ast.keyword(
                arg="profile" if case != "profile_attach_failed" else "resume",
                value=ast.Constant("wrong"),
            )
        ]
    elif mutation == "wrong_parameter":
        keyed.keywords[0].value = ast.Constant("CORRUPTED-PARAMETER")
    elif mutation == "prefix":
        raised.exc.args[0] = ast.BinOp(
            left=ast.Constant("CORRUPTED-PREFIX "), op=ast.Add(), right=raised.exc.args[0]
        )
    elif mutation == "suffix":
        raised.exc.args[0] = ast.BinOp(
            left=raised.exc.args[0], op=ast.Add(), right=ast.Constant(" CORRUPTED-SUFFIX")
        )
    ast.fix_missing_locations(tree)
    namespace = dict(sdk.__dict__)
    exec(compile(tree, "<sdk4-counterfactual>", "exec"), namespace)
    monkeypatch.setattr(sdk, "_build_session", namespace["_build_session"])
    params = _sdk4_params(case, spec)
    marker = "CONTROL " + " | ".join("{" + p + "}" for p in params)
    original = messages._lookup
    monkeypatch.setattr(
        messages,
        "_lookup",
        lambda locale, namespace, code: (
            ("CORRUPTED-CATALOGUE" if mutation == "catalogue_marker" else marker)
            if code == f"{_SDK4_NAMESPACE}.{case}"
            else original(locale, namespace, code)
        ),
    )
    expected = "CONTROL " + " | ".join(params.values())
    with pytest.raises(AssertionError):
        await _sdk4_assert_refusal(sdk4_boundary, case, expected)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", _SDK4_CASES)
@pytest.mark.parametrize(
    "values, environ, resolved, rendered",
    [
        *[
            ({"language": locale}, {}, locale, locale)
            for locale in ("en", "fr", "es", "ru", "vi", "hi")
        ],
        ({}, {"LOP_LANG": "es"}, "es", "es"),
        ({"language": 7}, {"LOP_LANG": "vi"}, "vi", "vi"),
        ({"language": []}, {"LC_ALL": "ru_RU.UTF-8"}, "ru", "ru"),
        ({"language": "auto"}, {"LANG": "hi_IN.UTF-8"}, "hi", "hi"),
        ({}, {}, "en", "en"),
        # zh-CN: the selected locale is zh-CN; whether its `sdk_startup` child
        # answers itself or falls back to en is read from the tree above. The
        # "unknown" arm below is the genuinely unshipped tag that exercises the
        # English-only selection path.
        ({"language": "zh-CN"}, {}, "zh-CN", "zh-CN"),
        ({"language": "ur"}, {}, "ur", "ur"),
        ({"language": "unknown"}, {}, "en", "en"),
        ({"language": "fr"}, {"LOP_LANG": "es"}, "fr", "fr"),
        ({"language": "fr"}, {"LOP_I18N": "0"}, "en", "en"),
    ],
)
async def test_sdk4_explicit_locale_and_english_child_fallback(
    sdk4_boundary, monkeypatch, case, values, environ, resolved, rendered
):
    from local_operator.i18n import catalogues, messages, resolve
    from local_operator.i18n import runtime as i18n_runtime

    # The expectation is derived from the COMMITTED TREE, not from a belief about
    # which locales are translated today: a locale whose `sdk_startup` file carries
    # the case's key answers from itself (one lookup, its own wording); one that
    # does not falls back to English (lookups `[rendered, "en"]`, English wording).
    # Hand-listing the untranslated locales is what reddened every translation
    # wave (ru/vi/hi/ur) that landed this namespace. The absent path is pinned
    # independently of the tree by the synthetic-root test below.
    code = f"{_SDK4_NAMESPACE}.{case}"
    translated = None
    if rendered != "en":
        try:
            translated = catalogues.load_catalogue(rendered, _SDK4_NAMESPACE).get(code)
        except (catalogues.CatalogueNotFound, catalogues.CatalogueInvalid):
            translated = None

    sdk4_boundary.values = values
    for name, value in environ.items():
        monkeypatch.setenv(name, value)
    original_resolve = resolve.resolve_language
    original_render = messages.render
    original_lookup = messages._lookup
    observed = []
    lookups = []

    def resolve_explicit(language):
        assert language is not None
        assert language == (
            values["language"]
            if isinstance(values.get("language"), str)
            else resolve.DEFAULT_LANGUAGE
        )
        return original_resolve(language, system="Linux", environ=environ)

    def render_explicit(code, params, *, locale):
        observed.append(locale)
        return original_render(code, params, locale=locale)

    def lookup(locale, namespace, code):
        lookups.append(locale)
        return original_lookup(locale, namespace, code)

    monkeypatch.setattr(resolve, "resolve_language", resolve_explicit)
    monkeypatch.setattr(messages, "render", render_explicit)
    monkeypatch.setattr(messages, "_lookup", lookup)
    spec, _ = _sdk4_spec(case)
    if translated is None:
        expected = _sdk4_english(case, spec)
        expected_lookups = ["en"] if rendered == "en" else [rendered, "en"]
    else:
        # Formatted from the catalogue's own string, not through `messages.render`,
        # so the oracle stays independent of the path under test.
        expected = i18n_runtime.render_message(translated, _sdk4_params(case, spec), rendered)
        expected_lookups = [rendered]
    await _sdk4_assert_refusal(sdk4_boundary, case, expected)
    assert observed == [resolved]
    assert lookups == expected_lookups
    assert sdk4_boundary.reads == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("case", _SDK4_CASES)
async def test_sdk4_absent_child_namespace_falls_back_to_english(
    sdk4_boundary, monkeypatch, tmp_path, case
):
    """The fallback itself, with the absence CONSTRUCTED rather than read off the tree.

    The tree-derived test above stops exercising the English fallback for a locale
    once that locale ships `sdk_startup`; this one keeps proving the mechanism
    whatever the catalogues contain. The root holds only the English source plus an
    unrelated sibling file for `ru`, so the lookup misses on the NAMESPACE.
    """
    from local_operator.i18n import catalogues, messages

    synthetic = tmp_path / "sdk4-catalogues"
    (synthetic / "en").mkdir(parents=True)
    (synthetic / "ru").mkdir()
    (synthetic / "ru" / "wire.unrelated.json").write_text("{}")
    (synthetic / "en" / f"{_SDK4_NAMESPACE}.json").write_bytes(
        (catalogues.catalogue_root() / "en" / f"{_SDK4_NAMESPACE}.json").read_bytes()
    )
    monkeypatch.setattr(catalogues, "catalogue_root", lambda: synthetic)
    sdk4_boundary.values = {"language": "ru"}
    lookups = []
    original_lookup = messages._lookup

    def lookup(locale, namespace, code):
        lookups.append(locale)
        return original_lookup(locale, namespace, code)

    monkeypatch.setattr(messages, "_lookup", lookup)
    spec, _ = _sdk4_spec(case)
    await _sdk4_assert_refusal(sdk4_boundary, case, _sdk4_english(case, spec))
    assert lookups == ["ru", "en"]


#: The pre-change English cause clause, copied here rather than imported so the
#: oracle cannot drift with the implementation it judges.
_SDK4_OWNED_CAUSE = "Hosting platform is not configured."


@pytest.mark.asyncio
async def test_sdk4_owned_hosting_cause_renders_in_the_selected_locale(
    sdk4_boundary, monkeypatch, tmp_path
):
    """The ONE cause clause we author must not stay English inside a translated frame.

    The exception keeps its English ``str``/args on purpose (callers classify by
    type and the CLI reports the legacy message), so the refusal's ``{error}``
    slot used to splice that English sentence into a catalogue-rendered,
    localized sentence — English in the middle of e.g. a French refusal.

    Construction, not a shipped translation: the synthetic root carries the real
    English files plus a marker-only ``fr`` cause file, so this proves the seam
    whatever translation waves have landed. The English arm is the byte control:
    with the default locale the composed refusal must equal the pre-change
    baseline exactly, and a SUBCLASS (a different condition with dynamic text)
    must still pass through verbatim.
    """
    from local_operator.i18n import catalogues
    from local_operator.session_factory import (
        HostingNotConfiguredError,
        HostingUnknownError,
    )

    root = tmp_path / "sdk4-hosting-catalogues"
    (root / "en").mkdir(parents=True)
    (root / "fr").mkdir()
    for name in ("wire.errors.hosting.json", "wire.errors.sdk_startup.json"):
        (root / "en" / name).write_bytes((catalogues.catalogue_root() / "en" / name).read_bytes())
    marker = "FR-CAUSE-MARKER."
    (root / "fr" / "wire.errors.hosting.json").write_text(
        json.dumps({"wire.errors.hosting.not_configured": marker}), encoding="utf-8"
    )
    monkeypatch.setattr(catalogues, "catalogue_root", lambda: root)
    case = "attach_hosting_unconfigured"
    spec, _ = _sdk4_spec(case)
    baseline = _sdk4_english(case, spec)

    for language, cause, clause in (
        ("en", HostingNotConfiguredError(_SDK4_OWNED_CAUSE), _SDK4_OWNED_CAUSE),
        ("fr", HostingNotConfiguredError(_SDK4_OWNED_CAUSE), marker),
        ("fr", HostingUnknownError("Unsupported hosting platform: nope"), None),
    ):
        sdk4_boundary.values = {"language": language}
        sdk4_boundary.cause = cause
        expected = baseline.replace(_SDK4_OPAQUE, clause if clause is not None else str(cause))
        await _sdk4_assert_refusal(sdk4_boundary, case, expected)
        # The English sentence survives only as the rendered English clause or as
        # an opaque subclass's own text — never inside a translated refusal.
        assert (str(cause) in expected) == (language == "en" or clause is None)


def test_sdk4_hosting_cause_english_source_is_the_exceptions_own_sentence() -> None:
    """Ownership is decided by matching the catalogued English source to the
    sentence the real hosting preflight raises with — so the two cannot drift.

    Driven through the production preflight, not a hand-built exception: if
    ``resolve_hosting_model``'s literal moves, the SDK stops recognizing its own
    cause and silently goes back to English, which is the regression this pins.
    """

    from local_operator.config import ConfigManager
    from local_operator.i18n import catalogues
    from local_operator.session_factory import (
        HostingNotConfiguredError,
        resolve_hosting_model,
    )

    class Unconfigured:
        def get_config_value(self, name, default=None):
            return default

    with pytest.raises(HostingNotConfiguredError) as caught:
        resolve_hosting_model(None, argparse.Namespace(), cast(ConfigManager, Unconfigured()))
    source = catalogues.load_catalogue("en", "wire.errors.hosting")[
        "wire.errors.hosting.not_configured"
    ]
    assert str(caught.value) == source == _SDK4_OWNED_CAUSE


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "positive", ["normal", "profile", "matched_inventory", "attached_existing"]
)
async def test_sdk4_success_never_resolves_or_reads_locale(sdk4_boundary, monkeypatch, positive):
    import builtins

    from local_operator.i18n import messages, resolve, text

    original_import = builtins.__import__
    active = text.active_locale()

    def import_guard(name, globals=None, locals=None, fromlist=(), level=0):
        # A polluted pytest host cannot prove absence in sys.modules. Trace the
        # actual SDK import requests instead, even when Python has cached them.
        if (
            name.startswith("local_operator.i18n")
            and (globals or {}).get("__name__") == sdk.__name__
        ):
            pytest.fail("successful SDK path imported locale machinery")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", import_guard)

    def forbidden(*args, **kwargs):
        pytest.fail("successful SDK startup must not render/read locale")

    monkeypatch.setattr(resolve, "resolve_language", forbidden)
    monkeypatch.setattr(messages, "render", forbidden)
    state = sdk4_boundary
    mode = "own"
    if positive == "profile":
        spec = SessionSpec(profile="sdk4-success")
    elif positive == "matched_inventory":
        spec = SessionSpec(tools=("read",), approvals=ApprovalPolicy.declared(("read",)))
    elif positive == "attached_existing":
        spec = SessionSpec(resume="sdk4-existing")
        mode = "attach"
    else:
        spec = SessionSpec()
    async with sdk.open_session(spec, roots=state.roots, mode=mode) as session:
        assert session is state.session
        assert state.disposed == 0
    assert state.disposed == 1 and state.managers == 1 and state.reads == 0
    assert len(state.calls) == 1 and state.calls[0]["has_ui"] == (mode == "attach")
    assert state.profile_calls == (["sdk4-success"] if positive == "profile" else [])
    assert state.inventory_calls == ([(("read",), True)] if positive == "matched_inventory" else [])
    assert text.active_locale() == active
    assert (state.roots.config_path / "config.yml").read_bytes() == state.config_bytes


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "refusal", ["invalid_mode", "attach_no_resume", "invalid_world", "isolation"]
)
async def test_sdk4_pre_root_refusals_never_construct_or_read_locale(
    sdk4_boundary, monkeypatch, refusal
):
    from local_operator.i18n import messages, resolve

    def forbidden(*args, **kwargs):
        pytest.fail("pre-root refusal must not resolve/render locale")

    monkeypatch.setattr(resolve, "resolve_language", forbidden)
    source_render = messages.render
    source_calls = []

    def source_only(code, params, *, locale=None):
        # Spec input diagnostics are keyed and render in the ACTIVE locale
        # (English here: the autouse fixture restores it); before isolation
        # they must not resolve configuration or construct a scoped manager.
        assert locale == "en"
        source_calls.append(code)
        return source_render(code, params, locale=locale)

    monkeypatch.setattr(
        messages,
        "render",
        source_only if refusal in ("invalid_mode", "attach_no_resume") else forbidden,
    )
    state = sdk4_boundary
    mode = "own"
    spec = SessionSpec()
    expected = SessionSpecError
    if refusal == "invalid_mode":
        # A runtime caller can violate the Literal type; exercise that boundary
        # intentionally rather than weakening open_session's public signature.
        mode = cast(Any, "invalid")
    elif refusal == "attach_no_resume":
        mode = "attach"
    elif refusal == "invalid_world":
        spec = SessionSpec(world_root=state.roots.config_path)
    else:
        from local_operator.session import spec as spec_module

        synthetic_uid_home = state.roots.cwd_path / "synthetic-uid-home"
        monkeypatch.setattr(spec_module, "uid_home_dir", lambda: synthetic_uid_home)
        state.roots = SessionRoots(
            config_dir=synthetic_uid_home / ".local-operator",
            agent_home=state.roots.agent_home_path,
            cwd=state.roots.cwd_path,
            allow_volatile=True,
        )
        expected = SessionIsolationError
    with pytest.raises(expected):
        async with sdk.open_session(spec, roots=state.roots, mode=mode):
            pytest.fail("pre-root refusal yielded a session")
    assert state.calls == [] and state.managers == 0 and state.reads == 0 and state.disposed == 0
    expected_code = {
        "invalid_mode": "wire.errors.sdk_spec.mode_invalid",
        "attach_no_resume": "wire.errors.sdk_spec.attach_resume_required",
    }.get(refusal)
    assert source_calls == ([expected_code] if expected_code else [])


def test_sdk4_import_preserves_lazy_locale_boundary():
    imported = _imported_modules("local_operator.sdk")
    assert not any(name.startswith("local_operator.i18n") for name in imported)


@pytest.mark.asyncio
@pytest.mark.parametrize("language", ["fr", "es", "zh-CN"])
@pytest.mark.parametrize("owned", [True, False])
async def test_sdk4_recovered_frames_use_real_config_and_preserve_raw_cause(
    sdk4_boundary, monkeypatch, language, owned
):
    """Retained translations must compose through the real SDK/config boundary.

    The factory remains isolated exactly as in SDK4: no provider/runtime starts.
    Unlike its marker test, this cell uses shipped frame/cause bytes and a real
    ConfigManager captured before the fixture replaces that class. An owned
    cause localizes only in the human frame; opaque foreign causes and raw
    exception str/args must retain their original bytes.
    """
    from local_operator import config
    from local_operator.i18n import messages
    from local_operator.session_factory import (
        HostingNotConfiguredError,
        HostingUnknownError,
    )

    root = sdk4_boundary.roots.config_dir
    monkeypatch.setattr(config, "ConfigManager", _RealConfigManager)
    manager = _RealConfigManager(config_dir=root)
    manager.set_config_value("language", language)
    raw = _SDK4_OWNED_CAUSE if owned else _SDK4_OPAQUE
    cause = HostingNotConfiguredError(raw) if owned else HostingUnknownError(raw)
    sdk4_boundary.cause = cause
    spec, _ = _sdk4_spec("attach_hosting_unconfigured")
    clause = (
        messages.render("wire.errors.hosting.not_configured", {}, locale=language) if owned else raw
    )
    expected = messages.render(
        "wire.errors.sdk_startup.attach_hosting_unconfigured",
        {"resume": repr(spec.resume), "error": clause},
        locale=language,
    )
    before = (root / "config.yml").read_bytes()
    # The deliberate real-config setup precedes the nonmutation boundary; the
    # shared producer oracle must compare against this snapshot, not seed EN.
    sdk4_boundary.config_bytes = before
    await _sdk4_assert_refusal(sdk4_boundary, "attach_hosting_unconfigured", expected)
    assert str(cause) == raw and cause.args == (raw,)
    assert clause in expected
    assert (raw in expected) is (not owned)
    assert (root / "config.yml").read_bytes() == before
