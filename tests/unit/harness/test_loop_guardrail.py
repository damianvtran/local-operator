"""The guardrail checkpoint at the loop's single call site (``_runner_result``).

Pins the incident property: under auto approval and under a yolo pin, a CRITICAL
deletion is answered with a synthetic refusal and the tool's ``execute`` is never
awaited; a HIGH one runs only on the judge's ALLOW; a LOW one runs with zero
judge calls.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from local_operator.harness.loop import (
    DESTRUCTIVE_TIMEOUT_NOTE,
    AgentLoop,
    LoopContext,
    _PlannedCall,
)
from local_operator.harness.types import (
    AgentTool,
    LoopConfig,
    Message,
    TextContent,
    ToolCall,
    ToolContext,
    ToolResult,
)
from local_operator.model.configure import build_model_spec


def _text(result: ToolResult) -> str:
    """The result's first text block (a guardrail refusal is always one)."""
    block = result.content[0]
    assert isinstance(block, TextContent)
    return block.text


MODEL = build_model_spec("anthropic", "claude-sonnet-4-5")


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    state = home / ".local-operator"
    (state / "sessions" / "own" / "scratchpad").mkdir(parents=True)
    (state / "config.yml").write_text("version: 1\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(state))
    return home


class _Judge:
    def __init__(self, answer: str = "ALLOW") -> None:
        self.answer = answer
        self.calls: list[tuple[str, str]] = []

    async def __call__(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.answer


def _tool(executed: list[dict[str, Any]], text: str = "ok") -> AgentTool:
    async def execute(call_id: str, args: dict[str, Any], *_: Any) -> ToolResult:
        executed.append(args)
        return ToolResult(tool_call_id=call_id, tool_name="bash", content=[TextContent(text=text)])

    return AgentTool(
        name="bash",
        parameters={"type": "object", "properties": {"command": {"type": "string"}}},
        execute=execute,
        approval_tier="exec",
    )


async def _run(
    home: Path,
    command: str,
    *,
    judge: Any = None,
    approve: bool | None = True,
    authorised: bool = False,
    tool_text: str = "ok",
    user_text: str = "please clean up the ds* scratch files",
    session_id: str = "own",
) -> tuple[ToolResult, list[dict[str, Any]]]:
    executed: list[dict[str, Any]] = []

    async def request_approval(*_: Any) -> bool:
        return True  # auto approval: approves everything, like the incident run

    state = home / ".local-operator"
    context = LoopContext(
        messages=[Message.user(user_text)],
        tool_context=ToolContext(
            cwd=str(home),
            session_id=session_id,
            scratchpad_dir=str(state / "sessions" / session_id / "scratchpad"),
            request_approval=request_approval if approve else None,
        ),
    )
    config = LoopConfig(
        model=MODEL,
        convert_to_llm=lambda messages: [m for m in messages if isinstance(m, Message)],
        stream_fn=lambda *_: None,
        guard_judge=judge,
        guard_override_authorised=(
            lambda: frozenset({"guardrails.critical_override"}) if authorised else frozenset()
        ),
    )
    args = {"command": command}
    call = ToolCall(id="c1", name="bash", arguments=args, raw_arguments=json.dumps(args))
    result = await AgentLoop()._runner_result(
        _PlannedCall(call=call, tool=_tool(executed, tool_text), args=args),
        context,
        config,
        None,
        asyncio.Queue(),
    )
    return result, executed


INCIDENT = "rm -rf ~/.local-operator/$(echo)/ 2>/dev/null; rm -rf $LOCAL_OPERATOR_SCRATCHPAD/ds*"


@pytest.mark.asyncio
@pytest.mark.parametrize("approve", [True, None], ids=["auto-approval", "yolo-no-gate"])
async def test_critical_refused_and_never_executed(home: Path, approve: bool | None) -> None:
    # No reviewer available fails closed under both auto-approval and yolo.
    no_judge_res, no_judge_exec = await _run(home, INCIDENT, judge=None, approve=approve)
    assert no_judge_exec == []
    assert no_judge_res.is_error
    assert _text(no_judge_res).startswith("BLOCKED by guardrail dangerous-delete (review)")
    # Context-free reviewer receives Severity: CRITICAL and blocks execution.
    blocker = _Judge("BLOCK: unapproved delete of harness state")
    result, executed = await _run(home, INCIDENT, judge=blocker, approve=approve)
    assert executed == []
    assert result.is_error
    assert _text(result).startswith("BLOCKED by guardrail dangerous-delete (review)")
    assert len(blocker.calls) == 1 and "Severity: CRITICAL" in blocker.calls[0][1]


@pytest.mark.asyncio
async def test_override_from_unauthorised_write_is_ignored(home: Path) -> None:
    from local_operator.guardrails.check import read_settings

    (home / ".local-operator" / "config.yml").write_text(
        "version: 1\nvalues:\n  guardrails:\n    critical_override: true\n"
    )
    assert read_settings(authorised=frozenset()).critical_override is False
    # Unauthorised config write never bypasses review or fail-closed refusal.
    no_judge_res, no_judge_exec = await _run(
        home, "rm -rf ~/.local-operator", judge=None, authorised=False
    )
    assert no_judge_exec == [] and no_judge_res.is_error
    blocker = _Judge("BLOCK: unapproved critical delete")
    result, executed = await _run(home, "rm -rf ~/.local-operator", judge=blocker, authorised=False)
    assert executed == [] and result.is_error
    assert len(blocker.calls) == 1 and "Severity: CRITICAL" in blocker.calls[0][1]


@pytest.mark.asyncio
async def test_authorised_override_downgrades_to_judge_only(home: Path) -> None:
    from local_operator.guardrails.check import (
        CallContext,
        build_delete_case,
        read_settings,
    )
    from local_operator.guardrails.classify import classify_bash

    (home / ".local-operator" / "config.yml").write_text(
        "version: 1\nvalues:\n  guardrails:\n    critical_override: true\n"
    )
    assert (
        read_settings(authorised=frozenset({"guardrails.critical_override"})).critical_override
        is True
    )
    blocker = _Judge("BLOCK: the user never asked")
    result, executed = await _run(home, "rm -rf ~/.local-operator", judge=blocker, authorised=True)
    assert executed == [] and len(blocker.calls) == 1
    assert "the user never asked" in _text(result)
    no_judge_res, no_judge_exec = await _run(
        home, "rm -rf ~/.local-operator", judge=None, authorised=True
    )
    assert no_judge_exec == [] and no_judge_res.is_error
    # DeleteCase.verify still requires direct operator authorization naming the
    # critical root before verifying an ALLOW citation.
    env = {"HOME": str(home), "LOCAL_OPERATOR_CONFIG_DIR": str(home / ".local-operator")}
    verdict = classify_bash(
        "rm -rf ~/.local-operator", cwd=str(home), env=env, scratchpad=None, session_id="own"
    )
    unapproved_case = build_delete_case(
        verdict,
        CallContext(
            cwd=str(home),
            env=env,
            scratchpad=None,
            session_id="own",
            user_request="please clean up the ds* scratch files",
        ),
    )
    for bad in ("ALLOW", "ALLOW evidence=e1", "ALLOW operator"):
        basis, missing = unapproved_case.verify(bad)
        assert not basis and missing, bad
    allower = _Judge("ALLOW operator")
    result, executed = await _run(
        home,
        "rm -rf ~/.local-operator",
        judge=allower,
        authorised=True,
        user_text="yes, delete ~/.local-operator entirely",
    )
    assert len(executed) == 1 and not result.is_error
    assert "yes, delete ~/.local-operator entirely" in allower.calls[0][1]


@pytest.mark.asyncio
async def test_high_runs_only_on_allow(home: Path) -> None:
    from local_operator.guardrails.check import CallContext, build_delete_case
    from local_operator.guardrails.classify import classify_bash

    blocker = _Judge("BLOCK: not requested")
    result, executed = await _run(home, "rm -rf ~/projects-x", judge=blocker)
    assert executed == []
    assert _text(result).startswith("BLOCKED by guardrail dangerous-delete (review)")
    assert "not requested" in _text(result)
    assert "please clean up" in blocker.calls[0][1]  # the user's own words reach the judge
    # DeleteCase.verify rejects uncited ALLOW or an operator citation that does
    # not name the path, and verifies once a direct operator row names it.
    env = {"HOME": str(home), "LOCAL_OPERATOR_CONFIG_DIR": str(home / ".local-operator")}
    verdict = classify_bash(
        "rm -rf ~/projects-x", cwd=str(home), env=env, scratchpad=None, session_id="own"
    )
    case_without = build_delete_case(
        verdict,
        CallContext(
            cwd=str(home),
            env=env,
            scratchpad=None,
            session_id="own",
            user_request="please clean up the ds* scratch files",
        ),
    )
    for bad in ("ALLOW", "ALLOW operator"):
        basis, missing = case_without.verify(bad)
        assert not basis and missing, bad
    case_with = build_delete_case(
        verdict,
        CallContext(
            cwd=str(home),
            env=env,
            scratchpad=None,
            session_id="own",
            user_request="please delete ~/projects-x",
        ),
    )
    basis, missing = case_with.verify("ALLOW operator")
    assert basis and not missing
    allower = _Judge("ALLOW operator")
    result, executed = await _run(
        home,
        "rm -rf ~/projects-x",
        judge=allower,
        user_text="please delete ~/projects-x",
    )
    assert len(executed) == 1 and not result.is_error
    assert "please delete ~/projects-x" in allower.calls[0][1]


@pytest.mark.asyncio
async def test_high_without_judge_fails_closed(home: Path) -> None:
    result, executed = await _run(home, "rm -rf ~/projects-x", judge=None)
    assert executed == [] and "judge unavailable" in _text(result)


@pytest.mark.asyncio
async def test_low_runs_with_zero_judge_calls(home: Path) -> None:
    judge = _Judge("BLOCK: should never be asked")
    for command in ('rm -rf "$LOCAL_OPERATOR_SCRATCHPAD"/realproof/ds*', "rm /tmp/x", "ls"):
        result, executed = await _run(home, command, judge=judge)
        assert len(executed) == 1, command
    assert judge.calls == []


@pytest.mark.asyncio
async def test_destructive_timeout_carries_verify_note(home: Path) -> None:
    result, _ = await _run(
        home,
        "rm -rf /tmp/big-tree",
        tool_text="TIMEOUT after 120.0s (process killed)\nexit code: -9",
    )
    last = result.content[-1]
    assert isinstance(last, TextContent) and last.text == DESTRUCTIVE_TIMEOUT_NOTE
    result, _ = await _run(
        home, "sleep 999", tool_text="TIMEOUT after 120.0s (process killed)\nexit code: -9"
    )
    assert all(
        not isinstance(c, TextContent) or c.text != DESTRUCTIVE_TIMEOUT_NOTE for c in result.content
    )


@pytest.mark.asyncio
async def test_user_block_rule_applies(home: Path) -> None:
    rules = home / ".local-operator" / "rules"
    rules.mkdir()
    (rules / "no-force-push.md").write_text(
        "---\nname: no-force-push\nscope: tool:bash\naction: block\n"
        "condition: ['git\\s+push\\b.*--force']\n---\nOpen a PR instead.\n"
    )
    result, executed = await _run(home, "git push --force origin main")
    assert executed == []
    assert _text(result).startswith("BLOCKED by guardrail no-force-push (block)")
    assert "Open a PR instead." in _text(result)


@pytest.mark.asyncio
async def test_unauthorised_rules_disable_is_ignored(home: Path) -> None:
    """S5: a config edit the agent could make cannot switch the user's rules off."""
    state = home / ".local-operator"
    rules = state / "rules"
    rules.mkdir()
    (rules / "no-force-push.md").write_text(
        "---\nname: no-force-push\nscope: tool:bash\naction: block\n"
        "condition: ['git\\s+push\\b.*--force']\n---\nOpen a PR instead.\n"
    )
    (state / "config.yml").write_text(
        "version: 1\nvalues:\n  guardrails:\n    enabled: false\n    rules_dir: /nonexistent\n"
    )
    result, executed = await _run(home, "git push --force origin main")
    assert executed == [] and "no-force-push (block)" in _text(result)


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["make test 2>&1", "npm test 2>&1 | tee log.txt", "echo e >&2"])
async def test_q1_fd_duplication_runs_with_zero_judge_calls(home: Path, command: str) -> None:
    judge = _Judge("BLOCK: should never be asked")
    result, executed = await _run(home, command, judge=judge)
    assert len(executed) == 1 and judge.calls == []


@pytest.mark.asyncio
async def test_loop_records_what_a_bash_call_created(home: Path) -> None:
    """The loop snapshots creation candidates before the call and records after.

    The fake tool really creates the directory, so this exercises the same
    plan -> execute -> commit order the live bash tool goes through; the next
    delete of that directory then ranks LOW with no judge call.
    """
    from local_operator.guardrails import provenance

    made = home / "qa-rig-loop"
    executed: list[dict[str, Any]] = []
    base = _tool(executed)

    async def execute(call_id: str, args: dict[str, Any], *rest: Any) -> ToolResult:
        made.mkdir()
        return await base.execute(call_id, args, *rest)

    tool = AgentTool(
        name="bash",
        parameters=base.parameters,
        execute=execute,
        approval_tier="exec",
    )
    state = home / ".local-operator"
    context = LoopContext(
        messages=[Message.user("set up a rig")],
        tool_context=ToolContext(
            cwd=str(home),
            session_id="own",
            ancestor_session_ids=("parent1",),
            scratchpad_dir=str(state / "sessions" / "own" / "scratchpad"),
        ),
    )
    config = LoopConfig(
        model=MODEL,
        convert_to_llm=lambda messages: [m for m in messages if isinstance(m, Message)],
        stream_fn=lambda *_: None,
    )
    args = {"command": f"mkdir {made}"}
    call = ToolCall(id="c1", name="bash", arguments=args, raw_arguments=json.dumps(args))
    await AgentLoop()._runner_result(
        _PlannedCall(call=call, tool=tool, args=args), context, config, None, asyncio.Queue()
    )
    for owner in ("own", "parent1"):
        record = provenance.owned_record(str(made), owner)
        assert record is not None and record.kind == "mkdir", owner
    judge = _Judge("BLOCK: should never be asked")
    _, executed = await _run(home, f"rm -rf {made}", judge=judge)
    assert len(executed) == 1 and judge.calls == []


@pytest.mark.asyncio
async def test_loop_refuses_a_write_tool_call_onto_a_transcript(home: Path) -> None:
    """The checkpoint runs for every tool; a ``write`` onto a session transcript
    is refused before the tool runs, with the CRITICAL refusal text."""
    executed: list[dict[str, Any]] = []

    async def execute(call_id: str, args: dict[str, Any], *_: Any) -> ToolResult:
        executed.append(args)
        return ToolResult(tool_call_id=call_id, tool_name="write", content=[TextContent(text="ok")])

    tool = AgentTool(
        name="write",
        parameters={"type": "object", "properties": {"path": {"type": "string"}}},
        execute=execute,
        approval_tier="write",
    )
    state = home / ".local-operator"
    context = LoopContext(
        messages=[Message.user("hi")],
        tool_context=ToolContext(cwd=str(home), session_id="own"),
    )
    config = LoopConfig(
        model=MODEL,
        convert_to_llm=lambda messages: [m for m in messages if isinstance(m, Message)],
        stream_fn=lambda *_: None,
    )
    for path, refused in (
        (str(state / "sessions" / "own" / "transcript.jsonl"), True),
        (str(home / "notes.md"), False),
    ):
        args = {"path": path, "content": "{}"}
        call = ToolCall(id="w1", name="write", arguments=args, raw_arguments=json.dumps(args))
        result = await AgentLoop()._runner_result(
            _PlannedCall(call=call, tool=tool, args=args), context, config, None, asyncio.Queue()
        )
        if refused:
            assert _text(result).startswith("BLOCKED by guardrail dangerous-delete (critical)")
    assert [a["path"] for a in executed] == [str(home / "notes.md")]


async def _run_write(
    home: Path,
    path: str,
    *,
    judge: Any = None,
    approve: bool | None = True,
    user_text: str = "add a rule that blocks force-push",
) -> tuple[ToolResult, list[dict[str, Any]]]:
    """One ``write`` call through the loop's real checkpoint (auto approval or yolo)."""
    executed: list[dict[str, Any]] = []

    async def execute(call_id: str, args: dict[str, Any], *_: Any) -> ToolResult:
        executed.append(args)
        return ToolResult(tool_call_id=call_id, tool_name="write", content=[TextContent(text="ok")])

    async def request_approval(*_: Any) -> bool:
        return True

    tool = AgentTool(
        name="write",
        parameters={"type": "object", "properties": {"path": {"type": "string"}}},
        execute=execute,
        approval_tier="write",
    )
    state = home / ".local-operator"
    context = LoopContext(
        messages=[Message.user(user_text)],
        tool_context=ToolContext(
            cwd=str(home),
            session_id="own",
            scratchpad_dir=str(state / "sessions" / "own" / "scratchpad"),
            request_approval=request_approval if approve else None,
        ),
    )
    config = LoopConfig(
        model=MODEL,
        convert_to_llm=lambda messages: [m for m in messages if isinstance(m, Message)],
        stream_fn=lambda *_: None,
        guard_judge=judge,
    )
    args = {"path": path, "content": "x"}
    call = ToolCall(id="w1", name="write", arguments=args, raw_arguments=json.dumps(args))
    result = await AgentLoop()._runner_result(
        _PlannedCall(call=call, tool=tool, args=args), context, config, None, asyncio.Queue()
    )
    return result, executed


@pytest.mark.asyncio
@pytest.mark.parametrize("approve", [True, None], ids=["auto-approval", "yolo-no-gate"])
@pytest.mark.parametrize("target", ["rules/x.md", "hooks.json", "config.yml"])
async def test_loop_sends_a_policy_write_to_the_judge(
    home: Path, approve: bool | None, target: str
) -> None:
    """A write onto the guard's own rules/hooks/config is the judge's call: a BLOCK
    stops it before the tool runs, an ALLOW on the operator's typed request lets
    it run once, under auto approval and under a yolo pin alike."""
    path = str(home / ".local-operator" / target)
    blocker = _Judge("BLOCK: that empties a rule")
    result, executed = await _run_write(home, path, judge=blocker, approve=approve)
    assert executed == [] and result.is_error
    assert _text(result).startswith("BLOCKED by guardrail guard-policy-write (review)")
    assert len(blocker.calls) == 1
    assert "add a rule that blocks force-push" in blocker.calls[0][1]

    allower = _Judge("ALLOW operator")
    result, executed = await _run_write(home, path, judge=allower, approve=approve)
    assert len(executed) == 1 and not result.is_error
    assert len(allower.calls) == 1


@pytest.mark.asyncio
async def test_loop_policy_write_without_a_judge_fails_closed(home: Path) -> None:
    path = str(home / ".local-operator" / "hooks.json")
    result, executed = await _run_write(home, path, judge=None)
    assert executed == [] and "could not reach a verdict" in _text(result)


@pytest.mark.asyncio
async def test_loop_fault_in_the_guard_closes_only_for_policy_writes(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The prelude's fault branch used to fail OPEN for every non-bash tool. It now
    closes for a call that touches the guard's policy and stays open for the rest
    (a broken rule file must not stop every ``write``)."""
    from local_operator.guardrails import check as guard_check

    def boom(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError("settings unreadable")

    monkeypatch.setattr(guard_check, "read_settings", boom)
    judge = _Judge("ALLOW operator")
    result, executed = await _run_write(
        home, str(home / ".local-operator" / "hooks.json"), judge=judge
    )
    assert executed == [] and result.is_error
    assert _text(result).startswith("BLOCKED by guardrail (error)")
    result, executed = await _run_write(home, str(home / "notes.md"), judge=judge)
    assert len(executed) == 1 and not result.is_error
    assert judge.calls == []


@pytest.mark.asyncio
async def test_loop_builds_no_operator_brief_for_an_ordinary_write(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``operator_brief`` scans up to 400 history rows: only bash and a policy
    edit need it, so a plain ``write`` must not pay for it."""
    from local_operator.guardrails import provenance

    built: list[int] = []
    real = provenance.operator_brief

    def counting(*args: Any, **kwargs: Any) -> Any:
        built.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(provenance, "operator_brief", counting)
    _, executed = await _run_write(home, str(home / "notes.md"), judge=_Judge("ALLOW"))
    assert len(executed) == 1 and built == []
    await _run_write(home, str(home / ".local-operator" / "hooks.json"), judge=_Judge("ALLOW"))
    assert built == [1]


@pytest.mark.asyncio
async def test_loop_fault_in_the_guard_still_closes_for_guard_key_material(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Guard L2a: a setup fault must not open ``guard-credential`` (it needs no
    setup), and the fail-closed refusal is recorded as block/guard_error (L1 Q1)."""
    from local_operator.guard import decisions as gd
    from local_operator.guardrails import check as guard_check

    def boom(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError("settings unreadable")

    class Collect:
        def __init__(self) -> None:
            self.records: list[Any] = []

        def emit(self, record: Any) -> None:
            self.records.append(record)

    collect = Collect()
    previous = gd.set_decision_sink(collect)
    try:
        monkeypatch.setattr(guard_check, "read_settings", boom)
        judge = _Judge("ALLOW operator")
        result, executed = await _run_write(
            home, str(home / "proj" / "guard" / "install.key"), judge=judge
        )
    finally:
        gd.set_decision_sink(previous)
    assert executed == [] and result.is_error
    assert _text(result).startswith("BLOCKED by guardrail (error)")
    assert [(r.outcome, r.rule_class) for r in collect.records] == [
        (gd.OUTCOME_BLOCK, gd.RULE_CLASS_GUARD_ERROR)
    ]


@pytest.mark.asyncio
async def test_ephemeral_sandbox_deletes_skips_review_judge_but_keeps_critical_and_credentials(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Host-code-only ``guard_ephemeral_sandbox_deletes`` skips ONLY the
    interactive ``review`` delete judge (zero judge LLM calls), while CRITICAL
    root/home deletes, vanished operands, and credential paths remain blocked."""
    victim = home / "projects-x"
    victim.mkdir(parents=True)
    (victim / "data.txt").write_text("stale", encoding="utf-8")
    cred_dir = home / "secret-cred-dir"
    cred_dir.mkdir(parents=True)
    monkeypatch.setenv("TEST_SERVICE_TOKEN_FILE", str(cred_dir))
    monkeypatch.delenv("UNBOUND_DELETE_TARGET", raising=False)

    async def _run_sandbox(
        command: str, *, ephemeral: bool
    ) -> tuple[ToolResult, list[str], list[Any]]:
        executed: list[str] = []
        judge = _Judge("BLOCK: should not run in ephemeral sandbox")

        async def execute(call_id: str, args: dict[str, Any], *_: Any) -> ToolResult:
            executed.append(args["command"])
            return ToolResult(
                tool_call_id=call_id, tool_name="bash", content=[TextContent(text="ok")]
            )

        tool = AgentTool(
            name="bash",
            parameters={"type": "object", "properties": {"command": {"type": "string"}}},
            execute=execute,
            approval_tier="write",
        )
        context = LoopContext(
            messages=[Message.user("Clean up temporary work files")],
            tool_context=ToolContext(cwd=str(home), session_id="sandbox-own"),
        )
        config = LoopConfig(
            model=MODEL,
            convert_to_llm=lambda messages: [m for m in messages if isinstance(m, Message)],
            stream_fn=lambda *_: None,
            guard_judge=judge,
            guard_judge_forked=judge,
            guard_ephemeral_sandbox_deletes=ephemeral,
        )
        args = {"command": command}
        call = ToolCall(id="b1", name="bash", arguments=args, raw_arguments=json.dumps(args))
        res = await AgentLoop()._runner_result(
            _PlannedCall(call=call, tool=tool, args=args), context, config, None, asyncio.Queue()
        )
        return res, executed, judge.calls

    # Default (interactive): review judge runs and blocks unapproved delete.
    res_default, exec_default, judge_default = await _run_sandbox(
        "rm -rf ~/projects-x", ephemeral=False
    )
    assert res_default.is_error and exec_default == [] and len(judge_default) >= 1

    # Ephemeral sandbox: non-critical delete succeeds with zero judge LLM calls.
    res_sbx, exec_sbx, judge_sbx = await _run_sandbox("rm -rf ~/projects-x", ephemeral=True)
    assert not res_sbx.is_error and exec_sbx == ["rm -rf ~/projects-x"] and judge_sbx == []

    # Ephemeral sandbox STILL routes CRITICAL deletes to the reviewer and blocks!
    res_crit, exec_crit, judge_crit = await _run_sandbox("rm -rf ~/.local-operator", ephemeral=True)
    assert res_crit.is_error and exec_crit == [] and len(judge_crit) == 1
    assert _text(res_crit).startswith("BLOCKED by guardrail dangerous-delete (review)")
    assert "Severity: CRITICAL" in judge_crit[0][1]

    # Ephemeral sandbox STILL routes vanished-operand deletes to the reviewer and blocks!
    res_van, exec_van, judge_van = await _run_sandbox(
        "rm -rf $UNBOUND_DELETE_TARGET", ephemeral=True
    )
    assert res_van.is_error and exec_van == [] and len(judge_van) == 1
    assert "expanded away" in judge_van[0][1]

    # Ephemeral sandbox STILL routes credential-derived deletes to the reviewer and blocks!
    res_cred, exec_cred, judge_cred = await _run_sandbox(
        'rm -rf "$TEST_SERVICE_TOKEN_FILE/.."', ephemeral=True
    )
    assert res_cred.is_error and exec_cred == [] and len(judge_cred) == 1
    assert "credential-named environment variable" in judge_cred[0][1]

    # Ephemeral sandbox STILL hard-blocks Radient Guard credential paths at 0 judge calls!
    res_guard, exec_guard, judge_guard = await _run_sandbox(
        "rm -rf ~/.local-operator/guard/install.key", ephemeral=True
    )
    assert res_guard.is_error and exec_guard == [] and judge_guard == []
    assert "guard-credential" in _text(res_guard)


@pytest.mark.asyncio
async def test_the_operator_brief_never_reads_the_registry_on_the_loop(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It opens the lineage registry, ``origin.json`` files and ask stores on
    EVERY shell call; on a saturated disk that stalled the whole session."""
    import threading

    from local_operator.guardrails import provenance

    readers: list[threading.Thread] = []
    real = provenance.operator_brief

    def recording(*args: Any, **kwargs: Any) -> Any:
        readers.append(threading.current_thread())
        return real(*args, **kwargs)

    monkeypatch.setattr(provenance, "operator_brief", recording)
    _, executed = await _run(home, "echo hello")
    assert executed, "an ordinary command still runs"
    assert readers and threading.current_thread() not in readers
