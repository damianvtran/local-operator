"""The session arm's completion verifier: bridge finish branch, inspect tool, records.

What is pinned, against the design (verifier-design.md, "Coder brief"):

* PASS accepts; FAIL/INCONCLUSIVE becomes the finish challenge carrying the
  findings and is accounted as the self-check challenge; the last round
  always accepts; a budget that cannot hold the exchange records a skip and
  takes today's path; premature/failed claims are untouched.
* ``inspect_command`` is refused outside the verification window and does
  not deadlock while the finish branch holds the bridge lock.
* rows of the verifier enter the request summary with their job id.
* ``rounds=0`` adds nothing to any record.
* end to end through the REAL ``Session.verify_completion``: the FAIL
  findings reach the worker, the worker fixes, the second finish is accepted.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.evaluation.completion_verifier import (
    MAX_VERIFIER_WALL_S,
    SANDBOX_PROBE,
    SANDBOX_TOKEN,
    CompletionVerifierConfig,
    VerifierInspector,
    obvious_write,
    sandboxed,
)
from local_operator.evaluation.runner.episode import EpisodeConfig
from local_operator.evaluation.session_arm import (
    SessionArmOutcome,
    _flush_request_observation,
    _outcome_json,
    _verifier_summary,
)
from local_operator.harness.verifier import VerifierVerdict
from tests.unit.evaluation.test_session_arm import _bridge, _command_result

DONE = {"actions": [{"kind": "finish", "status": "done", "reason": "B2 now holds 42"}]}
WAIT = {"actions": [{"kind": "wait", "duration_ms": 50}]}


def _verdict(status: str, findings: str = "", ended_by: str = "verdict") -> VerifierVerdict:
    return VerifierVerdict(
        status=status, findings=findings, ended_by=ended_by, job_id="vjob"  # type: ignore[arg-type]
    )


def _armed(tmp_path: Path, verdicts: list[VerifierVerdict], *, rounds: int = 1, **kwargs: Any):
    actions: list[tuple[str, dict[str, Any]]] = []
    events: list[tuple[str, dict[str, Any]]] = []
    seen: list[tuple[Any, Any, int]] = []
    bridge = _bridge(
        tmp_path, record=lambda kind, payload: actions.append((kind, payload)), **kwargs
    )

    async def verifier(claim: Any, pending: Any, round_: int) -> VerifierVerdict:
        seen.append((claim, pending, round_))
        return verdicts[min(len(seen) - 1, len(verdicts) - 1)]

    bridge.verifier = verifier
    bridge.verifier_rounds = rounds
    bridge.verifier_envelope_s = 240.0  # verifier_envelope_s(180): 50 + 180 + 10
    bridge.record_event = lambda kind, payload: events.append((kind, payload))
    return bridge, actions, events, seen


# -- 5. the bridge's finish branch --------------------------------------------


@pytest.mark.asyncio
async def test_pass_accepts_the_first_done_claim(tmp_path: Path) -> None:
    bridge, actions, events, seen = _armed(tmp_path, [_verdict("PASS", "all met")])
    reply = await bridge.call(DONE)
    assert reply["details"]["terminal"] == "finish"
    assert bridge.end_requested == "finish" and len(seen) == 1
    # No self-check challenge on top of an independent PASS.
    assert [k for k, _ in actions if k == "completion_challenged"] == []
    [finish] = [p for k, p in actions if k == "finish"]
    assert finish["verified"] == "PASS" and finish["completion_challenged"] is False
    assert [k for k, _ in events] == ["verifier_verdict"]
    assert events[0][1]["round"] == 1 and events[0][1]["status"] == "PASS"
    assert bridge.steps == 1


@pytest.mark.asyncio
async def test_fail_becomes_the_challenge_with_findings(tmp_path: Path) -> None:
    bridge, actions, _events, _seen = _armed(
        tmp_path, [_verdict("FAIL", "B2 is empty (read: openpyxl B2=None)")]
    )
    reply = await bridge.call(DONE)
    assert reply["details"]["terminal"] == "completion-challenged"
    text = reply["content"][0].text
    assert text.startswith("An independent check of your deliverable reported (FAIL):")
    assert "B2 is empty (read: openpyxl B2=None)" in text
    # The shared challenge follows, unchanged.
    assert "That declaration is a CLAIM" in text and "B2 now holds 42" in text
    assert bridge.end_requested is None and bridge.completion_challenges_fired == 1
    # Accounted exactly as the self-check challenge: one epoch, same kind.
    assert [p for k, p in actions if k == "output_epoch"] == [
        {"epoch_kind": "finish-challenged", "steps": 1}
    ]
    [row] = [p for k, p in actions if k == "completion_challenged"]
    assert row["trigger"] == "verifier" and row["verdict"] == "FAIL"


@pytest.mark.asyncio
async def test_inconclusive_also_challenges(tmp_path: Path) -> None:
    bridge, _actions, events, _seen = _armed(
        tmp_path, [_verdict("INCONCLUSIVE", "could not open the file")]
    )
    reply = await bridge.call(DONE)
    assert reply["details"]["terminal"] == "completion-challenged"
    assert "(INCONCLUSIVE)" in reply["content"][0].text
    # Round 3: the record says which way INCONCLUSIVE went, so an ablation
    # never has to infer it from ``status``.
    [(kind, row)] = events
    assert kind == "verifier_verdict" and row["disposition"] == "challenged"


@pytest.mark.asyncio
async def test_verdict_rows_record_the_disposition(tmp_path: Path) -> None:
    for status, disposition in (("PASS", "accepted"), ("FAIL", "challenged")):
        (tmp_path / status).mkdir()
        bridge, _actions, events, _seen = _armed(tmp_path / status, [_verdict(status)])
        await bridge.call(DONE)
        assert [row["disposition"] for kind, row in events if kind == "verifier_verdict"] == [
            disposition
        ], status


def test_a_workers_own_verifier_task_is_not_the_verifier_share() -> None:
    """m3: rows of a worker's ``task(agent="verifier")`` carry the role name
    but not a recorded verifier job id, so they never enter the share -- and
    with the verifier off the record keeps no ``verifier`` key at all."""

    from local_operator.harness.types import Usage

    worker_child = _row("r2", actor_role="verifier", job_id="worker-task")
    rows = [_row("r1", actor_role=None, job_id=None), worker_child]
    usages = [Usage.model_validate(r["usage"]) for r in rows]
    written: list[tuple[str, dict[str, Any]]] = []
    sink = SimpleNamespace(write=lambda k, p: written.append((k, p)))
    off = SimpleNamespace(request_rows=rows, request_usages=usages, verifier_job_ids=set())
    _flush_request_observation(sink, off)  # type: ignore[arg-type]
    assert "verifier" not in written[-1][1]
    on = SimpleNamespace(
        request_rows=[*rows, _row("r3", actor_role="verifier", job_id="vjob")],
        request_usages=usages,
        verifier_job_ids={"vjob"},
    )
    _flush_request_observation(sink, on)  # type: ignore[arg-type]
    assert written[-1][1]["verifier"]["job_ids"] == ["vjob"]
    assert written[-1][1]["verifier"]["count"] == 1


@pytest.mark.asyncio
async def test_the_last_round_always_accepts(tmp_path: Path) -> None:
    bridge, _actions, _events, seen = _armed(tmp_path, [_verdict("FAIL", "no")], rounds=1)
    assert (await bridge.call(DONE))["details"]["terminal"] == "completion-challenged"
    second = await bridge.call(DONE)
    assert second["details"]["terminal"] == "finish" and len(seen) == 1


@pytest.mark.asyncio
async def test_two_rounds_verify_twice_then_accept(tmp_path: Path) -> None:
    bridge, _a, _e, seen = _armed(tmp_path, [_verdict("FAIL", "no")], rounds=2, max_steps=10)
    assert (await bridge.call(DONE))["details"]["terminal"] == "completion-challenged"
    assert (await bridge.call(DONE))["details"]["terminal"] == "completion-challenged"
    assert (await bridge.call(DONE))["details"]["terminal"] == "finish"
    assert [round_ for _c, _p, round_ in seen] == [1, 2]


@pytest.mark.asyncio
async def test_skipped_when_the_step_budget_cannot_hold_the_exchange(tmp_path: Path) -> None:
    bridge, _a, events, seen = _armed(tmp_path, [_verdict("FAIL", "no")], max_steps=1)
    await bridge.call(DONE)
    assert seen == []
    assert events == [
        ("verifier_skipped", {"round": 1, "reason": "step-budget", "steps": 0, "max_steps": 1})
    ]


@pytest.mark.asyncio
async def test_skipped_when_the_wall_cannot_hold_the_verifier(tmp_path: Path) -> None:
    bridge, actions, events, seen = _armed(tmp_path, [_verdict("PASS")])
    bridge.wall_remaining = lambda: 60.0  # < verifier_envelope_s 240
    reply = await bridge.call(DONE)
    assert seen == [] and events[0][1]["reason"] == "wall"
    # Today's path: the self-check challenge fires as it always did.
    assert reply["details"]["terminal"] == "completion-challenged"
    assert "An independent check" not in reply["content"][0].text


@pytest.mark.asyncio
async def test_refused_verdict_is_a_skip_on_todays_path(tmp_path: Path) -> None:
    bridge, _a, events, _seen = _armed(
        tmp_path, [_verdict("INCONCLUSIVE", "memory admission refused", ended_by="refused")]
    )
    reply = await bridge.call(DONE)
    assert events == [
        (
            "verifier_skipped",
            {"round": 1, "reason": "refused", "detail": "memory admission refused"},
        )
    ]
    assert "An independent check" not in reply["content"][0].text


@pytest.mark.asyncio
async def test_premature_and_failed_claims_are_unchanged(tmp_path: Path) -> None:
    bridge, _a, _e, seen = _armed(tmp_path, [_verdict("FAIL", "no")])
    failed = {"actions": [{"kind": "finish", "status": "failed", "reason": "cannot"}]}
    reply = await bridge.call(failed)
    # The premature-terminal rule still fires (no action executed yet) ...
    assert reply["details"]["terminal"] == "completion-challenged"
    assert "before any action has been executed" in reply["content"][0].text
    # ... and the verifier never ran for a non-``done`` claim.
    assert seen == []


@pytest.mark.asyncio
async def test_a_raising_verifier_is_a_skip(tmp_path: Path) -> None:
    bridge, _a, events, _seen = _armed(tmp_path, [])

    async def broken(*_args: Any) -> Any:
        raise RuntimeError("boom")

    bridge.verifier = broken
    reply = await bridge.call(DONE)
    assert events[0][0] == "verifier_skipped" and events[0][1]["reason"] == "error"
    assert reply["details"]["terminal"] == "completion-challenged"  # today's path


# -- 6. inspect_command: window gate and no deadlock ------------------------------


@pytest.mark.asyncio
async def test_inspect_is_refused_outside_the_window_and_reaches_nothing(tmp_path: Path) -> None:
    ran: list[str] = []

    async def run_command(command: str, timeout_s: float) -> Any:
        ran.append(command)
        return _command_result()

    bridge = _bridge(tmp_path)
    inspector = VerifierInspector(run_command=run_command, window=lambda: bridge.verification_round)
    text, is_error = await inspector.inspect({"command": "cat /etc/hostname"})
    assert is_error and "only available while a completion check is running" in text
    assert ran == []


@pytest.mark.asyncio
async def test_inspect_inside_the_finish_branch_does_not_deadlock(tmp_path: Path) -> None:
    ran: list[str] = []
    rows: list[tuple[str, dict[str, Any]]] = []

    async def run_command(command: str, timeout_s: float) -> Any:
        ran.append(command)
        if command == SANDBOX_PROBE:
            return _command_result(stdout=SANDBOX_TOKEN + "\n", stdout_bytes=18)
        return _command_result(stdout="42\n", stdout_bytes=3)

    bridge = _bridge(tmp_path)
    bridge.run_command = run_command
    inspector = VerifierInspector(
        run_command=run_command,
        window=lambda: bridge.verification_round,
        record_event=lambda kind, payload: rows.append((kind, payload)),
    )
    outputs: list[tuple[str, bool]] = []

    async def verifier(claim: Any, pending: Any, round_: int) -> VerifierVerdict:
        # The bridge lock is HELD here (``call`` is mid-finish).
        assert bridge._lock.locked()
        outputs.append(await inspector.inspect({"command": "cat B2.txt"}))
        return _verdict("PASS")

    bridge.verifier, bridge.verifier_rounds = verifier, 1
    reply = await asyncio.wait_for(bridge.call(DONE), timeout=5)
    assert reply["details"]["terminal"] == "finish"
    assert outputs[0][1] is False and "42" in outputs[0][0]
    # Sandboxed: the command was wrapped, the probe recorded.
    assert ran[0] == SANDBOX_PROBE and ran[1] == sandboxed("cat B2.txt")
    kinds = [(k, p.get("probe", False), p.get("readonly_enforcement")) for k, p in rows]
    assert kinds == [
        ("verifier_command", True, "sandboxed"),
        ("verifier_command", False, "sandboxed"),
    ]
    # After the window closed, the same tool is refused again.
    assert (await inspector.inspect({"command": "ls"}))[1] is True


@pytest.mark.asyncio
async def test_audit_mode_refuses_obvious_writes_and_sweeps_once_at_round_end() -> None:
    ran: list[str] = []

    async def run_command(command: str, timeout_s: float) -> Any:
        ran.append(command)
        if command == SANDBOX_PROBE:
            return _command_result(exit_code=3, stdout="", stdout_bytes=0)
        if command == "date +%s":
            return _command_result(stdout="1700000000\n", stdout_bytes=11)
        if command.startswith("find "):
            return _command_result(stdout="/home/user/.config/x\n", stdout_bytes=21)
        return _command_result()

    events: list[tuple[str, dict[str, Any]]] = []
    inspector = VerifierInspector(
        run_command=run_command,
        window=lambda: 1,
        record_event=lambda k, p: events.append((k, p)),
    )
    text, refused = await inspector.inspect({"command": "echo x > /home/user/file"})
    assert refused and "looks like it writes" in text
    assert inspector.mode == "audit"
    # Five real inspections run ZERO per-command sweeps (N instead of 2N).
    n_commands = 5
    for idx in range(n_commands):
        text, refused = await inspector.inspect({"command": f"cat /home/user/file_{idx}"})
        assert not refused
    assert [c for c in ran if c.startswith("find ")] == []
    cmd_rows = [p for k, p in events if k == "verifier_command" and not p.get("probe")]
    assert len(cmd_rows) == n_commands + 1  # 1 refused write + 5 reads
    assert all(p["readonly_enforcement"] == "audit" for p in cmd_rows)
    assert all(p["mutation_detected"] is None for p in cmd_rows)

    # Single end-of-round sweep audits the whole round once.
    changed = await inspector.finalize_round(1)
    assert changed == ["/home/user/.config/x"]
    sweeps = [c for c in ran if c.startswith("find ")]
    assert len(sweeps) == 1 and "-newermt @1700000000" in sweeps[0]
    # Total guest RPCs after the one-time probe and window timestamp: N + 1
    # (N commands + 1 round-end sweep), down from 2N.
    post_setup = [c for c in ran if c not in (SANDBOX_PROBE, "date +%s")]
    assert len(post_setup) == n_commands + 1
    sweep_events = [p for k, p in events if k == "verifier_audit_sweep"]
    assert len(sweep_events) == 1
    assert sweep_events[0]["round"] == 1
    assert sweep_events[0]["readonly_enforcement"] == "audit"
    assert sweep_events[0]["changed_files"] == ["/home/user/.config/x"]
    assert sweep_events[0]["mutation_detected"] is True

    # Idempotent: a second finalize_round for the same round runs no RPC.
    assert await inspector.finalize_round(1) is None
    assert len([c for c in ran if c.startswith("find ")]) == 1


@pytest.mark.asyncio
async def test_refused_and_invalid_inspections_are_not_charged_to_the_command_budget() -> None:
    """The real inspector under the real counter, with a budget of ONE.

    Two recorded checks paid a command for a write-pattern refusal that never
    reached the guest (the count was taken before the inspector ran). A
    refused write and an invalid call must leave the budget whole, the valid
    read after them must still reach the guest, and only that read spends it.
    """
    from local_operator.harness.types import TextContent, ToolContext, ToolResult
    from local_operator.harness.verifier import (
        NOT_DISPATCHED_DETAIL,
        counted_host_tools,
    )

    def texts(result: ToolResult) -> list[str]:
        return [block.text for block in result.content if isinstance(block, TextContent)]

    ran: list[str] = []

    async def run_command(command: str, timeout_s: float) -> Any:
        ran.append(command)
        if command == SANDBOX_PROBE:
            return _command_result(stdout=SANDBOX_TOKEN + "\n", stdout_bytes=18)
        return _command_result(stdout="42\n", stdout_bytes=3)

    inspector = VerifierInspector(run_command=run_command, window=lambda: 1)
    exhausted: list[int] = []
    [tool], used = counted_host_tools(
        [inspector.tool()],
        limit=1,
        on_call=lambda _count: None,
        on_exhausted=lambda: exhausted.append(1),
    )

    context = ToolContext()
    refused = await tool.execute("c1", {"command": "echo x > /home/user/file"}, None, None, context)
    assert refused.is_error and "looks like it writes" in texts(refused)[0]
    assert refused.details == {NOT_DISPATCHED_DETAIL: True}
    assert texts(refused)[-1] == "\n[not counted: 0 of 1 commands used]"
    assert used() == 0

    # ``timeout`` for ``timeout_s``: the inspector's own argument check.
    invalid = await tool.execute("c2", {"command": "cat f", "timeout": 5}, None, None, context)
    assert invalid.is_error and "Invalid arguments" in texts(invalid)[0]
    assert used() == 0 and exhausted == []
    assert [c for c in ran if c != SANDBOX_PROBE] == []  # nothing reached the guest

    ok = await tool.execute("c3", {"command": "cat f"}, None, None, context)
    assert not ok.is_error and "42" in texts(ok)[0]
    assert ok.details is None
    assert texts(ok)[-1] == "\n[1 of 1 commands used; that was the last one]"
    assert used() == 1 and sandboxed("cat f") in ran

    over = await tool.execute("c4", {"command": "cat g"}, None, None, context)
    assert over.is_error and "Command budget used (1 of 1)" in over.text
    assert exhausted == [1] and sandboxed("cat g") not in ran


def test_obvious_write_lexicon() -> None:
    for command in (
        "rm -f a",
        "sed -i s/a/b/ f",
        "cp a b",
        "python3 -c \"open('f','w')\"",
        "echo hi >> f",
        "soffice --headless --convert-to pdf a.docx",
    ):
        assert obvious_write(command), command
    for command in (
        "cat a 2>/dev/null",
        "python3 -c \"import openpyxl; print(openpyxl.load_workbook('a.xlsx')['S']['B2'].value)\"",
        "ls -la ~/Desktop",
        "grep -c x f 2>&1",
        "pdftotext a.pdf -",
    ):
        assert not obvious_write(command), command


# -- 9. verifier rows in the cost summary -------------------------------------


def _row(request_id: str, *, actor_role: str | None, job_id: str | None) -> dict[str, Any]:
    return {
        "request_id": request_id,
        "actor_role": actor_role,
        "job_id": job_id,
        "purpose": "turn",
        "usage_coverage": "reported_final",
        "usage": {"input": 10, "output": 5, "usd_cost": 0.01, "provider": "p", "model_id": "m"},
    }


def test_verifier_rows_enter_the_request_summary() -> None:
    from local_operator.harness.types import Usage

    rows = [
        _row("r1", actor_role=None, job_id=None),
        _row("r2", actor_role="verifier", job_id="vjob"),
        _row("r3", actor_role="verifier", job_id="vjob"),
    ]
    written: list[tuple[str, dict[str, Any]]] = []
    record = SimpleNamespace(write=lambda kind, payload: written.append((kind, payload)))
    handle = SimpleNamespace(
        request_rows=rows,
        request_usages=[Usage.model_validate(r["usage"]) for r in rows],
        verifier_job_ids={"vjob"},
    )
    _flush_request_observation(record, handle)  # type: ignore[arg-type]
    [(kind, payload)] = written
    assert kind == "requests" and payload["count"] == 3  # whole tree, verifier included
    share = payload["verifier"]
    assert share["count"] == 2 and share["job_ids"] == ["vjob"]
    assert share["recorded_usd"] == pytest.approx(0.02)


# -- 10. rounds=0 adds nothing -------------------------------------------------


def test_rounds_zero_adds_no_key_anywhere(tmp_path: Path) -> None:
    assert EpisodeConfig(
        evidence_root=tmp_path, artifact_root=tmp_path, rescue_root=tmp_path
    ).completion_verifier == CompletionVerifierConfig(rounds=0)
    assert CompletionVerifierConfig().enabled is False
    # The bridge's default carries no verifier.
    assert _bridge(tmp_path).verifier is None
    # No ``verifier`` share when no verifier row exists.
    written: list[tuple[str, dict[str, Any]]] = []
    handle = SimpleNamespace(
        request_rows=[_row("r1", actor_role=None, job_id=None)], request_usages=[]
    )
    sink = SimpleNamespace(write=lambda k, p: written.append((k, p)))
    _flush_request_observation(sink, handle)  # type: ignore[arg-type]
    assert "verifier" not in written[0][1]
    # And the outcome has no key at all.
    outcome = SessionArmOutcome(status="completed", episode_id="e", record_root=None)
    assert "completion_verifier" not in _outcome_json(outcome)
    assert _verifier_summary(None) is None


def test_config_refuses_out_of_range() -> None:
    bad_values: list[dict[str, Any]] = [
        {"rounds": 3},
        {"rounds": True},
        {"wall_s": MAX_VERIFIER_WALL_S + 1},
        {"max_commands": 0},
        {"local_tool_allowance": -1},
    ]
    for bad in bad_values:
        with pytest.raises(ValueError):
            CompletionVerifierConfig(**bad)
    # The request cap is derived, never an independent constant: 20 commands
    # + 4 local reads + the refused call + the verdict.
    cfg = CompletionVerifierConfig(rounds=1)
    assert cfg.max_commands == 20
    assert cfg.limits().max_commands == 20
    assert cfg.limits().max_requests == 26
    assert cfg.wall_s == 180.0 and cfg.wall_s <= MAX_VERIFIER_WALL_S
    assert cfg.stamp() == {
        "rounds": 1,
        "max_requests": 26,
        "max_commands": 20,
        "local_tool_allowance": 4,
        "wall_s": 180.0,
    }


# -- end to end: FAIL findings reach the worker, it fixes, the next finish passes --


@pytest.mark.asyncio
async def test_end_to_end_fail_fix_pass_through_the_real_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bridge, the arm's wiring (``_arm_completion_verifier``), the real
    ``Session.verify_completion`` and a real verifier child session; only the
    model wire and the guest are scripted. The worker's three calls are the
    "model": a wrong ``done``, the fix, the same ``done`` again."""

    from local_operator.evaluation.session_arm import (
        _arm_completion_verifier,
        _copy_verifier_transcripts,
    )
    from local_operator.harness.types import ChatRequest, TurnEndEvent
    from local_operator.session.session import Session
    from local_operator.session.transcript import Transcript
    from tests.unit.session.test_launch_subagent import MODEL
    from tests.unit.session.test_verify_completion import (
        TreeStream,
        is_verifier,
        text_turn,
        tool_turn,
    )

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.chdir(tmp_path)
    guest = {"B2": "None"}

    async def run_command(command: str, timeout_s: float) -> Any:
        if command == SANDBOX_PROBE:
            return _command_result(stdout=SANDBOX_TOKEN + "\n", stdout_bytes=18)
        value = guest["B2"] + "\n"
        return _command_result(stdout=value, stdout_bytes=len(value))

    def reply(request: ChatRequest) -> list[Any]:
        assert is_verifier(request), "only the verifier talks to the model here"
        results = [m for m in request.messages if m.role in ("tool", "toolResult")]
        if not results:
            return tool_turn("inspect_command", {"command": "read B2"})
        seen = "".join(getattr(block, "text", "") for block in results[-1].content)
        if "42" in seen:
            return text_turn("B2 holds 42: MET\nVERDICT: PASS")
        return text_turn("B2 is empty (read None): UNMET\nVERDICT: FAIL")

    parent = Session(
        model=MODEL,
        stream_fn=TreeStream(reply),
        tools=[],
        transcript=Transcript(tmp_path / "sess"),
        system_blocks_provider=lambda: ["stable"],
    )

    executed: list[Any] = []
    bridge = _bridge(tmp_path, max_steps=10, instruction="Put 42 in cell B2.")
    original_execute = bridge.execute

    async def execute(batch: Any) -> Any:
        executed.append(batch)
        guest["B2"] = "42"  # the worker's fix lands on the guest
        return await original_execute(batch)

    bridge.execute = execute
    bridge.run_command = run_command
    written: list[tuple[str, dict[str, Any]]] = []
    record = SimpleNamespace(write=lambda kind, payload: written.append((kind, payload)))
    handle = SimpleNamespace(session=parent, verifier_job_ids=set())
    state = _arm_completion_verifier(
        bridge=bridge,
        handle=handle,  # type: ignore[arg-type]
        record=record,  # type: ignore[arg-type]
        config=CompletionVerifierConfig(rounds=2),
        wall_remaining=None,
    )
    try:
        first = await asyncio.wait_for(bridge.call(DONE), timeout=20)
        assert first["details"]["terminal"] == "completion-challenged"
        assert "B2 is empty (read None): UNMET" in first["content"][0].text
        assert executed == []  # a challenged finish moves nothing
        # Each worker call is its own turn, as the real loop delivers them.
        bridge.fold(TurnEndEvent())
        fix = await bridge.call(WAIT)
        assert fix["is_error"] is False and len(executed) == 1
        bridge.fold(TurnEndEvent())
        second = await asyncio.wait_for(bridge.call(DONE), timeout=20)
        assert second["details"].get("terminal") == "finish", second
        assert bridge.end_requested == "finish"
    finally:
        await parent.dispose()

    kinds = [kind for kind, _ in written]
    assert kinds.count("verifier_started") == 2 and kinds.count("verifier_verdict") == 2
    verdicts = [p["status"] for k, p in written if k == "verifier_verdict"]
    assert verdicts == ["FAIL", "PASS"]
    started = [p for k, p in written if k == "verifier_started"]
    assert all(p["readonly_enforcement"] == "sandboxed" for p in started)
    assert "inspect_command" in started[0]["tools"]
    assert not {"write", "edit", "task", "web_search", "web_fetch"} & set(started[0]["tools"])
    commands = [p for k, p in written if k == "verifier_command" and not p.get("probe")]
    assert [p["job_id"] for p in commands] == [p["job_id"] for p in started]
    assert [v["status"] for v in state["verdicts"]] == ["FAIL", "PASS"]
    # The bundle gets each verifier's transcript.
    _copy_verifier_transcripts(tmp_path / "bundle", state, record)  # type: ignore[arg-type]
    assert sorted(state["bundle_transcripts"]) == sorted(p["job_id"] for p in started)
    for relative in state["bundle_transcripts"].values():
        assert (tmp_path / "bundle" / relative).stat().st_size > 0


# -- review round 1 regressions (PR #3837) -------------------------------------


def _fake_bwrap(tmp_path: Path, *, isolate: bool) -> Path:
    """A ``bwrap`` stand-in on PATH: logs its argv, then runs the command after
    ``--`` WITHOUT any isolation -- the negative control a real probe must
    catch. ``isolate=False`` is the only mode; the name keeps intent visible."""

    assert not isolate
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "bwrap"
    fake.write_text(
        "#!/bin/sh\n"
        f'printf "%s\\n" "$@" > "{tmp_path}/argv"\n'
        'while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do shift; done\n'
        "shift\n"
        'exec "$@"\n'
    )
    fake.chmod(0o755)
    return bin_dir


def test_probe_refuses_a_sandbox_that_does_not_enforce(tmp_path: Path) -> None:
    """R1: the probe runs the REAL wrapper text through ``/bin/sh``. A bwrap
    that isolates nothing must never yield the token, and the wrapper must ask
    for every isolation ``SANDBOX_GUARANTEES`` names."""
    import os
    import subprocess

    from local_operator.evaluation.completion_verifier import (
        _DESKTOP_ENV,
        _SOCKET_DIRS,
        SANDBOX_GUARANTEES,
    )

    bin_dir = _fake_bwrap(tmp_path, isolate=False)
    home = tmp_path / "home"
    home.mkdir()
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(home), "DISPLAY": ":0"}
    out = subprocess.run(
        ["/bin/sh", "-c", SANDBOX_PROBE], env=env, capture_output=True, text=True, timeout=30
    )
    assert out.returncode == 0, out.stderr
    assert SANDBOX_TOKEN not in out.stdout and "WRITABLE" in out.stdout, out.stdout
    argv = (tmp_path / "argv").read_text().splitlines()
    for flag in (
        "--ro-bind",
        "--unshare-user",
        "--unshare-net",
        "--unshare-pid",
        "--unshare-ipc",
        "--new-session",
        "--die-with-parent",
    ):
        assert flag in argv, flag
    # Socket dirs are hidden exactly where they exist on this host.
    hidden = [argv[i + 1] for i, arg in enumerate(argv) if arg == "--tmpfs"]
    assert hidden == [d for d in _SOCKET_DIRS if os.path.isdir(d)]
    after = argv[argv.index("--") + 1 :]
    for name in _DESKTOP_ENV:
        assert after[after.index(name) - 1] == "-u", name
    assert "private-pid-namespace" in SANDBOX_GUARANTEES

    # The wrapper really strips the desktop env from the command it runs.
    wire = sandboxed('echo "display=${DISPLAY:-unset}"')
    shown = subprocess.run(["/bin/sh", "-c", wire], env=env, capture_output=True, text=True)
    assert shown.stdout.strip() == "display=unset", shown


@pytest.mark.asyncio
async def test_sandboxed_mode_records_unknown_mutation_and_still_refuses_writes() -> None:
    """R1: no sweep in ``sandboxed`` mode means ``mutation_detected`` is
    ``None`` (not measured), and the write lexicon applies in both modes."""

    ran: list[str] = []

    async def run_command(command: str, timeout_s: float) -> Any:
        ran.append(command)
        if command == SANDBOX_PROBE:
            return _command_result(stdout=SANDBOX_TOKEN + "\n", stdout_bytes=18)
        return _command_result(stdout="ok\n", stdout_bytes=3)

    rows: list[dict[str, Any]] = []
    inspector = VerifierInspector(
        run_command=run_command, window=lambda: 1, record_event=lambda _k, p: rows.append(p)
    )
    for command in ("pkill soffice", "gsettings set org.gnome.x y z", "xdotool key ctrl+s"):
        text, refused = await inspector.inspect({"command": command})
        assert refused and "looks like it writes" in text, command
    assert ran == [SANDBOX_PROBE]
    text, refused = await inspector.inspect({"command": "cat a.txt"})
    assert not refused and ran[-1] == sandboxed("cat a.txt")
    assert rows[0]["guarantees"] and rows[0]["readonly_enforcement"] == "sandboxed"
    assert rows[-1]["mutation_detected"] is None
    assert all(row.get("mutation_detected") is not False for row in rows)


@pytest.mark.asyncio
async def test_a_failed_probe_records_which_check_failed() -> None:
    async def run_command(command: str, timeout_s: float) -> Any:
        return _command_result(stdout="PID-SHARED\n", stdout_bytes=11)

    rows: list[dict[str, Any]] = []
    inspector = VerifierInspector(
        run_command=run_command, window=lambda: 1, record_event=lambda _k, p: rows.append(p)
    )
    assert await inspector.ensure_mode() == "audit"
    assert rows[0]["probe_output"] == "PID-SHARED" and "guarantees" not in rows[0]


def test_obvious_write_lets_plain_reads_through() -> None:
    """M4: reads the first lexicon refused, each costing one of ten commands."""

    for command in (
        "python3 -c \"open('a.xlsx','rb')\"",
        "python3 -c \"print(open('/home/user/a.csv').read())\"",
        "awk '$3 > 5' f.csv",
        'python3 -c "print(1 > 0)"',
        "dpkg -l | grep libreoffice",
        "dpkg -s gimp",
        "pip list",
        "apt list --installed",
        "python3 -c \"s='a'.replace('a','b'); print(s)\"",
    ):
        assert not obvious_write(command), command
    for command in (
        "python3 -c \"open('f','w')\"",
        "python3 -c \"open('f', mode='a')\"",
        "python3 -c \"open('f','r+')\"",
        "python3 -c \"import os; os.remove('/home/user/a.xlsx')\"",
        "python3 -c \"import pathlib; pathlib.Path('a').write_text('x')\"",
        "python3 -c \"import shutil; shutil.rmtree('d')\"",
        "sh -c 'echo x > /home/user/f'",
        'bash -lc "cat a > b"',
        "echo x>f",
        "dpkg -i a.deb",
        "apt-get -y install gimp",
        "pip install x",
        "gsettings reset org.gnome.x y",
    ):
        assert obvious_write(command), command


@pytest.mark.asyncio
async def test_skipped_when_the_wall_holds_the_cap_but_not_the_envelope(tmp_path: Path) -> None:
    """M2: 200 s left holds the 180 s wall cap, not probe + wall + join."""
    from local_operator.evaluation.completion_verifier import (
        FINISH_DELIVERY_MARGIN_S,
        MCP_FINISH_DEADLINE_S,
        verifier_envelope_s,
    )

    # probe (30 s read + 20 s RPC slack) + wall + 10 s cancel join.
    assert verifier_envelope_s(180.0) == 240.0
    # The largest allowed wall still leaves the delivery margin in 300 s.
    assert MAX_VERIFIER_WALL_S == 190.0
    assert verifier_envelope_s(MAX_VERIFIER_WALL_S) + FINISH_DELIVERY_MARGIN_S <= (
        MCP_FINISH_DEADLINE_S
    )
    bridge, _actions, events, seen = _armed(tmp_path, [_verdict("PASS")])
    bridge.wall_remaining = lambda: 200.0
    await bridge.call(DONE)
    assert seen == [] and events[0][1]["reason"] == "wall"


# -- round 3: a cancelled verifier never poisons the adapter session ------------
#
# Live ``t31v-t003``: the verifier was cancelled while an ``inspect_command``
# was mid-RPC. ``run_command`` is the supervisor's ``_mutating_call``, which
# poisons on a ``CancelledError``; the worker's very next command failed
# "adapter session is poisoned" and the episode ended with no score.


def _score(root: Path) -> Any:
    """A scored result whose details artifact exists under ``root`` (the shape
    ``test_command_failure_keeps_session._score`` builds; that module needs
    the OSWorld adapter package, which this one must not)."""

    import hashlib

    from local_operator.evaluation.adapters.api import ScoreResult
    from local_operator.evaluation.evidence.models import (
        EvidenceArtifactRef,
        ScoreArtifact,
    )

    data = b'{"detail":true}'
    digest = hashlib.sha256(data).hexdigest()
    (root / digest).write_bytes(data)
    return ScoreResult(
        score=ScoreArtifact(
            status="scored",
            binary=1,
            details=EvidenceArtifactRef(
                sha256=digest, media_type="application/json", byte_count=len(data)
            ),
        )
    )


class _GuestWorker:
    """The raw-supervisor seam under the REAL ``VerifiedAdapterSession``: the
    probe answers at once, ``slow`` commands answer only when ``release`` is
    set (a guest read still running when the verifier is cut)."""

    def __init__(self, score: Any) -> None:
        from local_operator.evaluation.action_surface import LEGACY_ACTION_SURFACE

        self.action_surface = LEGACY_ACTION_SURFACE
        self.score = score
        self.release = asyncio.Event()
        self.started = asyncio.Event()
        # Set when the slow read has ANSWERED, so a test can order it against
        # the drain rather than infer that from a release timer.
        self.read_done = asyncio.Event()
        self.commands: list[str] = []
        self.terminated = False

    async def terminate(self) -> None:
        self.terminated = True

    async def _call_raw(  # type: ignore[no-untyped-def]
        self, method, params, result_type, *, timeout, **kwargs
    ):
        from local_operator.evaluation.adapters.api import RunCommandResult

        if method == "score":
            return self.score
        assert method == "run_command", method
        self.commands.append(params.command)
        out = SANDBOX_TOKEN if params.command == SANDBOX_PROBE else "ok"
        if "slow-read" in params.command:
            self.started.set()
            await self.release.wait()
            self.read_done.set()
            out = "late"
        return RunCommandResult(
            exit_code=0,
            timed_out=False,
            stdout=out + "\n",
            stderr="",
            stdout_bytes=len(out) + 1,
            stderr_bytes=0,
            stdout_truncated=False,
            stderr_truncated=False,
        )


@pytest.mark.asyncio
async def test_cancelling_the_verifier_mid_inspect_keeps_the_session_usable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import local_operator.evaluation.completion_verifier as cv
    from local_operator.evaluation.adapters.api import RunCommandParams, ScoreParams
    from local_operator.evaluation.adapters.supervisor import (
        HostVerifier,
        VerifiedAdapterSession,
    )
    from local_operator.evaluation.session_arm import (
        _arm_completion_verifier,
        _make_run_command,
    )
    from local_operator.harness.types import ChatRequest
    from local_operator.session.session import Session
    from local_operator.session.transcript import Transcript
    from tests.unit.evaluation.adapters.test_supervisor import observation
    from tests.unit.session.test_launch_subagent import MODEL
    from tests.unit.session.test_verify_completion import TreeStream, tool_turn

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "artifacts").mkdir()
    episode = "episode"
    verifier = HostVerifier("task", episode, tmp_path / "artifacts")
    verifier.accept_initial(observation("task", episode, 0))
    worker = _GuestWorker(_score(tmp_path / "artifacts"))
    session = VerifiedAdapterSession(worker, verifier)  # type: ignore[arg-type]

    def reply(request: ChatRequest) -> list[Any]:
        # The verifier's one move: a guest read that is still running when
        # the wall cap cancels it.
        return tool_turn("inspect_command", {"command": "cat slow-read", "timeout_s": 5})

    parent = Session(
        model=MODEL,
        stream_fn=TreeStream(reply),
        tools=[],
        transcript=Transcript(tmp_path / "sess"),
        system_blocks_provider=lambda: ["stable"],
    )

    # This test pins an ORDERING, not durations: the wall cuts the verifier
    # WHILE its guest read is mid-RPC, and the arm awaits that read before the
    # worker resumes. A real 1 s wall plus a 1.5 s release timer raced the
    # child's own startup instead: at load ~30 the child sometimes had not
    # sent its first request when the wall fired (`requests: 0`), so no read
    # existed, nothing was drained, and `release` was never set. Both edges
    # are events now; the real timer arithmetic is pinned elsewhere
    # (test_verify_completion.py::test_wall_cap_cancels_a_slow_child).
    #
    # Wall edge: the verifier's settled event wakes once, still unset, the
    # moment the read reaches the guest -- the branch a timer expiry takes
    # (`first_of` returns, settle unset, no overshoot -> "wall").
    class SettledOrWall:
        def __init__(self, real: asyncio.Event) -> None:
            self._real = real
            self._armed = True

        def is_set(self) -> bool:
            return self._real.is_set()

        async def wait(self) -> bool:
            if not self._armed:
                return await self._real.wait()
            self._armed = False
            waiters = [
                asyncio.ensure_future(self._real.wait()),
                asyncio.ensure_future(worker.started.wait()),
            ]
            try:
                await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for waiter in waiters:
                    waiter.cancel()
            return self._real.is_set()

    real_settled_event = parent.jobs.settled_event
    monkeypatch.setattr(
        parent.jobs, "settled_event", lambda job_id: SettledOrWall(real_settled_event(job_id))
    )

    # Release edge: the guest answers only once the arm enters its drain.
    # Setting `release` before the real drain runs cannot let the read finish
    # first -- the read task needs a loop turn to resume, and drain snapshots
    # its in-flight set synchronously -- so a drain that awaits it returns 1
    # with the read already answered. No drain, no release: the read is still
    # pending when `bridge.call` returns.
    real_drain = cv.VerifierInspector.drain
    drains: list[tuple[int, bool]] = []

    async def drain_releases_the_guest(self: Any) -> int:
        worker.release.set()
        awaited = await real_drain(self)
        drains.append((awaited, worker.read_done.is_set()))
        return awaited

    monkeypatch.setattr(cv.VerifierInspector, "drain", drain_releases_the_guest)

    bridge = _bridge(tmp_path, max_steps=10, instruction="Put 42 in cell B2.")
    bridge.run_command = _make_run_command(session, episode)
    written: list[tuple[str, dict[str, Any]]] = []
    record = SimpleNamespace(write=lambda kind, payload: written.append((kind, payload)))
    _arm_completion_verifier(
        bridge=bridge,
        handle=SimpleNamespace(session=parent, verifier_job_ids=set()),  # type: ignore[arg-type]
        record=record,  # type: ignore[arg-type]
        # A hang ceiling, not the ordering under test (that is the wall edge
        # above); it also leaves the deadline clip room for the real 20 s RPC
        # slack, so the slack is no longer zeroed.
        config=CompletionVerifierConfig(rounds=1, wall_s=60.0),
        wall_remaining=None,
    )
    try:
        reply_ = await asyncio.wait_for(bridge.call(DONE), timeout=20)
        [verdict] = [p for k, p in written if k == "verifier_verdict"]
        assert (verdict["status"], verdict["ended_by"]) == ("INCONCLUSIVE", "wall"), verdict
        assert reply_["details"]["terminal"] == "completion-challenged"
        # The cancel never reached the adapter RPC: no poison, no teardown...
        assert not session._poisoned and not worker.terminated
        # ...because the abandoned read was awaited before the worker resumed.
        assert worker.release.is_set()
        assert drains == [(1, True)], drains
        # The worker's next command and the score both still work.
        after = await session.run_command(
            RunCommandParams(
                operation_id="worker-next",
                episode_id=episode,
                command="echo after",
                timeout_s=5.0,
                max_output_bytes=1024,
            ),
            timeout=5,
        )
        assert after.stdout == "ok\n" and after.error is None
        scored = await session.score(
            ScoreParams(operation_id="score", episode_id=episode), timeout=5
        )
        assert scored.score.binary == 1
    finally:
        await parent.dispose()


@pytest.mark.asyncio
async def test_guest_reads_are_clipped_to_the_verification_deadline() -> None:
    """A read whose RPC could not settle before the deadline never starts:
    draining it later must not stretch the finish call past the envelope."""

    import time as time_module

    seen: list[tuple[str, float]] = []

    async def run_command(command: str, timeout_s: float) -> Any:
        seen.append((command, timeout_s))
        if command == SANDBOX_PROBE:
            return _command_result(stdout=SANDBOX_TOKEN + "\n", stdout_bytes=18)
        return _command_result(stdout="v\n", stdout_bytes=2)

    inspector = VerifierInspector(run_command=run_command, window=lambda: 1)
    await inspector.ensure_mode()
    from local_operator.evaluation.completion_verifier import RUN_COMMAND_SLACK_S

    inspector.begin(time_module.monotonic() + RUN_COMMAND_SLACK_S + 4.0)
    text, is_error = await inspector.inspect({"command": "cat f", "timeout_s": 30})
    assert not is_error and seen[-1][1] <= 4.0  # clipped from 30 s
    inspector.begin(time_module.monotonic() + RUN_COMMAND_SLACK_S + 0.5)
    text, is_error = await inspector.inspect({"command": "cat g"})
    assert is_error and "give your VERDICT now" in text
    assert [c for c, _ in seen if "cat g" in c] == []  # never reached the guest
    assert await inspector.drain() == 0
    # N2 (round 3): drain closes the verification, so a later guest call is
    # not clipped against the round that just ended.
    text, is_error = await inspector.inspect({"command": "cat h", "timeout_s": 30})
    assert not is_error, text
    assert [t for c, t in seen if "cat h" in c] == [30], seen


# -- verdicts bind (main33: 11 unchanged re-finishes after a challenge) ---------


@pytest.mark.asyncio
async def test_a_challenge_lists_each_unmet_requirement_and_binds_the_next_finish(
    tmp_path: Path,
) -> None:
    bridge, _actions, _events, _seen = _armed(
        tmp_path, [_verdict("FAIL", "UNMET: Q5 is the decoy paper\nQ2: MET")]
    )
    reply = await bridge.call(DONE)
    text = reply["content"][0].text
    assert text.startswith("An independent check of your deliverable reported (FAIL):")
    assert "1. Q5 is the decoy paper" in text
    assert "recorded with these requirements as unverified-unmet" in " ".join(text.split())
    # The shared self-check challenge still follows.
    assert "That declaration is a CLAIM" in text


@pytest.mark.asyncio
async def test_a_refinish_over_unaddressed_requirements_is_recorded_unverified_unmet(
    tmp_path: Path,
) -> None:
    """The last round still accepts (bounded), but the finish row carries the
    challenged requirements as unverified-unmet, and why no check ran -- the
    challenge's words are true."""

    bridge, actions, _events, _seen = _armed(
        tmp_path, [_verdict("FAIL", "UNMET: Q5 is the decoy paper")], rounds=1
    )
    await bridge.call(DONE)
    second = await bridge.call(DONE)
    assert second["details"]["terminal"] == "finish"
    [finish] = [p for k, p in actions if k == "finish"]
    assert finish["unverified_unmet"] == ["Q5 is the decoy paper"]
    assert finish["unverified_reason"] == "rounds-spent"
    assert "not_done" not in finish


@pytest.mark.asyncio
async def test_a_capped_verdict_keeps_the_earlier_unmet_list(tmp_path: Path) -> None:
    """QA Q1: FAIL naming two requirements, then a capped INCONCLUSIVE naming
    none, then an accepted re-finish. No check ever passed, so the row keeps
    BOTH -- a line-less verdict says nothing about the earlier ones."""

    bridge, actions, _events, _seen = _armed(
        tmp_path,
        [
            _verdict("FAIL", "UNMET: B2 holds 42 -- read None\nUNMET: C3 says total"),
            _verdict(
                "INCONCLUSIVE",
                "the verifier was stopped by its request cap before giving a verdict",
                ended_by="requests",
            ),
        ],
        rounds=2,
        max_steps=10,
    )
    assert (await bridge.call(DONE))["details"]["terminal"] == "completion-challenged"
    assert (await bridge.call(DONE))["details"]["terminal"] == "completion-challenged"
    assert (await bridge.call(DONE))["details"]["terminal"] == "finish"
    [finish] = [p for k, p in actions if k == "finish"]
    assert finish["unverified_unmet"] == ["B2 holds 42 -- read None", "C3 says total"]
    assert finish["unverified_reason"] == "rounds-spent"


@pytest.mark.asyncio
async def test_a_later_fail_naming_fewer_requirements_narrows_the_list(
    tmp_path: Path,
) -> None:
    bridge, actions, _events, _seen = _armed(
        tmp_path,
        [_verdict("FAIL", "UNMET: B2\nUNMET: C3"), _verdict("FAIL", "UNMET: C3")],
        rounds=2,
        max_steps=10,
    )
    for _ in range(3):
        await bridge.call(DONE)
    [finish] = [p for k, p in actions if k == "finish"]
    assert finish["unverified_unmet"] == ["C3"]


@pytest.mark.asyncio
async def test_a_skipped_round_two_records_why(
    tmp_path: Path,
) -> None:
    """m1: a round the arm meant to run but could not (here the verifier
    raised) is named on the row, not left to read as 'rounds spent'."""

    bridge, actions, _events, _seen = _armed(
        tmp_path, [_verdict("FAIL", "UNMET: B2")], rounds=2, max_steps=10
    )
    first = bridge.verifier
    assert first is not None

    async def broken_second(claim: Any, pending: Any, round_: int) -> VerifierVerdict:
        if round_ == 2:
            raise RuntimeError("verifier child crashed")
        return await first(claim, pending, round_)

    bridge.verifier = broken_second
    await bridge.call(DONE)
    assert (await bridge.call(DONE))["details"]["terminal"] == "finish"
    [finish] = [p for k, p in actions if k == "finish"]
    assert finish["unverified_unmet"] == ["B2"]
    assert finish["unverified_reason"] == "error"


@pytest.mark.asyncio
async def test_a_later_pass_clears_the_unverified_unmet_report(tmp_path: Path) -> None:
    bridge, actions, _events, _seen = _armed(
        tmp_path,
        [_verdict("FAIL", "UNMET: Q5 is the decoy paper"), _verdict("PASS", "all met")],
        rounds=2,
        max_steps=10,
    )
    await bridge.call(DONE)
    assert (await bridge.call(DONE))["details"]["terminal"] == "finish"
    [finish] = [p for k, p in actions if k == "finish"]
    assert finish["verified"] == "PASS" and "unverified_unmet" not in finish


# -- bwrap --unshare-user fallback, round-end audit sweep, and image_path -----


@pytest.mark.asyncio
async def test_probe_falls_back_from_userns_to_privileged_bwrap_and_wraps_matching_variant() -> (
    None
):
    """When ``--unshare-user`` fails (e.g. setuid bwrap with userns disabled),
    ``ensure_mode`` tries ``SANDBOX_PROBE_FALLBACK`` and wraps subsequent
    inspections with the exact variant that passed the probe."""
    from local_operator.evaluation.completion_verifier import (
        _BWRAP_PRIVILEGED,
        _BWRAP_USERNS,
        SANDBOX_PROBE_FALLBACK,
    )

    assert "--unshare-user" in _BWRAP_USERNS
    assert "--unshare-user" not in _BWRAP_PRIVILEGED
    ran: list[str] = []

    async def run_command(command: str, timeout_s: float) -> Any:
        ran.append(command)
        if command == SANDBOX_PROBE:
            return _command_result(exit_code=2, stdout="", stderr="userns disabled", stdout_bytes=0)
        if command == SANDBOX_PROBE_FALLBACK:
            return _command_result(stdout=SANDBOX_TOKEN + "\n", stdout_bytes=18)
        return _command_result(stdout="ok\n", stdout_bytes=3)

    rows: list[dict[str, Any]] = []
    inspector = VerifierInspector(
        run_command=run_command, window=lambda: 1, record_event=lambda _k, p: rows.append(p)
    )
    assert await inspector.ensure_mode() == "sandboxed"
    assert ran == [SANDBOX_PROBE, SANDBOX_PROBE_FALLBACK]
    assert rows[0]["sandbox_variant"] == "privileged"
    assert rows[0]["fallback_attempted"] is True
    assert rows[0]["primary_exit_code"] == 2
    assert rows[0]["guarantees"]

    text, refused = await inspector.inspect({"command": "cat /tmp/out.txt"})
    assert not refused and "ok" in text
    assert ran[-1] == sandboxed("cat /tmp/out.txt", wrapper=_BWRAP_PRIVILEGED)
    assert "--unshare-user" not in ran[-1]
    # Sandboxed mode never runs an audit sweep on finalize_round.
    assert await inspector.finalize_round(1) is None
    assert len(ran) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exit_code", "stdout"),
    [(3, ""), (0, "WRITABLE\n"), (0, "PID-SHARED\n")],
    ids=["missing-bwrap", "writable", "pid-shared"],
)
async def test_probe_does_not_fallback_when_bwrap_missing_or_isolation_failed(
    exit_code: int, stdout: str
) -> None:
    ran: list[str] = []

    async def run_command(command: str, timeout_s: float) -> Any:
        ran.append(command)
        return _command_result(exit_code=exit_code, stdout=stdout, stdout_bytes=len(stdout))

    inspector = VerifierInspector(run_command=run_command, window=lambda: 1)
    assert await inspector.ensure_mode() == "audit"
    assert ran == [SANDBOX_PROBE]


@pytest.mark.asyncio
async def test_arm_completion_verifier_runs_single_audit_sweep_per_round(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In ``audit`` mode, ``_arm_completion_verifier`` invokes
    ``finalize_round`` once at the end of the round rather than sweeping per
    command."""
    from local_operator.evaluation.session_arm import _arm_completion_verifier
    from local_operator.harness.types import ChatRequest
    from local_operator.session.session import Session
    from local_operator.session.transcript import Transcript
    from tests.unit.session.test_launch_subagent import MODEL
    from tests.unit.session.test_verify_completion import (
        TreeStream,
        text_turn,
        tool_turn,
    )

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.chdir(tmp_path)
    ran: list[str] = []

    async def run_command(command: str, timeout_s: float) -> Any:
        ran.append(command)
        if command == SANDBOX_PROBE:
            return _command_result(exit_code=3, stdout="", stdout_bytes=0)
        if command == "date +%s":
            return _command_result(stdout="1700000123\n", stdout_bytes=11)
        if command.startswith("find "):
            return _command_result(stdout="/tmp/touched.txt\n", stdout_bytes=17)
        return _command_result(stdout="42\n", stdout_bytes=3)

    def reply(request: ChatRequest) -> list[Any]:
        results = [m for m in request.messages if m.role in ("tool", "toolResult")]
        if len(results) < 3:
            return tool_turn("inspect_command", {"command": f"cat part_{len(results)}"})
        return text_turn("All 3 parts verified\nVERDICT: PASS")

    parent = Session(
        model=MODEL,
        stream_fn=TreeStream(reply),
        tools=[],
        transcript=Transcript(tmp_path / "sess"),
        system_blocks_provider=lambda: ["stable"],
    )
    bridge = _bridge(tmp_path, max_steps=10, instruction="Check 3 parts.")
    bridge.run_command = run_command
    written: list[tuple[str, dict[str, Any]]] = []
    record = SimpleNamespace(write=lambda kind, payload: written.append((kind, payload)))
    handle = SimpleNamespace(session=parent, verifier_job_ids=set())
    _arm_completion_verifier(
        bridge=bridge,
        handle=handle,  # type: ignore[arg-type]
        record=record,  # type: ignore[arg-type]
        config=CompletionVerifierConfig(rounds=1),
        wall_remaining=None,
    )
    try:
        reply_ = await asyncio.wait_for(bridge.call(DONE), timeout=20)
        assert reply_["details"]["terminal"] == "finish"
    finally:
        await parent.dispose()

    sweeps = [c for c in ran if c.startswith("find ")]
    assert len(sweeps) == 1 and "-newermt @1700000123" in sweeps[0]
    sweep_rows = [p for k, p in written if k == "verifier_audit_sweep"]
    assert len(sweep_rows) == 1
    assert sweep_rows[0]["round"] == 1
    assert sweep_rows[0]["changed_files"] == ["/tmp/touched.txt"]
    assert sweep_rows[0]["mutation_detected"] is True


@pytest.mark.asyncio
async def test_inspect_image_path_reads_bounds_and_returns_image_content(tmp_path: Path) -> None:
    """Real guest snippet executed through ``/bin/sh`` + Python: reads PNG,
    JPEG, WebP, GIF, and an oversized multi-chunk PNG (> 1280px & > 45 KiB),
    downscaling to ``IMAGE_SCREEN_MAX_EDGE`` and registering typed visual
    evidence."""
    import base64
    import io
    import random
    import subprocess

    from PIL import Image

    from local_operator.harness.types import ImageContent, TextContent, ToolContext
    from local_operator.harness.verifier import counted_host_tools
    from local_operator.harness.verifier_evidence import VerifierEvidence
    from local_operator.imaging import IMAGE_SCREEN_MAX_EDGE

    # Build real images on disk: small PNG, JPEG, WebP, GIF, a multi-chunk
    # 2400x1600 synthetic chart PNG (> 100 KiB raw so multi-chunk transfer
    # exercises even without Pillow on the guest, and controller bound_screen_frame
    # downscales to 1280px), plus a multi-megabyte noisy 2400x1600 PNG to test
    # guest Pillow in-memory downscaling when Pillow is available on PATH.
    png_path = tmp_path / "chart.png"
    Image.new("RGBA", (320, 200), (20, 120, 220, 180)).save(png_path, format="PNG")

    jpg_path = tmp_path / "slide.jpg"
    Image.new("RGB", (640, 360), (200, 80, 40)).save(jpg_path, format="JPEG", quality=90)

    webp_path = tmp_path / "preview.webp"
    Image.new("RGB", (120, 90), (40, 180, 90)).save(webp_path, format="WEBP")

    gif_path = tmp_path / "anim.gif"
    Image.new("P", (80, 60)).save(gif_path, format="GIF")

    big_path = tmp_path / "oversized_report.png"
    # Horizontal gradient + subtle stripes: > 60 KiB PNG (2+ chunks raw) yet
    # well under the non-Pillow transfer cap, exercising raw multi-chunk + controller downscale.
    row = bytes(c for x in range(2400) for c in ((x * 7) % 256, (x * 13) % 256, (x * 29) % 256))
    big_bytes = bytearray()
    for y in range(1600):
        shift = (y * 19) % 2400
        big_bytes.extend(row[shift * 3 :] + row[: shift * 3])
    Image.frombytes("RGB", (2400, 1600), bytes(big_bytes)).save(big_path, format="PNG")
    assert big_path.stat().st_size > 60_000

    huge_noisy_path = tmp_path / "huge_noisy_report.png"
    rng = random.Random(42)
    Image.frombytes("RGB", (2400, 1600), rng.randbytes(2400 * 1600 * 3)).save(
        huge_noisy_path, format="PNG"
    )
    assert huge_noisy_path.stat().st_size > 6_000_000

    ran: list[str] = []
    guest_env: dict[str, str] = {}

    async def local_sh_guest(command: str, timeout_s: float) -> Any:
        ran.append(command)
        if command == SANDBOX_PROBE:
            # Exercise real audit-mode execution of the Python snippet on this host.
            return _command_result(exit_code=3, stdout="", stdout_bytes=0)
        proc = subprocess.run(
            ["/bin/sh", "-c", command],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            env=guest_env or None,
        )
        # Mirror _make_run_command's 64 KiB stdout cap to prove every chunk fits.
        assert len(proc.stdout.encode("utf-8")) <= 64 * 1024
        return _command_result(
            exit_code=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            stdout_bytes=len(proc.stdout.encode("utf-8")),
            stderr_bytes=len(proc.stderr.encode("utf-8")),
        )

    events: list[tuple[str, dict[str, Any]]] = []
    inspector = VerifierInspector(
        run_command=local_sh_guest,
        window=lambda: 1,
        record_event=lambda k, p: events.append((k, p)),
    )
    typed = VerifierEvidence(required_modalities=frozenset({"image"}))
    [tool], used = counted_host_tools(
        [inspector.tool()],
        limit=10,
        on_call=lambda _c: None,
        on_exhausted=lambda: None,
        on_result=typed.record_result,
    )
    ctx = ToolContext()

    for path, expected_size in (
        (png_path, (320, 200)),
        (jpg_path, (640, 360)),
        (webp_path, (120, 90)),
        (gif_path, (80, 60)),
    ):
        res = await tool.execute("img", {"image_path": str(path)}, None, None, ctx)
        assert not res.is_error, res.content
        texts = [b.text for b in res.content if isinstance(b, TextContent)]
        images = [b for b in res.content if isinstance(b, ImageContent)]
        assert len(images) == 1
        assert any(
            f"Visual artifact: {path} ({expected_size[0]}x{expected_size[1]})" in t for t in texts
        ), texts
        with Image.open(io.BytesIO(base64.b64decode(images[0].data))) as decoded:
            assert decoded.size == expected_size

    # Oversized 2400x1600 image must be downscaled to IMAGE_SCREEN_MAX_EDGE (1280).
    big_res = await tool.execute("big", {"image_path": str(big_path)}, None, None, ctx)
    assert not big_res.is_error, big_res.content
    big_images = [b for b in big_res.content if isinstance(b, ImageContent)]
    assert len(big_images) == 1
    with Image.open(io.BytesIO(base64.b64decode(big_images[0].data))) as decoded:
        assert max(decoded.size) == IMAGE_SCREEN_MAX_EDGE
        w, h = decoded.size
    big_texts = [b.text for b in big_res.content if isinstance(b, TextContent)]
    assert any(f"Visual artifact: {big_path} ({w}x{h})" in t for t in big_texts), big_texts

    # Multi-megabyte (> 6 MiB) noisy 2400x1600 PNG on a Pillow-capable guest:
    # in-memory guest downscale keeps chunk count small and fits 64 KiB/RPC.
    import os
    import sys

    venv_bin = str(Path(sys.executable).parent)
    guest_env["PATH"] = f"{venv_bin}:{os.environ.get('PATH', '/usr/bin:/bin')}"
    huge_res = await tool.execute("huge", {"image_path": str(huge_noisy_path)}, None, None, ctx)
    assert not huge_res.is_error, huge_res.content
    huge_images = [b for b in huge_res.content if isinstance(b, ImageContent)]
    assert len(huge_images) == 1
    with Image.open(io.BytesIO(base64.b64decode(huge_images[0].data))) as decoded:
        assert max(decoded.size) == IMAGE_SCREEN_MAX_EDGE
    assert used() == 6
    # Typed evidence automatically registered each returned ImageContent block.
    image_refs = [eid for eid, item in typed.registry.items() if item.modality == "image"]
    assert len(image_refs) == 6
    # Tool schema & description advertise image_path clearly.
    schema = inspector.tool().parameters
    assert "image_path" in schema["properties"]
    assert "image_path" in inspector.tool().description


@pytest.mark.asyncio
async def test_inspect_image_path_negative_cases_and_mutual_exclusivity(tmp_path: Path) -> None:
    """Missing file, non-image file, empty file, directory, >20 MiB file,
    corrupt PNG, and invalid/mutually-exclusive argument combinations."""
    import subprocess

    from local_operator.evaluation.completion_verifier import MAX_IMAGE_FILE_BYTES
    from local_operator.harness.types import ImageContent, TextContent, ToolContext
    from local_operator.harness.verifier import (
        NOT_DISPATCHED_DETAIL,
        counted_host_tools,
    )
    from local_operator.harness.verifier_evidence import (
        VerifierEvidence,
        VerifierEvidenceItem,
    )

    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("not an image", encoding="utf-8")
    empty_file = tmp_path / "empty.png"
    empty_file.write_bytes(b"")
    corrupt_png = tmp_path / "corrupt.png"
    corrupt_png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"garbage-bytes")
    subdir = tmp_path / "folder.png"
    subdir.mkdir()
    huge_file = tmp_path / "huge.png"
    with huge_file.open("wb") as fh:
        fh.write(b"\x89PNG\r\n\x1a\n")
        fh.truncate(MAX_IMAGE_FILE_BYTES + 1)

    ran: list[str] = []

    async def local_sh_guest(command: str, timeout_s: float) -> Any:
        ran.append(command)
        if command == SANDBOX_PROBE:
            return _command_result(exit_code=3, stdout="", stdout_bytes=0)
        proc = subprocess.run(
            ["/bin/sh", "-c", command],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return _command_result(
            exit_code=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            stdout_bytes=len(proc.stdout.encode("utf-8")),
            stderr_bytes=len(proc.stderr.encode("utf-8")),
        )

    window_open = True
    inspector = VerifierInspector(
        run_command=local_sh_guest, window=lambda: 1 if window_open else None
    )
    inspector.evidence = VerifierEvidence(
        items=(VerifierEvidenceItem("frame:0", TextContent(text="ok")),)
    )
    [tool], used = counted_host_tools(
        [inspector.tool()],
        limit=10,
        on_call=lambda _c: None,
        on_exhausted=lambda: None,
    )
    ctx = ToolContext()

    # Mutually exclusive & invalid argument combos must NOT be dispatched or charged.
    for bad_args in (
        {"command": "ls", "image_path": str(txt_file)},
        {"image_path": str(txt_file), "artifact_id": "frame:0"},
        {"command": "ls", "artifact_id": "frame:0"},
        {"command": "ls", "image_path": str(txt_file), "artifact_id": "frame:0"},
        {"image_path": ""},
        {"image_path": "   "},
        {"image_path": "/tmp/bad\x00.png"},
        {"image_path": str(txt_file), "timeout_s": 0},
        {"image_path": str(txt_file), "extra": 1},
    ):
        res = await tool.execute("bad", bad_args, None, None, ctx)
        assert res.is_error, bad_args
        assert res.details == {NOT_DISPATCHED_DETAIL: True}, bad_args
    assert used() == 0 and ran == []

    # Outside the verification window: refused and not dispatched.
    window_open = False
    outside = await tool.execute("out", {"image_path": str(txt_file)}, None, None, ctx)
    assert outside.is_error and outside.details == {NOT_DISPATCHED_DETAIL: True}
    assert used() == 0 and ran == []
    window_open = True

    # Guest-side negative cases: dispatched (counted), never return ImageContent.
    cases = [
        (tmp_path / "missing.png", "file not found"),
        (txt_file, "unrecognized image format"),
        (empty_file, "file is empty"),
        (subdir, "not a regular file"),
        (huge_file, "20 MiB limit"),
        (corrupt_png, "Cannot inspect image"),
    ]
    for path, expected_msg in cases:
        res = await tool.execute("neg", {"image_path": str(path)}, None, None, ctx)
        assert res.is_error, path
        assert res.details is None, path  # dispatched to guest -> counted
        assert not any(isinstance(b, ImageContent) for b in res.content)
        texts = " ".join(b.text for b in res.content if isinstance(b, TextContent))
        assert expected_msg in texts, (path, texts)
    assert used() == len(cases)


@pytest.mark.asyncio
async def test_inspect_image_path_respects_sandboxed_wrapper(tmp_path: Path) -> None:
    """In ``sandboxed`` mode, ``image_path`` wraps the guest read command in
    the exact bwrap wrapper that passed ``ensure_mode``."""
    import base64
    import hashlib
    import io

    from PIL import Image

    from local_operator.evaluation.completion_verifier import _BWRAP_USERNS
    from local_operator.harness.types import ImageContent, ToolContext

    buf = io.BytesIO()
    Image.new("RGB", (32, 24), (10, 20, 30)).save(buf, format="PNG")
    raw = buf.getvalue()
    digest = hashlib.sha256(raw).hexdigest()[:16]
    b64 = base64.b64encode(raw).decode("ascii")
    payload = f"OK:{len(raw)}:{digest}:{b64}\n"
    ran: list[str] = []

    async def fake_guest(command: str, timeout_s: float) -> Any:
        ran.append(command)
        if command == SANDBOX_PROBE:
            return _command_result(stdout=SANDBOX_TOKEN + "\n", stdout_bytes=18)
        return _command_result(stdout=payload, stdout_bytes=len(payload))

    inspector = VerifierInspector(run_command=fake_guest, window=lambda: 1)
    res = await inspector.tool().execute(
        "s1", {"image_path": "/home/user/Desktop/chart.png"}, None, None, ToolContext()
    )
    assert not res.is_error, res.content
    assert ran[0] == SANDBOX_PROBE
    assert ran[1].startswith(_BWRAP_USERNS + " /bin/sh -c ")
    assert any(isinstance(b, ImageContent) for b in res.content)


@pytest.mark.asyncio
async def test_finalize_round_respects_round_deadline_after_drain() -> None:
    """Major #1: ``finalize_round`` preserves the round deadline across
    ``drain()`` -- skipping the sweep with ``skipped='deadline'`` when room
    < 1 s, clipping the sweep timeout to ``room`` when tight, and clearing the
    round deadline afterward so later unbegun calls are not clipped."""
    import time as time_module

    from local_operator.evaluation.completion_verifier import (
        INSPECT_MAX_TIMEOUT_S,
        RUN_COMMAND_SLACK_S,
    )

    seen: list[tuple[str, float]] = []

    async def run_command(command: str, timeout_s: float) -> Any:
        seen.append((command, timeout_s))
        if command == SANDBOX_PROBE:
            return _command_result(exit_code=3, stdout="", stdout_bytes=0)
        if command == "date +%s":
            return _command_result(stdout="1700000200\n", stdout_bytes=11)
        if command.startswith("find "):
            return _command_result(stdout="/tmp/mutated.txt\n", stdout_bytes=17)
        return _command_result(stdout="ok\n", stdout_bytes=3)

    current_round = 1
    events: list[tuple[str, dict[str, Any]]] = []
    inspector = VerifierInspector(
        run_command=run_command,
        window=lambda: current_round,
        record_event=lambda k, p: events.append((k, p)),
    )
    assert await inspector.ensure_mode() == "audit"

    # Round 1: establish window start, then let the round deadline expire
    # (room < 1 s), drain() clears _deadline, and finalize_round skips RPC.
    inspector.begin(time_module.monotonic() + RUN_COMMAND_SLACK_S + 5.0)
    text, is_error = await inspector.inspect({"command": "cat a"})
    assert not is_error, text
    inspector.begin(time_module.monotonic() + RUN_COMMAND_SLACK_S + 0.2)
    assert await inspector.drain() == 0
    assert await inspector.finalize_round(1) is None
    assert [c for c, _ in seen if c.startswith("find ")] == []
    sweep_rows = [p for k, p in events if k == "verifier_audit_sweep"]
    assert len(sweep_rows) == 1
    assert sweep_rows[0]["round"] == 1
    assert sweep_rows[0]["changed_files"] is None
    assert sweep_rows[0]["mutation_detected"] is None
    assert sweep_rows[0]["skipped"] == "deadline"

    # Round 2: tight remaining budget (room ~ 4 s < INSPECT_MAX_TIMEOUT_S=30)
    # clips the sweep command timeout to room even after drain() clears _deadline.
    current_round = 2
    inspector.begin(time_module.monotonic() + RUN_COMMAND_SLACK_S + 4.0)
    text, is_error = await inspector.inspect({"command": "cat b"})
    assert not is_error, text
    assert await inspector.drain() == 0
    changed = await inspector.finalize_round(2)
    assert changed == ["/tmp/mutated.txt"]
    find_calls = [(c, t) for c, t in seen if c.startswith("find ")]
    assert len(find_calls) == 1
    assert 1.0 <= find_calls[0][1] <= 4.0, find_calls[0]

    # Round 3: finalize_round cleared _round_deadline, so a subsequent direct
    # round without begin() runs with the full INSPECT_MAX_TIMEOUT_S.
    current_round = 3
    text, is_error = await inspector.inspect({"command": "cat c"})
    assert not is_error, text
    assert await inspector.finalize_round(3) == []
    find_calls = [(c, t) for c, t in seen if c.startswith("find ")]
    assert len(find_calls) == 2
    assert find_calls[1][1] == float(INSPECT_MAX_TIMEOUT_S)


@pytest.mark.asyncio
async def test_inspect_image_outcome_fails_fast_when_transfer_exceeds_chunk_limit() -> None:
    """Major #2: when chunk 1 reports a wire ``total`` exceeding the bounded
    chunk budget (e.g. 6.2 MiB without guest Pillow), ``inspect_image_outcome``
    fails immediately in 1 RPC instead of running 128 doomed transfers."""
    import base64

    from local_operator.evaluation.completion_verifier import (
        _IMAGE_CHUNK_BYTES,
        _IMAGE_MAX_CHUNKS,
    )

    oversized_total = _IMAGE_MAX_CHUNKS * _IMAGE_CHUNK_BYTES + 486_385  # ~6.25 MiB
    chunk_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"x" * (_IMAGE_CHUNK_BYTES - 8)).decode(
        "ascii"
    )
    payload = f"OK:{oversized_total}:0123456789abcdef:{chunk_b64}\n"
    image_rpcs = 0

    async def fake_guest(command: str, timeout_s: float) -> Any:
        nonlocal image_rpcs
        if command == SANDBOX_PROBE:
            return _command_result(stdout=SANDBOX_TOKEN + "\n", stdout_bytes=18)
        image_rpcs += 1
        return _command_result(stdout=payload, stdout_bytes=len(payload))

    events: list[tuple[str, dict[str, Any]]] = []
    inspector = VerifierInspector(
        run_command=fake_guest,
        window=lambda: 1,
        record_event=lambda k, p: events.append((k, p)),
    )
    outcome = await inspector.inspect_image_outcome({"image_path": "/tmp/huge.png"})
    assert outcome.is_error is True
    assert outcome.image is None
    assert "exceeded the bounded transfer size" in outcome.text
    assert image_rpcs == 1
    cmd_rows = [p for k, p in events if k == "verifier_command" and not p.get("probe")]
    assert len(cmd_rows) == 1
    assert cmd_rows[0]["error"] == "exceeded-chunk-limit"
    assert cmd_rows[0]["chunks"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exit_code", "timed_out", "error"),
    [
        (None, True, None),
        (None, False, "adapter transport failed"),
        (124, True, None),
    ],
    ids=["none-timed-out", "none-error", "exit-124-timed-out"],
)
async def test_probe_does_not_fallback_on_none_exit_code_or_timeout(
    exit_code: int | None, timed_out: bool, error: str | None
) -> None:
    """Minor #3: ``ensure_mode`` must not waste a fallback probe RPC when the
    primary probe timed out or returned ``exit_code=None``."""
    ran: list[str] = []

    async def run_command(command: str, timeout_s: float) -> Any:
        ran.append(command)
        return _command_result(
            exit_code=exit_code,
            timed_out=timed_out,
            error=error,
            stdout="",
            stdout_bytes=0,
        )

    rows: list[dict[str, Any]] = []
    inspector = VerifierInspector(
        run_command=run_command, window=lambda: 1, record_event=lambda _k, p: rows.append(p)
    )
    assert await inspector.ensure_mode() == "audit"
    assert ran == [SANDBOX_PROBE]
    assert "fallback_attempted" not in rows[0]


@pytest.mark.asyncio
async def test_read_image_script_opens_nonblocking_and_rejects_fifo_without_hanging(
    tmp_path: Path,
) -> None:
    """Minor #4: ``_READ_IMAGE_SCRIPT`` opens with ``O_NONBLOCK`` and checks
    ``os.fstat(fd)`` before ``os.fdopen``, so even a TOCTOU swap to a FIFO
    after ``os.stat`` returns ``ERR:NOT_REGULAR`` immediately without blocking."""
    import os
    import subprocess
    import sys

    from local_operator.evaluation.completion_verifier import _READ_IMAGE_SCRIPT

    assert "O_NONBLOCK" in _READ_IMAGE_SCRIPT
    assert "os.fdopen" in _READ_IMAGE_SCRIPT

    fifo_path = tmp_path / "sneaky.png"
    os.mkfifo(fifo_path)

    # Simulate a TOCTOU swap where os.stat() reports a regular file right
    # before os.open() hits the writer-less FIFO: without O_NONBLOCK this hangs
    # until timeout; with O_NONBLOCK it rejects with ERR:NOT_REGULAR at once.
    harness = (
        "import os, stat, types\n"
        "os.stat = lambda _p: types.SimpleNamespace(st_mode=stat.S_IFREG | 0o644, st_size=128)\n"
        + _READ_IMAGE_SCRIPT
    )
    proc = subprocess.run(
        [sys.executable, "-c", harness, str(fifo_path), "0", "45000", "20971520", "1280", "180000"],
        capture_output=True,
        text=True,
        timeout=5.0,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ERR:NOT_REGULAR"


@pytest.mark.asyncio
async def test_inspect_image_outcome_surfaces_result_error_when_exit_code_is_none() -> None:
    """Minor #5: ``inspect_image_outcome`` surfaces ``result.error`` in both
    the returned text and telemetry row when ``result.exit_code`` is ``None``
    or non-zero."""
    responses = iter(
        [
            _command_result(stdout=SANDBOX_TOKEN + "\n", stdout_bytes=18),
            _command_result(
                exit_code=None,
                error="control server refused command",
                stdout="",
                stderr="",
                stdout_bytes=0,
            ),
            _command_result(
                exit_code=1,
                error="wrapper killed",
                stdout="",
                stderr="oom",
                stdout_bytes=0,
                stderr_bytes=3,
            ),
        ]
    )

    async def fake_guest(command: str, timeout_s: float) -> Any:
        return next(responses)

    events: list[tuple[str, dict[str, Any]]] = []
    inspector = VerifierInspector(
        run_command=fake_guest,
        window=lambda: 1,
        record_event=lambda k, p: events.append((k, p)),
    )
    first = await inspector.inspect_image_outcome({"image_path": "/tmp/a.png"})
    assert first.is_error is True and first.image is None
    assert "control server refused command" in first.text
    assert "exit_code=none" in first.text

    second = await inspector.inspect_image_outcome({"image_path": "/tmp/b.png"})
    assert second.is_error is True and second.image is None
    assert "wrapper killed" in second.text and "oom" in second.text
    assert "exit_code=1" in second.text

    cmd_rows = [p for k, p in events if k == "verifier_command" and not p.get("probe")]
    assert len(cmd_rows) == 2
    assert cmd_rows[0]["exit_code"] is None
    assert "control server refused command" in cmd_rows[0]["error"]
    assert cmd_rows[1]["exit_code"] == 1
    assert "wrapper killed" in cmd_rows[1]["error"]
