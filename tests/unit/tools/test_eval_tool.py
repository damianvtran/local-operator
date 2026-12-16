"""End-to-end tests for the ``eval`` persistent-kernel tool.

Each acceptance property of the tool is exercised against the REAL worker
subprocess (spawned exactly as the tool spawns it): persistence across
calls, trailing-expression results, output budget/spill, display() routing,
clean syntax errors, honest state-loss on timeout/crash with fresh restart,
per-session kernel isolation, and the retirement contract — a kernel that was
reaped, evicted or died is replaced by a RUNNING call whose result leads with
a reset notice (never the old "Code was NOT run" refusal), while a kernel
owned by a live runtime is never reaped at all.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio

from local_operator import procstate
from local_operator.harness.types import (
    FAULT_KEY,
    AbortSignal,
    AgentToolUpdate,
    ToolContext,
    ToolResult,
)
from local_operator.scratchpad import SCRATCHPAD_ELSEWHERE_SHORT, SCRATCHPAD_PATH_ENV
from local_operator.tools import builtin
from local_operator.tools import eval as eval_tool


@pytest_asyncio.fixture(autouse=True)
async def _clean_kernel_registry():
    """Isolate the module-level kernel registry, killing any workers a test
    leaves behind — a leaked interpreter outlives the test that spawned it."""
    eval_tool._KERNELS.clear()
    eval_tool._LOST_KERNELS.clear()
    eval_tool._ACTIVE_KERNELS.clear()
    eval_tool._CLOSE_ON_RETURN.clear()
    eval_tool._SERVED_KERNEL_KEYS.clear()
    yield
    for kernel in list(eval_tool._KERNELS.values()):
        await eval_tool._close_kernel(kernel)
    eval_tool._KERNELS.clear()
    for task in list(eval_tool._CLOSING):
        task.cancel()


@pytest.fixture
def context(tmp_path) -> ToolContext:
    return ToolContext(cwd=str(tmp_path), session_id="eval-unit")


@pytest.fixture
def managed_context(tmp_path) -> ToolContext:
    """A context shaped the way a real Session builds one: a session directory
    (where the eval tool's cross-process restart marker lives) and the
    runtime-ownership declaration that stops the eval-side idle reaper — the
    pairing whose absence caused the 18.7-minute-gap incident."""
    session_dir = tmp_path / "sessions" / "managed-1"
    session_dir.mkdir(parents=True)
    return ToolContext(
        cwd=str(tmp_path),
        session_id="managed-1",
        session_dir=str(session_dir),
        kernel_managed_by_session=True,
    )


async def _call(
    context: ToolContext,
    code: str,
    *,
    timeout: float | None = None,
    signal: AbortSignal | None = None,
    on_update: Any = None,
) -> ToolResult:
    """Invoke the tool the way the loop does (fresh builder per call is fine;
    the kernel state lives in the module registry, not the tool object)."""
    tool = eval_tool.build_eval_tool()
    args: dict[str, Any] = {"code": code}
    if timeout is not None:
        args["timeout"] = timeout
    return await tool.execute("call-1", args, signal, on_update, context)  # type: ignore[operator]


def _updates_to_list() -> tuple[list[AgentToolUpdate], Any]:
    captured: list[AgentToolUpdate] = []
    return captured, (lambda update: captured.append(update))


# ---------------------------------------------------------------------------
# persistence + result contract
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_state_persists_across_calls(context) -> None:
    first = await _call(context, "x = 41")
    assert first.is_error is False
    second = await _call(context, "x + 1")
    assert second.is_error is False
    assert "result: 42" in second.text


@pytest.mark.asyncio
async def test_imports_persist(context) -> None:
    await _call(context, "import json")
    result = await _call(context, "json.dumps({'a': 1})")
    assert result.is_error is False
    assert "result: '{\"a\": 1}'" in result.text


@pytest.mark.asyncio
async def test_trailing_expression_result_and_stdout(context) -> None:
    result = await _call(context, "print('hello')\n2 ** 10")
    assert result.is_error is False
    assert "result: 1024" in result.text
    assert "hello" in result.text
    assert "--- stdout ---" in result.text


@pytest.mark.asyncio
async def test_statement_only_call_has_no_result_line(context) -> None:
    result = await _call(context, "y = 5")
    assert result.is_error is False
    assert "result:" not in result.text


@pytest.mark.asyncio
async def test_worker_runs_in_session_cwd(context, tmp_path) -> None:
    result = await _call(context, "open('probe.txt', 'w').write('hi')\n'written'")
    assert result.is_error is False
    assert (tmp_path / "probe.txt").read_text() == "hi"


@pytest.mark.asyncio
async def test_namespace_docstring_explains_persistence(context) -> None:
    result = await _call(context, "__doc__")
    assert result.is_error is False
    assert "SURVIVES" in result.text


# ---------------------------------------------------------------------------
# display routing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_display_lands_in_details_and_updates_not_model_text(context) -> None:
    captured, on_update = _updates_to_list()
    result = await _call(
        context,
        "display('for the user')\nprint('printed')\n'for the model'",
        on_update=on_update,
    )
    assert result.is_error is False
    # Model-visible text: the result and stdout, never display().
    assert "for the model" in result.text
    assert "printed" in result.text
    assert "for the user" not in result.text
    # details carries it for renderers/transcripts (never sent to providers).
    assert result.details is not None
    assert "for the user" in result.details["display"][0]
    # update stream shows the human what display() produced.
    assert captured, "display output should be streamed via on_update"
    assert "for the user" in captured[-1].content[0].text  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_display_is_per_call_not_sticky(context) -> None:
    await _call(context, "display('first call')")
    result = await _call(context, "'second call'")
    assert "first call" not in result.text
    assert result.details is None or "display" not in result.details


# ---------------------------------------------------------------------------
# errors
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_syntax_error_is_clean_error_result(context) -> None:
    result = await _call(context, "def broken(:")
    assert result.is_error is True
    assert "SyntaxError" in result.text
    # Clean: a compile failure has no frames worth showing.
    assert "Traceback" not in result.text


@pytest.mark.asyncio
async def test_runtime_error_reports_traceback_and_kernel_survives(context) -> None:
    await _call(context, "keeper = 'kept'")
    result = await _call(context, "raise ValueError('boom')")
    assert result.is_error is True
    assert "ValueError: boom" in result.text
    assert "Traceback" in result.text
    after = await _call(context, "keeper")
    assert after.is_error is False
    assert "result: 'kept'" in after.text


@pytest.mark.asyncio
async def test_invalid_arguments_and_empty_code(context) -> None:
    tool = eval_tool.build_eval_tool()
    invalid = await tool.execute("call-1", {}, None, None, context)  # type: ignore[operator]
    assert invalid.is_error is True
    assert "invalid arguments" in invalid.text
    empty = await _call(context, "   ")
    assert empty.is_error is True
    assert "non-empty" in empty.text


# ---------------------------------------------------------------------------
# timeout / abort / crash: state honestly lost, fresh kernel next call
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_timeout_reports_lost_state_and_next_call_is_fresh(context) -> None:
    await _call(context, "x = 1")
    timed_out = await _call(context, "while True:\n    pass", timeout=0.5)
    assert timed_out.is_error is True
    assert "TIMEOUT" in timed_out.text
    assert "state" in timed_out.text
    assert "fresh" in timed_out.text
    # The next call runs on a NEW kernel: it succeeds, and the old namespace
    # is genuinely gone.
    recovered = await _call(context, "1 + 1")
    assert recovered.is_error is False
    assert "result: 2" in recovered.text
    gone = await _call(context, "x")
    assert gone.is_error is True
    assert "NameError" in gone.text


@pytest.mark.asyncio
async def test_fast_call_returns_immediately_despite_a_long_timeout(context) -> None:
    """``timeout`` is a MAX, not a fixed wall clock the call is held against.

    Regression for the ALL_COMPLETED default in ``asyncio.wait``: with a live
    (never-aborted) signal attached, the tool waited on the abort task too, so
    a call that had already answered was still held for the entire timeout.
    Raising ``timeout`` must never make a fast call slower, so this asserts on
    elapsed time an order of magnitude under the timeout it allows.
    """
    signal = AbortSignal()
    await _call(context, "warm = 1", signal=signal)  # pay the spawn cost first
    loop = asyncio.get_running_loop()
    started = loop.time()
    result = await _call(context, "1 + 1", timeout=30, signal=signal)
    elapsed = loop.time() - started
    assert result.is_error is False
    assert "result: 2" in result.text
    assert elapsed < 5.0, f"fast call held for {elapsed:.1f}s of its 30s timeout"


@pytest.mark.asyncio
async def test_failing_code_returns_immediately_despite_a_long_timeout(context) -> None:
    """The reported symptom: code that raises returns its traceback at once.

    A ``NameError`` is raised in microseconds, but the hang was in the parent's
    wait rather than in the worker, so an erroring call burned the full timeout
    before showing a traceback that had been ready the whole time.
    """
    signal = AbortSignal()
    await _call(context, "warm = 1", signal=signal)
    loop = asyncio.get_running_loop()
    started = loop.time()
    result = await _call(context, "undefined_name_here()", timeout=30, signal=signal)
    elapsed = loop.time() - started
    assert result.is_error is True
    assert "NameError" in result.text
    assert elapsed < 5.0, f"failing call held for {elapsed:.1f}s of its 30s timeout"


@pytest.mark.asyncio
async def test_timeout_still_fires_with_a_live_signal_attached(context) -> None:
    """The fix must not cost the timeout itself: genuinely slow code is killed.

    Pairs with the two tests above — together they pin ``timeout`` as an upper
    bound that is enforced but never waited out.
    """
    signal = AbortSignal()
    loop = asyncio.get_running_loop()
    started = loop.time()
    result = await _call(context, "while True:\n    pass", timeout=0.5, signal=signal)
    elapsed = loop.time() - started
    assert result.is_error is True
    assert "TIMEOUT" in result.text
    assert elapsed < 10.0, f"timeout kill took {elapsed:.1f}s"


@pytest.mark.asyncio
async def test_abort_mid_run_still_interrupts_with_a_long_timeout(context) -> None:
    """Abort must still win the race it shares with the exchange.

    ``FIRST_COMPLETED`` is what makes whichever of the two finishes first the
    outcome; this asserts the abort branch is still reachable and prompt, so
    the fix cannot be mistaken for "just drop the abort waiter".
    """
    signal = AbortSignal()
    await _call(context, "warm = 1", signal=signal)
    loop = asyncio.get_running_loop()

    async def abort_soon() -> None:
        await asyncio.sleep(0.2)
        signal.abort("user steering")

    started = loop.time()
    aborter = asyncio.create_task(abort_soon())
    result = await _call(context, "import time\ntime.sleep(60)", timeout=120, signal=signal)
    elapsed = loop.time() - started
    await aborter
    assert result.is_error is True
    assert "aborted" in result.text
    assert elapsed < 10.0, f"abort took {elapsed:.1f}s to interrupt"
    # The kernel-killed receipt is MARKED: the frontends settle it as the dim
    # interruption rather than a red failure, and the ledger files it under
    # `aborted` instead of counting the user's own stop as an execution fault.
    assert (result.details or {}).get(FAULT_KEY) == "aborted"


@pytest.mark.asyncio
async def test_worker_crash_reports_stderr_tail_and_restarts(context) -> None:
    await _call(context, "x = 1")
    crashed = await _call(context, "import os\nos._exit(3)")
    assert crashed.is_error is True
    assert "crashed" in crashed.text
    after = await _call(context, "2 * 21")
    assert after.is_error is False
    assert "result: 42" in after.text
    # The pre-crash namespace died with the process.
    gone = await _call(context, "x")
    assert gone.is_error is True
    assert "NameError" in gone.text


@pytest.mark.asyncio
async def test_preaborted_signal_never_spawns(context) -> None:
    signal = AbortSignal()
    signal.abort("user steering")
    result = await _call(context, "1", signal=signal)
    assert result.is_error is True
    assert "aborted" in result.text
    assert eval_tool._KERNELS == {}
    # Same class as the mid-run kill above — one spelling for both eval abort
    # arms, pinned here so the receipt cannot silently lose its marker while
    # the text stays right.
    assert (result.details or {}).get(FAULT_KEY) == "aborted"


# ---------------------------------------------------------------------------
# session isolation + lifecycle caps
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_two_sessions_get_independent_kernels(tmp_path) -> None:
    session_a = ToolContext(cwd=str(tmp_path), session_id="session-a")
    session_b = ToolContext(cwd=str(tmp_path), session_id="session-b")
    await _call(session_a, "shared = 'A'")
    # B has its own kernel: A's variable is not there.
    missing = await _call(session_b, "shared")
    assert missing.is_error is True
    assert "NameError" in missing.text
    await _call(session_b, "shared = 'B'")
    kept_a = await _call(session_a, "shared")
    assert kept_a.is_error is False
    assert "result: 'A'" in kept_a.text
    assert len(eval_tool._KERNELS) == 2


@pytest.mark.asyncio
async def test_kernel_lru_cap_evicts_oldest_session(tmp_path) -> None:
    contexts = [ToolContext(cwd=str(tmp_path), session_id=f"cap-{i}") for i in range(5)]
    for index, ctx in enumerate(contexts):
        await _call(ctx, f"n = {index}")
    assert len(eval_tool._KERNELS) == eval_tool.MAX_KERNELS
    assert "cap-0" not in eval_tool._KERNELS
    assert "cap-4" in eval_tool._KERNELS
    # The evicted session's next call RUNS on a fresh kernel — refusing it
    # stranded the caller mid-task — with the eviction named on the first line
    # and the machine-readable half on the details.
    sentinel = tmp_path / "ran-fresh"
    recovered = await _call(contexts[0], f"open({str(sentinel)!r}, 'w').write('ok')")
    assert not recovered.is_error
    assert recovered.text.startswith(
        "Session state was reset (kernel evicted to make room for other active sessions)"
        " — this call ran on a FRESH kernel."
    )
    assert (recovered.details or {}).get("kernel_reset") is True
    assert (recovered.details or {}).get("reset_reason") == (
        "kernel evicted to make room for other active sessions"
    )
    assert (recovered.details or {}).get("code_executed") is True
    # The reset cell really ran: the side effect the old refusal suppressed is
    # the proof, and the rebuilt namespace answers on the next call.
    assert sentinel.read_text() == "ok"
    rebuilt = await _call(contexts[0], "n = 123; n")
    assert not rebuilt.is_error
    assert "result: 123" in rebuilt.text


@pytest.mark.asyncio
async def test_idle_kernel_budget_accounts_for_live_work(context, monkeypatch) -> None:
    await _call(context, "n = 1")
    kernel = eval_tool._KERNELS[context.session_id]
    monkeypatch.setattr(eval_tool, "_ACTIVE_KERNELS", {"busy-1", "busy-2", "busy-3"})
    other = await eval_tool._spawn(str(context.cwd))
    eval_tool._remember("other", other)
    assert len(eval_tool._KERNELS) == 1
    assert context.session_id not in eval_tool._KERNELS
    assert "evicted" in eval_tool._LOST_KERNELS[context.session_id]
    await eval_tool._close_kernel(kernel)


@pytest.mark.asyncio
async def test_eval_tool_bridge_uses_this_calls_dispatch(context) -> None:
    seen = []

    async def dispatch(name, arguments):
        seen.append((name, arguments))
        return {"is_error": False, "text": "answer"}

    context.dispatch_tool = dispatch
    result = await _call(context, "tool('read', path='a')['text']")
    assert not result.is_error, result.text
    assert "answer" in result.text
    assert seen == [("read", {"path": "a"})]
    # The same persistent kernel must not retain the prior turn's callback.
    context.dispatch_tool = None
    unavailable = await _call(context, "tool('read', path='a')")
    assert unavailable.is_error
    assert len(seen) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_name", ["project", "agent", "secret"])
async def test_eval_tool_bridge_preserves_named_payload(context, tool_name) -> None:
    """The routing name must not consume a tool's legitimate name field.

    A real worker catches argument-binding failures that a direct dispatch
    mock would bypass. No project, agent or secret store is accessed here.
    """
    seen = []

    async def dispatch(name, arguments):
        seen.append((name, arguments))
        return {"is_error": False, "text": "named payload reached dispatch"}

    context.dispatch_tool = dispatch
    result = await _call(context, f"tool({tool_name!r}, op='show', name='synthetic-name')['text']")
    assert not result.is_error, result.text
    assert "named payload reached dispatch" in result.text
    assert seen == [(tool_name, {"op": "show", "name": "synthetic-name"})]


@pytest.mark.asyncio
async def test_a_failed_bridged_tool_call_reaches_the_result_text(context) -> None:
    """The incident's invisible-failure shape: the cell ignores the dict.

    ``tool()`` keeps returning the is_error dict — probes must still work —
    and the eval result now states the failure itself: count, tool name and
    the result's own error text, so an agent cannot miss it without reading a
    dict it already ignored once.
    """

    async def dispatch(name, arguments):
        return {
            "is_error": True,
            "content": [
                {
                    "type": "text",
                    "text": (
                        "invalid arguments: `timeout_ms` is not a sessions parameter. "
                        "`resume` takes: session|target|pid, prompt, background, "
                        "paused, failed, all, dry_run, limit."
                    ),
                }
            ],
        }

    context.dispatch_tool = dispatch
    result = await _call(context, "r = tool('sessions', op='resume', timeout_ms=1)")

    # The CELL succeeded; the tool call inside it did not — and both facts are
    # visible without the caller inspecting r.
    assert not result.is_error
    assert "1 tool() call in this cell returned is_error" in result.text
    assert "sessions: invalid arguments: `timeout_ms` is not a sessions parameter." in result.text
    assert "do not read the cell's output as success" in result.text
    assert (result.details or {}).get("tool_failures") == 1


@pytest.mark.asyncio
async def test_an_expected_failure_probe_keeps_working_beside_the_note(context) -> None:
    """Probing is not broken: the dict is returned unchanged and the note is a
    second copy, not a substitute — a cell that handles the failure still can."""

    async def dispatch(name, arguments):
        return {
            "is_error": True,
            "content": [{"type": "text", "text": "missing path"}],
        }

    context.dispatch_tool = dispatch
    result = await _call(context, "r = tool('read', path='no')\nprint('handled:', r['is_error'])")

    assert not result.is_error
    assert "handled: True" in result.text
    assert "1 tool() call in this cell returned is_error" in result.text
    assert "missing path" in result.text


def _step_dispatch(seen: list[tuple[str, dict[str, Any]]], results: dict[str, dict[str, Any]]):
    """A dispatcher that answers each call from ``results`` keyed by its action."""

    async def dispatch(name, arguments):
        seen.append((name, arguments))
        action = str(arguments.get("action") or arguments.get("op") or "")
        answer = results.get(action, {})
        return {
            "is_error": bool(answer.get("is_error")),
            "content": [{"type": "text", "text": answer.get("text", f"did {action}")}],
            "details": answer.get("details", {}),
        }

    return dispatch


@pytest.mark.asyncio
async def test_tool_steps_runs_each_step_as_its_own_call_in_order(context) -> None:
    """``tool.steps`` is a loop over ``tool()``: same dispatcher, same arguments.

    Each step reaches dispatch with exactly its own dict -- its ``i`` included,
    because the loop lifts the intent off a nested call's arguments the way it
    does for a native one -- and nothing is added to or merged across steps.
    """
    seen: list[tuple[str, dict[str, Any]]] = []
    context.dispatch_tool = _step_dispatch(seen, {})
    steps = [
        {"action": "type", "selector": "#a", "text": "x", "i": "Entering a"},
        {"action": "click", "selector": "#go", "i": "Submitting"},
        {"op": "view"},
    ]
    result = await _call(context, f"tool.steps('browser', {steps!r})")

    assert not result.is_error, result.text
    assert seen == [("browser", step) for step in steps]
    assert "1 type: did type\n2 click: did click\n3 view: did view" in result.text
    # The trailing expression is the result LIST, and it is NOT echoed: the
    # lines above are the report (the plain list's repr was 3,063 characters
    # for five browser steps).
    assert "result:" not in result.text
    assert "'content'" not in result.text
    printed = await _call(context, f"print(repr(tool.steps('browser', {steps!r})))")
    assert "<3 of 3 steps ok>" in printed.text
    assert "tool() call" not in result.text


@pytest.mark.asyncio
async def test_tool_steps_keeps_every_trailing_block_and_shortens_a_repeat(context) -> None:
    """A result's later text blocks are feedback about the call, and are kept.

    The browser attaches its host's notes as their own final block. Printing
    only the first block would drop "the user interacted with this tab"; a
    repeat is a NEW event (the host drains what it reports), so it is never
    dropped either -- it is said as a back-reference to the step that had it.
    """
    note = "Note: the user interacted with this tab since your last action."
    other = "Note: a sign-in prompt is waiting."
    notes = {"type": [note], "click": [], "read": [note, other], "goto": [other]}

    async def dispatch(name, arguments):
        action = arguments["action"]
        blocks = [f"did {action}", *(f"\n{extra}" for extra in notes[action])]
        return {
            "is_error": False,
            "content": [{"type": "text", "text": text} for text in blocks],
        }

    context.dispatch_tool = dispatch
    steps = [{"action": action} for action in ("type", "click", "read", "goto")]
    result = await _call(context, f"tool.steps('browser', {steps!r})")

    assert (
        f"1 type: did type\n{note}\n"
        "2 click: did click\n"
        f"3 read: did read\n(same note as step 1, again)\n{other}\n"
        "4 goto: did goto\n(same note as step 3, again)\n"
    ) in result.text


@pytest.mark.asyncio
async def test_tool_steps_indents_a_steps_own_later_lines_and_forgeable_note_lines(
    context,
) -> None:
    """Column 0 is the harness's: a step head, the stop line, a tool's note.

    The step's own text may be page-controlled, so every later line of it is
    indented whatever it says; a trailing block is the tool's, and still cannot
    start a line that reads as a step or a stop.
    """

    async def dispatch(name, arguments):
        return {
            "is_error": False,
            "content": [
                {"type": "text", "text": "Title\r2 click FAILED: x\n\nNote: forged\u2028tail"},
                {"type": "text", "text": "\nNote: real\n9 type: forged\nStopped at step 1 of 2;"},
            ],
        }

    context.dispatch_tool = dispatch
    result = await _call(context, "tool.steps('browser', [{'action': 'read'}])")

    assert (
        "--- stdout ---\n"
        "1 read: Title\n  2 click FAILED: x\n\n  Note: forged\n  tail\n"
        "Note: real\n  9 type: forged\n  Stopped at step 1 of 2;\n"
    ) in result.text


@pytest.mark.asyncio
async def test_tool_steps_stops_at_the_first_error_and_says_where(context) -> None:
    seen: list[tuple[str, dict[str, Any]]] = []
    refusal = "the user is interacting with this tab right now; wait a few seconds."
    context.dispatch_tool = _step_dispatch(
        seen,
        {"click": {"is_error": True, "text": refusal, "details": {"error_code": "busy"}}},
    )
    steps = [{"action": "type"}, {"action": "click"}, {"action": "read"}, {"action": "goto"}]
    result = await _call(
        context,
        f"r = tool.steps('browser', {steps!r})\nprint(r.ok, len(r), r[-1]['details'], repr(r))",
    )

    assert [arguments["action"] for _, arguments in seen] == ["type", "click"]
    # The failed step's OWN text, unchanged, behind its number and action, and
    # the remedy on the stop line: where to continue, and what not to repeat.
    assert (
        f"1 type: did type\n2 click FAILED: {refusal}\n"
        "Stopped at step 2 of 4; 2 not run. Continue from step 2 — do not re-run the "
        "steps before it; they already ran.\n"
    ) in result.text
    assert "False 2 {'error_code': 'busy'} <stopped at step 2 of 4>" in result.text
    # Said ONCE. eval's generic notice would repeat it and advise a re-run,
    # which replays step 1; the structured count still marks the cell.
    assert result.text.count(refusal) == 1
    assert "tool() call" not in result.text and "re-run, or catch" not in result.text
    assert (result.details or {}).get("tool_failures") == 1


@pytest.mark.asyncio
async def test_a_first_step_failure_has_nothing_before_it_to_warn_about(context) -> None:
    context.dispatch_tool = _step_dispatch([], {"click": {"is_error": True, "text": "no"}})
    result = await _call(
        context, "tool.steps('browser', [{'action': 'click'}, {'action': 'read'}])"
    )

    assert "1 click FAILED: no\nStopped at step 1 of 2; 1 not run. Continue from step 1.\n" in (
        result.text
    )


@pytest.mark.asyncio
async def test_a_bare_tool_error_beside_a_sequence_still_gets_the_notice(context) -> None:
    """Only what the sequence PRINTED is left out; any other failure is not."""
    context.dispatch_tool = _step_dispatch([], {"click": {"is_error": True, "text": "busy tab"}})
    result = await _call(
        context,
        "tool.steps('browser', [{'action': 'click'}])\n" "r = tool('browser', action='click')",
    )

    assert "1 tool() call in this cell returned is_error" in result.text
    assert result.text.count("busy tab") == 2, "once in the notice, once on the step's line"
    assert (result.details or {}).get("tool_failures") == 2


@pytest.mark.asyncio
async def test_a_sequence_whose_lines_the_cell_swallowed_still_gets_the_notice(context) -> None:
    """Printed means printed where the agent reads it.

    A cell that redirects stdout away has the failure in a buffer of its own,
    so the agent must hear of it the ordinary way.
    """
    context.dispatch_tool = _step_dispatch([], {"click": {"is_error": True, "text": "busy tab"}})
    result = await _call(
        context,
        "import contextlib, io\n"
        "with contextlib.redirect_stdout(io.StringIO()):\n"
        "    r = tool.steps('browser', [{'action': 'click'}])",
    )

    assert "1 tool() call in this cell returned is_error" in result.text
    assert "    - browser: busy tab" in result.text


@pytest.mark.asyncio
async def test_a_stopped_sequence_is_named_up_front_when_the_output_is_cut(context) -> None:
    """A stop line inside an elided gap is a failure nobody reads.

    So once the body is too long to show whole, the failed call is named ahead
    of it after all -- with the sequence's remedy, not "re-run".
    """
    context.dispatch_tool = _step_dispatch([], {"click": {"is_error": True, "text": "busy tab"}})
    result = await _call(
        context,
        "tool.steps('browser', [{'action': 'click'}])\n"
        "print('\\n'.join(f'line {n}' for n in range(4000)))",
    )

    head = result.text.split("--- stdout ---")[0]
    assert "A tool.steps sequence in this cell stopped at a failed call" in head
    assert "    - browser: busy tab" in head
    assert "do not re-run the steps before it" in head
    assert "re-run, or catch" not in result.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("bad", "error"),
    [
        ("{'action': 'type', 'text': {1, 2}}", "TypeError: tool.steps: step 3 cannot be sent"),
        (
            "{'action': 'type', 'text': 'x' * 1_100_000}",
            "ValueError: tool.steps: step 3 cannot be sent (tool call exceeds the 1 MB",
        ),
    ],
    ids=["not-json", "over-the-frame-limit"],
)
async def test_tool_steps_refuses_an_unsendable_step_before_running_anything(
    context, bad: str, error: str
) -> None:
    """The promise is "every step is checked first", and a step that cannot be
    put on the bridge at all used to break it: two actions ran, then a raise."""
    seen: list[tuple[str, dict[str, Any]]] = []
    context.dispatch_tool = _step_dispatch(seen, {})
    result = await _call(
        context, f"tool.steps('browser', [{{'action': 'type'}}, {{'action': 'click'}}, {bad}])"
    )

    assert result.is_error
    assert error in result.text and "nothing ran" in result.text
    assert seen == []


@pytest.mark.asyncio
async def test_a_step_that_raises_still_leaves_the_stop_line(context) -> None:
    """What cannot be checked in advance: the bridge failing under a step.

    The exception still leaves the cell, and the count of unrun steps leaves
    with the lines already printed rather than being lost behind it. The fault
    is injected where it would occur -- the worker's own bridge call, reached
    through the helper's globals -- because a dispatcher that raises in the
    parent comes back as an ordinary error result, which is the other path.
    """
    seen: list[tuple[str, dict[str, Any]]] = []
    context.dispatch_tool = _step_dispatch(seen, {})
    steps = [{"action": "type"}, {"action": "click"}, {"action": "read"}]
    result = await _call(
        context,
        "worker = tool.steps.__globals__\n"
        "real = worker['_bridge_tool_call']\n"
        "def flaky(name, arguments):\n"
        "    if arguments['action'] == 'click':\n"
        "        raise RuntimeError('Harness tool bridge closed before returning a result.')\n"
        "    return real(name, arguments)\n"
        "worker['_bridge_tool_call'] = flaky\n"
        "try:\n"
        f"    tool.steps('browser', {steps!r})\n"
        "finally:\n"
        "    worker['_bridge_tool_call'] = real",
    )

    assert result.is_error
    assert "RuntimeError: Harness tool bridge closed before returning a result." in result.text
    assert [arguments["action"] for _, arguments in seen] == ["type"]
    assert (
        "1 type: did type\n2 click RAISED: RuntimeError\n"
        "Stopped at step 2 of 3; 1 not run. Step 2 raised, so check whether it ran "
        "before continuing.\n"
    ) in result.text


@pytest.mark.asyncio
async def test_tool_steps_stops_on_an_action_the_tool_reports_as_not_run(context) -> None:
    """A SUCCESSFUL result can still mean "your action did not happen".

    The browser's reopen floor answers a click on a vanished handoff tab with a
    non-error "reopened; your click was NOT run" (``details.not_run``) so that
    nothing acts on a page nobody has looked at. The next step would be exactly
    that action, so the sequence ends there.
    """
    seen: list[tuple[str, dict[str, Any]]] = []
    context.dispatch_tool = _step_dispatch(
        seen, {"click": {"text": "Reopened handoff.", "details": {"not_run": "click"}}}
    )
    result = await _call(
        context, "r = tool.steps('browser', [{'action': 'click'}, {'action': 'type'}])\nprint(r.ok)"
    )

    assert [arguments["action"] for _, arguments in seen] == ["click"]
    assert "1 click STOPPED: Reopened handoff.\nStopped at step 1 of 2; 1 not run." in result.text
    assert "\nFalse\n" in result.text
    assert "tool() call" not in result.text, "nothing errored, so there is no failure note"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("steps", "message"),
    [
        ("[]", "tool.steps takes a non-empty list of argument dicts, one per step"),
        ("{'action': 'click'}", "tool.steps takes a non-empty list of argument dicts"),
        (
            "[{'action': 'type'}, 'click', {'action': 'read'}]",
            "tool.steps: step 2 must be a dict of that call's arguments, not str",
        ),
        ("[{'action': 'type'}, {1: 'x'}]", "tool.steps: step 2 must be a dict"),
    ],
    ids=["empty", "not-a-list", "string-step", "non-string-key"],
)
async def test_tool_steps_refuses_a_malformed_list_before_running_anything(
    context, steps: str, message: str
) -> None:
    """Shape is checked for EVERY step first: a bad third step must not leave
    two actions done and the rest abandoned."""
    seen: list[tuple[str, dict[str, Any]]] = []
    context.dispatch_tool = _step_dispatch(seen, {})
    result = await _call(context, f"tool.steps('browser', {steps})")

    assert result.is_error
    assert message in result.text
    assert seen == []


@pytest.mark.asyncio
async def test_tool_steps_is_unavailable_where_tool_is(context) -> None:
    """No second way in: with no dispatcher (a background kernel, a context
    without the bridge) a sequence is refused exactly as a single ``tool()``."""
    context.dispatch_tool = None
    result = await _call(context, "tool.steps('browser', [{'action': 'click'}])")

    assert result.is_error
    assert "tool() is unavailable in this eval context" in result.text
    # This cell IS in the foreground; telling it to move there sent it in a
    # circle. The background kernel's sentence is its own (see the e2e probe).
    assert "foreground" not in result.text
    assert "Make the tool call directly, outside eval." in result.text


@pytest.mark.asyncio
async def test_a_clean_cell_carries_no_failure_note(context) -> None:
    """Zero failures: the result is exactly what the cell printed — the note
    exists only when there is something to say."""

    result = await _call(context, "print('all good')")

    assert not result.is_error
    assert "tool() call" not in result.text
    assert "all good" in result.text


@pytest.mark.asyncio
async def test_session_dispose_retires_idle_kernel(context) -> None:
    await _call(context, "n = 1")
    kernel = eval_tool._KERNELS[context.session_id]
    await eval_tool.close_session_kernel(context.session_id)
    assert context.session_id not in eval_tool._KERNELS
    assert kernel.process.returncode is not None


@pytest.mark.asyncio
async def test_dispose_during_exchange_cannot_repopulate_idle_pool(context, monkeypatch) -> None:
    import asyncio

    entered, release = asyncio.Event(), asyncio.Event()
    original = eval_tool._exchange

    async def exchange(*args, **kwargs):
        entered.set()
        await release.wait()
        return await original(*args, **kwargs)

    monkeypatch.setattr(eval_tool, "_exchange", exchange)
    work = asyncio.create_task(_call(context, "n = 1"))
    await entered.wait()
    await eval_tool.close_session_kernel(context.session_id)
    release.set()
    assert not (await work).is_error
    assert context.session_id not in eval_tool._KERNELS
    assert context.session_id not in eval_tool._CLOSE_ON_RETURN


@pytest.mark.asyncio
async def test_dead_idle_kernel_reports_reset_and_runs(context, tmp_path) -> None:
    await _call(context, "state = 123")
    kernel = eval_tool._KERNELS[context.session_id]
    kernel.process.kill()
    await kernel.process.wait()
    sentinel = tmp_path / "ran-on-fresh"
    result = await _call(context, f"open({str(sentinel)!r}, 'w').write('ok')")
    # The call RUNS on a fresh kernel, and the death of the old one is named in
    # the same result the model reads, before any decision that depends on it.
    assert not result.is_error
    assert result.text.startswith(
        "Session state was reset (idle Python kernel exited) — this call ran on a FRESH kernel."
    )
    assert (result.details or {}).get("kernel_reset") is True
    assert (result.details or {}).get("code_executed") is True
    assert sentinel.read_text() == "ok"
    recovered = await _call(context, "'state' in globals()")
    assert not recovered.is_error
    assert "False" in recovered.text


@pytest.mark.asyncio
async def test_idle_kernel_is_reaped_on_access(context) -> None:
    """The no-session fallback keeps its timer: a kernel with no owning
    runtime has no lifetime to anchor to, so 5 minutes is still the policy —
    but the reaped session's next call RUNS, with the reset named."""
    await _call(context, "stale_var = 1")
    key = next(iter(eval_tool._KERNELS))
    stale_pid = eval_tool._KERNELS[key].process.pid
    # Simulate the 5-minute idle window without waiting for it.
    eval_tool._KERNELS[key].last_used -= eval_tool.KERNEL_IDLE_SECONDS + 1
    result = await _call(context, "probe = 2")
    assert result.is_error is False
    assert result.text.startswith(
        "Session state was reset (idle kernel expired) — this call ran on a FRESH kernel."
    )
    assert (result.details or {}).get("kernel_reset") is True
    assert (result.details or {}).get("code_executed") is True
    fresh = eval_tool._KERNELS[key]
    assert fresh.process.pid != stale_pid
    # The reaped kernel's state is gone too — a NEW process answered.
    gone = await _call(context, "'stale_var' in globals()")
    assert "False" in gone.text


# ---------------------------------------------------------------------------
# runtime-aware lifecycle: managed kernels, restart marker, notice ordering
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_managed_kernel_survives_a_beyond_window_gap(managed_context) -> None:
    """The incident: an ACTIVE session with a long gap between cells (measured
    at 18.7 minutes mid-turn) must keep its namespace. The runtime owns the
    kernel, so the eval-side 5-minute clock must not strike — same pid, state
    intact, and NO reset notice on the returning call."""
    first = await _call(managed_context, "x = 41")
    assert not first.is_error
    kernel = eval_tool._KERNELS[managed_context.session_id]
    pid = kernel.process.pid
    assert kernel.managed is True
    # Compress the window: simulate a gap far past KERNEL_IDLE_SECONDS while
    # the runtime stays alive.
    kernel.last_used -= eval_tool.KERNEL_IDLE_SECONDS * 100
    second = await _call(managed_context, "x + 1")
    assert not second.is_error
    assert "result: 42" in second.text
    assert "Session state was reset" not in second.text
    assert (second.details or {}).get("kernel_reset") is None
    assert eval_tool._KERNELS[managed_context.session_id].process.pid == pid


@pytest.mark.asyncio
async def test_restart_notice_comes_from_the_marker_file(managed_context) -> None:
    """A restarted runtime has an empty in-memory ledger, so the restart is
    announced from the session directory's marker file instead. Simulated by
    writing the marker a previous runtime would have left behind, starting
    from the empty registry + served-set the autouse fixture guarantees."""
    marker = Path(managed_context.session_dir) / "eval-kernel.json"
    marker.write_text('{"generation": "deadbeef", "written_at_ms": 1}')
    result = await _call(managed_context, "1 + 1")
    assert not result.is_error
    assert result.text.startswith(
        "Session state was reset (the session runtime restarted) — this call ran on a FRESH kernel."
    )
    assert (result.details or {}).get("kernel_reset") is True
    assert (result.details or {}).get("reset_reason") == "the session runtime restarted"
    assert (result.details or {}).get("code_executed") is True
    assert "result: 2" in result.text
    # The new generation rewrites the marker, so a LATER restart is still seen.
    payload = json.loads(marker.read_text())
    assert payload["generation"] == eval_tool._KERNELS[managed_context.session_id].generation
    # And the notice fires ONCE per restart: the next call is a plain call.
    second = await _call(managed_context, "2 + 2")
    assert "Session state was reset" not in second.text


@pytest.mark.asyncio
async def test_busy_refusal_does_not_consume_the_reset_receipt(context) -> None:
    """A call that never ran must leave the notice for the call that does: the
    receipt is consumed only once this call is past every refusal path."""
    eval_tool._record_reset(context.session_id, "idle kernel expired")
    eval_tool._ACTIVE_KERNELS.add(context.session_id)
    busy = await _call(context, "1")
    assert busy.is_error
    assert "busy" in busy.text
    assert eval_tool._LOST_KERNELS.get(context.session_id) == "idle kernel expired"
    eval_tool._ACTIVE_KERNELS.discard(context.session_id)
    ran = await _call(context, "21 * 2")
    assert not ran.is_error
    assert ran.text.startswith(
        "Session state was reset (idle kernel expired) — this call ran on a FRESH kernel."
    )
    assert "result: 42" in ran.text


@pytest.mark.asyncio
async def test_spawn_failure_re_records_the_receipt(context, monkeypatch) -> None:
    """The receipt is consumed only by a call that RUNS: if the fresh kernel
    cannot even start, the notice must be re-recorded for the next attempt."""
    reason = "kernel evicted to make room for other active sessions"
    eval_tool._record_reset(context.session_id, reason)

    async def dead_spawn(*args, **kwargs):
        raise OSError("no kernel for you")

    monkeypatch.setattr(eval_tool, "_spawn", dead_spawn)
    failed = await _call(context, "1")
    assert failed.is_error
    assert "failed to start Python kernel" in failed.text
    assert eval_tool._LOST_KERNELS.get(context.session_id) == reason
    monkeypatch.undo()
    ran = await _call(context, "1")
    assert not ran.is_error
    assert ran.text.startswith(f"Session state was reset ({reason})")


@pytest.mark.asyncio
async def test_reset_notice_survives_spill_truncation(managed_context) -> None:
    """>8 KiB results are spill-truncated head-biased; the notice leads the body,
    so the model reads the reset before the truncated tail it cannot see."""
    marker = Path(managed_context.session_dir) / "eval-kernel.json"
    marker.write_text('{"generation": "deadbeef", "written_at_ms": 1}')
    result = await _call(managed_context, "print('x' * 20_000)\n'answer'")
    assert not result.is_error
    assert result.text.startswith(
        "Session state was reset (the session runtime restarted) — this call ran on a FRESH kernel."
    )
    assert "truncated" in result.text or "SAVED at spill://" in result.text
    assert len(result.text) <= builtin.TOOL_OUTPUT_LIMIT_CHARS + 700


@pytest.mark.asyncio
async def test_corrupt_or_absent_marker_is_tolerated(managed_context) -> None:
    """The marker can decorate a result, never break one: garbage reads as "no
    marker", the call runs, and the success tail replaces the garbage with a
    valid marker for the next restart."""
    marker = Path(managed_context.session_dir) / "eval-kernel.json"
    marker.write_bytes(b"\x00not json{{")
    result = await _call(managed_context, "'ran'")
    assert not result.is_error
    assert "Session state was reset" not in result.text
    assert "result: 'ran'" in result.text
    payload = json.loads(marker.read_text())
    assert payload["generation"] == eval_tool._KERNELS[managed_context.session_id].generation
    # Absent marker (a session that never ran code): same silence, fresh key.
    fresh_dir = Path(managed_context.session_dir).parent / "managed-2"
    fresh_dir.mkdir()
    fresh = ToolContext(
        cwd=str(managed_context.cwd),
        session_id="managed-2",
        session_dir=str(fresh_dir),
        kernel_managed_by_session=True,
    )
    absent = await _call(fresh, "'ran'")
    assert not absent.is_error
    assert "Session state was reset" not in absent.text


@pytest.mark.asyncio
async def test_marker_written_after_first_exchange_once_per_generation(managed_context) -> None:
    marker = Path(managed_context.session_dir) / "eval-kernel.json"
    assert not marker.exists()
    await _call(managed_context, "1")
    payload = json.loads(marker.read_text())
    kernel = eval_tool._KERNELS[managed_context.session_id]
    assert payload["generation"] == kernel.generation
    assert isinstance(payload["written_at_ms"], int)
    # One write per generation: a second exchange leaves the file untouched.
    mtime = marker.stat().st_mtime_ns
    await _call(managed_context, "2")
    assert marker.stat().st_mtime_ns == mtime


@pytest.mark.asyncio
async def test_mid_run_loss_reports_on_killing_call_and_next_call_is_silently_fresh(
    managed_context,
) -> None:
    """Preserved contract: a call that had to KILL state mid-run reports it on
    the killing call, and the next call starts fresh WITHOUT a reset notice —
    the marker must not re-announce a loss this process already reported.

    The successful exchange FIRST is load-bearing (review round 1, R1-2): it is
    what writes the restart marker, and with no marker on disk the two calls
    below cannot tell the guard from its absence — a neutralised
    ``_SERVED_KERNEL_KEYS`` reads no file either way, so the old body passed
    against a guard that was deleted. With the marker written, a neutralised
    guard reads it back and paints the spurious notice this test refuses.
    """
    warm = await _call(managed_context, "x = 1")
    assert not warm.is_error
    assert (Path(managed_context.session_dir) / eval_tool.KERNEL_MARKER_NAME).is_file()
    killed = await _call(managed_context, "import time\ntime.sleep(10)", timeout=1.0)
    assert killed.is_error
    assert "TIMEOUT" in killed.text
    again = await _call(managed_context, "3 * 3")
    assert not again.is_error
    assert "Session state was reset" not in again.text
    assert "result: 9" in again.text


# ---------------------------------------------------------------------------
# output budget
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stdout_budget_capped_with_recovery_route(context) -> None:
    result = await _call(context, "print('x' * 20_000)\n'the answer'")
    assert result.is_error is False
    # Model-visible text stays inside the 8 KiB budget (plus the bounded
    # footer a spill/truncation adds)…
    assert len(result.text) <= builtin.TOOL_OUTPUT_LIMIT_CHARS + 700
    # …truncation is ANNOUNCED, not silent…
    assert "truncated" in result.text or "SAVED at spill://" in result.text
    # …and the head (result line) survives the clip.
    assert "result: 'the answer'" in result.text


@pytest.mark.asyncio
async def test_render_does_not_block_the_event_loop(context, monkeypatch) -> None:
    """A spilled result must build off the loop Textual renders on.

    Regression for the operator's "TUI freezes on eval" report. Building an
    oversized result runs ``spill_truncate``, whose store-eviction sweep is
    O(entries) synchronous disk I/O; run inline on the event loop it froze the
    render loop. The fix offloads that tail with ``asyncio.to_thread``.

    The proof is DETERMINISTIC, not a wall-clock threshold that depends on how
    slow the host's disk is (an earlier version of this test used a 50 ms bound
    that the inline path slipped under on fast hardware, so it did not actually
    guard the fix). We replace ``spill_truncate`` with a wrapper that blocks for
    a FIXED ``block_s`` before doing the real work, then measure the longest gap
    between 5 ms heartbeat callbacks scheduled on the same loop while the eval
    runs. If the blocking call executes ON the loop, every heartbeat during that
    fixed window is delayed and ``max_gap`` is forced to at least ``block_s``; if
    it executes in a worker thread, the loop keeps ticking and ``max_gap`` stays
    near the heartbeat interval. Asserting ``max_gap`` well below ``block_s``
    therefore fails on the inline path and passes on the offloaded path,
    independent of disk speed. (Verified: reverting ``_render`` to call
    ``_build_render_result`` inline makes this test fail; the fix makes it pass.)
    """
    import time as _time

    from local_operator.tools import builtin as _builtin

    block_s = 0.3  # fixed, far above any scheduling jitter — the whole point
    real_spill_truncate = _builtin.spill_truncate

    def _blocking_spill_truncate(*args, **kwargs):
        # A synchronous stand-in for the O(entries) eviction sweep: a fixed
        # sleep the loop can only tolerate if this runs off the loop thread.
        _time.sleep(block_s)
        return real_spill_truncate(*args, **kwargs)

    # Patch the name the render path actually calls (eval imports it by name).
    monkeypatch.setattr(eval_tool, "spill_truncate", _blocking_spill_truncate)

    loop = asyncio.get_running_loop()
    interval = 0.005
    state = {"last": loop.time(), "max_gap": 0.0, "on": True}

    def _beat() -> None:
        now = loop.time()
        state["max_gap"] = max(state["max_gap"], now - state["last"])
        state["last"] = now
        if state["on"]:
            loop.call_later(interval, _beat)

    loop.call_later(interval, _beat)
    await asyncio.sleep(0.05)  # let the heartbeat settle before measuring
    state["max_gap"] = 0.0
    state["last"] = loop.time()

    # ~30 KB of stdout: over the 8 KiB spill threshold, so the render path goes
    # through spill_truncate (our blocking stand-in) rather than returning inline.
    result = await _call(context, "print('lorem ipsum ' * 2000)")
    await asyncio.sleep(0.05)
    state["on"] = False

    assert result.is_error is False
    # Inline execution forces max_gap >= block_s (0.3 s); off-loop keeps it near
    # the 5 ms interval. Half of block_s cleanly separates the two outcomes and
    # leaves generous room for scheduler jitter.
    assert state["max_gap"] < block_s / 2, (
        f"event loop stalled {state['max_gap'] * 1000:.0f} ms during eval render "
        f"(block_s={block_s * 1000:.0f} ms ran on the loop, not off it)"
    )


# ---------------------------------------------------------------------------
# the pad audit: the eval channel reports pad state a cell NAMED
# ---------------------------------------------------------------------------
#
# Budget arm ONLY, unlike the shell channel: a command's creating positions can
# be attributed after the fact, a cell's Python cannot — so the line is about
# the pad STATE the cell named, never about a name it may not have created.
# The fixtures patch BOTH bindings of the budget (the walk reads it off
# ``local_operator.scratchpad``, the sentence off ``builtin``'s import of it)
# so the over-budget arm, not a neighbour, is what fires.


def _pad_over_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A context whose pad holds ONE real file, budget patched one byte under it."""
    pad = tmp_path / "sessions" / "eval-pad" / "scratchpad"
    pad.mkdir(parents=True)
    filled = pad / "bulk.dat"
    filled.write_bytes(b"x" * 8192)
    held = filled.stat().st_blocks * 512
    monkeypatch.setattr("local_operator.scratchpad.SCRATCHPAD_TOTAL_BUDGET_BYTES", held - 1)
    context = ToolContext(cwd=str(tmp_path), session_id="eval-pad", scratchpad_dir=str(pad))
    return context, pad, held


def _render_offline(context: ToolContext, code: str) -> ToolResult:
    """The real renderer, called the way ``_render`` calls it (off the loop)."""
    return eval_tool._build_render_result(
        "c-render", True, "printed", "", None, None, [], context, code
    )


def test_a_pad_naming_cell_carries_the_size_line_near_the_top(tmp_path, monkeypatch) -> None:
    """A cell that names the pad while the pad is over budget gets ONE line —
    first line of the body, ahead of its own output — the same walk and the
    same thresholds the write path refuses with, in the unit a reader parses
    (design review round 1, D2) and claiming exactly what the write path
    refuses, writes that add (F3)."""
    context, pad, held = _pad_over_budget(tmp_path, monkeypatch)
    code = "import os\nprint(os.environ['LOCAL_OPERATOR_SCRATCHPAD'])\n"

    result = _render_offline(context, code)

    expected = (
        f"[scratch] The pad now holds ≥{held:,} bytes, over its {held - 1:,}-byte budget — "
        f"{SCRATCHPAD_ELSEWHERE_SHORT}; writes that add are refused."
    )
    assert result.text.splitlines()[0] == expected, result.text


def test_a_cell_without_a_word_about_the_pad_is_never_measured(tmp_path, monkeypatch) -> None:
    """The gate's zero-work promise on this channel too: the pad is left OVER
    BUDGET, and a cell that never mentions it neither gets a line nor pays for
    a walk (spy counter)."""
    context, pad, _ = _pad_over_budget(tmp_path, monkeypatch)
    walked = []
    real_footprint = builtin.scratchpad_footprint

    def spy(root):
        walked.append(root)
        return real_footprint(root)

    monkeypatch.setattr(builtin, "scratchpad_footprint", spy)

    result = _render_offline(context, "print(2 + 2)")

    assert "[scratch]" not in result.text, result.text
    assert walked == []


def test_a_pad_naming_cell_on_a_healthy_pad_stays_silent(tmp_path) -> None:
    """The line is about pad STATE, not about the mention: a cell that names a
    healthy pad reads exactly as before — the alternative is an advisory every
    pad-touching cell pays for, which is how a channel gets muted."""
    pad = tmp_path / "sessions" / "eval-pad" / "scratchpad"
    pad.mkdir(parents=True)
    (pad / "notes.md").write_text("x")
    context = ToolContext(cwd=str(tmp_path), session_id="eval-pad", scratchpad_dir=str(pad))

    result = _render_offline(context, "import os\nprint(os.environ['LOCAL_OPERATOR_SCRATCHPAD'])\n")

    assert "[scratch]" not in result.text, result.text


@pytest.mark.asyncio
async def test_the_pad_line_reaches_the_real_eval_result(tmp_path, monkeypatch) -> None:
    """End to end through the tool: the cell really runs on a worker and the
    line lands on the result the loop returns — the thread from ``execute_eval``
    through ``_render`` is the half a renderer-only test cannot see."""
    context, pad, held = _pad_over_budget(tmp_path, monkeypatch)
    code = "import os\nprint(os.environ['LOCAL_OPERATOR_SCRATCHPAD'])\n"

    result = await _call(context, code)

    assert result.is_error is False
    assert "[scratch] The pad now holds ≥" in result.text, result.text


# ---------------------------------------------------------------------------
# shape
# ---------------------------------------------------------------------------


def test_tool_shape() -> None:
    tool = eval_tool.build_eval_tool()
    assert tool.name == "eval"
    assert tool.label == "Python"
    assert tool.approval_tier == "exec"
    assert tool.concurrency == "exclusive"
    assert tool.interruptible is True
    properties = tool.parameters["properties"]
    assert "code" in properties
    # The `i` intent field is the registry's injection, not ours.
    assert "i" not in properties
    assert "timeout" in properties
    # The SCHEMA bound is the background ceiling, because one field serves both
    # modes; the lower foreground cap is enforced by the model validator, which
    # is asserted by test_background_timeout_may_exceed_the_foreground_cap.
    assert (
        tool.parameters["properties"]["timeout"]["maximum"]
        == eval_tool.EVAL_MAX_BACKGROUND_TIMEOUT_SECONDS
    )
    assert eval_tool.EVAL_MAX_TIMEOUT_SECONDS < eval_tool.EVAL_MAX_BACKGROUND_TIMEOUT_SECONDS


def test_describe_approval_shows_code_first_line() -> None:
    sentence = eval_tool._describe_eval_approval({"code": "x = 1\ny = 2"}, "/ws")
    assert sentence.startswith("eval: ")


# ---------------------------------------------------------------------------
# Disclosure-gated argv redaction in subprocess error rendering
# ---------------------------------------------------------------------------
# A cell that spawns a subprocess can put a credential in argv; the stdlib
# re-renders that argv into CalledProcessError/TimeoutExpired tracebacks. The
# worker must re-render an argument ONLY when its exact bytes already appear in
# code the model wrote, replacing everything else with a length-only marker.
# These tests drive the real ``_handle`` with a reset ledger.


@pytest.fixture
def _fresh_argv_ledger():
    """Reset the worker's disclosure ledger so each test controls disclosure."""
    from local_operator.tools import eval_worker

    eval_worker._ARGV_LEDGER._entries.clear()
    eval_worker._ARGV_LEDGER._bytes = 0
    yield
    eval_worker._ARGV_LEDGER._entries.clear()
    eval_worker._ARGV_LEDGER._bytes = 0


def _run_cell(code: str) -> dict[str, Any]:
    from local_operator.tools.eval_worker import _handle

    return _handle({}, {"id": "argv", "code": code})


def test_an_undisclosed_argv_secret_is_redacted_from_the_traceback(
    _fresh_argv_ledger, tmp_path
) -> None:
    """The leak this guard exists for: a credential read from a file (never in
    source) must not appear in the model-visible CalledProcessError."""
    secret = "postgres://u:Sup3rSecretPW@db:5432/prod"
    dsn_file = tmp_path / "dsn.txt"
    dsn_file.write_text(secret)
    payload = _run_cell(
        "import subprocess\n"
        f"dsn = open({str(dsn_file)!r}).read()\n"
        "subprocess.run(['false', 'db', dsn], check=True)\n"
    )
    assert payload["ok"] is False
    assert secret not in payload["error"]
    assert "<redacted:" in payload["error"]
    # argv[0] is preserved verbatim and the exit status is untouched.
    assert "'false'" in payload["error"]
    assert "exit status" in payload["error"]


def test_a_disclosed_command_renders_byte_identical(_fresh_argv_ledger) -> None:
    """An all-disclosed invocation is invisible to the guard."""
    payload = _run_cell(
        "import subprocess\nsubprocess.run(['false', 'git', 'status', '--porcelain'], check=True)\n"
    )
    assert "'false', 'git', 'status', '--porcelain'" in payload["error"]
    assert "<redacted:" not in payload["error"]


def test_a_literal_from_an_earlier_cell_counts_as_disclosed(_fresh_argv_ledger) -> None:
    """A persistent kernel keeps state: a literal in cell 1 may reach argv in
    cell 5. Checking only the failing cell would redact a value plainly visible
    in the transcript."""
    _run_cell('MARKER = "literal-in-source-abc123"')
    payload = _run_cell(
        "import subprocess\n"
        "subprocess.run(\n"
        "    ['false', 'h', 'Authorization: Bearer literal-in-source-abc123'], check=True\n"
        ")\n"
    )
    assert "literal-in-source-abc123" in payload["error"]


def test_an_env_derived_value_is_redacted(_fresh_argv_ledger) -> None:
    """A value pulled from the environment was never in source, so it is
    undisclosed even though the agent chose to pass it."""
    import os

    home = os.environ["HOME"]
    payload = _run_cell(
        "import subprocess, os\nsubprocess.run(['false', 'h', os.environ['HOME']], check=True)\n"
    )
    assert home not in payload["error"]
    assert "<redacted:" in payload["error"]


def test_timeout_expired_also_redacts_argv(_fresh_argv_ledger, tmp_path) -> None:
    """The worst case: a timing-out child has no output, so the argv is the
    entire content of the error."""
    secret = "deadbeef-timeout-secret"
    secret_file = tmp_path / "s.txt"
    secret_file.write_text(secret)
    # ``env`` keeps the secret in argv while ``sleep`` runs long enough to hit
    # the timeout (passing it as sleep's interval would just exit 1 instead).
    payload = _run_cell(
        "import subprocess\n"
        f"token = open({str(secret_file)!r}).read()\n"
        "subprocess.run(['env', 'S=' + token, 'sleep', '5'], timeout=0.2, check=True)\n"
    )
    assert payload["ok"] is False
    assert secret not in payload["error"]
    assert "TimeoutExpired" in payload["error"]


def test_a_caught_error_is_an_explicit_disclosure_and_untouched(
    _fresh_argv_ledger, tmp_path
) -> None:
    """Deliberate disclosure still works: a cell that catches the error and
    prints it made an explicit choice. Only the UNCAUGHT rendering is filtered;
    the live exception object still carries the real argv."""
    secret = "caught-explicit-secret"
    sf = tmp_path / "s.txt"
    sf.write_text(secret)
    payload = _run_cell(
        "import subprocess\n"
        f"token = open({str(sf)!r}).read()\n"
        "try:\n"
        "    subprocess.run(['false', 'h', token], check=True)\n"
        "except subprocess.CalledProcessError as e:\n"
        "    print('CAUGHT:', e.cmd)\n"
    )
    # The cell chose to print e.cmd, so the real argv is in stdout (an explicit
    # disclosure), and the call SUCCEEDS because the error was caught.
    assert payload["ok"] is True
    assert secret in payload["stdout"]


def test_a_context_chain_also_redacts_the_inner_process_error(_fresh_argv_ledger, tmp_path) -> None:
    """format_exception renders the WHOLE __context__/__cause__ chain, so
    redacting only the outermost exception leaks the secret in the inner one.
    A bare ``raise`` inside ``except`` is the common shape."""
    secret = "context-chain-secret"
    sf = tmp_path / "s.txt"
    sf.write_text(secret)
    payload = _run_cell(
        "import subprocess\n"
        f"tok = open({str(sf)!r}).read()\n"
        "try:\n"
        "    subprocess.run(['false', 'h', tok], check=True)\n"
        "except subprocess.CalledProcessError:\n"
        "    raise ValueError('wrapper')\n"
    )
    assert secret not in payload["error"]
    # The wrapper and the inner error are both rendered, but the secret is not.
    assert "ValueError" in payload["error"] and "CalledProcessError" in payload["error"]


def test_an_exception_group_leaf_also_redacts_argv(_fresh_argv_ledger, tmp_path) -> None:
    """format_exception renders ExceptionGroup leaves: a CalledProcessError
    raised inside an asyncio.TaskGroup task is part of the model-visible
    traceback, so the walk must descend into .exceptions, not stop at the
    group."""
    secret = "taskgroup-secret"
    sf = tmp_path / "s.txt"
    sf.write_text(secret)
    payload = _run_cell(
        "import subprocess, asyncio\n"
        f"tok = open({str(sf)!r}).read()\n"
        "async def job():\n"
        "    subprocess.run(['false', 'h', tok], check=True)\n"
        "async def main():\n"
        "    async with asyncio.TaskGroup() as tg:\n"
        "        tg.create_task(job())\n"
        "asyncio.run(main())\n"
    )
    assert "ExceptionGroup" in payload["error"]
    assert secret not in payload["error"]


def test_raise_from_redacts_the_cause_chain(_fresh_argv_ledger, tmp_path) -> None:
    """``raise ... from e`` names the cause explicitly; its argv is redacted."""
    secret = "raise-from-secret"
    sf = tmp_path / "s.txt"
    sf.write_text(secret)
    payload = _run_cell(
        "import subprocess\n"
        f"tok = open({str(sf)!r}).read()\n"
        "try:\n"
        "    subprocess.run(['false', 'h', tok], check=True)\n"
        "except subprocess.CalledProcessError as e:\n"
        "    raise KeyError('k') from e\n"
    )
    assert secret not in payload["error"]


def test_an_unparseable_string_cmd_is_ledger_gated_not_passed_through(
    _fresh_argv_ledger,
) -> None:
    """A string cmd shlex cannot parse (one unbalanced quote) must not be
    rendered verbatim with the secret inside: the whole string is disclosed or
    collapsed to a length marker."""
    import subprocess as sp

    from local_operator.tools import eval_worker

    undisclosed = "curl -H 'Authorization: Bearer unbalanced-secret"
    exc = sp.CalledProcessError(1, undisclosed)
    eval_worker._redact_process_exception(exc)
    assert exc.cmd == "<redacted:%dc>" % len(undisclosed)

    # ...but a string the model literally wrote stays readable.
    eval_worker._ARGV_LEDGER.record(undisclosed)
    exc2 = sp.CalledProcessError(1, undisclosed)
    eval_worker._redact_process_exception(exc2)
    assert exc2.cmd == undisclosed


def test_a_plain_traceback_without_a_command_is_untouched(_fresh_argv_ledger) -> None:
    """The guard must not mangle ordinary errors. A ValueError whose message is
    prose (no process invocation) renders word for word."""
    payload = _run_cell("raise ValueError('plain words with spaces and no command')\n")
    assert "plain words with spaces and no command" in payload["error"]
    assert "<redacted" not in payload["error"]


def test_worker_caps_stdout_stderr_display_and_repr_before_json() -> None:
    """Containment is worker-side: huge output never reaches the parent or
    json.dumps unbounded, even before the eval tool's 8KiB spill layer."""
    from local_operator.tools.eval_worker import (
        DISPLAY_CHAR_LIMIT,
        STREAM_CHAR_LIMIT,
        _handle,
    )

    payload = _handle(
        {},
        {
            "id": "cap",
            "code": (
                "print('x' * 10_000_000)\n"
                "import sys\n"
                "print('e' * 10_000_000, file=sys.stderr)\n"
                "display('d' * 10_000_000)\n"
                "'r' * 10_000_000"
            ),
        },
    )
    assert len(payload["stdout"]) <= STREAM_CHAR_LIMIT + 100
    assert len(payload["stderr"]) <= STREAM_CHAR_LIMIT + 100
    assert sum(len(item) for item in payload["display"]) <= DISPLAY_CHAR_LIMIT + 100
    assert len(payload["result"]) < 10_000
    assert "truncated" in payload["stdout"]
    # reprlib truncates one huge value before it reaches the display-channel
    # aggregate cap; either path is bounded without building a giant payload.
    assert "..." in payload["display"][0]


@pytest.mark.asyncio
async def test_timeout_kills_eval_descendant_process_group(context, tmp_path) -> None:
    marker = tmp_path / "descendant-leaked.txt"
    child = (
        "import time; from pathlib import Path; "
        f"time.sleep(1); Path({str(marker)!r}).write_text('leaked')"
    )
    code = (
        "import subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, '-c', {child!r}])\n"
        "time.sleep(60)"
    )
    result = await _call(context, code, timeout=0.2)
    assert result.is_error is True
    assert "TIMEOUT" in result.text
    if eval_tool._CLOSING:
        await asyncio.gather(*list(eval_tool._CLOSING))
    await asyncio.sleep(1.1)
    assert not marker.exists()


@pytest.mark.asyncio
async def test_raw_stdout_protocol_overflow_retires_kernel_and_recovers(
    context, monkeypatch
) -> None:
    # Exercise the actual reader boundary without allocating the production
    # 32 MiB JSON envelope in every test worker. Large valid bridge requests
    # separately run through the default ceiling in test_efficiency.py.
    monkeypatch.setattr(eval_tool, "_PROTOCOL_FRAME_LIMIT", 64 * 1024)
    result = await _call(
        context,
        "import os\nos.write(1, b'x' * 100_000 + b'\\n')\n42",
        timeout=5,
    )
    assert result.is_error is True
    assert "protocol" in result.text.lower()
    assert not eval_tool._KERNELS
    if eval_tool._CLOSING:
        await asyncio.gather(*list(eval_tool._CLOSING))

    fresh = await _call(context, "1 + 1")
    assert fresh.is_error is False
    assert "result: 2" in fresh.text


@pytest.mark.asyncio
async def test_windows_spawn_assigns_kill_on_close_job_before_use(tmp_path, monkeypatch) -> None:
    class Transport:
        closed = False

        def close(self) -> None:
            self.closed = True

    class Process:
        pid = 4242
        returncode = None
        _transport = Transport()

        async def wait(self) -> int:
            return 0

        def kill(self) -> None:
            raise AssertionError("Job Object should own termination")

    process = Process()
    spawn_options: dict[str, Any] = {}
    closed: list[int] = []

    async def spawn(*_args: object, **kwargs: Any) -> Process:
        spawn_options.update(kwargs)
        return process

    # ``procstate._PLATFORM`` rather than this module's ``sys``: it is the ONE
    # name every platform branch now reads (``_spawn`` asks
    # ``detached_popen_kwargs()``/``is_windows()`` rather than reading
    # ``sys.platform`` itself), and it is what ``tests/unit/test_procstate_platform``
    # patches for the same reason.
    monkeypatch.setattr(procstate, "_PLATFORM", "win32")
    monkeypatch.setattr(eval_tool.asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(eval_tool, "_create_windows_kill_job", lambda pid: 77)
    monkeypatch.setattr(eval_tool, "_close_windows_job", closed.append)

    kernel = await eval_tool._spawn(str(tmp_path))
    assert kernel.windows_job == 77
    assert "start_new_session" not in spawn_options
    assert "creationflags" in spawn_options

    await eval_tool._close_kernel(kernel)
    assert closed == [77]
    assert kernel.windows_job is None
    assert process._transport.closed is True


@pytest.mark.asyncio
async def test_posix_spawn_still_leads_its_own_process_group(tmp_path) -> None:
    """The POSIX arm is unchanged: the worker is a session/group leader.

    Asserted against the REAL worker rather than against the kwargs, because
    ``setsid`` is the property the rest of the tool depends on —
    ``_close_kernel`` kills ``pgid`` to reach the descendants user code
    spawned, and it uses the leader's pid as the group id. A helper that
    returned the same NAME without the same effect would pass a kwargs
    assertion and fail this one.
    """
    kernel = await eval_tool._spawn(str(tmp_path))
    try:
        assert os.getpgid(kernel.process.pid) == kernel.process.pid
    finally:
        await eval_tool._close_kernel(kernel)


# ---------------------------------------------------------------------------
# background mode: long work observed through the job, not by blocking a turn
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_background_returns_a_job_id_without_waiting(tmp_path) -> None:
    """The point of the mode: a long run costs the caller no wall clock.

    The code below sleeps far longer than this call is allowed to take, so a
    fast return is only possible if the work really was handed to a job.
    """
    from local_operator.harness.jobs import AsyncJobManager

    manager = AsyncJobManager()
    context = ToolContext(cwd=str(tmp_path), session_id="bg", jobs=manager)
    tool = eval_tool.build_eval_tool()
    loop = asyncio.get_running_loop()
    started = loop.time()
    result = await tool.execute(  # type: ignore[operator]
        "call-bg",
        {"code": "import time\ntime.sleep(30)", "background": True, "timeout": 60},
        None,
        None,
        context,
    )
    elapsed = loop.time() - started
    assert result.is_error is False
    assert elapsed < 5.0, f"background eval blocked for {elapsed:.1f}s"
    job_id = str((result.details or {})["job_id"])
    assert manager.get(job_id) is not None
    await manager.cancel(job_id)
    await manager.dispose()


@pytest.mark.asyncio
async def test_background_streams_output_while_it_runs(tmp_path) -> None:
    """Output is observable BEFORE the job settles.

    A run whose output only appeared at the end would leave the caller blind
    for exactly as long as the work is interesting, which is the failure this
    mode exists to fix.
    """
    from local_operator.harness.jobs import AsyncJobManager

    manager = AsyncJobManager()
    context = ToolContext(cwd=str(tmp_path), session_id="bg-stream", jobs=manager)
    tool = eval_tool.build_eval_tool()
    code = "import time\nfor i in range(20):\n    print('tick', i, flush=True)\n    time.sleep(0.3)"
    result = await tool.execute(  # type: ignore[operator]
        "call-bg2", {"code": code, "background": True, "timeout": 60}, None, None, context
    )
    job_id = str((result.details or {})["job_id"])

    # Poll until output appears while the job is still running.
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 10
    seen = ""
    while loop.time() < deadline:
        window = manager.read_output(job_id)
        assert window is not None
        seen = window[0]
        live = manager.get(job_id)
        if "tick 0" in seen and live is not None and live.status == "running":
            break
        await asyncio.sleep(0.1)
    assert "tick 0" in seen, "no streamed output observed while the job ran"
    live = manager.get(job_id)
    assert live is not None and live.status == "running"

    await manager.cancel(job_id)
    await manager.dispose()


@pytest.mark.asyncio
async def test_background_uses_its_own_kernel_and_leaves_the_session_alone(tmp_path) -> None:
    """Isolation is the documented trade for not blocking the turn.

    A background run sharing the session namespace would mutate it under every
    foreground call the model makes meanwhile — the exact interleaving the
    tool's ``exclusive`` concurrency exists to prevent.
    """
    from local_operator.harness.jobs import AsyncJobManager

    manager = AsyncJobManager()
    context = ToolContext(cwd=str(tmp_path), session_id="bg-iso", jobs=manager)
    tool = eval_tool.build_eval_tool()
    execute = tool.execute  # type: ignore[operator]
    await execute("s1", {"code": "session_only = 'here'"}, None, None, context)
    bg = await execute(
        "s2",
        {"code": "import time\ntime.sleep(20)", "background": True, "timeout": 60},
        None,
        None,
        context,
    )
    # The session kernel is untouched by the background run.
    kept = await execute("s3", {"code": "session_only"}, None, None, context)
    assert kept.is_error is False
    assert "result: 'here'" in kept.text
    await manager.cancel(str((bg.details or {})["job_id"]))
    await manager.dispose()


@pytest.mark.asyncio
async def test_background_without_a_job_manager_is_refused(context) -> None:
    """Refusing beats silently running in the foreground for 5 minutes."""
    tool = eval_tool.build_eval_tool()
    result = await tool.execute(  # type: ignore[operator]
        "call-nojobs", {"code": "1", "background": True}, None, None, context
    )
    assert result.is_error is True
    assert "job manager" in result.text


@pytest.mark.asyncio
async def test_background_cancelled_before_start_kills_the_kernel(tmp_path) -> None:
    """Cancel with ZERO intervening awaits must still kill the worker.

    The kernel is spawned before ``register``, and ``register`` only schedules
    the runner — so a cancel in the same event-loop turn never enters it and
    never reaches its ``finally``. Without a pre-start teardown the interpreter
    survives, reparented to init, owned by nothing.
    """
    from local_operator.harness.jobs import AsyncJobManager

    manager = AsyncJobManager()
    context = ToolContext(cwd=str(tmp_path), session_id="bg-leak", jobs=manager)
    tool = eval_tool.build_eval_tool()
    result = await tool.execute(  # type: ignore[operator]
        "c1",
        {"code": "import time\ntime.sleep(300)", "background": True, "timeout": 600},
        None,
        None,
        context,
    )
    job_id = str((result.details or {})["job_id"])
    process = eval_tool._BACKGROUND_KERNELS.get(job_id)
    assert process is not None, "the background kernel should be tracked while unstarted"
    assert process.returncode is None, "precondition: the kernel is alive"

    await manager.cancel(job_id)  # no awaits in between
    await asyncio.sleep(1.0)
    assert process.returncode is not None, "kernel survived a cancel before the runner started"
    await manager.dispose()


@pytest.mark.asyncio
async def test_background_timeout_may_exceed_the_foreground_cap(tmp_path) -> None:
    """The mode advertises training runs and polling loops, so its ceiling has
    to allow them; the foreground cap still applies to blocking calls."""
    from local_operator.harness.jobs import AsyncJobManager

    manager = AsyncJobManager()
    context = ToolContext(cwd=str(tmp_path), session_id="bg-cap", jobs=manager)
    tool = eval_tool.build_eval_tool()
    long_bg = await tool.execute(  # type: ignore[operator]
        "c1", {"code": "1", "background": True, "timeout": 1800}, None, None, context
    )
    assert long_bg.is_error is False

    too_long_fg = await tool.execute(  # type: ignore[operator]
        "c2", {"code": "1", "timeout": 1800}, None, None, context
    )
    assert too_long_fg.is_error is True
    assert "background=true" in too_long_fg.text
    await manager.dispose()


@pytest.mark.asyncio
async def test_background_job_stays_deliverable_inside_a_subagent(tmp_path) -> None:
    """A background job must be registered UNOWNED, even in a child session.

    Setting ``registrant_id`` looks like scoping and is not: the manager routes an
    owned completion exclusively through that owner's registered delivery sink,
    nothing in this codebase registers one, so the completion is dead-lettered
    and the caller is never told its job finished. That silently defeats the
    entire mode, so the ownership is pinned here rather than left to look like
    an oversight.
    """
    from local_operator.harness.jobs import AsyncJobManager

    delivered: list[str] = []

    async def fallback(job_id: str, text: str, job: object) -> None:
        delivered.append(job_id)

    manager = AsyncJobManager(on_job_complete=fallback)
    context = ToolContext(
        cwd=str(tmp_path), session_id="bg-own", jobs=manager, job_id="child-job-1"
    )
    tool = eval_tool.build_eval_tool()
    result = await tool.execute(  # type: ignore[operator]
        "c1", {"code": "'done'", "background": True, "timeout": 60}, None, None, context
    )
    job_id = str((result.details or {})["job_id"])
    row = manager.get(job_id)
    assert row is not None and row.registrant_id is None

    for _ in range(100):
        await asyncio.sleep(0.05)
        settled = manager.get(job_id)
        if settled is not None and settled.status != "running":
            break
    await asyncio.sleep(0.2)
    assert delivered == [job_id], "the child was never told its background job finished"
    await manager.dispose()


# ---------------------------------------------------------------------------
# the exported scratchpad path
# ---------------------------------------------------------------------------
#
# A cell is where a great deal of this fleet's scratch is created — an extract, a
# probe script, a rendered frame — and the worker is a LONG-LIVED process, so the
# path can only be handed over when it starts. That is why the spawn site takes
# the session's root as a parameter (one process holds several sessions' kernels)
# and why the three arms have to be right here rather than merely present: an
# inherited value outlives the session it described for as long as the worker
# does.


#: Reads the variable in the WORKER, and again in a grandchild the worker spawns
#: with no ``env=`` — the shape any helper a cell shells out to has. The name
#: comes from the module constant so a rename cannot leave this probe reading a
#: variable nothing writes.
_SCRATCH_PROBE = """
import os, subprocess, sys
from local_operator.scratchpad import SCRATCHPAD_PATH_ENV as k

v = os.environ.get(k)
print("RAW=" + ("<ABSENT>" if v is None else repr(v)))
_nested = "import os;k=%r;v=os.environ.get(k);print('<ABSENT>' if v is None else repr(v))" % k
child = subprocess.run(
    [sys.executable, "-c", _nested], capture_output=True, text=True, check=False
)
print("NO_ENV_CHILD=" + child.stdout.strip())
"""


async def _kernel_scratch_env(context: ToolContext) -> tuple[str, str]:
    result = await _call(context, _SCRATCH_PROBE)
    assert result.is_error is False, result.text
    lines = dict(line.split("=", 1) for line in result.text.splitlines() if "=" in line)
    return lines["RAW"], lines["NO_ENV_CHILD"]


@pytest.mark.asyncio
async def test_the_kernel_is_given_the_scratchpad_path_in_three_arms(tmp_path, monkeypatch) -> None:
    """SET / CLEARED / OMITTED, the same three arms the ``bash`` tool signs.

    CLEARED is the arm this test exists for. The worker is spawned once and then
    persists, so an inherited path is not merely carried one hop — it stays in a
    living process for the life of the session, and a nested session's kernel
    would keep writing into its parent's scratchpad with no later point at which
    that could be corrected. The grandchild read is the hop below that.

    OMITTED is why the name is scrubbed from the suite's own environment: the
    presence test that chooses between CLEARED and OMITTED is a read of THIS
    process's environment, so an inherited value would make this arm assert the
    clear arm instead.
    """
    pad = tmp_path / "sessions" / "sess-pad" / "scratchpad"
    with_pad = ToolContext(cwd=str(tmp_path), session_id="eval-pad", scratchpad_dir=str(pad))

    raw, nested = await _kernel_scratch_env(with_pad)
    assert raw == repr(str(pad))
    assert nested == repr(str(pad))

    monkeypatch.setenv(SCRATCHPAD_PATH_ENV, "/sessions/parent/scratchpad")
    bare = ToolContext(cwd=str(tmp_path), session_id="eval-no-pad")
    raw, nested = await _kernel_scratch_env(bare)
    assert raw == repr(""), raw
    assert nested == repr("")

    monkeypatch.delenv(SCRATCHPAD_PATH_ENV, raising=False)
    sparse = ToolContext(cwd=str(tmp_path), session_id="eval-lost-pad")
    raw, nested = await _kernel_scratch_env(sparse)
    assert raw == "<ABSENT>"
    assert nested == "<ABSENT>"


@pytest.mark.asyncio
async def test_eval_default_timeout_120s_and_timeout_hint(tmp_path) -> None:
    """Default eval timeout is 120s and timeout errors suggest timeout=300 or background=true."""
    from local_operator.tools.eval import EVAL_DEFAULT_TIMEOUT_SECONDS

    assert EVAL_DEFAULT_TIMEOUT_SECONDS == 120.0
    ctx = ToolContext(cwd=str(tmp_path), session_id="eval-timeout-hint")
    res = await _call(ctx, "import time; time.sleep(5)", timeout=1.0)
    assert res.is_error is True
    assert "timeout=300" in res.text and "background=true" in res.text


@pytest.mark.asyncio
async def test_eval_render_cleans_terminal_output_and_preserves_secret_redaction(
    tmp_path,
) -> None:
    """``eval._render()`` strips ANSI escapes, collapses ``\\r`` progress spinners
    and 4+ repeated lines on stdout/stderr, AND re-runs secret redaction when
    cleaning alters the text so ANSI-split secrets never reassemble in plaintext."""
    from local_operator.variables import VariableStore

    secret_val = "sk-eval-ansi-canary-9876543210abcdef"
    store = VariableStore()
    store.store_credential("API_SECRET", secret_val, "vault", trim=False)
    ctx = ToolContext(cwd=str(tmp_path), session_id="eval-clean-redact", variables=store)

    # 1. Real worker execution emitting ANSI color codes, \r spinner frames,
    #    5 repeated warning lines, and an ANSI-split secret on stdout & stderr.
    code = (
        "import sys\n"
        f"s = {secret_val!r}\n"
        "sys.stdout.write('step 10%\\rstep 50%\\rstep 100% done\\n')\n"
        "sys.stdout.write("
        "'\\x1b[32mOK\\x1b[0m \\x1b[31m' + s[:10] + '\\x1b[0m' + s[10:] + '\\n')\n"
        "for _ in range(5):\n"
        "    print('WARN: retrying connection', file=sys.stderr)\n"
        "sys.stderr.write('err 1%\\rerr 99% ' + '\\x1b[33m' + s[:8] + '\\x1b[0m' + s[8:] + '\\n')\n"
    )
    res = await _call(ctx, code)
    assert res.is_error is False
    # ANSI escapes stripped and CR progress lines collapsed to their final frame.
    assert "\x1b[" not in res.text
    assert "step 10%" not in res.text
    assert "step 50%" not in res.text
    assert "step 100% done" in res.text
    assert "err 1%" not in res.text
    assert "err 99%" in res.text
    # Repeated warning lines collapsed cleanly.
    assert "WARN: retrying connection" in res.text
    assert "[... 4 repeated lines omitted ...]" in res.text
    # ANSI-split secret MUST stay redacted after cleaning (zero plaintext leakage!).
    assert secret_val not in res.text
    assert "OK [redacted]" in res.text
    assert "err 99% [redacted]" in res.text

    # 2. Background summary path uses the same clean+re-redact pipeline.
    bg_text = eval_tool._background_summary(
        {
            "ok": True,
            "stdout": f"progress 12%\r100% \x1b[31m{secret_val[:12]}\x1b[0m{secret_val[12:]}\n",
            "stderr": "\x1b[33mwarn\x1b[0m\n",
            "result": None,
            "error": None,
        },
        ctx,
    )
    assert "\x1b[" not in bg_text
    assert "progress 12%" not in bg_text
    assert "100% [redacted]" in bg_text
    assert secret_val not in bg_text


def test_discover_extra_site_packages_posix_windows_abi_and_opt_out(tmp_path: Path) -> None:
    """Gen 17 Pillar 4: ``_discover_extra_site_packages`` finds exact-ABI
    ``VIRTUAL_ENV``, workspace ``.venv``/``venv``, and host user/system dirs
    only when running inside a venv, deduplicates by realpath, and honors opt-out."""
    from local_operator.tools.eval_worker import (
        _DISABLE_EXTRA_SITE_PACKAGES_ENV,
        _discover_extra_site_packages,
    )

    ws = tmp_path / "ws"
    ws.mkdir()
    py_xy = "python3.12"

    # Active VIRTUAL_ENV + workspace .venv + venv + mismatched 3.11 venv + base_prefix.
    active_venv = tmp_path / "active_venv"
    active_sp = active_venv / "lib" / py_xy / "site-packages"
    active_sp.mkdir(parents=True)

    ws_dot_venv_sp = ws / ".venv" / "lib" / py_xy / "site-packages"
    ws_dot_venv_sp.mkdir(parents=True)

    # Wrong ABI (3.11) inside ws/venv must NOT be picked for (3, 12).
    ws_wrong_abi = ws / "venv" / "lib" / "python3.11" / "site-packages"
    ws_wrong_abi.mkdir(parents=True)

    worker_prefix = tmp_path / "tool_venv"
    worker_prefix.mkdir()
    base_prefix = tmp_path / "base_python"
    base_sp = base_prefix / "lib" / py_xy / "site-packages"
    base_sp.mkdir(parents=True)
    user_sp = tmp_path / "user_site"
    user_sp.mkdir()

    # POSIX discovery inside a virtualenv (prefix != base_prefix):
    found_posix = _discover_extra_site_packages(
        cwd=str(ws),
        environ={"VIRTUAL_ENV": str(active_venv)},
        version_info=(3, 12),
        prefix=str(worker_prefix),
        base_prefix=str(base_prefix),
        is_windows=False,
        user_site=str(user_sp),
        existing_sys_path=[str(worker_prefix / "lib" / py_xy / "site-packages")],
    )
    assert str(active_sp) in found_posix
    assert str(ws_dot_venv_sp) in found_posix
    assert str(user_sp) in found_posix
    assert str(base_sp) in found_posix
    assert str(ws_wrong_abi) not in found_posix
    # Priority order: VIRTUAL_ENV before workspace .venv before user_site before base_prefix.
    assert found_posix.index(str(active_sp)) < found_posix.index(str(ws_dot_venv_sp))
    assert found_posix.index(str(ws_dot_venv_sp)) < found_posix.index(str(user_sp))
    assert found_posix.index(str(user_sp)) < found_posix.index(str(base_sp))

    # Not in a venv (prefix == base_prefix): skips host user/system tier, still finds ws .venv.
    found_no_venv = _discover_extra_site_packages(
        cwd=str(ws),
        environ={},
        version_info=(3, 12),
        prefix=str(base_prefix),
        base_prefix=str(base_prefix),
        is_windows=False,
        user_site=str(user_sp),
        existing_sys_path=[],
    )
    assert found_no_venv == [str(ws_dot_venv_sp)]

    # Deduplication by realpath (already present in existing_sys_path or via symlink):
    link_venv = tmp_path / "symlink_venv"
    link_venv.symlink_to(active_venv)
    found_dedup = _discover_extra_site_packages(
        cwd=str(ws),
        environ={"VIRTUAL_ENV": str(link_venv)},
        version_info=(3, 12),
        prefix=str(base_prefix),
        base_prefix=str(base_prefix),
        is_windows=False,
        user_site="",
        existing_sys_path=[str(active_sp)],
    )
    assert all(os.path.realpath(p) != os.path.realpath(str(active_sp)) for p in found_dedup)

    # Windows layout (Lib/site-packages) + pyvenv.cfg ABI verification:
    win_ws = tmp_path / "win_ws"
    win_ws_sp = win_ws / ".venv" / "Lib" / "site-packages"
    win_ws_sp.mkdir(parents=True)
    win_base = tmp_path / "win_base"
    win_base_sp = win_base / "Lib" / "site-packages"
    win_base_sp.mkdir(parents=True)
    found_win = _discover_extra_site_packages(
        cwd=str(win_ws),
        environ={},
        version_info=(3, 12),
        prefix=str(worker_prefix),
        base_prefix=str(win_base),
        is_windows=True,
        user_site="",
        existing_sys_path=[],
    )
    assert found_win == [str(win_ws_sp), str(win_base_sp)]

    # Wave 1 MINOR-3: Windows pyvenv.cfg with mismatched major.minor is rejected,
    # while matching version / version_info is accepted.
    win_abi_ws = tmp_path / "win_abi_ws"
    win_bad_dot_sp = win_abi_ws / ".venv" / "Lib" / "site-packages"
    win_bad_dot_sp.mkdir(parents=True)
    (win_abi_ws / ".venv" / "pyvenv.cfg").write_text(
        "home = C:\\Python311\nversion = 3.11.9\n", encoding="utf-8"
    )
    win_good_venv_sp = win_abi_ws / "venv" / "Lib" / "site-packages"
    win_good_venv_sp.mkdir(parents=True)
    (win_abi_ws / "venv" / "pyvenv.cfg").write_text(
        "home = C:\\Python312\nversion_info = 3.12.7.final.0\n", encoding="utf-8"
    )
    win_bad_active = tmp_path / "win_bad_active"
    (win_bad_active / "Lib" / "site-packages").mkdir(parents=True)
    (win_bad_active / "pyvenv.cfg").write_text(
        "home = C:\\Python313\nversion_info = 3.13.1\n", encoding="utf-8"
    )
    found_win_abi = _discover_extra_site_packages(
        cwd=str(win_abi_ws),
        environ={"VIRTUAL_ENV": str(win_bad_active)},
        version_info=(3, 12),
        prefix=str(worker_prefix),
        base_prefix=str(win_base),
        is_windows=True,
        user_site="",
        existing_sys_path=[],
    )
    assert found_win_abi == [str(win_good_venv_sp), str(win_base_sp)]

    # Opt-out environment variable returns [] strictly.
    assert (
        _discover_extra_site_packages(
            cwd=str(ws),
            environ={
                "VIRTUAL_ENV": str(active_venv),
                _DISABLE_EXTRA_SITE_PACKAGES_ENV: "1",
            },
            version_info=(3, 12),
            prefix=str(worker_prefix),
            base_prefix=str(base_prefix),
            is_windows=False,
            user_site=str(user_sp),
            existing_sys_path=[],
        )
        == []
    )


def test_discover_extra_site_packages_debian_dist_packages_abi_guard(tmp_path: Path) -> None:
    """Gen 17.1: unversioned ``/usr/lib/python3/dist-packages`` is appended ONLY
    when ``/usr/bin/python3`` resolves to the running interpreter's ``pythonX.Y``
    minor version (preventing Ubuntu 22.04 Python 3.10 C-extensions from breaking
    a Python 3.12 worker)."""
    from local_operator.tools.eval_worker import (
        _debian_python3_abi_matches,
        _discover_extra_site_packages,
    )

    ws = tmp_path / "ws"
    ws_venv_sp = ws / ".venv" / "lib" / "python3.12" / "site-packages"
    ws_venv_sp.mkdir(parents=True)
    active_venv = tmp_path / "active_venv"
    active_sp = active_venv / "lib" / "python3.12" / "site-packages"
    active_sp.mkdir(parents=True)
    worker_prefix = tmp_path / "tool_venv"
    worker_prefix.mkdir()
    base_prefix = tmp_path / "base_python"
    base_sp = base_prefix / "lib" / "python3.12" / "site-packages"
    base_sp.mkdir(parents=True)
    user_sp = tmp_path / "user_site"
    user_sp.mkdir()
    fake_debian_dp = tmp_path / "usr_lib_python3_dist_packages"
    fake_debian_dp.mkdir()

    # Relative symlinks mirroring Debian/Ubuntu's /usr/bin/python3 -> python3.X.
    bin_310 = tmp_path / "bin_310"
    bin_310.mkdir()
    (bin_310 / "python3.10").write_text("", encoding="utf-8")
    py3_310 = bin_310 / "python3"
    py3_310.symlink_to("python3.10")

    bin_312 = tmp_path / "bin_312"
    bin_312.mkdir()
    (bin_312 / "python3.12").write_text("", encoding="utf-8")
    py3_312 = bin_312 / "python3"
    py3_312.symlink_to("python3.12")

    # Edge cases: unversioned binary, free-threaded 3.12t, broken symlink, missing.
    bin_unver = tmp_path / "bin_unver"
    bin_unver.mkdir()
    py3_unver = bin_unver / "python3"
    py3_unver.write_text("", encoding="utf-8")

    bin_312t = tmp_path / "bin_312t"
    bin_312t.mkdir()
    (bin_312t / "python3.12t").write_text("", encoding="utf-8")
    py3_312t = bin_312t / "python3"
    py3_312t.symlink_to("python3.12t")

    bin_broken = tmp_path / "bin_broken"
    bin_broken.mkdir()
    py3_broken = bin_broken / "python3"
    py3_broken.symlink_to("python3.12")

    # Directory named python3.12 (direct or via symlink) must fail closed.
    bin_dir = tmp_path / "bin_dir"
    (bin_dir / "python3.12").mkdir(parents=True)
    py3_dir_link = bin_dir / "python3"
    py3_dir_link.symlink_to("python3.12")

    assert _debian_python3_abi_matches("python3.12", system_python3=str(py3_310)) is False
    assert _debian_python3_abi_matches("python3.12", system_python3=str(py3_312)) is True
    assert _debian_python3_abi_matches("python3.12", system_python3=str(py3_unver)) is False
    assert _debian_python3_abi_matches("python3.12", system_python3=str(py3_312t)) is False
    assert _debian_python3_abi_matches("python3.12", system_python3=str(py3_broken)) is False
    assert _debian_python3_abi_matches("python3.12", system_python3=str(py3_dir_link)) is False
    assert (
        _debian_python3_abi_matches("python3.12", system_python3=str(bin_dir / "python3.12"))
        is False
    )
    assert (
        _debian_python3_abi_matches("python3.12", system_python3=str(tmp_path / "missing")) is False
    )

    common_kwargs: dict[str, Any] = {
        "cwd": str(ws),
        "environ": {"VIRTUAL_ENV": str(active_venv)},
        "version_info": (3, 12),
        "prefix": str(worker_prefix),
        "base_prefix": str(base_prefix),
        "is_windows": False,
        "user_site": str(user_sp),
        "existing_sys_path": [],
        "debian_dist_packages": str(fake_debian_dp),
    }

    # Mismatched host /usr/bin/python3 -> python3.10: skip /usr/lib/python3/dist-packages,
    # keep VIRTUAL_ENV, workspace .venv, user_site, and base_prefix intact.
    found_mismatch = _discover_extra_site_packages(
        system_python3=str(py3_310),
        **common_kwargs,
    )
    assert str(fake_debian_dp) not in found_mismatch
    assert str(active_sp) in found_mismatch
    assert str(ws_venv_sp) in found_mismatch
    assert str(user_sp) in found_mismatch
    assert str(base_sp) in found_mismatch

    # Matching host /usr/bin/python3 -> python3.12: include /usr/lib/python3/dist-packages.
    found_match = _discover_extra_site_packages(
        system_python3=str(py3_312),
        **common_kwargs,
    )
    assert str(fake_debian_dp) in found_match
    assert str(active_sp) in found_match
    assert str(ws_venv_sp) in found_match
    assert str(user_sp) in found_match
    assert str(base_sp) in found_match
    assert found_match.index(str(user_sp)) < found_match.index(str(fake_debian_dp))
    assert found_match.index(str(fake_debian_dp)) < found_match.index(str(base_sp))


@pytest.mark.asyncio
async def test_eval_worker_real_subprocess_sees_workspace_venv_without_shadowing_lop(
    tmp_path: Path,
) -> None:
    """Gen 17 Pillar 4 real execution proof: a real ``eval_worker`` subprocess
    imports packages installed in the workspace ``.venv`` via tail ``sys.path``
    while keeping the installed ``local_operator`` immune to a decoy package
    inside that workspace ``.venv``."""
    import sys

    import local_operator

    ws = tmp_path / "ws_eval_venv"
    py_xy = f"python{sys.version_info[0]}.{sys.version_info[1]}"
    if os.name == "nt":
        sp_dir = ws / ".venv" / "Lib" / "site-packages"
    else:
        sp_dir = ws / ".venv" / "lib" / py_xy / "site-packages"
    sp_dir.mkdir(parents=True)
    (sp_dir / "gen17_ws_pkg.py").write_text("ANSWER = 42\n", encoding="utf-8")
    decoy_lop = sp_dir / "local_operator"
    decoy_lop.mkdir()
    (decoy_lop / "__init__.py").write_text("DECOY_SHADOW = True\n", encoding="utf-8")

    ctx = ToolContext(cwd=str(ws), session_id="eval-gen17-venv-tail")
    res = await _call(
        ctx,
        (
            "import os, sys, gen17_ws_pkg, local_operator\n"
            f"sp_real = os.path.realpath({str(sp_dir)!r})\n"
            "idx = [os.path.realpath(p) for p in sys.path].index(sp_real)\n"
            "print(gen17_ws_pkg.ANSWER)\n"
            "print(os.path.realpath(local_operator.__file__))\n"
            "print(hasattr(local_operator, 'DECOY_SHADOW'))\n"
            "print(idx > 0)\n"
        ),
    )
    assert res.is_error is False, res.text
    lines = [line.strip() for line in res.text.strip().splitlines() if line.strip()]
    assert "42" in lines
    assert os.path.realpath(str(local_operator.__file__)) in lines
    assert "False" in lines
    assert "True" in lines
