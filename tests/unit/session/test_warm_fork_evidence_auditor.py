"""Unit and real-path tests for Gen 19B ``history[:-1]`` warm-prefix evidence auditor."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from local_operator.harness.completion_gate import (
    EVIDENCE_AUDIT_FORK_TIMEOUT_S,
    EVIDENCE_AUDIT_MAX_TOKENS,
    POST_MUTATION_VERIFY_GATE_BUDGET_REQUESTS,
    POST_MUTATION_VERIFY_MIN_MUTATIONS,
    POST_MUTATION_VERIFY_MIN_TOOL_CALLS,
    POST_MUTATION_VERIFY_MIN_USD,
    POST_MUTATION_VERIFY_MIN_WALL_S,
    POST_MUTATION_VERIFY_PURE_GUI_MIN_TOOL_CALLS,
    POST_MUTATION_VERIFY_REPAIR_BUDGET_REQUESTS,
    POST_MUTATION_VERIFY_VERIFY_BUDGET_REQUESTS,
    build_evidence_audit_handoff_prompt,
    build_evidence_audit_manifest,
    build_evidence_audit_prompt,
    build_evidence_audit_zero_tool_nudge,
    parse_evidence_audit_verdict,
)
from local_operator.harness.types import (
    AgentTool,
    ChatRequest,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    StreamUsageEvent,
    TextContent,
    ToolCall,
    ToolResult,
    Usage,
)
from local_operator.providers.clients import AnthropicClient, OpenAICompatClient
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from tests.unit.session.test_scoped_request_budgets import ForkableBudgetStream


@pytest.fixture(autouse=True)
def _route_step235_to_legacy_warm_fork_auditor(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gen 21B/33 replaced live Step 2.35 with ``_contract_verification_continuation``
    and ``_warm_evidence_verify_continuation``; route Step 2.35 to the preserved legacy
    ``_post_mutation_verify_continuation`` in this module so warm-fork evidence-auditor
    tests keep full regression coverage."""

    async def _skip_warm_evidence_verify(_self: Any) -> list[Any]:
        return []

    monkeypatch.setattr(
        Session,
        "_can_run_warm_evidence_verify",
        lambda _self: False,
    )
    monkeypatch.setattr(
        Session,
        "_warm_evidence_verify_continuation",
        _skip_warm_evidence_verify,
    )
    monkeypatch.setattr(
        Session,
        "_contract_verification_continuation",
        Session._post_mutation_verify_continuation,
    )


ANTHROPIC_MODEL = ModelSpec(
    provider="anthropic",
    model_id="claude-sonnet-4-6",
    context_window=200_000,
    reasoning_efforts=("low", "medium", "high"),
    reasoning_effort="high",
)

OPENAI_MODEL = ModelSpec(
    provider="openai",
    model_id="gpt-6.2-sol",
    context_window=272_000,
    reasoning_efforts=("low", "medium", "high"),
    reasoning_effort="high",
    supports_responses_api=True,
)

GEMINI4_MODEL = ModelSpec(
    provider="google",
    model_id="gemini-4-neon",
    context_window=1_000_000,
    reasoning_efforts=("low", "medium", "high"),
    reasoning_effort="high",
)


def _tool_turn(
    name: str,
    args: dict[str, Any],
    *,
    call_id: str,
    usage: Usage | None = None,
) -> list[Any]:
    u = usage or Usage(input_tokens=100, output_tokens=20)
    return [
        StreamToolCallDelta(
            index=0,
            id=call_id,
            name=name,
            argument_delta=json.dumps(args),
        ),
        StreamUsageEvent(usage=u),
        StreamEndEvent(stop_reason="toolUse", usage=u),
    ]


def _text_turn(text: str, *, usage: Usage | None = None) -> list[Any]:
    u = usage or Usage(input_tokens=100, output_tokens=30)
    return [
        StreamTextDelta(delta=text),
        StreamUsageEvent(usage=u),
        StreamEndEvent(stop_reason="stop", usage=u),
    ]


def _make_workspace_tools(ws: Path) -> list[AgentTool]:
    async def do_read(tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any) -> ToolResult:
        p = ws / str(args.get("path", "src.txt"))
        content = p.read_text(encoding="utf-8") if p.is_file() else "ok"
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="read",
            content=[TextContent(text=content)],
        )

    async def do_write(tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any) -> ToolResult:
        p = ws / str(args.get("path", "out.txt"))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(str(args.get("content", "ok\n")), encoding="utf-8")
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="write",
            content=[TextContent(text="wrote")],
        )

    return [
        AgentTool(
            name="read",
            description="read file",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            execute=do_read,
        ),
        AgentTool(
            name="write",
            description="write file",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
            execute=do_write,
        ),
    ]


# ---------------------------------------------------------------------------
# 1. history[:-1] & wire-JSON cache-prefix identity tests (Anthropic + OpenAI)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_read_only_prompt_strips_only_trailing_plain_assistant_and_marks_delta_ephemeral(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_strip"))
    ws = tmp_path / "ws"
    ws.mkdir()

    state_version = {"v": 1}

    def blocks_provider() -> list[str]:
        return ["stable_rules", f"env_block_v{state_version['v']}"]

    sess = Session(
        model=ANTHROPIC_MODEL,
        stream_fn=ForkableBudgetStream(lambda _r: _text_turn("ok")),
        tools=_make_workspace_tools(ws),
        transcript=Transcript(tmp_path / "t_strip"),
        cwd=str(ws),
        system_blocks_provider=blocks_provider,
    )
    try:
        # Freeze system blocks at v1 so changing to v2 produces a real _system_state_delta.
        sess._frozen_system_blocks = ["stable_rules", "env_block_v1"]

        # Case A: len(history) == 1 (only assistant) -> NEVER strip!
        sess._context.messages = [Message.assistant("lone assistant")]
        audit = Message.user("audit")
        audit._ephemeral = True
        _, rendered_single = await sess._read_only_prompt([audit], exclude_trailing_assistant=True)
        assert [m.role for m in rendered_single] == ["assistant", "user"]
        assert rendered_single[0].text == "lone assistant"

        # Case B: trailing assistant WITH tool_calls -> NEVER strip!
        call = ToolCall(id="call_1", name="read", arguments={"path": "a.txt"})
        sess._context.messages = [
            Message.user("read a.txt"),
            Message(role="assistant", content=[], tool_calls=[call]),
            Message(
                role="tool",
                content=[TextContent(text="hello")],
                tool_call_id="call_1",
                tool_name="read",
            ),
        ]
        # Trailing message is tool, not assistant -> untouched.
        _, rendered_tool = await sess._read_only_prompt([audit], exclude_trailing_assistant=True)
        assert [m.role for m in rendered_tool] == ["user", "assistant", "tool", "user"]

        # Case C: trailing plain assistant (role == "assistant", not tool_calls) + non-empty
        # _system_state_delta -> strips ONLY M_last, stamps delta_msg._ephemeral = True!
        sess._context.messages.append(Message.assistant("Closing victory speech M_last"))
        state_version["v"] = 2

        _, main_msgs = await sess._read_only_prompt([], exclude_trailing_assistant=False)
        assert any(m.text == "Closing victory speech M_last" for m in main_msgs)

        blocks_fork, fork_msgs = await sess._read_only_prompt(
            [audit], exclude_trailing_assistant=True
        )
        assert not any(m.text == "Closing victory speech M_last" for m in fork_msgs)
        # Expect: [user, assistant(tool_use), tool(M_{k-1}), delta(_ephemeral), audit(_ephemeral)]
        assert [m.role for m in fork_msgs] == ["user", "assistant", "tool", "user", "user"]
        assert getattr(fork_msgs[2], "_ephemeral", False) is False
        assert getattr(fork_msgs[3], "_ephemeral", False) is True
        assert "[session-state]" in (fork_msgs[3].text or "")
        assert getattr(fork_msgs[4], "_ephemeral", False) is True
        assert fork_msgs[4].text == "audit"

        # Wire proof 1: AnthropicClient._build_body places Priority 1 tail_msg cache_control
        # strictly on M_{k-1} (messages[2]), NOT on ephemeral delta_msg or audit_msg, and
        # keeps M_0..M_{k-1} + tools + system + tool_choice byte-identical to main turn!
        main_prefix_msgs = list(sess._context.messages[:-1])  # exact input of final main call
        main_req = ChatRequest(
            model=ANTHROPIC_MODEL,
            purpose="turn",
            system_blocks=list(blocks_fork),
            system_blocks_frozen=True,
            messages=main_prefix_msgs,  # type: ignore[arg-type]
            tools=sess._side_channel_tools(),
            tool_choice="auto",
            effort_override=None,
        )
        fork_req = ChatRequest(
            model=ANTHROPIC_MODEL,
            purpose="completion_audit",
            system_blocks=list(blocks_fork),
            system_blocks_frozen=True,
            messages=fork_msgs,
            tools=sess._side_channel_tools(),
            tool_choice="none",
            effort_override=None,
            max_tokens=EVIDENCE_AUDIT_MAX_TOKENS,
        )
        dummy_http = httpx.AsyncClient()
        try:
            anth = AnthropicClient(http_client=dummy_http)
            main_body = anth._build_body(main_req)
            fork_body = anth._build_body(fork_req)

            assert fork_body["tools"] == main_body["tools"]
            assert fork_body["system"] == main_body["system"]
            assert fork_body["tool_choice"] == main_body["tool_choice"] == {"type": "auto"}
            assert fork_body["max_tokens"] == EVIDENCE_AUDIT_MAX_TOKENS
            # Exact prefix byte identity for messages[0..2] including cache_control on M_{k-1}!
            assert fork_body["messages"][: len(main_body["messages"])] == main_body["messages"]
            m_k_minus_1 = fork_body["messages"][len(main_body["messages"]) - 1]
            assert m_k_minus_1["content"][-1].get("cache_control") == {"type": "ephemeral"}
            # Ephemeral delta_msg and audit_msg ride AFTER M_{k-1} with ZERO cache_control!
            for tail_row in fork_body["messages"][len(main_body["messages"]) :]:
                assert tail_row["role"] == "user"
                for block in tail_row["content"]:
                    assert "cache_control" not in block

            # Wire proof 2: OpenAICompatClient._build_responses_body keeps exact input[0..N-1]
            # prefix, tools, and reasoning.effort="high" identical to the final main call!
            oai = OpenAICompatClient(
                "https://api.openai.com/v1",
                http_client=dummy_http,
                provider="openai",
            )
            oai_main_req = main_req.model_copy(update={"model": OPENAI_MODEL})
            oai_fork_req = fork_req.model_copy(update={"model": OPENAI_MODEL})
            oai_main_body = oai._build_responses_body(oai_main_req)
            oai_fork_body = oai._build_responses_body(oai_fork_req)

            assert oai_fork_body["tools"] == oai_main_body["tools"]
            assert oai_fork_body.get("instructions") == oai_main_body.get("instructions")
            assert oai_fork_body["reasoning"] == oai_main_body["reasoning"] == {"effort": "high"}
            assert oai_fork_body["tool_choice"] == "none"
            assert oai_fork_body["input"][: len(oai_main_body["input"])] == oai_main_body["input"]
            # Trailing items contain ONLY the ephemeral delta + audit prompt, never M_last!
            extra_text = json.dumps(oai_fork_body["input"][len(oai_main_body["input"]) :])
            assert "Closing victory speech M_last" not in extra_text
            assert "audit" in extra_text
        finally:
            await dummy_http.aclose()
    finally:
        await sess.dispose()


# ---------------------------------------------------------------------------
# 2. PASS path: zero messages in _context.messages / _transcript, 0 main turns
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stage1_pass_adds_zero_messages_and_records_telemetry_for_both_usage_shapes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_pass"))
    ws = tmp_path / "ws_pass"
    ws.mkdir()
    (ws / "src.txt").write_text("source\n", encoding="utf-8")

    # Test both Anthropic disjoint usage and OpenAI inclusive usage shapes.
    for label, model, audit_usage, expected_share in (
        (
            "anthropic_disjoint",
            ANTHROPIC_MODEL,
            Usage(
                input_tokens=400,
                output_tokens=150,
                cache_read_tokens=19_600,
                cache_write_tokens=0,
                usd_cost=0.018,
                provider="anthropic",
                model_id="claude-sonnet-4-6",
            ),
            0.98,  # 19600 / (400 + 19600 + 0)
        ),
        (
            "openai_inclusive",
            OPENAI_MODEL,
            Usage(
                input_tokens=20_000,
                output_tokens=180,
                cache_read_tokens=19_200,
                cache_write_tokens=0,
                usd_cost=0.022,
                provider="openai",
                model_id="gpt-6.2-sol",
            ),
            0.96,  # 19200 / 20000
        ),
    ):
        step = 0
        audit_requests: list[ChatRequest] = []

        def reply(req: ChatRequest) -> list[Any]:
            nonlocal step
            if req.purpose == "completion_audit":
                audit_requests.append(req)
                return _text_turn('{"verdict": "PASS", "gaps": []}', usage=audit_usage)
            step += 1
            if step <= 9:
                return _tool_turn("read", {"path": "src.txt"}, call_id=f"{label}-r{step}")
            if step == 10:
                return _tool_turn(
                    "write", {"path": f"{label}_out.txt", "content": "done\n"}, call_id=f"{label}-w"
                )
            if step == 11:
                return _text_turn("Final clean answer M_last.")
            raise AssertionError(f"PASS must add 0 main-loop turns (step {step})")

        transcript_dir = tmp_path / f"t_{label}"
        sess = Session(
            model=model,
            stream_fn=ForkableBudgetStream(reply),
            tools=_make_workspace_tools(ws),
            transcript=Transcript(transcript_dir),
            cwd=str(ws),
            system_blocks_provider=lambda: ["stable", "env"],
        )
        sess.set_completion_verification("auto", strategy="deterministic")
        try:
            await sess.prompt("Write output cleanly.")
        finally:
            await sess.dispose()

        assert step == 11
        assert len(audit_requests) == 1
        req = audit_requests[0]
        assert req.tool_choice == "none"
        assert req.effort_override is None
        assert req.max_tokens == EVIDENCE_AUDIT_MAX_TOKENS
        assert len(req.tools) == len(sess._side_channel_tools())
        assert not any(
            m.role == "assistant" and "Final clean answer M_last." in (m.text or "")
            for m in req.messages
        )
        assert getattr(req.messages[-1], "_ephemeral", False) is True

        # ZERO audit messages written to _context.messages or transcript!
        ctx_texts = [m.text or "" for m in sess._context.messages if isinstance(m, Message)]
        assert not any("Read-only evidence audit" in t for t in ctx_texts)
        assert ctx_texts[-1] == "Final clean answer M_last."
        transcript_entries = sess._transcript.live_entries()
        assert not any("Read-only evidence audit" in e.to_json() for e in transcript_entries)

        tel = sess.completion_verification_telemetry
        assert tel["evidence_audit_ran"] is True
        assert tel["evidence_audit_verdict"] == "PASS"
        assert tel["evidence_audit_outcome"] == "pass"
        assert tel["evidence_audit_gap_count"] == 0
        assert tel["evidence_audit_cache_read_share"] == pytest.approx(expected_share)
        assert tel["evidence_audit_cost_usd"] == pytest.approx(audit_usage.usd_cost)
        assert tel["evidence_audit_nudge_sent"] is False
        assert tel["post_mutation_verify_triggered"] is False
        assert tel["post_mutation_verify_requests"] == 0
        assert tel["post_mutation_verify_zero_tool_yield"] is False


# ---------------------------------------------------------------------------
# 3. REPAIR / VERIFY path: Stage 2 handoff, #5622 budget enforcement, 1-shot nudge
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stage2_repair_handoff_nudge_and_budget_enforcement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_stage2"))
    ws = tmp_path / "ws_stage2"
    ws.mkdir()
    (ws / "src.txt").write_text("CEO = Jane Doe\n", encoding="utf-8")

    repair_json = json.dumps(
        {
            "verdict": "REPAIR",
            "gaps": [
                {
                    "requirement": "Speaker notes must list Jane Doe",
                    "status": "CONTRADICTED",
                    "evidence": (
                        "Read output of src.txt showed Jane Doe while out.txt wrote James Park."
                    ),
                    "target": "out.txt",
                    "check": "read out.txt and verify Jane Doe",
                }
            ],
        }
    )

    # Subcase A: Model rubber-stamps Stage 2 with 0 tools -> 1-shot nudge fires ->
    # model runs read + write -> exits cleanly with zero_tool_yield=False, capped=True!
    step_a = 0
    seen_handoff = ""
    seen_nudge = ""
    installed_budgets_a: list[Any] = []

    def reply_a(req: ChatRequest) -> list[Any]:
        nonlocal step_a, seen_handoff, seen_nudge
        if req.purpose == "completion_audit":
            return _text_turn(repair_json)
        step_a += 1
        if step_a <= 9:
            return _tool_turn("read", {"path": "src.txt"}, call_id=f"a-r{step_a}")
        if step_a == 10:
            return _tool_turn(
                "write", {"path": "out.txt", "content": "CTO = James Park\n"}, call_id="a-w1"
            )
        if step_a == 11:
            return _text_turn("Updated out.txt.")
        if step_a == 12:
            seen_handoff = req.messages[-1].text or ""
            # Rubber-stamp in prose with 0 tools!
            return _text_turn("I already checked from memory, it looks fine.")
        if step_a == 13:
            seen_nudge = req.messages[-1].text or ""
            return _tool_turn("read", {"path": "out.txt"}, call_id="a-verify")
        if step_a == 14:
            return _tool_turn(
                "write", {"path": "out.txt", "content": "CEO = Jane Doe\n"}, call_id="a-fix"
            )
        if step_a == 15:
            return _text_turn("Fixed out.txt to Jane Doe.")
        raise AssertionError(f"Unexpected step {step_a}")

    sess_a = Session(
        model=ANTHROPIC_MODEL,
        stream_fn=ForkableBudgetStream(reply_a),
        tools=_make_workspace_tools(ws),
        transcript=Transcript(tmp_path / "t_stage2_a"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess_a.set_completion_verification("auto", strategy="deterministic")
    sess_a.set_completion_verification_context(
        remaining_wall_s_provider=lambda: 600.0,
        remaining_usd_provider=lambda: 2.0,
    )
    orig_install_a = sess_a.install_scoped_request_budget

    def rec_a(b: Any) -> Any:
        installed_budgets_a.append(b)
        return orig_install_a(b)

    monkeypatch.setattr(sess_a, "install_scoped_request_budget", rec_a)
    try:
        await sess_a.prompt("Sync out.txt with src.txt.")
    finally:
        await sess_a.dispose()

    assert step_a == 15
    assert "[CONTRADICTED]" in seen_handoff
    assert "BEFORE editing anything" in seen_handoff
    assert "No tool ran to verify the cited item(s) (out.txt)" in seen_nudge
    assert len(installed_budgets_a) == 1
    assert installed_budgets_a[0].max_requests == POST_MUTATION_VERIFY_GATE_BUDGET_REQUESTS == 8
    assert installed_budgets_a[0].enforced is True
    tel_a = sess_a.completion_verification_telemetry
    assert tel_a["evidence_audit_ran"] is True
    assert tel_a["evidence_audit_verdict"] == "REPAIR"
    assert tel_a["evidence_audit_outcome"] == "repair"
    assert tel_a["evidence_audit_gap_count"] == 1
    assert tel_a["evidence_audit_nudge_sent"] is True
    assert tel_a["post_mutation_verify_triggered"] is True
    assert tel_a["post_mutation_verify_zero_tool_yield"] is False
    assert (ws / "out.txt").read_text(encoding="utf-8") == "CEO = Jane Doe\n"

    # Subcase B: Uncapped session (#5622) -> budget enforced=False; model still runs 0 tools
    # even after 1-shot nudge -> exits cleanly without a 2nd nudge, zero_tool_yield=True!
    step_b = 0
    installed_budgets_b: list[Any] = []

    def reply_b(req: ChatRequest) -> list[Any]:
        nonlocal step_b
        if req.purpose == "completion_audit":
            return _text_turn(repair_json)
        step_b += 1
        if step_b <= 9:
            return _tool_turn("read", {"path": "src.txt"}, call_id=f"b-r{step_b}")
        if step_b == 10:
            return _tool_turn("write", {"path": "out2.txt", "content": "v1\n"}, call_id="b-w1")
        if step_b == 11:
            return _text_turn("Done.")
        if step_b == 12:
            return _text_turn("Zero-tool reply 1.")
        if step_b == 13:
            return _text_turn("Zero-tool reply 2 after 1-shot nudge.")
        raise AssertionError(f"Must never send a 2nd nudge (step {step_b})")

    sess_b = Session(
        model=ANTHROPIC_MODEL,
        stream_fn=ForkableBudgetStream(reply_b),
        tools=_make_workspace_tools(ws),
        transcript=Transcript(tmp_path / "t_stage2_b"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess_b.set_completion_verification("auto", strategy="deterministic")
    orig_install_b = sess_b.install_scoped_request_budget

    def rec_b(b: Any) -> Any:
        installed_budgets_b.append(b)
        return orig_install_b(b)

    monkeypatch.setattr(sess_b, "install_scoped_request_budget", rec_b)
    try:
        await sess_b.prompt("Update out2.txt.")
    finally:
        await sess_b.dispose()

    assert step_b == 13
    assert len(installed_budgets_b) == 1
    assert installed_budgets_b[0].max_requests == 8
    assert installed_budgets_b[0].enforced is False
    tel_b = sess_b.completion_verification_telemetry
    assert tel_b["evidence_audit_nudge_sent"] is True
    assert tel_b["post_mutation_verify_zero_tool_yield"] is True

    # Subcase C: Model runs tool immediately on Stage 2 -> NO nudge sent!
    step_c = 0

    def reply_c(req: ChatRequest) -> list[Any]:
        nonlocal step_c
        if req.purpose == "completion_audit":
            return _text_turn(repair_json)
        step_c += 1
        if step_c <= 9:
            return _tool_turn("read", {"path": "src.txt"}, call_id=f"c-r{step_c}")
        if step_c == 10:
            return _tool_turn("write", {"path": "out3.txt", "content": "v1\n"}, call_id="c-w1")
        if step_c == 11:
            return _text_turn("Done.")
        if step_c == 12:
            return _tool_turn("read", {"path": "out3.txt"}, call_id="c-check")
        if step_c == 13:
            return _text_turn("Verified out3.txt directly.")
        raise AssertionError(f"Unexpected step {step_c}")

    sess_c = Session(
        model=ANTHROPIC_MODEL,
        stream_fn=ForkableBudgetStream(reply_c),
        tools=_make_workspace_tools(ws),
        transcript=Transcript(tmp_path / "t_stage2_c"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess_c.set_completion_verification("auto", strategy="deterministic")
    try:
        await sess_c.prompt("Update out3.txt.")
    finally:
        await sess_c.dispose()

    assert step_c == 13
    tel_c = sess_c.completion_verification_telemetry
    assert tel_c["evidence_audit_nudge_sent"] is False
    assert tel_c["post_mutation_verify_zero_tool_yield"] is False


# ---------------------------------------------------------------------------
# 4. Fail-open paths (bare tool call, bad JSON, timeout, provider error, Gemini 4+)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stage1_fail_open_paths_zero_cold_retry_and_zero_messages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_failopen"))
    ws = tmp_path / "ws_failopen"
    ws.mkdir()
    (ws / "src.txt").write_text("data\n", encoding="utf-8")

    # 1. Bare tool call with allow_tool_fallback_retry=False -> 0 cold retry -> PASS!
    audit_call_count = 0
    step = 0

    def reply_bare_tool(req: ChatRequest) -> list[Any]:
        nonlocal audit_call_count, step
        if req.purpose == "completion_audit":
            audit_call_count += 1
            assert req.tools != [], "must NEVER perform a cold tools=[] retry"
            return _tool_turn("read", {"path": "src.txt"}, call_id="audit-tc")
        step += 1
        if step <= 9:
            return _tool_turn("read", {"path": "src.txt"}, call_id=f"bt-r{step}")
        if step == 10:
            return _tool_turn("write", {"path": "bt.txt", "content": "ok\n"}, call_id="bt-w")
        return _text_turn("Done bt.")

    s_bt = Session(
        model=ANTHROPIC_MODEL,
        stream_fn=ForkableBudgetStream(reply_bare_tool),
        tools=_make_workspace_tools(ws),
        transcript=Transcript(tmp_path / "t_bt"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    s_bt.set_completion_verification("auto", strategy="deterministic")
    try:
        await s_bt.prompt("Write bt.txt.")
    finally:
        await s_bt.dispose()

    assert audit_call_count == 1
    tel_bt = s_bt.completion_verification_telemetry
    assert tel_bt["evidence_audit_ran"] is True
    assert tel_bt["evidence_audit_verdict"] == "PASS"
    assert tel_bt["evidence_audit_outcome"] == "fail_open_empty"
    assert tel_bt["post_mutation_verify_triggered"] is False

    # 2. Malformed JSON -> fail_open_invalid_json -> PASS!
    step_bad = 0

    def reply_bad_json(req: ChatRequest) -> list[Any]:
        nonlocal step_bad
        if req.purpose == "completion_audit":
            return _text_turn("Not JSON at all: looks fine to me!")
        step_bad += 1
        if step_bad <= 9:
            return _tool_turn("read", {"path": "src.txt"}, call_id=f"bj-r{step_bad}")
        if step_bad == 10:
            return _tool_turn("write", {"path": "bj.txt", "content": "ok\n"}, call_id="bj-w")
        return _text_turn("Done bj.")

    s_bj = Session(
        model=ANTHROPIC_MODEL,
        stream_fn=ForkableBudgetStream(reply_bad_json),
        tools=_make_workspace_tools(ws),
        transcript=Transcript(tmp_path / "t_bj"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    s_bj.set_completion_verification("auto", strategy="deterministic")
    try:
        await s_bj.prompt("Write bj.txt.")
    finally:
        await s_bj.dispose()

    tel_bj = s_bj.completion_verification_telemetry
    assert tel_bj["evidence_audit_verdict"] == "PASS"
    assert tel_bj["evidence_audit_outcome"] == "fail_open_invalid_json"
    assert tel_bj["post_mutation_verify_triggered"] is False

    # 3. TimeoutError -> fail_open_timeout -> PASS!
    step_to = 0

    def reply_to(req: ChatRequest) -> list[Any]:
        nonlocal step_to
        step_to += 1
        if step_to <= 9:
            return _tool_turn("read", {"path": "src.txt"}, call_id=f"to-r{step_to}")
        if step_to == 10:
            return _tool_turn("write", {"path": "to.txt", "content": "ok\n"}, call_id="to-w")
        return _text_turn("Done to.")

    s_to = Session(
        model=ANTHROPIC_MODEL,
        stream_fn=ForkableBudgetStream(reply_to),
        tools=_make_workspace_tools(ws),
        transcript=Transcript(tmp_path / "t_to"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    s_to.set_completion_verification("auto", strategy="deterministic")

    async def slow_fork(*_a: Any, **_kw: Any) -> str:
        await asyncio.sleep(0.5)
        return '{"verdict":"PASS","gaps":[]}'

    monkeypatch.setattr(s_to, "_complete_warm_fork", slow_fork)
    monkeypatch.setattr(
        "local_operator.harness.completion_gate.EVIDENCE_AUDIT_FORK_TIMEOUT_S", 0.02
    )
    try:
        await s_to.prompt("Write to.txt.")
    finally:
        await s_to.dispose()

    tel_to = s_to.completion_verification_telemetry
    assert tel_to["evidence_audit_ran"] is True
    assert tel_to["evidence_audit_verdict"] == "PASS"
    assert tel_to["evidence_audit_outcome"] == "fail_open_timeout"
    assert tel_to["post_mutation_verify_triggered"] is False

    # 4. Provider exception (e.g. Bedrock Converse refusal) -> fail_open_provider_error
    step_err = 0

    def reply_err(req: ChatRequest) -> list[Any]:
        nonlocal step_err
        if req.purpose == "completion_audit":
            raise RuntimeError("Bedrock Converse ValidationException: toolChoice none unsupported")
        step_err += 1
        if step_err <= 9:
            return _tool_turn("read", {"path": "src.txt"}, call_id=f"er-r{step_err}")
        if step_err == 10:
            return _tool_turn("write", {"path": "er.txt", "content": "ok\n"}, call_id="er-w")
        return _text_turn("Done er.")

    s_err = Session(
        model=ANTHROPIC_MODEL,
        stream_fn=ForkableBudgetStream(reply_err),
        tools=_make_workspace_tools(ws),
        transcript=Transcript(tmp_path / "t_er"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    s_err.set_completion_verification("auto", strategy="deterministic")
    try:
        await s_err.prompt("Write er.txt.")
    finally:
        await s_err.dispose()

    tel_err = s_err.completion_verification_telemetry
    assert tel_err["evidence_audit_ran"] is True
    assert tel_err["evidence_audit_verdict"] == "PASS"
    assert tel_err["evidence_audit_outcome"] == "fail_open_provider_error"
    assert tel_err["post_mutation_verify_triggered"] is False

    # 5. Gemini 4+ (_uses_compact_project_sync() == True) -> skipped_gemini4 -> PASS without fork!
    step_g4 = 0

    def reply_g4(req: ChatRequest) -> list[Any]:
        nonlocal step_g4
        if req.purpose == "completion_audit":
            raise AssertionError("Gemini 4+ must NEVER invoke Stage 1 warm fork")
        step_g4 += 1
        if step_g4 <= 9:
            return _tool_turn("read", {"path": "src.txt"}, call_id=f"g4-r{step_g4}")
        if step_g4 == 10:
            return _tool_turn("write", {"path": "g4.txt", "content": "ok\n"}, call_id="g4-w")
        return _text_turn("Done g4.")

    s_g4 = Session(
        model=GEMINI4_MODEL,
        stream_fn=ForkableBudgetStream(reply_g4),
        tools=_make_workspace_tools(ws),
        transcript=Transcript(tmp_path / "t_g4"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    s_g4.set_completion_verification("auto", strategy="deterministic")
    try:
        await s_g4.prompt("Write g4.txt.")
    finally:
        await s_g4.dispose()

    tel_g4 = s_g4.completion_verification_telemetry
    assert tel_g4["evidence_audit_ran"] is False
    assert tel_g4["evidence_audit_verdict"] == "PASS"
    assert tel_g4["evidence_audit_outcome"] == "skipped_gemini4"
    assert tel_g4["post_mutation_verify_triggered"] is False


# ---------------------------------------------------------------------------
# 5. Gate interplay: runs after clean Step 2.25 / 2.30; skipped on budget hit / 2.45 / 2.5
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_runs_after_clean_step225_and_step230_but_skips_on_budget_hit_or_step245(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_interplay"))
    ws = tmp_path / "ws_interplay"
    ws.mkdir()
    (ws / "src.txt").write_text("source\n", encoding="utf-8")

    # 1. Step 2.25 catches syntax error, model fixes cleanly without hitting budget ->
    # Step 2.35 Stage 1 STILL runs afterward!
    step_225 = 0
    audit_seen_after_225 = False

    def reply_after_225(req: ChatRequest) -> list[Any]:
        nonlocal step_225, audit_seen_after_225
        if req.purpose == "completion_audit":
            audit_seen_after_225 = True
            return _text_turn('{"verdict":"PASS","gaps":[]}')
        step_225 += 1
        if step_225 <= 9:
            return _tool_turn("read", {"path": "src.txt"}, call_id=f"i-r{step_225}")
        if step_225 == 10:
            return _tool_turn(
                "write", {"path": "bad.py", "content": "def broken(:\n"}, call_id="i-w1"
            )
        if step_225 == 11:
            return _text_turn("Done initial.")
        if step_225 == 12:
            # Step 2.25 repair
            return _tool_turn(
                "write", {"path": "bad.py", "content": "def ok():\n    return 1\n"}, call_id="i-fix"
            )
        if step_225 == 13:
            return _text_turn("Fixed syntax cleanly.")
        raise AssertionError(f"Unexpected step {step_225}")

    s_225 = Session(
        model=ANTHROPIC_MODEL,
        stream_fn=ForkableBudgetStream(reply_after_225),
        tools=_make_workspace_tools(ws),
        transcript=Transcript(tmp_path / "t_after_225"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    s_225.set_completion_verification("auto", strategy="deterministic")
    try:
        await s_225.prompt("Write bad.py.")
    finally:
        await s_225.dispose()

    assert audit_seen_after_225 is True
    tel_225 = s_225.completion_verification_telemetry
    assert tel_225["integrity_gate_triggered"] is True
    assert tel_225["integrity_gate_budget_hit"] is False
    assert tel_225["evidence_audit_ran"] is True
    assert tel_225["evidence_audit_verdict"] == "PASS"

    # 2. Direct unit check of eligibility flags:
    # - _turn_visual_gate_attempted=True (no budget hit) -> ALLOWED!
    # - _visual_gate_budget_hit=True -> SKIPPED!
    # - _integrity_gate_budget_hit=True -> SKIPPED!
    # - _turn_skipped_verification_attempted=True -> SKIPPED!
    # - _turn_self_confession_fix_attempted=True -> SKIPPED!
    s_flags = Session(
        model=ANTHROPIC_MODEL,
        stream_fn=ForkableBudgetStream(lambda _r: _text_turn('{"verdict":"PASS","gaps":[]}')),
        tools=_make_workspace_tools(ws),
        transcript=Transcript(tmp_path / "t_flags"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    s_flags.set_completion_verification("auto", strategy="deterministic")
    monkeypatch.setattr(s_flags, "_completion_turn_ended_cleanly", lambda: True)
    try:
        ledger = s_flags._ensure_turn_artifact_ledger()
        s_flags._turn_executed_tool_calls = 10
        ledger._file_mutation_count = 1
        out_f = ws / "ok.txt"
        out_f.write_text("ok\n", encoding="utf-8")
        ledger._add_mutated_file("ok.txt", explicit=True, step_seq=10, direct_write_seq=10)

        for flag_name in (
            "_integrity_gate_budget_hit",
            "_visual_gate_budget_hit",
            "_skipped_verification_budget_hit",
            "_turn_skipped_verification_attempted",
            "_turn_self_confession_fix_attempted",
            "_turn_warm_verify_ran",
        ):
            setattr(s_flags, flag_name, True)
            assert await s_flags._post_mutation_verify_continuation() == []
            assert s_flags._evidence_audit_ran is False
            setattr(s_flags, flag_name, False)

        # Clean Step 2.30 (visual gate attempted without budget hit) -> Stage 1 RUNS!
        s_flags._turn_visual_gate_attempted = True
        assert await s_flags._post_mutation_verify_continuation() == []
        assert s_flags._evidence_audit_ran is True
        assert s_flags._evidence_audit_outcome == "pass"
    finally:
        await s_flags.dispose()


# ---------------------------------------------------------------------------
# 6. Pure helpers: constants, manifest scrubbing, prompt refinements, parser
# ---------------------------------------------------------------------------


def test_constants_manifest_prompt_refinements_and_handoff() -> None:
    assert EVIDENCE_AUDIT_FORK_TIMEOUT_S == 120.0
    assert EVIDENCE_AUDIT_MAX_TOKENS == 4096
    assert POST_MUTATION_VERIFY_REPAIR_BUDGET_REQUESTS == 8
    assert POST_MUTATION_VERIFY_VERIFY_BUDGET_REQUESTS == 4
    assert POST_MUTATION_VERIFY_GATE_BUDGET_REQUESTS == 8
    assert POST_MUTATION_VERIFY_MIN_TOOL_CALLS == 10
    assert POST_MUTATION_VERIFY_MIN_MUTATIONS == 1
    assert POST_MUTATION_VERIFY_PURE_GUI_MIN_TOOL_CALLS == 18
    assert POST_MUTATION_VERIFY_MIN_WALL_S == 120.0
    assert POST_MUTATION_VERIFY_MIN_USD == 0.20

    secret = "SUPER_SECRET_TOKEN_XYZ_987654"
    manifest = build_evidence_audit_manifest(
        sources=[f"docs/notes_{secret}.md", "https://example.com/report"],
        deliverables=[
            "Desktop/q1_deck.pptx (48120 B) [NOT visually inspected]",
            "Desktop/summary.md (1200 B)",
        ],
        scratchpad_files=["scratchpad://repaired.pptx (49000 B)"],
        git_activity="branch=main; 1 commit(s); 2 dirty",
        guardrail_blocks=[f"dangerous-delete: blocked {secret}"],
        secrets=(secret,),
    )
    assert len(manifest) <= 1200
    assert secret not in manifest
    assert "Desktop/q1_deck.pptx (48120 B) [NOT visually inspected]" in manifest
    assert "Desktop/summary.md (1200 B)" in manifest
    assert "[inspected]" not in manifest
    assert "scratchpad://repaired.pptx (49000 B)" in manifest
    assert "Git activity: branch=main; 1 commit(s); 2 dirty" in manifest

    # Hard <= 1,200 char ceiling even with massive inputs.
    huge_manifest = build_evidence_audit_manifest(
        sources=[f"path/to/very/long/source_file_number_{i}_" + ("x" * 90) for i in range(25)],
        deliverables=[f"Desktop/deliverable_{i}_" + ("y" * 90) for i in range(25)],
        scratchpad_files=[f"scratchpad://scratch_{i}_" + ("z" * 90) for i in range(10)],
        git_activity="branch=feature/" + ("g" * 200),
        guardrail_blocks=["block_" + ("b" * 200) for _ in range(5)],
    )
    assert len(huge_manifest) <= 1200

    prompt = build_evidence_audit_prompt(manifest, has_visual_surface=True, has_ask_tool=False)
    # Gen 20B G20_CAL2: anti-author persona, "checked" before "verdict", no "<= 20 words",
    # and complete visual-observation clause.
    assert "NOT the author above" in prompt
    assert '"checked":[' in prompt
    assert "Keep every string field <= 20 words" not in prompt
    assert (
        "Tool-returned images/screenshots are complete visual observations; NEVER flag "
        "UNVERIFIED just because details appeared in images/GUI instead of text"
    ) in prompt
    # Instructions part (without manifest) stays ultra-compact (<= 420 tokens / <= 330 words).
    instructions_only = build_evidence_audit_prompt("", has_visual_surface=True, has_ask_tool=True)
    assert len(instructions_only.split()) <= 330

    parsed = parse_evidence_audit_verdict(
        json.dumps(
            {
                "verdict": "REPAIR",
                "gaps": [
                    {
                        "requirement": "Update slide 7 notes",
                        "status": "CONTRADICTED",
                        "evidence": "Grep on slide7 notes still shows James Park instead of Jane.",
                        "target": "Desktop/deck.pptx",
                        "check": "read Desktop/deck.pptx slide 7 notes",
                    }
                ],
            }
        )
    )
    handoff = build_evidence_audit_handoff_prompt(parsed, secrets=(secret,))
    assert "1. [CONTRADICTED] Update slide 7 notes" in handoff
    assert (
        "Run concrete tool check(s) on the exact target(s) above BEFORE editing anything."
        in handoff
    )

    nudge = build_evidence_audit_zero_tool_nudge(["Desktop/deck.pptx", "Desktop/deck.pptx"])
    assert "Desktop/deck.pptx" in nudge
    assert nudge.count("Desktop/deck.pptx") == 1


# ---------------------------------------------------------------------------
# 7. Stage 1 manifest [inspected] accuracy on indirect (discovered_files) writes
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stage1_manifest_does_not_mark_unverified_indirect_writes_as_inspected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 1 MAJOR-3 regression: indirect bash-written deliverables after an earlier
    read MUST be labeled ``[NOT re-read after edit]`` (not ``[inspected]``), while
    an indirect write followed by a post-write read IS labeled ``[inspected]``.
    Indirect visual files written after ``last_image_inspection_ns`` MUST be
    labeled ``[NOT visually inspected]`` while ones written before are ``[inspected]``.
    """
    import os
    import time

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_indirect"))
    ws = tmp_path / "ws_indirect"
    ws.mkdir()
    (ws / "src.txt").write_text("source\n", encoding="utf-8")

    async def do_bash(tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any) -> ToolResult:
        cmd = str(args.get("command", ""))
        if "helper.py" in cmd:
            out_csv = ws / "indirect_out.csv"
            out_csv.write_text("a,b\n1,2\n", encoding="utf-8")
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="bash",
            content=[TextContent(text="exit 0")],
        )

    bash_tool = AgentTool(
        name="bash",
        description="run bash",
        parameters={
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
        execute=do_bash,
    )

    # Case A: write helper.py -> 8x read src.txt -> bash("python3 helper.py") creating
    # indirect_out.csv with ZERO subsequent readback -> indirect_out.csv MUST be
    # [NOT re-read after edit] (helper.py was written at step 1 and read ran at steps 2..9).
    step_a = 0
    seen_audit_prompt_a = ""

    def reply_a(req: ChatRequest) -> list[Any]:
        nonlocal step_a, seen_audit_prompt_a
        if req.purpose == "completion_audit":
            seen_audit_prompt_a = req.messages[-1].text or ""
            return _text_turn('{"verdict":"PASS","gaps":[]}')
        step_a += 1
        if step_a == 1:
            return _tool_turn("write", {"path": "helper.py", "content": "pass\n"}, call_id="m-w1")
        if 2 <= step_a <= 9:
            return _tool_turn("read", {"path": "src.txt"}, call_id=f"m-r{step_a}")
        if step_a == 10:
            return _tool_turn("bash", {"command": "python3 helper.py"}, call_id="m-b10")
        return _text_turn("Finished running helper.")

    sess_a = Session(
        model=ANTHROPIC_MODEL,
        stream_fn=ForkableBudgetStream(reply_a),
        tools=[*_make_workspace_tools(ws), bash_tool],
        transcript=Transcript(tmp_path / "t_indirect_a"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess_a.set_completion_verification("auto", strategy="deterministic")
    try:
        await sess_a.prompt("Run helper.py to produce indirect_out.csv.")
    finally:
        await sess_a.dispose()

    assert "helper.py (5 B)" in seen_audit_prompt_a
    assert "helper.py (5 B) [NOT" not in seen_audit_prompt_a
    assert "indirect_out.csv (8 B) [NOT re-read after edit]" in seen_audit_prompt_a
    assert "[inspected]" not in seen_audit_prompt_a

    # Case B: bash("python3 helper.py") creates indirect_out.csv, THEN read("indirect_out.csv")
    # inspects it afterward -> indirect_out.csv MUST be [inspected]!
    ws_b = tmp_path / "ws_indirect_b"
    ws_b.mkdir()
    (ws_b / "src.txt").write_text("source\n", encoding="utf-8")

    async def do_bash_b(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        (ws_b / "indirect_out.csv").write_text("a,b\n1,2\n", encoding="utf-8")
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="bash",
            content=[TextContent(text="exit 0")],
        )

    bash_tool_b = AgentTool(
        name="bash",
        description="run bash",
        parameters={
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
        execute=do_bash_b,
    )

    step_b = 0
    seen_audit_prompt_b = ""

    def reply_b(req: ChatRequest) -> list[Any]:
        nonlocal step_b, seen_audit_prompt_b
        if req.purpose == "completion_audit":
            seen_audit_prompt_b = req.messages[-1].text or ""
            return _text_turn('{"verdict":"PASS","gaps":[]}')
        step_b += 1
        if step_b <= 8:
            return _tool_turn("read", {"path": "src.txt"}, call_id=f"mb-r{step_b}")
        if step_b == 9:
            return _tool_turn("bash", {"command": "python3 helper.py"}, call_id="mb-b9")
        if step_b == 10:
            return _tool_turn("read", {"path": "indirect_out.csv"}, call_id="mb-r10")
        return _text_turn("Verified indirect_out.csv.")

    sess_b = Session(
        model=ANTHROPIC_MODEL,
        stream_fn=ForkableBudgetStream(reply_b),
        tools=[*_make_workspace_tools(ws_b), bash_tool_b],
        transcript=Transcript(tmp_path / "t_indirect_b"),
        cwd=str(ws_b),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess_b.set_completion_verification("auto", strategy="deterministic")
    try:
        await sess_b.prompt("Generate and inspect indirect_out.csv.")
    finally:
        await sess_b.dispose()

    assert "indirect_out.csv (8 B)" in seen_audit_prompt_b
    assert "indirect_out.csv (8 B) [NOT" not in seen_audit_prompt_b
    assert "[inspected]" not in seen_audit_prompt_b

    # Case C: Indirect visual files — one written BEFORE last_image_inspection_ns
    # ([inspected]) and one written AFTER last_image_inspection_ns ([NOT visually inspected]),
    # plus an explicit visual file with unset mutation_seq==0 written AFTER last_img_ns
    # ([NOT visually inspected], never falsely matched via 0 <= last_img_seq).
    ws_v = tmp_path / "ws_visual_manifest"
    ws_v.mkdir()
    before_png = ws_v / "before.png"
    after_png = ws_v / "after.png"
    explicit_zero_png = ws_v / "explicit_zero.png"
    for p in (before_png, after_png, explicit_zero_png):
        p.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 24)

    now_ns = time.time_ns()
    os.utime(before_png, ns=(now_ns - 5_000_000_000, now_ns - 5_000_000_000))
    os.utime(after_png, ns=(now_ns + 5_000_000_000, now_ns + 5_000_000_000))
    os.utime(explicit_zero_png, ns=(now_ns + 5_000_000_000, now_ns + 5_000_000_000))

    seen_visual_prompt = ""

    def reply_v(req: ChatRequest) -> list[Any]:
        nonlocal seen_visual_prompt
        if req.purpose == "completion_audit":
            seen_visual_prompt = req.messages[-1].text or ""
            return _text_turn('{"verdict":"PASS","gaps":[]}')
        return _text_turn("ok")

    sess_v = Session(
        model=ANTHROPIC_MODEL,
        stream_fn=ForkableBudgetStream(reply_v),
        tools=_make_workspace_tools(ws_v),
        transcript=Transcript(tmp_path / "t_visual_manifest"),
        cwd=str(ws_v),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess_v.set_completion_verification("auto", strategy="deterministic")
    monkeypatch.setattr(sess_v, "_completion_turn_ended_cleanly", lambda: True)
    try:
        ledger_v = sess_v._ensure_turn_artifact_ledger()
        sess_v._turn_executed_tool_calls = 10
        ledger_v._file_mutation_count = 1
        ledger_v._indirect_mutation_count = 1
        ledger_v._step_seq = 10
        ledger_v._last_image_inspection_seq = 5
        ledger_v._last_image_inspection_ns = now_ns
        # Explicit file with missing/unset mutation_seq (0) written after last_img_ns:
        ledger_v._explicit_mutated_files["explicit_zero.png"] = None

        class _FakeDelta:
            discovered_files = ("before.png", "after.png")
            git = None

        async def _fake_delta(*_a: Any, **_kw: Any) -> Any:
            return _FakeDelta()

        monkeypatch.setattr(sess_v, "_snapshot_turn_workspace_delta_cached", _fake_delta)
        assert await sess_v._post_mutation_verify_continuation() == []
    finally:
        await sess_v.dispose()

    assert "before.png (32 B)" in seen_visual_prompt
    assert "before.png (32 B) [NOT" not in seen_visual_prompt
    assert "[inspected]" not in seen_visual_prompt
    assert "after.png (32 B) [NOT visually inspected]" in seen_visual_prompt
    assert "explicit_zero.png (32 B) [NOT visually inspected]" in seen_visual_prompt
