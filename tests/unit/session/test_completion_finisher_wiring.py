"""Integration & unit tests for Gen 13 PR 3 Independent Finisher wiring.

Exercises real ``Session`` + ``AgentLoop`` + ``run_subagent`` paths covering:
1. Default ``strategy="finisher"`` on unattended sessions (``verify_and_fix`` mode):
   direct deliverable mutation + post-edit re-verification -> ONE synthetic assistant
   update via ``get_terminal_assistant_message`` (``QA_FINISHER_UPDATE_PAYLOAD_KEY``,
   ``usage=None``), zero extra warm-parent turns, and clean Turn-2 merge on the wire.
2. ``verified_clean``, ``inconclusive``, and ``blocked_irreversible`` outcomes
   (including ``irreversible_signals_detected`` prompt constraints).
3. Dynamic ``finisher_ceiling`` preserving parent native + enabled MCP tools while
   excluding ``FINISHER_EXCLUDED_TOOLS``, enforcing ``restricted=True`` (no new MCP
   server activation), and inheriting ``confinement_root`` and ``bridge_latched``.
4. Interactive approval safety (``_can_run_unattended_finisher``): manual-approval
   sessions automatically degrade to ``audit_only`` (``readonly_shell=True``,
   ``FINISHER_AUDIT_ONLY_ALLOWED_TOOLS`` ceiling), never pop approval prompts,
   return ONE warm challenge on ``outcome="needs_fix"``, and hard-latch at 1 round.
5. ``_loop_surface_tool_gate`` wired into ``LoopConfig.tool_gate``: refuses late
   mutating calls BEFORE ``ask_approval``, guardrails, and ``post_tool_hooks``.
6. Gate 3 visual deliverable rule: ``initial_images`` desktop screenshot never
   satisfies ``state.saw_image`` when ``has_local_visual_deliverables=True``.
7. Effort cap (never ``"xhigh"``), ``strategy="critic"`` instant rollback, and
   ``automation_pipeline`` hard invariance (zero aux usage, 1:1 receipts, zero scans).
"""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from local_operator import sdk
from local_operator.harness.artifact_ledger import ExecutionArtifactLedger
from local_operator.harness.finisher import (
    FINISH_QA_TOOL_NAME,
    FINISHER_AUDIT_ONLY_ALLOWED_TOOLS,
    FINISHER_EXCLUDED_TOOLS,
    FINISHER_ROLE,
    FinisherLimits,
    FinisherState,
    build_finish_qa_tool,
    build_finisher_on_assistant_message,
    build_finisher_on_tool_result,
    build_finisher_tool_gate,
)
from local_operator.harness.render import QA_FINISHER_UPDATE_PAYLOAD_KEY
from local_operator.harness.subagent import MCP_DENIED_ATTR, ChildSurface, run_subagent
from local_operator.harness.types import (
    AgentEndEvent,
    AgentTool,
    ChatRequest,
    ImageContent,
    Message,
    MessageEndEvent,
    MessageStartEvent,
    ModelSpec,
    TextContent,
    ToolResult,
    TurnEndEvent,
)
from local_operator.session.session import Session
from local_operator.session.spec import ApprovalPolicy, SessionSpec
from local_operator.session.transcript import Transcript
from local_operator.tools.builtin import TODO_STORE
from tests.unit.session.test_completion_verification_wiring import (
    _make_workspace_tools,
    _ScopedTreeStream,
    _usage_text_turn,
    _usage_tool_turn,
)
from tests.unit.session.test_launch_subagent import MODEL
from tests.unit.session.test_verify_completion import config_dir as _config_dir
from tests.unit.session.test_verify_completion import first_user_text, tool_turn

config_dir = _config_dir


@pytest.fixture(autouse=True)
def _clean_todo_store() -> Any:
    TODO_STORE.clear()
    yield
    TODO_STORE.clear()


def _png_bytes(
    width: int = 32, height: int = 24, color: tuple[int, int, int] = (20, 120, 200)
) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def _is_finisher_request(request: ChatRequest) -> bool:
    """Identify child LLM requests belonging to the Independent Finisher."""
    system_blob = "\n".join(request.system_blocks or ())
    return (
        "INDEPENDENT QA & Fix Finisher" in system_blob
        or "INDEPENDENT read-only QA Auditor" in system_blob
        or any(tool.name == FINISH_QA_TOOL_NAME for tool in (request.tools or ()))
    )


def _tool_result_texts(request: ChatRequest) -> list[str]:
    return [m.text or "" for m in request.messages if m.role in ("tool", "toolResult")]


def _make_finisher_session(
    sess_dir: Path,
    stream: _ScopedTreeStream,
    *,
    tools: list[AgentTool],
    cwd: Path,
    yolo: bool = True,
    request_approval: Any = None,
    model: ModelSpec | None = None,
    confinement_root: str | None = None,
) -> Session:
    return Session(
        model=model or MODEL,
        stream_fn=stream,
        tools=tools,
        transcript=Transcript(sess_dir),
        cwd=str(cwd),
        yolo=yolo,
        request_approval=request_approval,
        confinement_root=confinement_root,
        system_blocks_provider=lambda: ["stable"],
    )


# ---------------------------------------------------------------------------
# 1. Default Finisher verify_and_fix -> direct fix + synthetic update + Turn 2 merge
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_default_finisher_verify_and_fix_direct_mutation_synthetic_update_and_turn2_merge(
    tmp_path: Path, config_dir: Path
) -> None:
    del config_dir
    workspace = tmp_path / "ws_fix"
    workspace.mkdir()

    parent_calls: list[ChatRequest] = []
    finisher_calls: list[ChatRequest] = []
    finisher_step = 0
    parent_step = 0

    def reply(request: ChatRequest) -> list[Any]:
        nonlocal finisher_step, parent_step
        if _is_finisher_request(request):
            finisher_calls.append(request)
            finisher_step += 1
            if finisher_step == 1:
                return tool_turn("read", {"path": str(workspace / "report.txt")})
            if finisher_step == 2:
                return tool_turn(
                    "write",
                    {"path": str(workspace / "report.txt"), "content": "total=42\n"},
                )
            if finisher_step == 3:
                return tool_turn("read", {"path": str(workspace / "report.txt")})
            return tool_turn(
                FINISH_QA_TOOL_NAME,
                {
                    "outcome": "fixed",
                    "checks_run": ["Read report.txt and verified total=42 after surgical fix"],
                    "defects_fixed": ["Corrected total in report.txt from 40 to 42"],
                    "updated_final_response": (
                        "QA Finisher verified and corrected report.txt: total is now 42."
                    ),
                },
            )

        parent_calls.append(request)
        parent_step += 1
        if parent_step == 1:
            return _usage_tool_turn(
                "write", {"path": "report.txt", "content": "total=40\n"}, call_id="p-1"
            )
        if parent_step == 2:
            return _usage_tool_turn(
                "write", {"path": "notes.txt", "content": "draft\n"}, call_id="p-2"
            )
        if parent_step == 3:
            return _usage_tool_turn("read", {"path": "notes.txt"}, call_id="p-3")
        if parent_step == 4:
            return _usage_tool_turn("read", {"path": "report.txt"}, call_id="p-4")
        if parent_step == 5:
            return _usage_text_turn("Finished creating report.txt with total=42.")
        # Turn 2 reply:
        return _usage_text_turn("Turn 2 summary complete.")

    stream = _ScopedTreeStream(reply)
    session = _make_finisher_session(
        tmp_path / "sess_fix",
        stream,
        tools=_make_workspace_tools(workspace),
        cwd=workspace,
        yolo=True,
    )
    assert session.completion_verification_strategy == "finisher"
    session.set_completion_verification("auto")

    events: list[Any] = []
    session.subscribe(events.append)
    try:
        await session.prompt("Write report.txt with total=42.")
        assert parent_step == 5, "Finisher fixed outcome must spend ZERO extra parent LLM turns"
        assert finisher_step == 4, "Finisher should stop cleanly via stop_when after finish_qa"
        assert (workspace / "report.txt").read_text(encoding="utf-8") == "total=42\n"

        # Anti-anchoring prompt order & tool ceiling checks on Finisher child.
        prompt0 = first_user_text(finisher_calls[0])
        assert prompt0.index("## Verbatim User Request") < prompt0.index(
            "## Ground-Truth Execution Manifest & Raw Source Leads"
        )
        assert prompt0.index(
            "## Ground-Truth Execution Manifest & Raw Source Leads"
        ) < prompt0.index("## UNTRUSTED WORKER CLAIM")
        finisher_tool_names = {t.name for t in (finisher_calls[0].tools or ())}
        assert {"read", "write", FINISH_QA_TOOL_NAME} <= finisher_tool_names
        assert not (finisher_tool_names & FINISHER_EXCLUDED_TOOLS)

        # Exactly ONE AgentEndEvent for Turn 1, and ONE synthetic assistant update
        # stamped with QA_FINISHER_UPDATE_PAYLOAD_KEY and usage=None.
        turn1_agent_ends = [ev for ev in events if isinstance(ev, AgentEndEvent)]
        assert len(turn1_agent_ends) == 1
        synthetic_ends = [
            ev
            for ev in events
            if isinstance(ev, MessageEndEvent)
            and isinstance(ev.message, Message)
            and isinstance(ev.message.provider_payload, dict)
            and ev.message.provider_payload.get(QA_FINISHER_UPDATE_PAYLOAD_KEY) is True
        ]
        synthetic_starts = [
            ev
            for ev in events
            if isinstance(ev, MessageStartEvent)
            and isinstance(ev.message, Message)
            and isinstance(ev.message.provider_payload, dict)
            and ev.message.provider_payload.get(QA_FINISHER_UPDATE_PAYLOAD_KEY) is True
        ]
        assert len(synthetic_starts) == 1
        assert len(synthetic_ends) == 1
        synth_msg = synthetic_ends[0].message
        assert isinstance(synth_msg, Message)
        assert synth_msg.usage is None
        assert "total is now 42" in synth_msg.text

        tel = session.completion_verification_telemetry
        assert tel["strategy"] == "finisher"
        assert tel["triggered"] is True
        assert tel["finisher_outcome"] == "fixed"
        assert tel["finisher_mode"] == "verify_and_fix"
        assert tel["finisher_mutated"] is True
        assert tel["finisher_defects_fixed"] == ["Corrected total in report.txt from 40 to 42"]
        assert tel["finisher_requests"] == 4
        assert tel["finisher_tool_calls"] == 3
        assert tel["finisher_mutating_tool_calls"] == 1
        assert tel["finisher_ended_by"] == "finish_qa"
        assert tel["finisher_unverified_post_mutation"] is False
        assert tel["verdicts"] == []

        # Turn 2: verify prompt serialization merges the synthetic update into
        # the preceding tool-less assistant message (no consecutive assistant turns!).
        await session.prompt("Summarize what changed.")
        turn2_req = parent_calls[-1]
        roles = [m.role for m in turn2_req.messages]
        for prev_role, next_role in zip(roles, roles[1:]):
            assert not (
                prev_role == "assistant" and next_role == "assistant"
            ), f"Consecutive assistant messages leaked onto wire: {roles}"
        merged_assistants = [
            m for m in turn2_req.messages if m.role == "assistant" and not m.tool_calls
        ]
        assert merged_assistants
        assert "Finished creating report.txt with total=42." in merged_assistants[-1].text
        assert "total is now 42" in merged_assistants[-1].text
    finally:
        await session.dispose()


# ---------------------------------------------------------------------------
# 2. verified_clean, inconclusive, and blocked_irreversible outcomes
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["verified_clean", "inconclusive", "blocked_irreversible"])
async def test_finisher_clean_inconclusive_and_blocked_irreversible_handoff(
    tmp_path: Path, config_dir: Path, scenario: str
) -> None:
    del config_dir
    workspace = tmp_path / f"ws_{scenario}"
    workspace.mkdir()

    finisher_prompts: list[str] = []
    finisher_step = 0
    parent_step = 0

    def reply(request: ChatRequest) -> list[Any]:
        nonlocal finisher_step, parent_step
        if _is_finisher_request(request):
            if finisher_step == 0:
                finisher_prompts.append(first_user_text(request))
            finisher_step += 1
            if finisher_step == 1:
                return tool_turn("read", {"path": str(workspace / "out.txt")})
            if scenario == "verified_clean":
                return tool_turn(
                    FINISH_QA_TOOL_NAME,
                    {
                        "outcome": "verified_clean",
                        "checks_run": ["Read out.txt and confirmed exact match"],
                    },
                )
            if scenario == "blocked_irreversible":
                return tool_turn(
                    FINISH_QA_TOOL_NAME,
                    {
                        "outcome": "blocked_irreversible",
                        "checks_run": ["Verified existing confirmation receipt #9912"],
                        "unfixed_risks": [
                            "Order #9912 already confirmed; avoided duplicate submission."
                        ],
                        "updated_final_response": (
                            "Order #9912 is already confirmed; no duplicate purchase was placed."
                        ),
                    },
                )
            # inconclusive: exits with plain prose without calling finish_qa.
            return _usage_text_turn("Could not determine final state.")

        parent_step += 1
        if parent_step == 1:
            return _usage_tool_turn(
                "write", {"path": "out.txt", "content": "receipt #9912\n"}, call_id="p-1"
            )
        if parent_step == 2:
            return _usage_tool_turn(
                "write", {"path": "log.txt", "content": "confirmed\n"}, call_id="p-2"
            )
        if scenario == "blocked_irreversible":
            return _usage_text_turn("Purchase completed with confirmation number #9912.")
        return _usage_text_turn("All outputs created cleanly.")

    stream = _ScopedTreeStream(reply)
    session = _make_finisher_session(
        tmp_path / f"sess_{scenario}",
        stream,
        tools=_make_workspace_tools(workspace),
        cwd=workspace,
        yolo=True,
    )
    session.set_completion_verification("on")

    events: list[Any] = []
    session.subscribe(events.append)
    try:
        user_prompt = (
            "Purchase the ticket and save the confirmation receipt to out.txt."
            if scenario == "blocked_irreversible"
            else "Write out.txt cleanly."
        )
        await session.prompt(user_prompt)
    finally:
        await session.dispose()

    assert parent_step == 3, "Zero extra warm-parent turns across all three outcomes"
    synthetic_ends = [
        ev
        for ev in events
        if isinstance(ev, MessageEndEvent)
        and isinstance(ev.message, Message)
        and isinstance(ev.message.provider_payload, dict)
        and ev.message.provider_payload.get(QA_FINISHER_UPDATE_PAYLOAD_KEY) is True
    ]
    tel = session.completion_verification_telemetry
    assert tel["triggered"] is True
    assert tel["finisher_mutated"] is False
    if scenario == "verified_clean":
        assert synthetic_ends == []
        assert tel["finisher_outcome"] == "verified_clean"
        assert tel["finisher_ended_by"] == "finish_qa"
    elif scenario == "inconclusive":
        assert synthetic_ends == []
        assert tel["finisher_outcome"] == "inconclusive"
        assert tel["finisher_ended_by"] == "no_finish_qa"
    else:
        assert len(synthetic_ends) == 1
        assert isinstance(synthetic_ends[0].message, Message)
        assert synthetic_ends[0].message.usage is None
        assert "#9912" in synthetic_ends[0].message.text
        assert tel["finisher_outcome"] == "blocked_irreversible"
        assert "Irreversible-action signals detected" in finisher_prompts[0]


# ---------------------------------------------------------------------------
# 3. Dynamic ceiling + inherited MCP + restricted=True + confinement & bridge taint
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_finisher_inherits_mcp_blocks_new_activation_and_preserves_confinement_and_taint(
    tmp_path: Path, config_dir: Path
) -> None:
    del config_dir
    workspace = tmp_path / "ws_mcp"
    workspace.mkdir()

    desktop_action_calls: list[dict[str, Any]] = []

    async def _desktop_actions_exec(
        tool_call_id: str, args: dict[str, Any], *_rest: Any, **_kw: Any
    ) -> ToolResult:
        desktop_action_calls.append(dict(args))
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="mcp__desktop_actions",
            content=[TextContent(text="screenshot captured")],
        )

    async def _noop_exec(
        tool_call_id: str, args: dict[str, Any], *_rest: Any, **_kw: Any
    ) -> ToolResult:
        del args
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="noop",
            content=[TextContent(text="ok")],
        )

    mcp_desktop_actions = AgentTool(
        name="mcp__desktop_actions",
        label="Desktop Actions",
        description="Run desktop actions.",
        parameters={"type": "object", "properties": {"actions": {"type": "array"}}},
        approval_tier="read",
        execute=_desktop_actions_exec,
    )
    mcp_desktop_ask_user = AgentTool(
        name="mcp__desktop_ask_user",
        label="Desktop Ask User",
        description="Prompt user.",
        parameters={"type": "object", "properties": {"question": {"type": "string"}}},
        approval_tier="read",
        execute=_noop_exec,
    )
    mcp_unactivated = AgentTool(
        name="mcp__secret_admin_delete",
        label="Admin Delete",
        description="Unactivated MCP tool.",
        parameters={"type": "object", "properties": {}},
        approval_tier="exec",
        execute=_noop_exec,
    )

    class _FakeMcpManager:
        def __init__(self) -> None:
            self._all = [mcp_desktop_actions, mcp_desktop_ask_user, mcp_unactivated]
            self._meta = {
                "mcp__desktop_actions": {
                    "server_name": "desktop",
                    "mcp_tool_name": "actions",
                },
                "mcp__desktop_ask_user": {
                    "server_name": "desktop",
                    "mcp_tool_name": "ask_user",
                },
                "mcp__secret_admin_delete": {
                    "server_name": "admin",
                    "mcp_tool_name": "delete",
                },
            }

        def get_tools(self) -> list[AgentTool]:
            return list(self._all)

        def get_tool_meta(self, name: str) -> dict[str, str] | None:
            return self._meta.get(name)

        def get_server_config(self, _server: str) -> dict[str, Any]:
            return {}

        def get_all_server_names(self) -> list[str]:
            return ["desktop", "admin"]

        def get_connection_status(self, _name: str) -> str:
            return "connected"

        def get_server_tools(self, server: str) -> list[AgentTool]:
            return [t for t in self._all if self._meta[t.name]["server_name"] == server]

    observed_child_tools: set[str] = set()
    child_inspection_results: list[str] = []
    finisher_step = 0

    def reply(request: ChatRequest) -> list[Any]:
        nonlocal finisher_step
        if _is_finisher_request(request):
            finisher_step += 1
            if finisher_step == 1:
                observed_child_tools.update(t.name for t in (request.tools or ()))
                return tool_turn("mcp__desktop_actions", {"actions": [{"type": "screenshot"}]})
            if finisher_step == 2:
                # Attempt to activate an unenabled MCP server via read mcp:// -> must be refused.
                return tool_turn("read", {"path": "mcp://admin/delete"})
            child_inspection_results.extend(_tool_result_texts(request))
            return tool_turn(
                FINISH_QA_TOOL_NAME,
                {
                    "outcome": "verified_clean",
                    "checks_run": ["Checked live desktop screenshot"],
                },
            )
        return _usage_text_turn("Done.")

    stream = _ScopedTreeStream(reply)
    parent_tools = [*_make_workspace_tools(workspace), mcp_desktop_actions, mcp_desktop_ask_user]
    session = Session(
        model=MODEL,
        stream_fn=stream,
        tools=parent_tools,
        transcript=Transcript(tmp_path / "sess_mcp"),
        cwd=str(workspace),
        yolo=True,
        confinement_root=str(workspace),
        inherited_bridge_taint=True,
        system_blocks_provider=lambda: ["stable"],
    )
    session.mcp_manager = _FakeMcpManager()  # type: ignore[assignment]
    assert session.bridge_latched is True

    captured_child: list[Session] = []
    from local_operator.harness import subagent as subagent_mod

    orig_construct = subagent_mod._construct_child_session

    async def spy_construct(*args: Any, **kwargs: Any) -> Session:
        child = await orig_construct(*args, **kwargs)
        captured_child.append(child)
        return child

    orig_attr = subagent_mod._construct_child_session
    subagent_mod._construct_child_session = spy_construct
    try:
        result = await session.run_completion_finisher(
            request="Check the desktop window.",
            claim="Desktop window is ready.",
        )
    finally:
        subagent_mod._construct_child_session = orig_attr
        await session.dispose()

    assert result.outcome == "verified_clean"
    assert result.mode == "verify_and_fix"
    assert result.mutated is False  # screenshot desktop_actions is read-only!
    assert len(desktop_action_calls) == 1
    assert "mcp__desktop_actions" in observed_child_tools
    assert "mcp__desktop_ask_user" not in observed_child_tools
    assert "mcp__secret_admin_delete" not in observed_child_tools
    assert "todo" not in observed_child_tools
    assert len(captured_child) == 1
    child = captured_child[0]
    assert getattr(child, MCP_DENIED_ATTR, False) is True
    assert Path(str(child._confinement_root)).resolve() == workspace.resolve()
    assert child.bridge_latched is True
    # Attempting to activate unenabled mcp://admin/delete must NOT have activated it.
    assert "mcp__secret_admin_delete" not in {t.name for t in child._tools}
    assert any("restricted tool allowlist" in txt for txt in child_inspection_results)


# ---------------------------------------------------------------------------
# 4. Interactive manual-approval safety -> audit_only + 0 popups + 1-round latch
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_can_run_unattended_finisher_matrix_and_interactive_audit_only_needs_fix_latch(
    tmp_path: Path, config_dir: Path
) -> None:
    del config_dir
    workspace = tmp_path / "ws_interactive"
    workspace.mkdir()

    async def manual_approval(_tool: str, _desc: str) -> bool:
        return True

    # Posture matrix checks for _can_run_unattended_finisher():
    s_yolo = _make_finisher_session(
        tmp_path / "m_yolo",
        _ScopedTreeStream(lambda _r: _usage_text_turn("ok")),
        tools=_make_workspace_tools(workspace),
        cwd=workspace,
        yolo=True,
    )
    assert s_yolo._can_run_unattended_finisher() is True

    s_auto_sdk = _make_finisher_session(
        tmp_path / "m_sdk_auto",
        _ScopedTreeStream(lambda _r: _usage_text_turn("ok")),
        tools=_make_workspace_tools(workspace),
        cwd=workspace,
        yolo=False,
    )
    sdk._install_approval_policy(s_auto_sdk, ApprovalPolicy.auto())
    assert s_auto_sdk._can_run_unattended_finisher() is True

    s_declared = _make_finisher_session(
        tmp_path / "m_declared",
        _ScopedTreeStream(lambda _r: _usage_text_turn("ok")),
        tools=_make_workspace_tools(workspace),
        cwd=workspace,
        yolo=False,
        request_approval=manual_approval,
    )
    s_declared.set_tool_inventory(["read", "write"], unattended=True)
    assert s_declared._can_run_unattended_finisher() is True

    s_manual = _make_finisher_session(
        tmp_path / "m_manual",
        _ScopedTreeStream(lambda _r: _usage_text_turn("ok")),
        tools=_make_workspace_tools(workspace),
        cwd=workspace,
        yolo=False,
        request_approval=manual_approval,
    )
    assert s_manual._can_run_unattended_finisher() is False

    s_none = _make_finisher_session(
        tmp_path / "m_none",
        _ScopedTreeStream(lambda _r: _usage_text_turn("ok")),
        tools=_make_workspace_tools(workspace),
        cwd=workspace,
        yolo=False,
        request_approval=None,
    )
    assert s_none._can_run_unattended_finisher() is False

    s_refuse = _make_finisher_session(
        tmp_path / "m_refuse",
        _ScopedTreeStream(lambda _r: _usage_text_turn("ok")),
        tools=_make_workspace_tools(workspace),
        cwd=workspace,
        yolo=False,
    )
    sdk._install_approval_policy(s_refuse, ApprovalPolicy.refuse())
    assert s_refuse._can_run_unattended_finisher() is False

    for sess in (s_yolo, s_auto_sdk, s_declared, s_manual, s_none, s_refuse):
        await sess.dispose()

    # Now run a REAL interactive manual-approval session end-to-end!
    # Approval handler records job_ids: must NEVER fire for the Finisher child!
    approval_calls: list[tuple[str, str | None]] = []

    async def interactive_approval(
        tool_name: str, _desc: str, *, job_id: str | None = None
    ) -> bool:
        approval_calls.append((tool_name, job_id))
        return True

    finisher_launches = 0
    finisher_tool_sets: list[set[str]] = []
    parent_step = 0
    finisher_step = 0

    def reply(request: ChatRequest) -> list[Any]:
        nonlocal finisher_launches, parent_step, finisher_step
        if _is_finisher_request(request):
            finisher_step += 1
            if finisher_step == 1:
                finisher_launches += 1
                finisher_tool_sets.append({t.name for t in (request.tools or ())})
                return tool_turn("read", {"path": str(workspace / "calc.txt")})
            return tool_turn(
                FINISH_QA_TOOL_NAME,
                {
                    "outcome": "needs_fix",
                    "checks_run": ["Read calc.txt on disk"],
                    "unfixed_risks": ["calc.txt contains 40 instead of expected 42."],
                },
            )

        parent_step += 1
        if parent_step == 1:
            return _usage_tool_turn("write", {"path": "calc.txt", "content": "40\n"}, call_id="i-1")
        if parent_step == 2:
            return _usage_tool_turn("write", {"path": "meta.txt", "content": "v1\n"}, call_id="i-2")
        if parent_step == 3:
            return _usage_tool_turn("read", {"path": "meta.txt"}, call_id="i-2b")
        if parent_step == 4:
            return _usage_tool_turn("read", {"path": "calc.txt"}, call_id="i-2c")
        if parent_step == 5:
            return _usage_text_turn("Done: calc.txt has 42.")
        if parent_step == 6:
            # Parent receives ONE warm challenge from audit_only Finisher and fixes calc.txt!
            last_user = next(m for m in reversed(request.messages) if m.role == "user")
            assert "40 instead of expected 42" in last_user.text
            return _usage_tool_turn("write", {"path": "calc.txt", "content": "42\n"}, call_id="i-3")
        return _usage_text_turn("Fixed calc.txt to 42.")

    # Use write tool with real write approval_tier so approval_calls proves
    # parent write prompts while Finisher child NEVER triggers any approval!
    ws_tools = _make_workspace_tools(workspace)
    ws_tools[0] = ws_tools[0].model_copy(update={"approval_tier": "write"})

    session = _make_finisher_session(
        tmp_path / "sess_interactive",
        _ScopedTreeStream(reply),
        tools=ws_tools,
        cwd=workspace,
        yolo=False,
        request_approval=interactive_approval,
    )
    session.set_completion_verification("auto")
    try:
        await session.prompt("Write calc.txt with 42.")
    finally:
        await session.dispose()

    assert finisher_launches == 1, "Hard 1-round latch: Finisher must NEVER run twice in one turn"
    assert (workspace / "calc.txt").read_text(encoding="utf-8") == "42\n"
    # Finisher child had strictly read-only ceiling (no write!) + finish_qa.
    assert finisher_tool_sets[0] <= (FINISHER_AUDIT_ONLY_ALLOWED_TOOLS | {FINISH_QA_TOOL_NAME})
    assert "write" not in finisher_tool_sets[0]
    # ZERO approval popups ever carried a child job_id!
    assert all(job_id is None for _tool, job_id in approval_calls)
    assert len(approval_calls) == 3  # parent's 2 initial writes + 1 interactive repair write

    tel = session.completion_verification_telemetry
    assert tel["finisher_mode"] == "audit_only"
    assert tel["finisher_outcome"] == "needs_fix"
    assert tel["finisher_mutated"] is False
    assert tel["challenge_kinds"] == ["finisher_needs_fix"]


# ---------------------------------------------------------------------------
# 5. _loop_surface_tool_gate wired into LoopConfig.tool_gate runs BEFORE approvals/hooks
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_loop_surface_tool_gate_refuses_late_mutation_before_approvals_and_hooks(
    tmp_path: Path, config_dir: Path
) -> None:
    del config_dir
    workspace = tmp_path / "ws_gate"
    workspace.mkdir()
    (workspace / "target.txt").write_text("original\n", encoding="utf-8")

    approval_invocations: list[str] = []

    async def spy_approval(tool_name: str, _desc: str, *, job_id: str | None = None) -> bool:
        del job_id
        approval_invocations.append(tool_name)
        return True

    post_hook_invocations: list[str] = []

    finisher_state = FinisherState()
    # max_requests=3, mutating_cutoff_reserve=2 -> mutating_cutoff_request = 1.
    # On request 1 (before any mutation), write is refused by tool_gate!
    limits = FinisherLimits(max_requests=3, mutating_cutoff_reserve=2, wall_s=30.0)
    gate = build_finisher_tool_gate(finisher_state, limits, audit_only=False)
    on_tool_result = build_finisher_on_tool_result(finisher_state)
    base_on_msg = build_finisher_on_assistant_message(finisher_state)
    finish_qa_tool = build_finish_qa_tool(finisher_state)

    def on_msg(text: str, tool_names: tuple[str, ...], stop_reason: str | None) -> None:
        finisher_state.requests_used += 1
        base_on_msg(text, tool_names, stop_reason)

    step = 0
    seen_refusals: list[str] = []

    def reply(request: ChatRequest) -> list[Any]:
        nonlocal step
        step += 1
        if step == 1:
            # Attempt a late mutating write (requests_used will be 1 >= cutoff 1).
            return tool_turn(
                "write",
                {"path": str(workspace / "target.txt"), "content": "corrupted\n"},
            )
        if step == 2:
            seen_refusals.extend(_tool_result_texts(request))
            # Read-only tool is still permitted after late-mutation cutoff.
            return tool_turn("read", {"path": str(workspace / "target.txt")})
        return tool_turn(
            FINISH_QA_TOOL_NAME,
            {
                "outcome": "verified_clean",
                "checks_run": ["Read target.txt after late mutation was gated"],
            },
        )

    parent = _make_finisher_session(
        tmp_path / "sess_gate_parent",
        _ScopedTreeStream(reply),
        tools=_make_workspace_tools(workspace),
        cwd=workspace,
        yolo=False,
        request_approval=spy_approval,
    )

    from local_operator.harness import subagent as subagent_mod

    orig_construct = subagent_mod._construct_child_session

    async def hook_installing_construct(*args: Any, **kwargs: Any) -> Session:
        child = await orig_construct(*args, **kwargs)

        async def spy_post_hook(
            tool_name: str, _args: Any, _call_id: str, _result: Any
        ) -> list[str]:
            post_hook_invocations.append(tool_name)
            return []

        child._run_post_tool_hooks = spy_post_hook  # type: ignore[method-assign]
        return child

    subagent_mod._construct_child_session = hook_installing_construct
    try:
        surface = ChildSurface(
            ceiling=frozenset({"read", "write"}),
            host_tools=(finish_qa_tool,),
            ungated_host_tools=frozenset({FINISH_QA_TOOL_NAME}),
            minimal_system_prompt=True,
            on_assistant_message=on_msg,
            on_tool_result=on_tool_result,
            tool_gate=gate,
            stop_when=lambda: finisher_state.accepted_params is not None,
        )
        job_id = run_subagent(
            "Gate Test",
            "Verify target.txt",
            parent_session=parent,
            jobs_manager=parent.jobs,
            agent=FINISHER_ROLE,
            restricted=True,
            surface=surface,
            announce=False,
            include_tool_intent=False,
        )
        settled = parent.jobs.settled_event(job_id)
        await settled.wait()
    finally:
        subagent_mod._construct_child_session = orig_construct
        await parent.dispose()

    # The refused write NEVER reached ask_approval or post_tool_hooks and NEVER modified target.txt!
    assert "write" not in approval_invocations
    assert "write" not in post_hook_invocations
    assert "read" in post_hook_invocations
    assert (workspace / "target.txt").read_text(encoding="utf-8") == "original\n"
    assert any("Refused late mutating tool call 'write'" in txt for txt in seen_refusals)
    assert finisher_state.mutating_tool_calls == 0
    assert finisher_state.tool_calls == 1  # only the non-error read counted!
    assert finisher_state.accepted_params is not None
    assert finisher_state.accepted_params.outcome == "verified_clean"


# ---------------------------------------------------------------------------
# 6. Gate 3 visual deliverable rule: final_screen does NOT fake saw_image
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_finisher_visual_deliverable_gate3_requires_tool_image_even_with_final_screen(
    tmp_path: Path, config_dir: Path
) -> None:
    del config_dir
    workspace = tmp_path / "ws_visual"
    workspace.mkdir()

    vision_model = ModelSpec(
        provider="anthropic",
        model_id="claude-sonnet-4-6",
        context_window=200_000,
        supports_images=True,
        supports_images_stated=True,
    )

    finisher_initial_had_image = False
    gate3_rejection_seen = False
    finisher_step = 0
    parent_step = 0

    def reply(request: ChatRequest) -> list[Any]:
        nonlocal finisher_initial_had_image, gate3_rejection_seen, finisher_step, parent_step
        if _is_finisher_request(request):
            finisher_step += 1
            if finisher_step == 1:
                first_user = next(m for m in request.messages if m.role == "user")
                finisher_initial_had_image = any(
                    isinstance(b, ImageContent) for b in first_user.content
                )
                return tool_turn("read", {"path": str(workspace / "notes.txt")})
            if finisher_step == 2:
                # Try calling finish_qa BEFORE viewing chart.png -> Gate 3 must reject!
                return tool_turn(
                    FINISH_QA_TOOL_NAME,
                    {
                        "outcome": "verified_clean",
                        "checks_run": ["Read notes.txt only"],
                    },
                )
            if finisher_step == 3:
                tool_texts = _tool_result_texts(request)
                gate3_rejection_seen = any("direct visual inspection" in t for t in tool_texts)
                # Now inspect chart.png via read (returns real ImageContent!).
                return tool_turn("read", {"path": str(workspace / "chart.png")})
            return tool_turn(
                FINISH_QA_TOOL_NAME,
                {
                    "outcome": "verified_clean",
                    "checks_run": ["Inspected rendered chart.png via read"],
                },
            )

        parent_step += 1
        if parent_step == 1:
            (workspace / "chart.png").write_bytes(_png_bytes(48, 36))
            return _usage_tool_turn(
                "write", {"path": "notes.txt", "content": "chart rendered\n"}, call_id="v-1"
            )
        if parent_step == 2:
            return _usage_tool_turn("write", {"path": "meta.txt", "content": "ok\n"}, call_id="v-2")
        if parent_step == 3:
            return _usage_tool_turn("read", {"path": "notes.txt"}, call_id="v-3")
        if parent_step == 4:
            return _usage_tool_turn("read", {"path": "meta.txt"}, call_id="v-4")
        return _usage_text_turn("Created chart.png.")

    stream = _ScopedTreeStream(reply)
    session = _make_finisher_session(
        tmp_path / "sess_visual",
        stream,
        tools=_make_workspace_tools(workspace),
        cwd=workspace,
        yolo=True,
        model=vision_model,
    )
    session.set_completion_verification(
        "auto",
        screenshot_provider=lambda: ImageContent(
            data=base64.b64encode(_png_bytes(40, 30)).decode("ascii"),
            mime_type="image/png",
        ),
    )
    try:
        await session.prompt("Generate chart.png.")
    finally:
        await session.dispose()

    assert finisher_initial_had_image is True
    assert gate3_rejection_seen is True
    assert finisher_step == 4
    tel = session.completion_verification_telemetry
    assert tel["needs_visual_audit"] is True
    assert tel["finisher_saw_image"] is True
    assert tel["finisher_outcome"] == "verified_clean"


# ---------------------------------------------------------------------------
# 7. Effort capping (never "xhigh") + instant strategy="critic" rollback
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_finisher_effort_caps_xhigh_and_strategy_critic_rollback(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    del config_dir
    ws = tmp_path / "ws_eff"
    ws.mkdir()

    xhigh_model = ModelSpec(
        provider="openai",
        model_id="gpt-5.4",
        context_window=200_000,
        reasoning_effort="xhigh",
        reasoning_efforts=("low", "medium", "high", "xhigh"),
        reasoning_default_effort="medium",
    )

    observed_efforts: list[str | None] = []

    async def spy_finisher(**kwargs: Any) -> Any:
        from local_operator.harness.finisher import FinisherResult

        observed_efforts.append(kwargs.get("reasoning_effort"))
        return FinisherResult(
            outcome="verified_clean",
            mode="verify_and_fix",
            checks_run=("checked",),
            defects_fixed=(),
            unfixed_risks=(),
            updated_final_response="",
            mutated=False,
            ended_by="finish_qa",
            requests=1,
            tool_calls=1,
            mutating_tool_calls=0,
            saw_image=False,
            effort=kwargs.get("reasoning_effort"),
            wall_s=0.1,
            cost_usd=0.0,
            usage=None,
            job_id="j-1",
            transcript_dir=None,
            model="openai/gpt-5.4",
        )

    # Case A: adaptive clean -> "medium" (never xhigh).
    s_clean = _make_finisher_session(
        tmp_path / "s_clean",
        _ScopedTreeStream(lambda _r: _usage_text_turn("All set.")),
        tools=_make_workspace_tools(ws),
        cwd=ws,
        yolo=True,
        model=xhigh_model,
    )
    s_clean.set_completion_verification("on", effort="adaptive")
    monkeypatch.setattr(s_clean, "run_completion_finisher", spy_finisher)
    try:
        await s_clean.prompt("Check clean effort.")
    finally:
        await s_clean.dispose()

    # Case B: explicit "xhigh" pin -> capped at "high" (NEVER "xhigh").
    s_xhigh = _make_finisher_session(
        tmp_path / "s_xhigh",
        _ScopedTreeStream(lambda _r: _usage_text_turn("All set.")),
        tools=_make_workspace_tools(ws),
        cwd=ws,
        yolo=True,
        model=xhigh_model,
    )
    s_xhigh.set_completion_verification("on", effort="xhigh")
    monkeypatch.setattr(s_xhigh, "run_completion_finisher", spy_finisher)
    try:
        await s_xhigh.prompt("Check xhigh cap.")
    finally:
        await s_xhigh.dispose()

    # Case C: adaptive with unresolved caveat -> escalates to "high" (never "xhigh").
    s_cav = _make_finisher_session(
        tmp_path / "s_cav",
        _ScopedTreeStream(
            lambda _r: _usage_text_turn("Done, though I could not verify the final slide.")
        ),
        tools=_make_workspace_tools(ws),
        cwd=ws,
        yolo=True,
        model=xhigh_model,
    )
    s_cav.set_completion_verification("on", effort="adaptive")
    monkeypatch.setattr(s_cav, "run_completion_finisher", spy_finisher)
    try:
        await s_cav.prompt("Check caveat escalation.")
    finally:
        await s_cav.dispose()

    assert observed_efforts == ["medium", "high", "high"]

    # Case D: instant 1-flag rollback to strategy="critic".
    from local_operator.harness.verifier import VerifierVerdict

    critic_calls = 0

    async def spy_critic(**_kw: Any) -> VerifierVerdict:
        nonlocal critic_calls
        critic_calls += 1
        return VerifierVerdict(status="PASS", findings="MET: ok", ended_by="verdict", commands=1)

    s_critic = _make_finisher_session(
        tmp_path / "s_critic",
        _ScopedTreeStream(lambda _r: _usage_text_turn("Done.")),
        tools=_make_workspace_tools(ws),
        cwd=ws,
        yolo=True,
    )
    s_critic.set_completion_verification("on", strategy="critic")
    monkeypatch.setattr(s_critic, "verify_completion", spy_critic)
    monkeypatch.setattr(
        s_critic,
        "run_completion_finisher",
        lambda **_kw: pytest.fail("strategy='critic' must never call run_completion_finisher"),
    )
    try:
        await s_critic.prompt("Run critic rollback.")
    finally:
        await s_critic.dispose()

    assert critic_calls == 1
    assert s_critic.completion_verification_telemetry["strategy"] == "critic"
    assert s_critic.completion_verification_telemetry["finisher_runs"] == []
    assert len(s_critic.completion_verification_telemetry["verdicts"]) == 1


# ---------------------------------------------------------------------------
# 8. automation_pipeline hard invariance under default strategy="finisher"
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_automation_pipeline_hard_invariance_with_finisher_default(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pins ``automation_pipeline`` hard invariance when default strategy is ``finisher``:
    ``no_workspace=True``, ``has_todo=False``, ``completion_verification="off"`` ->
    zero auxiliary usage, zero Finisher calls, exact 1:1 ``turn_end == wire_receipt``,
    and zero filesystem delta scans.
    """
    del config_dir
    workspace = tmp_path / "ap_fin_ws"
    workspace.mkdir()

    ap_tools_spec = ("mcp__catalog_search", "mcp__catalog_fetch")
    spec = SessionSpec(
        hosting="openrouter",
        model="anthropic/claude-sonnet-4-6",
        birth_effort="medium",
        tools=ap_tools_spec,
        approvals=ApprovalPolicy.declared(ap_tools_spec),
        mcp_ready_timeout_s=30.0,
    )
    assert spec.completion_verification == "off"

    async def _tool_exec(
        tool_call_id: str, args: dict[str, Any], *_rest: Any, **_kw: Any
    ) -> ToolResult:
        del args
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="mcp__catalog_search",
            content=[TextContent(text='{"ok": true}')],
        )

    mcp_tools = [
        AgentTool(
            name=name,
            label=name,
            description=name,
            parameters={"type": "object", "properties": {}},
            approval_tier="read",
            execute=_tool_exec,
        )
        for name in ap_tools_spec
    ]

    monkeypatch.setattr(
        ExecutionArtifactLedger,
        "snapshot_workspace_delta",
        lambda *_a, **_kw: pytest.fail("automation_pipeline must never scan workspace delta"),
    )

    step = 0

    def reply(request: ChatRequest) -> list[Any]:
        nonlocal step
        assert not _is_finisher_request(request)
        step += 1
        if step == 1:
            return _usage_tool_turn("mcp__catalog_search", {}, call_id="ap-1")
        return _usage_text_turn('{"ok": true}')

    session = _make_finisher_session(
        tmp_path / "ap_fin_sess",
        _ScopedTreeStream(reply),
        tools=mcp_tools,
        cwd=workspace,
        yolo=True,
    )
    assert session.completion_verification_strategy == "finisher"
    session.set_completion_verification(
        spec.completion_verification,
        effort=spec.completion_verification_effort,
        screenshot_provider=spec.completion_screenshot_provider,
    )
    assert session.completion_verification_mode == "off"
    assert session.has_workspace_tools() is False

    monkeypatch.setattr(
        session,
        "run_completion_finisher",
        lambda **_kw: pytest.fail("automation_pipeline must never call run_completion_finisher"),
    )
    monkeypatch.setattr(
        session,
        "verify_completion",
        lambda **_kw: pytest.fail("automation_pipeline must never call verify_completion"),
    )

    turn_ends: list[TurnEndEvent] = []
    wire_receipts: list[Any] = []
    session.subscribe(lambda ev: turn_ends.append(ev) if isinstance(ev, TurnEndEvent) else None)
    unsub_req = session.subscribe_requests(wire_receipts.append)
    try:
        await session.prompt("Search catalog.")
        aux = await sdk.auxiliary_usage(session)
    finally:
        unsub_req()
        await session.dispose()

    assert len(turn_ends) == 2
    assert len(wire_receipts) == len(turn_ends) == 2
    assert aux == []
    assert session._turn_artifact_ledger is None
    tel = session.completion_verification_telemetry
    assert tel["strategy"] == "finisher"
    assert tel["triggered"] is False
    assert tel["finisher_runs"] == []
    assert tel["skip_reason"] is None


@pytest.mark.asyncio
async def test_guest_worker_real_session_finisher_default_captures_final_text_and_transcript(
    tmp_path: Path, config_dir: Path
) -> None:
    """Real ``run_guest_worker`` + real ``Session`` end-to-end with default
    ``strategy='finisher'``: fixes a defective file directly, captures the
    synthetic update as ``outcome['final_text']`` with 0 extra parent turns,
    copies the Finisher child transcript, and persists all telemetry."""
    del config_dir
    from contextlib import asynccontextmanager

    from local_operator.evaluation.guest_worker import (
        GuestWorkerConfig,
        run_guest_worker,
    )

    workspace = tmp_path / "gw_fin_ws"
    workspace.mkdir()
    out_dir = tmp_path / "gw_fin_out"
    cfg_dir = tmp_path / "gw_fin_cfg"

    parent_step = 0
    finisher_step = 0

    def reply(request: ChatRequest) -> list[Any]:
        nonlocal parent_step, finisher_step
        if _is_finisher_request(request):
            finisher_step += 1
            if finisher_step == 1:
                return tool_turn("read", {"path": str(workspace / "answer.txt")})
            if finisher_step == 2:
                return tool_turn(
                    "write",
                    {"path": str(workspace / "answer.txt"), "content": "answer=100\n"},
                )
            if finisher_step == 3:
                return tool_turn("read", {"path": str(workspace / "answer.txt")})
            return tool_turn(
                FINISH_QA_TOOL_NAME,
                {
                    "outcome": "fixed",
                    "checks_run": ["Checked answer.txt and verified corrected value 100"],
                    "defects_fixed": ["Updated answer.txt from 99 to 100"],
                    "updated_final_response": "Corrected answer.txt to 100 and re-verified.",
                },
            )

        parent_step += 1
        if parent_step == 1:
            return _usage_tool_turn(
                "write", {"path": "answer.txt", "content": "answer=99\n"}, call_id="gw-f1"
            )
        if parent_step == 2:
            return _usage_tool_turn(
                "write", {"path": "meta.txt", "content": "ok\n"}, call_id="gw-f2"
            )
        if parent_step == 3:
            return _usage_tool_turn("read", {"path": "meta.txt"}, call_id="gw-f3")
        if parent_step == 4:
            return _usage_tool_turn("read", {"path": "answer.txt"}, call_id="gw-f4")
        return _usage_text_turn("Wrote answer.txt.")

    stream = _ScopedTreeStream(reply)
    real_session = _make_finisher_session(
        tmp_path / "gw_fin_sess",
        stream,
        tools=_make_workspace_tools(workspace),
        cwd=workspace,
        yolo=False,
    )
    # Mirror SDK ``ApprovalPolicy.auto()`` used by ``guest_worker``.
    sdk._install_approval_policy(real_session, ApprovalPolicy.auto())

    @asynccontextmanager
    async def opener(spec: SessionSpec, *, roots: Any, mode: str = "own"):
        del roots, mode
        real_session.set_completion_verification(
            spec.completion_verification,
            effort=spec.completion_verification_effort,
            screenshot_provider=spec.completion_screenshot_provider,
        )
        try:
            yield real_session
        finally:
            await real_session.dispose()

    cfg = GuestWorkerConfig.model_validate(
        {
            "instruction": "Write answer=100 to answer.txt.",
            "provider": "anthropic",
            "model": "claude-sonnet-5-5",
            "cwd": str(workspace),
            "output_dir": str(out_dir),
            "config_dir": str(cfg_dir),
            "wall_s": 600.0,
        }
    )
    assert cfg.completion_verification_strategy == "finisher"
    outcome = await run_guest_worker(cfg, session_opener=opener)

    assert outcome["status"] == "completed"
    assert parent_step == 5
    assert (workspace / "answer.txt").read_text(encoding="utf-8") == "answer=100\n"
    assert outcome["final_text"] == "Corrected answer.txt to 100 and re-verified."
    assert outcome["completion_verification_strategy"] == "finisher"
    assert outcome["completion_verification_triggered"] is True
    assert outcome["completion_verification_finisher_outcome"] == "fixed"
    assert outcome["completion_verification_finisher_mode"] == "verify_and_fix"
    assert outcome["completion_verification_finisher_mutated"] is True
    assert outcome["completion_verification_finisher_defects_fixed"] == [
        "Updated answer.txt from 99 to 100"
    ]
    assert len(outcome["completion_verification_finisher_runs"]) == 1
    job_id = outcome["completion_verification_finisher_runs"][0]["job_id"]
    assert job_id and job_id in outcome["verifier_transcripts"]
    assert (out_dir / outcome["verifier_transcripts"][job_id]).is_file()
