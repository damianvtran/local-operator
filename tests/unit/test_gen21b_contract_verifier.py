"""Tests for Gen 21B: Blind Spec-First Proof-Carrying Contract Verifier (H1),
Conditional Parallel Visual/Spatial Micro-Inspector (H2), and $0.000 Deterministic
Round-2 ``verify_contract.py`` Re-Check.
"""

from __future__ import annotations

import asyncio
import io
import json
import tempfile
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from local_operator.harness.artifact_integrity import (
    INTEGRITY_GATE_BUDGET_MAX_REQUESTS,
    IntegrityFinding,
    compute_step225_repair_budget,
)
from local_operator.harness.contract_verifier import (
    BROWSER_INSPECT_TOOL_NAME,
    CONTRACT_RECHECK_FOLLOWUP_MAX_REQUESTS,
    CONTRACT_RECHECK_RESIDUAL_MAX_CHARS,
    CONTRACT_REPAIR_MAX_REQUESTS,
    CONTRACT_VERIFY_MIN_FILE_MUTATIONS,
    CONTRACT_VERIFY_MIN_GUI_TOOL_CALLS,
    CONTRACT_VERIFY_MIN_TOOL_CALLS,
    CONTRACT_VERIFY_MIN_USD,
    CONTRACT_VERIFY_MIN_WALL_S,
    CONTRACT_VERIFY_SCRIPT,
    H1_MAX_REQUESTS,
    H1_WALL_TIMEOUT_S,
    H2_IMAGE_MAX_EDGE,
    H2_MAX_REQUESTS,
    H2_WALL_TIMEOUT_S,
    ContractDefect,
    H1Verdict,
    H2Verdict,
    VisualDefect,
    _H1DefectPayload,
    _H1VerdictPayload,
    _H2DefectPayload,
    _H2VerdictPayload,
    _wrap_budget_gated_host_tool,
    build_browser_inspect_tool,
    build_contract_recheck_followup_prompt,
    build_contract_repair_handoff,
    build_h1_blind_prompt,
    cleanup_contract_dir,
    create_contract_dir,
    evaluate_contract_recheck_result,
    load_validated_h2_crops,
    parse_contract_script_fail_lines,
    validate_h1_submission,
    validate_h2_submission,
)
from local_operator.harness.request_admission import ScopedRequestBudget
from local_operator.harness.types import (
    AgentTool,
    ChatRequest,
    Content,
    ImageContent,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    StreamUsageEvent,
    TextContent,
    ToolResult,
    Usage,
)
from local_operator.harness.verifier_browser import BrowserInspectResult
from local_operator.harness.verifier_evidence import SUBMIT_VERDICT_TOOL_NAME
from local_operator.session.session import (
    _SAVE_COMMIT_GRACE_SCOPES,
    ARTIFACT_INTEGRITY_GATE_MAX_REQUESTS,
    Session,
)
from local_operator.session.transcript import Transcript
from local_operator.tools.eval import ReadonlyScriptResult
from tests.unit.session.test_scoped_request_budgets import ForkableBudgetStream

VISION_MODEL = ModelSpec(
    provider="anthropic",
    model_id="claude-sonnet-4-6",
    context_window=200_000,
    supports_images=True,
    supports_images_stated=True,
    reasoning_efforts=("low", "medium", "high"),
    reasoning_effort="high",
)

TEXT_MODEL = ModelSpec(
    provider="anthropic",
    model_id="claude-sonnet-4-6",
    context_window=200_000,
    supports_images=False,
    supports_images_stated=False,
    reasoning_efforts=("low", "medium", "high"),
    reasoning_effort="high",
)


def _png_bytes(
    width: int = 64, height: int = 48, color: tuple[int, int, int] = (20, 90, 180)
) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def _text_turn(text: str, *, cost: float = 0.002) -> list[Any]:
    usage = Usage(
        input_tokens=400,
        output_tokens=60,
        usd_cost=cost,
        provider="anthropic",
        model_id="claude-sonnet-4-6",
    )
    return [
        StreamTextDelta(delta=text),
        StreamUsageEvent(usage=usage),
        StreamEndEvent(stop_reason="stop", usage=usage),
    ]


def _tool_turn(
    name: str, args: dict[str, Any], *, call_id: str = "call-1", cost: float = 0.002
) -> list[Any]:
    usage = Usage(
        input_tokens=500,
        output_tokens=80,
        usd_cost=cost,
        provider="anthropic",
        model_id="claude-sonnet-4-6",
    )
    return [
        StreamToolCallDelta(
            index=0,
            id=call_id,
            name=name,
            argument_delta=json.dumps(args),
        ),
        StreamUsageEvent(usage=usage),
        StreamEndEvent(stop_reason="toolUse", usage=usage),
    ]


def _make_workspace_tools(ws: Path, *, include_gui: bool = False) -> list[AgentTool]:
    async def do_read(tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any) -> ToolResult:
        p = ws / str(args.get("path", ""))
        if not p.is_file():
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="read",
                content=[TextContent(text=f"not found: {p.name}")],
                is_error=True,
            )
        if p.suffix.lower() == ".png":
            import base64

            png_content: list[Content] = [
                TextContent(text=f"image {p.name}"),
                ImageContent(
                    data=base64.b64encode(p.read_bytes()).decode("ascii"),
                    mime_type="image/png",
                ),
            ]
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="read",
                content=png_content,
            )
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="read",
            content=[TextContent(text=p.read_text(encoding="utf-8", errors="replace"))],
        )

    async def do_write(tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any) -> ToolResult:
        p = ws / str(args.get("path", "out.txt"))
        p.parent.mkdir(parents=True, exist_ok=True)
        content = str(args.get("content", ""))
        if p.suffix.lower() == ".png":
            p.write_bytes(_png_bytes(120, 80))
        else:
            p.write_text(content, encoding="utf-8")
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="write",
            content=[TextContent(text=f"wrote {p.name}")],
            details={"path": str(p)},
        )

    tools = [
        AgentTool(name="read", description="read file", approval_tier="read", execute=do_read),
        AgentTool(name="write", description="write file", approval_tier="write", execute=do_write),
    ]
    if include_gui:

        async def do_gui(
            tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
        ) -> ToolResult:
            del args
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="mcp__desktop_actions",
                content=[TextContent(text="gui ok")],
            )

        tools.append(
            AgentTool(
                name="mcp__desktop_actions",
                description="gui actions",
                approval_tier="exec",
                execute=do_gui,
            )
        )
    return tools


# ---------------------------------------------------------------------------
# 1. Pure helpers, constants, Proof Gates, crop security, budget wrapper
# ---------------------------------------------------------------------------


def test_constants_step225_restored_and_ephemeral_dir_lifecycle(tmp_path: Path) -> None:
    assert ARTIFACT_INTEGRITY_GATE_MAX_REQUESTS == 12
    assert INTEGRITY_GATE_BUDGET_MAX_REQUESTS == 16
    assert "contract-verify-repair" in _SAVE_COMMIT_GRACE_SCOPES
    assert "contract-verify-recheck" in _SAVE_COMMIT_GRACE_SCOPES
    assert CONTRACT_VERIFY_MIN_TOOL_CALLS == 3
    assert CONTRACT_VERIFY_MIN_FILE_MUTATIONS == 1
    assert CONTRACT_VERIFY_MIN_GUI_TOOL_CALLS == 3
    assert CONTRACT_VERIFY_MIN_WALL_S == 120.0
    assert CONTRACT_VERIFY_MIN_USD == 0.25
    assert H1_MAX_REQUESTS == 6
    assert H1_WALL_TIMEOUT_S == 120.0
    assert H2_MAX_REQUESTS == 5
    assert H2_WALL_TIMEOUT_S == 150.0
    assert CONTRACT_REPAIR_MAX_REQUESTS == 12
    assert CONTRACT_RECHECK_FOLLOWUP_MAX_REQUESTS == 6

    # Restored Step 2.25 adaptive budget curve: 12 normal, 14 for 3-4 wiped, 16 for 5+ or >=2.
    assert (
        compute_step225_repair_budget(
            [IntegrityFinding(code="PYTHON_SYNTAX_ERROR", severity="error", path="a.py")]
        )
        == 12
    )
    assert (
        compute_step225_repair_budget(
            [
                IntegrityFinding(
                    code="PPTX_TEMPLATE_WIPED", severity="error", path="d.pptx", affected_count=3
                )
            ]
        )
        == 14
    )
    assert (
        compute_step225_repair_budget(
            [
                IntegrityFinding(
                    code="PPTX_TEMPLATE_WIPED", severity="error", path="d.pptx", affected_count=5
                )
            ]
        )
        == 16
    )

    # Ephemeral dir lives outside tmp_path/cwd and cleans up safely.
    root, h1_dir, h2_dir = create_contract_dir()
    assert root.is_dir()
    assert h1_dir.is_dir() and h2_dir.is_dir()
    assert root.name.startswith("lop-verify-")
    assert not str(root).startswith(str(tmp_path.resolve()))
    cleanup_contract_dir(root)
    assert not root.exists()

    # Safety guard: cleanup refuses non-prefixed directories.
    unrelated = tmp_path / "keep_me"
    unrelated.mkdir()
    cleanup_contract_dir(unrelated)
    assert unrelated.is_dir()


def test_h1_blind_prompt_withholds_summary_scrubs_secrets_and_caps_entries(tmp_path: Path) -> None:
    secret = "sk-supersecret-99887766"
    h1_dir = tmp_path / "h1"
    h1_dir.mkdir()
    prompt = build_h1_blind_prompt(
        request_text=f"Write report.csv using key {secret}.",
        h1_dir=h1_dir,
        source_files_read=[f"src_{i}.csv" for i in range(25)],
        referenced_urls=[f"https://example.com/?token={secret}"],
        mutated_entries=[f"out_{i}.csv (new, {i}B)" for i in range(25)],
        git_summary="branch=main commits=1",
        git_diff_stat="out_0.csv | 4 ++++",
        open_browser_tabs=[{"index": "0", "title": "Dashboard", "url": "http://127.0.0.1:8080/"}],
        guardrail_blocks=[f"block_{i}" for i in range(8)],
        secrets=(secret,),
    )
    assert secret not in prompt
    assert "AUTHOR SUMMARY WITHHELD" in prompt
    assert f"RO_SCRATCH_DIR: {h1_dir}" in prompt
    assert "src_15.csv" in prompt and "src_16.csv" not in prompt
    assert "out_19.csv" in prompt and "out_20.csv" not in prompt
    assert "block_3" in prompt and "block_4" not in prompt
    assert "Dashboard" in prompt
    assert "out_0.csv | 4 ++++" in prompt


def test_h1_and_h2_server_side_proof_gates() -> None:
    # H1 PASS stays PASS.
    v, o, defs, passing = validate_h1_submission(
        _H1VerdictPayload(
            verdict="PASS",
            summary="All checks passed.",
            passing_checks=["check_total"],
            defects=[],
        ),
        inspection_calls=1,
        captured_outputs=["PASS: check_total | total=42"],
        script_fail_lines=(),
    )
    assert (v, o, defs, passing) == ("PASS", "pass", (), ("check_total",))

    # H1 FAIL with 0 inspection calls -> downgraded to PASS.
    v0, o0, d0, _ = validate_h1_submission(
        _H1VerdictPayload(
            verdict="FAIL",
            summary="Guessing it failed.",
            passing_checks=[],
            defects=[
                _H1DefectPayload(
                    check_name="check_total",
                    expected="42",
                    actual="0",
                    observed_evidence="total is probably 0 instead of 42",
                )
            ],
        ),
        inspection_calls=0,
        captured_outputs=[],
        script_fail_lines=(),
    )
    assert (v0, o0, d0) == ("PASS", "pass_unproved_fail_downgraded", ())

    # H1 FAIL with short evidence (< 12 chars) -> downgraded to PASS.
    vs, os_, ds, _ = validate_h1_submission(
        _H1VerdictPayload(
            verdict="FAIL",
            summary="Short.",
            passing_checks=[],
            defects=[
                _H1DefectPayload(
                    check_name="check_total",
                    expected="42",
                    actual="0",
                    observed_evidence="too short",
                )
            ],
        ),
        inspection_calls=1,
        captured_outputs=["too short"],
        script_fail_lines=(),
    )
    assert (vs, os_, ds) == ("PASS", "pass_unproved_fail_downgraded", ())

    # H1 FAIL with ungrounded prose (not in captured outputs, no FAIL: line) -> downgraded.
    vu, ou, du, _ = validate_h1_submission(
        _H1VerdictPayload(
            verdict="FAIL",
            summary="Speculation.",
            passing_checks=[],
            defects=[
                _H1DefectPayload(
                    check_name="check_format",
                    expected="bold title",
                    actual="unbolded title text",
                    observed_evidence="The title styling looks inconsistent with expectations",
                )
            ],
        ),
        inspection_calls=1,
        captured_outputs=["PASS: check_value | value=42"],
        script_fail_lines=(),
    )
    assert (vu, ou, du) == ("PASS", "pass_unproved_fail_downgraded", ())

    # H1 FAIL grounded by substring in captured tool output -> FAIL accepted!
    vg, og, dg, _ = validate_h1_submission(
        _H1VerdictPayload(
            verdict="FAIL",
            summary="Value mismatch.",
            passing_checks=["check_header"],
            defects=[
                _H1DefectPayload(
                    check_name="check_value",
                    spec_quote="value=42",
                    expected="42",
                    actual="value=0",
                    observed_evidence="answer.txt read returned: value=0",
                    target_path="answer.txt",
                )
            ],
        ),
        inspection_calls=1,
        captured_outputs=["File answer.txt contents: value=0\n"],
        script_fail_lines=(),
    )
    assert vg == "FAIL" and og == "fail" and len(dg) == 1

    # H1 FAIL grounded by verify_contract.py FAIL: line -> FAIL accepted!
    vf, of, df, _ = validate_h1_submission(
        _H1VerdictPayload(
            verdict="FAIL",
            summary="Script failed.",
            passing_checks=[],
            defects=[
                _H1DefectPayload(
                    check_name="check_sum",
                    expected="100",
                    actual="95",
                    observed_evidence="verify_contract reported sum mismatch 95 vs 100",
                )
            ],
        ),
        inspection_calls=1,
        captured_outputs=[],
        script_fail_lines=('FAIL: check_sum | SPEC="sum=100" | EXPECTED=100 | ACTUAL=95',),
    )
    assert vf == "FAIL" and of == "fail" and len(df) == 1

    # H2 FAIL with 0 images inspected -> downgraded to PASS.
    h2v0, h2o0, h2d0 = validate_h2_submission(
        _H2VerdictPayload(
            verdict="FAIL",
            summary="Looks clipped",
            defects=[_H2DefectPayload(target="slide 2", issue="Legend overlaps chart title text")],
        ),
        images_inspected=0,
    )
    assert (h2v0, h2o0, h2d0) == ("PASS", "pass_unproved_fail_downgraded", ())

    # H2 FAIL with >=1 image inspected + >=12 char issue -> FAIL accepted!
    h2v1, h2o1, h2d1 = validate_h2_submission(
        _H2VerdictPayload(
            verdict="FAIL",
            summary="Overlap on slide 2",
            defects=[
                _H2DefectPayload(
                    target="slide 2",
                    issue="Legend box overlaps the bottom axis label text",
                    crop_path="defect_1.png",
                )
            ],
        ),
        images_inspected=1,
    )
    assert h2v1 == "FAIL" and h2o1 == "fail" and len(h2d1) == 1


def test_h2_crop_validation_confinement_size_and_resize(tmp_path: Path) -> None:
    h2_dir = tmp_path / "h2"
    outside_dir = tmp_path / "outside"
    h2_dir.mkdir()
    outside_dir.mkdir()

    # Valid large image (2000x1000) -> resized <= 1280px.
    crop1 = h2_dir / "defect_1.png"
    crop1.write_bytes(_png_bytes(2000, 1000, (200, 30, 30)))

    # Valid small image.
    crop2 = h2_dir / "sub" / "defect_2.png"
    crop2.parent.mkdir()
    crop2.write_bytes(_png_bytes(400, 300, (30, 200, 30)))

    # Third valid image (exceeds MAX_H2_CROPS = 2).
    crop3 = h2_dir / "defect_3.png"
    crop3.write_bytes(_png_bytes(200, 200))

    # Outside file + symlink escape + traversal + invalid bytes.
    outside_png = outside_dir / "secret.png"
    outside_png.write_bytes(_png_bytes(100, 100))
    symlink_escape = h2_dir / "escape.png"
    symlink_escape.symlink_to(outside_png)
    bad_bytes = h2_dir / "corrupt.png"
    bad_bytes.write_bytes(b"not a png file")

    defects = [
        VisualDefect(
            target="traversal", issue="Traversal attempt crop", crop_path="../outside/secret.png"
        ),
        VisualDefect(target="symlink", issue="Symlink escape attempt crop", crop_path="escape.png"),
        VisualDefect(target="corrupt", issue="Corrupt image bytes crop", crop_path="corrupt.png"),
        VisualDefect(
            target="slide 1", issue="Oversized chart title clipped", crop_path="defect_1.png"
        ),
        VisualDefect(target="slide 2", issue="Axis legend overlaps bar plot", crop_path=str(crop2)),
        VisualDefect(
            target="slide 3", issue="Extra defect beyond 2-crop cap", crop_path="defect_3.png"
        ),
    ]
    images, labels = load_validated_h2_crops(defects, h2_dir=h2_dir)
    assert len(images) == 2
    assert labels == ("slide 1 (defect_1.png)", "slide 2 (sub/defect_2.png)")
    # Verify large crop was downscaled <= H2_IMAGE_MAX_EDGE (1280px).
    import base64

    with Image.open(io.BytesIO(base64.b64decode(images[0].data))) as img:
        assert max(img.size) <= H2_IMAGE_MAX_EDGE


@pytest.mark.asyncio
async def test_budget_gated_host_tool_and_browser_inspect_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed_details: list[dict[str, Any]] = []
    calls = {"n": 0}

    async def inner_exec(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        del args
        calls["n"] += 1
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="eval",
            content=[TextContent(text="ok")],
            details={"sandbox_mode": "seatbelt"},
        )

    raw_tool = AgentTool(name="eval", description="ro", approval_tier="read", execute=inner_exec)
    budget_state = {"refuse": False}

    wrapped = _wrap_budget_gated_host_tool(
        raw_tool,
        lambda _name, _args: (
            "Reserved final request: call submit_verdict now." if budget_state["refuse"] else None
        ),
        on_result=lambda _n, _a, res: observed_details.append(dict(res.details or {})),
    )

    res1 = await wrapped.execute("c1", {"code": "1+1"}, None, None, None)  # type: ignore[arg-type]
    assert res1.is_error is False
    assert calls["n"] == 1
    assert observed_details == [{"sandbox_mode": "seatbelt"}]

    budget_state["refuse"] = True
    res2 = await wrapped.execute("c2", {"code": "2+2"}, None, None, None)  # type: ignore[arg-type]
    assert res2.is_error is False  # Clean non-error refusal cue!
    assert res2.details and res2.details.get("budget_refused") is True
    assert isinstance(res2.content[0], TextContent)
    assert "submit_verdict" in res2.content[0].text
    assert calls["n"] == 1  # Inner tool NEVER executed!
    assert len(observed_details) == 1

    # Standalone browser_inspect host tool delegates cleanly to verifier_browser.
    fake_img = ImageContent(data="AAAA", mime_type="image/png")

    async def fake_inspect(target: str, *, secrets: Any = ()) -> BrowserInspectResult:
        del secrets
        return BrowserInspectResult(
            images=[fake_img],
            summary=f"Tab {target} DOM ok",
            tabs=(),
        )

    monkeypatch.setattr(
        "local_operator.harness.contract_verifier.inspect_local_browser", fake_inspect
    )
    btool = build_browser_inspect_tool()
    assert btool.name == BROWSER_INSPECT_TOOL_NAME
    assert btool.approval_tier == "read"
    bres = await btool.execute("b1", {"target": "0"}, None, None, None)  # type: ignore[arg-type]
    assert bres.is_error is False
    assert len(bres.content) == 2
    assert isinstance(bres.content[1], ImageContent)
    bad_bres = await btool.execute(
        "b2", {"target": "   "}, None, None, None  # type: ignore[arg-type]
    )
    assert bad_bres.is_error is True


def test_repair_handoff_and_recheck_prompt_formatting(tmp_path: Path) -> None:
    secret = "tok-secret-11223344"
    script_path = tmp_path / "verify_contract.py"
    h1 = H1Verdict(
        ran=True,
        verdict="FAIL",
        outcome="fail",
        defects=(
            ContractDefect(
                check_name="check_total",
                spec_quote=f"total must equal 42 (not {secret})",
                expected="42",
                actual="0",
                observed_evidence="verify_contract printed actual=0",
                target_path="report.txt",
            ),
        ),
        passing_checks=("check_header", "check_rows"),
        script_written=True,
        script_path=script_path,
    )
    h2 = H2Verdict(
        ran=True,
        verdict="FAIL",
        outcome="fail",
        defects=(
            VisualDefect(
                target="chart.png",
                issue="Y-axis label is clipped at left border",
                expected="Full Y-axis label visible",
            ),
        ),
    )
    handoff = build_contract_repair_handoff(
        h1, h2, crop_labels=("chart.png (crop1.png)",), secrets=(secret,)
    )
    assert secret not in handoff
    assert "FAIL: check_total" in handoff
    assert str(script_path) in handoff
    assert "VISUAL / SPATIAL DEFECTS (H2)" in handoff
    assert "DO-NO-HARM LOCK" in handoff
    assert "PASS: check_header" in handoff
    assert "Orthogonal verification" in handoff
    assert "Empirical disproof escape valve" in handoff

    # Evaluate recheck result & residual prompt bounds.
    ok_res = ReadonlyScriptResult(
        ok=True,
        returncode=0,
        stdout="PASS: check_total | 42\n",
        stderr="",
        timed_out=False,
        sandbox_mode="seatbelt",
    )
    assert evaluate_contract_recheck_result(ok_res) == (True, ())

    fail_line = f'FAIL: check_total | SPEC="42" | EXPECTED=42 | ACTUAL=0 ({secret})'
    bad_res = ReadonlyScriptResult(
        ok=False,
        returncode=1,
        stdout=fail_line + "\n",
        stderr="",
        timed_out=False,
        sandbox_mode="seatbelt",
    )
    passed, lines = evaluate_contract_recheck_result(bad_res)
    assert passed is False and len(lines) == 1
    assert parse_contract_script_fail_lines(bad_res.stdout) == (fail_line,)

    # Exit 0 WITH a FAIL: line still fails recheck!
    zero_exit_fail = ReadonlyScriptResult(
        ok=True,
        returncode=0,
        stdout=fail_line + "\n",
        stderr="",
        timed_out=False,
        sandbox_mode="seatbelt",
    )
    assert evaluate_contract_recheck_result(zero_exit_fail)[0] is False

    # Oversized residual output is bounded <= 3,000 chars and scrubbed.
    long_lines = [f"FAIL: check_{i} | " + ("x" * 200) + secret for i in range(30)]
    followup = build_contract_recheck_followup_prompt(
        bad_res, long_lines, script_path=script_path, secrets=(secret,)
    )
    assert secret not in followup
    assert len(followup) <= CONTRACT_RECHECK_RESIDUAL_MAX_CHARS


# ---------------------------------------------------------------------------
# 2. Real-path End-to-End H1 (real ro-eval!) -> Warm Repair -> $0.000 Round-2
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_e2e_h1_real_ro_eval_catches_defect_warm_repair_fixes_and_round2_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real H1 child runs real ``ro-eval``, writes ``verify_contract.py``,
    withholds parent's closing summary ``M_last``, triggers warm repair with
    12-request budget, and ``$0.000`` Round-2 re-check passes & cleans up.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_e2e_h1"))
    monkeypatch.setattr(
        "local_operator.harness.verifier_browser.fetch_loopback_cdp_tabs",
        lambda **_kw: [],
    )
    ws = tmp_path / "ws_e2e_h1"
    ws.mkdir()
    (ws / "spec.txt").write_text("target_value=42\n", encoding="utf-8")

    parent_step = 0
    h1_step = 0
    seen_h1_prompts: list[str] = []
    seen_h1_tools: list[set[str]] = []
    seen_h1_efforts: list[str | None] = []
    captured_contract_dir: list[Path] = []
    installed_budgets: list[ScopedRequestBudget] = []

    author_summary = "UNIQUE_AUTHOR_SUMMARY_M_LAST_CLAIMS_42"

    def respond(req: ChatRequest) -> list[Any]:
        nonlocal parent_step, h1_step
        first_user_text = ""
        for m in req.messages:
            if isinstance(m, Message) and m.role == "user":
                first_user_text = m.text or ""
                break

        if "[role: contract_verifier]" in first_user_text:
            h1_step += 1
            seen_h1_prompts.append(first_user_text)
            seen_h1_tools.append({t.name for t in req.tools})
            seen_h1_efforts.append(req.model.reasoning_effort)
            if h1_step == 1:
                code = (
                    "from pathlib import Path\n"
                    "import sys\n"
                    "script = RO_SCRATCH_DIR / 'verify_contract.py'\n"
                    "script.write_text('''\n"
                    "from pathlib import Path\n"
                    "import sys\n"
                    "failures = []\n"
                    "def check_answer():\n"
                    "    txt = Path('answer.txt').read_text(encoding='utf-8').strip()\n"
                    "    if txt == 'target_value=42':\n"
                    "        print('PASS: check_answer | answer.txt matches target_value=42')\n"
                    "    else:\n"
                    "        failures.append('check_answer')\n"
                    "        print(\n"
                    "            f'FAIL: check_answer | SPEC=\"target_value=42\" | '\n"
                    "            f'EXPECTED=target_value=42 | ACTUAL={txt}'\n"
                    "        )\n"
                    "if __name__ == '__main__':\n"
                    "    check_answer()\n"
                    "    sys.exit(1 if failures else 0)\n"
                    "'''.strip() + '\\n', encoding='utf-8')\n"
                    "ns = {'__name__': '__main__', '__file__': str(script), "
                    "'RO_SCRATCH_DIR': RO_SCRATCH_DIR}\n"
                    "exec(compile(script.read_text('utf-8'), str(script), 'exec'), ns)\n"
                )
                return _tool_turn("eval", {"code": code}, call_id="h1-eval-1", cost=0.015)
            return _tool_turn(
                SUBMIT_VERDICT_TOOL_NAME,
                {
                    "verdict": "FAIL",
                    "summary": "answer.txt has wrong value 0 instead of 42.",
                    "passing_checks": [],
                    "defects": [
                        {
                            "check_name": "check_answer",
                            "spec_quote": "target_value=42",
                            "expected": "target_value=42",
                            "actual": "target_value=0",
                            "observed_evidence": (
                                "verify_contract.py printed FAIL: check_answer | "
                                "ACTUAL=target_value=0"
                            ),
                            "target_path": "answer.txt",
                        }
                    ],
                },
                call_id="h1-verdict",
                cost=0.01,
            )

        parent_step += 1
        if parent_step <= 5:
            return _tool_turn("read", {"path": "spec.txt"}, call_id=f"p-r{parent_step}")
        if parent_step == 6:
            return _tool_turn(
                "write",
                {"path": "answer.txt", "content": "target_value=0\n"},
                call_id="p-w1",
            )
        if parent_step == 7:
            return _text_turn(author_summary)
        if parent_step == 8:
            # Repair turn! Capture active contract_dir before cleanup.
            if sess._turn_contract_verify_dir is not None:
                captured_contract_dir.append(sess._turn_contract_verify_dir)
            last_text = req.messages[-1].text or ""
            assert "FAIL: check_answer" in last_text
            assert "verify_contract.py" in last_text
            return _tool_turn(
                "write",
                {"path": "answer.txt", "content": "target_value=42\n"},
                call_id="p-fix",
            )
        return _text_turn("Fixed answer.txt to target_value=42 and verified on disk.")

    sess = Session(
        model=VISION_MODEL,
        stream_fn=ForkableBudgetStream(respond),
        tools=_make_workspace_tools(ws),
        transcript=Transcript(tmp_path / "sess_e2e_h1"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess.set_completion_verification("auto", strategy="deterministic")
    sess.set_completion_verification_context(remaining_wall_s_provider=lambda: 600.0)
    orig_install = sess.install_scoped_request_budget

    def rec_install(b: ScopedRequestBudget) -> Callable[[], None]:
        installed_budgets.append(b)
        return orig_install(b)

    monkeypatch.setattr(sess, "install_scoped_request_budget", rec_install)

    try:
        await sess.prompt("Copy target_value=42 from spec.txt into answer.txt.")
    finally:
        await sess.dispose()

    # 1. Blindness + Parity + Tool Surface (0 browser_inspect schema when no tabs!).
    assert h1_step == 2
    assert author_summary not in seen_h1_prompts[0]
    assert BROWSER_INSPECT_TOOL_NAME not in seen_h1_tools[0]
    assert {"eval", SUBMIT_VERDICT_TOOL_NAME} == seen_h1_tools[0]
    assert "write" not in seen_h1_tools[0]
    assert seen_h1_efforts == ["medium", "medium"]

    # 2. Repair budget was 12 requests, enforced on capped run; Round-2 passed at $0.000!
    assert len(installed_budgets) == 1
    assert installed_budgets[0].scope == "contract-verify-repair"
    assert installed_budgets[0].max_requests == 12
    assert installed_budgets[0].enforced is True
    assert (ws / "answer.txt").read_text(encoding="utf-8").strip() == "target_value=42"

    # 3. Ephemeral contract_dir was cleaned up immediately after Round-2 pass!
    assert len(captured_contract_dir) == 1
    assert not captured_contract_dir[0].exists()

    # 4. Telemetry accuracy (all H1 + Repair + Round-2 fields).
    tel = sess.completion_verification_telemetry
    assert tel["contract_verifier_ran"] is True
    assert tel["contract_verifier_verdict"] == "FAIL"
    assert tel["contract_verifier_outcome"] == "fail"
    assert tel["contract_verifier_defect_count"] == 1
    assert tel["contract_verifier_requests"] == 2
    assert tel["contract_verifier_cost_usd"] == pytest.approx(0.025)
    assert tel["contract_verifier_sandbox_mode"] in {"seatbelt", "landlock", "audithook_only"}
    assert tel["contract_verifier_script_written"] is True
    assert tel["visual_inspector_ran"] is False
    assert tel["contract_repair_triggered"] is True
    assert tel["contract_repair_requests"] >= 2
    assert tel["contract_repair_budget_hit"] is False
    assert tel["contract_repair_edited"] is True
    assert tel["deterministic_recheck_ran"] is True
    assert tel["deterministic_recheck_passed"] is True
    assert tel["deterministic_recheck_followup_triggered"] is False
    assert tel["deterministic_recheck_followup_requests"] == 0


@pytest.mark.asyncio
async def test_e2e_round2_residual_followup_max_one_and_empirical_disproof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Case A: Repair leaves residual failure -> exactly ONE 6-req follow-up fires,
    then stops even if still failing.
    Case B: Repair inspects via read without editing (empirical disproof) -> zero
    follow-up spin, clean exit & cleanup.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_r2_cases"))
    monkeypatch.setattr(
        "local_operator.harness.verifier_browser.fetch_loopback_cdp_tabs",
        lambda **_kw: [],
    )

    # --- Case A: Residual failure triggers max-1 6-request follow-up ---
    ws_a = tmp_path / "ws_a"
    ws_a.mkdir()
    (ws_a / "src.txt").write_text("ok\n", encoding="utf-8")
    p_a = 0
    h1_a = 0
    budgets_a: list[ScopedRequestBudget] = []

    def respond_a(req: ChatRequest) -> list[Any]:
        nonlocal p_a, h1_a
        first_u = next(
            (m.text or "" for m in req.messages if isinstance(m, Message) and m.role == "user"),
            "",
        )
        if "[role: contract_verifier]" in first_u:
            h1_a += 1
            if h1_a == 1:
                code = (
                    "script = RO_SCRATCH_DIR / 'verify_contract.py'\n"
                    "script.write_text(\n"
                    "    'from pathlib import Path\\nimport sys\\n'\n"
                    "    'v = Path(\"out.txt\").read_text().strip()\\n'\n"
                    "    'if v != \"GOOD\":\\n'\n"
                    "    '    print(f\"FAIL: check_out | SPEC=GOOD | '\n"
                    "    'EXPECTED=GOOD | ACTUAL={v}\")\\n'\n"
                    "    '    sys.exit(1)\\n'\n"
                    "    'print(\"PASS: check_out | GOOD\")\\n'\n"
                    ")\n"
                    "src = script.read_text()\n"
                    "exec(compile(src, str(script), 'exec'), {'__name__': '__main__'})\n"
                )
                return _tool_turn("eval", {"code": code}, call_id="a-h1-e")
            return _tool_turn(
                SUBMIT_VERDICT_TOOL_NAME,
                {
                    "verdict": "FAIL",
                    "summary": "out.txt != GOOD",
                    "passing_checks": [],
                    "defects": [
                        {
                            "check_name": "check_out",
                            "expected": "GOOD",
                            "actual": "BAD1",
                            "observed_evidence": "FAIL: check_out | ACTUAL=BAD1",
                        }
                    ],
                },
                call_id="a-h1-v",
            )
        p_a += 1
        if p_a <= 5:
            return _tool_turn("read", {"path": "src.txt"}, call_id=f"a-r{p_a}")
        if p_a == 6:
            return _tool_turn("write", {"path": "out.txt", "content": "BAD1\n"}, call_id="a-w1")
        if p_a == 7:
            return _text_turn("Done initial.")
        if p_a == 8:
            # First repair writes BAD2 (edited=True, still fails Round-2!).
            return _tool_turn("write", {"path": "out.txt", "content": "BAD2\n"}, call_id="a-w2")
        if p_a == 9:
            return _text_turn("Tried repair 1.")
        if p_a == 10:
            # Round-2 follow-up prompt arrives with ONLY residual FAIL: line!
            assert "FAIL: check_out" in (req.messages[-1].text or "")
            assert "ACTUAL=BAD2" in (req.messages[-1].text or "")
            # Still writes BAD3 -> must NOT loop a second time (hard max 1)!
            return _tool_turn("write", {"path": "out.txt", "content": "BAD3\n"}, call_id="a-w3")
        return _text_turn("Done follow-up.")

    sess_a = Session(
        model=TEXT_MODEL,
        stream_fn=ForkableBudgetStream(respond_a),
        tools=_make_workspace_tools(ws_a),
        transcript=Transcript(tmp_path / "sess_a"),
        cwd=str(ws_a),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess_a.set_completion_verification("auto", strategy="deterministic")
    sess_a.set_completion_verification_context(remaining_wall_s_provider=lambda: 600.0)
    orig_a = sess_a.install_scoped_request_budget
    monkeypatch.setattr(
        sess_a, "install_scoped_request_budget", lambda b: (budgets_a.append(b), orig_a(b))[1]
    )
    try:
        await sess_a.prompt("Write GOOD to out.txt.")
    finally:
        await sess_a.dispose()

    assert [b.scope for b in budgets_a] == ["contract-verify-repair", "contract-verify-recheck"]
    assert [b.max_requests for b in budgets_a] == [12, 6]
    assert p_a == 11  # Stopped cleanly after max-1 follow-up!
    tel_a = sess_a.completion_verification_telemetry
    assert tel_a["deterministic_recheck_ran"] is True
    assert tel_a["deterministic_recheck_passed"] is False
    assert tel_a["deterministic_recheck_followup_triggered"] is True
    assert tel_a["deterministic_recheck_followup_requests"] >= 2
    assert sess_a._turn_contract_verify_dir is None

    # --- Case B: Empirical disproof escape valve (read-only tool call, zero edits -> no spin!) ---
    ws_b = tmp_path / "ws_b"
    ws_b.mkdir()
    (ws_b / "src.txt").write_text("ACTUAL_SOURCE_OK\n", encoding="utf-8")
    p_b = 0
    h1_b = 0
    budgets_b: list[ScopedRequestBudget] = []

    def respond_b(req: ChatRequest) -> list[Any]:
        nonlocal p_b, h1_b
        first_u = next(
            (m.text or "" for m in req.messages if isinstance(m, Message) and m.role == "user"),
            "",
        )
        if "[role: contract_verifier]" in first_u:
            h1_b += 1
            if h1_b == 1:
                code = (
                    "script = RO_SCRATCH_DIR / 'verify_contract.py'\n"
                    "script.write_text(\n"
                    "    'import sys\\n'\n"
                    "    'print(\"FAIL: bogus | SPEC=x | EXPECTED=1 | ACTUAL=2\")\\n'\n"
                    "    'sys.exit(1)\\n'\n"
                    ")\n"
                    "src = script.read_text()\n"
                    "exec(compile(src, str(script), 'exec'), {'__name__': '__main__'})\n"
                )
                return _tool_turn("eval", {"code": code}, call_id="b-h1-e")
            return _tool_turn(
                SUBMIT_VERDICT_TOOL_NAME,
                {
                    "verdict": "FAIL",
                    "summary": "Bogus failure",
                    "passing_checks": [],
                    "defects": [
                        {
                            "check_name": "bogus",
                            "expected": "1",
                            "actual": "2",
                            "observed_evidence": "FAIL: bogus | EXPECTED=1 | ACTUAL=2",
                        }
                    ],
                },
                call_id="b-h1-v",
            )
        p_b += 1
        if p_b <= 5:
            return _tool_turn("read", {"path": "src.txt"}, call_id=f"b-r{p_b}")
        if p_b == 6:
            return _tool_turn(
                "write", {"path": "out.txt", "content": "ACTUAL_SOURCE_OK\n"}, call_id="b-w"
            )
        if p_b == 7:
            return _text_turn("Done.")
        if p_b == 8:
            # Author reads primary source without editing -> empirical disproof!
            return _tool_turn("read", {"path": "src.txt"}, call_id="b-disproof-read")
        return _text_turn(
            "Primary source src.txt states ACTUAL_SOURCE_OK; leaving out.txt untouched."
        )

    sess_b = Session(
        model=TEXT_MODEL,
        stream_fn=ForkableBudgetStream(respond_b),
        tools=_make_workspace_tools(ws_b),
        transcript=Transcript(tmp_path / "sess_b"),
        cwd=str(ws_b),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess_b.set_completion_verification("auto", strategy="deterministic")
    orig_b = sess_b.install_scoped_request_budget
    monkeypatch.setattr(
        sess_b, "install_scoped_request_budget", lambda b: (budgets_b.append(b), orig_b(b))[1]
    )
    try:
        await sess_b.prompt("Copy src.txt to out.txt.")
    finally:
        await sess_b.dispose()

    assert [b.scope for b in budgets_b] == ["contract-verify-repair"]
    assert budgets_b[0].enforced is False  # PR #5622 uncapped session!
    tel_b = sess_b.completion_verification_telemetry
    assert tel_b["contract_repair_edited"] is False
    assert tel_b["deterministic_recheck_ran"] is True
    assert tel_b["deterministic_recheck_passed"] is False
    assert tel_b["deterministic_recheck_followup_triggered"] is False
    assert sess_b._turn_contract_verify_dir is None


@pytest.mark.asyncio
async def test_e2e_h2_parallel_visual_crop_forwarding_browser_tool_and_pass_zero_pollution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When a visual deliverable (PNG) exists and open CDP tabs exist:
    - H1 & H2 run concurrently via asyncio.gather.
    - ``browser_inspect`` IS attached to BOTH H1 & H2 when ``open_tabs`` non-empty.
    - H2 inspects image via ``ro-eval`` (``show_image``) and saves a crop PNG inside
      ``h2_dir`` -> forwarded as ``ImageContent`` block into parent warm repair!
    - Unproved H1 FAIL is downgraded cleanly to PASS (no H1 defects, only H2 crop).
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_h2"))
    monkeypatch.setattr(
        "local_operator.harness.verifier_browser.fetch_loopback_cdp_tabs",
        lambda **_kw: [{"index": "0", "title": "Preview", "url": "http://127.0.0.1:8080/"}],
    )
    ws = tmp_path / "ws_h2"
    ws.mkdir()
    (ws / "data.txt").write_text("x=1\n", encoding="utf-8")

    p_step = 0
    h1_step = 0
    h2_step = 0
    h1_tool_names: set[str] = set()
    h2_tool_names: set[str] = set()
    repair_images_seen: list[int] = []

    def respond(req: ChatRequest) -> list[Any]:
        nonlocal p_step, h1_step, h2_step
        first_u = next(
            (m.text or "" for m in req.messages if isinstance(m, Message) and m.role == "user"),
            "",
        )
        if "[role: contract_verifier]" in first_u:
            h1_step += 1
            h1_tool_names.update(t.name for t in req.tools)
            # Submit unproved FAIL with 0 inspection calls -> Proof Gate downgrades to PASS!
            return _tool_turn(
                SUBMIT_VERDICT_TOOL_NAME,
                {
                    "verdict": "FAIL",
                    "summary": "Unproved speculation",
                    "passing_checks": [],
                    "defects": [
                        {
                            "check_name": "guess",
                            "expected": "foo",
                            "actual": "bar",
                            "observed_evidence": "speculative claim with no tool inspection",
                        }
                    ],
                },
                call_id="h1-unproved",
                cost=0.005,
            )

        if "[role: visual_inspector]" in first_u:
            if "TARGETED POST-REPAIR VISUAL RE-VERIFICATION" in first_u:
                return _tool_turn(
                    SUBMIT_VERDICT_TOOL_NAME,
                    {"verdict": "PASS", "summary": "Legend fixed.", "defects": []},
                    call_id="h2-recheck-pass",
                    cost=0.002,
                )
            h2_step += 1
            h2_tool_names.update(t.name for t in req.tools)
            if h2_step == 1:
                code = (
                    "from PIL import Image\n"
                    "img = Image.open('chart.png')\n"
                    "crop = img.crop((0, 0, 60, 40))\n"
                    "crop_path = RO_SCRATCH_DIR / 'defect_crop.png'\n"
                    "crop.save(crop_path)\n"
                    "show_image(crop_path, caption='Clipped legend')\n"
                )
                return _tool_turn("eval", {"code": code}, call_id="h2-eval-1", cost=0.008)
            return _tool_turn(
                SUBMIT_VERDICT_TOOL_NAME,
                {
                    "verdict": "FAIL",
                    "summary": "Legend clipped on chart.png",
                    "defects": [
                        {
                            "target": "chart.png",
                            "issue": "Chart legend text is clipped along the top edge",
                            "expected": "Full unclipped legend",
                            "crop_path": "defect_crop.png",
                        }
                    ],
                },
                call_id="h2-verdict",
                cost=0.004,
            )

        p_step += 1
        if p_step <= 4:
            return _tool_turn("read", {"path": "data.txt"}, call_id=f"p-r{p_step}")
        if p_step == 5:
            return _tool_turn("write", {"path": "chart.png", "content": ""}, call_id="p-w-png")
        if p_step == 6:
            # Parent inspects chart.png first -> Step 2.30 stays silent, Step 2.35 runs H1+H2!
            return _tool_turn("read", {"path": "chart.png"}, call_id="p-inspect-png")
        if p_step == 7:
            return _text_turn("Rendered chart.png.")
        if p_step == 8:
            # Inspect the repair handoff message: must carry H2 crop ImageContent!
            last_msg = req.messages[-1]
            imgs = [b for b in last_msg.content if isinstance(b, ImageContent)]
            repair_images_seen.append(len(imgs))
            assert "VISUAL / SPATIAL DEFECTS (H2)" in (last_msg.text or "")
            return _tool_turn("write", {"path": "chart.png", "content": ""}, call_id="p-fix-png")
        return _text_turn("Fixed chart.png layout.")

    from local_operator.harness import contract_verifier as _cv_mod

    _orig_run_cv = _cv_mod.run_contract_verification

    async def _legacy_cold_run_cv(**kwargs: Any) -> Any:
        kwargs["prefer_warm"] = False
        kwargs["mode"] = "legacy_dual"
        return await _orig_run_cv(**kwargs)

    monkeypatch.setattr(_cv_mod, "run_contract_verification", _legacy_cold_run_cv)

    sess = Session(
        model=VISION_MODEL,
        stream_fn=ForkableBudgetStream(respond),
        tools=_make_workspace_tools(ws),
        transcript=Transcript(tmp_path / "sess_h2"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    monkeypatch.setattr(sess, "_can_run_warm_prefix_verifier", lambda: False)
    sess.set_completion_verification("auto", strategy="deterministic")
    try:
        await sess.prompt("Create chart.png from data.txt.")
    finally:
        await sess.dispose()

    assert BROWSER_INSPECT_TOOL_NAME in h1_tool_names
    assert BROWSER_INSPECT_TOOL_NAME in h2_tool_names
    assert repair_images_seen == [1]

    tel = sess.completion_verification_telemetry
    # H1 unproved FAIL downgraded cleanly to PASS!
    assert tel["contract_verifier_ran"] is True
    assert tel["contract_verifier_verdict"] == "PASS"
    assert tel["contract_verifier_outcome"] == "pass_unproved_fail_downgraded"
    assert tel["contract_verifier_defect_count"] == 0
    # H2 ran in parallel, caught defect, attached 1 crop!
    assert tel["visual_inspector_ran"] is True
    assert tel["visual_inspector_verdict"] == "FAIL"
    assert tel["visual_inspector_outcome"] == "fail"
    assert tel["visual_inspector_defect_count"] == 1
    assert tel["visual_inspector_crops_attached"] == 1
    assert tel["visual_inspector_requests"] == 2
    assert tel["visual_inspector_cost_usd"] == pytest.approx(0.012)
    assert tel["contract_repair_triggered"] is True
    assert tel["contract_repair_edited"] is True
    # MAJOR-1: Step 2.30 visual-inspection-gate must NOT chain after Step 2.35 repair!
    assert p_step == 9
    assert tel["visual_gate_triggered_count"] == 0
    assert tel["visual_gate_requests"] == 0


@pytest.mark.asyncio
async def test_e2e_h1_budget_wrapper_reserves_final_request_for_submit_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Host-tool budget wrapper refuses ``eval`` once ``requests >= max_requests - 1``
    with a clean non-error cue while ``submit_verdict`` remains ungated and succeeds.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_budget_wrap"))
    from local_operator.harness.contract_verifier import run_contract_verification

    ws = tmp_path / "ws_bwrap"
    ws.mkdir()
    (ws / "a.txt").write_text("hello\n", encoding="utf-8")

    child_turn = 0
    saw_refusal_cue = False

    def respond(req: ChatRequest) -> list[Any]:
        nonlocal child_turn, saw_refusal_cue
        child_turn += 1
        if child_turn == 1:
            return _tool_turn("eval", {"code": "print('pass1')"}, call_id="bw-1")
        if child_turn == 2:
            # At max_requests=3, request 2 triggers budget refusal cue (2 >= 3 - 1)!
            return _tool_turn("eval", {"code": "print('should not run')"}, call_id="bw-2")
        # Request 3 sees clean non-error refusal cue and calls submit_verdict alone!
        last_tool = next(
            (m for m in reversed(req.messages) if isinstance(m, Message) and m.role == "tool"),
            None,
        )
        if last_tool is not None:
            assert last_tool.is_error is False
            if "Inspection budget reached" in (last_tool.text or ""):
                saw_refusal_cue = True
        return _tool_turn(
            SUBMIT_VERDICT_TOOL_NAME,
            {
                "verdict": "PASS",
                "summary": "Verified cleanly.",
                "passing_checks": ["c1"],
                "defects": [],
            },
            call_id="bw-v",
        )

    sess = Session(
        model=TEXT_MODEL,
        stream_fn=ForkableBudgetStream(respond),
        tools=_make_workspace_tools(ws),
        transcript=Transcript(tmp_path / "sess_bwrap"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    try:
        outcome = await run_contract_verification(
            parent_session=sess,
            request_text="Check a.txt",
            mutated_entries=["a.txt (new, 6B)"],
            needs_visual_audit=False,
            h1_max_requests=3,
        )
        cleanup_contract_dir(outcome.contract_dir)
    finally:
        await sess.dispose()

    assert saw_refusal_cue is True
    assert outcome.h1.verdict == "PASS"
    assert outcome.h1.outcome == "pass"
    assert outcome.h1.inspection_calls == 1  # Second eval was refused, NOT counted!
    assert outcome.h1.requests <= 3


@pytest.mark.asyncio
async def test_trigger_gate_boundaries_clean_pass_and_step245_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify exact Step 2.35 trigger boundaries, zero-pollution PASS, #5622 mode=off
    default, and Step 2.45 fallback only when Step 2.35 did not trigger repair.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_gates"))
    monkeypatch.setattr(
        "local_operator.harness.verifier_browser.fetch_loopback_cdp_tabs",
        lambda **_kw: [],
    )
    ws = tmp_path / "ws_gates"
    ws.mkdir()
    (ws / "in.txt").write_text("ok\n", encoding="utf-8")

    # 1. Default Session.__init__ keeps _completion_verification_mode == "off" (#5622).
    s_def = Session(
        model=TEXT_MODEL,
        stream_fn=ForkableBudgetStream(lambda _r: _text_turn("ok")),
        tools=_make_workspace_tools(ws),
        transcript=Transcript(tmp_path / "t_def"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    try:
        assert s_def.completion_verification_mode == "off"
        assert s_def._completion_verification_strategy == "deterministic"
    finally:
        await s_def.dispose()

    # 2. < 3 tool calls skips Step 2.35; uncapped empty sandbox with 0 mutations/0 GUI also skips.
    empty_ws = tmp_path / "ws_gates_empty"
    empty_ws.mkdir()
    for label, count, do_write, target_ws in (
        ("2_tools_with_write", 2, True, ws),
        ("3_reads_empty_sandbox", 3, False, empty_ws),
    ):
        st = 0

        def reply_skip(_r: ChatRequest, c: int = count, w: bool = do_write) -> list[Any]:
            nonlocal st
            st += 1
            if st <= c:
                if w and st == c:
                    return _tool_turn(
                        "write", {"path": "o.txt", "content": "hi\n"}, call_id=f"w{st}"
                    )
                return _tool_turn("read", {"path": "in.txt"}, call_id=f"r{st}")
            return _text_turn("Done.")

        s = Session(
            model=TEXT_MODEL,
            stream_fn=ForkableBudgetStream(reply_skip),
            tools=_make_workspace_tools(target_ws),
            transcript=Transcript(tmp_path / f"t_{label}"),
            cwd=str(target_ws),
            system_blocks_provider=lambda: ["stable", "env"],
        )
        s.set_completion_verification("auto", strategy="deterministic")
        try:
            await s.prompt("Do quick task.")
        finally:
            await s.dispose()
        assert s.completion_verification_telemetry["contract_verifier_ran"] is False

    # 3. Clean PASS adds ZERO extra parent turns, ZERO transcript pollution, and allows
    #    Step 2.45 $0 fallback if draft matches Step 2.45 pattern!
    p_pass = 0

    def reply_pass(req: ChatRequest) -> list[Any]:
        nonlocal p_pass
        first_u = next(
            (m.text or "" for m in req.messages if isinstance(m, Message) and m.role == "user"),
            "",
        )
        if "[role: contract_verifier]" in first_u:
            return _tool_turn(
                SUBMIT_VERDICT_TOOL_NAME,
                {
                    "verdict": "PASS",
                    "summary": "All good.",
                    "passing_checks": ["ok"],
                    "defects": [],
                },
                call_id="pass-v",
            )
        p_pass += 1
        if p_pass <= 5:
            return _tool_turn("read", {"path": "in.txt"}, call_id=f"pr{p_pass}")
        if p_pass == 6:
            return _tool_turn("write", {"path": "clean.txt", "content": "ok\n"}, call_id="pw")
        return _text_turn("All clean and finished.")

    s_pass = Session(
        model=TEXT_MODEL,
        stream_fn=ForkableBudgetStream(reply_pass),
        tools=_make_workspace_tools(ws),
        transcript=Transcript(tmp_path / "t_clean_pass"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    s_pass.set_completion_verification("auto", strategy="deterministic")
    try:
        await s_pass.prompt("Write clean.txt.")
    finally:
        await s_pass.dispose()

    assert p_pass == 7  # 0 extra parent turns!
    tel_p = s_pass.completion_verification_telemetry
    assert tel_p["contract_verifier_ran"] is True
    assert tel_p["contract_verifier_verdict"] == "PASS"
    assert tel_p["contract_repair_triggered"] is False
    assert tel_p["skipped_verification_triggered"] is False
    assert not any(
        "blind contract check" in (m.text or "")
        for m in s_pass._context.messages
        if isinstance(m, Message)
    )


@pytest.mark.asyncio
async def test_guest_worker_forwards_all_23_contract_verifier_telemetry_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify ``guest_worker.py`` forwards all 23 Gen 21B telemetry keys into
    ``outcome.json`` while keeping all legacy Gen 20 keys intact.
    """
    from local_operator.evaluation.guest_worker import (
        GuestWorkerConfig,
        run_guest_worker,
    )
    from local_operator.session.spec import SessionRoots, SessionSpec

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_gw_21b"))
    monkeypatch.setattr(
        "local_operator.harness.verifier_browser.fetch_loopback_cdp_tabs",
        lambda **_kw: [],
    )
    ws = tmp_path / "ws_gw_21b"
    ws.mkdir()
    (ws / "in.txt").write_text("expected=99\n", encoding="utf-8")

    p_step = 0
    h1_step = 0

    def respond(req: ChatRequest) -> list[Any]:
        nonlocal p_step, h1_step
        first_u = next(
            (m.text or "" for m in req.messages if isinstance(m, Message) and m.role == "user"),
            "",
        )
        if "[role: contract_verifier]" in first_u:
            h1_step += 1
            if h1_step == 1:
                code = (
                    "from pathlib import Path\n"
                    "script = RO_SCRATCH_DIR / 'verify_contract.py'\n"
                    "script.write_text(\n"
                    "    'from pathlib import Path\\nimport sys\\n'\n"
                    "    't = Path(\"out.txt\").read_text().strip()\\n'\n"
                    "    'if t == \"expected=99\":\\n'\n"
                    "    '    print(\"PASS: check_val | 99\")\\n'\n"
                    "    'else:\\n'\n"
                    "    '    print(f\"FAIL: check_val | SPEC=99 | '\n"
                    "    'EXPECTED=expected=99 | ACTUAL={t}\")\\n'\n"
                    "    '    sys.exit(1)\\n'\n"
                    ")\n"
                    "src = script.read_text()\n"
                    "exec(compile(src, str(script), 'exec'), {'__name__': '__main__'})\n"
                )
                return _tool_turn("eval", {"code": code}, call_id="gw-h1-e", cost=0.011)
            return _tool_turn(
                SUBMIT_VERDICT_TOOL_NAME,
                {
                    "verdict": "FAIL",
                    "summary": "wrong out.txt",
                    "passing_checks": [],
                    "defects": [
                        {
                            "check_name": "check_val",
                            "expected": "expected=99",
                            "actual": "expected=0",
                            "observed_evidence": "FAIL: check_val | ACTUAL=expected=0",
                        }
                    ],
                },
                call_id="gw-h1-v",
                cost=0.009,
            )
        p_step += 1
        if p_step <= 5:
            return _tool_turn("read", {"path": "in.txt"}, call_id=f"gw-r{p_step}")
        if p_step == 6:
            return _tool_turn(
                "write", {"path": "out.txt", "content": "expected=0\n"}, call_id="gw-w1"
            )
        if p_step == 7:
            return _text_turn("Done initial.")
        if p_step == 8:
            return _tool_turn(
                "write", {"path": "out.txt", "content": "expected=99\n"}, call_id="gw-w2"
            )
        return _text_turn("Fixed out.txt to expected=99.")

    real_session = Session(
        model=TEXT_MODEL,
        stream_fn=ForkableBudgetStream(respond),
        tools=_make_workspace_tools(ws),
        transcript=Transcript(tmp_path / "sess_gw_21b"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    real_session.set_completion_verification("auto", strategy="deterministic")

    @asynccontextmanager
    async def opener(spec: SessionSpec, *, roots: SessionRoots, mode: str = "own"):
        del spec, roots, mode
        try:
            yield real_session
        finally:
            await real_session.dispose()

    out_dir = tmp_path / "out_gw_21b"
    cfg = GuestWorkerConfig(
        instruction="Copy expected=99 from in.txt to out.txt.",
        provider="anthropic",
        model="claude-sonnet-4-6",
        reasoning_effort="high",
        output_dir=str(out_dir),
        config_dir=str(tmp_path / "cfg_gw_21b"),
        cwd=str(ws),
        max_usd=5.0,
        completion_verification="auto",
        completion_verification_strategy="deterministic",
        verifier_rounds=0,
        warm_audit_rounds=0,
    )
    outcome = await run_guest_worker(
        cfg,
        session_opener=opener,
        capture_screen_fn=lambda: _png_bytes(640, 480),
    )

    expected_23_keys = {
        "contract_verifier_ran",
        "contract_verifier_verdict",
        "contract_verifier_outcome",
        "contract_verifier_defect_count",
        "contract_verifier_requests",
        "contract_verifier_cost_usd",
        "contract_verifier_sandbox_mode",
        "contract_verifier_script_written",
        "visual_inspector_ran",
        "visual_inspector_verdict",
        "visual_inspector_outcome",
        "visual_inspector_defect_count",
        "visual_inspector_crops_attached",
        "visual_inspector_requests",
        "visual_inspector_cost_usd",
        "contract_repair_triggered",
        "contract_repair_requests",
        "contract_repair_budget_hit",
        "contract_repair_edited",
        "deterministic_recheck_ran",
        "deterministic_recheck_passed",
        "deterministic_recheck_followup_triggered",
        "deterministic_recheck_followup_requests",
    }
    assert expected_23_keys <= set(outcome.keys())
    # Legacy Gen 20 keys preserved!
    assert "evidence_audit_ran" in outcome
    assert "post_mutation_verify_triggered" in outcome

    assert outcome["status"] == "completed"
    assert outcome["contract_verifier_ran"] is True
    assert outcome["contract_verifier_verdict"] == "FAIL"
    assert outcome["contract_verifier_outcome"] == "fail"
    assert outcome["contract_verifier_defect_count"] == 1
    assert outcome["contract_verifier_requests"] == 2
    assert outcome["contract_verifier_cost_usd"] == pytest.approx(0.02)
    assert outcome["contract_verifier_sandbox_mode"] in {"seatbelt", "landlock", "audithook_only"}
    assert outcome["contract_verifier_script_written"] is True
    assert outcome["visual_inspector_ran"] is False
    assert outcome["contract_repair_triggered"] is True
    assert outcome["contract_repair_requests"] >= 2
    assert outcome["contract_repair_budget_hit"] is False
    assert outcome["contract_repair_edited"] is True
    assert outcome["deterministic_recheck_ran"] is True
    assert outcome["deterministic_recheck_passed"] is True
    assert outcome["deterministic_recheck_followup_triggered"] is False
    assert outcome["deterministic_recheck_followup_requests"] == 0


@pytest.mark.asyncio
async def test_needs_visual_audit_predicates_mcp_only_skip_dispose_cleanup_and_budget_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Covers:
    1. ``needs_visual_audit`` triggers H2 on chart-bearing ``.xlsx``, ``gui_tool_calls >= 6``,
       and ``(open_tabs and gui_tool_calls >= 1)``, and skips H2 when ``supports_images=False``.
    2. Non-workspace ``mcp_only`` session skips Step 2.35 cleanly.
    3. ``Session.dispose()`` cleans up any retained ``_turn_contract_verify_dir``.
    4. ``ScopedRequestBudget`` emits parent-turn wording for ``contract-verify-repair`` and
       ``contract-verify-recheck`` scopes, and ``_resolve_guest_worker_terminal_outcome``
       maps ``contract_verify_stopped_at_budget=True`` to ``contract-verify-request-budget``.
    """
    from local_operator.evaluation.guest_worker import (
        _resolve_guest_worker_terminal_outcome,
    )
    from local_operator.harness.contract_verifier import (
        ContractVerificationOutcome,
        H1Verdict,
    )

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_pred"))

    # 4. ScopedRequestBudget wording & terminal outcome mapping.
    b_rep = ScopedRequestBudget(12, scope="contract-verify-repair", enforced=True)
    b_rep.used = 11
    assert "Contract verification repair request budget reached (11 of 12" in (
        b_rep.tool_refusal_message() or ""
    )
    b_rec = ScopedRequestBudget(6, scope="contract-verify-recheck", enforced=True)
    b_rec.used = 5
    assert "Contract verification re-check request budget reached (5 of 6" in (
        b_rec.tool_refusal_message() or ""
    )
    assert _resolve_guest_worker_terminal_outcome(
        status="completed",
        terminal_reason="completed",
        error_diagnostic=None,
        wall_fired=False,
        admission_stop_reason=None,
        last_agent_end=None,
        repair_stopped_at_budget=False,
        unverified_check_stopped_at_budget=False,
        integrity_gate_stopped_at_budget=False,
        visual_gate_stopped_at_budget=False,
        skipped_verification_stopped_at_budget=False,
        warm_verify_stopped_at_budget=False,
        warm_audit_stopped_at_budget=False,
        contract_verify_stopped_at_budget=True,
    ) == ("completed", "contract-verify-request-budget", None)

    # 2. mcp_only session skips Step 2.35 cleanly.
    async def mcp_exec(cid: str, _a: dict[str, Any], *_x: Any, **_kw: Any) -> ToolResult:
        return ToolResult(
            tool_call_id=cid, tool_name="mcp__search", content=[TextContent(text="ok")]
        )

    s_mcp = Session(
        model=VISION_MODEL,
        stream_fn=ForkableBudgetStream(lambda _r: _text_turn("done")),
        tools=[AgentTool(name="mcp__search", description="s", execute=mcp_exec)],
        transcript=Transcript(tmp_path / "t_mcp"),
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    s_mcp.set_completion_verification("auto", strategy="deterministic")
    try:
        assert await s_mcp._contract_verification_continuation() == []
    finally:
        await s_mcp.dispose()

    # 1. needs_visual_audit predicates (chart xlsx, gui>=6, open_tabs+gui>=1, text-only skip).
    observed_visual_flags: list[bool] = []

    async def fake_run_cv(**kwargs: Any) -> ContractVerificationOutcome:
        observed_visual_flags.append(bool(kwargs.get("needs_visual_audit")))
        cdir, h1d, h2d = create_contract_dir()
        return ContractVerificationOutcome(
            h1=H1Verdict(ran=True, verdict="PASS", outcome="pass"),
            h2=None,
            merged_verdict="PASS",
            contract_dir=cdir,
            h1_dir=h1d,
            h2_dir=h2d,
            script_path=None,
            h1_had_fail_defects=False,
        )

    monkeypatch.setattr(
        "local_operator.harness.contract_verifier.run_contract_verification", fake_run_cv
    )
    monkeypatch.setattr(
        "local_operator.harness.artifact_integrity.xlsx_has_charts",
        lambda p: str(p).endswith("with_chart.xlsx"),
    )

    ws = tmp_path / "ws_pred"
    ws.mkdir()
    (ws / "with_chart.xlsx").write_bytes(b"PK\x03\x04dummy")
    (ws / "plain.txt").write_text("hello\n", encoding="utf-8")

    cases = [
        # (model, tabs, file_path, file_muts, gui_calls, expected_needs_visual)
        (VISION_MODEL, [], "with_chart.xlsx", 1, 0, True),
        # Gen 22: non-visual GUI / browser-tab turns no longer fire H2 (eliminates
        # 85% non-visual H2 bleed while keeping H1 running on open browser tabs).
        (
            VISION_MODEL,
            [{"index": "0", "title": "App", "url": "http://127.0.0.1:8000"}],
            "plain.txt",
            0,
            6,
            False,
        ),
        (
            VISION_MODEL,
            [{"index": "0", "title": "App", "url": "http://127.0.0.1:8000"}],
            "plain.txt",
            1,
            1,
            False,
        ),
        (VISION_MODEL, [], "plain.txt", 1, 0, False),
        (TEXT_MODEL, [], "with_chart.xlsx", 1, 6, False),
    ]
    for idx, (mdl, tabs, fname, fmut, gcalls, expected_vis) in enumerate(cases):
        monkeypatch.setattr(
            "local_operator.harness.verifier_browser.fetch_loopback_cdp_tabs",
            lambda t=tabs, **_kw: list(t),
        )
        sess = Session(
            model=mdl,
            stream_fn=ForkableBudgetStream(lambda _r: _text_turn("ok")),
            tools=_make_workspace_tools(ws, include_gui=True),
            transcript=Transcript(tmp_path / f"t_pred_{idx}"),
            cwd=str(ws),
            system_blocks_provider=lambda: ["stable", "env"],
        )
        sess.set_completion_verification("auto", strategy="deterministic")
        monkeypatch.setattr(sess, "_completion_turn_ended_cleanly", lambda: True)
        try:
            ledger = sess._ensure_turn_artifact_ledger()
            sess._turn_executed_tool_calls = max(6, gcalls)
            ledger._file_mutation_count = fmut
            ledger._gui_tool_calls = gcalls
            if fmut > 0:
                ledger._add_mutated_file(fname, explicit=True, step_seq=6, direct_write_seq=6)
            assert await sess._contract_verification_continuation() == []
            assert observed_visual_flags[-1] is expected_vis, f"case {idx} failed"
        finally:
            await sess.dispose()

    # 3. Session.dispose() cleans up any active _turn_contract_verify_dir.
    cdir_leak, h1_leak, _ = create_contract_dir()
    s_disp = Session(
        model=TEXT_MODEL,
        stream_fn=ForkableBudgetStream(lambda _r: _text_turn("ok")),
        tools=_make_workspace_tools(ws),
        transcript=Transcript(tmp_path / "t_disp"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    s_disp._turn_contract_verify_dir = cdir_leak
    s_disp._turn_contract_verify_h1_dir = h1_leak
    assert cdir_leak.exists()
    await s_disp.dispose()
    assert not cdir_leak.exists()
    assert s_disp._turn_contract_verify_dir is None


def test_cleanup_contract_dir_rejects_symlinks_and_non_tempdir_paths(tmp_path: Path) -> None:
    """BLOCKER-1 regression: ``cleanup_contract_dir`` must ONLY remove real
    ``lop-verify-*`` directories whose parent is ``tempfile.gettempdir()``,
    refusing symlinks and directories outside the temp root.
    """
    # 1. Real ephemeral contract_dir under tempfile.gettempdir() IS removed.
    real_dir, _, _ = create_contract_dir()
    assert real_dir.is_dir()
    cleanup_contract_dir(real_dir)
    assert not real_dir.exists()

    # 2. Real directory named ``lop-verify-*`` outside tempfile.gettempdir() is NOT removed.
    outside_dir = tmp_path / f"lop-verify-outside-{uuid.uuid4().hex[:8]}"
    outside_dir.mkdir()
    marker = outside_dir / "keep.txt"
    marker.write_text("must survive\n", encoding="utf-8")
    assert outside_dir.resolve().parent != Path(tempfile.gettempdir()).resolve()
    cleanup_contract_dir(outside_dir)
    assert outside_dir.is_dir()
    assert marker.read_text(encoding="utf-8") == "must survive\n"

    # 3. Symlink under tempfile.gettempdir() named ``lop-verify-*`` is NOT followed or removed.
    target_dir = tmp_path / "symlink_target"
    target_dir.mkdir()
    target_file = target_dir / "precious.txt"
    target_file.write_text("intact\n", encoding="utf-8")
    symlink_path = Path(tempfile.gettempdir()) / f"lop-verify-symlink-{uuid.uuid4().hex[:8]}"
    try:
        symlink_path.symlink_to(target_dir, target_is_directory=True)
        cleanup_contract_dir(symlink_path)
        assert target_dir.is_dir()
        assert target_file.read_text(encoding="utf-8") == "intact\n"
    finally:
        if symlink_path.is_symlink():
            symlink_path.unlink()


def test_h1_grounding_requires_word_boundaries_for_actual_substring() -> None:
    """MINOR-2 regression: short substrings inside longer identifiers (like ``otal``
    inside ``total=42``) must NOT ground an H1 FAIL defect, while whole-token
    values (like ``total=42`` or ``42.5``) still ground cleanly.
    """
    captured = ["stdout: value=42.5 total=42"]

    partial = _H1VerdictPayload(
        verdict="FAIL",
        summary="Unrelated claim",
        passing_checks=[],
        defects=[
            _H1DefectPayload(
                check_name="check_partial",
                expected="100",
                actual="otal",
                observed_evidence="fabricated claim about missing metric",
            )
        ],
    )
    verdict_partial, outcome_partial, defects_partial, _ = validate_h1_submission(
        partial,
        inspection_calls=1,
        captured_outputs=captured,
        script_fail_lines=(),
    )
    assert verdict_partial == "PASS"
    assert outcome_partial == "pass_unproved_fail_downgraded"
    assert defects_partial == ()

    whole_token = _H1VerdictPayload(
        verdict="FAIL",
        summary="Value mismatch",
        passing_checks=[],
        defects=[
            _H1DefectPayload(
                check_name="check_val",
                expected="99.0",
                actual="42.5",
                observed_evidence="printed value mismatch detected",
            )
        ],
    )
    verdict_whole, outcome_whole, defects_whole, _ = validate_h1_submission(
        whole_token,
        inspection_calls=1,
        captured_outputs=captured,
        script_fail_lines=(),
    )
    assert verdict_whole == "FAIL"
    assert outcome_whole == "fail"
    assert len(defects_whole) == 1


@pytest.mark.asyncio
async def test_step235_blocks_step230_and_step225_chaining_after_repair_recheck_or_budget_hit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAJOR-1 regression:
    1. After Step 2.35 triggers repair, Step 2.30 (visual-inspection-gate) must NOT chain
       even if repair overwrote an uninspected visual deliverable (``chart.png``).
    2. After ``contract-verify-repair`` hits its request budget OR ``contract-verify-recheck``
       settles (cleanly or at budget), NEITHER Step 2.25 NOR Step 2.30 chains, and
       ``_guardrail_continuations()`` returns ``[]`` immediately.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_no_chain"))
    ws = tmp_path / "ws_no_chain"
    ws.mkdir()
    (ws / "chart.png").write_bytes(_png_bytes(80, 60))
    (ws / "broken.json").write_text("{not valid json", encoding="utf-8")

    # Subcase A: After repair budget hit -> neither Step 2.25 nor Step 2.30 nor continuations chain.
    sess_a = Session(
        model=VISION_MODEL,
        stream_fn=ForkableBudgetStream(lambda _r: _text_turn("ok")),
        tools=_make_workspace_tools(ws),
        transcript=Transcript(tmp_path / "t_nochain_a"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess_a.set_completion_verification("auto", strategy="deterministic")
    monkeypatch.setattr(sess_a, "_completion_turn_ended_cleanly", lambda: True)
    try:
        ledger_a = sess_a._ensure_turn_artifact_ledger()
        ledger_a._add_mutated_file("chart.png", explicit=True, step_seq=5, direct_write_seq=5)
        ledger_a._add_mutated_file("broken.json", explicit=True, step_seq=6, direct_write_seq=6)
        ledger_a._file_mutation_count = 2
        sess_a._turn_executed_tool_calls = 6
        sess_a._turn_contract_verify_triggered = True
        sess_a._turn_contract_verify_attempted = True

        # Active repair budget that is exhausted (12 of 12).
        repair_budget = ScopedRequestBudget(12, scope="contract-verify-repair", enforced=True)
        repair_budget.used = 12
        repair_budget.exhausted = True
        sess_a._turn_contract_verify_budget = repair_budget
        sess_a._turn_in_contract_verify_repair = True

        assert await sess_a._guardrail_continuations() == []
        assert sess_a._turn_contract_repair_budget_hit is True
        assert await sess_a._artifact_integrity_continuation() == []
        assert await sess_a._visual_inspection_continuation() == []
        assert sess_a.completion_verification_telemetry["visual_gate_triggered_count"] == 0
        assert sess_a.completion_verification_telemetry["integrity_gate_triggered_count"] == 0
    finally:
        await sess_a.dispose()

    # Subcase B: After contract-verify-recheck settles (both clean and budget-hit) ->
    # neither Step 2.25 nor Step 2.30 chains, and _guardrail_continuations() returns [].
    for recheck_exhausted in (False, True):
        sess_b = Session(
            model=VISION_MODEL,
            stream_fn=ForkableBudgetStream(lambda _r: _text_turn("ok")),
            tools=_make_workspace_tools(ws),
            transcript=Transcript(tmp_path / f"t_nochain_b_{recheck_exhausted}"),
            cwd=str(ws),
            system_blocks_provider=lambda: ["stable", "env"],
        )
        sess_b.set_completion_verification("auto", strategy="deterministic")
        monkeypatch.setattr(sess_b, "_completion_turn_ended_cleanly", lambda: True)
        try:
            ledger_b = sess_b._ensure_turn_artifact_ledger()
            ledger_b._add_mutated_file("chart.png", explicit=True, step_seq=5, direct_write_seq=5)
            ledger_b._add_mutated_file("broken.json", explicit=True, step_seq=6, direct_write_seq=6)
            ledger_b._file_mutation_count = 2
            sess_b._turn_executed_tool_calls = 6
            sess_b._turn_contract_verify_triggered = True
            sess_b._turn_contract_verify_attempted = True
            sess_b._turn_contract_verify_recheck_attempted = True

            recheck_budget = ScopedRequestBudget(6, scope="contract-verify-recheck", enforced=True)
            recheck_budget.used = 6 if recheck_exhausted else 2
            recheck_budget.exhausted = recheck_exhausted
            sess_b._turn_contract_verify_budget = recheck_budget
            sess_b._turn_in_contract_verify_recheck = True

            assert await sess_b._guardrail_continuations() == []
            assert sess_b._turn_contract_recheck_budget_hit is recheck_exhausted
            assert await sess_b._artifact_integrity_continuation() == []
            assert await sess_b._visual_inspection_continuation() == []
            assert sess_b.completion_verification_telemetry["visual_gate_triggered_count"] == 0
            assert sess_b.completion_verification_telemetry["integrity_gate_triggered_count"] == 0
        finally:
            await sess_b.dispose()


@pytest.mark.asyncio
async def test_run_contract_verification_cancellation_cleans_dir_and_closes_both_kernels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAJOR-2 regression: cancelling ``run_contract_verification(..., needs_visual_audit=True)``
    mid-flight must leave ZERO new ``lop-verify-*`` temp directories behind AND invoke
    ``close_readonly_kernel`` for BOTH H1 and H2 children.
    """
    from local_operator.harness import contract_verifier as cv_mod

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_cancel"))
    ws = tmp_path / "ws_cancel"
    ws.mkdir()
    (ws / "chart.png").write_bytes(_png_bytes(64, 48))

    created_dirs: list[Path] = []
    real_create = cv_mod.create_contract_dir

    def recording_create() -> tuple[Path, Path, Path]:
        cdir, h1d, h2d = real_create()
        created_dirs.append(cdir)
        return cdir, h1d, h2d

    monkeypatch.setattr(cv_mod, "create_contract_dir", recording_create)

    closed_dirs: list[Path] = []
    real_close = cv_mod.close_readonly_kernel

    async def recording_close(ro_dir: Path) -> None:
        closed_dirs.append(Path(ro_dir))
        await real_close(ro_dir)

    monkeypatch.setattr(cv_mod, "close_readonly_kernel", recording_close)

    started_roles: set[str] = set()
    both_started = asyncio.Event()

    async def blocking_stream(req: ChatRequest, _signal: Any = None):
        first_u = next(
            (m.text or "" for m in req.messages if isinstance(m, Message) and m.role == "user"),
            "",
        )
        if "[role: contract_verifier]" in first_u:
            started_roles.add("h1")
        elif "[role: visual_inspector]" in first_u:
            started_roles.add("h2")
        if started_roles >= {"h1", "h2"}:
            both_started.set()
        # Hold mid-flight until cancelled by parent task.
        await asyncio.sleep(60.0)
        yield StreamEndEvent(stop_reason="stop")

    sess = Session(
        model=VISION_MODEL,
        stream_fn=blocking_stream,
        tools=_make_workspace_tools(ws),
        transcript=Transcript(tmp_path / "t_cancel"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    try:
        task = asyncio.create_task(
            cv_mod.run_contract_verification(
                parent_session=sess,
                request_text="Verify chart.png matches spec.",
                mutated_entries=["chart.png (new, 200B)"],
                needs_visual_audit=True,
                h1_wall_timeout_s=30.0,
                h2_wall_timeout_s=30.0,
            )
        )
        await asyncio.wait_for(both_started.wait(), timeout=10.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        await sess.dispose()

    assert len(created_dirs) == 1
    assert not created_dirs[0].exists()
    assert {p.name for p in closed_dirs} == {"h1", "h2"}


@pytest.mark.asyncio
async def test_repair_readonly_gui_tool_preserves_empirical_disproof_escape_valve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MINOR-1 regression: read-only GUI inspection calls (screenshots/browser reads)
    during ``contract-verify-repair`` increment ``gui_tool_calls`` without incrementing
    ``gui_mutation_count`` or ``file_mutation_count`` and must NOT defeat the empirical
    disproof escape valve.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_gui_disproof"))
    ws = tmp_path / "ws_gui_disproof"
    ws.mkdir()

    cdir, h1_dir, _ = create_contract_dir()
    script_path = h1_dir / CONTRACT_VERIFY_SCRIPT
    script_path.write_text("print('FAIL: bogus | ACTUAL=1')\n", encoding="utf-8")

    async def fake_recheck(*_a: Any, **_kw: Any) -> ReadonlyScriptResult:
        return ReadonlyScriptResult(
            ok=False,
            returncode=1,
            stdout="FAIL: bogus | SPEC=x | EXPECTED=2 | ACTUAL=1\n",
            stderr="",
            timed_out=False,
            sandbox_mode="seatbelt",
        )

    monkeypatch.setattr("local_operator.tools.eval.run_readonly_eval_script", fake_recheck)

    sess = Session(
        model=VISION_MODEL,
        stream_fn=ForkableBudgetStream(lambda _r: _text_turn("Verified via screenshot.")),
        tools=_make_workspace_tools(ws, include_gui=True),
        transcript=Transcript(tmp_path / "t_gui_disproof"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess.set_completion_verification("auto", strategy="deterministic")
    monkeypatch.setattr(sess, "_completion_turn_ended_cleanly", lambda: True)
    try:
        ledger = sess._ensure_turn_artifact_ledger()
        ledger._file_mutation_count = 1
        ledger._gui_mutation_count = 2
        ledger._gui_tool_calls = 4
        ledger._step_seq = 6
        sess._turn_executed_tool_calls = 6

        sess._turn_contract_verify_dir = cdir
        sess._turn_contract_verify_h1_dir = h1_dir
        sess._turn_contract_verify_script_path = script_path
        sess._turn_contract_verify_h1_had_fail = True
        sess._turn_contract_verify_repair_start_file_mutations = 1
        sess._turn_contract_verify_repair_start_gui_mutations = 2
        sess._turn_contract_verify_repair_start_step_seq = 6
        sess._turn_contract_verify_repair_start_tool_calls = 6
        sess._turn_in_contract_verify_repair = True

        # Simulate 2 read-only GUI screenshot calls during repair (zero mutations!).
        ledger._gui_tool_calls = 6
        ledger._step_seq = 8
        sess._turn_executed_tool_calls = 8

        followups = await sess._handle_active_contract_verify_yield()
        assert followups == []
        tel = sess.completion_verification_telemetry
        assert tel["contract_repair_edited"] is False
        assert tel["deterministic_recheck_ran"] is True
        assert tel["deterministic_recheck_passed"] is False
        assert tel["deterministic_recheck_followup_triggered"] is False
        assert not cdir.exists()
    finally:
        cleanup_contract_dir(cdir)
        await sess.dispose()


@pytest.mark.asyncio
async def test_round2_recheck_timeout_fails_open_without_followup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MINOR-3 regression: when ``verify_contract.py`` times out during Round-2 recheck
    (``recheck_res.timed_out is True``), fail open cleanly, delete ``contract_dir``, and
    do NOT trigger a 6-request ``contract-verify-recheck`` follow-up.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_recheck_to"))
    ws = tmp_path / "ws_recheck_to"
    ws.mkdir()

    cdir, h1_dir, _ = create_contract_dir()
    script_path = h1_dir / CONTRACT_VERIFY_SCRIPT
    script_path.write_text("import time; time.sleep(99)\n", encoding="utf-8")

    async def fake_timeout_recheck(*_a: Any, **_kw: Any) -> ReadonlyScriptResult:
        return ReadonlyScriptResult(
            ok=False,
            returncode=-1,
            stdout="",
            stderr="TIMEOUT",
            timed_out=True,
            sandbox_mode="seatbelt",
        )

    monkeypatch.setattr("local_operator.tools.eval.run_readonly_eval_script", fake_timeout_recheck)

    sess = Session(
        model=TEXT_MODEL,
        stream_fn=ForkableBudgetStream(lambda _r: _text_turn("Fixed.")),
        tools=_make_workspace_tools(ws),
        transcript=Transcript(tmp_path / "t_recheck_to"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess.set_completion_verification("auto", strategy="deterministic")
    monkeypatch.setattr(sess, "_completion_turn_ended_cleanly", lambda: True)
    try:
        ledger = sess._ensure_turn_artifact_ledger()
        ledger._file_mutation_count = 1
        ledger._step_seq = 6
        sess._turn_executed_tool_calls = 6

        sess._turn_contract_verify_dir = cdir
        sess._turn_contract_verify_h1_dir = h1_dir
        sess._turn_contract_verify_script_path = script_path
        sess._turn_contract_verify_h1_had_fail = True
        sess._turn_contract_verify_repair_start_file_mutations = 1
        sess._turn_contract_verify_repair_start_gui_mutations = 0
        sess._turn_contract_verify_repair_start_step_seq = 6
        sess._turn_contract_verify_repair_start_tool_calls = 6
        sess._turn_in_contract_verify_repair = True

        # Author edited a file during repair.
        ledger._file_mutation_count = 2
        ledger._step_seq = 7
        sess._turn_executed_tool_calls = 7

        followups = await sess._handle_active_contract_verify_yield()
        assert followups == []
        tel = sess.completion_verification_telemetry
        assert tel["contract_repair_edited"] is True
        assert tel["deterministic_recheck_ran"] is True
        assert tel["deterministic_recheck_passed"] is False
        assert tel["deterministic_recheck_followup_triggered"] is False
        assert sess._turn_contract_verify_recheck_attempted is False
        assert not cdir.exists()
    finally:
        cleanup_contract_dir(cdir)
        await sess.dispose()
