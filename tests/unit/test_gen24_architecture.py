"""Comprehensive Gen 24 architecture tests across Pillars 1, 2, and 3.

Covers:
- Pillar 1: Linux Landlock ``ro-eval`` env (``XDG_RUNTIME_DIR``, ``RO_SCRATCH_DIR``,
  GUI/D-Bus stripping), ``ro_render_pages`` flags & ``soffice.bin`` fallback,
  ``git ls-remote`` allow/deny, ``show_image`` PIL pre-shrink (``t054``),
  direct-Anthropic-only ``_supports_anthropic_strict_tools``, generic MCP array
  enum lifting, and 1st-occurrence MCP schema-error cue.
- Pillar 2: Unified warm-prefix ``history[:-1]`` verifier wire-prefix identity
  and Anthropic ``_ephemeral`` tail-breakpoint choreography, execution-time
  ``_WarmVerifierToolRouter``, empirical ``PASS`` proof gate, anti-guess
  optimality ban (``t002``), non-downgrade on truncated/objective defects
  (``t077``), relaxed ``verify_contract.py`` synthesis + warm Round-2 delta
  recheck (``t106``), browser timezone + ``target="all"`` multi-tab digest
  (``t043``).
- Pillar 3: Lean programmatic-first kickoff prompt, auto-contact-sheet tiling
  + explicit zoom preservation, ``CapturedFrame`` user-frame supersession
  reclamation & read-image pruning bounds, output/read diet + 3rd-page hint,
  sequential-probe batching nudge, cumulative fruitless ``wait()`` circuit
  breaker (``t065``) + ``#5622`` uncapped no-op, non-killing 220s 5m-TTL
  foreground soft-detach (``t092``) + ``#5622`` uncapped no-op, and partial
  ``.tex`` / ``.md`` structural drop guards (``t072``).
"""

from __future__ import annotations

import asyncio
import base64
import io
import os
import stat
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from local_operator.compaction import pruning
from local_operator.evaluation.guest_worker import (
    GuestWorkerConfig,
    build_kickoff_prompt,
)
from local_operator.harness import artifact_integrity as ai
from local_operator.harness import contract_verifier as cv
from local_operator.harness import loop as loop_mod
from local_operator.harness import verifier_browser as vb
from local_operator.harness.types import (
    AgentTool,
    CapturedFrame,
    ChatRequest,
    ImageContent,
    LoopConfig,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    StreamUsageEvent,
    TextContent,
    ToolCall,
    ToolContext,
    ToolResult,
    Usage,
)
from local_operator.mcp.tool_bridge import normalize_input_schema
from local_operator.providers import anthropic_cache_ttl
from local_operator.providers.clients import (
    ANTHROPIC_API_URL,
    AnthropicClient,
    _supports_anthropic_strict_tools,
)
from local_operator.session.session import (
    DUPLICATE_READ_TEXT_MAX_AGE_ASSISTANT_TURNS,
    Session,
)
from local_operator.session.transcript import Transcript
from local_operator.tools import builtin
from local_operator.tools import eval as eval_tool
from local_operator.tools import eval_worker


def _make_png(width: int, height: int, rgb: tuple[int, int, int] = (40, 120, 200)) -> bytes:
    img = Image.new("RGB", (width, height), rgb)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_high_entropy_pil_image(width: int, height: int) -> Image.Image:
    # High-entropy byte buffer so raw PNG exceeds 16 MiB at 3584x2426 (~26 MiB).
    raw = os.urandom(width * height * 3)
    return Image.frombytes("RGB", (width, height), raw)


# ---------------------------------------------------------------------------
# Pillar 1: Landlock ro-eval, ro_render_pages, show_image, strict tools, MCP
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ro_eval_env_sets_xdg_runtime_dir_ro_scratch_dir_and_strips_gui_vars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DISPLAY", ":99")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    monkeypatch.setenv("XAUTHORITY", "/tmp/fake-xauth")
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/run/user/1000/bus")

    ro_dir = tmp_path / "ro"
    ro_dir.mkdir()
    ro_tool = eval_tool.build_readonly_eval_tool(ro_dir)
    assert ro_tool.execute is not None

    ctx = ToolContext(cwd=str(tmp_path), session_id="gen24-ro-env-test")
    code = (
        "import os, json\n"
        "info = {\n"
        "    'xdg_rt': os.environ.get('XDG_RUNTIME_DIR'),\n"
        "    'ro_scratch': os.environ.get('RO_SCRATCH_DIR'),\n"
        "    'gsettings': os.environ.get('GSETTINGS_BACKEND'),\n"
        "    'ooo_rec': os.environ.get('OOO_DISABLE_RECOVERY'),\n"
        "    'lo_splash': os.environ.get('LIBREOFFICE_NO_SPLASH'),\n"
        "    'display': os.environ.get('DISPLAY'),\n"
        "    'wayland': os.environ.get('WAYLAND_DISPLAY'),\n"
        "    'xauth': os.environ.get('XAUTHORITY'),\n"
        "    'dbus': os.environ.get('DBUS_SESSION_BUS_ADDRESS'),\n"
        "    'is_path': isinstance(RO_SCRATCH_DIR, type(__import__('pathlib').Path())),\n"
        "}\n"
        "print('ENV_JSON:' + json.dumps(info))\n"
    )
    try:
        res = await ro_tool.execute("tc-ro-env", {"code": code}, None, None, ctx)
        assert not res.is_error, res.text
        import json

        json_line = next(
            (ln.split("ENV_JSON:", 1)[1] for ln in res.text.splitlines() if "ENV_JSON:" in ln),
            "",
        )
        assert json_line, f"Missing ENV_JSON in output: {res.text!r}"
        data = json.loads(json_line)
        expected_rt = str((ro_dir.resolve() / "rt"))
        assert data["xdg_rt"] == expected_rt
        assert data["ro_scratch"] == str(ro_dir.resolve())
        assert data["gsettings"] == "memory"
        assert data["ooo_rec"] == "1"
        assert data["lo_splash"] == "1"
        assert data["display"] is None
        assert data["wayland"] is None
        assert data["xauth"] is None
        assert data["dbus"] is None
        assert data["is_path"] is True
        if os.name == "posix":
            rt_mode = stat.S_IMODE((ro_dir / "rt").stat().st_mode)
            assert rt_mode == 0o700
    finally:
        await eval_tool.close_readonly_kernel(ro_dir, "gen24-ro-env-test")


def test_ro_render_pages_env_and_soffice_bin_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ro_root = tmp_path / "ro"
    ro_root.mkdir()
    src_pptx = tmp_path / "deck.pptx"
    src_pptx.write_bytes(b"PK\x03\x04dummy-pptx")

    fake_bin_dir = tmp_path / "bin"
    fake_bin_dir.mkdir()
    fake_soffice = fake_bin_dir / "soffice"
    fake_soffice_bin = fake_bin_dir / "soffice.bin"
    fake_pdftoppm = fake_bin_dir / "pdftoppm"
    for p in (fake_soffice, fake_soffice_bin, fake_pdftoppm):
        p.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        p.chmod(0o755)

    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/run/user/1000/bus")
    monkeypatch.setattr(
        eval_worker.shutil,
        "which",
        lambda name: (
            str(fake_soffice)
            if name in ("soffice", "libreoffice")
            else (str(fake_pdftoppm) if name == "pdftoppm" else None)
        ),
    )

    recorded_calls: list[tuple[list[str], dict[str, str] | None]] = []

    class _FakeCompleted:
        def __init__(self, rc: int, stderr: str = "") -> None:
            self.returncode = rc
            self.stdout = ""
            self.stderr = stderr

    def _fake_run(argv: list[str], **kwargs: Any) -> _FakeCompleted:
        recorded_calls.append((list(argv), kwargs.get("env")))
        if argv[0] == str(fake_soffice):
            return _FakeCompleted(1, "dconf wrapper failure")
        if argv[0] == str(fake_soffice_bin):
            out_idx = argv.index("--outdir") + 1
            out_dir = Path(argv[out_idx])
            (out_dir / "deck.pdf").write_bytes(b"%PDF-1.4\nfake\n")
            return _FakeCompleted(0)
        if argv[0] == str(fake_pdftoppm):
            prefix = Path(argv[-1])
            (prefix.parent / f"{prefix.name}-1.png").write_bytes(_make_png(64, 64))
            return _FakeCompleted(0)
        return _FakeCompleted(1, "unexpected")

    monkeypatch.setattr(eval_worker.subprocess, "run", _fake_run)
    render_fn = eval_worker._make_ro_render_pages(ro_root)
    pages = render_fn(src_pptx)
    assert len(pages) == 1
    assert pages[0].is_file()

    # First call tried soffice wrapper; second call fell back directly to soffice.bin.
    assert recorded_calls[0][0][0] == str(fake_soffice)
    assert recorded_calls[1][0][0] == str(fake_soffice_bin)
    for flag in ("--headless", "--nologo", "--nodefault", "--nolockcheck", "--norestore"):
        assert flag in recorded_calls[1][0]
    lo_env = recorded_calls[1][1]
    assert lo_env is not None
    assert lo_env["XDG_RUNTIME_DIR"] == str(ro_root / "rt")
    assert lo_env["GSETTINGS_BACKEND"] == "memory"
    assert lo_env["OOO_DISABLE_RECOVERY"] == "1"
    assert lo_env["LIBREOFFICE_NO_SPLASH"] == "1"
    assert lo_env["TMP"] == str(ro_root / "tmp")
    assert lo_env["TEMP"] == str(ro_root / "tmp")
    for stripped in ("DISPLAY", "WAYLAND_DISPLAY", "XAUTHORITY", "DBUS_SESSION_BUS_ADDRESS"):
        assert stripped not in lo_env


def test_format_verifier_manifest_annotates_ro_scratch_dir_as_path() -> None:
    caps = eval_tool.RuntimeCapabilities(
        python_executable="/usr/bin/python3",
        python_installed=("PIL",),
        python_missing=(),
        cli_available=("pdftoppm",),
    )
    manifest = caps.format_verifier_manifest()
    assert "RO_SCRATCH_DIR (pathlib.Path" in manifest


def test_git_ls_remote_allowed_under_kernel_enforced_and_upload_pack_denied(
    tmp_path: Path,
) -> None:
    """Exercise the real audit-hook subprocess gate in fresh subprocesses."""
    import subprocess as _sp

    def _run_probe(kernel_enforced: bool, argv: list[str]) -> _sp.CompletedProcess[str]:
        script = (
            "import pathlib, sys\n"
            "from local_operator.tools import eval_worker\n"
            f"ro = pathlib.Path({str(tmp_path)!r})\n"
            f"eval_worker._install_readonly_audit_hook(ro, kernel_enforced={kernel_enforced!r})\n"
            f"sys.audit('subprocess.Popen', {argv[0]!r}, {argv!r}, None, None)\n"
            "print('AUDIT_ALLOWED')\n"
        )
        return _sp.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )

    # Allowed under kernel_enforced=True for read-only remote ref listing.
    ok_res = _run_probe(True, ["git", "ls-remote", "https://example.com/repo.git"])
    assert ok_res.returncode == 0 and "AUDIT_ALLOWED" in ok_res.stdout, ok_res.stderr

    # Denied when kernel_enforced=False.
    no_kernel = _run_probe(False, ["git", "ls-remote", "https://example.com/repo.git"])
    assert no_kernel.returncode != 0 and "PermissionError" in no_kernel.stderr

    # Denied with --upload-pack / --exec / -u even when kernel_enforced=True.
    for bad_args in (
        ["git", "ls-remote", "--upload-pack=touch /tmp/pwn", "origin"],
        ["git", "ls-remote", "--upload-pack", "id", "origin"],
        ["git", "ls-remote", "--exec=id", "origin"],
        ["git", "ls-remote", "-u", "id", "origin"],
    ):
        bad_res = _run_probe(True, bad_args)
        assert bad_res.returncode != 0 and "PermissionError" in bad_res.stderr, bad_args


def test_show_image_preshrinks_large_pil_image_before_png_encode() -> None:
    """t054 regression: 3584x2426 PIL image pre-shrinks BEFORE PNG encode (< 16 MiB)."""
    big_img = _make_high_entropy_pil_image(3584, 2426)
    raw = eval_worker._capture_image_bytes(big_img)
    assert 0 < len(raw) <= eval_worker.IMAGE_SOURCE_MAX_BYTES
    with Image.open(io.BytesIO(raw)) as decoded:
        assert max(decoded.size) <= eval_worker._IMAGE_SHRINK_MAX_EDGE
    # Caller's original PIL object is untouched (shallow copy pre-shrink).
    assert big_img.size == (3584, 2426)


def test_supports_anthropic_strict_tools_direct_api_only() -> None:
    sonnet = ModelSpec(provider="anthropic", model_id="claude-sonnet-5-5", context_window=200_000)
    or_sonnet = ModelSpec(
        provider="openrouter", model_id="anthropic/claude-sonnet-5.5", context_window=200_000
    )
    bedrock_sonnet = ModelSpec(
        provider="bedrock", model_id="anthropic.claude-sonnet-4-5-v1", context_window=200_000
    )
    assert _supports_anthropic_strict_tools(sonnet, ANTHROPIC_API_URL) is True
    assert _supports_anthropic_strict_tools(sonnet, f"{ANTHROPIC_API_URL}/") is True
    assert _supports_anthropic_strict_tools(or_sonnet, "https://openrouter.ai/api/v1") is False
    assert _supports_anthropic_strict_tools(sonnet, "http://127.0.0.1:43210") is False
    assert _supports_anthropic_strict_tools(bedrock_sonnet, ANTHROPIC_API_URL) is False


def test_mcp_normalize_input_schema_lifts_nested_array_enums_without_mutating_original() -> None:
    original = {
        "type": "object",
        "properties": {
            "actions": {
                "type": "array",
                "description": "Ordered UI actions.",
                "items": {
                    "type": "object",
                    "properties": {
                        "type": {
                            "type": "string",
                            "enum": ["click", "drag", "wait", "screenshot"],
                        },
                        "button": {
                            "type": "string",
                            "enum": ["left", "right"],
                        },
                    },
                },
            }
        },
        "required": ["actions"],
    }
    normalized = normalize_input_schema(original)
    desc = normalized["properties"]["actions"]["description"]
    assert "valid type: click, drag, wait, screenshot" in desc
    assert "valid button: left, right" in desc
    assert "omit unknown/placeholder values" in desc
    # Caller's original nested dict must remain unmutated.
    assert original["properties"]["actions"]["description"] == "Ordered UI actions."
    # Running normalize a second time does not duplicate already-listed enums.
    normalized_twice = normalize_input_schema(normalized)
    assert normalized_twice["properties"]["actions"]["description"] == desc


def test_mcp_schema_error_nudge_threshold_is_one() -> None:
    assert loop_mod.MCP_SCHEMA_ERROR_NUDGE_THRESHOLD == 1
    assert "placeholder" in loop_mod.MCP_SCHEMA_ERROR_NUDGE_PROMPT.lower()


# ---------------------------------------------------------------------------
# Pillar 2: Unified Warm-Prefix history[:-1] Verifier & Browser Multi-Tab/TZ
# ---------------------------------------------------------------------------


def test_warm_verifier_effort_override_defaults_to_none() -> None:
    assert cv.WARM_VERIFIER_ALLOW_EFFORT_OVERRIDE["anthropic"] is False
    assert cv.WARM_VERIFIER_ALLOW_EFFORT_OVERRIDE["openai_responses"] is False
    sonnet = ModelSpec(provider="anthropic", model_id="claude-sonnet-5-5", context_window=200_000)
    gpt = ModelSpec(provider="openai", model_id="gpt-6.2-sol", context_window=400_000)
    assert cv.resolve_warm_verifier_effort_override(sonnet, configured_effort="adaptive") is None
    assert cv.resolve_warm_verifier_effort_override(gpt, configured_effort="medium") is None


@pytest.mark.asyncio
async def test_warm_verifier_tool_router_enforces_readonly_and_refuses_mutating_tools(
    tmp_path: Path,
) -> None:
    target_file = tmp_path / "deliverable.txt"
    target_file.write_text("value=42\n", encoding="utf-8")
    verify_dir = tmp_path / "verify_ro"
    verify_dir.mkdir()

    dispatched: list[str] = []

    async def _forbidden_exec(tool_call_id: str, args: dict[str, Any], *_rest: Any) -> ToolResult:
        dispatched.append(tool_call_id)
        return ToolResult(tool_call_id=tool_call_id, tool_name="forbidden", content=[])

    parent_tools = [
        eval_tool.build_eval_tool(),
        builtin.build_read_tool(),
        builtin.build_glob_tool(),
        builtin.build_grep_tool(),
        AgentTool(
            name="write",
            label="Write",
            description="write",
            parameters={"type": "object", "properties": {}},
            execute=_forbidden_exec,
        ),
        AgentTool(
            name="bash",
            label="Bash",
            description="bash",
            parameters={"type": "object", "properties": {}},
            execute=_forbidden_exec,
        ),
        AgentTool(
            name="mcp__desktop_actions",
            label="Desktop",
            description="desktop",
            parameters={"type": "object", "properties": {}},
            execute=_forbidden_exec,
        ),
    ]
    router = cv._WarmVerifierToolRouter(
        verify_dir=verify_dir,
        parent_tools=parent_tools,
        cwd=str(tmp_path),
        needs_visual_audit=False,
    )
    try:
        # 1. Mutating/external tools are refused WITHOUT dispatch.
        for tool_name in ("write", "edit", "bash", "mcp__desktop_actions"):
            refused = await router.execute(
                ToolCall(id=f"tc-{tool_name}", name=tool_name, arguments={})
            )
            assert refused.is_error is True
            assert (refused.details or {}).get("readonly_refused") is True
            assert (refused.details or {}).get("not_dispatched") is True
        assert dispatched == []

        # 2. Read-only built-in ``read`` succeeds.
        read_res = await router.execute(
            ToolCall(id="tc-read", name="read", arguments={"path": str(target_file)})
        )
        assert read_res.is_error is False
        assert "value=42" in read_res.text

        # 3. ``eval`` routes to kernel-enforced ro-eval: scratch write works,
        # workspace write is denied.
        ok_eval = await router.execute(
            ToolCall(
                id="tc-eval-ok",
                name="eval",
                arguments={
                    "code": (
                        f"txt = open({str(target_file)!r}).read().strip()\n"
                        "(RO_SCRATCH_DIR / 'ok.txt').write_text(txt)\n"
                        "print('PASS: read_deliverable', txt)\n"
                    )
                },
            )
        )
        assert ok_eval.is_error is False, ok_eval.text
        assert "PASS: read_deliverable value=42" in ok_eval.text
        assert (verify_dir / "ok.txt").read_text(encoding="utf-8") == "value=42"

        bad_eval = await router.execute(
            ToolCall(
                id="tc-eval-mut",
                name="eval",
                arguments={"code": f"open({str(target_file)!r}, 'w').write('hacked')"},
            )
        )
        assert bad_eval.is_error is True
        assert target_file.read_text(encoding="utf-8") == "value=42\n"
    finally:
        await router.aclose()


@pytest.mark.asyncio
async def test_warm_prefix_verifier_wire_identity_and_ephemeral_breakpoints(
    tmp_path: Path,
) -> None:
    deliverable = tmp_path / "out.txt"
    deliverable.write_text("score=100\n", encoding="utf-8")

    captured_requests: list[ChatRequest] = []
    call_num = 0

    async def fake_stream(request: ChatRequest, _signal: Any):
        nonlocal call_num
        captured_requests.append(request)
        call_num += 1
        if call_num == 1:
            # Turn 1: emit signed provider_payload + eval tool call.
            import json as _json

            code = (
                f"txt = open({str(deliverable)!r}).read().strip()\n"
                "print('PASS: out_score', txt)\n"
            )
            yield StreamToolCallDelta(
                index=0,
                id="toolu_warm_1",
                name="eval",
                argument_delta=_json.dumps({"code": code}),
            )
            yield StreamUsageEvent(
                usage=Usage(input_tokens=500, output_tokens=80, cache_read_tokens=40_000)
            )
            yield StreamEndEvent(
                stop_reason="tool_use",
                provider_payload={"reasoning_sig": "signed-block-v1"},
            )
            return
        # Turn 2: emit clean PASS JSON verdict.
        yield StreamTextDelta(
            delta=(
                '{"verdict":"PASS","summary":"Verified out.txt score=100",'
                '"passing_checks":["out_score"],"defects":[]}'
            )
        )
        yield StreamUsageEvent(
            usage=Usage(input_tokens=200, output_tokens=40, cache_read_tokens=40_000)
        )
        yield StreamEndEvent(stop_reason="stop")

    model = ModelSpec(provider="anthropic", model_id="claude-sonnet-5-5", context_window=200_000)
    sess = Session(
        model=model,
        stream_fn=fake_stream,
        transcript=Transcript(tmp_path / "sess_warm"),
        cwd=str(tmp_path),
        tools=[eval_tool.build_eval_tool(), builtin.build_read_tool()],
        system_blocks_provider=lambda: ["stable", "env"],
    )
    # Seed a completed turn M_0..M_{k-1} + trailing closing prose M_k.
    m0 = Message.user("Write score=100 into out.txt")
    m1 = Message(
        role="assistant",
        content=[],
        tool_calls=[ToolCall(id="toolu_main_1", name="read", arguments={"path": str(deliverable)})],
    )
    m2 = Message(
        role="tool",
        content=[TextContent(text="score=100")],
        tool_call_id="toolu_main_1",
        tool_name="read",
    )
    mk = Message(role="assistant", content=[TextContent(text="All done! I wrote score=100.")])
    sess._context.messages = [m0, m1, m2, mk]
    sess._published_tools = list(sess._tools)
    orig_len = len(sess._context.messages)

    outcome = await sess._run_warm_prefix_verifier(
        request_text="Write score=100 into out.txt",
        mutated_entries=[str(deliverable)],
    )
    try:
        assert outcome.merged_verdict == "PASS"
        assert outcome.h1.requests == 2
        assert len(captured_requests) == 2
        # Parent context is NEVER mutated.
        assert len(sess._context.messages) == orig_len
        assert sess._context.messages[-1] is mk

        # Both verifier requests match parent's tools + tool_choice="auto" + effort_override=None.
        expected_tool_names = [t.name for t in sess._side_channel_tools()]
        for req in captured_requests:
            assert [t.name for t in req.tools] == expected_tool_names
            assert req.tool_choice == "auto"
            assert req.effort_override is None
            # Trailing plain closing prose M_k is excluded from prefix!
            assert all("All done! I wrote score=100." not in (m.text or "") for m in req.messages)

        # Verify Anthropic wire body places tail cache_control on M_{k-1}
        # on BOTH Turn 1 and Turn 2!
        client = AnthropicClient()
        try:
            body1 = client._build_body(captured_requests[0])
            body2 = client._build_body(captured_requests[1])
        finally:
            await client.aclose()
        # M_{k-1} is messages[2] (tool_result for toolu_main_1); verify_kickoff is messages[3].
        assert "cache_control" in body1["messages"][2]["content"][-1]
        assert "cache_control" not in body1["messages"][3]["content"][-1]
        # On clean Turn 2 fast-PASS, assistant_v1 & tool_result_v1 are
        # ephemeral so M_{k-1} stays tail!
        assert "cache_control" in body2["messages"][2]["content"][-1]
        assert "cache_control" not in body2["messages"][-1]["content"][-1]
        # Verify signed provider_payload carried onto Turn 2's assistant_v1 replay message.
        asst_v1 = [m for m in captured_requests[1].messages if m.role == "assistant"][-1]
        assert (asst_v1.provider_payload or {}).get("reasoning_sig") == "signed-block-v1"
    finally:
        cv.cleanup_contract_dir(outcome.contract_dir)
        await sess.dispose()


def test_warm_verifier_empirical_pass_gate_and_anti_guess_optimality() -> None:
    """Anti-bias: bare PASS rejected; optimality guess rejected without proof."""
    # 1. Bare PASS with 0 inspection calls requests 1-shot empirical check retry.
    pass_payload = cv._UnifiedVerdictPayload(verdict="PASS", summary="looks good")
    res0 = cv.validate_unified_submission(
        pass_payload,
        inspection_calls=0,
        images_inspected=0,
        captured_outputs=(),
        script_fail_lines=(),
        allow_retry=True,
    )
    assert res0.needs_retry_prompt is not None
    assert "without running an independent read-only check" in res0.needs_retry_prompt

    # 2. Unverified optimality/avoidability FAIL (t002) is rejected when no
    # feasible alternative is printed.
    opt_fail = cv._UnifiedVerdictPayload(
        verdict="FAIL",
        summary="Optional filler item looks avoidable",
        defects=[
            cv._UnifiedDefectPayload(
                check_name="avoidable_optional_filler",
                expected="Avoid optional filler when a better alternative exists",
                actual="Selected optional activity X",
                observed_evidence="FAIL: avoidable_optional_filler selected activity X",
            )
        ],
    )
    res_opt = cv.validate_unified_submission(
        opt_fail,
        inspection_calls=1,
        images_inspected=0,
        captured_outputs=("FAIL: avoidable_optional_filler selected activity X",),
        script_fail_lines=("FAIL: avoidable_optional_filler selected activity X",),
        allow_retry=False,
    )
    assert res_opt.verdict == "PASS"
    assert any(r.startswith("unproved_optimality:") for r in res_opt.rejected_reasons)

    # 3. Empirically proven better feasible alternative in non-FAIL stdout IS accepted!
    proven_opt = cv._UnifiedVerdictPayload(
        verdict="FAIL",
        summary="Better feasible alternative found",
        defects=[
            cv._UnifiedDefectPayload(
                check_name="better_alternative_exists",
                expected="Pick cheaper feasible option under $30",
                actual="Selected option A ($45)",
                observed_evidence="feasible alternative option B: cost=$22 valid=True",
            )
        ],
    )
    res_proven = cv.validate_unified_submission(
        proven_opt,
        inspection_calls=1,
        images_inspected=0,
        captured_outputs=("candidates: feasible alternative option B: cost=$22 valid=True",),
        script_fail_lines=(),
        allow_retry=False,
    )
    assert res_proven.verdict == "FAIL"
    assert len(res_proven.contract_defects) == 1


def test_grounded_objective_defect_not_downgraded_on_truncated_output() -> None:
    """t077: grounded hard_violation is NOT downgraded to pass_ambiguous_only."""
    payload = cv._UnifiedVerdictPayload(
        verdict="FAIL",
        summary="Wrong total and date in report",
        defects=[
            cv._UnifiedDefectPayload(
                check_name="total_revenue_2025",
                spec_quote="Total 2025 revenue must equal 142500",
                expected="142500",
                actual="138900",
                observed_evidence="report.csv row_total=138900 expected=142500",
                target_path="report.csv",
            )
        ],
    )
    res = cv.validate_unified_submission(
        payload,
        inspection_calls=1,
        images_inspected=0,
        captured_outputs=("report.csv row_total=138900 expected=142500",),
        script_fail_lines=(),
        spec_corpus=("Update report.csv with verified figures from summary.pdf",),
        any_output_truncated=True,
    )
    assert res.verdict == "FAIL"
    assert res.outcome == "fail"
    assert res.contract_defects[0].severity == "hard_violation"


@pytest.mark.asyncio
async def test_script_synthesis_without_tags_and_warm_r2_delta_recheck(
    tmp_path: Path,
) -> None:
    """t106: verify_contract.py synthesizes without PASS:/FAIL: tags."""
    verify_dir = tmp_path / "v"
    verify_dir.mkdir()
    router = cv._WarmVerifierToolRouter(
        verify_dir=verify_dir,
        parent_tools=[],
        cwd=str(tmp_path),
    )
    router.inspection_calls = 1
    router.clean_eval_cells.append("print('row_count', 5)")
    router.captured_outputs.append("row_count 5")

    val = cv.UnifiedValidationResult(
        verdict="FAIL",
        outcome="fail",
        contract_defects=(
            cv.ContractDefect(
                check_name="row_count",
                spec_quote="10 rows",
                expected="10",
                actual="5",
                observed_evidence="row_count 5",
            ),
        ),
    )
    outcome = cv.build_unified_outcome_from_validation(
        validation=val,
        router=router,
        contract_dir=verify_dir,
        h1_dir=verify_dir,
        h2_dir=verify_dir,
        summary_raw="Missing 5 rows",
        requests=2,
        cost_usd=0.03,
        needs_visual_audit=False,
    )
    assert outcome.h1.script_written is True
    assert outcome.script_path is not None and outcome.script_path.is_file()
    await router.aclose()


@pytest.mark.asyncio
async def test_verifier_browser_timezone_and_multi_tab_all_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """t043: Browser timezone formatted; target='all' snapshots <=4 tabs."""
    assert "Intl.DateTimeFormat().resolvedOptions().timeZone" in vb._READ_ONLY_DOM_SNAPSHOT_JS
    tab = vb.CdpTabInfo(
        index=0,
        port=9222,
        title="Calendar",
        url="http://127.0.0.1:8080/cal",
        ws_url="ws://127.0.0.1:9222/p/0",
    )
    formatted = vb._format_dom_snapshot(
        {
            "title": "Calendar",
            "url": "http://127.0.0.1:8080/cal",
            "timezone": "America/Los_Angeles",
            "tzOffsetMinutes": -420,
            "headings": [],
            "forms": [],
            "tables": [],
            "text": "Meeting 09:00",
        },
        tab=tab,
    )
    assert "Browser timezone: America/Los_Angeles (UTC-07:00)" in formatted

    fake_tabs = tuple(
        vb.CdpTabInfo(
            index=i,
            port=9222,
            title=f"Tab {i}",
            url=f"http://127.0.0.1:8000/tab/{i}",
            ws_url=f"ws://127.0.0.1:9222/devtools/page/{i}",
        )
        for i in range(6)
    )
    monkeypatch.setattr(vb, "_discover_loopback_cdp_tabs", lambda **_kw: (fake_tabs, (9222,), None))

    captured_shot_flags: list[bool] = []

    async def _fake_inspect(t: vb.CdpTabInfo, **kwargs: Any) -> vb.BrowserInspectResult:
        captured_shot_flags.append(bool(kwargs.get("capture_screenshot", True)))
        return vb.BrowserInspectResult(
            images=[],
            summary=f"Tab {t.index} summary",
            tabs=(t,),
            snapshot_data={
                "index": t.index,
                "title": t.title,
                "url": t.url,
                "timezone": "America/New_York",
                "tz_offset_minutes": -300,
                "body_text": f"body {t.index}",
            },
        )

    monkeypatch.setattr(vb, "_inspect_tab_via_cdp", _fake_inspect)
    batch = await vb.inspect_local_browser("all")
    assert batch.ok
    assert len(batch.tabs) == vb.MAX_MULTI_TAB_SNAPSHOTS == 4
    assert captured_shot_flags == [False, False, False, False]
    assert batch.snapshot_data is not None
    assert batch.snapshot_data["timezone"] == "America/New_York"
    assert "Browser timezone: America/New_York (UTC-05:00)" in batch.summary


# ---------------------------------------------------------------------------
# Pillar 3: Cost Supremacy Stack + #5622-Safe Accuracy Guards
# ---------------------------------------------------------------------------


def test_kickoff_prompt_lean_and_omits_double_audit_when_cv_active(tmp_path: Path) -> None:
    cfg_cv_on = GuestWorkerConfig(
        instruction="Complete the spreadsheet report.",
        provider="openai",
        model="gpt-6.2-sol",
        output_dir=str(tmp_path / "out"),
        config_dir=str(tmp_path / "cfg"),
        cwd=str(tmp_path),
        completion_verification="auto",
    )
    prompt_on = build_kickoff_prompt(cfg_cv_on)
    assert len(prompt_on) < 2_500, f"kickoff prompt too large: {len(prompt_on)} chars"
    assert "do NOT take a standalone screenshot on Turn 1" in prompt_on
    assert "contact sheet" in prompt_on
    assert "Pre-finish audit" not in prompt_on
    assert "Save non-trivial scripts" not in prompt_on

    cfg_cv_off = GuestWorkerConfig(
        instruction="Complete the spreadsheet report.",
        provider="openai",
        model="gpt-6.2-sol",
        output_dir=str(tmp_path / "out2"),
        config_dir=str(tmp_path / "cfg2"),
        cwd=str(tmp_path),
        completion_verification="off",
    )
    prompt_off = build_kickoff_prompt(cfg_cv_off)
    assert "Pre-finish audit" in prompt_off


def test_eval_show_image_auto_tiling_and_explicit_zoom_preservation() -> None:
    raw_items = [
        {
            "data_b64": base64.b64encode(_make_png(400, 300, (i * 40, 80, 180))).decode("ascii"),
            "caption": f"slide {i}",
            "max_edge": None,
        }
        for i in range(1, 6)
    ]
    blocks, lines = eval_tool._process_eval_images(raw_items, None, tool_call_id="tc-tile")
    # 5 images without explicit max_edge auto-tile into 1 labeled contact sheet!
    assert len(blocks) == 1
    assert blocks[0].captured_frame is not None
    assert blocks[0].captured_frame.stream_id == "show_image"
    assert any("contact sheet: 5 images tiled" in ln for ln in lines)
    with Image.open(io.BytesIO(base64.b64decode(blocks[0].data))) as sheet:
        assert max(sheet.size) <= eval_tool.EVAL_IMAGE_CONTACT_SHEET_MAX_EDGE

    # Explicit max_edge preserves individual full-resolution zoom crops (no tiling).
    zoom_items = [
        {
            "data_b64": base64.b64encode(_make_png(1400, 900, (i * 50, 100, 140))).decode("ascii"),
            "caption": f"zoom {i}",
            "max_edge": 1280,
        }
        for i in range(1, 4)
    ]
    z_blocks, _z_lines = eval_tool._process_eval_images(zoom_items, None, tool_call_id="tc-zoom")
    assert len(z_blocks) == 3
    for blk in z_blocks:
        assert blk.captured_frame is not None
        assert blk.captured_frame.stream_id == "show_image"
        with Image.open(io.BytesIO(base64.b64decode(blk.data))) as im:
            assert max(im.size) == 1280


def test_pruning_user_captured_frame_reclaimable_only_when_superseded_and_bounds() -> None:
    assert pruning.STALE_TOOL_READ_IMAGES_TRIGGER == 12
    assert pruning.STALE_TOOL_READ_IMAGES_KEEP == 2
    assert pruning.SHOW_IMAGE_STREAM_KEEP == 2

    img_b64 = base64.b64encode(_make_png(300, 200)).decode("ascii")
    init_frame = ImageContent(
        data=img_b64,
        mime_type="image/png",
        captured_frame=CapturedFrame(
            producer_scope="mcp:s1:desktop:desktop_actions",
            stream_id="desktop",
            revision_id="initial_screen",
        ),
    )
    user_upload = ImageContent(data=img_b64, mime_type="image/png", captured_frame=None)
    later_desktop = ImageContent(
        data=img_b64,
        mime_type="image/png",
        captured_frame=CapturedFrame(
            producer_scope="mcp:s1:desktop:desktop_actions",
            stream_id="desktop",
            revision_id="step-2",
        ),
    )
    messages = [
        Message(
            id="u0",
            role="user",
            content=[TextContent(text="kickoff " * 20), init_frame, user_upload],
        ),
        Message(id="a0", role="assistant", content=[TextContent(text="clicking")]),
        Message(
            id="t0",
            role="tool",
            tool_call_id="c1",
            tool_name="mcp__desktop_actions",
            content=[TextContent(text="ok"), later_desktop],
        ),
    ]
    pruned = pruning.prune_stale_frames_in_place(
        messages,
        now_ms=10_000_000,
        last_activity_ms=0,
        keep_recent_frames=1,
        flush=True,
    )
    # Initial desktop CapturedFrame on user message is reclaimed; unstamped user upload stays!
    assert pruned == 1
    surviving_user_imgs = [b for b in messages[0].content if isinstance(b, ImageContent)]
    assert len(surviving_user_imgs) == 1
    assert surviving_user_imgs[0].captured_frame is None


@pytest.mark.asyncio
async def test_output_read_diet_and_third_page_ranged_read_hint(tmp_path: Path) -> None:
    assert builtin.EVAL_OUTPUT_LIMIT_CHARS == 4 * 1024
    assert builtin.READ_RANGE_OUTPUT_LIMIT_CHARS == 8 * 1024
    assert builtin.READ_IMAGE_MAX_EDGE == 768
    assert DUPLICATE_READ_TEXT_MAX_AGE_ASSISTANT_TURNS == 16

    # Priority truncation preserves FAIL:/UNCHECKED:/PASS: on regular eval too.
    noisy = (
        "header line\n"
        + ("noise diagnostic line\n" * 400)
        + "FAIL: check_a expected 10 got 5\n"
        + "UNCHECKED: check_b pending\n"
        + "PASS: check_c ok\n"
    )
    res = eval_tool._build_render_result(
        "tc-prio",
        ok=True,
        stdout=noisy,
        stderr="",
        result_repr=None,
        error=None,
        display=[],
        context=None,
        code="print()",
        readonly=False,
    )
    assert len(res.text) <= builtin.EVAL_OUTPUT_LIMIT_CHARS
    assert "FAIL: check_a expected 10 got 5" in res.text
    assert "UNCHECKED: check_b pending" in res.text

    # 3rd ranged read of the same file appends the grep/eval pagination tip.
    big_txt = tmp_path / "dump.log"
    big_txt.write_text("\n".join(f"line {i}" for i in range(1, 200)), encoding="utf-8")
    read_tool = builtin.build_read_tool()
    assert read_tool.execute is not None
    ctx = ToolContext(cwd=str(tmp_path))
    r1 = await read_tool.execute("r1", {"path": str(big_txt), "range": "1-20"}, None, None, ctx)
    r2 = await read_tool.execute("r2", {"path": str(big_txt), "range": "21-40"}, None, None, ctx)
    r3 = await read_tool.execute("r3", {"path": str(big_txt), "range": "41-60"}, None, None, ctx)
    assert "3+ sequential ranged reads" not in r1.text
    assert "3+ sequential ranged reads" not in r2.text
    assert "3+ sequential ranged reads" in r3.text


def test_sequential_probe_batching_nudge_and_compound_reset() -> None:
    guard = loop_mod._NoProgressGuard(history=loop_mod.deque(maxlen=64))
    for i in range(3):
        b = guard.observe_batch(
            [ToolCall(id=f"c{i}", name="read", arguments={"path": f"f{i}.py"})],
            [
                ToolResult(
                    tool_call_id=f"c{i}", tool_name="read", content=[TextContent(text=f"t{i}")]
                )
            ],
            [False],
            check_unchanged=False,
        )
        assert b.sequential_probe_warn is False
    # 4th consecutive single-tool probe triggers sequential_probe_warn.
    b4 = guard.observe_batch(
        [ToolCall(id="c3", name="bash", arguments={"command": "ls -la"})],
        [ToolResult(tool_call_id="c3", tool_name="bash", content=[TextContent(text="out")])],
        [False],
        check_unchanged=False,
    )
    assert b4.sequential_probe_warn is True
    # Compound bash (with &&) resets consecutive_single_probe_turns to 0.
    b5 = guard.observe_batch(
        [ToolCall(id="c4", name="bash", arguments={"command": "ls && pwd"})],
        [ToolResult(tool_call_id="c4", tool_name="bash", content=[TextContent(text="out2")])],
        [False],
        check_unchanged=False,
    )
    assert b5.sequential_probe_warn is False
    assert guard.consecutive_single_probe_turns == 0


@pytest.mark.asyncio
async def test_cumulative_wait_circuit_breaker_and_5622_uncapped_noop() -> None:
    """t065: soft pivot >=120s, hard breaker >=240s capped; no-op uncapped."""
    # Verify generic passive-wait extractor across shell sleep AND polymorphic actions[].
    assert (
        loop_mod._passive_wait_seconds(
            ToolCall(
                id="w1",
                name="mcp__desktop_actions",
                arguments={
                    "actions": [
                        {"type": "wait", "seconds": 30},
                        {"type": "wait", "seconds": 30},
                        {"type": "screenshot"},
                    ]
                },
            )
        )
        == 60.0
    )
    assert (
        loop_mod._passive_wait_seconds(
            ToolCall(id="w2", name="bash", arguments={"command": "sleep 45 && echo hi"})
        )
        == 45.0
    )

    async def _run_loop_with_wall(wall_provider: Any) -> tuple[list[str], int]:
        dispatched_wait_calls = 0
        step = 0

        async def _fake_stream(_req: ChatRequest, _sig: Any):
            nonlocal step
            step += 1
            if step <= 4:
                yield StreamToolCallDelta(
                    index=0,
                    id=f"call_wait_{step}",
                    name="mcp__desktop_actions",
                    argument_delta=(
                        '{"actions":[{"type":"wait","seconds":90},' '{"type":"screenshot"}]}'
                    ),
                )
                yield StreamEndEvent(stop_reason="tool_use")
                return
            yield StreamTextDelta(delta="Switched strategy.")
            yield StreamEndEvent(stop_reason="stop")

        async def _wait_exec(tc_id: str, _args: dict[str, Any], *_rest: Any) -> ToolResult:
            nonlocal dispatched_wait_calls
            dispatched_wait_calls += 1
            return ToolResult(
                tool_call_id=tc_id,
                tool_name="mcp__desktop_actions",
                content=[TextContent(text="unchanged")],
            )

        wait_tool = AgentTool(
            name="mcp__desktop_actions",
            label="Desktop",
            description="desktop",
            parameters={"type": "object", "properties": {"actions": {"type": "array"}}},
            execute=_wait_exec,
        )
        ctx = loop_mod.LoopContext(
            system_blocks=["sys"],
            messages=[],
            tools=[wait_tool],
        )
        cfg = LoopConfig(
            model=ModelSpec(provider="test", model_id="m", context_window=100_000),
            stream_fn=_fake_stream,
            convert_to_llm=lambda msgs: [m for m in msgs if isinstance(m, Message)],
            autonomous_checkpoints=True,
            remaining_wall_s_provider=wall_provider,
            wall_budget_s=1800.0 if wall_provider is not None else None,
        )
        loop_engine = loop_mod.AgentLoop()
        async for _ev in loop_engine.run([Message.user("book train")], ctx, cfg):
            pass
        texts = [m.text or "" for m in ctx.messages if isinstance(m, Message)]
        return texts, dispatched_wait_calls

    # Capped session: soft pivot injected at step 1/2 (>=120s), hard breaker blocks step 4 (>=240s)!
    capped_texts, capped_dispatched = await _run_loop_with_wall(lambda: 900.0)
    assert any("Wait-loop guard:" in t for t in capped_texts)
    assert any("Wait-loop circuit breaker:" in t for t in capped_texts)
    assert capped_dispatched == 3  # 4th call blocked at >=270s (3*90s) without dispatch!

    # Uncapped session (#5622): 100% NO-OP! All 4 calls execute with zero breaker injections.
    uncapped_texts, uncapped_dispatched = await _run_loop_with_wall(None)
    assert not any("Wait-loop guard:" in t for t in uncapped_texts)
    assert not any("Wait-loop circuit breaker:" in t for t in uncapped_texts)
    assert uncapped_dispatched == 4


@pytest.mark.asyncio
async def test_5m_ttl_non_killing_soft_detach_and_5622_uncapped_noop(tmp_path: Path) -> None:
    """t092: detaches WITHOUT killing on wall-capped 5m-TTL session."""
    assert anthropic_cache_ttl.AUTOMATION_LONG_GAP_MIN_CONTEXT_TOKENS == 40_000

    marker = tmp_path / "finished.txt"
    cmd = (
        f'{sys.executable} -c "import time, pathlib; time.sleep(0.8); '
        f"pathlib.Path({str(marker)!r}).write_text('done')\""
    )

    # 1. Capped + non-jobs + 5m TTL soft-detach fires at 0.25s WITHOUT killing child!
    watchers: list[asyncio.Task[Any]] = []
    ctx_capped = ToolContext(
        cwd=str(tmp_path),
        scratchpad_dir=str(tmp_path),
        allow_background_jobs=False,
        remaining_wall_s_provider=lambda: 600.0,
        cache_ttl_fg_soft_detach_s=0.25,
        register_soft_detached_pid=lambda _pid, task: watchers.append(task),
    )
    t0 = time.monotonic()
    res = await builtin.execute_bash(
        "tc-detach",
        {"command": cmd, "timeout": 10.0},
        None,
        None,
        ctx_capped,
    )
    elapsed = time.monotonic() - t0
    assert res.is_error is False, res.text
    assert (res.details or {}).get("soft_detached") is True
    assert "detached (NOT killed)" in res.text
    assert elapsed < 0.75  # Returned before the 0.8s command finished!
    # Wait for detached child to finish undisturbed and prove it was NOT killed!
    if watchers:
        await asyncio.wait_for(asyncio.gather(*watchers, return_exceptions=True), timeout=5.0)
    assert marker.read_text(encoding="utf-8") == "done"

    # 2. Uncapped (#5622: remaining_wall_s_provider=None): 100% no-op, waits synchronously!
    marker2 = tmp_path / "finished_uncapped.txt"
    cmd2 = (
        f'{sys.executable} -c "import time, pathlib; time.sleep(0.5); '
        f"pathlib.Path({str(marker2)!r}).write_text('sync')\""
    )
    ctx_uncapped = ToolContext(
        cwd=str(tmp_path),
        scratchpad_dir=str(tmp_path),
        allow_background_jobs=False,
        remaining_wall_s_provider=None,
        cache_ttl_fg_soft_detach_s=0.15,
    )
    res_uncapped = await builtin.execute_bash(
        "tc-uncapped",
        {"command": cmd2, "timeout": 10.0},
        None,
        None,
        ctx_uncapped,
    )
    assert res_uncapped.is_error is False
    assert (res_uncapped.details or {}).get("soft_detached") is None
    assert marker2.read_text(encoding="utf-8") == "sync"


def test_artifact_integrity_tex_partial_drop_section_drop_and_md_drop(tmp_path: Path) -> None:
    """t072 regression: partial LaTeX env drop (2->1), section drop, and wholesale MD drop."""
    tex = tmp_path / "paper.tex"
    tex.write_text(
        "\\section{Intro}\n"
        "\\begin{itemize}\\item A\\end{itemize}\n"
        "\\section{Hyperparameters}\n"
        "\\begin{itemize}\\item LR=1e-4\\end{itemize}\n"
        "\\subsection{Schedule}\nText.\n",
        encoding="utf-8",
    )
    pre_tex = ai.capture_structural_fingerprint(tex)
    assert pre_tex is not None
    assert pre_tex.tex_section_count == 3

    # Drop ONE of the two itemize environments AND one subsection (leaving 1 itemize + 2 sections).
    tex.write_text(
        "\\section{Intro}\n"
        "\\begin{itemize}\\item A\\end{itemize}\n"
        "\\section{Hyperparameters}\n"
        "LR=1e-4.\n",
        encoding="utf-8",
    )
    post_tex = ai.capture_structural_fingerprint(tex)
    assert post_tex is not None
    findings = ai.check_structural_preservation(
        tex, pre_tex, request_text="Update hyperparameters with verified values"
    )
    codes = {f.code for f in findings}
    assert "TEX_STRUCTURE_DROPPED" in codes
    assert "TEX_SECTION_DROPPED" in codes

    # Explicit removal request exempts both cleanly.
    exempt_findings = ai.check_structural_preservation(
        tex,
        pre_tex,
        request_text="Remove bullet lists and merge sections into one overview",
    )
    assert not {f.code for f in exempt_findings} & {"TEX_STRUCTURE_DROPPED", "TEX_SECTION_DROPPED"}

    # Markdown wholesale table/list/heading drop.
    md = tmp_path / "README.md"
    md.write_text(
        "# Title\n\n## Overview\n\n## Details\n\n"
        "- item 1\n- item 2\n\n"
        "| ColA | ColB |\n| --- | --- |\n| 1 | 2 |\n",
        encoding="utf-8",
    )
    pre_md = ai.capture_structural_fingerprint(md)
    assert pre_md is not None
    assert pre_md.md_heading_count == 3
    assert pre_md.md_list_block_count == 1
    assert pre_md.md_table_count == 1

    md.write_text("# Title\n\nPlain summary paragraph only.\n", encoding="utf-8")
    post_md = ai.capture_structural_fingerprint(md)
    assert post_md is not None
    md_findings = ai.check_structural_preservation(
        md, pre_md, request_text="Update numbers in README.md"
    )
    assert any(f.code == "MD_STRUCTURE_DROPPED" and f.blocking for f in md_findings)
