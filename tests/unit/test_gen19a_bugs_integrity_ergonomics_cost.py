"""Gen 19A regression suite covering Slices 1A through 1G.

Tests:
- 1A: Cached per-yield ``snapshot_workspace_delta`` across Steps 2.25/2.30/2.35
      on pure bash/eval indirect writes + uniform ``integrity_gate_triggered`` /
      ``visual_gate_triggered`` booleans.
- 1B: ``dangerous-delete`` atomic scratchpad/temp overwrite FP fix at ``cwd=$HOME``
      (``_safe_temp_anchor``, single-file scratch ``mktemp``, safe ``dirname``,
      ``legacy_reads`` ``scratchpad=`` propagation, atomic-replacement review fact)
      + negative security invariants.
- 1C: Earlier wrap-up notice at ``remaining_tool_requests == 2``, 1-time ``+2``
      save-commit grace strictly on enforced completion-gate budgets (never on
      ``#5622`` uncapped turns or subagents), Step 2.25 cap ``16``/``24``, and
      0%-FP ``UNCOMMITTED_SCRATCHPAD_DELIVERABLE``.
- 1D: Pure-stdlib ``$0`` integrity checks (``.mlt``, ``.csv``/``.tsv``,
      read-only ``?mode=ro&immutable=1`` ``.sqlite``) + PPTX grouped-shape/table
      speaker-notes extraction, boilerplate scan, and protected notes under
      16 KiB truncation.
- 1E: ``eval`` top-level ``await``, stripped ``eval_worker.py`` traceback frames,
      cached ``/usr/bin/python3`` ``ModuleNotFoundError`` hint, char-neutral
      ``build_eval_tool()`` description documenting top-level ``await`` without
      polluting first-cell output, and confinement-safe ``scratchpad://`` in
      ``grep`` and ``glob``.
- 1F: OpenRouter ``anthropic/claude-sonnet-5.5`` ``cache_reads_price=0.10``
      override (first-party Anthropic ``0.20`` intact), retuned economic
      stale-frame flush (50 / 35k / 14.0), ``eval`` image reclamation, and
      cache-safe tail-pruning of immediately-retried ``invalid_arguments`` errors.
- 1G: Headless system-prompt trim via ``has_interactive_host``, ``has_bang_line``
      fix, ``no_workspace`` SHA-256 preservation, ``guide://app-files`` bullet,
      and ``guest_worker.build_kickoff_prompt`` exact ``desktop_actions`` schema.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import time
import types
import zipfile
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import pytest

from local_operator.compaction.pruning import (
    INVALID_ARGUMENTS_NOTICE,
    STALE_TOOL_READ_IMAGES_KEEP,
    STALE_TOOL_READ_IMAGES_TRIGGER,
    prune_tool_outputs,
    stale_flush_reason,
    stale_set,
)
from local_operator.evaluation.guest_worker import (
    GuestWorkerConfig,
    build_kickoff_prompt,
)
from local_operator.guardrails.check import (
    CallContext,
    GuardSettings,
    _build_delete_review_facts,
    _targets_text,
    build_delete_case,
    check_tool_call,
)
from local_operator.guardrails.classify import Risk, classify_bash
from local_operator.guardrails.resolve import resolve_command
from local_operator.harness.artifact_integrity import (
    INTEGRITY_GATE_BUDGET_MAX_REQUESTS,
    check_artifact_integrity,
    check_uncommitted_scratchpad_deliverables,
    inspect_pptx,
)
from local_operator.harness.request_admission import ScopedRequestBudget
from local_operator.harness.types import (
    FAULT_INVALID_ARGUMENTS,
    FAULT_KEY,
    AgentTool,
    ChatRequest,
    ImageContent,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    TextContent,
    ToolCall,
    ToolContext,
    ToolResult,
    Usage,
)
from local_operator.model import configure
from local_operator.model.registry import anthropic_models
from local_operator.prompts_api import build_system_blocks, render_template
from local_operator.session.session import ARTIFACT_INTEGRITY_GATE_MAX_REQUESTS, Session
from local_operator.session.transcript import Transcript
from local_operator.tools import builtin
from local_operator.tools import eval as eval_tool
from local_operator.tools import eval_worker
from local_operator.tools.rich_documents import (
    RICH_DOC_TEXT_LIMIT_CHARS,
    read_rich_document,
)

MODEL = ModelSpec(
    provider="anthropic",
    model_id="claude-sonnet-4-5",
    context_window=200_000,
    max_output_tokens=8192,
    supports_images=True,
)


class _ScopedStream:
    """Minimal stream_fn honoring ``ScopedRequestBudget`` admission."""

    def __init__(self, reply_fn: Callable[[ChatRequest], list[Any]]) -> None:
        self._reply_fn = reply_fn
        self._scoped_request_budgets: list[Any] = []

    def install_scoped_request_budget(self, budget: Any) -> Callable[[], None]:
        self._scoped_request_budgets.append(budget)

        def uninstall() -> None:
            if budget in self._scoped_request_budgets:
                self._scoped_request_budgets.remove(budget)

        return uninstall

    async def __call__(self, request: ChatRequest, signal: Any = None) -> AsyncIterator[Any]:
        del signal
        finishes: list[Callable[[], None]] = []
        rollbacks: list[Callable[[], None]] = []
        try:
            for budget in list(self._scoped_request_budgets):
                finish, rollback = budget.admit("req")
                finishes.append(finish)
                rollbacks.append(rollback)
        except Exception:
            for rb in reversed(rollbacks):
                rb()
            raise
        try:
            for ev in self._reply_fn(request):
                yield ev
        finally:
            for finish in reversed(finishes):
                finish()


def _tool_turn(name: str, args: dict[str, Any], *, call_id: str) -> list[Any]:
    return [
        StreamToolCallDelta(index=0, id=call_id, name=name, argument_delta=json.dumps(args)),
        StreamEndEvent(stop_reason="toolUse", usage=Usage(input_tokens=100, output_tokens=20)),
    ]


def _text_turn(text: str) -> list[Any]:
    return [
        StreamTextDelta(delta=text),
        StreamEndEvent(stop_reason="stop", usage=Usage(input_tokens=100, output_tokens=20)),
    ]


def _make_pptx(
    path: Path,
    slides: list[tuple[str, list[str], str]],
    *,
    grouped_note_slide: int | None = None,
    table_note_slide: int | None = None,
) -> None:
    """Build a valid minimal OOXML ``.pptx`` with slide text and speaker notes."""
    pres_rels = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">',
    ]
    sld_ids = []
    with zipfile.ZipFile(path, "w") as zf:
        for idx, (title, paras, notes) in enumerate(slides, start=1):
            rid = f"rId{idx}"
            sld_ids.append(
                f'<p:sldId id="{255 + idx}" '
                f'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
                f'r:id="{rid}"/>'
            )
            pres_rels.append(
                f'<Relationship Id="{rid}" '
                'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" '
                f'Target="slides/slide{idx}.xml"/>'
            )
            para_xml = "".join(f"<a:p><a:r><a:t>{p}</a:t></a:r></a:p>" for p in paras)
            slide_xml = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                "<p:cSld><p:spTree>"
                '<p:sp><p:nvSpPr><p:cNvPr id="2" name="Title"/><p:cNvSpPr/>'
                '<p:nvPr><p:ph type="title"/></p:nvPr></p:nvSpPr>'
                f"<p:txBody><a:bodyPr/><a:p><a:r><a:t>{title}</a:t></a:r></a:p></p:txBody></p:sp>"
                '<p:sp><p:nvSpPr><p:cNvPr id="3" name="Body"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
                f"<p:txBody><a:bodyPr/>{para_xml}</p:txBody></p:sp>"
                "</p:spTree></p:cSld></p:sld>"
            )
            zf.writestr(f"ppt/slides/slide{idx}.xml", slide_xml)
            if notes:
                zf.writestr(
                    f"ppt/slides/_rels/slide{idx}.xml.rels",
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<Relationships xmlns="http://schemas.openxmlformats.org/'
                    'package/2006/relationships">'
                    '<Relationship Id="rIdN" '
                    'Type="http://schemas.openxmlformats.org/officeDocument/2006/'
                    'relationships/notesSlide" '
                    f'Target="../notesSlides/notesSlide{idx}.xml"/>'
                    "</Relationships>",
                )
                extra_xml = ""
                if grouped_note_slide == idx:
                    extra_xml = (
                        '<p:grpSp><p:nvGrpSpPr><p:cNvPr id="9" name="Grp"/><p:cNvGrpSpPr/>'
                        "<p:nvPr/></p:nvGrpSpPr><p:grpSpPr/>"
                        '<p:sp><p:nvSpPr><p:cNvPr id="10" name="GroupedNote"/><p:cNvSpPr/>'
                        "<p:nvPr/></p:nvSpPr>"
                        f"<p:txBody><a:bodyPr/><a:p><a:r><a:t>{notes}</a:t></a:r></a:p></p:txBody>"
                        "</p:sp></p:grpSp>"
                    )
                elif table_note_slide == idx:
                    extra_xml = (
                        "<p:graphicFrame><a:graphic><a:graphicData><a:tbl>"
                        f"<a:tr><a:tc><a:txBody><a:p><a:r><a:t>{notes}</a:t>"
                        "</a:r></a:p></a:txBody></a:tc></a:tr>"
                        "</a:tbl></a:graphicData></a:graphic></p:graphicFrame>"
                    )
                else:
                    extra_xml = (
                        '<p:sp><p:nvSpPr><p:cNvPr id="5" name="Notes"/><p:cNvSpPr/>'
                        '<p:nvPr><p:ph type="body"/></p:nvPr></p:nvSpPr>'
                        f"<p:txBody><a:bodyPr/><a:p><a:r><a:t>{notes}</a:t>"
                        "</a:r></a:p></p:txBody></p:sp>"
                    )
                notes_xml = (
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<p:notes xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                    "<p:cSld><p:spTree>"
                    '<p:sp><p:nvSpPr><p:cNvPr id="4" name="SlideNum"/><p:cNvSpPr/>'
                    '<p:nvPr><p:ph type="sldNum"/></p:nvPr></p:nvSpPr>'
                    f"<p:txBody><a:bodyPr/><a:p><a:r><a:t>{idx}</a:t></a:r></a:p></p:txBody></p:sp>"
                    f"{extra_xml}"
                    "</p:spTree></p:cSld></p:notes>"
                )
                zf.writestr(f"ppt/notesSlides/notesSlide{idx}.xml", notes_xml)
        pres_rels.append("</Relationships>")
        zf.writestr("ppt/_rels/presentation.xml.rels", "\n".join(pres_rels))
        zf.writestr(
            "ppt/presentation.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
            '<p:sldSz cx="9144000" cy="6858000"/>'
            f"<p:sldIdLst>{''.join(sld_ids)}</p:sldIdLst>"
            "</p:presentation>",
        )


# ---------------------------------------------------------------------------
# Slice 1A: Cached workspace-delta discovery across Steps 2.25 / 2.30 / 2.35
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_1a_indirect_bash_write_uses_single_cached_delta_scan_and_emits_booleans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pure bash script indirectly writing an uninspected visual file (no
    direct file-path mention in the command) triggers ONE cached
    ``snapshot_workspace_delta`` shared across Steps 2.25, 2.30, and 2.35, and
    telemetry emits ``integrity_gate_triggered`` and ``visual_gate_triggered``."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_1a"))
    ws = tmp_path / "ws_1a"
    ws.mkdir()
    script = ws / "gen_chart.py"
    # Tiny valid 1x1 PNG bytes written indirectly by script without naming chart.png in bash cmd.
    png_bytes = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
        b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    script.write_text(
        f"from pathlib import Path\nPath({str(ws / 'chart.png')!r}).write_bytes({png_bytes!r})\n",
        encoding="utf-8",
    )

    async def bash_exec(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        cmd = str(args.get("command", ""))
        if "gen_chart.py" in cmd:
            subprocess.run([sys.executable, str(script)], check=True)
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="bash",
            content=[TextContent(text="ok\n")],
            details={"exit_code": 0},
        )

    step = 0
    visual_prompts: list[str] = []

    def reply(req: ChatRequest) -> list[Any]:
        nonlocal step
        step += 1
        last = req.messages[-1].text if req.messages else ""
        if "visual" in last.lower() and "chart.png" in last:
            visual_prompts.append(last)
            return _text_turn("Inspected chart.png.")
        if step == 1:
            return _tool_turn("bash", {"command": f"{sys.executable} gen_chart.py"}, call_id="b1")
        return _text_turn("Generated output.")

    sess = Session(
        model=MODEL,
        stream_fn=_ScopedStream(reply),
        tools=[
            AgentTool(
                name="bash",
                description="bash",
                parameters={"type": "object", "properties": {"command": {"type": "string"}}},
                execute=bash_exec,
            )
        ],
        transcript=Transcript(tmp_path / "t_1a"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess.set_completion_verification("auto", strategy="deterministic")

    scan_calls = 0
    from local_operator.harness.artifact_ledger import ExecutionArtifactLedger

    orig_snapshot = ExecutionArtifactLedger.snapshot_workspace_delta

    def counted_snapshot(self_ledger: ExecutionArtifactLedger, *a: Any, **kw: Any) -> Any:
        nonlocal scan_calls
        scan_calls += 1
        return orig_snapshot(self_ledger, *a, **kw)

    monkeypatch.setattr(ExecutionArtifactLedger, "snapshot_workspace_delta", counted_snapshot)
    try:
        await sess.prompt("Run gen_chart.py and verify the chart.")
    finally:
        await sess.dispose()

    # Step 2.25 ran the scan once; Step 2.30 reused the exact cached delta -> 1 scan!
    assert scan_calls == 1
    assert visual_prompts, "Step 2.30 must discover indirectly written chart.png via delta scan"
    tel = sess.completion_verification_telemetry
    assert tel["integrity_gate_triggered"] is False
    assert tel["integrity_gate_triggered_count"] == 0
    assert tel["visual_gate_triggered"] is True
    assert tel["visual_gate_triggered_count"] == 1


@pytest.mark.asyncio
async def test_1a_pure_write_turn_skips_workspace_delta_scan_while_indirect_eval_runs_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pure ``write``/``edit`` turns already record every exact path in
    ``explicit_mutated_files`` and must perform 0 ``snapshot_workspace_delta``
    scans across Steps 2.25/2.30/2.35, whereas an indirect ``eval`` mutation
    performs exactly 1 cached delta scan."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_1a_scope"))
    from local_operator.harness.artifact_ledger import ExecutionArtifactLedger

    # 1) Pure write turn -> 0 workspace delta scans.
    ws_write = tmp_path / "ws_1a_write"
    ws_write.mkdir()

    async def write_exec(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        p = ws_write / str(args["path"])
        p.write_text(str(args["content"]), encoding="utf-8")
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="write",
            content=[TextContent(text="ok")],
        )

    w_step = 0

    def reply_write(_req: ChatRequest) -> list[Any]:
        nonlocal w_step
        w_step += 1
        if w_step == 1:
            return _tool_turn("write", {"path": "notes.txt", "content": "v1\n"}, call_id="w1")
        if w_step == 2:
            # Writing the same path twice still has 0 indirect mutations.
            return _tool_turn("write", {"path": "notes.txt", "content": "v2\n"}, call_id="w2")
        return _text_turn("Updated notes.txt.")

    write_scans = 0
    orig_snapshot = ExecutionArtifactLedger.snapshot_workspace_delta

    def count_write_scans(self_ledger: ExecutionArtifactLedger, *a: Any, **kw: Any) -> Any:
        nonlocal write_scans
        write_scans += 1
        return orig_snapshot(self_ledger, *a, **kw)

    monkeypatch.setattr(ExecutionArtifactLedger, "snapshot_workspace_delta", count_write_scans)
    sess_write = Session(
        model=MODEL,
        stream_fn=_ScopedStream(reply_write),
        tools=[AgentTool(name="write", description="write", execute=write_exec)],
        transcript=Transcript(tmp_path / "t_1a_write"),
        cwd=str(ws_write),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess_write.set_completion_verification("auto", strategy="deterministic")
    try:
        await sess_write.prompt("Update notes.txt twice.")
    finally:
        await sess_write.dispose()
    assert write_scans == 0

    # 2) Indirect eval mutation writing a PNG -> exactly 1 cached delta scan!
    ws_eval = tmp_path / "ws_1a_eval"
    ws_eval.mkdir()
    png_bytes = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
        b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
    )

    async def eval_exec(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        del args
        (ws_eval / "plot.png").write_bytes(png_bytes)
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="eval",
            content=[TextContent(text="result: None")],
        )

    e_step = 0
    eval_visual_prompts: list[str] = []

    def reply_eval(req: ChatRequest) -> list[Any]:
        nonlocal e_step
        e_step += 1
        last = req.messages[-1].text if req.messages else ""
        if "visual" in last.lower() and "plot.png" in last:
            eval_visual_prompts.append(last)
            return _text_turn("Inspected plot.png.")
        if e_step == 1:
            return _tool_turn(
                "eval",
                {"code": "from pathlib import Path\nPath('tmp_name').write_bytes(b'x')"},
                call_id="ev1",
            )
        return _text_turn("Rendered plot.")

    eval_scans = 0

    def count_eval_scans(self_ledger: ExecutionArtifactLedger, *a: Any, **kw: Any) -> Any:
        nonlocal eval_scans
        eval_scans += 1
        return orig_snapshot(self_ledger, *a, **kw)

    monkeypatch.setattr(ExecutionArtifactLedger, "snapshot_workspace_delta", count_eval_scans)
    sess_eval = Session(
        model=MODEL,
        stream_fn=_ScopedStream(reply_eval),
        tools=[AgentTool(name="eval", description="eval", execute=eval_exec)],
        transcript=Transcript(tmp_path / "t_1a_eval"),
        cwd=str(ws_eval),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess_eval.set_completion_verification("auto", strategy="deterministic")
    try:
        await sess_eval.prompt("Render plot via eval.")
    finally:
        await sess_eval.dispose()
    assert eval_scans == 1
    assert eval_visual_prompts, "Step 2.30 must discover plot.png from indirect eval mutation"


# ---------------------------------------------------------------------------
# Slice 1B: dangerous-delete atomic scratchpad/temp overwrite FP fix
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_1b_atomic_scratchpad_temp_replace_at_home_and_negative_security(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    (home / "Desktop").mkdir(parents=True)
    (home / ".ssh").mkdir()
    (home / ".ssh" / "authorized_keys").write_text("ssh-ed25519 AAAA\n", encoding="utf-8")
    model = home / "Desktop" / "model.xlsx"
    model.write_bytes(b"old-workbook")
    pad = home / ".local-operator" / "sessions" / "sess19a" / "scratchpad"
    pad.mkdir(parents=True)
    (pad / "repaired.xlsx").write_bytes(b"new-workbook")
    env = {
        "HOME": str(home),
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "LOCAL_OPERATOR_SCRATCHPAD": str(pad),
        "TMPDIR": "/tmp",
    }

    # Positive atomic-replace shapes at cwd == $HOME: HIGH (NEVER CRITICAL),
    # fast-allowed on ephemeral_sandbox_deletes=True, and explicit structured
    # atomic-replacement fact on interactive review.
    atomic_cmds = [
        (
            'tmp=$(mktemp); cp "$LOCAL_OPERATOR_SCRATCHPAD/repaired.xlsx" "$tmp"; '
            'mv "$tmp" ~/Desktop/model.xlsx'
        ),
        's="$LOCAL_OPERATOR_SCRATCHPAD"; f=~/Desktop/model.xlsx; mv "$s/repaired.xlsx" "$f"',
        (
            's="$LOCAL_OPERATOR_SCRATCHPAD"; f=~/Desktop/model.xlsx; '
            'tmp=$(mktemp "$s/repaired.XXXXXX"); cp "$s/repaired.xlsx" "$tmp"; mv "$tmp" "$f"'
        ),
        (
            's="$LOCAL_OPERATOR_SCRATCHPAD"; f=~/Desktop/model.xlsx; '
            'tmp=$(mktemp -p "$s" repaired.XXXXXX); cp "$s/repaired.xlsx" "$tmp"; mv "$tmp" "$f"'
        ),
        (
            's="$LOCAL_OPERATOR_SCRATCHPAD"; f=~/Desktop/model.xlsx; '
            'tmp=$(mktemp --tmpdir="$s" repaired.XXXXXX); '
            'cp "$s/repaired.xlsx" "$tmp"; mv "$tmp" "$f"'
        ),
    ]
    for cmd in atomic_cmds:
        verdict = classify_bash(
            cmd, cwd=str(home), env=env, scratchpad=str(pad), session_id="sess19a"
        )
        assert verdict.risk is Risk.HIGH, (cmd, verdict)
        ctx_eph = CallContext(
            cwd=str(home),
            env=env,
            scratchpad=str(pad),
            session_id="sess19a",
            ephemeral_sandbox_deletes=True,
        )
        out_eph = await check_tool_call(
            "bash", {"command": cmd}, ctx_eph, judge=None, settings=GuardSettings(enabled=True)
        )
        assert out_eph is not None and out_eph.blocked is False, (cmd, out_eph)
        facts = _build_delete_review_facts(
            cmd,
            verdict,
            build_delete_case(verdict, ctx_eph),
            _targets_text(verdict, command=cmd),
            scratchpad=str(pad),
        )
        assert any(
            "Atomic in-place replacement: session-owned scratchpad/temp file" in f for f in facts
        ), (
            cmd,
            facts,
        )

    # Straight-line dirname atomic staging at cwd == $HOME stays HIGH (NOT CRITICAL).
    dirname_cmd = (
        'f=~/Desktop/model.xlsx; d=$(dirname "$f"); tmp="$d/.tmp.$$"; '
        'cp "$LOCAL_OPERATOR_SCRATCHPAD/repaired.xlsx" "$tmp"; mv "$tmp" "$f"'
    )
    v_dir = classify_bash(
        dirname_cmd, cwd=str(home), env=env, scratchpad=str(pad), session_id="sess19a"
    )
    assert v_dir.risk is Risk.HIGH
    ctx_dir = CallContext(
        cwd=str(home),
        env=env,
        scratchpad=str(pad),
        session_id="sess19a",
        ephemeral_sandbox_deletes=True,
    )
    out_dir = await check_tool_call(
        "bash", {"command": dirname_cmd}, ctx_dir, judge=None, settings=GuardSettings(enabled=True)
    )
    assert out_dir is not None and out_dir.blocked is False

    # legacy_reads=True twin keeps scratchpad=scratchpad (time prefix engages reads_engaged).
    timed_cmd = (
        'time ( true ); s="$LOCAL_OPERATOR_SCRATCHPAD"; f=~/Desktop/model.xlsx; '
        'tmp=$(mktemp "$s/repaired.XXXXXX"); mv "$tmp" "$f"'
    )
    v_timed = classify_bash(
        timed_cmd, cwd=str(home), env=env, scratchpad=str(pad), session_id="sess19a"
    )
    assert v_timed.risk is Risk.HIGH

    # Negative security invariants: MUST remain CRITICAL / NEVER bypassed!
    for critical_cmd in (
        'rm -rf "$UNKNOWN"',
        'mv "$UNKNOWN" ~/Desktop/model.xlsx',
        'tmp=$(mktemp -p ~/.ssh XXXXXX); rm "$tmp"',
        'TMPDIR="$HOME/.ssh"; tmp=$(mktemp); rm "$tmp"',
    ):
        v_crit = classify_bash(
            critical_cmd, cwd=str(home), env=env, scratchpad=str(pad), session_id="sess19a"
        )
        assert v_crit.risk is Risk.CRITICAL, (critical_cmd, v_crit)

    # Credential destination MUST NEVER be bypassed even when ephemeral_sandbox_deletes=True,
    # and must NOT receive the reassuring atomic-replacement fact.
    ssh_cmd = 's="$LOCAL_OPERATOR_SCRATCHPAD"; mv "$s/repaired.xlsx" ~/.ssh/authorized_keys'
    ctx_ssh = CallContext(
        cwd=str(home),
        env=env,
        scratchpad=str(pad),
        session_id="sess19a",
        ephemeral_sandbox_deletes=True,
    )
    v_ssh = classify_bash(
        ssh_cmd, cwd=str(home), env=env, scratchpad=str(pad), session_id="sess19a"
    )
    out_ssh = await check_tool_call(
        "bash", {"command": ssh_cmd}, ctx_ssh, judge=None, settings=GuardSettings(enabled=True)
    )
    assert out_ssh is not None and out_ssh.blocked is True
    ssh_facts = _build_delete_review_facts(
        ssh_cmd,
        v_ssh,
        build_delete_case(v_ssh, ctx_ssh),
        _targets_text(v_ssh, command=ssh_cmd),
        scratchpad=str(pad),
    )
    assert not any("Atomic in-place replacement:" in f for f in ssh_facts)
    # Direct resolve_command sanity: no resolver errors.
    assert not resolve_command(
        atomic_cmds[2], cwd=str(home), env=env, home=str(home), scratchpad=str(pad)
    ).opaque_reasons


# ---------------------------------------------------------------------------
# Slice 1C: Save-commit grace, budget caps, & UNCOMMITTED_SCRATCHPAD_DELIVERABLE
# ---------------------------------------------------------------------------


def test_1c_budget_wrapup_grace_and_uncommitted_scratchpad_check(tmp_path: Path) -> None:
    assert ARTIFACT_INTEGRITY_GATE_MAX_REQUESTS == 12
    assert INTEGRITY_GATE_BUDGET_MAX_REQUESTS == 16

    # Enforced budget: +2 grace works once, refuses second call.
    b_enforced = ScopedRequestBudget(6, scope="artifact-integrity-gate", enforced=True)
    assert b_enforced.grant_save_commit_grace(2) is True
    assert b_enforced.max_requests == 8
    assert b_enforced.grant_save_commit_grace(2) is False
    assert b_enforced.max_requests == 8

    # Unenforced budget (#5622): zero wrap-up notices and grace is a strict no-op!
    b_uncapped = ScopedRequestBudget(6, scope="artifact-integrity-gate", enforced=False)
    for idx in range(10):
        f, _ = b_uncapped.admit(f"u-{idx}")
        f()
        assert b_uncapped.consume_wrapup_notice() is None
    assert b_uncapped.grant_save_commit_grace(2) is False
    assert b_uncapped.max_requests == 6

    # UNCOMMITTED_SCRATCHPAD_DELIVERABLE strict 0%-FP conjunction.
    ws = tmp_path / "ws_scratch"
    ws.mkdir()
    pad = tmp_path / "pad_scratch"
    pad.mkdir()
    target = ws / "q1_board_deck.pptx"
    target.write_bytes(b"old-deck-bytes")
    old_ns = time.time_ns() - 10_000_000_000
    os.utime(target, ns=(old_ns, old_ns))
    turn_start_ns = time.time_ns() - 5_000_000_000

    # Excluded names (backup, stage, tmp, .py) -> 0 findings.
    for ignored in (
        "q1_board_deck_backup.pptx",
        "stage1_q1_board_deck.pptx",
        "tmp_q1_board_deck.pptx",
        "repair.py",
    ):
        (pad / ignored).write_bytes(b"ignored-content")
    assert (
        check_uncommitted_scratchpad_deliverables(
            pad, [target], turn_start_ns=turn_start_ns, final_text="Done."
        )
        == []
    )

    # Identical SHA-256 -> 0 findings.
    repaired = pad / "repaired_q1_board_deck.pptx"
    repaired.write_bytes(b"old-deck-bytes")
    assert (
        check_uncommitted_scratchpad_deliverables(
            pad, [target], turn_start_ns=turn_start_ns, final_text="Done."
        )
        == []
    )

    # Newer repaired deliverable with different bytes -> BLOCKING finding!
    repaired.write_bytes(b"new-repaired-deck-bytes")
    findings = check_uncommitted_scratchpad_deliverables(
        pad, [target], turn_start_ns=turn_start_ns, final_text="Updated presentation."
    )
    assert len(findings) == 1
    assert findings[0].code == "UNCOMMITTED_SCRATCHPAD_DELIVERABLE"
    assert findings[0].blocking is True
    assert "Copy/move" in findings[0].remediation_hint

    # Explicitly described as intentionally kept separate -> 0 findings.
    assert (
        check_uncommitted_scratchpad_deliverables(
            pad,
            [target],
            turn_start_ns=turn_start_ns,
            final_text="The updated copy was intentionally left in scratchpad for comparison.",
        )
        == []
    )


@pytest.mark.asyncio
async def test_1c_session_save_commit_grace_rescues_penultimate_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When an enforced completion-gate budget hits 0 remaining tool requests
    right after an errored tool batch while a newer repaired file sits in
    scratchpad, ``Session`` grants a 1-time ``+2`` save-commit grace so the
    model can copy the repaired file into place instead of hitting tool refusal."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_grace"))
    ws = tmp_path / "ws_grace"
    ws.mkdir()
    target = ws / "report.csv"
    target.write_text("a,b\n1,2,3\n", encoding="utf-8")
    old_ns = time.time_ns() - 10_000_000_000
    os.utime(target, ns=(old_ns, old_ns))

    pad = tmp_path / "pad_grace"
    pad.mkdir()
    repaired = pad / "repaired_report.csv"

    async def write_exec(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        p = ws / str(args["path"])
        p.write_text(str(args["content"]), encoding="utf-8")
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="write", content=[TextContent(text="ok")]
        )

    async def bash_exec(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        cmd = str(args.get("command", ""))
        if cmd == "fail_step":
            repaired.write_text("a,b\n1,2\n", encoding="utf-8")
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="bash",
                content=[TextContent(text="traceback error")],
                details={"exit_code": 1},
                is_error=True,
            )
        if cmd == "commit_copy":
            target.write_text(repaired.read_text(encoding="utf-8"), encoding="utf-8")
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="bash",
                content=[TextContent(text="copied")],
                details={"exit_code": 0},
            )
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="bash",
            content=[TextContent(text="ok")],
            details={"exit_code": 0},
        )

    step = 0
    grace_seen = False

    def reply(req: ChatRequest) -> list[Any]:
        nonlocal step, grace_seen
        step += 1
        last_text = req.messages[-1].text if req.messages else ""
        if "Save-commit grace (+2 requests)" in last_text:
            grace_seen = True
            return _tool_turn("bash", {"command": "commit_copy"}, call_id="commit-1")
        if step == 1:
            # Write ragged CSV so Step 2.25 triggers cleanly.
            return _tool_turn(
                "write", {"path": "report.csv", "content": "a,b\n1,2,3\n"}, call_id="w-bad"
            )
        if step == 2:
            return _text_turn("Wrote report.csv.")
        # Inside Step 2.25 (cap=12 -> tool_cap=10): run 9 normal bash steps
        # (steps 3..11) then 1 failing step at request 10 (step 12) -> 0 tool
        # requests left -> grace fires!
        if 3 <= step <= 11:
            return _tool_turn("bash", {"command": "noop"}, call_id=f"n-{step}")
        if step == 12:
            # Backdate target by 3s so scratchpad repaired file is strictly >1s newer.
            t_old = time.time_ns() - 3_000_000_000
            os.utime(target, ns=(t_old, t_old))
            return _tool_turn("bash", {"command": "fail_step"}, call_id="fail-1")
        return _text_turn("Copied repaired report.csv and verified.")

    sess = Session(
        model=MODEL,
        stream_fn=_ScopedStream(reply),
        tools=[
            AgentTool(name="write", description="w", execute=write_exec),
            AgentTool(name="bash", description="b", execute=bash_exec),
        ],
        transcript=Transcript(tmp_path / "t_grace"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess.set_completion_verification("auto", strategy="deterministic")
    sess.set_completion_verification_context(remaining_wall_s_provider=lambda: 3600.0)
    monkeypatch.setattr(sess, "_scratchpad_dir", lambda: str(pad))
    try:
        await sess.prompt("Fix report.csv.")
    finally:
        await sess.dispose()

    assert grace_seen is True
    assert target.read_text(encoding="utf-8") == "a,b\n1,2\n"
    assert sess.completion_verification_telemetry["integrity_gate_budget_hit"] is False


@pytest.mark.asyncio
async def test_1c_last_tool_batch_error_skips_rendered_injections_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``_last_tool_batch_had_error`` and save-commit grace must look past trailing
    ``RENDERED_INJECTION_KEY`` user notices appended by ``AgentLoop`` (recovery,
    autonomous checkpoint, unchanged-batch advisory), while still returning
    ``False`` if an ordinary user turn or assistant message sits after the tool
    result."""
    from local_operator.compaction.cutpoint import RENDERED_INJECTION_KEY
    from local_operator.harness.artifact_ledger import ExecutionArtifactLedger

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_inj"))
    ws = tmp_path / "ws_inj"
    ws.mkdir()
    target = ws / "report.csv"
    target.write_text("a,b\n1,2,3\n", encoding="utf-8")
    old_ns = time.time_ns() - 5_000_000_000
    os.utime(target, ns=(old_ns, old_ns))
    pad = tmp_path / "pad_inj"
    pad.mkdir()
    (pad / "repaired_report.csv").write_text("a,b\n1,2\n", encoding="utf-8")

    sess = Session(
        model=MODEL,
        stream_fn=_ScopedStream(lambda _req: _text_turn("ok")),
        tools=[],
        transcript=Transcript(tmp_path / "t_inj"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    monkeypatch.setattr(sess, "_scratchpad_dir", lambda: str(pad))
    ledger = ExecutionArtifactLedger(cwd=str(ws), turn_start_ns=time.time_ns() - 10_000_000_000)
    ledger.record_tool_execution("write", {"path": str(target)}, "ok")
    sess._turn_artifact_ledger = ledger

    failed_tool = Message(
        role="tool",
        tool_call_id="t1",
        tool_name="bash",
        is_error=True,
        content=[TextContent(text="boom")],
        provider_payload={"details": {"exit_code": 1}},
    )
    injected_checkpoint = Message.user(
        "Autonomous checkpoint.",
        provider_payload={RENDERED_INJECTION_KEY: True},
    )
    injected_advisory = Message.user(
        "Unchanged batch advisory.",
        provider_payload={RENDERED_INJECTION_KEY: True},
    )

    try:
        # Trailing harness-injected user notices are skipped -> True, and
        # save-commit grace triggers cleanly!
        sess._context.messages = [
            Message.user("Fix report.csv"),
            Message.assistant("", tool_calls=[ToolCall(id="t1", name="bash", arguments={})]),
            failed_tool,
            injected_checkpoint,
            injected_advisory,
        ]
        assert sess._last_tool_batch_had_error() is True

        budget = ScopedRequestBudget(4, scope="artifact-integrity-gate", enforced=True)
        # Consume 2 requests so remaining_tool_requests == 0 (max=4, tool_cap=2).
        for idx in range(2):
            fin, _ = budget.admit(f"req-{idx}")
            fin()
        assert budget.remaining_tool_requests == 0
        sess._scoped_request_budgets.append(budget)
        notice = sess._consume_scoped_budget_wrapup_notice()
        assert notice is not None and "Save-commit grace (+2 requests)" in notice
        assert budget.max_requests == 6

        # An ordinary user message after the failed tool batch -> False!
        sess._context.messages = [
            Message.user("Fix report.csv"),
            failed_tool,
            Message.user("Actually do something else."),
        ]
        assert sess._last_tool_batch_had_error() is False

        # An assistant message after the failed tool batch -> False!
        sess._context.messages = [
            Message.user("Fix report.csv"),
            failed_tool,
            Message.assistant("Done."),
        ]
        assert sess._last_tool_batch_had_error() is False
    finally:
        await sess.dispose()


# ---------------------------------------------------------------------------
# Slice 1D: MLT, CSV, SQLite integrity & PPTX speaker-notes visibility
# ---------------------------------------------------------------------------


def test_1d_mlt_csv_sqlite_integrity_and_pptx_notes_protection(tmp_path: Path) -> None:
    # 1. MLT: broken resource, generator exemption, & dropped audio track.
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"mp4data")
    mlt_pre = tmp_path / "pre.mlt"
    mlt_pre.write_text(
        '<mlt><producer id="p0"><property name="mlt_service">avformat</property>'
        '<property name="resource">clip.mp4</property></producer>'
        '<tractor id="t0"><multitrack><track producer="p0"/></multitrack></tractor></mlt>',
        encoding="utf-8",
    )
    assert check_artifact_integrity(mlt_pre) == []

    mlt_broken = tmp_path / "broken.mlt"
    mlt_broken.write_text(
        '<mlt><producer id="bg"><property name="mlt_service">color</property>'
        '<property name="resource">BLACK</property></producer>'
        '<producer id="p1"><property name="mlt_service">avformat-novalidate</property>'
        '<property name="resource">avformat-novalidate:missing_clip.mp4</property></producer>'
        '<tractor id="t0"><multitrack><track producer="bg"/>'
        '<track producer="p1" hide="audio"/></multitrack></tractor></mlt>',
        encoding="utf-8",
    )
    mlt_findings = check_artifact_integrity(
        mlt_broken, backup_path=mlt_pre, request_text="Trim intro"
    )
    codes = {f.code for f in mlt_findings if f.blocking}
    assert "MLT_BROKEN_RESOURCE" in codes
    assert "MLT_MISSING_AUDIO_TRACK" in codes

    # Explicit mute request suppresses MLT_MISSING_AUDIO_TRACK.
    mlt_muted = check_artifact_integrity(
        mlt_broken, backup_path=mlt_pre, request_text="Remove audio and mute video"
    )
    assert "MLT_MISSING_AUDIO_TRACK" not in {f.code for f in mlt_muted}

    # 2. CSV / TSV: ragged rows vs valid multi-section & comment-preamble CSVs.
    bad_csv = tmp_path / "ragged.csv"
    bad_csv.write_text("col1,col2,col3\n1,2,3\n4,5\n", encoding="utf-8")
    csv_findings = check_artifact_integrity(bad_csv)
    assert [f.code for f in csv_findings] == ["CSV_RAGGED_ROWS"]
    assert csv_findings[0].blocking is True

    multi_section_csv = tmp_path / "report.csv"
    multi_section_csv.write_text(
        "SectionA,Val\nx,1\n\nSummary,Q1,Q2,Q3\ntot,1,2,3\n", encoding="utf-8"
    )
    assert check_artifact_integrity(multi_section_csv) == []

    comment_csv = tmp_path / "commented.csv"
    comment_csv.write_text("# generated report\na,b\n1,2,3\n", encoding="utf-8")
    assert check_artifact_integrity(comment_csv) == []

    # 3. SQLite: valid DB (zero WAL/SHM created), corrupt DB, non-SQLite .db skip.
    good_db = tmp_path / "good.sqlite"
    conn = sqlite3.connect(str(good_db))
    conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT)")
    conn.execute("INSERT INTO items VALUES (1, 'ok')")
    conn.commit()
    conn.close()
    assert check_artifact_integrity(good_db) == []
    assert not (tmp_path / "good.sqlite-wal").exists()
    assert not (tmp_path / "good.sqlite-shm").exists()

    corrupt_db = tmp_path / "corrupt.sqlite"
    raw_db = bytearray(good_db.read_bytes())
    # Corrupt payload pages past the 100-byte header so quick_check fails.
    for i in range(100, min(len(raw_db), 4096)):
        raw_db[i] ^= 0xFF
    corrupt_db.write_bytes(bytes(raw_db))
    sq_findings = check_artifact_integrity(corrupt_db)
    assert [f.code for f in sq_findings] == ["SQLITE_CORRUPT"]
    assert sq_findings[0].blocking is True

    non_sqlite_db = tmp_path / "custom.db"
    non_sqlite_db.write_text('{"not": "sqlite"}\n', encoding="utf-8")
    assert check_artifact_integrity(non_sqlite_db) == []

    # 4. PPTX speaker notes: grouped shapes, table notes, boilerplate scan,
    # and protected notes under 16 KiB truncation.
    deck = tmp_path / "board_deck.pptx"
    filler = "Detailed quarterly financial commentary line. " * 60  # ~2,700 chars/slide
    slides_spec = [
        (
            f"Slide {i}",
            [filler],
            (
                f"Grouped note slide {i}"
                if i == 1
                else (
                    "Table note Lorem ipsum"
                    if i == 2
                    else ("Stale CTO James Park note on slide 8" if i == 8 else "")
                )
            ),
        )
        for i in range(1, 9)
    ]
    _make_pptx(deck, slides_spec, grouped_note_slide=1, table_note_slide=2)
    insp = inspect_pptx(deck)
    assert "Grouped note slide 1" in insp.slides[0].notes
    assert "Table note Lorem ipsum" in insp.slides[1].notes
    assert any(f.code == "PPTX_BOILERPLATE" for f in insp.findings)

    rich_res = read_rich_document("c-pptx", deck, range_spec="1-8", display_path="board_deck.pptx")
    assert rich_res is not None
    assert rich_res.is_error is False
    assert "[notes:" in rich_res.text
    assert "Stale CTO James Park note on slide 8" in rich_res.text
    assert len(rich_res.text) <= RICH_DOC_TEXT_LIMIT_CHARS + 200


# ---------------------------------------------------------------------------
# Slice 1E: eval top-level await, clean tracebacks, hint, note, & scratchpad grep/glob
# ---------------------------------------------------------------------------


def test_1e_eval_worker_top_level_await_and_tracebacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Top-level await (statements + trailing expression + persistent loop).
    ns: dict[str, Any] = {}
    assert eval_worker._execute(ns, "import asyncio\nawait asyncio.sleep(0)\nx = 40") is None
    assert ns["x"] == 40
    assert (
        eval_worker._execute(
            ns,
            "async def add2(v):\n    await asyncio.sleep(0)\n    return v + 2\nawait add2(x)",
        )
        == "42"
    )
    # Un-awaited coroutine expression is NOT auto-executed.
    coro_repr = eval_worker._execute(ns, "unawaited_coro = add2(1)\nunawaited_coro")
    assert coro_repr is not None and "coroutine object" in coro_repr
    ns["unawaited_coro"].close()

    # 2. Stripped internal eval_worker.py frames + mocked /usr/bin/python3 hint.
    try:
        eval_worker._execute(ns, "1 / 0")
    except ZeroDivisionError as exc:
        err_text = eval_worker._format_error(exc)
        assert "eval_worker.py" not in err_text
        assert "<eval>" in err_text
        assert "ZeroDivisionError" in err_text

    monkeypatch.setattr(eval_worker, "_SYSTEM_PY_MOD_CACHE", {})
    monkeypatch.setattr(eval_worker, "_system_python_has_module", lambda pkg: pkg == "gi")
    mod_err = ModuleNotFoundError("No module named 'gi'", name="gi")
    hinted = eval_worker._format_error(mod_err)
    assert "available in /usr/bin/python3" in hinted


@pytest.mark.asyncio
async def test_1e_eval_ergonomics_and_scratchpad_grep_glob(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 3. eval tool schema advertises top-level await & show_image upfront, and
    # first eval cell output has NO prepended `[eval env:` banner (preserving
    # exact stdout / `result:` formatting for browser steps and other callers),
    # plus real worker subprocess top-level await verification.
    eval_desc = eval_tool.build_eval_tool().description
    assert "top-level await" in eval_desc.lower()
    assert "show_image" in eval_desc
    session_dir = tmp_path / "sess_1e"
    session_dir.mkdir()
    ctx = ToolContext(cwd=str(tmp_path), session_id="eval-1e-note", session_dir=str(session_dir))
    try:
        r1 = await eval_tool.execute_eval(
            "e1",
            {"code": "import asyncio\nawait asyncio.sleep(0)\n1 + 1"},
            None,
            None,
            ctx,
        )
        assert not r1.is_error
        assert "[eval env:" not in r1.text
        assert r1.text.startswith("result: 2")
        r2 = await eval_tool.execute_eval("e2", {"code": "2 + 2"}, None, None, ctx)
        assert not r2.is_error
        assert "[eval env:" not in r2.text
        assert r2.text.startswith("result: 4")
    finally:
        await eval_tool.close_session_kernel("eval-1e-note")

    # 4. Confinement-safe scratchpad:// support in grep & glob.
    ws = tmp_path / "ws_search"
    ws.mkdir()
    pad = session_dir / "scratchpad"
    (pad / "sub").mkdir(parents=True)
    (pad / "notes.md").write_text("needle-alpha\n", encoding="utf-8")
    (pad / "sub" / "data.csv").write_text("a,b\nneedle-beta,2\n", encoding="utf-8")
    outside = tmp_path / "outside_secret.md"
    outside.write_text("needle-escape\n", encoding="utf-8")
    (pad / "escape_link.md").symlink_to(outside)

    sctx = ToolContext(
        cwd=str(ws),
        session_id="search-1e",
        session_dir=str(session_dir),
        scratchpad_dir=str(pad),
    )
    approval_calls: list[str] = []

    async def _forbid_approval(_ctx: Any, tier: str, desc: str) -> bool:
        approval_calls.append(f"{tier}:{desc}")
        return False

    monkeypatch.setattr(builtin, "_check_approval", _forbid_approval)

    g1 = await builtin.execute_grep(
        "g1", {"pattern": "needle-alpha", "path": "scratchpad://notes.md"}, None, None, sctx
    )
    assert g1.is_error is False and "needle-alpha" in g1.text
    g2 = await builtin.execute_grep(
        "g2", {"pattern": "needle-beta", "path": "scratchpad://"}, None, None, sctx
    )
    assert g2.is_error is False and "needle-beta" in g2.text
    assert approval_calls == []

    # .. escape and symlink escape strictly refused/excluded!
    g_esc = await builtin.execute_grep(
        "g3",
        {"pattern": "needle", "path": "scratchpad://../outside_secret.md"},
        None,
        None,
        sctx,
    )
    assert g_esc.is_error is True
    g_sym = await builtin.execute_grep(
        "g4", {"pattern": "needle", "path": "scratchpad://escape_link.md"}, None, None, sctx
    )
    assert g_sym.is_error is True

    gl1 = await builtin.execute_glob("gl1", {"pattern": "scratchpad://*.md"}, None, None, sctx)
    assert gl1.is_error is False and "notes.md" in gl1.text
    assert "escape_link.md" not in gl1.text
    gl2 = await builtin.execute_glob(
        "gl2", {"pattern": "*.csv", "path": "scratchpad://sub/"}, None, None, sctx
    )
    assert gl2.is_error is False and "data.csv" in gl2.text
    gl_esc = await builtin.execute_glob(
        "gl3", {"pattern": "scratchpad://../*.md"}, None, None, sctx
    )
    assert gl_esc.is_error is True
    gl_bslash = await builtin.execute_glob(
        "gl4", {"pattern": r"scratchpad://sub\..\outside_secret.md"}, None, None, sctx
    )
    assert gl_bslash.is_error is True
    gl_qmark = await builtin.execute_glob(
        "gl5", {"pattern": "scratchpad://note?.md"}, None, None, sctx
    )
    assert gl_qmark.is_error is True
    gl_qmark_rel = await builtin.execute_glob(
        "gl6", {"pattern": "note?.md", "path": "scratchpad://"}, None, None, sctx
    )
    assert gl_qmark_rel.is_error is False and "notes.md" in gl_qmark_rel.text


# ---------------------------------------------------------------------------
# Slice 1F: OpenRouter Sonnet 5.5 tariff, economic flush, eval images, & tail-pruning
# ---------------------------------------------------------------------------


def test_1f_openrouter_tariff_economic_flush_eval_images_and_invalid_arg_pruning() -> None:
    # 1. OpenRouter override = 0.10 while first-party Anthropic stays 0.20!
    assert anthropic_models["claude-sonnet-5-5"].cache_reads_price == 0.20
    for or_id in ("anthropic/claude-sonnet-5.5", "anthropic/claude-sonnet-5-5"):
        fb = configure._registry_fallback("openrouter", or_id)
        assert fb.cache_reads_price == 0.10
        assert fb.cache_writes_price == 2.5
        assert fb.cache_reads_price is not None and fb.cache_writes_price is not None
        assert fb.cache_reads_price / fb.cache_writes_price == pytest.approx(0.04)

    # 2. Economic stale-frame flush triggers at 55 frames (Sonnet 5.5) and 60 frames (GPT-6.2 Sol).
    def _cap(i: int) -> Message:
        from local_operator.harness.types import CapturedFrame

        return Message(
            role="tool",
            tool_call_id=f"c-{i}",
            tool_name="desktop_actions",
            content=[
                TextContent(text=f"obs {i}"),
                ImageContent(
                    data="AAAA",
                    mime_type="image/png",
                    captured_frame=CapturedFrame(
                        stream_id="desktop", producer_scope="desktop", revision_id=f"r-{i}"
                    ),
                ),
            ],
        )

    frames_55 = [_cap(i) for i in range(57)]  # 55 stale + 2 kept -> 66k freed
    assert (
        stale_flush_reason(
            frames_55,
            context_window=1_000_000,
            max_frames=180,
            max_request_images=200,
            cache_read_to_write_ratio=0.04,
            measured_conversation_tokens=91_000,  # 25k surviving -> 9.47 turns <= 10.0
        )
        == "stale_frames_economic"
    )
    frames_60 = [_cap(i) for i in range(62)]  # 60 stale * 750 = 45k freed
    sol_model = types.SimpleNamespace(provider="openrouter", model_id="openai/gpt-6.2-sol")
    assert (
        stale_flush_reason(
            frames_60,
            context_window=1_050_000,
            max_frames=180,
            max_request_images=200,
            model=sol_model,
            cache_read_to_write_ratio=0.04,
            measured_conversation_tokens=62_000,  # 17k surviving -> 9.44 turns <= 10.0
        )
        == "stale_frames_economic"
    )

    # 3. _excess_tool_read_image_positions covers ("read", "eval").
    eval_imgs = [
        Message(
            role="tool",
            tool_call_id=f"ev-{i}",
            tool_name="eval",
            content=[
                TextContent(text=f"plot {i}"),
                ImageContent(data="BBBB", mime_type="image/png"),
            ],
        )
        for i in range(STALE_TOOL_READ_IMAGES_TRIGGER)
    ]
    st_eval = stale_set(eval_imgs, frames=False)
    assert len(st_eval.frames) == STALE_TOOL_READ_IMAGES_TRIGGER - STALE_TOOL_READ_IMAGES_KEEP

    # 4. Cache-safe tail-pruning of immediately-retried invalid_arguments errors.
    big_err_text = "invalid arguments: schema mismatch " + ("detail " * 80)
    a1 = Message.assistant(
        "", tool_calls=[ToolCall(id="tc1", name="desktop_actions", arguments={})]
    )
    e1 = Message(
        role="tool",
        tool_call_id="tc1",
        tool_name="desktop_actions",
        is_error=True,
        content=[TextContent(text=big_err_text)],
        provider_payload={"details": {FAULT_KEY: FAULT_INVALID_ARGUMENTS}},
    )
    a2 = Message.assistant(
        "", tool_calls=[ToolCall(id="tc2", name="desktop_actions", arguments={})]
    )
    ok2 = Message(
        role="tool",
        tool_call_id="tc2",
        tool_name="desktop_actions",
        is_error=False,
        content=[TextContent(text="ok")],
    )
    # Same-batch sibling success NEVER prunes an unseen invalid_arguments error
    # (the model has not observed the error yet, even on flush=True).
    a_batch = Message.assistant(
        "",
        tool_calls=[
            ToolCall(id="tc1", name="desktop_actions", arguments={}),
            ToolCall(id="tc2", name="desktop_actions", arguments={}),
        ],
    )
    msgs_unsent = [Message.user("go"), a_batch, e1.model_copy(deep=True), ok2]
    pruned_u, changed_u = prune_tool_outputs(
        msgs_unsent, now_ms=1000, last_activity_ms=1000, flush=True
    )
    assert changed_u is False
    assert pruned_u[2].text == big_err_text

    # Privacy/secret recovery refusals (memory_write_recovery_v1=True) are
    # NEVER pruned even when retried on the next turn with flush=True.
    e_mem = Message(
        role="tool",
        tool_call_id="tc1",
        tool_name="memory",
        is_error=True,
        content=[TextContent(text=big_err_text)],
        provider_payload={
            "details": {FAULT_KEY: FAULT_INVALID_ARGUMENTS},
            "memory_write_recovery_v1": True,
        },
    )
    ok_mem = Message(
        role="tool",
        tool_call_id="tc2",
        tool_name="memory",
        is_error=False,
        content=[TextContent(text="ok")],
    )
    msgs_mem = [Message.user("go"), a1, e_mem, a2, ok_mem]
    pruned_mem, changed_mem = prune_tool_outputs(
        msgs_mem, now_ms=1000, last_activity_ms=1000, flush=True
    )
    assert changed_mem is False
    assert pruned_mem[2].text == big_err_text

    # Parallel-batch memory recovery: MEMORY_RECOVERY_KEY sits on the LAST tool
    # message of the batch; earlier refusals in that batch must stay unpruned.
    e_mem_first = Message(
        role="tool",
        tool_call_id="tc1",
        tool_name="memory",
        is_error=True,
        content=[TextContent(text=big_err_text)],
        provider_payload={"details": {FAULT_KEY: FAULT_INVALID_ARGUMENTS}},
    )
    ok_mem_tail = Message(
        role="tool",
        tool_call_id="tc1b",
        tool_name="memory",
        is_error=False,
        content=[TextContent(text="ok")],
        provider_payload={"memory_write_recovery_v1": True},
    )
    msgs_mem_par = [Message.user("go"), a_batch, e_mem_first, ok_mem_tail, a2, ok_mem]
    pruned_mp, changed_mp = prune_tool_outputs(
        msgs_mem_par, now_ms=1000, last_activity_ms=1000, flush=True
    )
    assert changed_mp is False
    assert pruned_mp[2].text == big_err_text

    # Next-turn retry (i < sent_end, already sent on wire) -> cache-safe: NOT pruned
    # while cache is warm (flush=False), pruned cleanly when flush=True!
    msgs_sent = [Message.user("go"), a1, e1.model_copy(deep=True), a2, ok2]
    pruned_s, changed_s = prune_tool_outputs(msgs_sent, now_ms=1000, last_activity_ms=1000)
    assert changed_s is False
    assert pruned_s[2].text == big_err_text
    pruned_sf, changed_sf = prune_tool_outputs(
        msgs_sent, now_ms=1000, last_activity_ms=1000, flush=True
    )
    assert changed_sf is True
    assert pruned_sf[2].text == INVALID_ARGUMENTS_NOTICE
    assert pruned_sf[2].tool_call_id == "tc1"

    # Unresolved invalid_arguments error (next tool call also errored) -> NEVER pruned!
    e2 = Message(
        role="tool",
        tool_call_id="tc2",
        tool_name="desktop_actions",
        is_error=True,
        content=[TextContent(text="still broken")],
    )
    msgs_unresolved = [Message.user("go"), a1, e1.model_copy(deep=True), a2, e2]
    _, changed_unres = prune_tool_outputs(
        msgs_unresolved, now_ms=1000, last_activity_ms=1000, flush=True
    )
    assert changed_unres is False


# ---------------------------------------------------------------------------
# Slice 1G: Headless prompt trim, no_workspace SHA-256, GUIDE & kickoff schema
# ---------------------------------------------------------------------------


def test_1g_headless_prompt_trim_sha256_and_kickoff_schema(tmp_path: Path) -> None:
    # 1. no_workspace SHA-256 strictly preserved byte-for-byte!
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
    assert (
        hashlib.sha256(no_ws.encode("utf-8")).hexdigest()
        == "5ac03b3344587dbb713d4d38d4f3ce0d2c14cd3f6da7391bb606d7c86c9dd523"
    )

    # 2. Headless (no ask, no catalog) trims ~2,200+ chars vs interactive host.
    async def _noop(*_a: Any, **_kw: Any) -> Any:
        return None

    ws_tools = [
        AgentTool(name=n, description=n, parameters={}, execute=_noop)
        for n in ("bash", "read", "write", "edit", "glob", "grep", "eval")
    ]
    interactive_head = build_system_blocks(
        [*ws_tools, AgentTool(name="ask", description="ask", parameters={}, execute=_noop)],
        skills_block="",
        env_details="env",
        date_str="2026-12-22",
        include_resources_catalog=True,
    )[0]
    headless_head = build_system_blocks(
        ws_tools,
        skills_block="",
        env_details="env",
        date_str="2026-12-22",
        include_resources_catalog=False,
    )[0]
    assert len(interactive_head) - len(headless_head) >= 2_000
    for omitted in (
        "[session incident]",
        "(bang-mode)",
        "Deliverables surface themselves.",
        "## Session state updates",
        "preview_tool_call",
    ):
        assert omitted not in headless_head

    # 3. guide://app-files includes sample-first & zoomed-crops bullet.
    guide_path = (
        Path(__file__).resolve().parents[2] / "local_operator" / "guides" / "app-files" / "GUIDE.md"
    )
    guide_text = guide_path.read_text(encoding="utf-8")
    assert "tiny native-app sample" in guide_text
    assert "zoomed boundary/overlay crops" in guide_text

    # 4. guest_worker.build_kickoff_prompt includes exact desktop_actions schema.
    kickoff = build_kickoff_prompt(
        GuestWorkerConfig(
            instruction="Finish the task.",
            provider="openrouter",
            model="openai/gpt-6.2-sol",
            output_dir=str(tmp_path / "out"),
            config_dir=str(tmp_path / "cfg"),
        )
    )
    assert (
        "actions=[{type,x,y,end_x,end_y,button,clicks,delta_x,delta_y,text,key,keys,seconds}]"
        in kickoff
    )
    assert (
        "valid types only: click (not left_click), double_click, right_click, move,"
        " drag(x,y,end_x,end_y), scroll"
    ) in kickoff.lower()
