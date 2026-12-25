"""Deliverable provenance isolation regressions.

Reproduces and pins the cross-session deliverable-claim incident: a session
running in a shared directory (``cwd=$HOME`` or a workspace shared with another
live session) must never claim, visually inspect, integrity-check, or stage-copy
files written by ANOTHER session merely because their mtime >= turn_start_ns or
because a read-only command mentioned their path. Passive mtime delta discovery
is confined to exclusive, non-home workspaces with a complete baseline; eval
writes are attributed from syscall-observed ``written_files``; bash/eval path
tokens are attributed only via syntactic write targets of successful mutating
commands or measured pre/post change during that specific command.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import pytest

from local_operator.harness import artifact_ledger as al_mod
from local_operator.harness.artifact_ledger import (
    ExecutionArtifactLedger,
    capture_workspace_baseline,
)
from local_operator.harness.types import (
    AgentTool,
    ChatRequest,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    TextContent,
    ToolContext,
    ToolResult,
    Usage,
)
from local_operator.session import creation as creation_mod
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from local_operator.tools import eval as eval_tool

MODEL = ModelSpec(
    provider="anthropic",
    model_id="claude-sonnet-4-5",
    context_window=200_000,
    max_output_tokens=8192,
    supports_images=True,
)

# Minimal valid 1x1 PNG.
_PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
    b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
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


# ---------------------------------------------------------------------------
# 1. Exact PQC cross-session incident reproduction
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pqc_shared_home_cwd_never_claims_peer_workspace_pngs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "fake_home"
    (fake_home / "workspace").mkdir(parents=True)
    (fake_home / "scratch").mkdir()
    (fake_home / "sub").mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    peer_rel_paths = [
        "workspace/review-pr11-overview.png",
        "workspace/review-pr11-directorate.png",
        "workspace/review-pr11-log.png",
        "scratch/peer-render.png",
    ]

    # Baseline is captured before the peer writes its PNGs.
    complete_out: list[bool] = []
    base_stats, _ = capture_workspace_baseline(fake_home, complete_out=complete_out)
    assert complete_out == [True]

    async def fake_bash(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        # Simulate another session writing screenshots into shared workspace/
        # and scratch/ AFTER our turn started, while PQC's own bash commands
        # only read network state via $(...) substitutions.
        time.sleep(0.005)
        for rel in peer_rel_paths:
            (fake_home / rel).write_bytes(_PNG_BYTES)
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="bash",
            content=[TextContent(text="exit code: 0\n{\"ok\": true}\n")],
            details={"exit_code": 0},
        )

    bash_tool = AgentTool(
        name="bash",
        label="Bash",
        description="bash",
        parameters={"type": "object", "properties": {"command": {"type": "string"}}},
        approval_tier="write",
        execute=fake_bash,
    )

    step = 0
    seen_requests: list[str] = []

    def reply(req: ChatRequest) -> list[Any]:
        nonlocal step
        step += 1
        seen_requests.append("\n".join(m.text for m in req.messages))
        if step == 1:
            return _tool_turn(
                "bash",
                {"command": "TOKEN=$(echo tok) && curl -sS https://example.com/status"},
                call_id="b1",
            )
        if step == 2:
            return _tool_turn(
                "bash",
                {"command": 'cd sub && glab api "projects/$(date +%s)"'},
                call_id="b2",
            )
        return _text_turn("Checked the pipeline status; all green.")

    sess = Session(
        model=MODEL,
        stream_fn=_ScopedStream(reply),
        tools=[bash_tool],
        transcript=Transcript(tmp_path / "t_pqc_home"),
        cwd=str(fake_home),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    sess.set_completion_verification("auto", strategy="deterministic")
    try:
        await sess.prompt("Check pipeline status and report.")

        assert sess._turn_artifact_ledger is not None
        ledger = sess._turn_artifact_ledger
        assert sess._turn_start_ns > 0
        # Confirm the peer files really do have mtime >= turn_start_ns (the
        # correlation that fooled the old ledger).
        for rel in peer_rel_paths:
            assert (fake_home / rel).stat().st_mtime_ns >= sess._turn_start_ns

        # Passive discovery must be refused on cwd == Path.home().
        assert sess._allow_passive_workspace_discovery_sync() is False
        sess._turn_visual_gate_attempted = False
        assert await sess._visual_inspection_continuation() == []

        sess._turn_integrity_gate_attempted = False
        integrity_msgs = await sess._artifact_integrity_continuation()
        assert integrity_msgs == []

        assert sess._has_turn_persisted_deliverable() is False
        for rel in peer_rel_paths:
            assert rel not in ledger.explicit_mutated_files
            assert rel not in ledger.mutated_files
        assert not any("review-pr11-" in p or "peer-render" in p for p in ledger.mutated_files)

        # End-to-end: no model request (main or continuation) ever contained a
        # visual-inspection nudge naming a peer's file.
        joined_reqs = "\n".join(seen_requests)
        assert "review-pr11-" not in joined_reqs
        assert "peer-render" not in joined_reqs
        assert "visually inspect your updated deliverable" not in joined_reqs.lower()

        # Also keep explicit baseline references clean (unused variable guard).
        assert isinstance(base_stats, dict)
    finally:
        await sess.dispose()


@pytest.mark.asyncio
async def test_peer_fresh_files_in_shared_cwd_not_claimed_via_mention_or_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-home shared ``cwd``: peer-created PNG has mtime >= turn_start_ns before
    our ``ls``/``python3 patch.py`` runs; neither mention nor turn_start mtime claims it."""
    shared = tmp_path / "shared"
    (shared / "workspace").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    turn_start_ns = time.time_ns()
    time.sleep(0.02)

    # Peer writes screenshot AFTER turn start but BEFORE our command executes.
    foreign_png = shared / "workspace" / "peer_chart.png"
    foreign_png.write_bytes(_PNG_BYTES)
    model_xlsx = shared / "model.xlsx"
    model_xlsx.write_bytes(b"peer-version-1")

    ledger = ExecutionArtifactLedger(
        cwd=shared,
        turn_start_ns=turn_start_ns,
        baseline_stats={},
    )
    pre_ls = al_mod.capture_pre_step_path_stats(["workspace/peer_chart.png"], shared)
    # Read-only ls after peer write -> source read only.
    ledger.record_tool_execution(
        "bash",
        {"command": "ls -la workspace/peer_chart.png"},
        "ok",
        False,
        pre_step_stats=pre_ls,
    )
    assert ledger.mutated_files == ()
    assert ledger.explicit_mutated_files == ()

    # Peer also pre-modified model.xlsx AFTER turn_start_ns before our command:
    # a mutating command that names model.xlsx as an INPUT (not write target)
    # must NOT claim it when pre_step_stats proves THIS command didn't change it.
    pre_model = al_mod.capture_pre_step_path_stats(["model.xlsx"], shared)
    ledger.record_tool_execution(
        "bash",
        {"command": "python3 inspect_model.py model.xlsx"},
        "exit code: 0\nok",
        False,
        pre_step_stats=pre_model,
    )
    assert "model.xlsx" not in ledger.mutated_files
    assert "model.xlsx" not in ledger.explicit_mutated_files


# ---------------------------------------------------------------------------
# 2. Real ``eval`` tool write-sink integration
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_eval_real_kernel_written_files_drives_ledger_provenance(tmp_path: Path) -> None:
    ws = tmp_path / "ws_eval_prov"
    ws.mkdir()
    (ws / "input_only.txt").write_text("existing input", encoding="utf-8")
    ctx = ToolContext(cwd=str(ws), session_id="prov-eval-real")
    tool = eval_tool.build_eval_tool()

    async def call_eval(code: str, call_id: str) -> ToolResult:
        return await tool.execute(  # type: ignore[operator]
            call_id, {"code": code}, None, None, ctx
        )

    try:
        code1 = "\n".join(
            [
                "import os, shutil, sqlite3",
                "from pathlib import Path",
                "p = 'calc_' + 'out.txt'; open(p, 'w').write('hi')",
                "Path('tmp_a.txt').write_text('x'); os.replace('tmp_a.txt', 'final_a.txt')",
                "from PIL import Image; Image.new('RGB', (4, 4)).save('img_real.png')",
                "shutil.copyfile('img_real.png', 'img_copy.png')",
                (
                    "c=sqlite3.connect('real.db'); c.execute('create table t(x)'); "
                    "c.commit(); c.close()"
                ),
                "open('input_only.txt').read()",
                "if False: open('never_made.txt','w').write('x')",
            ]
        )
        res1 = await call_eval(code1, "ev-write-1")
        assert res1.is_error is False, res1.text
        details1 = res1.details or {}
        assert isinstance(details1.get("written_files"), list)
        written_names = {Path(p).name for p in details1["written_files"]}
        assert {
            "calc_out.txt",
            "final_a.txt",
            "img_real.png",
            "img_copy.png",
            "real.db",
        } <= written_names
        assert not ({"never_made.txt", "input_only.txt", "tmp_a.txt"} & written_names)
        # written_files stays in details, never model-visible text.
        assert "written_files" not in res1.text
        assert "calc_out.txt" not in res1.text

        ledger1 = ExecutionArtifactLedger(cwd=ws, turn_start_ns=time.time_ns() - 10**12)
        ledger1.record_tool_execution(
            "eval", {"code": code1}, res1.text, res1.is_error, details=details1
        )
        explicit1 = set(ledger1.explicit_mutated_files)
        for expected in (
            "calc_out.txt",
            "final_a.txt",
            "img_real.png",
            "img_copy.png",
            "real.db",
        ):
            assert expected in explicit1
        assert "never_made.txt" not in explicit1
        assert "input_only.txt" not in explicit1
        assert "input_only.txt" not in ledger1.mutated_files
        assert "input_only.txt" in ledger1.source_files_read

        # Cell 2 writes nothing; misleading dead code with open(..., 'wb') and a
        # non-existent write target must not invent deliverables.
        code2 = "print('hi')\nif False:\n    open('foreign.png', 'wb').write(b'x')\n"
        res2 = await call_eval(code2, "ev-write-2")
        assert res2.is_error is False
        assert (res2.details or {}).get("written_files") == []
        ledger2 = ExecutionArtifactLedger(cwd=ws, turn_start_ns=time.time_ns() - 10**12)
        ledger2.record_tool_execution(
            "eval", {"code": code2}, res2.text, res2.is_error, details=res2.details
        )
        assert ledger2.explicit_mutated_files == ()
        assert ledger2.mutated_files == ()

        # Cell 3 writes a real file and then raises: written_files is still
        # authoritative even when is_error=True, and ledger records it.
        code3 = (
            "open('before_crash.txt', 'w').write('persisted')\n"
            "raise RuntimeError('boom after write')\n"
        )
        res3 = await call_eval(code3, "ev-write-3")
        assert res3.is_error is True
        assert "before_crash.txt" in {
            Path(p).name for p in (res3.details or {}).get("written_files", [])
        }
        ledger3 = ExecutionArtifactLedger(cwd=ws, turn_start_ns=time.time_ns() - 10**12)
        ledger3.record_tool_execution(
            "eval", {"code": code3}, res3.text, res3.is_error, details=res3.details
        )
        assert "before_crash.txt" in ledger3.explicit_mutated_files
    finally:
        for key in list(eval_tool._KERNELS.keys()):
            await eval_tool._close_kernel(eval_tool._KERNELS[key])
        eval_tool._KERNELS.clear()


# ---------------------------------------------------------------------------
# 3. Shared-cwd exclusivity registry check
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_passive_discovery_blocked_by_live_overlapping_peer_and_allowed_when_exclusive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    cfg = tmp_path / "cfg"
    self_sdir = cfg / "sessions" / "self-sid"
    peer_sdir = cfg / "sessions" / "peer-sid"
    other_sdir = cfg / "sessions" / "other-sid"
    for d in (self_sdir, peer_sdir, other_sdir):
        d.mkdir(parents=True)

    shared_ws = tmp_path / "shared_ws"
    shared_ws.mkdir()
    other_ws = tmp_path / "other_ws"
    other_ws.mkdir()

    # Peer records cwd == our cwd and has a .session.pid marker.
    assert creation_mod.write_session_cwd(peer_sdir, str(shared_ws), source="test") is True
    (peer_sdir / ".session.pid").write_text(str(os.getpid()), encoding="utf-8")
    # Another live session with a non-overlapping cwd must not block us.
    assert creation_mod.write_session_cwd(other_sdir, str(other_ws), source="test") is True
    (other_sdir / ".session.pid").write_text(str(os.getpid()), encoding="utf-8")

    live_sids = {"peer-sid": 424242, "other-sid": 434343}

    def fake_live_pid(_cfg: Path, sid: str) -> int | None:
        return live_sids.get(sid)

    monkeypatch.setattr("local_operator.resume.live_runtime_pid", fake_live_pid)

    sess = Session(
        model=MODEL,
        stream_fn=_ScopedStream(lambda _r: _text_turn("done")),
        tools=[
            AgentTool(
                name="bash",
                description="bash",
                parameters={"type": "object", "properties": {}},
                execute=lambda *_a, **_kw: ToolResult(
                    tool_call_id="x", tool_name="bash", content=[TextContent(text="ok")]
                ),
            )
        ],
        transcript=Transcript(self_sdir),
        session_id="self-sid",
        cwd=str(shared_ws),
        system_blocks_provider=lambda: ["stable"],
    )
    sess.set_completion_verification("auto", strategy="deterministic")
    try:
        assert sess._allow_passive_workspace_discovery_sync() is False

        # With a live overlapping peer, indirect script-created chart.png is NOT
        # passively discovered by _snapshot_turn_workspace_delta_cached.
        turn_start_ns = time.time_ns()
        time.sleep(0.02)
        ledger = sess._ensure_turn_artifact_ledger()
        sess._turn_start_ns = turn_start_ns
        sess._turn_baseline_stats, _ = capture_workspace_baseline(shared_ws)
        sess._turn_baseline_complete = True
        ledger.record_tool_execution(
            "bash", {"command": "python3 gen_chart.py"}, "exit code: 0\nok", False
        )
        (shared_ws / "chart.png").write_bytes(_PNG_BYTES)

        delta = await sess._snapshot_turn_workspace_delta_cached(ledger, secrets=())
        assert delta is not None
        assert delta.discovered_files == ()
        assert "chart.png" not in ledger.mutated_files
        assert "chart.png" not in ledger.explicit_mutated_files

        # Peer dies (no live runtime pid) -> exclusive workspace -> passive
        # discovery of the indirect chart.png succeeds.
        live_sids.clear()
        sess._turn_passive_discovery_allowed = None
        sess._turn_delta_scan_cache = None
        ledger2 = ExecutionArtifactLedger(cwd=shared_ws, turn_start_ns=turn_start_ns)
        sess._turn_artifact_ledger = ledger2
        ledger2.record_tool_execution(
            "bash", {"command": "python3 gen_chart.py"}, "exit code: 0\nok", False
        )
        assert sess._allow_passive_workspace_discovery_sync() is True
        delta2 = await sess._snapshot_turn_workspace_delta_cached(ledger2, secrets=())
        assert delta2 is not None
        assert "chart.png" in delta2.discovered_files
        assert "chart.png" in ledger2.mutated_files
        # Passive discoveries do NOT pollute explicit_mutated_files.
        assert "chart.png" not in ledger2.explicit_mutated_files

        # A live peer with an ancestor cwd overlapping our tree also blocks.
        creation_mod.write_session_cwd(other_sdir, str(tmp_path), source="test")
        live_sids["other-sid"] = 434343
        sess._turn_passive_discovery_allowed = None
        assert sess._allow_passive_workspace_discovery_sync() is False
    finally:
        await sess.dispose()


# ---------------------------------------------------------------------------
# 4. Baseline/delta symmetry, completeness gating, truncation fail-closed
# ---------------------------------------------------------------------------


def test_baseline_delta_symmetry_and_truncation_fail_closed(tmp_path: Path) -> None:
    ws = tmp_path / "proj"
    (ws / "workspace").mkdir(parents=True)
    old_png = ws / "workspace" / "old.png"
    old_png.write_bytes(b"old-bytes")
    (ws / ".hidden_dir").mkdir()
    (ws / ".hidden_dir" / "h.txt").write_text("h", encoding="utf-8")

    turn_start_ns = time.time_ns()
    time.sleep(0.02)

    complete_out: list[bool] = []
    stats, _ = capture_workspace_baseline(ws, complete_out=complete_out)
    assert complete_out == [True]
    assert "workspace/old.png" in stats
    assert ".hidden_dir/h.txt" in stats  # dot-dirs visited by BOTH baseline & delta

    new_png = ws / "workspace" / "new.png"
    new_png.write_bytes(_PNG_BYTES)

    ledger = ExecutionArtifactLedger(cwd=ws, turn_start_ns=turn_start_ns, baseline_stats=stats)
    delta = ledger.snapshot_workspace_delta(
        ws, turn_start_ns=turn_start_ns, baseline_complete=True
    )
    assert "workspace/new.png" in delta.discovered_files
    assert "workspace/old.png" not in delta.discovered_files

    # Incomplete baseline -> fail closed.
    delta_incomplete_base = ledger.snapshot_workspace_delta(
        ws, turn_start_ns=turn_start_ns, baseline_complete=False
    )
    assert delta_incomplete_base.discovered_files == ()

    # Passive discovery disallowed -> fail closed (git snapshot still computed).
    delta_no_passive = ledger.snapshot_workspace_delta(
        ws, turn_start_ns=turn_start_ns, allow_passive_discovery=False
    )
    assert delta_no_passive.discovered_files == ()

    # Delta walk truncation -> fail closed even on files yielded early in BFS.
    delta_trunc = ledger.snapshot_workspace_delta(
        ws,
        turn_start_ns=turn_start_ns,
        max_dentries=2,
        baseline_complete=True,
    )
    assert delta_trunc.truncated is True
    assert delta_trunc.discovered_files == ()

    # Truncated baseline reports complete=False via complete_out and via Session's
    # snapshot helper; Session propagates baseline_complete=False to delta.
    trunc_out: list[bool] = []
    capture_workspace_baseline(ws, max_entries=3, max_wall_ms=500.0, complete_out=trunc_out)
    assert trunc_out == [False]

    orig_capture = al_mod.capture_workspace_baseline

    def tiny_capture(cwd: Any, **kw: Any) -> Any:
        kw["max_entries"] = 3
        kw["max_wall_ms"] = 500.0
        return orig_capture(cwd, **kw)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(al_mod, "capture_workspace_baseline", tiny_capture)
        snap = Session._capture_turn_start_workspace_snapshot_sync(str(ws), None)
    assert len(snap) == 6
    assert snap[5] is False  # _turn_baseline_complete


# ---------------------------------------------------------------------------
# 5. Failed / blocked bash write targets never claimed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "result_text,is_error,details",
    [
        ("exit code: 1\npermission denied", False, None),
        ("exit code: 1\npermission denied", True, None),
        ("denied", False, {"not_run": "guardrail"}),
        ("denied", False, {"__guardrail": "dangerous-delete"}),
        ("denied", True, {"__guardrail": "dangerous-delete"}),
    ],
)
def test_failed_or_blocked_bash_write_target_not_claimed(
    tmp_path: Path, result_text: str, is_error: bool, details: dict[str, Any] | None
) -> None:
    ledger = ExecutionArtifactLedger(cwd=tmp_path, turn_start_ns=time.time_ns())
    # Simulate that out.txt exists on disk with fresh mtime (e.g. partial write
    # before failing, or a peer's file) — must still not be claimed on failure.
    out = tmp_path / "out.txt"
    out.write_text("partial or foreign", encoding="utf-8")
    ledger.record_tool_execution(
        "bash",
        {"command": "echo x > out.txt"},
        result_text,
        is_error,
        details=details,
        pre_step_stats={},
    )
    assert "out.txt" not in ledger.explicit_mutated_files
    assert "out.txt" not in ledger.mutated_files
    assert "out.txt" not in ledger.mutated_file_seqs


# ---------------------------------------------------------------------------
# 6. RO sandbox hook runs before write observer (denied writes never recorded)
# ---------------------------------------------------------------------------


def test_ro_sandbox_denial_precedes_write_observer(tmp_path: Path) -> None:
    """In a read-only eval worker, writes denied by the RO sandbox's audit hook
    raise ``PermissionError`` before ``_cell_write_observer`` is called (PEP 578
    stops invoking later hooks once one raises), while allowed ``RO_SCRATCH_DIR``
    writes are still observed."""
    import inspect

    from local_operator.tools import eval_worker

    main_src = inspect.getsource(eval_worker.main)
    assert main_src.index("_configure_readonly_sandbox()") < main_src.index(
        "_install_write_observer()"
    )

    ro_root = tmp_path / "ro_scratch"
    ro_root.mkdir()
    protected = tmp_path / "protected.txt"
    protected.write_text("orig", encoding="utf-8")

    child_code = (
        "import os\n"
        "from local_operator.tools import eval_worker as ew\n"
        f"os.environ[{eval_worker._READONLY_ROOT_ENV!r}] = {str(ro_root)!r}\n"
        "ew._configure_readonly_sandbox()\n"
        "ew._install_write_observer()\n"
        "sink = set()\n"
        "ew._CELL_WRITE_SINK = sink\n"
        "try:\n"
        f"    open({str(protected)!r}, 'w').write('bad')\n"
        "except PermissionError:\n"
        "    pass\n"
        f"assert {str(protected)!r} not in sink, sink\n"
        f"open({str(ro_root / 'allowed.txt')!r}, 'w').write('ok')\n"
        f"assert {str(ro_root / 'allowed.txt')!r} in sink, sink\n"
        "print('RO_ORDER_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", child_code],
        env={
            "HOME": str(tmp_path),
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONPATH": str(Path(al_mod.__file__).resolve().parents[2]),
        },
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert "RO_ORDER_OK" in proc.stdout
    assert protected.read_text(encoding="utf-8") == "orig"
