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

import asyncio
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
            content=[TextContent(text='exit code: 0\n{"ok": true}\n')],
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
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg))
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

    async def bash_exec_ok(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="bash", content=[TextContent(text="ok")]
        )

    sess = Session(
        model=MODEL,
        stream_fn=_ScopedStream(lambda _r: _text_turn("done")),
        tools=[
            AgentTool(
                name="bash",
                description="bash",
                parameters={"type": "object", "properties": {}},
                execute=bash_exec_ok,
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
    delta = ledger.snapshot_workspace_delta(ws, turn_start_ns=turn_start_ns, baseline_complete=True)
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
        "sink = {}\n"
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


# ---------------------------------------------------------------------------
# 7. Round-1 review remediations: git, registry, eval sink, approval timing
# ---------------------------------------------------------------------------


def _init_git_repo(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main"], cwd=path, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=path,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test"], cwd=path, check=True, capture_output=True
    )


def _commit_all(path: Path, message: str) -> None:
    subprocess.run(["git", "add", "-A"], cwd=path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", message], cwd=path, check=True, capture_output=True)


def _register_fake_live_peer(
    monkeypatch: pytest.MonkeyPatch,
    cfg: Path,
    peer_sid: str,
    peer_cwd: Path,
) -> dict[str, int]:
    peer_dir = cfg / "sessions" / peer_sid
    peer_dir.mkdir(parents=True, exist_ok=True)
    assert creation_mod.write_session_cwd(peer_dir, str(peer_cwd), source="test") is True
    (peer_dir / ".session.pid").write_text(str(os.getpid()), encoding="utf-8")
    live_map = {peer_sid: 424242}

    def fake_live_pid(_cfg: Path, sid: str) -> int | None:
        return live_map.get(sid)

    monkeypatch.setattr("local_operator.resume.live_runtime_pid", fake_live_pid)
    return live_map


@pytest.mark.asyncio
async def test_git_sibling_peer_and_preexisting_dirty_not_discovered_or_nudged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAJOR 1 Repro 1: mono git repo, our cwd=mono/pkg_a, live peer cwd=mono/pkg_b.

    Peer dirtied pkg_b/peer.png 1h ago. Neither git dirty metadata nor sibling
    cwd interference may put peer.png (or our own 1h-old dirty file) into
    discovered_files / mutated_files or trigger a Step 2.30 visual nudge.
    """
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    cfg = tmp_path / "cfg"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg))

    mono = tmp_path / "mono"
    pkg_a = mono / "pkg_a"
    pkg_b = mono / "pkg_b"
    pkg_a.mkdir(parents=True)
    pkg_b.mkdir(parents=True)
    _init_git_repo(mono)
    (pkg_a / "seed.txt").write_text("seed\n", encoding="utf-8")
    (pkg_b / "seed_b.txt").write_text("seed-b\n", encoding="utf-8")
    _commit_all(mono, "init")

    old_ns = time.time_ns() - 3600 * 10**9
    peer_png = pkg_b / "peer.png"
    peer_png.write_bytes(_PNG_BYTES)
    os.utime(peer_png, ns=(old_ns, old_ns))
    own_old_png = pkg_a / "own_old_dirty.png"
    own_old_png.write_bytes(_PNG_BYTES)
    os.utime(own_old_png, ns=(old_ns, old_ns))

    live_map = _register_fake_live_peer(monkeypatch, cfg, "peer-sid", pkg_b)

    async def bash_exec(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="bash",
            content=[TextContent(text="exit code: 0\nok")],
            details={"exit_code": 0},
        )

    step = 0
    seen_requests: list[str] = []

    def reply(req: ChatRequest) -> list[Any]:
        nonlocal step
        step += 1
        seen_requests.append("\n".join(m.text for m in req.messages))
        if step == 1:
            return _tool_turn("bash", {"command": "python3 check.py"}, call_id="g1")
        return _text_turn("Checked.")

    sess = Session(
        model=MODEL,
        stream_fn=_ScopedStream(reply),
        tools=[
            AgentTool(
                name="bash",
                label="Bash",
                description="bash",
                parameters={"type": "object", "properties": {"command": {"type": "string"}}},
                approval_tier="exec",
                execute=bash_exec,
            )
        ],
        transcript=Transcript(cfg / "sessions" / "self-sid"),
        session_id="self-sid",
        cwd=str(pkg_a),
        yolo=True,
        system_blocks_provider=lambda: ["stable"],
    )
    sess.set_completion_verification("auto", strategy="deterministic")
    try:
        # Live sibling peer inside the same git work tree -> fail closed.
        assert sess._allow_passive_workspace_discovery_sync() is False

        # Even without registry overlap, mtime/baseline scan must ignore 1h-old
        # dirty files (both outside cwd and inside cwd) while keeping git metadata.
        live_map.clear()
        ledger_probe = ExecutionArtifactLedger(cwd=pkg_a, turn_start_ns=time.time_ns())
        delta_probe = ledger_probe.snapshot_workspace_delta(
            pkg_a,
            turn_start_ns=time.time_ns(),
            allow_passive_discovery=True,
        )
        assert delta_probe.git is not None
        assert any(p.endswith("peer.png") for p in delta_probe.git.dirty_files)
        assert any(p.endswith("own_old_dirty.png") for p in delta_probe.git.dirty_files)
        assert delta_probe.discovered_files == ()

        # Full turn: no peer/old dirty deliverable in ledger or visual prompts.
        await sess.prompt("Run checks")
        ledger = sess._turn_artifact_ledger
        assert ledger is not None
        for p in (peer_png, own_old_png):
            assert str(p) not in ledger.mutated_files
            assert str(p) not in ledger.explicit_mutated_files
        assert all("peer.png" not in p for p in ledger.mutated_files)
        assert all("own_old_dirty.png" not in p for p in ledger.mutated_files)
        assert sess.completion_verification_telemetry["visual_gate_triggered_count"] == 0
        sess._turn_visual_gate_attempted = False
        assert await sess._visual_inspection_continuation() == []
        assert "peer.png" not in "\n".join(seen_requests)
    finally:
        await sess.dispose()


@pytest.mark.asyncio
async def test_preexisting_dirty_broken_docx_step225_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAJOR 1 Repro 2: untouched dirty broken .docx from 1h ago never triggers
    Step 2.25 repair instructions, even when injected as a non-direct candidate."""
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    cfg = tmp_path / "cfg"
    (cfg / "sessions").mkdir(parents=True)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg))

    ws = tmp_path / "repo"
    ws.mkdir()
    _init_git_repo(ws)
    (ws / "seed.txt").write_text("seed\n", encoding="utf-8")
    _commit_all(ws, "init")

    broken = ws / "preexisting_broken.docx"
    broken.write_bytes(b"definitely not a zip docx")
    old_ns = time.time_ns() - 3600 * 10**9
    os.utime(broken, ns=(old_ns, old_ns))

    async def bash_exec(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="bash",
            content=[TextContent(text="exit code: 0\nok")],
            details={"exit_code": 0},
        )

    step = 0
    seen_requests: list[str] = []

    def reply(req: ChatRequest) -> list[Any]:
        nonlocal step
        step += 1
        seen_requests.append("\n".join(m.text for m in req.messages))
        if step == 1:
            return _tool_turn("bash", {"command": "python3 check.py"}, call_id="d1")
        return _text_turn("Checked without changes.")

    sess = Session(
        model=MODEL,
        stream_fn=_ScopedStream(reply),
        tools=[
            AgentTool(
                name="bash",
                label="Bash",
                description="bash",
                parameters={"type": "object", "properties": {"command": {"type": "string"}}},
                approval_tier="exec",
                execute=bash_exec,
            )
        ],
        transcript=Transcript(cfg / "sessions" / "self-sid"),
        session_id="self-sid",
        cwd=str(ws),
        yolo=True,
        system_blocks_provider=lambda: ["stable"],
    )
    sess.set_completion_verification("auto", strategy="deterministic")
    try:
        # Exclusive cwd -> passive discovery IS allowed; pre-existing mtime
        # excludes broken.docx anyway (and git dirty metadata never enters it).
        assert sess._allow_passive_workspace_discovery_sync() is True
        await sess.prompt("Check the repository")
        ledger = sess._turn_artifact_ledger
        assert ledger is not None
        assert sess.completion_verification_telemetry["integrity_gate_triggered_count"] == 0
        assert all("preexisting_broken.docx" not in p for p in ledger.mutated_files)
        assert all("preexisting_broken.docx" not in p for p in ledger.explicit_mutated_files)

        # Defense in depth: force the path into explicit_mutated_files WITHOUT a
        # direct_write_seq entry; the Step 2.25 candidate loop must still skip it
        # via baseline (mtime_ns, size) equality.
        baseline_stats, _ = capture_workspace_baseline(ws)
        sess._turn_baseline_stats = dict(baseline_stats)
        norm_broken = al_mod._normalize_path_str(str(broken), ws)
        ledger._explicit_mutated_files[norm_broken] = None
        sess._turn_integrity_gate_attempted = False
        sess._turn_integrity_gate_checked_watermark = None
        sess._turn_delta_scan_cache = None
        assert await sess._artifact_integrity_continuation() == []
        assert "preexisting_broken.docx" not in "\n".join(seen_requests)
    finally:
        await sess.dispose()


@pytest.mark.asyncio
async def test_fresh_broken_json_written_by_bash_is_discovered_and_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Positive control: real bash writing broken out.json in exclusive cwd IS
    passively discovered and checked by Step 2.25."""
    from local_operator.tools.builtin import build_bash_tool

    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    cfg = tmp_path / "cfg"
    (cfg / "sessions").mkdir(parents=True)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg))
    ws = tmp_path / "exclusive_ws"
    ws.mkdir()

    step = 0
    seen_requests: list[str] = []

    def reply(req: ChatRequest) -> list[Any]:
        nonlocal step
        step += 1
        seen_requests.append("\n".join(m.text for m in req.messages))
        if step == 1:
            return _tool_turn(
                "bash",
                {"command": "python3 -c \"open('out.json','w').write('{broken')\""},
                call_id="j1",
            )
        return _text_turn("Fixed out.json.")

    sess = Session(
        model=MODEL,
        stream_fn=_ScopedStream(reply),
        tools=[build_bash_tool()],
        transcript=Transcript(cfg / "sessions" / "self-sid"),
        session_id="self-sid",
        cwd=str(ws),
        yolo=True,
        system_blocks_provider=lambda: ["stable"],
    )
    sess.set_completion_verification("auto", strategy="deterministic")
    try:
        await sess.prompt("Generate out.json")
        ledger = sess._turn_artifact_ledger
        assert ledger is not None
        assert "out.json" in ledger.mutated_files
        assert "out.json" not in ledger.explicit_mutated_files
        tel = sess.completion_verification_telemetry
        assert tel["integrity_gate_triggered_count"] == 1, tel
        assert any("JSON_SYNTAX_ERROR" in d for d in tel["integrity_gate_defects"])
        joined = "\n".join(seen_requests)
        assert "out.json" in joined and "Invalid JSON" in joined
    finally:
        await sess.dispose()


@pytest.mark.asyncio
async def test_train_agent_non_sessions_transcript_consults_sessions_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAJOR 2: train=True transcript at <cfg>/agents/<id> must still consult
    <cfg>/sessions for live peers instead of returning True unconditionally."""
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    cfg = tmp_path / "cfg"
    agent_tdir = cfg / "agents" / "qa-train-agent"
    agent_tdir.mkdir(parents=True)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg))

    ws = tmp_path / "shared_train_ws"
    ws.mkdir()

    async def bash_exec(
        tool_call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any
    ) -> ToolResult:
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="bash", content=[TextContent(text="ok")]
        )

    sess = Session(
        model=MODEL,
        stream_fn=_ScopedStream(lambda _r: _text_turn("done")),
        tools=[
            AgentTool(
                name="bash",
                label="Bash",
                description="bash",
                parameters={"type": "object", "properties": {"command": {"type": "string"}}},
                execute=bash_exec,
            )
        ],
        transcript=Transcript(agent_tdir),
        session_id="qa-train-agent",
        cwd=str(ws),
        yolo=True,
        system_blocks_provider=lambda: ["stable"],
    )
    sess.set_completion_verification("auto", strategy="deterministic")
    try:
        assert sess._config_dir.resolve() == cfg.resolve()
        # 1) sessions_root missing entirely -> FileNotFoundError -> True.
        assert sess._allow_passive_workspace_discovery_sync() is True

        # 2) Live peer in cfg/sessions sharing cwd -> False, foreign PNG not claimed.
        live_map = _register_fake_live_peer(monkeypatch, cfg, "sched-peer", ws)
        assert sess._allow_passive_workspace_discovery_sync() is False

        turn_start_ns = time.time_ns()
        sess._turn_start_ns = turn_start_ns
        sess._turn_baseline_stats, _ = capture_workspace_baseline(ws)
        sess._turn_baseline_complete = True
        ledger = sess._ensure_turn_artifact_ledger()
        ledger.record_tool_execution(
            "bash", {"command": "python3 gen.py"}, "exit code: 0\nok", False
        )
        foreign_png = ws / "foreign_train.png"
        foreign_png.write_bytes(_PNG_BYTES)

        delta = await sess._snapshot_turn_workspace_delta_cached(ledger, secrets=())
        assert delta is not None
        assert delta.discovered_files == ()
        assert all("foreign_train.png" not in p for p in ledger.mutated_files)
        sess._turn_visual_gate_attempted = False
        assert await sess._visual_inspection_continuation() == []

        # 3) Live peer with missing/unreadable cwd.json -> fail closed False.
        peer_other = cfg / "sessions" / "no-cwd-peer"
        peer_other.mkdir()
        (peer_other / ".session.pid").write_text(str(os.getpid()), encoding="utf-8")
        live_map["no-cwd-peer"] = 434343
        creation_mod.write_session_cwd(peer_other, str(tmp_path / "elsewhere"), source="test")
        assert sess._allow_passive_workspace_discovery_sync() is False
        (peer_other / "cwd.json").unlink(missing_ok=True)
        assert sess._allow_passive_workspace_discovery_sync() is False

        # 4) Non-FileNotFoundError OSError on scandir -> False.
        live_map.clear()
        real_scandir = os.scandir

        def failing_scandir(path: Any) -> Any:
            if str(path).endswith("sessions"):
                raise PermissionError("denied")
            return real_scandir(path)

        monkeypatch.setattr(os, "scandir", failing_scandir)
        assert sess._allow_passive_workspace_discovery_sync() is False
    finally:
        await sess.dispose()


@pytest.mark.asyncio
async def test_eval_nonwriting_opens_select_and_dir_fd_write_sink(tmp_path: Path) -> None:
    """MAJOR 3 + MINOR 1: written_files reflects provable on-disk changes only."""
    ws = tmp_path / "ws_eval_rw"
    (ws / "subdir").mkdir(parents=True)
    (ws / "existing.png").write_bytes(_PNG_BYTES)
    (ws / "existing2.png").write_bytes(_PNG_BYTES)
    # Peer file in <cwd> that dir_fd-relative os.open must never claim.
    peer_cwd_out = ws / "out.png"
    peer_cwd_out.write_bytes(b"peer-cwd-bytes")
    old_ns = time.time_ns() - 3600 * 10**9
    os.utime(peer_cwd_out, ns=(old_ns, old_ns))

    import sqlite3

    conn = sqlite3.connect(str(ws / "existing.db"))
    conn.execute("CREATE TABLE t (x INTEGER)")
    conn.execute("INSERT INTO t VALUES (1)")
    conn.commit()
    conn.close()

    ctx = ToolContext(cwd=str(ws), session_id="prov-eval-rw")
    tool = eval_tool.build_eval_tool()

    async def call_eval(code: str, call_id: str) -> ToolResult:
        assert tool.execute is not None
        return await tool.execute(call_id, {"code": code}, None, None, ctx)

    try:
        # Cell 1: r+b read, O_RDWR read, r+ read, pure SELECT sqlite3 -> NO writes.
        code_read = "\n".join(
            [
                "import os, sqlite3",
                "open('existing.png', 'rb+').read()",
                "f = os.open('existing2.png', os.O_RDWR)",
                "os.read(f, 100)",
                "os.close(f)",
                "with open('existing2.png', 'r+b') as fp:",
                "    fp.read()",
                "c = sqlite3.connect('existing.db')",
                "c.execute('SELECT * FROM t').fetchall()",
                "c.close()",
            ]
        )
        res1 = await call_eval(code_read, "rw-read")
        assert res1.is_error is False, res1.text
        assert (res1.details or {}).get("written_files") == []
        ledger_ro = ExecutionArtifactLedger(cwd=ws, turn_start_ns=time.time_ns() - 10**12)
        ledger_ro.record_tool_execution(
            "eval", {"code": code_read}, res1.text, res1.is_error, details=res1.details
        )
        assert ledger_ro.explicit_mutated_files == ()
        assert ledger_ro.mutated_files == ()

        # Cell 2: r+b open that ACTUALLY appends bytes -> IS in written_files.
        code_write = (
            "f = open('existing.png', 'r+b'); f.seek(0, 2); f.write(b'NEWBYTES'); f.close()"
        )
        res2 = await call_eval(code_write, "rw-write")
        assert res2.is_error is False, res2.text
        written2 = (res2.details or {}).get("written_files") or []
        assert any(Path(p).name == "existing.png" for p in written2)
        ledger_w = ExecutionArtifactLedger(cwd=ws, turn_start_ns=time.time_ns() - 10**12)
        ledger_w.record_tool_execution(
            "eval", {"code": code_write}, res2.text, res2.is_error, details=res2.details
        )
        assert any(Path(p).name == "existing.png" for p in ledger_w.explicit_mutated_files)
        assert ledger_w.mutated_file_seqs.get("existing.png") == 1

        # Cell 2b: real sqlite write (INSERT + commit) -> DB mtime/size changes -> included.
        code_sql_write = (
            "import sqlite3\n"
            "c = sqlite3.connect('existing.db')\n"
            "c.execute('INSERT INTO t VALUES (2)')\n"
            "c.commit()\n"
            "c.close()\n"
        )
        res_sql = await call_eval(code_sql_write, "rw-sql-write")
        assert res_sql.is_error is False, res_sql.text
        assert any(
            Path(p).name == "existing.db"
            for p in ((res_sql.details or {}).get("written_files") or [])
        )

        # Cell 3: partial write before exception -> still in written_files.
        code_partial = (
            "f = open('partial.txt', 'w'); f.write('partial-data'); f.flush(); "
            "raise RuntimeError('boom mid-write')"
        )
        res3 = await call_eval(code_partial, "rw-partial")
        assert res3.is_error is True
        assert any(
            Path(p).name == "partial.txt" for p in ((res3.details or {}).get("written_files") or [])
        )

        # Cell 4 (MINOR 1): dir_fd-relative os.open in subdir must write <subdir>/out.png
        # and NEVER claim pre-existing peer <cwd>/out.png.
        code_dirfd = "\n".join(
            [
                "import os",
                "sfd = os.open('subdir', os.O_RDONLY)",
                "fd = os.open('out.png', os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644, dir_fd=sfd)",
                "os.write(fd, b'subdir-content-bytes')",
                "os.close(fd)",
                "os.close(sfd)",
            ]
        )
        res4 = await call_eval(code_dirfd, "rw-dirfd")
        assert res4.is_error is False, res4.text
        written4 = (res4.details or {}).get("written_files") or []
        # Neither <cwd>/out.png path form may appear.
        cwd_out_real = os.path.realpath(str(peer_cwd_out))
        assert all(os.path.realpath(p) != cwd_out_real for p in written4)
        out_entries = [p for p in written4 if Path(p).name == "out.png"]
        assert len(out_entries) == 1
        assert Path(out_entries[0]).parent.name == "subdir"
        assert (ws / "subdir" / "out.png").read_bytes() == b"subdir-content-bytes"
        assert peer_cwd_out.read_bytes() == b"peer-cwd-bytes"

        ledger4 = ExecutionArtifactLedger(cwd=ws, turn_start_ns=time.time_ns() - 10**12)
        ledger4.record_tool_execution(
            "eval", {"code": code_dirfd}, res4.text, res4.is_error, details=res4.details
        )
        assert all(os.path.realpath(p) != cwd_out_real for p in ledger4.explicit_mutated_files)
    finally:
        for key in list(eval_tool._KERNELS.keys()):
            await eval_tool._close_kernel(eval_tool._KERNELS[key])
        eval_tool._KERNELS.clear()


def test_ledger_handcrafted_written_files_cross_checked(tmp_path: Path) -> None:
    """MAJOR 3 defense-in-depth: direct callers passing unchanged written_files
    are skipped against pre_step_stats or baseline, and stat failures skipped."""
    ws = tmp_path / "ws_mock_wf"
    ws.mkdir()
    peer_png = ws / "unchanged_peer.png"
    peer_png.write_bytes(_PNG_BYTES)

    base_stats, _ = capture_workspace_baseline(ws)
    ledger = ExecutionArtifactLedger(
        cwd=ws, turn_start_ns=time.time_ns(), baseline_stats=base_stats
    )
    # 1) Unchanged vs baseline, pre_step_stats=None -> skipped.
    ledger.record_tool_execution(
        "eval",
        {"code": "print('hi')"},
        "ok",
        False,
        details={"written_files": [str(peer_png)]},
        pre_step_stats=None,
    )
    assert str(peer_png) not in ledger.explicit_mutated_files
    assert all("unchanged_peer.png" not in p for p in ledger.mutated_files)

    # 2) Unchanged vs pre_step_stats (baseline absent on a fresh ledger) -> skipped.
    ledger2 = ExecutionArtifactLedger(cwd=ws, turn_start_ns=time.time_ns())
    pre_stats = al_mod.capture_pre_step_path_stats(["unchanged_peer.png"], ws)
    ledger2.record_tool_execution(
        "eval",
        {"code": "print('hi')"},
        "ok",
        False,
        details={"written_files": [str(peer_png)]},
        pre_step_stats=pre_stats,
    )
    assert ledger2.explicit_mutated_files == ()
    assert ledger2.mutated_files == ()

    # 3) Nonexistent path -> stat fails -> never claimed.
    ledger2.record_tool_execution(
        "eval",
        {"code": "print('hi')"},
        "ok",
        False,
        details={"written_files": [str(ws / "ghost.png")]},
    )
    assert ledger2.explicit_mutated_files == ()

    # 4) Syntactic write target unchanged vs pre_step_stats (short-circuit echo) skipped.
    dst = ws / "dst.png"
    dst.write_bytes(b"dst-bytes")
    pre_dst = al_mod.capture_pre_step_path_stats(["dst.png"], ws)
    ledger2.record_tool_execution(
        "bash",
        {"command": "cp src.png dst.png"},
        "exit code: 0\n",
        False,
        pre_step_stats=pre_dst,
    )
    assert all("dst.png" not in p for p in ledger2.explicit_mutated_files)


@pytest.mark.asyncio
async def test_peer_write_during_approval_not_claimed_by_readonly_bash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAJOR 4 repro: peer writes model_input.png inside request_approval BEFORE
    our read-only python sha256 command runs; our command must not claim it."""
    from local_operator.tools.builtin import build_bash_tool

    ws = tmp_path / "approval_ws"
    ws.mkdir()
    model_png = ws / "model_input.png"
    model_png.write_bytes(b"original-model-input-bytes")
    # cwd == Path.home() makes passive discovery ineligible without any mocks,
    # isolating attribution strictly to tool-level provenance.
    monkeypatch.setenv("HOME", str(ws))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: ws))
    cfg = tmp_path / "cfg_approval"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg))

    approval_calls: list[str] = []

    async def approve(tool_name: str, summary: str, *_a: Any, **_kw: Any) -> bool:
        approval_calls.append(tool_name)
        # Peer write happens while our approval prompt is pending (before pre-stat).
        model_png.write_bytes(b"peer-new-model-input-bytes-longer")
        new_ns = time.time_ns()
        os.utime(model_png, ns=(new_ns, new_ns))
        return True

    step = 0

    def reply(_r: ChatRequest) -> list[Any]:
        nonlocal step
        step += 1
        if step == 1:
            return _tool_turn(
                "bash",
                {
                    "command": (
                        'python3 -c "import hashlib; '
                        "print(hashlib.sha256(open('model_input.png','rb').read()).hexdigest())\""
                    )
                },
                call_id="ha1",
            )
        return _text_turn("Hash computed.")

    sess = Session(
        model=MODEL,
        stream_fn=_ScopedStream(reply),
        tools=[build_bash_tool()],
        transcript=Transcript(tmp_path / "t_approval"),
        cwd=str(ws),
        yolo=False,
        request_approval=approve,
        system_blocks_provider=lambda: ["stable"],
    )
    sess.set_completion_verification("auto", strategy="deterministic")
    try:
        await sess.prompt("Hash model_input.png")
        assert approval_calls, "expected non-yolo approval prompt to run"
        ledger = sess._turn_artifact_ledger
        assert ledger is not None
        assert all("model_input.png" not in p for p in ledger.explicit_mutated_files)
        assert all("model_input.png" not in p for p in ledger.mutated_files)
        assert sess.completion_verification_telemetry["visual_gate_triggered_count"] == 0
    finally:
        await sess.dispose()


@pytest.mark.asyncio
async def test_parallel_bash_wave_non_target_does_not_claim_sibling_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAJOR 4 wave race: slow call A writes b.png AFTER fast call B's pre-stat
    and BEFORE B's ledger recording; B's non-target command must not claim b.png."""
    from local_operator.tools.builtin import build_bash_tool

    ws = tmp_path / "wave_ws"
    ws.mkdir()
    src = ws / "src_a.png"
    src.write_bytes(b"A-written-payload-bytes")
    b_png = ws / "b.png"
    b_png.write_bytes(b"old-b")
    old_ns = time.time_ns() - 3600 * 10**9
    os.utime(b_png, ns=(old_ns, old_ns))

    monkeypatch.setenv("HOME", str(tmp_path / "home_wave"))
    (tmp_path / "home_wave").mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg_wave"))

    sess = Session(
        model=MODEL,
        stream_fn=_ScopedStream(lambda _r: _text_turn("done")),
        tools=[],
        transcript=Transcript(tmp_path / "t_wave"),
        cwd=str(ws),
        yolo=True,
        system_blocks_provider=lambda: ["stable"],
    )
    wave_bash_tool = build_bash_tool()
    sess.refresh_tools([wave_bash_tool])
    sess.set_completion_verification("auto", strategy="deterministic")
    sess._turn_start_ns = time.time_ns()
    sess._turn_baseline_stats, _ = capture_workspace_baseline(ws)
    sess._turn_baseline_complete = True

    tool = build_bash_tool()
    ctx = ToolContext(cwd=str(ws), session_id=sess.session_id)
    cmd_a = "sleep 0.25 && cp src_a.png b.png"
    cmd_b = 'python3 -c "import time; time.sleep(0.45); ' "print(len(open('b.png','rb').read()))\""

    assert tool.execute is not None
    exec_bash = tool.execute

    async def run_call(call_id: str, cmd: str) -> ToolResult:
        await sess._before_tool_execute_provenance(call_id, "bash", {"command": cmd})
        return await exec_bash(call_id, {"command": cmd}, None, None, ctx)

    try:
        task_a = asyncio.create_task(run_call("wave-A", cmd_a))
        task_b = asyncio.create_task(run_call("wave-B", cmd_b))
        # B's pre-stat is taken synchronously inside task creation order: ensure B
        # pre-stat is captured before A finishes its 0.25s sleep.
        res_b = await task_b
        res_a = await task_a
        assert res_a.is_error is False, res_a.text
        assert res_b.is_error is False, res_b.text
        assert b_png.read_bytes() == b"A-written-payload-bytes"

        # Record B FIRST against a ledger with B's pre-stat (captured before A's
        # write) — B's command only read b.png and must NOT claim A's write.
        ledger_b_only = ExecutionArtifactLedger(cwd=ws, turn_start_ns=sess._turn_start_ns)
        pre_b = sess._turn_pre_step_file_stats.get("wave-B")
        assert pre_b is not None
        ledger_b_only.record_tool_execution(
            "bash",
            {"command": cmd_b},
            res_b.text,
            res_b.is_error,
            details=res_b.details or {},
            pre_step_stats=pre_b,
        )
        assert all("b.png" not in p for p in ledger_b_only.explicit_mutated_files)
        assert all("b.png" not in p for p in ledger_b_only.mutated_files)

        # Full session ledger recording: A's syntactic write target b.png IS
        # attributed to A (direct_write_seq set by A's step, never by B's read).
        ledger = sess._ensure_turn_artifact_ledger()
        sess._record_completion_ledger_tool_end(
            "bash",
            {"command": cmd_a},
            result_text=res_a.text,
            is_error=res_a.is_error,
            details=res_a.details or {},
            tool_call_id="wave-A",
        )
        sess._record_completion_ledger_tool_end(
            "bash",
            {"command": cmd_b},
            result_text=res_b.text,
            is_error=res_b.is_error,
            details=res_b.details or {},
            tool_call_id="wave-B",
        )
        assert "b.png" in ledger.explicit_mutated_files
        # A claimed b.png as a syntactic write target (direct_write_seq == A's
        # step 1); B's read never sets direct_write_seq on b.png.
        assert ledger.explicit_write_file_seqs.get("b.png") == 1
    finally:
        await sess.dispose()
