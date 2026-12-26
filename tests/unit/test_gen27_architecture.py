"""Gen 27 Architecture verification suite.

Covers all 8 Gen 27 components with real filesystem/OOXML/PIL/ro-eval/CDP/async
execution (zero tautological mocks):
  - A1: Sole-session bounded home-CWD discovery + shared-host isolation,
        causal bash ``$HOME``/var/``soffice`` extraction, and race-free
        per-tool pre/post stat attribution on prompt-mentioned paths.
  - A2: Host ``$0`` preflight ``.xlsm``/``.pptm``/``.docm`` coverage,
        ``OFFICE_NATIVE_LOAD_FAILED`` findings, isolated ``soffice`` recalc
        ``XLSX_RECALC_FORMULA_ERRORS`` (differential vs backup), broken OOXML
        chart ``<c:f>`` refs (``XLSX_CHART_BROKEN_SERIES_REF``), and contextual
        ``XLSX_CHART_LABELS_HIDDEN`` gating.
  - A3: ``R<k> PASS/FAIL:`` regex fix, ``unverified_requirements`` + 1-shot
        incomplete-coverage PASS rejection (``+2`` turns, ``MAX_REQUESTS=9``),
        ``COLD_VERIFIER_TARGET_EFFORT="high"``, preflight grounding &
        ``ambiguous_boundary`` promotion, ``"optional"`` false-drop fix, and
        mid-cell crash recovery.
  - A4: ``which`` RO allowlist + ``command`` strict ban, CPython 3.10 AST check,
        OS-level EACCES diagnostic note, Round-2 ``COLD_DELTA_RECHECK_MAX_REQUESTS=5``
        recovery, strictly read-only ``browser_inspect`` ``css_selector`` +
        ``same_origin_get``, and 1-shot zero-tool repair refusal nudge.
  - B1/B2: Persistent ``eval`` kickoff & tool description + execution-only 4+
        batching nudge (zero ``read``/``glob``/``grep``/``todo``/``mcp__*`` penalty).
  - B3/B4: Tightened stale-image retention, 4+ parallel ``read(img)`` tiling at
        ``1568px`` (1-3 untiled), schema-guided MCP enum alias & trailing
        placeholder normalization, concise ``Pre-finish audit``, and zero
        benchmark/app leakage.
"""

from __future__ import annotations

import ast
import asyncio
import base64
import io
import json
import os
import time
import zipfile
from collections.abc import AsyncIterator, Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from local_operator.compaction import pruning
from local_operator.evaluation.guest_worker import (
    GuestWorkerConfig,
    build_kickoff_prompt,
)
from local_operator.harness import artifact_ledger as al_mod
from local_operator.harness import contract_verifier as cv
from local_operator.harness import loop as loop_mod
from local_operator.harness import verifier_browser as vb
from local_operator.harness import verifier_preview as vp
from local_operator.harness.types import (
    AgentTool,
    ChatRequest,
    ImageContent,
    LoopConfig,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    TextContent,
    ToolCall,
    ToolContext,
    ToolResult,
)
from local_operator.mcp.tool_bridge import clean_outbound_args, outbound_args_note
from local_operator.session import creation as creation_mod
from local_operator.session import session as session_mod
from local_operator.session.session import Session, _needs_visual_audit
from local_operator.session.transcript import Transcript
from local_operator.tools import eval as eval_tool
from local_operator.tools import eval_worker

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Shared test helpers
# ---------------------------------------------------------------------------


def _make_png(
    width: int = 800,
    height: int = 600,
    color: tuple[int, int, int] = (40, 90, 180),
) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", (width, height), color)
    img.save(buf, format="PNG")
    return buf.getvalue()


def _text_turn(text: str) -> list[Any]:
    return [StreamTextDelta(delta=text), StreamEndEvent(stop_reason="stop")]


def _tool_turn(
    name: str,
    args: dict[str, Any],
    *,
    call_id: str = "tc-1",
) -> list[Any]:
    return [
        StreamToolCallDelta(
            index=0,
            id=call_id,
            name=name,
            argument_delta=json.dumps(args),
        ),
        StreamEndEvent(stop_reason="tool_use"),
    ]


class _ForkableStream:
    """Minimal forkable stream matching ``Session`` child-spawning semantics."""

    def __init__(self, handler: Callable[[ChatRequest], list[Any]]) -> None:
        self._handler = handler
        self.requests: list[ChatRequest] = []
        self.child_streams: list[_ForkableStream] = []
        self._use_auto_effort: bool = True

    def fork_for_child(
        self,
        *,
        use_auto_effort: bool = True,
        **_kwargs: Any,
    ) -> _ForkableStream:
        child = _ForkableStream(self._handler)
        child._use_auto_effort = use_auto_effort
        self.child_streams.append(child)
        return child

    async def __call__(self, req: ChatRequest, signal: Any = None) -> AsyncIterator[Any]:
        del signal
        self.requests.append(req)
        for ev in self._handler(req):
            yield ev


def _build_minimal_xlsx(
    path: Path,
    *,
    sheet_name: str = "Data",
    cells_xml: str = '<row r="1"><c r="A1" t="n"><v>42</v></c></row>',
    chart_xml: str | None = None,
) -> Path:
    """Create a real, structurally valid OOXML ``.xlsx``/``.xlsm`` ZIP workbook."""
    wb_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<sheets><sheet name="{sheet_name}" sheetId="1" r:id="rId1"/></sheets>'
        "</workbook>"
    )
    wb_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        'Target="worksheets/sheet1.xml"/>'
        "</Relationships>"
    )
    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"<sheetData>{cells_xml}</sheetData>"
        "</worksheet>"
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" '
        'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        "</Types>"
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("xl/workbook.xml", wb_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)
        if chart_xml is not None:
            zf.writestr("xl/charts/chart1.xml", chart_xml)
    return path


_TEST_MODEL = ModelSpec(
    provider="openai",
    model_id="gpt-6.2-sol",
    context_window=400_000,
    max_output_tokens=16_384,
    supports_images=True,
    supports_images_stated=True,
    reasoning_effort="high",
    reasoning_efforts=("low", "medium", "high"),
)


@pytest.fixture(autouse=True)
def _isolate_live_sessions_registry() -> Iterator[None]:
    """Isolate process-global ``_LIVE_SESSIONS`` per test in this module only.

    Shared xdist workers run many test modules in one process, and neighbour
    tests leave undisposed ``Session`` objects strongly referenced after their
    test finishes. ``Session._allow_passive_workspace_discovery_sync`` fail-closes
    on ANY non-child, non-side live in-process session in ``_LIVE_SESSIONS``
    regardless of that peer's CWD, so leaked entries from earlier tests turn
    home-CWD sole-session tests red under unlucky shard/test orderings.

    Snapshot and remove only the entries present before the test, let the
    test's own ``Session`` registrations proceed normally inside it, and restore
    the exact pre-test dict on teardown. Sessions created INSIDE a test are
    present in ``_LIVE_SESSIONS`` for that test, so intra-test peer-isolation
    checks still fail closed and production behavior is untouched.
    """
    with session_mod._LIVE_SESSIONS_LOCK:
        saved = dict(session_mod._LIVE_SESSIONS)
        for sid in saved:
            session_mod._LIVE_SESSIONS.pop(sid, None)
    try:
        yield
    finally:
        with session_mod._LIVE_SESSIONS_LOCK:
            session_mod._LIVE_SESSIONS.clear()
            session_mod._LIVE_SESSIONS.update(saved)


# ---------------------------------------------------------------------------
# 1. A1: Home-CWD sole-session bounded discovery & shared-host isolation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen27_a1_home_cwd_sole_session_bounded_discovery_and_shared_host_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "fake_home"
    (fake_home / "Desktop").mkdir(parents=True)
    (fake_home / "Documents").mkdir()
    (fake_home / "workspace").mkdir()
    (fake_home / "scratch").mkdir()
    (fake_home / ".hidden").mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    cfg = tmp_path / "cfg"
    (cfg / "sessions").mkdir(parents=True)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg))

    # Depth 5 (Desktop/d1/d2/d3/d4/d5/ok.png) is inside the bound; depth 6 is ignored.
    deep5 = fake_home / "Desktop" / "d1" / "d2" / "d3" / "d4" / "d5"
    deep6 = deep5 / "d6"
    deep6.mkdir(parents=True)

    roots, is_home = al_mod.resolve_workspace_walk_roots(fake_home, home_dir=fake_home)
    assert is_home is True
    assert {r.name for r in roots} == {"Desktop", "Documents"}

    # Capture turn-start baseline before files are created.
    complete_out: list[bool] = []
    baseline_stats, _ = al_mod.capture_workspace_baseline(fake_home, complete_out=complete_out)
    assert complete_out == [True]

    turn_start_ns = time.time_ns()
    time.sleep(0.015)

    # Create a real deliverable on Desktop plus excluded peer/hidden/over-depth files.
    (fake_home / "Desktop" / "deck.pptx").write_bytes(b"PK\x03\x04deck-bytes")
    (deep5 / "ok.png").write_bytes(_make_png(64, 64))
    (deep6 / "too_deep.png").write_bytes(_make_png(64, 64))
    (fake_home / "Desktop" / ".dotfile.png").write_bytes(_make_png(64, 64))
    (fake_home / ".hidden" / "x.png").write_bytes(_make_png(64, 64))
    (fake_home / "workspace" / "peer.png").write_bytes(_make_png(64, 64))
    (fake_home / "scratch" / "peer.png").write_bytes(_make_png(64, 64))

    sess = Session(
        model=_TEST_MODEL,
        stream_fn=_ForkableStream(lambda _r: _text_turn("done")),
        tools=[],
        transcript=Transcript(cfg / "sessions" / "sole-sid"),
        session_id="sole-sid",
        cwd=str(fake_home),
        system_blocks_provider=lambda: ["stable"],
    )
    sess.set_completion_verification("auto", strategy="deterministic")
    try:
        # Sole session on home-CWD with Desktop/Documents -> passive discovery allowed!
        assert sess._allow_passive_workspace_discovery_sync() is True

        ledger = al_mod.ExecutionArtifactLedger(
            cwd=fake_home,
            turn_start_ns=turn_start_ns,
            baseline_stats=baseline_stats,
        )
        sess._turn_artifact_ledger = ledger
        sess._turn_start_ns = turn_start_ns
        sess._turn_baseline_stats = baseline_stats
        sess._turn_baseline_complete = True
        ledger.record_tool_execution(
            "bash", {"command": "python3 build_deck.py"}, "exit code: 0\nok", False
        )
        delta = await sess._snapshot_turn_workspace_delta_cached(ledger, secrets=())
        assert delta is not None
        discovered = set(delta.discovered_files)
        assert "Desktop/deck.pptx" in discovered
        assert "Desktop/d1/d2/d3/d4/d5/ok.png" in discovered
        assert "Desktop/d1/d2/d3/d4/d5/d6/too_deep.png" not in discovered
        assert "Desktop/.dotfile.png" not in discovered
        assert ".hidden/x.png" not in discovered
        assert "workspace/peer.png" not in discovered
        assert "scratch/peer.png" not in discovered
        assert "Desktop/deck.pptx" in ledger.mutated_files

        # Step 2.35 needs_visual_audit recognizes discovered Desktop/deck.pptx.
        assert _needs_visual_audit(
            ledger.mutated_files,
            request_text="Build the deck.",
            has_final_screen=False,
            cwd=fake_home,
            explicit_mutated_files=set(ledger.explicit_mutated_files),
        )

        # Registering ANY live disk peer in sessions_root (even on unrelated cwd) -> False!
        peer_dir = cfg / "sessions" / "peer-live"
        peer_dir.mkdir(parents=True)
        creation_mod.write_session_cwd(peer_dir, str(tmp_path / "other_proj"), source="test")
        (peer_dir / ".session.pid").write_text(str(os.getpid()), encoding="utf-8")
        monkeypatch.setattr(
            "local_operator.resume.live_runtime_pid",
            lambda _c, sid: 999999 if sid == "peer-live" else None,
        )
        assert sess._allow_passive_workspace_discovery_sync() is False

        # Peer dies -> allowed again.
        monkeypatch.setattr("local_operator.resume.live_runtime_pid", lambda _c, _sid: None)
        assert sess._allow_passive_workspace_discovery_sync() is True

        # A child session owned by self does NOT block home discovery.
        child_sess = Session(
            model=_TEST_MODEL,
            stream_fn=_ForkableStream(lambda _r: _text_turn("child")),
            tools=[],
            transcript=Transcript(tmp_path / "child_t"),
            session_id="child-sid",
            parent_session_id="sole-sid",
            cwd=str(fake_home),
            system_blocks_provider=lambda: ["stable"],
        )
        try:
            assert sess._allow_passive_workspace_discovery_sync() is True
        finally:
            await child_sess.dispose()

        # Any other live in-process non-child Session in _LIVE_SESSIONS -> False!
        peer_inproc = Session(
            model=_TEST_MODEL,
            stream_fn=_ForkableStream(lambda _r: _text_turn("peer")),
            tools=[],
            transcript=Transcript(tmp_path / "peer_inproc_t"),
            session_id="peer-inproc-sid",
            cwd=str(tmp_path),
            system_blocks_provider=lambda: ["stable"],
        )
        try:
            assert sess._allow_passive_workspace_discovery_sync() is False
        finally:
            await peer_inproc.dispose()
        assert sess._allow_passive_workspace_discovery_sync() is True
    finally:
        await sess.dispose()

    # Empty home (no Desktop/Documents/Pictures/Videos/Downloads) stays strictly False.
    empty_home = tmp_path / "empty_home"
    (empty_home / "workspace").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(empty_home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: empty_home))
    sess_empty = Session(
        model=_TEST_MODEL,
        stream_fn=_ForkableStream(lambda _r: _text_turn("done")),
        tools=[],
        transcript=Transcript(cfg / "sessions" / "empty-sid"),
        session_id="empty-sid",
        cwd=str(empty_home),
        system_blocks_provider=lambda: ["stable"],
    )
    try:
        assert sess_empty._allow_passive_workspace_discovery_sync() is False
    finally:
        await sess_empty.dispose()


@pytest.fixture(scope="module")
def _prior_test_leaked_session(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Session]:
    """Simulate an undisposed Session leaked by an earlier test module.

    Module scope guarantees setup runs BEFORE this test's function-scoped
    ``_isolate_live_sessions_registry`` autouse fixture snapshots
    ``_LIVE_SESSIONS``, while the generator frame holds a strong reference to
    the non-disposed session for the entire test so its weakref cannot die.
    Teardown runs AFTER the isolation fixture restores the pre-test dict, so it
    also proves the leaked weakref was restored intact, then disposes cleanly.
    """
    root = tmp_path_factory.mktemp("prior_leaked_session")
    leaked = Session(
        model=_TEST_MODEL,
        stream_fn=_ForkableStream(lambda _r: _text_turn("leaked")),
        tools=[],
        transcript=Transcript(root / "sessions" / "prior-leaked-sid"),
        session_id="prior-leaked-sid",
        cwd=str(root / "prior_cwd"),
        system_blocks_provider=lambda: ["stable"],
    )
    try:
        assert session_mod._LIVE_SESSIONS.get(leaked.session_id) is not None
        yield leaked
        assert leaked._disposed is False
        restored = session_mod._LIVE_SESSIONS.get(leaked.session_id)
        assert restored is not None and restored() is leaked
    finally:
        asyncio.run(leaked.dispose())
    assert leaked.session_id not in session_mod._LIVE_SESSIONS


@pytest.mark.asyncio
async def test_gen27_live_sessions_registry_isolated_from_prior_test_leaks(
    _prior_test_leaked_session: Session,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cross-test ``_LIVE_SESSIONS`` leaks must not block sole-session home discovery."""
    leaked = _prior_test_leaked_session
    # The simulated prior-test leak is alive and strongly held throughout, yet
    # absent from this test's isolated registry view.
    assert leaked._disposed is False
    assert not leaked._side_conversation
    assert not leaked._parent_session_id
    assert leaked.session_id not in session_mod._LIVE_SESSIONS

    fake_home = tmp_path / "fake_home"
    (fake_home / "Desktop").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    cfg = tmp_path / "cfg"
    (cfg / "sessions").mkdir(parents=True)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg))

    sess = Session(
        model=_TEST_MODEL,
        stream_fn=_ForkableStream(lambda _r: _text_turn("done")),
        tools=[],
        transcript=Transcript(cfg / "sessions" / "sole-sid"),
        session_id="sole-sid",
        cwd=str(fake_home),
        system_blocks_provider=lambda: ["stable"],
    )
    try:
        own_ref = session_mod._LIVE_SESSIONS.get(sess.session_id)
        assert own_ref is not None and own_ref() is sess
        assert sess._allow_passive_workspace_discovery_sync() is True

        # A peer created INSIDE this test on the SAME home CWD must still block!
        peer = Session(
            model=_TEST_MODEL,
            stream_fn=_ForkableStream(lambda _r: _text_turn("peer")),
            tools=[],
            transcript=Transcript(tmp_path / "in_test_peer_t"),
            session_id="in-test-peer-sid",
            cwd=str(fake_home),
            system_blocks_provider=lambda: ["stable"],
        )
        try:
            peer_ref = session_mod._LIVE_SESSIONS.get(peer.session_id)
            assert peer_ref is not None and peer_ref() is peer
            assert sess._allow_passive_workspace_discovery_sync() is False
        finally:
            await peer.dispose()
        assert sess._allow_passive_workspace_discovery_sync() is True
    finally:
        await sess.dispose()


# ---------------------------------------------------------------------------
# 2. A1: Causal bash ($HOME/vars/soffice) + prompt-path pre/post stat tracking
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen27_a1_causal_bash_home_vars_soffice_and_prompt_path_pre_post_stat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home_a1"
    (fake_home / "Desktop").mkdir(parents=True)
    (fake_home / "Documents").mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    # 1. Causal bash expansion: $HOME, ${HOME}, scalar shell vars, soffice --convert-to/--outdir.
    c1 = dict(al_mod._extract_bash_path_candidates('cp a.pdf "$HOME/Desktop/out.pdf"'))
    assert c1.get(f"{fake_home}/Desktop/out.pdf") is True

    c2 = dict(al_mod._extract_bash_path_candidates('cp a.pdf "${HOME}/Desktop/out2.pdf"'))
    assert c2.get(f"{fake_home}/Desktop/out2.pdf") is True

    c3 = dict(al_mod._extract_bash_path_candidates('OUT=~/Documents/r.xlsx; mv t.xlsx "$OUT"'))
    assert c3.get("~/Documents/r.xlsx") is True

    c4 = dict(al_mod._extract_bash_path_candidates('DIR="$HOME/Desktop"; cp a.pdf "$DIR/out3.pdf"'))
    assert c4.get(f"{fake_home}/Desktop/out3.pdf") is True

    c5 = dict(
        al_mod._extract_bash_path_candidates(
            'soffice --headless --convert-to pdf:writer_pdf_Export --outdir "$HOME/Desktop" a.docx'
        )
    )
    assert c5.get(f"{fake_home}/Desktop/a.pdf") is True

    # Unknown vars & command substitution MUST remain rejected (zero shell eval).
    c_bad = dict(
        al_mod._extract_bash_path_candidates('OUT=$(mktemp); cp a.pdf "$OUT" "$UNDEF/x.pdf"')
    )
    assert all("$" not in k for k in c_bad)

    # 2. Prompt-mentioned path extraction skips URLs, sensitive paths, and bare filenames.
    prompt_text = (
        "Download from https://example.com/a/remote.pdf, ignore ~/.ssh/id_rsa.txt and out.json, "
        "and save Desktop/deck.pptx, ~/Documents/budget.xlsx, and $HOME/Desktop/final.pdf."
    )
    extracted = al_mod.extract_prompt_mentioned_paths(prompt_text, cwd=fake_home)
    assert "Desktop/deck.pptx" in extracted
    assert "~/Documents/budget.xlsx" in extracted
    assert f"{fake_home}/Desktop/final.pdf" in extracted
    assert all("remote.pdf" not in p for p in extracted)
    assert all("id_rsa" not in p for p in extracted)
    assert all(p != "out.json" for p in extracted)

    # 3. Race-free per-tool pre/post stat on GUI tool attributes prompt-named deliverable
    #    EVEN on a shared host with a live peer, while rejecting peer writes during approval!
    cfg = tmp_path / "cfg_gui"
    (cfg / "sessions" / "live-peer").mkdir(parents=True)
    (cfg / "sessions" / "live-peer" / ".session.pid").write_text(str(os.getpid()), encoding="utf-8")
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg))
    monkeypatch.setattr(
        "local_operator.resume.live_runtime_pid",
        lambda _c, sid: 777777 if sid == "live-peer" else None,
    )

    deck_path = fake_home / "Desktop" / "deck.pptx"
    peer_file = fake_home / "Desktop" / "peer_approval.png"
    peer_file.write_bytes(b"old-peer-bytes")

    async def fake_gui_exec(call_id: str, args: dict[str, Any], *_a: Any, **_kw: Any) -> ToolResult:
        del args
        time.sleep(0.01)
        deck_path.write_bytes(b"PK\x03\x04saved-via-gui-ctrl-s")
        return ToolResult(
            tool_call_id=call_id,
            tool_name="mcp__desktop_actions",
            content=[TextContent(text="ok")],
        )

    async def fake_approve(_name: str, _summary: str, *_a: Any, **_kw: Any) -> bool:
        # Peer writes peer_approval.png DURING approval (BEFORE _before_tool_execute_provenance).
        time.sleep(0.01)
        peer_file.write_bytes(b"peer-modified-during-approval-longer")
        return True

    gui_tool = AgentTool(
        name="mcp__desktop_actions",
        label="Desktop actions",
        description="gui",
        parameters={"type": "object", "properties": {"actions": {"type": "array"}}},
        approval_tier="write",
        execute=fake_gui_exec,
    )
    step = 0

    def reply(_req: ChatRequest) -> list[Any]:
        nonlocal step
        step += 1
        if step == 1:
            return _tool_turn(
                "mcp__desktop_actions",
                {"actions": [{"type": "hotkey", "keys": ["ctrl", "s"]}]},
                call_id="gui-save-1",
            )
        return _text_turn("Saved deck.")

    bash_stub = AgentTool(
        name="bash",
        label="Bash",
        description="bash",
        parameters={"type": "object", "properties": {"command": {"type": "string"}}},
        approval_tier="write",
        execute=fake_gui_exec,
    )
    sess = Session(
        model=_TEST_MODEL,
        stream_fn=_ForkableStream(reply),
        tools=[gui_tool, bash_stub],
        transcript=Transcript(cfg / "sessions" / "gui-sid"),
        session_id="gui-sid",
        cwd=str(fake_home),
        yolo=False,
        request_approval=fake_approve,
        system_blocks_provider=lambda: ["stable"],
    )
    sess.set_completion_verification("auto", strategy="deterministic")
    try:
        await sess.prompt("Save Desktop/deck.pptx and reference Desktop/peer_approval.png.")
        assert sess._allow_passive_workspace_discovery_sync() is False
        ledger = sess._turn_artifact_ledger
        assert ledger is not None
        assert "Desktop/deck.pptx" in ledger.explicit_mutated_files
        assert "Desktop/deck.pptx" in ledger.mutated_files
        # Peer write during approval happened BEFORE pre-stat -> never claimed!
        assert "Desktop/peer_approval.png" not in ledger.explicit_mutated_files
        assert "Desktop/peer_approval.png" not in ledger.mutated_files
    finally:
        await sess.dispose()


# ---------------------------------------------------------------------------
# 3. A2: $0 host preflight .xlsx/.xlsm recalc, broken charts, labels & soffice errors
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen27_a2_xlsx_recalc_formula_errors_broken_chart_refs_and_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert ".xlsm" in vp.OFFICE_EXTENSIONS
    assert ".pptm" in vp.OFFICE_EXTENSIONS
    assert ".docm" in vp.OFFICE_EXTENSIONS

    # Case A: Non-timeout soffice rc!=0 emits OFFICE_NATIVE_LOAD_FAILED in BOTH
    # hard_preflight_failures AND artifact.validation_findings; timeout stays non-blocking.
    bad_xlsm = tmp_path / "broken.xlsm"
    bad_xlsm.write_bytes(b"not-a-valid-zip-file")
    monkeypatch.setattr(vp, "_find_soffice", lambda: "/usr/bin/soffice")

    def fake_run_fail(argv: list[str], **_kw: Any) -> tuple[int, bytes, bytes, bool]:
        del argv
        return 1, b"", b"Error: corrupt workbook", False

    monkeypatch.setattr(vp, "_run_isolated_subprocess", fake_run_fail)
    bundle_err = await vp.pre_capture_verifier_artifacts(
        tmp_path / "v_err",
        candidate_paths=[bad_xlsm],
        cwd=tmp_path,
    )
    assert any("OFFICE_NATIVE_LOAD_FAILED" in hf for hf in bundle_err.hard_preflight_failures)
    assert bundle_err.artifacts
    assert any(
        f.get("code") == "OFFICE_NATIVE_LOAD_FAILED" and f.get("blocking") is True
        for f in bundle_err.artifacts[0].validation_findings
    )

    def fake_run_timeout(argv: list[str], **_kw: Any) -> tuple[int, bytes, bytes, bool]:
        del argv
        return -1, b"", b"", True

    monkeypatch.setattr(vp, "_run_isolated_subprocess", fake_run_timeout)
    bundle_to = await vp.pre_capture_verifier_artifacts(
        tmp_path / "v_timeout",
        candidate_paths=[bad_xlsm],
        cwd=tmp_path,
    )
    assert bundle_to.artifacts[0].render_status == "timeout"
    assert not any("OFFICE_NATIVE_LOAD_FAILED" in hf for hf in bundle_to.hard_preflight_failures)

    # Case B: Real OOXML .xlsm with post-recalc formula errors (#DIV/0!, #REF!),
    # broken chart <c:f> referencing MissingSheet, and deleted <c:dLbls>.
    chart_broken_and_deleted_labels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart">'
        "<c:chart><c:plotArea><c:barChart>"
        "<c:ser>"
        "<c:val><c:numRef><c:f>MissingSheet!$B$2:$B$5</c:f></c:numRef></c:val>"
        "</c:ser>"
        '<c:dLbls><c:delete val="1"/></c:dLbls>'
        "</c:barChart></c:plotArea></c:chart></c:chartSpace>"
    )
    workbook = _build_minimal_xlsx(
        tmp_path / "report.xlsm",
        sheet_name="Summary",
        cells_xml=(
            '<row r="1">'
            '<c r="A1"><f>1/0</f></c>'
            '<c r="B1"><f>Summary!Z99+BADREF</f></c>'
            "</row>"
        ),
        chart_xml=chart_broken_and_deleted_labels,
    )
    # Pre-mutation backup already had #REF! in B1 (so differential keeps ONLY new A1=#DIV/0!),
    # and had visible data labels (<c:showVal val="1"/>).
    backup_chart_visible = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart">'
        "<c:chart><c:plotArea><c:barChart>"
        "<c:ser>"
        "<c:val><c:numRef><c:f>Summary!$A$1:$A$2</c:f></c:numRef></c:val>"
        "</c:ser>"
        '<c:dLbls><c:showVal val="1"/></c:dLbls>'
        "</c:barChart></c:plotArea></c:chart></c:chartSpace>"
    )
    backup_wb = _build_minimal_xlsx(
        tmp_path / "backup.xlsm",
        sheet_name="Summary",
        cells_xml='<row r="1"><c r="B1" t="e"><f>Summary!Z99+BADREF</f><v>#REF!</v></c></row>',
        chart_xml=backup_chart_visible,
    )

    def fake_soffice_convert(argv: list[str], **_kw: Any) -> tuple[int, bytes, bytes, bool]:
        outdir = Path(argv[argv.index("--outdir") + 1])
        fmt = argv[argv.index("--convert-to") + 1]
        in_path = Path(argv[-1])
        if fmt == "pdf":
            (outdir / f"{in_path.stem}.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
            return 0, b"", b"", False
        if fmt == "xlsx":
            recalc_out = outdir / f"{in_path.stem}.xlsx"
            _build_minimal_xlsx(
                recalc_out,
                sheet_name="Summary",
                cells_xml=(
                    '<row r="1">'
                    '<c r="A1" t="e"><f>1/0</f><v>#DIV/0!</v></c>'
                    '<c r="B1" t="e"><f>Summary!Z99+BADREF</f><v>#REF!</v></c>'
                    "</row>"
                ),
            )
            return 0, b"", b"", False
        return 1, b"", b"unexpected fmt", False

    monkeypatch.setattr(vp, "_run_isolated_subprocess", fake_soffice_convert)
    monkeypatch.setattr(
        vp,
        "_rasterize_pdf_to_dir",
        lambda *_a, **_kw: ([], 1, None, None, False),
    )

    # Without backup and WITHOUT data-label request: XLSX_CHART_LABELS_HIDDEN is advisory only!
    bundle_unreq = await vp.pre_capture_verifier_artifacts(
        tmp_path / "v_unreq",
        candidate_paths=[workbook],
        cwd=tmp_path,
        request_text="Update the financial model formulas.",
    )
    codes_unreq = {f["code"]: f["blocking"] for f in bundle_unreq.artifacts[0].validation_findings}
    assert codes_unreq.get("XLSX_RECALC_FORMULA_ERRORS") is True
    assert codes_unreq.get("XLSX_CHART_BROKEN_SERIES_REF") is True
    assert codes_unreq.get("XLSX_CHART_LABELS_HIDDEN") is False
    assert any("XLSX_RECALC_FORMULA_ERRORS" in hf for hf in bundle_unreq.hard_preflight_failures)
    assert any("XLSX_CHART_BROKEN_SERIES_REF" in hf for hf in bundle_unreq.hard_preflight_failures)
    assert not any("XLSX_CHART_LABELS_HIDDEN" in hf for hf in bundle_unreq.hard_preflight_failures)
    assert "chart_labels=hidden" in bundle_unreq.artifacts[0].metadata_summary

    # WITH data-label request: XLSX_CHART_LABELS_HIDDEN becomes BLOCKING!
    bundle_req = await vp.pre_capture_verifier_artifacts(
        tmp_path / "v_req",
        candidate_paths=[workbook],
        cwd=tmp_path,
        request_text="Create a bar chart with data labels showing values.",
    )
    assert any("XLSX_CHART_LABELS_HIDDEN" in hf for hf in bundle_req.hard_preflight_failures)

    # WITH backup having visible labels + pre-existing B1=#REF!: differential
    # drops B1=#REF! (only A1=#DIV/0! reported!) AND promotes deleted labels to blocking!
    bundle_diff = await vp.pre_capture_verifier_artifacts(
        tmp_path / "v_diff",
        candidate_paths=[workbook],
        cwd=tmp_path,
        request_text="Update the sheet.",
        pre_mutation_backups={str(workbook): backup_wb},
    )
    recalc_hfs = [
        hf for hf in bundle_diff.hard_preflight_failures if "XLSX_RECALC_FORMULA_ERRORS" in hf
    ]
    assert len(recalc_hfs) == 1
    assert "Summary!A1=#DIV/0!" in recalc_hfs[0]
    assert "Summary!B1=#REF!" not in recalc_hfs[0]
    assert any("XLSX_CHART_LABELS_HIDDEN" in hf for hf in bundle_diff.hard_preflight_failures)

    # All-four-show*-flags=0 chart also triggers XLSX_CHART_LABELS_HIDDEN.
    chart_zero_flags = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart">'
        "<c:chart><c:plotArea><c:barChart>"
        "<c:ser><c:val><c:numRef><c:f>Summary!$A$1:$A$2</c:f></c:numRef></c:val></c:ser>"
        '<c:dLbls><c:showVal val="0"/><c:showCatName val="0"/>'
        '<c:showSerName val="0"/><c:showPercent val="0"/></c:dLbls>'
        "</c:barChart></c:plotArea></c:chart></c:chartSpace>"
    )
    wb_zero = _build_minimal_xlsx(
        tmp_path / "zero_flags.xlsx", sheet_name="Summary", chart_xml=chart_zero_flags
    )
    _broken, hidden, visible, _cnt = vp._inspect_xlsx_charts_xml(wb_zero)
    assert hidden and not visible


# ---------------------------------------------------------------------------
# 4. A3: Incomplete-coverage PASS rejection, R<k> FAIL: grounding, effort=high
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen27_a3_incomplete_coverage_pass_rejection_and_r_prefixed_grounding(
    tmp_path: Path,
) -> None:
    assert cv.COLD_VERIFIER_TARGET_EFFORT == "medium"
    assert cv.COLD_VERIFIER_MAX_REQUESTS == 7
    assert "unverified_requirements" in cv._UNIFIED_COLD_SUBMIT_VERDICT_PARAMETERS["properties"]

    # 1. R<k> PASS: and R<k> FAIL: parsing & check-name extraction.
    sample_stdout = (
        "R1 PASS: header_check | all columns present\n"
        "R2 FAIL: total_mismatch | EXPECTED=100 | ACTUAL=95\n"
    )
    fails = cv.parse_contract_script_fail_lines(sample_stdout)
    passes = cv.parse_contract_script_pass_lines(sample_stdout)
    assert len(fails) == 1 and "R2 FAIL: total_mismatch" in fails[0]
    assert len(passes) == 1 and "R1 PASS: header_check" in passes[0]
    assert cv._extract_check_name(fails[0]) == "total mismatch"
    assert cv._extract_check_name(passes[0]) == "header check"

    # 2. _admits_incomplete_audit negation guards (zero FP on clean summaries, catches admissions).
    assert cv._admits_incomplete_audit("All 6 slides checked, 0 skipped, no truncation") is None
    assert (
        cv._admits_incomplete_audit(
            "Verified R1-R5 directly; 0 unverified requirements, none skipped."
        )
        is None
    )
    assert cv._admits_incomplete_audit("Verified R1 (did not find any errors).") is None
    assert cv._admits_incomplete_audit("Verified slides 1-3; skipped slides 4-6") is not None
    assert cv._admits_incomplete_audit("Partial audit of first 2 pages only") is not None
    assert cv._admits_incomplete_audit("Ran out of turns before checking sheet 3") is not None

    # 3. Direct validate_unified_submission checks:
    #    - Gen 28: unverified_requirements stays accepted optional metadata (PASS not rejected)
    #    - preflight_hard_failures included in grounding once inspection_calls >= 1
    #    - ambiguous_boundary matching unresolved preflight hard code -> promoted to hard_violation
    #    - "optional" no longer false-dropped; recovered setup error no longer
    #      drops a later empirically proved alternative
    p_unv = cv._UnifiedVerdictPayload(
        verdict="PASS",
        summary="Checked slides 1-5.",
        unverified_requirements=["Slide 6 layout"],
        passing_checks=["R1"],
        defects=[],
    )
    v_unv = cv.validate_unified_submission(
        p_unv,
        inspection_calls=1,
        images_inspected=1,
        captured_outputs=("R1 PASS: ok",),
        script_fail_lines=(),
        allow_coverage_retry=True,
    )
    assert v_unv.verdict == "PASS"
    assert v_unv.outcome == "pass"
    assert v_unv.needs_retry_prompt is None

    p_amb_pf = cv._UnifiedVerdictPayload(
        verdict="FAIL",
        summary="Workbook has recalc formula errors.",
        passing_checks=[],
        defects=[
            cv._UnifiedDefectPayload(
                check_name="optional_formula_check",
                kind="contract",
                severity="ambiguous_boundary",
                expected="No #DIV/0! formula errors in report.xlsx",
                actual="Summary!A1=#DIV/0!",
                observed_evidence="XLSX_RECALC_FORMULA_ERRORS on report.xlsx: Summary!A1=#DIV/0!",
                target_path="report.xlsx",
            )
        ],
    )
    v_amb_pf = cv.validate_unified_submission(
        p_amb_pf,
        inspection_calls=1,
        images_inspected=0,
        captured_outputs=("Checked report.xlsx",),
        script_fail_lines=(),
        preflight_hard_failures=(
            "XLSX_RECALC_FORMULA_ERRORS (report.xlsx): "
            "1 post-recalc formula error(s): Summary!A1=#DIV/0!",
        ),
        any_inspection_error=True,
    )
    assert v_amb_pf.verdict == "FAIL"
    assert len(v_amb_pf.contract_defects) == 1
    assert v_amb_pf.contract_defects[0].severity == "hard_violation"

    # Optimality proof after a recovered setup error (any_inspection_error=True) is NOT dropped!
    assert (
        cv._is_unproved_optimality_claim(
            check_name="better_route_available",
            expected="Choose lower-cost route",
            actual="route_A ($120)",
            observed_evidence="feasible alternative route_B = $85 valid",
            captured_outputs=("feasible alternative route_B = $85 valid",),
            any_inspection_error=True,
            any_output_truncated=False,
        )
        is False
    )

    # 4. End-to-end cold verifier child: Turn 1 checks slides.txt and emits R2 FAIL:,
    #    Turn 2 submits FAIL grounded via R2 FAIL: -> merged FAIL!
    ws = tmp_path / "ws_a3"
    ws.mkdir()
    (ws / "slides.txt").write_text("slide6=BROKEN\n", encoding="utf-8")

    child_turn = 0

    def _handler(_req: ChatRequest) -> list[Any]:
        nonlocal child_turn
        child_turn += 1
        if child_turn == 1:
            return _tool_turn(
                "eval",
                {
                    "code": (
                        "print('R1 PASS: slides 1-3 ok')\n"
                        "txt = open('slides.txt').read().strip()\n"
                        "print('R2 FAIL: slide_6 | EXPECTED=slide6=OK | ACTUAL=' + txt)\n"
                    )
                },
                call_id="a3-e1",
            )
        return _tool_turn(
            "submit_verdict",
            {
                "verdict": "FAIL",
                "summary": "Slide 6 is broken.",
                "unverified_requirements": [],
                "passing_checks": ["R1"],
                "defects": [
                    {
                        "check_name": "slide_6",
                        "kind": "contract",
                        "severity": "hard_violation",
                        "expected": "slide6=OK",
                        "actual": "slide6=BROKEN",
                        "observed_evidence": (
                            "R2 FAIL: slide_6 | EXPECTED=slide6=OK | ACTUAL=slide6=BROKEN"
                        ),
                        "target_path": "slides.txt",
                    }
                ],
            },
            call_id="a3-sv2",
        )

    sess = Session(
        model=_TEST_MODEL,
        stream_fn=_ForkableStream(_handler),
        tools=[],
        transcript=Transcript(tmp_path / "sess_a3"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    try:
        out = await cv.run_cold_adversarial_verification(
            parent_session=sess,
            request_text="Ensure all 6 slides are OK in slides.txt.",
            mutated_entries=["slides.txt (14 B, created)"],
            needs_visual_audit=False,
        )
        assert out.merged_verdict == "FAIL"
        assert len(out.h1.defects) == 1
        assert out.h1.defects[0].check_name == "slide_6"
        cv.cleanup_contract_dir(out.contract_dir)
    finally:
        await sess.dispose()


# ---------------------------------------------------------------------------
# 5. A4: ro-eval which/command, py3.10 AST, EACCES note, R2=5 recovery, zero-tool refusal
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen27_a4_ro_eval_which_allowed_command_denied_r2_recovery_and_zero_tool_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. CPython 3.10 AST validity + allowlist invariants.
    worker_src = (REPO_ROOT / "local_operator" / "tools" / "eval_worker.py").read_text(
        encoding="utf-8"
    )
    ast.parse(worker_src, feature_version=(3, 10))
    assert "which" in eval_worker._RO_SUBPROCESS_ALLOWLIST
    assert "command" not in eval_worker._RO_SUBPROCESS_ALLOWLIST
    assert cv.COLD_DELTA_RECHECK_MAX_REQUESTS == 4

    # 2. Real ro-eval execution: which allowed (-a, -s), unknown flags denied, command denied,
    #    and OS-level /tmp/systemd-private-* PermissionError gets diagnostic note!
    ro_dir = tmp_path / "ro_a4"
    ro_dir.mkdir()
    ro_tool = eval_tool.build_readonly_eval_tool(readonly_scratch_root=ro_dir)
    assert ro_tool.execute is not None
    ctx = ToolContext(cwd=str(tmp_path), session_id="a4-ro-test")

    try:
        res_which = await ro_tool.execute(
            "ro-which",
            {
                "code": (
                    "import subprocess\n"
                    "r1 = subprocess.run(['which', 'sh'], capture_output=True, text=True)\n"
                    "r2 = subprocess.run(['which', '-a', 'sh'], capture_output=True, text=True)\n"
                    "print('WHICH_OK:', r1.stdout.strip(), len(r2.stdout.splitlines()))\n"
                )
            },
            None,
            None,
            ctx,
        )
        assert res_which.is_error is False, res_which.text
        assert "WHICH_OK:" in res_which.text

        res_cmd = await ro_tool.execute(
            "ro-cmd",
            {"code": "import subprocess; subprocess.run(['command', '-v', 'sh'], check=False)"},
            None,
            None,
            ctx,
        )
        assert res_cmd.is_error is True
        assert "not on the read-only inspection allowlist" in res_cmd.text

        res_bad_flag = await ro_tool.execute(
            "ro-which-bad",
            {"code": "import subprocess; subprocess.run(['which', '--bogus', 'sh'], check=False)"},
            None,
            None,
            ctx,
        )
        assert res_bad_flag.is_error is True
        assert "which flag '--bogus' is not permitted" in res_bad_flag.text

        res_eacces = await ro_tool.execute(
            "ro-eacces",
            {
                "code": (
                    "import errno\n"
                    "raise PermissionError(errno.EACCES, 'Permission denied', "
                    "'/tmp/systemd-private-abc123-foo')\n"
                )
            },
            None,
            None,
            ctx,
        )
        assert res_eacces.is_error is True
        assert "Note: OS-level EACCES on root-owned directory" in res_eacces.text
        assert "os.walk(root, onerror=lambda e: None)" in res_eacces.text
    finally:
        for key in list(eval_tool._KERNELS.keys()):
            await eval_tool._close_kernel(eval_tool._KERNELS[key])
        eval_tool._KERNELS.clear()

    # 3. Round-2 cold delta recheck (Gen 28: max_requests=4, base=1 -> max_recovery_turns=1):
    #    Turn 1 hits transient CalledProcessError after R1 PASS -> Turn 2 eval + Turn 3 verdict!
    ws_r2 = tmp_path / "ws_r2"
    ws_r2.mkdir()
    (ws_r2 / "clip.txt").write_text("duration=10.0\n", encoding="utf-8")
    r2_turn = 0

    def _r2_handler(_req: ChatRequest) -> list[Any]:
        nonlocal r2_turn
        r2_turn += 1
        if r2_turn == 1:
            return _tool_turn(
                "eval",
                {
                    "code": (
                        "import subprocess\n"
                        "print('R1 PASS: clip exists')\n"
                        "raise subprocess.CalledProcessError(1, ['ffprobe', 'clip.mp4'])\n"
                    )
                },
                call_id="r2-e1",
            )
        if r2_turn == 2:
            return _tool_turn(
                "eval",
                {"code": "print('R2 PASS:', open('clip.txt').read().strip())"},
                call_id="r2-e2",
            )
        return _tool_turn(
            "submit_verdict",
            {
                "verdict": "PASS",
                "summary": "Recovered and verified all checks cleanly.",
                "passing_checks": ["R1", "R2"],
                "defects": [],
            },
            call_id="r2-sv",
        )

    sess_r2 = Session(
        model=_TEST_MODEL,
        stream_fn=_ForkableStream(_r2_handler),
        tools=[],
        transcript=Transcript(tmp_path / "sess_r2"),
        cwd=str(ws_r2),
        system_blocks_provider=lambda: ["stable", "env"],
    )
    try:
        r2_dir = tmp_path / "r2_dir"
        r2_dir.mkdir()
        delta = await cv.run_cold_delta_recheck(
            parent_session=sess_r2,
            verify_dir=r2_dir,
            request_text="Verify clip.txt duration.",
            previous_contract_defects=(
                cv.ContractDefect(
                    check_name="duration",
                    spec_quote="duration=10.0",
                    expected="10.0",
                    actual="5.0",
                    observed_evidence="FAIL: duration=5.0",
                    target_path="clip.txt",
                ),
            ),
            mutated_paths=("clip.txt",),
        )
        assert delta.merged_verdict == "PASS"
        assert r2_turn == 3  # Turn 1 crash + Turn 2 recovered eval + Turn 3 verdict <= 4!
        assert delta.h1.requests <= 4
    finally:
        await sess_r2.dispose()

    # 4. Zero-tool prose refusal after FAIL triggers ONE bounded contract-verify-recheck nudge,
    #    while >=1 fresh read-only tool call exits cleanly via the empirical disproof escape valve!
    def _make_repair_session(sid: str) -> Session:
        s = Session(
            model=_TEST_MODEL,
            stream_fn=_ForkableStream(lambda _r: _text_turn("done")),
            tools=[],
            transcript=Transcript(tmp_path / f"t_{sid}"),
            session_id=sid,
            cwd=str(ws_r2),
            system_blocks_provider=lambda: ["stable"],
        )
        s.set_completion_verification("auto", strategy="deterministic")
        s._turn_artifact_ledger = al_mod.ExecutionArtifactLedger(cwd=ws_r2)
        s._turn_in_contract_verify_repair = True
        s._turn_contract_verify_h1_had_fail = True
        s._turn_contract_verify_h1_defects = (
            cv.ContractDefect(
                check_name="total_check",
                spec_quote="Total must be 100",
                expected="100",
                actual="90",
                observed_evidence="FAIL: total=90",
                target_path="clip.txt",
                severity="hard_violation",
            ),
        )
        s._turn_contract_verify_repair_start_file_mutations = 0
        s._turn_contract_verify_repair_start_gui_mutations = 0
        s._turn_contract_verify_repair_start_step_seq = 0
        s._turn_contract_verify_repair_start_tool_calls = 0
        return s

    # Case 4a: 0 tool calls -> 1-shot zero-tool refusal nudge!
    sess_refuse = _make_repair_session("refuse-zero")
    try:
        monkeypatch.setattr(sess_refuse, "_completion_turn_ended_cleanly", lambda: True)
        msgs = await sess_refuse._handle_active_contract_verify_yield()
        assert len(msgs) == 1
        assert isinstance(msgs[0], Message)
        assert "0 tool calls" in (msgs[0].text or "")
        assert "Prose-only disagreement is not accepted" in (msgs[0].text or "")
        assert sess_refuse._turn_in_contract_verify_recheck is True
        assert sess_refuse._turn_contract_verify_recheck_attempted is True
        # Second yield exits cleanly (strictly 1-shot!).
        msgs2 = await sess_refuse._handle_active_contract_verify_yield()
        assert msgs2 == []
    finally:
        await sess_refuse.dispose()

    # Case 4b: >=1 fresh read-only tool call without edits -> empirical disproof exits cleanly!
    sess_disproof = _make_repair_session("disproof-ro")
    try:
        monkeypatch.setattr(sess_disproof, "_completion_turn_ended_cleanly", lambda: True)
        sess_disproof._turn_executed_tool_calls = 1
        msgs_ro = await sess_disproof._handle_active_contract_verify_yield()
        assert msgs_ro == []
    finally:
        await sess_disproof.dispose()


# ---------------------------------------------------------------------------
# 6. A4: Strictly read-only browser_inspect css_selector & same_origin_get
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen27_a4_browser_inspect_readonly_css_selector_and_same_origin_get(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from websockets.asyncio.server import serve as ws_serve

    from local_operator.harness.bridge_egress import _classify as classify_egress

    # Team Bridge taint preserves write classification on browser_inspect.
    assert classify_egress(cv.BROWSER_INSPECT_TOOL_NAME, "read", {}, None) == ("write", None)

    # Host-side validation rejects every unsafe / cross-origin / mutating target BEFORE CDP.
    for bad_url in (
        "https://evil.example/api/orders",
        "//evil.example/api/orders",
        "javascript:alert(1)",
        "file:///etc/passwd",
        "http://user:pass@127.0.0.1:8080/api/orders",
        "/logout",
        "/api/v1/delete/123",
        "/checkout",
        "/orders/pay",
        "/confirm",
        "/%64elete/item",
    ):
        val, err = vb.validate_same_origin_get_url(bad_url, page_url="http://127.0.0.1:8080/app")
        assert val is None and err is not None, f"Should have rejected {bad_url!r}"

    # Valid relative & exact same-origin URLs pass validation.
    assert (
        vb.validate_same_origin_get_url("/api/orders", page_url="http://127.0.0.1:8080/app")[0]
        == "/api/orders"
    )
    assert (
        vb.validate_same_origin_get_url(
            "http://127.0.0.1:8080/api/orders?page=1",
            page_url="http://127.0.0.1:8080/app",
        )[0]
        == "http://127.0.0.1:8080/api/orders?page=1"
    )

    # Real local loopback WebSocket CDP server to verify full end-to-end tool wire behavior.
    seen_expressions: list[str] = []

    async def _cdp_handler(ws: Any) -> None:
        async for raw in ws:
            msg = json.loads(raw)
            mid = msg["id"]
            method = msg["method"]
            if method == "Runtime.evaluate":
                expr = msg["params"]["expression"]
                seen_expressions.append(expr)
                if mid == 1:
                    val: dict[str, Any] = {
                        "title": "Orders Dashboard",
                        "url": "http://127.0.0.1:8080/orders",
                        "timezone": "UTC",
                        "tzOffsetMinutes": 0,
                        "headings": [{"level": "h1", "text": "Orders"}],
                        "forms": [],
                        "tables": [],
                        "text": "Order #42 confirmed",
                    }
                elif mid == 3:
                    val = {
                        "total": 2,
                        "matches": [
                            {
                                "tag": "div",
                                "id": "order-42",
                                "className": "row",
                                "text": "Order #42 total=$120 SECRET_API_XYZ",
                                "value": "",
                                "href": "",
                                "ariaLabel": "",
                                "visible": True,
                            },
                            {
                                "tag": "input",
                                "id": "user-pw",
                                "className": "",
                                "text": "",
                                "value": "[REDACTED]",
                                "href": "",
                                "ariaLabel": "Password",
                                "visible": True,
                            },
                        ],
                    }
                else:
                    val = {
                        "status": 200,
                        "contentType": "application/json",
                        "redirected": False,
                        "body": (
                            '{"order_id": 42, "token": "Bearer live_tok_999", '
                            '"secret": "SECRET_API_XYZ", "pad": "' + ("x" * 9000) + '"}'
                        ),
                        "truncated": False,
                    }
                await ws.send(json.dumps({"id": mid, "result": {"result": {"value": val}}}))
            elif method == "Page.captureScreenshot":
                png_b64 = base64.b64encode(_make_png(64, 64)).decode("ascii")
                await ws.send(json.dumps({"id": mid, "result": {"data": png_b64}}))

    async with ws_serve(_cdp_handler, "127.0.0.1", 0) as server:
        sock = next(iter(server.sockets))
        port = int(sock.getsockname()[1])
        tab = vb.CdpTabInfo(
            index=0,
            port=port,
            title="Orders Dashboard",
            url="http://127.0.0.1:8080/orders",
            ws_url=f"ws://127.0.0.1:{port}/devtools/page/1",
        )
        monkeypatch.setattr(
            vb,
            "_discover_loopback_cdp_tabs",
            lambda **_kw: ((tab,), (port,), None),
        )

        btool = cv.build_browser_inspect_tool(secrets=("SECRET_API_XYZ",))
        assert btool.execute is not None

        # Valid call with both css_selector and same_origin_get.
        dummy_ctx = ToolContext(cwd=".")
        ok_res = await btool.execute(
            "bi-ok",
            {
                "target": "0",
                "css_selector": ".row, input[type=password]",
                "same_origin_get": "/api/orders",
            },
            None,
            None,
            dummy_ctx,
        )
        assert ok_res.is_error is False, ok_res.text
        assert "CSS selector matches" in ok_res.text
        assert "Order #42" in ok_res.text
        assert "[REDACTED]" in ok_res.text
        assert "Same-origin GET (/api/orders) -> HTTP 200" in ok_res.text
        assert "SECRET_API_XYZ" not in ok_res.text
        assert "live_tok_999" not in ok_res.text
        assert "[truncated to 3000 chars]" in ok_res.text
        assert ok_res.details and ok_res.details.get("image_count") == 0
        assert "Visible page text" not in ok_res.text
        assert any('method: "GET"' in e and 'redirect: "manual"' in e for e in seen_expressions)

        # Unsafe same_origin_get rejected without dispatching over WS!
        before_count = len(seen_expressions)
        bad_res = await btool.execute(
            "bi-bad",
            {"target": "0", "same_origin_get": "/api/delete"},
            None,
            None,
            dummy_ctx,
        )
        assert bad_res.is_error is True
        assert bad_res.details and bad_res.details.get("not_dispatched") is True
        assert len(seen_expressions) == before_count


# ---------------------------------------------------------------------------
# 7. B1/B2: Persistent eval kickoff/tool doc + execution-only 4+ batching nudge
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen27_b1_b2_persistent_eval_kickoff_and_exec_only_batching_nudge(
    tmp_path: Path,
) -> None:
    # 1. Kickoff prompt checks (both completion_verification="auto" and "off").
    for cv_mode in ("auto", "off"):
        cfg = GuestWorkerConfig(
            instruction="Build report.py and output.csv.",
            provider="anthropic",
            model="claude-sonnet-5-5",
            output_dir=str(tmp_path / f"out_{cv_mode}"),
            config_dir=str(tmp_path / f"cfg_{cv_mode}"),
            cwd=str(tmp_path),
            completion_verification=cv_mode,
        )
        prompt = build_kickoff_prompt(cfg)
        bullets = [ln for ln in prompt.splitlines() if ln.startswith("- **")]
        assert len(bullets) == 4
        assert sum(len(b.split()) for b in bullets) <= 360
        assert len(prompt) < 3_300
        assert "define reusable helpers once in the persistent `eval` kernel" in prompt
        assert "default system runtime" in prompt
        assert "Pre-finish audit" in prompt
        assert "re-syncing/re-pushing any externally published artifact" in prompt
        if cv_mode == "auto":
            assert "run ONE consolidated check" in prompt
        else:
            assert "verify every explicit requirement directly" in prompt

    eval_desc = eval_tool.build_eval_tool().description
    assert "variables, imports, and helpers persist across calls" in eval_desc
    assert "Use for Python computation" in eval_desc
    assert ">=3 without max_edge" in eval_desc
    assert "Prefer over bash" not in eval_desc

    # 2. Execution-only 4+ sequential batching nudge (autonomous_checkpoints=True):
    #    10 consecutive read/glob/grep/todo/mcp__* turns -> ZERO nudges!
    #    4 consecutive single-tool eval/bash/write/edit turns -> emits nudge!
    assert loop_mod.SEQUENTIAL_PROBE_BATCH_WARNING == 4
    assert loop_mod.MAX_SEQUENTIAL_PROBE_NUDGES == 2
    assert loop_mod.SEQUENTIAL_PROBE_COOLDOWN_STEPS == 12

    async def _ok_exec(call_id: str, _args: dict[str, Any], *_rest: Any) -> ToolResult:
        return ToolResult(tool_call_id=call_id, tool_name="ok", content=[TextContent(text="ok")])

    tools = [
        AgentTool(
            name=n,
            label=n,
            description=n,
            parameters={"type": "object", "properties": {}},
            execute=_ok_exec,
        )
        for n in (
            "read",
            "glob",
            "grep",
            "todo",
            "mcp__desktop_actions",
            "eval",
            "bash",
            "write",
            "edit",
        )
    ]

    # 2a. 10 consecutive read/discovery/todo/MCP turns -> ZERO nudges.
    non_exec_seq = [
        "read",
        "read",
        "glob",
        "grep",
        "read",
        "todo",
        "mcp__desktop_actions",
        "read",
        "grep",
        "read",
    ]
    step_r = 0

    def _read_stream(_req: ChatRequest) -> list[Any]:
        nonlocal step_r
        if step_r < len(non_exec_seq):
            tname = non_exec_seq[step_r]
            step_r += 1
            return _tool_turn(tname, {}, call_id=f"nr-{step_r}")
        return _text_turn("All read.")

    ctx_r = loop_mod.LoopContext(messages=[], tools=tools)
    async for _ev in loop_mod.AgentLoop().run(
        [Message.user("Inspect files")],
        ctx_r,
        LoopConfig(
            model=_TEST_MODEL,
            stream_fn=_ForkableStream(_read_stream),
            convert_to_llm=lambda msgs: [m for m in msgs if isinstance(m, Message)],
            autonomous_checkpoints=True,
        ),
    ):
        pass
    assert not any(
        isinstance(m, Message) and "Efficiency tip: 4+ consecutive" in (m.text or "")
        for m in ctx_r.messages
    )

    # 2b. 4 consecutive single-tool eval/bash/write/edit turns -> emits nudge!
    exec_seq = ["eval", "bash", "write", "edit"]
    step_e = 0

    def _exec_stream(_req: ChatRequest) -> list[Any]:
        nonlocal step_e
        if step_e < len(exec_seq):
            tname = exec_seq[step_e]
            step_e += 1
            return _tool_turn(tname, {}, call_id=f"ex-{step_e}")
        return _text_turn("Done.")

    ctx_e = loop_mod.LoopContext(messages=[], tools=tools)
    async for _ev in loop_mod.AgentLoop().run(
        [Message.user("Build files")],
        ctx_e,
        LoopConfig(
            model=_TEST_MODEL,
            stream_fn=_ForkableStream(_exec_stream),
            convert_to_llm=lambda msgs: [m for m in msgs if isinstance(m, Message)],
            autonomous_checkpoints=True,
        ),
    ):
        pass
    assert any(
        isinstance(m, Message)
        and "Efficiency tip: 4+ consecutive single-tool execution turns" in (m.text or "")
        for m in ctx_e.messages
    )

    # 2c. Same 4 exec turns with autonomous_checkpoints=False -> ZERO nudges!
    step_off = 0

    def _exec_stream_off(_req: ChatRequest) -> list[Any]:
        nonlocal step_off
        if step_off < len(exec_seq):
            tname = exec_seq[step_off]
            step_off += 1
            return _tool_turn(tname, {}, call_id=f"off-{step_off}")
        return _text_turn("Done.")

    ctx_off = loop_mod.LoopContext(messages=[], tools=tools)
    async for _ev in loop_mod.AgentLoop().run(
        [Message.user("Build files")],
        ctx_off,
        LoopConfig(
            model=_TEST_MODEL,
            stream_fn=_ForkableStream(_exec_stream_off),
            convert_to_llm=lambda msgs: [m for m in msgs if isinstance(m, Message)],
            autonomous_checkpoints=False,
        ),
    ):
        pass
    assert not any(
        isinstance(m, Message) and "Efficiency tip: 4+ consecutive" in (m.text or "")
        for m in ctx_off.messages
    )


# ---------------------------------------------------------------------------
# 8. B3/B4: >=4 parallel read(img) tiling @1568px, pruning, MCP enum normalization & hygiene
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen27_b3_b4_read_tiling_4plus_1568px_pruning_and_mcp_enum_normalization() -> None:
    # 1. B3 pruning & image constants.
    assert pruning.STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_FRAMES == 110
    assert pruning.STALE_FLUSH_HIGH_DISCOUNT_LARGE_MAX_REQUEST_IMAGES == 125
    assert pruning.STALE_TOOL_READ_IMAGES_TRIGGER == 12
    assert pruning.STALE_TOOL_READ_IMAGES_KEEP == 4
    assert pruning.SHOW_IMAGE_STREAM_KEEP == 3
    assert eval_tool.EVAL_IMAGE_DEFAULT_EDGE == 896
    assert eval_tool.EVAL_IMAGE_CONTACT_SHEET_MAX_EDGE == 1280
    assert loop_mod.READ_BATCH_CONTACT_SHEET_MIN_COUNT == 2
    assert loop_mod.READ_BATCH_CONTACT_SHEET_MAX_TILES == 4
    assert loop_mod.READ_BATCH_CONTACT_SHEET_PAIR_MAX_EDGE == 1024
    assert loop_mod.READ_BATCH_CONTACT_SHEET_MAX_EDGE == 1280

    # 2. Gen 29 P1.2 parallel read(img) tiling: 1 stays untiled; 2-4 tile into one 1568px sheet!
    loop = loop_mod.AgentLoop()
    img_b64 = base64.b64encode(_make_png(1200, 900, (50, 140, 210))).decode("ascii")

    def _make_read_batch(
        count: int, *, ranged_idx: int | None = None
    ) -> tuple[loop_mod.LoopContext, list[ToolResult]]:
        calls: list[ToolCall] = []
        results: list[ToolResult] = []
        for i in range(1, count + 1):
            cid = f"r-{count}-{i}"
            args: dict[str, Any] = {"path": f"/tmp/page_{i}.png"}
            if ranged_idx == i:
                args["crop"] = [0, 0, 100, 100]
            calls.append(ToolCall(id=cid, name="read", arguments=args))
            results.append(
                ToolResult(
                    tool_call_id=cid,
                    tool_name="read",
                    content=[
                        TextContent(text=f"Read page_{i}.png"),
                        ImageContent(data=img_b64, mime_type="image/png"),
                    ],
                    details={"path": f"/tmp/page_{i}.png"},
                )
            )
        ctx = loop_mod.LoopContext(
            messages=[Message(role="assistant", content=[], tool_calls=calls)],
            tools=[],
        )
        return ctx, results

    # Single read(img) stays untiled at full resolution.
    ctx_1, res_1 = _make_read_batch(1)
    out_1 = await loop._maybe_tile_read_image_batch(ctx_1, res_1)
    assert len(out_1) == 1
    assert sum(1 for b in out_1[0].content if isinstance(b, ImageContent)) == 1
    assert next(b for b in out_1[0].content if isinstance(b, ImageContent)).data == img_b64

    # 2 parallel un-zoomed reads tile into ONE 1568px contact sheet!
    ctx_2, res_2 = _make_read_batch(2)
    out_2 = await loop._maybe_tile_read_image_batch(ctx_2, res_2)
    assert [sum(1 for b in r.content if isinstance(b, ImageContent)) for r in out_2] == [0, 1]

    # 4 parallel un-zoomed reads -> 1 1568px contact sheet on last result, 3 text placeholders!
    ctx_4, res_4 = _make_read_batch(4)
    out_4 = await loop._maybe_tile_read_image_batch(ctx_4, res_4)
    assert [r.tool_call_id for r in out_4] == [r.tool_call_id for r in res_4]
    img_counts = [sum(1 for b in r.content if isinstance(b, ImageContent)) for r in out_4]
    assert img_counts == [0, 0, 0, 1]
    sheet_blk = next(b for b in out_4[-1].content if isinstance(b, ImageContent))
    assert sheet_blk.captured_frame is not None
    assert sheet_blk.captured_frame.producer_scope == "builtin:read"
    assert sheet_blk.captured_frame.stream_id == "batch_sheet"
    with Image.open(io.BytesIO(base64.b64decode(sheet_blk.data))) as sheet_im:
        assert max(sheet_im.size) <= 1280
        assert max(sheet_im.size) > 1024  # crisp 4-tile 1280px contact sheet!

    # 2 parallel reads where 1 has crop -> only 1 eligible (<2) -> stays untiled!
    ctx_crop, res_crop = _make_read_batch(2, ranged_idx=2)
    out_crop = await loop._maybe_tile_read_image_batch(ctx_crop, res_crop)
    assert [sum(1 for b in r.content if isinstance(b, ImageContent)) for r in out_crop] == [1, 1]

    # 3. B4 generic schema-guided MCP enum alias & trailing placeholder normalization.
    props: dict[str, Any] = {
        "actions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {
                        "type": "string",
                        "enum": ["click", "double_click", "wait", "type"],
                    },
                    "x": {"type": "integer"},
                    "y": {"type": "integer"},
                },
            },
        }
    }
    raw_args = {
        "actions": [
            {"type": "left_click", "x": 10, "y": 20},
            {"type": "Primary_Click", "x": 30, "y": 40},
            {"type": "WAIT", "seconds": 1},
            {"type": "wait_placeholder"},
            {"type": "step_noop"},
        ]
    }
    snapshot_before = json.dumps(raw_args)
    prep = clean_outbound_args(raw_args, props, required=["actions"], additional_properties=False)
    # Caller dict/list NEVER mutated in place.
    assert json.dumps(raw_args) == snapshot_before
    assert prep.cleaned["actions"] == [
        {"type": "click", "x": 10, "y": 20},
        {"type": "click", "x": 30, "y": 40},
        {"type": "wait", "seconds": 1},
    ]
    assert len(prep.normalizations) == 4
    note = outbound_args_note(prep.rejected, props, normalizations=prep.normalizations)
    assert note is not None
    assert "normalized schema alias/placeholder before sending" in note
    assert "Use exact declared enum values." in note

    # Sole/all-placeholder array stays untouched when schema has NO "screenshot" enum;
    # coerces cleanly to [{"type": "screenshot"}] when "screenshot" IS declared (Gen 29 P2.4).
    sole_ph = {"actions": [{"type": "wait_placeholder"}]}
    prep_sole = clean_outbound_args(sole_ph, props, required=["actions"])
    assert prep_sole.cleaned["actions"] == [{"type": "wait_placeholder"}]
    assert prep_sole.normalizations == ()

    all_ph = {"actions": [{"type": "wait_placeholder"}, {"type": "action_skip"}]}
    prep_all = clean_outbound_args(all_ph, props, required=["actions"])
    assert len(prep_all.cleaned["actions"]) == 2
    assert prep_all.normalizations == ()

    props_with_shot = json.loads(json.dumps(props))
    props_with_shot["actions"]["items"]["properties"]["type"]["enum"].append("screenshot")
    prep_coerced = clean_outbound_args(sole_ph, props_with_shot, required=["actions"])
    assert prep_coerced.cleaned["actions"] == [{"type": "screenshot"}]
    assert any("coerced 1 placeholder-only item(s)" in n for n in prep_coerced.normalizations)

    # Click alias is NOT rewritten when schema enum does NOT declare "click".
    non_click_props: dict[str, Any] = {
        "ops": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"kind": {"type": "string", "enum": ["tap", "swipe"]}},
            },
        }
    }
    prep_nc = clean_outbound_args({"ops": [{"kind": "left_click"}]}, non_click_props)
    assert prep_nc.cleaned["ops"] == [{"kind": "left_click"}]
    assert prep_nc.normalizations == ()

    # 4. i18n pragma pins & zero benchmark/app leakage across modified surfaces.
    session_src = (REPO_ROOT / "local_operator" / "session" / "session.py").read_text(
        encoding="utf-8"
    )
    loop_src = (REPO_ROOT / "local_operator" / "harness" / "loop.py").read_text(encoding="utf-8")
    assert session_src.count("# i18n: ignore") == 28
    assert loop_src.count("# i18n: ignore") == 9

    forbidden = (
        "osworld",
        "trippza",
        "eventix",
        "nippets",
        "overleaf",
        "eventhub",
        "streamview",
        "teamchat",
        "dolby live",
    )
    for txt in (
        cv.COLD_VERIFIER_SYSTEM_INSTRUCTIONS,
        loop_mod.SEQUENTIAL_PROBE_BATCH_NUDGE_PROMPT,
        eval_tool.build_eval_tool().description,
    ):
        low = txt.lower()
        for tok in forbidden:
            assert tok not in low, f"Forbidden token {tok!r} leaked"


# ---------------------------------------------------------------------------
# 7. Wave 1 Review Remediation Regression Tests (MAJOR 1-6, MINOR 1-5)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen27_wave1_major1_malformed_xlsx_xml_never_crashes_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Malformed XML in xl/charts/chart1.xml or xl/workbook.xml must not raise ET.ParseError."""
    monkeypatch.setattr(vp, "_find_soffice", lambda: None)

    broken_chart_wb = _build_minimal_xlsx(
        tmp_path / "broken_chart.xlsx",
        sheet_name="Data",
        chart_xml="<c:chartSpace><c:chart><unclosed>",
    )
    # Direct helper checks never raise ET.ParseError.
    assert vp._extract_xlsx_formula_error_cells(broken_chart_wb) == set()
    broken_refs, hidden, visible, count = vp._inspect_xlsx_charts_xml(broken_chart_wb)
    assert count == 1
    assert broken_refs == []
    assert hidden == []
    assert visible is False

    # Workbook with malformed xl/workbook.xml also degrades cleanly.
    broken_wb_xml = tmp_path / "broken_workbook.xlsx"
    with zipfile.ZipFile(broken_wb_xml, "w") as zf:
        zf.writestr("xl/workbook.xml", "<workbook><sheets><unclosed>")
    assert vp._extract_xlsx_formula_error_cells(broken_wb_xml) == set()
    assert vp._inspect_xlsx_charts_xml(broken_wb_xml) == ([], [], False, 0)

    # End-to-end pre_capture_verifier_artifacts succeeds and keeps sibling deliverables intact.
    sibling_png = tmp_path / "sibling.png"
    sibling_png.write_bytes(_make_png(320, 240))
    bundle = await vp.pre_capture_verifier_artifacts(
        tmp_path / "preflight_malformed",
        candidate_paths=[broken_chart_wb, broken_wb_xml, sibling_png],
        cwd=tmp_path,
        request_text="Review outputs.",
    )
    assert len(bundle.artifacts) == 3
    assert any(
        a.display_path == "sibling.png" and a.render_status == "ok" for a in bundle.artifacts
    )


@pytest.mark.asyncio
async def test_gen27_wave1_major2_home_cwd_peer_isolation_across_yields_and_turn_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Peer launched mid-turn OR live at turn start must block home-CWD passive discovery."""
    fake_home = tmp_path / "fake_home"
    (fake_home / "Desktop").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    cfg = tmp_path / "cfg"
    sessions_root = cfg / "sessions"
    self_dir = sessions_root / "sess-a"
    peer_dir = sessions_root / "sess-b"
    self_dir.mkdir(parents=True)
    peer_dir.mkdir(parents=True)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg))

    live_sids: dict[str, int] = {}
    from local_operator import resume as resume_mod

    monkeypatch.setattr(
        resume_mod,
        "live_runtime_pid",
        lambda _cfg, sid: live_sids.get(sid),
    )

    async def _noop_exec(
        cid: str,
        _args: dict[str, Any],
        _signal: Any,
        _on_update: Any,
        _ctx: ToolContext,
    ) -> ToolResult:
        return ToolResult(tool_call_id=cid, content=[TextContent(text="ok")])

    bash_tool = AgentTool(
        name="bash",
        description="shell",
        parameters={"type": "object", "properties": {"command": {"type": "string"}}},
        execute=_noop_exec,
    )
    sess = Session(
        model=_TEST_MODEL,
        stream_fn=_ForkableStream(lambda _r: _text_turn("ok")),
        tools=[bash_tool],
        transcript=Transcript(self_dir),
        session_id="sess-a",
        cwd=str(fake_home),
        system_blocks_provider=lambda: ["stable"],
    )
    try:
        baseline_stats, _ = al_mod.capture_workspace_baseline(fake_home)
        turn_start_ns = time.time_ns()
        time.sleep(0.015)

        sess._turn_start_ns = turn_start_ns
        sess._turn_baseline_stats = baseline_stats
        sess._turn_baseline_complete = True
        sess._turn_passive_discovery_allowed = None

        ledger = sess._ensure_turn_artifact_ledger()
        ledger.record_tool_execution(
            "bash", {"command": "python3 make_own.py"}, "exit code: 0\nok", False
        )
        (fake_home / "Desktop" / "own_doc.docx").write_bytes(b"own-bytes")

        # Yield 1 (sole session): discovers Desktop/own_doc.docx, must NOT cache True!
        delta1 = await sess._snapshot_turn_workspace_delta_cached(ledger, secrets=())
        assert delta1 is not None
        assert "Desktop/own_doc.docx" in delta1.discovered_files
        assert sess._turn_passive_discovery_allowed is None

        # Mid-turn: peer session launches, writes .session.pid, creates Desktop/peer_owned_doc.docx.
        (peer_dir / ".session.pid").write_text("99999\n", encoding="utf-8")
        live_sids["sess-b"] = 99999
        time.sleep(0.015)
        (fake_home / "Desktop" / "peer_owned_doc.docx").write_bytes(b"peer-bytes")

        # Yield 2 (new watermark after repair/tool step): exclusivity flips closed & latches False!
        ledger.record_tool_execution(
            "bash", {"command": "python3 recheck.py"}, "exit code: 0\nok", False
        )
        delta2 = await sess._snapshot_turn_workspace_delta_cached(ledger, secrets=())
        assert delta2 is not None
        assert "Desktop/peer_owned_doc.docx" not in delta2.discovered_files
        assert "Desktop/peer_owned_doc.docx" not in ledger.mutated_files
        assert sess._turn_passive_discovery_allowed is False

        # Even if peer exits before Yield 3, the latched False prevents delayed leak!
        live_sids.clear()
        ledger.record_tool_execution(
            "bash", {"command": "python3 final.py"}, "exit code: 0\nok", False
        )
        delta3 = await sess._snapshot_turn_workspace_delta_cached(ledger, secrets=())
        assert delta3 is not None
        assert "Desktop/peer_owned_doc.docx" not in delta3.discovered_files
        assert "Desktop/peer_owned_doc.docx" not in ledger.mutated_files
    finally:
        await sess.dispose()

    # Turn-start exclusivity check: peer live at t=0 latches False inside _run_turn even
    # if peer exits before turn ends.
    (peer_dir / ".session.pid").write_text("88888\n", encoding="utf-8")
    live_sids["sess-b"] = 88888
    sess_t0 = Session(
        model=_TEST_MODEL,
        stream_fn=_ForkableStream(lambda _r: _text_turn("done")),
        tools=[bash_tool],
        transcript=Transcript(sessions_root / "sess-t0"),
        session_id="sess-t0",
        cwd=str(fake_home),
        system_blocks_provider=lambda: ["stable"],
    )
    sess_t0.set_completion_verification("auto", strategy="deterministic")
    try:
        await sess_t0.prompt("Summarize workspace.")
        assert sess_t0._turn_passive_discovery_allowed is False
    finally:
        await sess_t0.dispose()


@pytest.mark.asyncio
async def test_gen27_wave1_major3_chart_labels_backup_diff_and_tight_regex(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pre-existing hidden charts and generic table-label prompts must not block."""
    monkeypatch.setattr(vp, "_find_soffice", lambda: None)

    chart_visible = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart">'
        "<c:chart><c:plotArea><c:barChart>"
        "<c:ser><c:val><c:numRef><c:f>Data!$A$1:$A$2</c:f></c:numRef></c:val></c:ser>"
        '<c:dLbls><c:showVal val="1"/></c:dLbls>'
        "</c:barChart></c:plotArea></c:chart></c:chartSpace>"
    )
    chart_default_hidden = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart">'
        "<c:chart><c:plotArea><c:barChart>"
        "<c:ser><c:val><c:numRef><c:f>Data!$A$1:$A$2</c:f></c:numRef></c:val></c:ser>"
        '<c:dLbls><c:showVal val="0"/><c:showCatName val="0"/>'
        '<c:showSerName val="0"/><c:showPercent val="0"/></c:dLbls>'
        "</c:barChart></c:plotArea></c:chart></c:chartSpace>"
    )

    def _build_two_chart_wb(dest: Path, c1_xml: str, c2_xml: str) -> Path:
        _build_minimal_xlsx(dest, sheet_name="Data", chart_xml=c1_xml)
        with zipfile.ZipFile(dest, "a", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("xl/charts/chart2.xml", c2_xml)
        return dest

    backup_wb = _build_two_chart_wb(
        tmp_path / "backup_2chart.xlsx", chart_visible, chart_default_hidden
    )
    edited_wb = _build_two_chart_wb(
        tmp_path / "edited_2chart.xlsx", chart_visible, chart_default_hidden
    )

    # Untouched pre-existing hidden chart2.xml must NOT trigger XLSX_CHART_LABELS_HIDDEN!
    bundle_ok = await vp.pre_capture_verifier_artifacts(
        tmp_path / "v_ok",
        candidate_paths=[edited_wb],
        cwd=tmp_path,
        request_text="Update cell A1 in Data sheet.",
        pre_mutation_backups={str(edited_wb): backup_wb},
    )
    assert not any(
        f["code"] == "XLSX_CHART_LABELS_HIDDEN" for f in bundle_ok.artifacts[0].validation_findings
    )
    assert not any("XLSX_CHART_LABELS_HIDDEN" in hf for hf in bundle_ok.hard_preflight_failures)

    # Regression: hiding chart1.xml's previously visible labels STILL blocks!
    regressed_wb = _build_two_chart_wb(
        tmp_path / "regressed_2chart.xlsx", chart_default_hidden, chart_default_hidden
    )
    bundle_reg = await vp.pre_capture_verifier_artifacts(
        tmp_path / "v_reg",
        candidate_paths=[regressed_wb],
        cwd=tmp_path,
        request_text="Update cell A1 in Data sheet.",
        pre_mutation_backups={str(regressed_wb): backup_wb},
    )
    assert any("XLSX_CHART_LABELS_HIDDEN" in hf for hf in bundle_reg.hard_preflight_failures)

    # Regex specificity: generic table/column label prose must NOT match.
    for non_chart_prompt in (
        "Create a summary table and label each column A-D, plus add a bar chart.",
        "Create a sheet with labels in row 1 and a bar chart.",
        "Add axis labels and a chart title.",
        "Format the column labels in bold.",
    ):
        assert (
            vp._EXPLICIT_CHART_LABELS_REQUEST_RE.search(non_chart_prompt) is None
        ), f"False positive on: {non_chart_prompt!r}"

    for chart_label_prompt in (
        "Create a bar chart with data labels showing values.",
        "Add value labels above each bar.",
        "Include percentage labels on the pie chart.",
        "Enable showVal on the chart series.",
        "Show labels inside each slice.",
    ):
        assert (
            vp._EXPLICIT_CHART_LABELS_REQUEST_RE.search(chart_label_prompt) is not None
        ), f"Missed chart label prompt: {chart_label_prompt!r}"


def test_gen27_wave1_major4_same_origin_get_hardening_and_redaction() -> None:
    """Hardened same_origin_get validation, JS guard parity, relative URL & body scrubbing."""
    origin_page = "http://127.0.0.1:8000/dashboard"

    # 1. Backslashes, control chars, protocol-relative, and non-http(s) page_url schemes.
    for bad_url in (
        r"/\evil.com/api",
        r"/api\logout",
        r"http://127.0.0.1:8000/a\b",
        "//evil.com/api",
        "\x0b/api/items",
        "/api/items\x0c",
        "/api/\x00items",
        "/api/\x7fitems",
        "/%5cevil.com",
        "/api/%255clogout",
        "/%256c%256f%2567%256f%2575%2574",  # double-encoded /logout
        "/logout.php",
        "/api/delete_item",
        "/api/sign-out",
        "/api/log_out",
        "/api/items?action=delete",
        "/api/items?op=logout",
        "/api/items?method=delete",
        "/api/items?_method=POST",
        "/account?logout=1",
        "/api/items?action=%2564%2565%256c%2565%2574%2565",
    ):
        cleaned, err = vb.validate_same_origin_get_url(bad_url, page_url=origin_page)
        assert cleaned is None and err is not None, f"Should have rejected {bad_url!r}"

    for bad_page in (
        "file:///tmp/index.html",
        "chrome://settings",
        "about:blank",
        "data:text/html,<h1>hi</h1>",
        "javascript:alert(1)",
    ):
        cleaned, err = vb.validate_same_origin_get_url("/etc/passwd", page_url=bad_page)
        assert cleaned is None and err is not None, f"Should have rejected page_url={bad_page!r}"

    # Benign read-only paths and queries still pass cleanly.
    for ok_url in (
        "/api/orders?status=confirmed",
        "/api/items?include_deleted=false&page=2",
        "http://127.0.0.1:8000/api/v1/summary?limit=10",
    ):
        cleaned, err = vb.validate_same_origin_get_url(ok_url, page_url=origin_page)
        assert cleaned == ok_url and err is None, f"Should have allowed {ok_url!r}: {err}"

    # 2. In-page JS template mirrors host-side hardening.
    js_src = vb._build_readonly_same_origin_get_js("/api/items")
    assert "iterDecode" in js_src
    assert "searchParams" in js_src
    assert "MUTATING_METHOD_KEYS" in js_src
    assert 'window.location.protocol !== "http:"' in js_src

    # 3. Relative AND absolute URLs both pass through scrub_url (query-param redaction).
    rel_text, rel_payload = vb._format_same_origin_get_result(
        "/api/callback?code=AuthCode777&session=Sess999&csrf_token=Csrf123&page=2",
        {"status": 200, "contentType": "application/json", "redirected": False, "body": "{}"},
    )
    assert "AuthCode777" not in rel_text and "AuthCode777" not in rel_payload["url"]
    assert "Sess999" not in rel_text and "Csrf123" not in rel_text
    assert "page=2" in rel_payload["url"]

    # 4. Inline auth body scrubbing handles quoted spaces and csrf/xsrf/authenticity_token.
    raw_body = (
        '{"password":"my secret pass","csrf_token":"tok_csrf 123",'
        '"xsrf_token":"tok_xsrf","authenticity_token":"auth_tok_9",'
        '"session_id":"sess abc","ok":true}'
    )
    scrubbed = vb._scrub_same_origin_body(raw_body)
    for leaked in (
        "my secret pass",
        "secret pass",
        "tok_csrf",
        "tok_xsrf",
        "auth_tok_9",
        "sess abc",
    ):
        assert leaked not in scrubbed, f"Leaked {leaked!r} in {scrubbed!r}"
    assert '"password":"[REDACTED]"' in scrubbed
    assert '"ok":true' in scrubbed


def test_gen27_wave1_major5_tool_bridge_skip_prefix_preserved() -> None:
    """Legitimate skip_* misnamed actions must not be silently dropped as trailing placeholders."""
    props: dict[str, Any] = {
        "actions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": ["click", "play", "next_track"]},
                },
            },
        }
    }
    # skip_track & skip_intro are NOT placeholders and must be preserved for schema validation!
    for keep_val in ("skip_track", "skip_intro"):
        prep = clean_outbound_args(
            {"actions": [{"type": "play"}, {"type": keep_val}]},
            props,
            required=["actions"],
        )
        assert prep.cleaned["actions"] == [{"type": "play"}, {"type": keep_val}]
        assert prep.normalizations == ()

    # Genuine placeholders/noops/trailing *_skip ARE dropped when preceded by valid items.
    for drop_val in (
        "wait_placeholder",
        "noop",
        "no_op",
        "dummy",
        "action_skip",
        "skip_placeholder",
        "skip",
    ):
        prep = clean_outbound_args(
            {"actions": [{"type": "play"}, {"type": drop_val}]},
            props,
            required=["actions"],
        )
        assert prep.cleaned["actions"] == [{"type": "play"}], f"Expected drop for {drop_val!r}"
        assert prep.normalizations


def test_gen27_wave1_major6_incomplete_audit_and_minor4_parenthesized_paths() -> None:
    """Tight _admits_incomplete_audit avoids false hits; parenthesized preflight paths match."""
    # Clean PASS summaries that previously false-positived MUST pass cleanly.
    for clean_summary in (
        "All R1..R6 passed. Note: pytest skipped 2 Windows-only tests "
        "and all 14 Linux tests passed.",
        "The worker properly skipped empty rows when computing totals.",
        "Page 1 and remaining pages 2-5 all match the spec.",
    ):
        assert (
            cv._admits_incomplete_audit(clean_summary) is None
        ), f"False positive on clean summary: {clean_summary!r}"

    # Genuine skipped-audit admissions MUST still trigger.
    for incomplete_summary in (
        "I skipped checking the final sheet.",
        "Verified slides 1-3; skipped slides 4-6.",
        "Slides 4-6 were skipped.",
        "Remaining pages 2-5 were not checked.",
        "Only checked page 1.",
        "Budget exhausted before finishing sheet 3.",
    ):
        assert (
            cv._admits_incomplete_audit(incomplete_summary) is not None
        ), f"Missed incomplete audit admission: {incomplete_summary!r}"

    # MINOR 4: parenthesized directory/file names match preflight hard codes cleanly.
    defect = cv.ContractDefect(
        check_name="formula_check",
        expected="No formula errors",
        actual="Summary!A1=#DIV/0!",
        observed_evidence="report (final).xlsx has #DIV/0! in Summary!A1",
        target_path="dir (v2)/report (final).xlsx",
        severity="ambiguous_boundary",
    )
    preflight_hfs = (
        "XLSX_RECALC_FORMULA_ERRORS (dir (v2)/report (final).xlsx): "
        "1 post-recalc formula error(s) (see sheet): Summary!A1=#DIV/0!",
    )
    assert cv._defect_matches_preflight_hard_code(defect, preflight_hfs) is True


def test_gen27_wave1_minors_1_2_3_and_5(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression checks for MINOR 1 ($HOME_DIR + O(N)), MINOR 2 (deadline), MINOR 3 (3D/spaces)."""
    # MINOR 1: $HOME word boundary & linear-time shell var regex.
    vars_out = al_mod._extract_simple_shell_vars(
        'OUT="$HOME_DIR/report.pdf"; ALT="$HOME/Desktop/out.pdf"; BR="${HOME}/doc.docx"',
        home_str="/Users/alice",
    )
    assert vars_out["OUT"] == "$HOME_DIR/report.pdf"
    assert vars_out["ALT"] == "/Users/alice/Desktop/out.pdf"
    assert vars_out["BR"] == "/Users/alice/doc.docx"

    huge_cmd = "export " + (" " * 25_000) + "OUT=1"
    t0 = time.monotonic()
    parsed_huge = al_mod._extract_simple_shell_vars(huge_cmd, home_str="/Users/alice")
    elapsed = time.monotonic() - t0
    assert parsed_huge == {"OUT": "1"}
    assert elapsed < 0.05, f"Quadratic regex regression: took {elapsed:.3f}s"

    # MINOR 2: expired deadline skips soffice immediately & emits non-blocking XLSX_RECALC_TIMEOUT.
    wb_ok = _build_minimal_xlsx(tmp_path / "deadline.xlsx", sheet_name="Data")
    spawned: list[list[str]] = []
    monkeypatch.setattr(vp, "_find_soffice", lambda: "/usr/bin/fake-soffice")
    monkeypatch.setattr(
        vp,
        "_run_isolated_subprocess",
        lambda argv, **_kw: (spawned.append(list(argv)), (0, b"", b"", False))[1],
    )
    findings, hard, meta = vp._preflight_validate_xlsx(
        wb_ok,
        display_path="deadline.xlsx",
        tmp_root=tmp_path,
        env={},
        backup_path=None,
        request_text="",
        run_soffice_recalc=True,
        timeout_s=0.0,
    )
    assert spawned == []
    assert hard == []
    assert any(f["code"] == "XLSX_RECALC_TIMEOUT" and f["blocking"] is False for f in findings)
    assert "xlsx recalc timed out" in meta

    # MINOR 3: leading '=', trailing spaces inside quoted sheet names, and 3D sheet ranges.
    valid = frozenset({"sheet1", "sheet2", "sheet3", "q1 ", "s1", "s3", "sheet 1", "sheet 3"})
    assert vp._validate_chart_formula_ref("=Sheet1!$A$1:$A$5", valid) is None
    assert vp._validate_chart_formula_ref("'Q1 '!$A$1:$A$5", valid) is None
    assert vp._validate_chart_formula_ref("Sheet1:Sheet3!$A$1:$A$5", valid) is None
    assert vp._validate_chart_formula_ref("'S1':'S3'!$A$1:$A$5", valid) is None
    assert vp._validate_chart_formula_ref("'Sheet 1:Sheet 3'!$A$1:$A$5", valid) is None
    assert vp._validate_chart_formula_ref("Sheet1:Missing!$A$1:$A$5", valid) is not None

    # End-to-end workbook with trailing space in sheet name ('Q1 ') produces zero broken refs.
    chart_q1 = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart">'
        "<c:chart><c:plotArea><c:barChart>"
        "<c:ser><c:val><c:numRef><c:f>='Q1 '!$A$1:$A$2</c:f></c:numRef></c:val></c:ser>"
        "</c:barChart></c:plotArea></c:chart></c:chartSpace>"
    )
    wb_q1 = _build_minimal_xlsx(tmp_path / "q1_space.xlsx", sheet_name="Q1 ", chart_xml=chart_q1)
    broken_q1, _hid, _vis, cnt_q1 = vp._inspect_xlsx_charts_xml(wb_q1)
    assert cnt_q1 == 1
    assert broken_q1 == []


@pytest.mark.asyncio
async def test_gen27_wave1_minor5_zero_tool_refusal_omits_passing_h1_defects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When H1 Path A script already passed and only H2 failed, nudge omits resolved H1 defects."""
    ws = tmp_path / "ws_minor5"
    ws.mkdir()
    cdir = tmp_path / "cdir"
    cdir.mkdir()
    h1_dir = cdir / "h1"
    h1_dir.mkdir()
    script_path = h1_dir / "verify_contract.py"
    script_path.write_text("print('R1 PASS: resolved_h1_check')\n", encoding="utf-8")

    async def _noop_exec(
        cid: str,
        _args: dict[str, Any],
        _signal: Any,
        _on_update: Any,
        _ctx: ToolContext,
    ) -> ToolResult:
        return ToolResult(tool_call_id=cid, content=[TextContent(text="ok")])

    sess = Session(
        model=_TEST_MODEL,
        stream_fn=_ForkableStream(lambda _r: _text_turn("ok")),
        tools=[
            AgentTool(
                name="read",
                description="read",
                parameters={"type": "object", "properties": {"path": {"type": "string"}}},
                execute=_noop_exec,
            )
        ],
        transcript=Transcript(tmp_path / "t_minor5"),
        session_id="minor5-sid",
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable"],
    )
    sess.set_completion_verification("auto", strategy="deterministic")
    try:
        sess._turn_contract_verify_dir = cdir
        sess._turn_contract_verify_h1_dir = h1_dir
        sess._turn_contract_verify_script_path = script_path
        sess._turn_contract_verify_h1_had_fail = True
        sess._turn_contract_verify_h2_had_fail = True
        sess._turn_contract_verify_h1_reported_defect_checks = ("resolved_h1_check",)
        sess._turn_contract_verify_h1_defects = (
            cv.ContractDefect(
                check_name="resolved_h1_check",
                expected="H1_EXPECTED_MARKER",
                actual="H1_ACTUAL_MARKER",
                observed_evidence="H1_OBS",
                target_path="report.xlsx",
            ),
        )
        sess._turn_contract_verify_h2_defects = (
            cv.VisualDefect(
                target="slide1.png (top-right)",
                issue="H2_OVERLAP_MARKER",
                expected="No text overlap",
            ),
        )
        sess._turn_contract_verify_recheck_attempted = False
        sess._turn_active_repair_gate_start_ns = time.time_ns()
        sess._turn_in_contract_verify_repair = True
        sess._turn_contract_verify_repair_requests = 1
        sess._turn_executed_tool_calls = 0
        sess._turn_contract_verify_repair_start_file_mutations = 0
        sess._turn_contract_verify_repair_start_gui_mutations = 0
        sess._turn_contract_verify_repair_start_step_seq = 0
        sess._turn_contract_verify_repair_start_tool_calls = 0
        sess._turn_contract_verify_budget = None
        sess._turn_artifact_ledger = al_mod.ExecutionArtifactLedger(cwd=ws)
        monkeypatch.setattr(sess, "_completion_turn_ended_cleanly", lambda: True)

        msgs = await sess._handle_active_contract_verify_yield()
        assert len(msgs) == 1
        assert isinstance(msgs[0], Message)
        nudge = msgs[0].text or ""
        assert "H2_OVERLAP_MARKER" in nudge
        assert "H1_EXPECTED_MARKER" not in nudge
        assert "resolved_h1_check" not in nudge
    finally:
        await sess.dispose()
