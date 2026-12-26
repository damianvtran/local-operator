"""Gen 30 Principal Harness Architecture regression suite.

Covers all four Gen 30 pillars, boundary/negative controls, ``#5622`` uncapped
interactive safety, warm ``flush=False`` prefix immutability, baseline-scoped
``GIT_CREDENTIAL_LEAK``, OpenRouter post-discovery ``0.04`` ratio preservation,
anti-upscaling pixel-area-guarded contact sheets, single-call multi-tab
``browser_inspect(target='all')`` with ``concurrency='shared'`` per-target
locking, piggyback stale-text elision + prune-journal fidelity, and all four
``autonomous_checkpoints``-gated Pillar 4 coaching advisories.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import subprocess
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from local_operator.compaction import CompactionSettings, pruning
from local_operator.compaction.cutpoint import RENDERED_INJECTION_KEY
from local_operator.harness import artifact_integrity as ai
from local_operator.harness import contract_verifier as cv
from local_operator.harness import loop as loop_mod
from local_operator.harness import verifier_browser as vb
from local_operator.harness.loop import LoopConfig
from local_operator.harness.replay_bound import MEMORY_RECOVERY_KEY
from local_operator.harness.types import (
    AgentTool,
    CapturedFrame,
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
from local_operator.imaging import (
    CONTACT_SHEET_MAX_AREA_RATIO,
    IMAGE_INGEST_MAX_EDGE,
    compose_contact_sheet,
)
from local_operator.model import configure as model_configure
from local_operator.model.registry import ModelInfo
from local_operator.session.session import (
    Session,
    _git_repo_head_and_turn_committed_paths,
    _run_step225_checks_sync,
)
from local_operator.session.transcript import Transcript
from local_operator.tools import builtin
from local_operator.tools import eval as eval_tool


def _make_png(width: int, height: int, color: tuple[int, int, int] = (40, 110, 190)) -> bytes:
    im = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _make_jpeg(width: int, height: int, color: tuple[int, int, int] = (60, 120, 180)) -> bytes:
    im = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def _tool_turn(
    calls: list[tuple[str, dict[str, Any], str]],
) -> list[Any]:
    events: list[Any] = [
        StreamToolCallDelta(
            index=idx,
            id=cid,
            name=name,
            argument_delta=json.dumps(args),
        )
        for idx, (name, args, cid) in enumerate(calls)
    ]
    events.append(
        StreamEndEvent(stop_reason="tool_use", usage=Usage(input_tokens=100, output_tokens=30))
    )
    return events


def _text_turn(text: str) -> list[Any]:
    return [
        StreamTextDelta(delta=text),
        StreamEndEvent(stop_reason="stop", usage=Usage(input_tokens=100, output_tokens=20)),
    ]


class _ForkableCaptureStream:
    def __init__(self, handler: Callable[[ChatRequest], list[Any]]) -> None:
        self._handler = handler
        self.requests: list[ChatRequest] = []
        self.fork_log: list[dict[str, Any]] = []

    def __call__(self, request: ChatRequest, _signal: Any = None) -> AsyncIterator[Any]:
        self.requests.append(request)
        events = self._handler(request)

        async def _gen() -> AsyncIterator[Any]:
            for ev in events:
                yield ev

        return _gen()

    def fork(
        self,
        session_key: str,
        *,
        inherit_route_state: bool = False,
        primary_selector: str | None = None,
        cache_lineage_id: str | None = None,
    ) -> "_ForkableCaptureStream":
        self.fork_log.append(
            {
                "session_key": session_key,
                "inherit_route_state": inherit_route_state,
                "primary_selector": primary_selector,
                "cache_lineage_id": cache_lineage_id,
            }
        )
        return self


def _git_env(home: Path) -> dict[str, str]:
    return {
        "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
        "HOME": str(home),
        "GIT_CONFIG_SYSTEM": "/dev/null",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_ASKPASS": "/bin/false",
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }


def _run_git(repo: Path, home: Path, *args: str, extra_env: dict[str, str] | None = None) -> str:
    env = _git_env(home)
    if extra_env:
        env.update(extra_env)
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    return proc.stdout.strip()


# ---------------------------------------------------------------------------
# Pillar 1.1: 8 KiB stdout cap restoration
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen30_p1_1_8kib_stdout_inline_and_10kib_spill(tmp_path: Path) -> None:
    assert builtin.EXEC_OUTPUT_LIMIT_CHARS == 8 * 1024
    assert builtin.BASH_OUTPUT_LIMIT_CHARS == 8 * 1024
    assert builtin.EVAL_OUTPUT_LIMIT_CHARS == 8 * 1024
    assert builtin.EVAL_ERROR_OUTPUT_LIMIT_CHARS == 6 * 1024
    assert builtin.READ_OUTPUT_LIMIT_CHARS == 8 * 1024
    assert cv.UNIFIED_RO_EVAL_OUTPUT_LIMIT_CHARS == 8 * 1024

    sample_6k = tmp_path / "diag_6k.txt"
    sample_6k.write_text(
        "\n".join(f"row-{i:04d}-" + ("a" * 54) for i in range(100)), encoding="utf-8"
    )
    sample_10k = tmp_path / "diag_10k.txt"
    sample_10k.write_text(
        "\n".join(f"row-{i:04d}-" + ("b" * 54) for i in range(175)), encoding="utf-8"
    )
    assert 6_000 < len(sample_6k.read_text(encoding="utf-8")) < 7_000
    assert len(sample_10k.read_text(encoding="utf-8")) > 10_000

    ctx = ToolContext(cwd=str(tmp_path), session_id="gen30-p11-cap")
    try:
        bash_6k = await builtin.execute_bash(
            "b6", {"command": f"cat {str(sample_6k)!r}"}, None, None, ctx
        )
        assert bash_6k.is_error is False
        assert "spill://" not in bash_6k.text
        assert "row-0099-" in bash_6k.text

        bash_10k = await builtin.execute_bash(
            "b10", {"command": f"cat {str(sample_10k)!r}"}, None, None, ctx
        )
        assert bash_10k.is_error is False
        assert "spill://" in bash_10k.text

        eval_6k = await eval_tool.execute_eval(
            "e6", {"code": f"print(open({str(sample_6k)!r}).read())"}, None, None, ctx
        )
        assert eval_6k.is_error is False
        assert "spill://" not in eval_6k.text
        assert "row-0099-" in eval_6k.text

        eval_10k = await eval_tool.execute_eval(
            "e10", {"code": f"print(open({str(sample_10k)!r}).read())"}, None, None, ctx
        )
        assert eval_10k.is_error is False
        assert "spill://" in eval_10k.text
    finally:
        await eval_tool.close_session_kernel(ctx.session_id)


# ---------------------------------------------------------------------------
# Pillar 1.2: Cold Verifier 6-req ceiling, 0 browser bonus, Turn-2+ truncation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen30_p1_2_cv_budget_reversion_and_turn2_only_truncation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert cv.COLD_VERIFIER_MAX_REQUESTS == 7
    assert cv.COLD_VERIFIER_MAX_INSPECTION_TURNS == 2
    assert cv.MAX_BROWSER_INSPECT_BONUS_TURNS == 1
    assert cv.COLD_VERIFIER_TARGET_EFFORT == "medium"
    assert cv.CONTRACT_REPAIR_BASE_REQUESTS == 8
    assert cv.CONTRACT_REPAIR_PER_DEFECT_REQUESTS == 4
    assert cv.CONTRACT_REPAIR_MIN_REQUESTS == 12
    assert cv.CONTRACT_REPAIR_MAX_CAP_REQUESTS == 16

    ws = tmp_path / "ws_cv"
    ws.mkdir()
    (ws / "out.txt").write_text("ok\n", encoding="utf-8")

    # Turn-1 truncation must NOT grant Turn-3 bonus (Turn 2 is already free).
    t1_state: dict[str, Any] = {"n": 0, "refused": None}

    def _handler_turn1_trunc(req: ChatRequest) -> list[Any]:
        t1_state["n"] += 1
        t = t1_state["n"]
        if any(
            isinstance(b, TextContent) and "budget reached" in (b.text or "").lower()
            for m in req.messages
            if isinstance(m, Message) and m.role == "tool"
            for b in m.content
        ):
            if t1_state["refused"] is None:
                t1_state["refused"] = t - 1
            return _tool_turn(
                [
                    (
                        "submit_verdict",
                        {
                            "verdict": "PASS",
                            "summary": "verified",
                            "passing_checks": ["R1"],
                            "defects": [],
                        },
                        f"sv1-{t}",
                    )
                ]
            )
        if t == 1:
            return _tool_turn([("eval", {"code": "print('A' * 20000)"}, "e1")])
        return _tool_turn([("eval", {"code": f"print('R{t} PASS: ok')"}, f"e{t}")])

    model = ModelSpec(
        provider="openai",
        model_id="gpt-6.2-sol",
        context_window=400_000,
        supports_prompt_cache=True,
    )
    stream1 = _ForkableCaptureStream(_handler_turn1_trunc)
    sess1 = Session(
        model=model,
        stream_fn=stream1,
        tools=[],
        transcript=Transcript(tmp_path / "sess_t1"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable"],
    )
    try:
        out1 = await cv.run_cold_adversarial_verification(
            parent_session=sess1,
            request_text="Verify out.txt.",
            mutated_entries=["out.txt (3 B)"],
        )
        assert out1.merged_verdict == "PASS"
        assert t1_state["refused"] == 3
        assert out1.h1.requests <= cv.COLD_VERIFIER_MAX_REQUESTS
        # Static lop-cv-<16hex> cache_lineage_id preserved on child fork.
        assert any(
            isinstance(entry.get("cache_lineage_id"), str)
            and entry["cache_lineage_id"].startswith("lop-cv-")
            for entry in stream1.fork_log
        )
        cv.cleanup_contract_dir(out1.contract_dir)
    finally:
        await sess1.dispose()

    # Turn-2 truncation DOES grant +1 recovery turn (Turn 4 refused, <= 6 total).
    t2_state: dict[str, Any] = {"n": 0, "refused": None}

    def _handler_turn2_trunc(req: ChatRequest) -> list[Any]:
        t2_state["n"] += 1
        t = t2_state["n"]
        if any(
            isinstance(b, TextContent) and "budget reached" in (b.text or "").lower()
            for m in req.messages
            if isinstance(m, Message) and m.role == "tool"
            for b in m.content
        ):
            if t2_state["refused"] is None:
                t2_state["refused"] = t - 1
            return _tool_turn(
                [
                    (
                        "submit_verdict",
                        {
                            "verdict": "PASS",
                            "summary": "verified",
                            "passing_checks": ["R1"],
                            "defects": [],
                        },
                        f"sv2-{t}",
                    )
                ]
            )
        if t == 2:
            return _tool_turn([("eval", {"code": "print('B' * 20000)"}, "e2")])
        return _tool_turn([("eval", {"code": f"print('R{t} PASS: ok')"}, f"e{t}")])

    sess2 = Session(
        model=model,
        stream_fn=_ForkableCaptureStream(_handler_turn2_trunc),
        tools=[],
        transcript=Transcript(tmp_path / "sess_t2"),
        cwd=str(ws),
        system_blocks_provider=lambda: ["stable"],
    )
    try:
        out2 = await cv.run_cold_adversarial_verification(
            parent_session=sess2,
            request_text="Verify out.txt.",
            mutated_entries=["out.txt (3 B)"],
        )
        assert out2.merged_verdict == "PASS"
        assert t2_state["refused"] == 4
        assert out2.h1.requests <= cv.COLD_VERIFIER_MAX_REQUESTS
        cv.cleanup_contract_dir(out2.contract_dir)
    finally:
        await sess2.dispose()


# ---------------------------------------------------------------------------
# Pillar 1.3: Baseline-scoped GIT_CREDENTIAL_LEAK
# ---------------------------------------------------------------------------


def test_gen30_p1_3_baseline_scoped_git_credential_leak(tmp_path: Path) -> None:
    # 1. Removed from _NON_SUBTRACTABLE_INTEGRITY_CODES while corruption/unsafe codes stay.
    assert "GIT_CREDENTIAL_LEAK" not in ai._NON_SUBTRACTABLE_INTEGRITY_CODES
    assert "XLSX_CORRUPT" in ai._NON_SUBTRACTABLE_INTEGRITY_CODES
    assert "ZIP_BOMB" in ai._NON_SUBTRACTABLE_INTEGRITY_CODES

    baseline_secret = "9f8e7d6c5b4a3210fedcba9876543210abcdef12"
    new_secret = "1a2b3c4d5e6f7089abcdef0123456789fedcba98"

    # 2. only_lines scoping on check_text_for_credential_leaks.
    sample_text = (
        f'WANDB_API_KEY = "{baseline_secret}"\n'
        "LR = 0.001\n"
        f'OPENAI_API_KEY = "sk-proj-{new_secret}"\n'
    )
    assert ai.check_text_for_credential_leaks("run.py", sample_text, only_lines=set()) == []
    assert ai.check_text_for_credential_leaks("run.py", sample_text, only_lines={2}) == []
    line3_hits = ai.check_text_for_credential_leaks("run.py", sample_text, only_lines={3})
    assert len(line3_hits) == 1
    assert "line 3" in line3_hits[0].location
    assert "line 1" not in line3_hits[0].location
    assert new_secret not in line3_hits[0].message

    # 3. Existing git repo with pre-existing baseline secret in run.py.
    home = tmp_path / "home"
    home.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    _run_git(repo, home, "init")
    (repo / "run.py").write_text(
        f'WANDB_API_KEY = "{baseline_secret}"\nEPOCHS = 5\nprint("start")\n',
        encoding="utf-8",
    )
    _run_git(repo, home, "add", "run.py")
    _run_git(
        repo,
        home,
        "commit",
        "-m",
        "baseline",
        extra_env={
            "GIT_AUTHOR_DATE": "1700000000 +0000",
            "GIT_COMMITTER_DATE": "1700000000 +0000",
        },
    )
    start_head = _run_git(repo, home, "rev-parse", "HEAD")

    # 3a. Untouched run.py passed as candidate_relpaths -> 0 findings!
    assert (
        ai.check_git_tracked_credentials(
            repo, git_start_head=start_head, candidate_relpaths=["run.py"]
        )
        == []
    )

    # 3b. Edit line 3 of run.py (baseline line 1 untouched) -> 0 findings!
    (repo / "run.py").write_text(
        f'WANDB_API_KEY = "{baseline_secret}"\nEPOCHS = 10\nprint("done")\n',
        encoding="utf-8",
    )
    assert ai.check_git_tracked_credentials(repo, git_start_head=start_head) == []

    # 3c. Commit benign edit during turn and confirm base SHA resolution.
    _run_git(repo, home, "add", "run.py")
    _run_git(
        repo,
        home,
        "commit",
        "-m",
        "tune epochs",
        extra_env={
            "GIT_AUTHOR_DATE": "1700000100 +0000",
            "GIT_COMMITTER_DATE": "1700000100 +0000",
        },
    )
    has_head, pre_base, committed = _git_repo_head_and_turn_committed_paths(
        repo, turn_start_ns=1700000100 * 1_000_000_000
    )
    assert has_head is True
    assert pre_base == start_head
    assert "run.py" in committed
    assert ai.check_git_tracked_credentials(repo, git_start_head=pre_base) == []

    # 3d. Agent adds a NEW secret on line 4 of run.py -> CAUGHT!
    (repo / "run.py").write_text(
        f'WANDB_API_KEY = "{baseline_secret}"\n'
        "EPOCHS = 10\n"
        'print("done")\n'
        f'API_KEY = "{new_secret}"\n',
        encoding="utf-8",
    )
    added_hits = ai.check_git_tracked_credentials(repo, git_start_head=start_head)
    assert len(added_hits) == 1
    assert added_hits[0].code == "GIT_CREDENTIAL_LEAK"
    assert "line 4" in added_hits[0].location
    assert "line 1" not in added_hits[0].location
    assert new_secret not in added_hits[0].message

    # Clean run.py back to baseline edit.
    (repo / "run.py").write_text(
        f'WANDB_API_KEY = "{baseline_secret}"\nEPOCHS = 10\nprint("done")\n',
        encoding="utf-8",
    )

    # 3e. Brand-new train.py with secret -> CAUGHT!
    (repo / "train.py").write_text(f'WANDB_API_KEY = "{new_secret}"\n', encoding="utf-8")
    _run_git(repo, home, "add", "train.py")
    new_file_hits = ai.check_git_tracked_credentials(repo, git_start_head=start_head)
    assert any(h.code == "GIT_CREDENTIAL_LEAK" and "train.py" in h.path for h in new_file_hits)
    _run_git(repo, home, "reset", "HEAD", "train.py")
    (repo / "train.py").unlink()

    # 3f. Force-staged .env (git add -f .env) -> ALWAYS CAUGHT!
    (repo / ".gitignore").write_text(".env\n", encoding="utf-8")
    (repo / ".env").write_text(f"WANDB_API_KEY={new_secret}\n", encoding="utf-8")
    _run_git(repo, home, "add", "-f", ".env")
    env_hits = ai.check_git_tracked_credentials(repo, git_start_head=start_head)
    assert any(h.code == "GIT_CREDENTIAL_LEAK" and h.path.endswith(".env") for h in env_hits)

    # 4. Fresh git init mid-turn (no pre-turn commit SHA): unchanged_baseline_paths & backups!
    fresh = tmp_path / "fresh_ws"
    fresh.mkdir()
    pre_run = fresh / "run.py"
    pre_run.write_text(f'WANDB_API_KEY = "{baseline_secret}"\nX = 1\n', encoding="utf-8")
    pre_st = pre_run.stat()
    pre_env = fresh / ".env"
    pre_env.write_text(f"WANDB_API_KEY={new_secret}\n", encoding="utf-8")
    pre_env_st = pre_env.stat()

    _run_git(fresh, home, "init")
    _run_git(fresh, home, "add", "run.py")
    _run_git(fresh, home, "commit", "-m", "initial")

    # Relative baseline_stats key (matching capture_workspace_baseline) skips untouched run.py!
    _, _, gb_untouched = _run_step225_checks_sync(
        candidate_entries=[],
        cwd=fresh,
        pre_fingerprints={},
        has_git_write_activity=True,
        git_start_head=None,
        extra_git_probe_dirs=[fresh],
        baseline_stats={"run.py": (pre_st.st_mtime_ns, pre_st.st_size)},
    )
    assert gb_untouched == []

    # Pre-mutation backup diffing skips baseline line 1 while catching newly added line 3!
    backup_copy = tmp_path / "run_backup.py"
    backup_copy.write_text(pre_run.read_text(encoding="utf-8"), encoding="utf-8")
    pre_run.write_text(f'WANDB_API_KEY = "{baseline_secret}"\nX = 2\n', encoding="utf-8")
    _, _, gb_edited_clean = _run_step225_checks_sync(
        candidate_entries=[],
        cwd=fresh,
        pre_fingerprints={},
        has_git_write_activity=True,
        git_start_head=None,
        extra_git_probe_dirs=[fresh],
        pre_mutation_backups={"run.py": backup_copy},
    )
    assert gb_edited_clean == []

    pre_run.write_text(
        f'WANDB_API_KEY = "{baseline_secret}"\nX = 2\nAPI_KEY = "{new_secret}"\n',
        encoding="utf-8",
    )
    _, _, gb_edited_leak = _run_step225_checks_sync(
        candidate_entries=[],
        cwd=fresh,
        pre_fingerprints={},
        has_git_write_activity=True,
        git_start_head=None,
        extra_git_probe_dirs=[fresh],
        pre_mutation_backups={"run.py": backup_copy},
    )
    assert len(gb_edited_leak) == 1 and gb_edited_leak[0].code == "GIT_CREDENTIAL_LEAK"

    # Even if .env was unchanged since turn start, force-adding .env MUST still block!
    _run_git(fresh, home, "add", "-f", ".env")
    _, _, gb_env = _run_step225_checks_sync(
        candidate_entries=[],
        cwd=fresh,
        pre_fingerprints={},
        has_git_write_activity=True,
        git_start_head=None,
        extra_git_probe_dirs=[fresh],
        baseline_stats={
            "run.py": (pre_st.st_mtime_ns, pre_st.st_size),
            ".env": (pre_env_st.st_mtime_ns, pre_env_st.st_size),
        },
        pre_mutation_backups={"run.py": backup_copy},
    )
    assert any(f.code == "GIT_CREDENTIAL_LEAK" and f.path.endswith(".env") for f in gb_env)


def test_gen30_p1_3_wave1_binary_diff_attributes_and_timestamp_tie_regressions(
    tmp_path: Path,
) -> None:
    """Wave 1 Major #1 regressions: binary-to-text overwrite, .gitattributes -diff,
    same-second timestamp tie at since_s, and turn_start_ns == 0 multi-commit fallback."""
    home = tmp_path / "home"
    home.mkdir()
    secret = "2b3c4d5e6f7089ab1234567890abcdef12345678"
    baseline_secret = "9f8e7d6c5b4a3210fedcba9876543210abcdef12"

    # 1. Binary-to-text overwrite AND .gitattributes -diff MUST fail closed (scan all lines),
    #    while deleted-only hunks still return set() and skip unmodified baseline lines.
    repo_bin = tmp_path / "repo_bin"
    repo_bin.mkdir()
    _run_git(repo_bin, home, "init")
    (repo_bin / "payload.dat").write_bytes(b"\x89BIN\x00\x00\x01\x02\x03\x04")
    (repo_bin / ".gitattributes").write_text("*.cfg -diff\n", encoding="utf-8")
    (repo_bin / "app.cfg").write_text("MODE=prod\n", encoding="utf-8")
    (repo_bin / "clean.py").write_text(
        f'WANDB_API_KEY = "{baseline_secret}"\nEXTRA = 1\n', encoding="utf-8"
    )
    _run_git(repo_bin, home, "add", "payload.dat", ".gitattributes", "app.cfg", "clean.py")
    _run_git(repo_bin, home, "commit", "-m", "baseline")
    base_sha = _run_git(repo_bin, home, "rev-parse", "HEAD")

    # 1a. Binary-to-text overwrite with secret -> caught!
    (repo_bin / "payload.dat").write_text(f'WANDB_API_KEY = "{secret}"\n', encoding="utf-8")
    assert ai._git_added_line_numbers(repo_bin, base_sha, "payload.dat") is None
    bin_hits = ai.check_git_tracked_credentials(repo_bin, git_start_head=base_sha)
    assert any(h.code == "GIT_CREDENTIAL_LEAK" and h.path == "payload.dat" for h in bin_hits)
    _run_git(repo_bin, home, "checkout", "--", "payload.dat")

    # 1b. .gitattributes -diff file edited to add secret -> caught!
    (repo_bin / "app.cfg").write_text(f'MODE=prod\nWANDB_API_KEY = "{secret}"\n', encoding="utf-8")
    assert ai._git_added_line_numbers(repo_bin, base_sha, "app.cfg") is None
    attr_hits = ai.check_git_tracked_credentials(repo_bin, git_start_head=base_sha)
    assert any(h.code == "GIT_CREDENTIAL_LEAK" and h.path == "app.cfg" for h in attr_hits)
    _run_git(repo_bin, home, "checkout", "--", "app.cfg")

    # 1c. Deleted-only hunk in clean.py (baseline line 1 untouched) -> returns set(), 0 findings!
    (repo_bin / "clean.py").write_text(f'WANDB_API_KEY = "{baseline_secret}"\n', encoding="utf-8")
    assert ai._git_added_line_numbers(repo_bin, base_sha, "clean.py") == set()
    assert ai.check_git_tracked_credentials(repo_bin, git_start_head=base_sha) == []

    # 2. Same-second timestamp tie (commit_ts == since_s) MUST NOT resolve base == HEAD!
    repo_tie = tmp_path / "repo_tie"
    repo_tie.mkdir()
    _run_git(repo_tie, home, "init")
    (repo_tie / "base.py").write_text("X = 1\n", encoding="utf-8")
    _run_git(repo_tie, home, "add", "base.py")
    _run_git(
        repo_tie,
        home,
        "commit",
        "-m",
        "base",
        extra_env={
            "GIT_AUTHOR_DATE": "1700000000 +0000",
            "GIT_COMMITTER_DATE": "1700000000 +0000",
        },
    )
    baseline_sha = _run_git(repo_tie, home, "rev-parse", "HEAD")

    # Commit leak.py at EXACT timestamp since_s = (turn_start_s - 2) = 1700000100.
    (repo_tie / "leak.py").write_text(f'WANDB_API_KEY = "{secret}"\n', encoding="utf-8")
    _run_git(repo_tie, home, "add", "leak.py")
    _run_git(
        repo_tie,
        home,
        "commit",
        "-m",
        "turn commit on exact since_s boundary",
        extra_env={
            "GIT_AUTHOR_DATE": "1700000100 +0000",
            "GIT_COMMITTER_DATE": "1700000100 +0000",
        },
    )
    head_sha = _run_git(repo_tie, home, "rev-parse", "HEAD")
    turn_start_ns = 1700000102 * 1_000_000_000  # since_s == 1700000100 == commit_ts
    has_head, pre_turn_base_sha, committed = _git_repo_head_and_turn_committed_paths(
        repo_tie, turn_start_ns=turn_start_ns
    )
    assert has_head is True
    assert pre_turn_base_sha == baseline_sha
    assert pre_turn_base_sha != head_sha
    assert "leak.py" in committed
    tie_hits = ai.check_git_tracked_credentials(
        repo_tie, git_start_head=pre_turn_base_sha, candidate_relpaths=committed
    )
    assert any(h.code == "GIT_CREDENTIAL_LEAK" and h.path == "leak.py" for h in tie_hits)

    # Zero commits since a later turn_start_ns -> anchors at head_sha (unstaged edits only).
    has_head_z, pre_base_z, committed_z = _git_repo_head_and_turn_committed_paths(
        repo_tie, turn_start_ns=1700000200 * 1_000_000_000
    )
    assert has_head_z is True
    assert pre_base_z == head_sha
    assert committed_z == []

    # 3. turn_start_ns == 0 with 2 commits in an unsnapshotted repo MUST NOT anchor at HEAD~1
    #    and skip secrets committed in commit 1 when passed in candidate_relpaths, while still
    #    preserving HEAD~1 zero-FP scoping when candidate_relpaths is empty (clean HEAD commit)!
    repo_two = tmp_path / "repo_two"
    repo_two.mkdir()
    _run_git(repo_two, home, "init")
    (repo_two / "c1_leak.py").write_text(f'WANDB_API_KEY = "{secret}"\n', encoding="utf-8")
    _run_git(repo_two, home, "add", "c1_leak.py")
    _run_git(repo_two, home, "commit", "-m", "commit 1 with secret")
    c1_sha = _run_git(repo_two, home, "rev-parse", "HEAD")
    (repo_two / "c2_clean.py").write_text("Y = 2\n", encoding="utf-8")
    _run_git(repo_two, home, "add", "c2_clean.py")
    _run_git(repo_two, home, "commit", "-m", "commit 2 benign")

    has_head_0, pre_base_0, _committed_0 = _git_repo_head_and_turn_committed_paths(
        repo_two, turn_start_ns=0, candidate_relpaths=["c1_leak.py"]
    )
    assert has_head_0 is True
    assert pre_base_0 is None
    has_head_clean, pre_base_clean, committed_clean = _git_repo_head_and_turn_committed_paths(
        repo_two, turn_start_ns=0
    )
    assert has_head_clean is True
    assert pre_base_clean == c1_sha
    assert committed_clean == ["c2_clean.py"]
    _, _, git_blk_0 = _run_step225_checks_sync(
        candidate_entries=[("c1_leak.py", repo_two / "c1_leak.py")],
        cwd=repo_two,
        pre_fingerprints={},
        has_git_write_activity=True,
        git_start_head=None,
        extra_git_probe_dirs=[repo_two],
        turn_start_ns=0,
    )
    assert any(h.code == "GIT_CREDENTIAL_LEAK" and h.path == "c1_leak.py" for h in git_blk_0)


# ---------------------------------------------------------------------------
# Pillar 1.4: Tight non-upscaling pixel-area-guarded contact sheets
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen30_p1_4_contact_sheet_geometry_and_pixel_area_guard() -> None:
    assert CONTACT_SHEET_MAX_AREA_RATIO == 0.85
    assert IMAGE_INGEST_MAX_EDGE == builtin.READ_IMAGE_MAX_EDGE == 1024
    assert eval_tool.EVAL_IMAGE_DEFAULT_EDGE == 896
    assert eval_tool.EVAL_IMAGE_CONTACT_SHEET_MIN_COUNT == 3
    assert eval_tool.EVAL_IMAGE_CONTACT_SHEET_MAX_EDGE == 1280
    assert loop_mod.READ_BATCH_CONTACT_SHEET_MIN_COUNT == 2
    assert loop_mod.READ_BATCH_CONTACT_SHEET_MAX_TILES == 4
    assert loop_mod.READ_BATCH_CONTACT_SHEET_PAIR_MAX_EDGE == 1024
    assert loop_mod.READ_BATCH_CONTACT_SHEET_MAX_EDGE == 1280

    # Tiny tiles would inflate pixel area -> pixel-area guard returns None (0 upscaling!).
    small_pair = [(_make_png(400, 300), "a", 400, 300), (_make_png(400, 300), "b", 400, 300)]
    assert compose_contact_sheet(small_pair, max_edge=1024) is None

    small_triple = [(_make_png(300, 200), f"s{i}", 300, 200) for i in range(3)]
    assert compose_contact_sheet(small_triple, max_edge=1280, individual_max_edge=896) is None

    # 2 x 1024x576 at max_edge=1024 -> tight 2x1 sheet with massive area savings (<0.40x).
    pair_1024 = [(_make_png(1024, 576), f"p{i}", 1024, 576) for i in range(2)]
    res_pair = compose_contact_sheet(pair_1024, max_edge=1024)
    assert res_pair is not None
    _, _, (pw, ph) = res_pair
    assert max(pw, ph) <= 1024
    assert pw > ph
    assert (pw * ph) < int((2 * 1024 * 576) * 0.40)

    # 3 x 1600x900 with individual_max_edge=896 -> tight 3x1 (zero blank quadrant, <0.35x).
    triple_hd = [(_make_png(1600, 900), f"t{i}", 1600, 900) for i in range(3)]
    res_triple = compose_contact_sheet(triple_hd, max_edge=1280, individual_max_edge=896)
    assert res_triple is not None
    _, _, (tw, th) = res_triple
    assert max(tw, th) <= 1280
    assert tw > th * 3  # 3x1 horizontal strip, no 2x2 blank 4th quadrant
    assert (tw * th) < int((3 * 896 * 504) * 0.35)

    # 3 ultra-wide banners (w/h = 4.0 > 2.5):
    # - 1200x300 fits unscaled so headers/padding would inflate area -> area guard returns None!
    # - 2000x500 genuinely compresses in 1x3 vertical stack (<0.50x area)!
    triple_wide_small = [(_make_png(1200, 300), f"ws{i}", 1200, 300) for i in range(3)]
    assert compose_contact_sheet(triple_wide_small, max_edge=1280) is None
    triple_wide = [(_make_png(2000, 500), f"w{i}", 2000, 500) for i in range(3)]
    res_wide = compose_contact_sheet(triple_wide, max_edge=1280)
    assert res_wide is not None
    _, _, (ww, wh) = res_wide
    assert max(ww, wh) <= 1280
    assert wh > 600  # stacked vertically in 3 rows (1x3)

    # eval show_image: 2 images stay un-tiled; 3 large tile; 3 tiny skip tiling via area guard!
    hd_b64 = base64.b64encode(_make_png(1600, 900)).decode("ascii")
    tiny_b64 = base64.b64encode(_make_png(200, 150)).decode("ascii")
    blks_2, _ = eval_tool._process_eval_images(
        [{"data_b64": hd_b64, "caption": "a"}, {"data_b64": hd_b64, "caption": "b"}],
        None,
        tool_call_id="ev2",
    )
    assert len(blks_2) == 2

    blks_3_hd, lines_3_hd = eval_tool._process_eval_images(
        [{"data_b64": hd_b64, "caption": f"h{i}"} for i in range(3)],
        None,
        tool_call_id="ev3-hd",
    )
    assert len(blks_3_hd) == 1
    assert any("contact sheet: 3 images tiled" in ln for ln in lines_3_hd)

    blks_3_tiny, lines_3_tiny = eval_tool._process_eval_images(
        [{"data_b64": tiny_b64, "caption": f"t{i}"} for i in range(3)],
        None,
        tool_call_id="ev3-tiny",
    )
    assert len(blks_3_tiny) == 3
    assert not any("contact sheet:" in ln for ln in lines_3_tiny)

    # Read batch tiling: pair uses 1024px cap, 4-tile uses 1280px cap, tiny pair stays un-tiled.
    loop = loop_mod.AgentLoop()

    def _read_batch(png_bytes: bytes, n: int) -> tuple[loop_mod.LoopContext, list[ToolResult]]:
        b64 = base64.b64encode(png_bytes).decode("ascii")
        calls = [
            ToolCall(id=f"c{i}", name="read", arguments={"path": f"/tmp/i{i}.png"})
            for i in range(n)
        ]
        results = [
            ToolResult(
                tool_call_id=f"c{i}",
                tool_name="read",
                content=[
                    TextContent(text=f"img {i}"),
                    ImageContent(data=b64, mime_type="image/png"),
                ],
                details={"path": f"/tmp/i{i}.png"},
            )
            for i in range(n)
        ]
        return (
            loop_mod.LoopContext(
                messages=[Message(role="assistant", content=[], tool_calls=calls)], tools=[]
            ),
            results,
        )

    ctx_p, res_p = _read_batch(_make_png(1200, 900), 2)
    out_p = await loop._maybe_tile_read_image_batch(ctx_p, res_p)
    pair_blk = next(b for b in out_p[-1].content if isinstance(b, ImageContent))
    with Image.open(io.BytesIO(base64.b64decode(pair_blk.data))) as im_p:
        assert max(im_p.size) <= 1024

    ctx_q, res_q = _read_batch(_make_png(1200, 900), 4)
    out_q = await loop._maybe_tile_read_image_batch(ctx_q, res_q)
    quad_blk = next(b for b in out_q[-1].content if isinstance(b, ImageContent))
    with Image.open(io.BytesIO(base64.b64decode(quad_blk.data))) as im_q:
        assert 1024 < max(im_q.size) <= 1280

    ctx_tiny, res_tiny = _read_batch(_make_png(300, 200), 2)
    out_tiny = await loop._maybe_tile_read_image_batch(ctx_tiny, res_tiny)
    assert [sum(1 for b in r.content if isinstance(b, ImageContent)) for r in out_tiny] == [1, 1]


def test_gen30_p1_4_wave1_contact_sheet_fallback_omission_and_no_duplicate_errors() -> None:
    """Wave 1 Major #2 regressions: area-guard fallback never silently drops images 5-6
    and never duplicates corrupt-image error lines."""
    crop_b64 = base64.b64encode(_make_png(300, 200)).decode("ascii")

    # 1. 6 x 300x200 crops skip contact sheet under 0.85 area guard -> 4 blocks + explicit
    #    omission notices for images 5 and 6 (zero silent drops).
    six_items = [{"data_b64": crop_b64, "caption": f"crop_{i}"} for i in range(1, 7)]
    blocks_6, lines_6 = eval_tool._process_eval_images(six_items, None, tool_call_id="ev6-fb")
    assert len(blocks_6) == eval_tool.EVAL_IMAGE_MAX_COUNT == 4
    assert not any("contact sheet:" in ln for ln in lines_6)
    assert len(lines_6) == 6
    assert any(
        "image 5: crop_5 omitted:" in ln and "4-image individual limit" in ln for ln in lines_6
    )
    assert any(
        "image 6: crop_6 omitted:" in ln and "4-image individual limit" in ln for ln in lines_6
    )

    # 2. 1 corrupt image + 3 x 300x200 crops falling back under 0.85 area guard ->
    #    corrupt-image error line appears EXACTLY ONCE (never duplicated).
    bad_b64 = base64.b64encode(b"not-a-valid-image").decode("ascii")
    mixed_4 = [
        {"data_b64": bad_b64, "caption": "bad"},
        {"data_b64": crop_b64, "caption": "c2"},
        {"data_b64": crop_b64, "caption": "c3"},
        {"data_b64": crop_b64, "caption": "c4"},
    ]
    blocks_m4, lines_m4 = eval_tool._process_eval_images(mixed_4, None, tool_call_id="ev-m4")
    assert len(blocks_m4) == 3
    err_lines = [ln for ln in lines_m4 if "[image 1: bad error:" in ln]
    assert len(err_lines) == 1

    # 3. 1 corrupt image + 5 x 300x200 crops falling back -> 1 error line (once),
    #    4 valid image blocks (images 2..5), and 1 explicit omission notice for image 6.
    mixed_6 = [
        {"data_b64": bad_b64, "caption": "bad"},
        *[{"data_b64": crop_b64, "caption": f"c{i}"} for i in range(2, 7)],
    ]
    blocks_m6, lines_m6 = eval_tool._process_eval_images(mixed_6, None, tool_call_id="ev-m6")
    assert len(blocks_m6) == 4
    assert sum(1 for ln in lines_m6 if "[image 1: bad error:" in ln) == 1
    assert any("image 6: c6 omitted:" in ln for ln in lines_m6)


# ---------------------------------------------------------------------------
# Pillar 2: CV precision directives + multi-tab target='all' + concurrency='shared'
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen30_p2_cv_directives_multitab_all_and_shared_per_target_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instr = cv.COLD_VERIFIER_SYSTEM_INSTRUCTIONS
    # Preserve all 5 Gen 29 pinned heading substrings + add Gen 30 precision directives.
    for required in (
        "browser_inspect(target='all')",
        "Authoritative-exporter fidelity",
        "Backend & timezone truth",
        "uncommitted Import/Save dialog",
        "Output format & formula fidelity",
        "preserved source numeric precision",
        "human-readable categorical labels",
        "Visual, keyframe & geometry parity",
        "original left/right orientation",
        "isValid() == True",
        "Application plumbing integrity",
        "third-party/host web application",
        "Best-effort vendor disclaimers",
        "sub-1% isolated cosmetic pixel artifacts",
    ):
        assert required in instr, f"Missing CV directive: {required!r}"

    # Multi-tab caps: 6 tabs, 1_000 chars/tab, 6 KiB combined cap, 0 screenshots.
    assert vb.MAX_MULTI_TAB_SNAPSHOTS == 6
    assert vb.MULTI_TAB_PER_TAB_TEXT_CHARS == 1_000
    assert vb.MAX_MULTI_TAB_TOTAL_CHARS == 6 * 1024

    tabs = tuple(
        vb.CdpTabInfo(
            index=i,
            port=9222,
            title=f"Tab {i}",
            url=f"http://127.0.0.1:8080/t/{i}",
            ws_url=f"ws://127.0.0.1:9222/devtools/page/{i}",
        )
        for i in range(7)
    )
    monkeypatch.setattr(vb, "_discover_loopback_cdp_tabs", lambda **_kw: (tabs, (9222,), None))

    seen_shots: list[bool] = []

    async def _fake_tab_cdp(t: vb.CdpTabInfo, **kw: Any) -> vb.BrowserInspectResult:
        seen_shots.append(bool(kw.get("capture_screenshot", True)))
        assert kw.get("max_text_chars") == vb.MULTI_TAB_PER_TAB_TEXT_CHARS
        return vb.BrowserInspectResult(
            images=[],
            summary=f"Tab [{t.index}] " + ("Z" * 1400),
            tabs=(t,),
            snapshot_data={"index": t.index, "title": t.title, "url": t.url},
        )

    monkeypatch.setattr(vb, "_inspect_tab_via_cdp", _fake_tab_cdp)
    batch = await vb.inspect_local_browser("all")
    assert batch.ok
    assert len(batch.tabs) == 6
    assert seen_shots == [False] * 6
    assert len(batch.summary) <= vb.MAX_MULTI_TAB_TOTAL_CHARS
    assert "[...multi-tab snapshot capped]" in batch.summary

    # build_browser_inspect_tool: advertises target='all', concurrency='shared',
    # runs distinct targets concurrently, serializes duplicate calls to the same target.
    tool = cv.build_browser_inspect_tool()
    assert tool.concurrency == "shared"
    assert "'all'" in tool.description
    assert "'all'" in tool.parameters["properties"]["target"]["description"]
    assert tool.execute is not None
    tctx = ToolContext()
    empty_res = await tool.execute("e0", {"target": "   "}, None, None, tctx)
    assert empty_res.is_error is True and "'all'" in empty_res.text

    distinct_entered = 0
    both_running = asyncio.Event()
    active_per_target: dict[str, int] = {}
    max_per_target: dict[str, int] = {}

    async def _fake_inspect_local(target: str, **_kw: Any) -> vb.BrowserInspectResult:
        nonlocal distinct_entered
        key = target.casefold()
        active_per_target[key] = active_per_target.get(key, 0) + 1
        max_per_target[key] = max(max_per_target.get(key, 0), active_per_target[key])
        try:
            if key in ("0", "1"):
                distinct_entered += 1
                if distinct_entered >= 2:
                    both_running.set()
                await asyncio.wait_for(both_running.wait(), timeout=1.0)
            else:
                await asyncio.sleep(0.03)
            return vb.BrowserInspectResult(images=[], summary=f"ok:{target}", tabs=())
        finally:
            active_per_target[key] -= 1

    monkeypatch.setattr(cv, "inspect_local_browser", _fake_inspect_local)
    r0, r1 = await asyncio.gather(
        tool.execute("c0", {"target": "0"}, None, None, tctx),
        tool.execute("c1", {"target": "1"}, None, None, tctx),
    )
    assert not r0.is_error and not r1.is_error
    assert both_running.is_set()

    # Duplicate calls targeting the exact same tab serialize cleanly (max concurrency == 1).
    s0, s1 = await asyncio.gather(
        tool.execute("s0", {"target": "same"}, None, None, tctx),
        tool.execute("s1", {"target": "SAME"}, None, None, tctx),
    )
    assert not s0.is_error and not s1.is_error
    assert max_per_target["same"] == 1


# ---------------------------------------------------------------------------
# Pillar 3: True 0.04 OpenRouter ratio, token-based trigger, piggyback text elision
# ---------------------------------------------------------------------------


def test_gen30_p3_1_openrouter_post_discovery_004_ratio_and_tight_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert pruning.STALE_FLUSH_HIGH_CONTEXT_MAX_REWRITE_TOKENS == 50_000
    assert pruning.STALE_FLUSH_HIGH_CONTEXT_MAX_BREAKEVEN_TURNS == 12.0
    assert pruning.STALE_FLUSH_HIGH_CONTEXT_TOKEN_MIN_FRAMES == 12

    # Simulate OpenRouter live discovery advertising Anthropic's $0.20 list price:
    # post-discovery override must restore $0.10 ($0.10 / $2.50 = 0.04) on openrouter ONLY!
    def _fake_discovery(provider: str, model_id: str, fallback: ModelInfo, **_kw: Any) -> ModelInfo:
        return fallback.model_copy(
            update={
                "id": model_id,
                "context_window": 1_000_000,
                "supports_images": True,
                "supports_prompt_cache": True,
                "input_price": 2.0,
                "output_price": 10.0,
                "cache_writes_price": 2.50,
                "cache_reads_price": 0.20,
            }
        )

    monkeypatch.setattr(model_configure, "_info_from_discovery", _fake_discovery)
    model_configure.invalidate_model_info_cache()
    try:
        or_info = model_configure._resolve_model_info_body(
            "openrouter", "anthropic/claude-sonnet-5.5", None
        )
        assert or_info.cache_reads_price == pytest.approx(0.10)
        assert or_info.cache_writes_price == pytest.approx(2.50)
        assert or_info.cache_reads_price is not None and or_info.cache_writes_price is not None
        assert (or_info.cache_reads_price / or_info.cache_writes_price) == pytest.approx(0.04)

        # Direct first-party Anthropic remains untouched at $0.20 (0.08).
        anth_info = model_configure._resolve_model_info_body("anthropic", "claude-sonnet-5-5", None)
        assert anth_info.cache_reads_price == pytest.approx(0.20)
    finally:
        model_configure.invalidate_model_info_cache()


def test_gen30_p3_2_p3_3_token_trigger_and_piggyback_stale_text_elision() -> None:
    # 1. Late marginal flush (55k surviving / 50k freed at true 0.04) is BLOCKED.
    sheet_b64 = base64.b64encode(_make_jpeg(1568, 1176)).decode("ascii")
    msgs_sheet: list[Message] = [Message.user("Long contact-sheet task")]
    # 38 contact sheets (2,000 tok each -> 35 stale * 2,000 = 70,000 freed, <40 frames!)
    for i in range(38):
        msgs_sheet.append(
            Message.tool_result(
                ToolResult(
                    tool_call_id=f"cs-{i}",
                    tool_name="eval",
                    content=[
                        TextContent(text=f"sheet {i}"),
                        ImageContent(
                            data=sheet_b64,
                            mime_type="image/jpeg",
                            captured_frame=CapturedFrame(
                                producer_scope="builtin:eval",
                                stream_id="show_image",
                                revision_id=f"rev-{i}",
                            ),
                        ),
                    ],
                )
            )
        )
    anth_model = ModelSpec(
        provider="openrouter",
        model_id="anthropic/claude-sonnet-5.5",
        context_window=1_000_000,
    )
    stale_cs = pruning.stale_set(msgs_sheet)
    assert len(stale_cs.frames) == 35  # >= 12 token-min, < 40 legacy frame-min

    # High-context (>=100k) with 35 contact sheets (70k freed, 31k surviving -> be=11.07) -> FIRES!
    reason_cs, diag_cs = pruning._stale_flush_diagnosis(
        msgs_sheet,
        stale=stale_cs,
        max_frames=110,
        max_request_images=125,
        context_window=1_000_000,
        cache_read_to_write_ratio=0.04,
        model=anth_model,
        measured_conversation_tokens=101_000,
    )
    assert reason_cs == "stale_frames_economic"
    assert diag_cs["stale_frames"] == 35
    assert diag_cs["freed_image_tokens"] == 70_000

    # Same 35 contact sheets with 55k surviving (>50k ceiling) -> BLOCKED!
    reason_over, _ = pruning._stale_flush_diagnosis(
        msgs_sheet,
        stale=stale_cs,
        max_frames=110,
        max_request_images=125,
        context_window=1_000_000,
        cache_read_to_write_ratio=0.04,
        model=anth_model,
        measured_conversation_tokens=diag_cs["freed_image_tokens"] + 55_000,
    )
    assert reason_over is None

    # Marginal late flush (50k freed, 45k surviving at 0.04 -> breakeven 22.5 > 12.0) -> BLOCKED!
    msgs_28 = msgs_sheet[:29]  # 28 sheets -> 25 stale * 2,000 = 50,000 freed
    stale_28 = pruning.stale_set(msgs_28)
    reason_late_marginal, _ = pruning._stale_flush_diagnosis(
        msgs_28,
        stale=stale_28,
        max_frames=110,
        max_request_images=125,
        context_window=1_000_000,
        cache_read_to_write_ratio=0.04,
        model=anth_model,
        measured_conversation_tokens=105_000,
    )
    assert reason_late_marginal is None

    # Below 100k context with 49 frames (<50 floor) -> STILL DEFERRED!
    msgs_49: list[Message] = [Message.user("Sub-100k task")]
    shot_b64 = base64.b64encode(_make_jpeg(1280, 720)).decode("ascii")
    for i in range(51):
        msgs_49.append(
            Message.tool_result(
                ToolResult(
                    tool_call_id=f"f-{i}",
                    tool_name="desktop",
                    content=[
                        TextContent(text=f"f {i}"),
                        ImageContent(
                            data=shot_b64,
                            mime_type="image/jpeg",
                            captured_frame=CapturedFrame(
                                producer_scope="mcp:desktop",
                                stream_id="screen",
                                revision_id=f"f-{i}",
                            ),
                        ),
                    ],
                )
            )
        )
    assert len(pruning.stale_set(msgs_49).frames) == 49
    reason_sub100k, _ = pruning._stale_flush_diagnosis(
        msgs_49,
        max_frames=110,
        max_request_images=125,
        context_window=1_000_000,
        cache_read_to_write_ratio=0.04,
        model=anth_model,
        measured_conversation_tokens=95_000,
    )
    assert reason_sub100k is None

    # 2. Pass (d) piggyback stale-text elision: 0 mutation on flush=False, full elision on flush!
    def _long_body(tag: str, extra: str = "") -> str:
        return f"HEAD_{tag} " + ("word " * 550) + extra + f" TAIL_{tag}"

    history: list[Message] = [Message.user("Investigate logs")]
    # Old turn 0: eligible bash with spill:// handle
    history.append(Message(role="assistant", content=[TextContent(text="step 0")]))
    history.append(
        Message.tool_result(
            ToolResult(
                tool_call_id="t-bash",
                tool_name="bash",
                content=[TextContent(text=_long_body("BASH", " spill://abc123/full.log "))],
            )
        )
    )
    # Old turn 1: eligible read with path+range
    history.append(Message(role="assistant", content=[TextContent(text="step 1")]))
    history.append(
        Message.tool_result(
            ToolResult(
                tool_call_id="t-read",
                tool_name="read",
                content=[TextContent(text=_long_body("READ"))],
                details={"path": "src/app.py", "range": "1-120"},
            )
        )
    )
    # Old turn 2: protected anchor (will be passed via protected_indices)
    history.append(Message(role="assistant", content=[TextContent(text="step 2")]))
    anchor_idx = len(history)
    history.append(
        Message.tool_result(
            ToolResult(
                tool_call_id="t-anchor",
                tool_name="read",
                content=[TextContent(text=_long_body("ANCHOR"))],
                details={"path": "src/keep.py"},
            )
        )
    )
    # Old turn 3: protected exclusions (error, skill, todo, memory://, MEMORY_RECOVERY_KEY, image)
    history.append(Message(role="assistant", content=[TextContent(text="step 3")]))
    err_idx = len(history)
    history.append(
        Message.tool_result(
            ToolResult(
                tool_call_id="t-err",
                tool_name="bash",
                content=[TextContent(text=_long_body("ERR"))],
                is_error=True,
            )
        )
    )
    skill_idx = len(history)
    history.append(
        Message.tool_result(
            ToolResult(
                tool_call_id="t-skill",
                tool_name="skill",
                content=[TextContent(text=_long_body("SKILL"))],
            )
        )
    )
    todo_idx = len(history)
    history.append(
        Message.tool_result(
            ToolResult(
                tool_call_id="t-todo",
                tool_name="todo",
                content=[TextContent(text=_long_body("TODO"))],
            )
        )
    )
    mem_idx = len(history)
    history.append(
        Message.tool_result(
            ToolResult(
                tool_call_id="t-mem",
                tool_name="read",
                content=[TextContent(text=_long_body("MEM"))],
                details={"url": "memory://notes.md"},
            )
        )
    )
    rec_idx = len(history)
    rec_msg = Message.tool_result(
        ToolResult(
            tool_call_id="t-rec",
            tool_name="bash",
            content=[TextContent(text=_long_body("REC"))],
        )
    )
    rec_msg.provider_payload = {**(rec_msg.provider_payload or {}), MEMORY_RECOVERY_KEY: True}
    history.append(rec_msg)
    img_idx = len(history)
    history.append(
        Message.tool_result(
            ToolResult(
                tool_call_id="t-img",
                tool_name="eval",
                content=[
                    TextContent(text=_long_body("IMG")),
                    ImageContent(data=shot_b64, mime_type="image/jpeg"),
                ],
            )
        )
    )

    # Add 11 recent assistant turns (keeping newest 10 assistant turns protected!).
    recent_tool_idx = -1
    for k in range(11):
        history.append(Message(role="assistant", content=[TextContent(text=f"recent {k}")]))
        if k == 2:
            recent_tool_idx = len(history)
            history.append(
                Message.tool_result(
                    ToolResult(
                        tool_call_id="t-recent",
                        tool_name="bash",
                        content=[TextContent(text=_long_body("RECENT"))],
                    )
                )
            )

    # Warm pass (flush=False): ZERO mutation even when idle gap elapsed!
    before_texts = [m.text for m in history]
    _, changed_warm = pruning.prune_tool_outputs(
        history, now_ms=100_000, last_activity_ms=99_000, flush=False
    )
    assert changed_warm is False
    assert [m.text for m in history] == before_texts

    # Flush pass (flush=True): elides eligible old bash & read, spares ALL protected entries!
    _, changed_flush = pruning.prune_tool_outputs(
        history,
        now_ms=100_000,
        last_activity_ms=99_000,
        flush=True,
        protected_indices={anchor_idx},
    )
    assert changed_flush is True

    bash_stub = history[2].text
    assert "bash output elided during flush:" in bash_stub
    assert "spill://abc123/full.log" in bash_stub
    assert "HEAD_BASH" in bash_stub and "TAIL_BASH" in bash_stub
    assert (history[2].provider_payload or {}).get("pruned") is True

    read_stub = history[4].text
    assert "read output elided during flush:" in read_stub
    assert "path=src/app.py range=1-120" in read_stub
    assert "HEAD_READ" in read_stub and "TAIL_READ" in read_stub

    for keep_i in (
        anchor_idx,
        err_idx,
        skill_idx,
        todo_idx,
        mem_idx,
        rec_idx,
        img_idx,
        recent_tool_idx,
    ):
        assert "output elided during flush" not in history[keep_i].text
        assert not (history[keep_i].provider_payload or {}).get("pruned")

    # 3. Text-only history (0 stale images) NEVER triggers stale_frames_economic!
    assert (
        pruning._stale_flush_diagnosis(
            history,
            context_window=1_000_000,
            cache_read_to_write_ratio=0.04,
            model=anth_model,
            measured_conversation_tokens=150_000,
        )[0]
        is None
    )

    # 4. Economic synergy: piggyback_freed_text_tokens lowers surviving_rewrite_tokens
    #    from >50k down under 50k and unlocks stale_frames_economic!
    synergy_msgs: list[Message] = [Message.user("Long mixed workflow")]
    # Place the first stale frame before the old bash outputs so earliest_victim
    # precedes them (preserving Gen 31's idx < earliest_victim prefix immunity).
    synergy_msgs.append(Message(role="assistant", content=[TextContent(text="img 0")]))
    synergy_msgs.append(
        Message.tool_result(
            ToolResult(
                tool_call_id="syn-cs-0",
                tool_name="eval",
                content=[
                    TextContent(text="sheet 0"),
                    ImageContent(
                        data=sheet_b64,
                        mime_type="image/jpeg",
                        captured_frame=CapturedFrame(
                            producer_scope="builtin:eval",
                            stream_id="show_image",
                            revision_id="syn-0",
                        ),
                    ),
                ],
            )
        )
    )
    # Add 12 old large bash tool outputs (~6k chars each -> ~15k+ tokens of piggyback text!)
    for j in range(12):
        synergy_msgs.append(Message(role="assistant", content=[TextContent(text=f"prep {j}")]))
        synergy_msgs.append(
            Message.tool_result(
                ToolResult(
                    tool_call_id=f"pb-{j}",
                    tool_name="bash",
                    content=[
                        TextContent(
                            text=f"LOG_{j} " + (" ".join(f"tok{j}_{k}" for k in range(850)))
                        )
                    ],
                )
            )
        )
    # Add 37 more contact sheets after them (38 total; 35 stale = 70k freed)
    for i in range(1, 38):
        synergy_msgs.append(Message(role="assistant", content=[TextContent(text=f"img {i}")]))
        synergy_msgs.append(
            Message.tool_result(
                ToolResult(
                    tool_call_id=f"syn-cs-{i}",
                    tool_name="eval",
                    content=[
                        TextContent(text=f"sheet {i}"),
                        ImageContent(
                            data=sheet_b64,
                            mime_type="image/jpeg",
                            captured_frame=CapturedFrame(
                                producer_scope="builtin:eval",
                                stream_id="show_image",
                                revision_id=f"syn-{i}",
                            ),
                        ),
                    ],
                )
            )
        )
    syn_stale = pruning.stale_set(synergy_msgs)
    reason_syn, diag_syn = pruning._stale_flush_diagnosis(
        synergy_msgs,
        stale=syn_stale,
        max_frames=110,
        max_request_images=125,
        context_window=1_000_000,
        cache_read_to_write_ratio=0.04,
        model=anth_model,
        # Without piggyback text credit, surviving would be 52k (>50k ceiling & be=18.6 > 12);
        # with ~25k+ piggyback text credit, surviving drops cleanly to <=27k & be <= 8!
        measured_conversation_tokens=70_000 + 52_000,
    )
    assert reason_syn == "stale_frames_economic"
    assert diag_syn["piggyback_freed_text_tokens"] > 10_000
    assert diag_syn["surviving_rewrite_tokens"] <= 50_000


@pytest.mark.asyncio
async def test_gen30_p3_3_session_flush_journals_piggyback_and_protects_anchors(
    tmp_path: Path,
) -> None:
    from local_operator.compaction import api as compaction_api

    model = ModelSpec(
        provider="openrouter",
        model_id="anthropic/claude-sonnet-5.5",
        context_window=1_000_000,
        supports_images=True,
        supports_prompt_cache=True,
    )
    transcript = Transcript(tmp_path / "tr_p33")
    await transcript.append_message(
        Message(role="assistant", content=[], usage=Usage(input_tokens=10, context_tokens=1_000))
    )
    sess = Session(
        model=model,
        stream_fn=_ForkableCaptureStream(lambda _req: _text_turn("ok")),
        tools=[],
        transcript=transcript,
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable"],
    )
    try:
        sheet_b64 = base64.b64encode(_make_jpeg(1568, 1176)).decode("ascii")
        old_bash = Message.tool_result(
            ToolResult(
                tool_call_id="jb-0",
                tool_name="bash",
                content=[TextContent(text="START " + ("x " * 1400) + " spill://s1/out END")],
            )
        )
        history: list[Message] = [
            Message.user("Run"),
            Message(role="assistant", content=[TextContent(text="step 0")]),
            Message.tool_result(
                ToolResult(
                    tool_call_id="jf-0",
                    tool_name="eval",
                    content=[
                        TextContent(text="view 0"),
                        ImageContent(
                            data=sheet_b64,
                            mime_type="image/jpeg",
                            captured_frame=CapturedFrame(
                                producer_scope="builtin:eval",
                                stream_id="show_image",
                                revision_id="jf-0",
                            ),
                        ),
                    ],
                )
            ),
            Message(role="assistant", content=[TextContent(text="a0")]),
            old_bash,
        ]
        for i in range(1, 38):
            history.append(Message(role="assistant", content=[TextContent(text=f"step {i}")]))
            history.append(
                Message.tool_result(
                    ToolResult(
                        tool_call_id=f"jf-{i}",
                        tool_name="eval",
                        content=[
                            TextContent(text=f"view {i}"),
                            ImageContent(
                                data=sheet_b64,
                                mime_type="image/jpeg",
                                captured_frame=CapturedFrame(
                                    producer_scope="builtin:eval",
                                    stream_id="show_image",
                                    revision_id=f"jf-{i}",
                                ),
                            ),
                        ],
                    )
                )
            )
        sess._context.messages = list(history)
        sess._last_provider_request_ms = int(__import__("time").time() * 1000)
        sess._last_usage = Usage(
            input_tokens=103_000,
            cache_read_tokens=95_000,
            context_tokens=103_000,
            provider="openrouter",
            model_id="anthropic/claude-sonnet-5.5",
        )
        flushed = await sess._sweep_stale_outputs(
            compaction_api, CompactionSettings(), history, only_if_due=True
        )
        assert flushed is True
        assert "bash output elided during flush:" in old_bash.text
        assert "spill://s1/out" in old_bash.text
        assert (old_bash.provider_payload or {}).get("pruned") is True
        # Prune journal persisted durable elision record for old_bash without mutating prior lines.
        journal_text = (tmp_path / "tr_p33" / "transcript.jsonl").read_text(encoding="utf-8")
        assert old_bash.id in journal_text
        assert "bash output elided during flush:" in journal_text
    finally:
        await sess.dispose()


@pytest.mark.asyncio
async def test_gen30_p3_3_wave1_protected_anchors_excluded_from_stale_flush_diagnosis(
    tmp_path: Path,
) -> None:
    """Wave 1 Major #3 regression: _stale_flush_diagnosis and Session._sweep_stale_outputs
    must NOT credit elided_only_anchor_indices into piggyback_freed_text_tokens."""
    from local_operator.compaction import api as compaction_api

    model = ModelSpec(
        provider="openrouter",
        model_id="anthropic/claude-sonnet-5.5",
        context_window=1_000_000,
        supports_images=True,
        supports_prompt_cache=True,
    )
    transcript = Transcript(tmp_path / "tr_p33_anchors")
    await transcript.append_message(
        Message(role="assistant", content=[], usage=Usage(input_tokens=10, context_tokens=1_000))
    )
    sess = Session(
        model=model,
        stream_fn=_ForkableCaptureStream(lambda _req: _text_turn("ok")),
        tools=[],
        transcript=transcript,
        cwd=str(tmp_path),
        system_blocks_provider=lambda: ["stable"],
    )
    try:
        sheet_b64 = base64.b64encode(_make_jpeg(1568, 1176)).decode("ascii")
        history: list[Any] = [
            Message.user("Inspect large files and visual frames"),
            # First stale frame precedes the read anchors so earliest_victim <= anchor indices.
            Message(role="assistant", content=[TextContent(text="frame 0")]),
            Message.tool_result(
                ToolResult(
                    tool_call_id="anc-cs-0",
                    tool_name="eval",
                    content=[
                        TextContent(text="sheet 0"),
                        ImageContent(
                            data=sheet_b64,
                            mime_type="image/jpeg",
                            captured_frame=CapturedFrame(
                                producer_scope="builtin:eval",
                                stream_id="show_image",
                                revision_id="anc-cs-0",
                            ),
                        ),
                    ],
                )
            ),
        ]

        # 4 large read anchors (~8k tokens each -> ~32k total tokens).
        anchor_msgs: list[Message] = []
        anchor_bodies: list[str] = []
        for idx in range(4):
            body = "\n".join(
                f"file{idx}_line_{ln:04d} alpha_{ln} beta_{ln} gamma_{ln} delta_{ln}"
                for ln in range(420)
            )
            anchor_bodies.append(body)
            m_anchor = Message.tool_result(
                ToolResult(
                    tool_call_id=f"rd-a-{idx}",
                    tool_name="read",
                    content=[TextContent(text=body)],
                    details={"path": f"/work/doc_{idx}.txt", "range": "full"},
                )
            )
            anchor_msgs.append(m_anchor)
            history.append(Message(role="assistant", content=[TextContent(text=f"read {idx}")]))
            history.append(m_anchor)

        # Render once so anchors are established as live wire anchors, then append 4 identical
        # duplicate reads one turn at a time so _render_history elides each against its anchor.
        sess._render_history(history)
        rendered_after_dups: list[Message] = []
        for idx in range(4):
            m_dup = Message.tool_result(
                ToolResult(
                    tool_call_id=f"rd-dup-{idx}",
                    tool_name="read",
                    content=[TextContent(text=anchor_bodies[idx])],
                    details={"path": f"/work/doc_{idx}.txt", "range": "full"},
                )
            )
            history.append(Message(role="assistant", content=[TextContent(text=f"reread {idx}")]))
            history.append(m_dup)
            rendered_after_dups = sess._render_history(history)
        assert len(sess._duplicate_read_text_wire_elisions) == 4
        assert any("[unchanged:" in m.text for m in rendered_after_dups)

        # Append 37 more contact sheets (38 total; 35 stale * 2,000 = 70,000 freed).
        for i in range(1, 38):
            history.append(Message(role="assistant", content=[TextContent(text=f"frame {i}")]))
            history.append(
                Message.tool_result(
                    ToolResult(
                        tool_call_id=f"anc-cs-{i}",
                        tool_name="eval",
                        content=[
                            TextContent(text=f"sheet {i}"),
                            ImageContent(
                                data=sheet_b64,
                                mime_type="image/jpeg",
                                captured_frame=CapturedFrame(
                                    producer_scope="builtin:eval",
                                    stream_id="show_image",
                                    revision_id=f"anc-cs-{i}",
                                ),
                            ),
                        ],
                    )
                )
            )

        sess._context.messages = list(history)
        sess._last_provider_request_ms = int(__import__("time").time() * 1000)
        swept = sess._render_for_compaction()
        warm_dups, elided_anchors = sess._elided_only_read_text_anchor_indices(swept)
        assert len(elided_anchors) == 4
        assert len(warm_dups) == 4

        # Direct diagnosis check: with measured_conversation_tokens=122_000 (70k freed images,
        # true surviving 52k > 50k ceiling), unprotected diagnosis would falsely credit the
        # ~44k protected anchor tokens, whereas protected_indices=elided_anchors defers!
        stale_filtered = pruning.stale_set(swept, frames=True)
        stale_filtered = __import__("dataclasses").replace(
            stale_filtered,
            reads=tuple(i for i in stale_filtered.reads if i not in (elided_anchors | warm_dups)),
        )
        reason_unprot, diag_unprot = pruning._stale_flush_diagnosis(
            swept,
            stale=stale_filtered,
            max_frames=110,
            max_request_images=125,
            context_window=1_000_000,
            cache_read_to_write_ratio=0.04,
            model=model,
            measured_conversation_tokens=122_000,
        )
        assert reason_unprot == "stale_frames_economic"
        assert diag_unprot["piggyback_freed_text_tokens"] > 25_000

        reason_prot, diag_prot = pruning._stale_flush_diagnosis(
            swept,
            stale=stale_filtered,
            max_frames=110,
            max_request_images=125,
            context_window=1_000_000,
            cache_read_to_write_ratio=0.04,
            model=model,
            measured_conversation_tokens=122_000,
            protected_indices=elided_anchors,
        )
        assert reason_prot is None
        assert diag_prot == {}
        assert (
            pruning.stale_flush_reason(
                swept,
                stale=stale_filtered,
                max_frames=110,
                max_request_images=125,
                context_window=1_000_000,
                cache_read_to_write_ratio=0.04,
                model=model,
                measured_conversation_tokens=122_000,
                protected_indices=elided_anchors,
            )
            is None
        )
        assert (
            pruning.stale_flush_due(
                swept,
                stale=stale_filtered,
                max_frames=110,
                max_request_images=125,
                context_window=1_000_000,
                cache_read_to_write_ratio=0.04,
                model=model,
                measured_conversation_tokens=122_000,
                protected_indices=elided_anchors,
            )
            is False
        )

        # End-to-end Session._sweep_stale_outputs: context_tokens=123_000 (first=1_000 ->
        # measured_conv=122_000) DEFERS the unprofitable late cache break and preserves all anchors!
        sess._last_usage = Usage(
            input_tokens=123_000,
            cache_read_tokens=115_000,
            context_tokens=123_000,
            provider="openrouter",
            model_id="anthropic/claude-sonnet-5.5",
        )
        flushed_deferred = await sess._sweep_stale_outputs(
            compaction_api, CompactionSettings(), swept, only_if_due=True
        )
        assert flushed_deferred is False
        for anchor in anchor_msgs:
            assert not (anchor.provider_payload or {}).get("pruned")
            assert "output elided during flush" not in anchor.text

        # Positive control: when an actual unprotected old bash output (~25k+ tok) makes the
        # flush genuinely economic WITHOUT counting protected anchors, the flush fires, elides
        # ONLY the unprotected bash output, and keeps ALL 4 protected anchors intact!
        old_bash = Message.tool_result(
            ToolResult(
                tool_call_id="unprot-bash",
                tool_name="bash",
                content=[
                    TextContent(
                        text="BASH_START "
                        + " ".join(f"row_{k}_val_{k}" for k in range(4_500))
                        + " BASH_END"
                    )
                ],
            )
        )
        # Insert right after anc-cs-0 (idx 2 == earliest_victim) so old_bash sits at
        # idx >= earliest_victim (preserving idx < earliest_victim prefix immunity).
        history.insert(3, Message(role="assistant", content=[TextContent(text="prep bash")]))
        history.insert(4, old_bash)
        sess._context.messages = list(history)
        swept_with_bash = sess._render_for_compaction()
        sess._last_usage = Usage(
            input_tokens=141_000,
            cache_read_tokens=130_000,
            context_tokens=141_000,
            provider="openrouter",
            model_id="anthropic/claude-sonnet-5.5",
        )
        flushed_real = await sess._sweep_stale_outputs(
            compaction_api, CompactionSettings(), swept_with_bash, only_if_due=True
        )
        assert flushed_real is True
        assert "bash output elided during flush:" in old_bash.text
        for anchor in anchor_msgs:
            assert not (anchor.provider_payload or {}).get("pruned")
            assert "output elided during flush" not in anchor.text

        # Backward compatibility: monkeypatched legacy stale_flush_due without protected_indices.
        called_legacy: list[bool] = []

        class _LegacyCompaction:
            IDLE_FLUSH_MS = compaction_api.IDLE_FLUSH_MS
            STALE_FLUSH_MAX_FRAMES = compaction_api.STALE_FLUSH_MAX_FRAMES
            STALE_FLUSH_MAX_TEXT_BYTES = compaction_api.STALE_FLUSH_MAX_TEXT_BYTES
            STALE_FLUSH_MAX_REQUEST_IMAGES = compaction_api.STALE_FLUSH_MAX_REQUEST_IMAGES
            STALE_FLUSH_WIRE_TRIGGER_SHARE = compaction_api.STALE_FLUSH_WIRE_TRIGGER_SHARE
            stale_set = staticmethod(compaction_api.stale_set)

            @staticmethod
            def stale_flush_due(
                _msgs: Any,
                *,
                context_window: Any = None,
                wire_bytes_trigger: int = 0,
                stale: Any = None,
            ) -> bool:
                called_legacy.append(True)
                return False

        swept_legacy = sess._render_for_compaction()
        assert (
            await sess._sweep_stale_outputs(
                _LegacyCompaction(), CompactionSettings(), swept_legacy, only_if_due=True
            )
            is False
        )
        assert called_legacy == [True]
    finally:
        await sess.dispose()


# ---------------------------------------------------------------------------
# Pillar 4: Decoupled GUI-batching coaching & 3 once-per-run advisories
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gen30_p4_1_gui_action_stats_and_preserving_batch_hint() -> None:
    # 1. Passive trailing screenshot no longer counts as a multi-action batch!
    click_and_shot = ToolCall(
        id="g1",
        name="mcp__desktop_actions",
        arguments={"actions": [{"type": "click", "x": 10, "y": 20}, {"type": "screenshot"}]},
    )
    click_and_type = ToolCall(
        id="g2",
        name="mcp__desktop_actions",
        arguments={
            "actions": [{"type": "click", "x": 10, "y": 20}, {"type": "type", "text": "hi"}]
        },
    )
    res_ok = ToolResult(
        tool_call_id="g1", tool_name="mcp__desktop_actions", content=[TextContent(text="ok")]
    )
    assert loop_mod._gui_call_action_stats(click_and_shot) == (1, True)
    assert loop_mod._gui_call_action_stats(click_and_type) == (2, False)
    assert loop_mod._is_multi_action_gui_batch([click_and_shot], [res_ok]) is False
    assert loop_mod._has_single_action_gui_call([click_and_shot], [res_ok]) is True
    assert loop_mod._is_multi_action_gui_batch([click_and_type], [res_ok]) is True

    # GUI-preserving hint NEVER instructs switching to programmatic/shell/eval.
    hint_lower = loop_mod.GUI_PRESERVING_BATCH_HINT_PROMPT.lower()
    assert "programmatic" not in hint_lower
    assert "shell/eval" not in hint_lower
    assert "stay on your working gui path" in hint_lower

    # 2. End-to-end AgentLoop: fires ONCE at 4 trailing screenshots when autonomous_checkpoints,
    #    and ZERO times when autonomous_checkpoints=False (#5622 interactive safety)!
    async def _gui_exec(cid: str, _args: dict[str, Any], *_r: Any) -> ToolResult:
        return ToolResult(
            tool_call_id=cid, tool_name="mcp__desktop_actions", content=[TextContent(text="ok")]
        )

    gui_tool = AgentTool(
        name="mcp__desktop_actions",
        label="Desktop",
        description="gui",
        parameters={"type": "object", "properties": {"actions": {"type": "array"}}},
        execute=_gui_exec,
    )
    model = ModelSpec(
        provider="openai", model_id="gpt-6.2-sol", context_window=200_000, supports_images=True
    )

    for autonomous_flag, expected_count in ((True, 1), (False, 0)):
        step = 0

        def _stream(_req: ChatRequest) -> list[Any]:
            nonlocal step
            step += 1
            if step <= 7:
                return _tool_turn(
                    [
                        (
                            "mcp__desktop_actions",
                            {
                                "actions": [
                                    {"type": "click", "x": step, "y": 10},
                                    {"type": "screenshot"},
                                ]
                            },
                            f"gc-{step}",
                        )
                    ]
                )
            return _text_turn("Done.")

        lctx = loop_mod.LoopContext(messages=[], tools=[gui_tool])
        async for _ev in loop_mod.AgentLoop().run(
            [Message.user("Complete UI workflow.")],
            lctx,
            LoopConfig(
                model=model,
                stream_fn=_ForkableCaptureStream(_stream),
                convert_to_llm=lambda msgs: [m for m in msgs if isinstance(m, Message)],
                autonomous_checkpoints=autonomous_flag,
            ),
        ):
            pass
        gui_hints = [
            m
            for m in lctx.messages
            if isinstance(m, Message)
            and m.role == "user"
            and m.text == loop_mod.GUI_PRESERVING_BATCH_HINT_PROMPT
        ]
        assert len(gui_hints) == expected_count
        if expected_count:
            assert (gui_hints[0].provider_payload or {}).get(RENDERED_INJECTION_KEY) is True


@pytest.mark.asyncio
async def test_gen30_p4_2_runtime_detour_advisories_and_5622_isolation() -> None:
    # 1. Pure parser unit tests for _is_non_mutating_status_poll_cmd.
    assert loop_mod._is_non_mutating_status_poll_cmd("ps -p 1234 && tail -n 20 train.log") is True
    assert loop_mod._is_non_mutating_status_poll_cmd("sleep 5 && pgrep -f worker") is True
    assert loop_mod._is_non_mutating_status_poll_cmd("kill -0 1234 && stat out.log") is True
    assert loop_mod._is_non_mutating_status_poll_cmd("nvidia-smi") is True
    assert loop_mod._is_non_mutating_status_poll_cmd("cat app.py") is False
    assert loop_mod._is_non_mutating_status_poll_cmd("grep -n def app.py") is False
    assert (
        loop_mod._is_non_mutating_status_poll_cmd("sleep 60 && ps -p 1234 && tail -n 30 log")
        is False
    )
    assert loop_mod._is_non_mutating_status_poll_cmd("kill -9 1234") is False
    assert loop_mod._is_non_mutating_status_poll_cmd("tail -n 10 a.log > saved.txt") is False
    assert loop_mod._is_non_mutating_status_poll_cmd("ps -p $(cat pid)") is False

    # 2. Pure tracker negative controls (OCR / Scripted GUI / Rapid Poll).
    vision_model = ModelSpec(
        provider="openai", model_id="gpt-6.2-sol", context_window=200_000, supports_images=True
    )
    text_model = ModelSpec(
        provider="openai", model_id="gpt-6.2-sol", context_window=200_000, supports_images=False
    )

    async def _noop(cid: str, _a: dict[str, Any], *_r: Any) -> ToolResult:
        return ToolResult(tool_call_id=cid, tool_name="noop", content=[TextContent(text="ok")])

    read_t = AgentTool(name="read", label="Read", description="r", execute=_noop)
    bash_t = AgentTool(name="bash", label="Bash", description="b", execute=_noop)
    gui_t = AgentTool(name="mcp__desktop_actions", label="GUI", description="g", execute=_noop)

    ocr_call = ToolCall(
        id="o1",
        name="bash",
        arguments={"command": "pip install pytesseract && tesseract img.png stdout"},
    )
    ocr_res = ToolResult(tool_call_id="o1", tool_name="bash", content=[TextContent(text="ok")])

    # Text-only model / explicit OCR prompt / PDF-only -> NO OCR advisory.
    assert (
        loop_mod._RuntimeAdvisoryTracker("Read receipt").collect_prompts(
            calls=[ocr_call],
            results=[ocr_res],
            tools=[read_t, bash_t],
            model=text_model,
            gui_preserving_batch_hint=False,
        )
        == []
    )
    assert (
        loop_mod._RuntimeAdvisoryTracker("Run tesseract OCR on img.png").collect_prompts(
            calls=[ocr_call],
            results=[ocr_res],
            tools=[read_t, bash_t],
            model=vision_model,
            gui_preserving_batch_hint=False,
        )
        == []
    )
    pdf_ocr_call = ToolCall(
        id="o2", name="bash", arguments={"command": "tesseract scan.pdf stdout"}
    )
    assert (
        loop_mod._RuntimeAdvisoryTracker("Extract text").collect_prompts(
            calls=[pdf_ocr_call],
            results=[ocr_res],
            tools=[read_t, bash_t],
            model=vision_model,
            gui_preserving_batch_hint=False,
        )
        == []
    )

    # Scripted GUI loop: 3 cumulative turns with native GUI tool -> fires ONCE;
    # suppressed without GUI tool or when explicitly requested!
    sg_call = ToolCall(
        id="sg", name="eval", arguments={"code": "import pyautogui; pyautogui.click(10, 20)"}
    )
    sg_res = ToolResult(tool_call_id="sg", tool_name="eval", content=[TextContent(text="ok")])
    tr_sg = loop_mod._RuntimeAdvisoryTracker("Update app settings")
    assert (
        tr_sg.collect_prompts(
            calls=[sg_call],
            results=[sg_res],
            tools=[bash_t, gui_t],
            model=vision_model,
            gui_preserving_batch_hint=False,
        )
        == []
    )
    assert (
        tr_sg.collect_prompts(
            calls=[sg_call],
            results=[sg_res],
            tools=[bash_t, gui_t],
            model=vision_model,
            gui_preserving_batch_hint=False,
        )
        == []
    )
    fired_sg = tr_sg.collect_prompts(
        calls=[sg_call],
        results=[sg_res],
        tools=[bash_t, gui_t],
        model=vision_model,
        gui_preserving_batch_hint=False,
    )
    assert fired_sg == [loop_mod.SCRIPTED_GUI_LOOP_ADVISORY_PROMPT]
    # 4th turn never re-fires!
    assert (
        tr_sg.collect_prompts(
            calls=[sg_call],
            results=[sg_res],
            tools=[bash_t, gui_t],
            model=vision_model,
            gui_preserving_batch_hint=False,
        )
        == []
    )

    # Suppressed when prompt explicitly asks for pyautogui.
    tr_sg_optout = loop_mod._RuntimeAdvisoryTracker("Write a pyautogui test script")
    for _ in range(4):
        assert (
            tr_sg_optout.collect_prompts(
                calls=[sg_call],
                results=[sg_res],
                tools=[bash_t, gui_t],
                model=vision_model,
                gui_preserving_batch_hint=False,
            )
            == []
        )

    # Rapid poll window & reset behavior:
    poll_call = ToolCall(
        id="p", name="bash", arguments={"command": "ps -p 42 && tail -n 10 out.log"}
    )
    poll_res = ToolResult(tool_call_id="p", tool_name="bash", content=[TextContent(text="ok")])
    work_call = ToolCall(id="w", name="bash", arguments={"command": "python3 analyze.py"})
    work_res = ToolResult(tool_call_id="w", tool_name="bash", content=[TextContent(text="ok")])
    tr_poll = loop_mod._RuntimeAdvisoryTracker("Wait for job")
    # 2 polls then real work resets streak!
    assert (
        tr_poll.collect_prompts(
            calls=[poll_call],
            results=[poll_res],
            tools=[bash_t],
            model=vision_model,
            gui_preserving_batch_hint=False,
            now_s=10.0,
        )
        == []
    )
    assert (
        tr_poll.collect_prompts(
            calls=[poll_call],
            results=[poll_res],
            tools=[bash_t],
            model=vision_model,
            gui_preserving_batch_hint=False,
            now_s=15.0,
        )
        == []
    )
    assert (
        tr_poll.collect_prompts(
            calls=[work_call],
            results=[work_res],
            tools=[bash_t],
            model=vision_model,
            gui_preserving_batch_hint=False,
            now_s=20.0,
        )
        == []
    )
    # Spread >=90s apart does NOT fire!
    assert (
        tr_poll.collect_prompts(
            calls=[poll_call],
            results=[poll_res],
            tools=[bash_t],
            model=vision_model,
            gui_preserving_batch_hint=False,
            now_s=100.0,
        )
        == []
    )
    assert (
        tr_poll.collect_prompts(
            calls=[poll_call],
            results=[poll_res],
            tools=[bash_t],
            model=vision_model,
            gui_preserving_batch_hint=False,
            now_s=150.0,
        )
        == []
    )
    assert (
        tr_poll.collect_prompts(
            calls=[poll_call],
            results=[poll_res],
            tools=[bash_t],
            model=vision_model,
            gui_preserving_batch_hint=False,
            now_s=195.0,
        )
        == []
    )
    # Next poll within <90s of t=150 (195, 200 -> 200-150=50 < 90) FIRES ONCE!
    fired_poll = tr_poll.collect_prompts(
        calls=[poll_call],
        results=[poll_res],
        tools=[bash_t],
        model=vision_model,
        gui_preserving_batch_hint=False,
        now_s=200.0,
    )
    assert fired_poll == [loop_mod.RAPID_POLL_BACKOFF_ADVISORY_PROMPT]
    assert (
        tr_poll.collect_prompts(
            calls=[poll_call],
            results=[poll_res],
            tools=[bash_t],
            model=vision_model,
            gui_preserving_batch_hint=False,
            now_s=205.0,
        )
        == []
    )

    # 3. Full AgentLoop run: fires OCR + Rapid Poll ONCE when autonomous_checkpoints=True,
    #    ZERO times when autonomous_checkpoints=False (#5622 uncapped isolation)!
    for autonomous_flag, expect_n in ((True, 1), (False, 0)):
        step = 0

        def _stream(_req: ChatRequest) -> list[Any]:
            nonlocal step
            step += 1
            if step == 1:
                return _tool_turn(
                    [
                        (
                            "bash",
                            {"command": "pip install pytesseract && tesseract receipt.png stdout"},
                            "s1",
                        )
                    ]
                )
            if step in (2, 3, 4):
                return _tool_turn(
                    [("bash", {"command": "ps -p 99 && tail -n 10 run.log"}, f"s{step}")]
                )
            return _text_turn("Complete.")

        lctx = loop_mod.LoopContext(messages=[], tools=[read_t, bash_t])
        async for _ev in loop_mod.AgentLoop().run(
            [Message.user("Inspect receipt.png and check background job.")],
            lctx,
            LoopConfig(
                model=vision_model,
                stream_fn=_ForkableCaptureStream(_stream),
                convert_to_llm=lambda msgs: [m for m in msgs if isinstance(m, Message)],
                autonomous_checkpoints=autonomous_flag,
            ),
        ):
            pass
        ocr_msgs = [
            m
            for m in lctx.messages
            if isinstance(m, Message) and m.text == loop_mod.LOCAL_IMAGE_OCR_ADVISORY_PROMPT
        ]
        poll_msgs = [
            m
            for m in lctx.messages
            if isinstance(m, Message) and m.text == loop_mod.RAPID_POLL_BACKOFF_ADVISORY_PROMPT
        ]
        assert len(ocr_msgs) == expect_n
        assert len(poll_msgs) == expect_n
