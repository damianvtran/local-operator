"""Offline regression tests for bench_visual_ergonomics run accounting and tags.

No paid model calls and no real worker subprocesses run here: driver tests stub
``asyncio.create_subprocess_exec`` with lightweight fake processes.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = REPO_ROOT / "scripts" / "bench_visual_ergonomics.py"

_spec = importlib.util.spec_from_file_location("bench_visual_ergonomics_under_test", SCRIPT_PATH)
assert _spec is not None and _spec.loader is not None
bench = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = bench
_spec.loader.exec_module(bench)


def _ok_score(**overrides: Any) -> dict[str, Any]:
    score = bench.empty_score()
    score.update(
        {
            "ok": True,
            "final_chars": 120,
            "assistant_text_msgs": 1,
            "output_tokens_sum": 100,
            "read_images_count": 4,
        }
    )
    score.update(overrides)
    return score


def _result_row(
    model: str = "deepseek/deepseek-flash",
    arm: str = "base",
    scenario: str = "control",
    run_status: str = "ok",
    score: dict[str, Any] | None = None,
    exception: str | None = None,
) -> dict[str, Any]:
    return {
        "model": model,
        "arm": arm,
        "scenario": scenario,
        "elapsed_s": 1.0,
        "run_status": run_status,
        "exception": exception,
        "score": score if score is not None else _ok_score(),
    }


class _FakeProc:
    """Minimal stand-in for asyncio.subprocess.Process (communicate/kill/returncode)."""

    def __init__(self, behavior: Any, returncode: int = 0) -> None:
        self.returncode = returncode
        self._behavior = behavior
        self.killed = False

    async def communicate(self) -> tuple[bytes, bytes]:
        if self._behavior is not None:
            cb, self._behavior = self._behavior, None
            stderr = cb(self)
            return b"", stderr if isinstance(stderr, bytes) else b"fake stderr"
        return b"", b"fake stderr"

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9


@pytest.fixture
def fast_driver(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        bench, "prepare_fixtures", lambda base: Path(base).mkdir(parents=True, exist_ok=True)
    )


def _install_fake_exec(monkeypatch: pytest.MonkeyPatch, behavior: Any) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    async def fake_exec(*cmd: str, **kwargs: Any) -> _FakeProc:
        calls.append({"cmd": list(cmd), "kwargs": kwargs})
        return behavior(list(cmd), kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    return calls


def _out_json_for(out: Path, mkey: str, arm: str, scen: str, rep: int = 0) -> Path:
    tag = f"{bench.fs_tag(mkey)}__{bench.fs_tag(arm)}__{bench.fs_tag(scen)}__r{rep}"
    return out / f"{tag}.json"


# ---------------------------------------------------------------------------
# Pure helpers: tags, model splitting, status classification, block lengths
# ---------------------------------------------------------------------------


def test_fs_tag_strips_slashes_and_is_collision_free() -> None:
    tag = bench.fs_tag("openrouter/openai/gpt-6.3-astra")
    assert "/" not in tag and os.sep not in tag
    assert tag.replace(".", "").replace("_", "").replace("-", "").isalnum()
    assert bench.fs_tag("a/b") != bench.fs_tag("a-b")
    assert bench.fs_tag("a/b") == bench.fs_tag("a/b")
    assert len(bench.fs_tag("x" * 500)) < 60


def test_split_model_splits_on_first_slash_only() -> None:
    assert bench.split_model("openrouter/openai/gpt-6.3-astra") == (
        "openrouter",
        "openai/gpt-6.3-astra",
    )
    assert bench.split_model("deepseek/deepseek-flash") == ("deepseek", "deepseek-flash")
    with pytest.raises(ValueError):
        bench.split_model("no-slash")


def test_classify_run_status_timeouts_errors_and_ok() -> None:
    # Exact shape reviewer saw from --prompt-timeout 1: score.ok=True, exc="TimeoutError: ".
    assert bench.classify_run_status("TimeoutError: ", {"ok": True, "errors": []}) == "timeout"
    assert bench.classify_run_status("asyncio.TimeoutError: timed out", None) == "timeout"
    assert (
        bench.classify_run_status(None, {"ok": False, "errors": ["TimeoutError: read timed out"]})
        == "timeout"
    )
    assert bench.classify_run_status(None, {"ok": False, "errors": []}) == "error"
    assert (
        bench.classify_run_status(None, {"ok": True, "errors": ["401 Unauthorized: bad key"]})
        == "error"
    )
    assert bench.classify_run_status("RuntimeError: boom", _ok_score()) == "error"
    assert bench.classify_run_status(None, _ok_score()) == "ok"


def test_block_chars_separates_block0_from_total() -> None:
    blocks = ["x" * 12133, "y" * 996, "z" * 74, "w" * 866]
    assert bench.block_chars(blocks) == {
        "system_block0_chars": 12133,
        "system_blocks_total_chars": 14069,
    }
    assert bench.block_chars([[{"type": "text", "text": "abc"}, {"text": "de"}], "xyz"]) == {
        "system_block0_chars": 5,
        "system_blocks_total_chars": 8,
    }
    assert bench.block_chars([]) == {"system_block0_chars": 0, "system_blocks_total_chars": 0}


def test_write_json_atomic_leaves_no_tmp_files(tmp_path: Path) -> None:
    target = tmp_path / "res.json"
    bench.write_json_atomic(target, {"run_status": "ok"})
    assert json.loads(target.read_text()) == {"run_status": "ok"}
    assert list(tmp_path.iterdir()) == [target]


# ---------------------------------------------------------------------------
# Aggregation: rates over valid runs only, explicit failed/missing counts
# ---------------------------------------------------------------------------


def test_summarize_results_excludes_failed_from_rates_and_counts_missing() -> None:
    rows = [
        _result_row(
            score=_ok_score(
                md_images_final_ok=2,
                md_images_midturn_ok=1,
                lopui_chart_widgets=3,
                lopui_table_widgets=1,
            )
        ),
        _result_row(
            run_status="timeout",
            score=_ok_score(),  # failed run with non-zero metrics must NOT be averaged in
            exception="TimeoutError: ",
        ),
        _result_row(run_status="error", exception="RuntimeError: stream died"),
        bench._failure_record(
            "deepseek/deepseek-flash",
            "base",
            "control",
            run_status="error",
            exception="WorkerExit: rc=-9 without valid result JSON",
            returncode=-9,
        ),
    ]
    summary = bench.summarize_results(rows, repeats=6)
    cell = summary["cells"][0]
    assert cell["attempted"] == 4
    assert cell["valid"] == 1
    assert cell["failed"] == 3
    assert cell["missing"] == 2
    assert cell["complete"] is False
    assert cell["final_inline_rate"] == pytest.approx(1.0)
    assert cell["midturn_rate"] == pytest.approx(1.0)
    assert cell["lopui_chart_rate"] == pytest.approx(1.0)
    assert cell["lopui_table_rate"] == pytest.approx(1.0)
    assert cell["read_images_avg"] == pytest.approx(4.0)
    assert cell["output_tokens_avg"] == pytest.approx(100.0)
    assert summary["incomplete"] is True
    assert summary["totals"] == {"attempted": 4, "valid": 1, "failed": 3, "missing": 2}


def test_summarize_results_handles_zero_valid_without_dividing_by_zero(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rows = [_result_row(run_status="timeout", score=_ok_score(), exception="TimeoutError: ")]
    summary = bench.summarize_results(rows, repeats=1)
    cell = summary["cells"][0]
    assert cell["final_inline_rate"] is None
    assert cell["output_tokens_avg"] is None
    assert cell["complete"] is False

    bench.print_summary(rows, repeats=1)
    printed = capsys.readouterr().out
    assert "Valid/Attempted" in printed
    assert "0/1" in printed
    assert "0/0 (no valid runs)" in printed
    assert "-" in printed


def test_summarize_results_surfaces_expected_groups_with_no_rows() -> None:
    summary = bench.summarize_results(
        [],
        repeats=2,
        expected_groups={("gpt", "base", "control")},
    )
    assert summary["incomplete"] is True
    assert summary["cells"][0]["valid"] == 0
    assert summary["cells"][0]["missing"] == 2


# ---------------------------------------------------------------------------
# Driver: resume, failure records, exit codes, model ids, snippet resolution
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("fast_driver")
def test_driver_model_id_with_slashes_and_resume_skips_only_valid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    mkey = "openrouter/openai/gpt-6.3-astra"
    timeout_file = _out_json_for(out, mkey, "base", "control", 0)
    timeout_file.write_text(
        json.dumps(_result_row(mkey, run_status="timeout", exception="TimeoutError: "))
    )
    # Old-format JSON without run_status must also be re-run.
    legacy_file = _out_json_for(out, mkey, "base", "flow", 0)
    legacy_file.write_text(json.dumps({"model": mkey, "score": {"ok": True}}))

    def ok_behavior(cmd: list[str], kwargs: dict[str, Any]) -> _FakeProc:
        out_path = Path(cmd[cmd.index("--out-path") + 1])
        model_sel = cmd[cmd.index("--model") + 1]
        arm = cmd[cmd.index("--arm") + 1]
        scen = cmd[cmd.index("--scenario") + 1]
        bench.write_json_atomic(out_path, _result_row(model_sel, arm, scen))
        return _FakeProc(None, returncode=0)

    calls = _install_fake_exec(monkeypatch, ok_behavior)
    common = dict(
        worktree=tmp_path,
        out=out,
        auth_db=tmp_path / "auth.db",
        jobs=2,
        arms=["base"],
        models=[mkey],
        repeats=1,
        snippets={},
        snippet_args=[],
        keep_workspaces=False,
        prompt_timeout=1.0,
    )
    summary = asyncio.run(bench.run_driver(scenarios=["control", "flow"], **common))
    assert summary["exit_code"] == 0
    assert summary["incomplete"] is False
    assert len(calls) == 2  # both timeout and legacy files re-run
    # mkdtemp prefix and worker cwd never contain slashes from the model id.
    for call in calls:
        cwd = Path(call["kwargs"]["cwd"])
        assert cwd.name.startswith("lop-vbench-openrouter-openai-gpt-6.3-astra-")
        assert "/" not in cwd.name and "\\" not in cwd.name
        assert cwd.parent.resolve() == Path(tempfile.gettempdir()).resolve()
        cmd = call["cmd"]
        assert cmd[cmd.index("--model") + 1] == mkey

    # Second invocation: both valid JSONs are skipped without spawning workers.
    calls.clear()
    summary2 = asyncio.run(bench.run_driver(scenarios=["control", "flow"], **common))
    assert summary2["exit_code"] == 0
    assert calls == []


@pytest.mark.usefixtures("fast_driver")
def test_driver_timeout_json_with_score_ok_not_valid_and_missing_json_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    mkey = "deepseek"

    def timeout_behavior(cmd: list[str], kwargs: dict[str, Any]) -> _FakeProc:
        out_path = Path(cmd[cmd.index("--out-path") + 1])
        row = _result_row(
            "deepseek/deepseek-flash", run_status="timeout", exception="TimeoutError: "
        )
        # Legacy bug shape: score.ok was True even on timeout.
        row["score"]["ok"] = True
        bench.write_json_atomic(out_path, row)
        return _FakeProc(None, returncode=0)

    calls = _install_fake_exec(monkeypatch, timeout_behavior)
    summary = asyncio.run(
        bench.run_driver(
            worktree=tmp_path,
            out=out,
            auth_db=tmp_path / "auth.db",
            jobs=1,
            arms=["base"],
            models=[mkey],
            scenarios=["control"],
            repeats=1,
            snippets={},
            snippet_args=[],
            keep_workspaces=False,
            prompt_timeout=1.0,
        )
    )
    assert summary["exit_code"] == 1
    assert summary["incomplete"] is True
    assert summary["totals"]["valid"] == 0
    assert summary["totals"]["failed"] == 1
    err = capsys.readouterr().err
    assert "FAILED " in err

    # Worker dies without writing any JSON -> failure record written by driver, exit 1.
    calls.clear()

    def crash_behavior(cmd: list[str], kwargs: dict[str, Any]) -> _FakeProc:
        return _FakeProc(None, returncode=1)

    calls = _install_fake_exec(monkeypatch, crash_behavior)
    summary2 = asyncio.run(
        bench.run_driver(
            worktree=tmp_path,
            out=out,
            auth_db=tmp_path / "auth.db",
            jobs=1,
            arms=["base"],
            models=[mkey],
            scenarios=["control"],
            repeats=1,
            snippets={},
            snippet_args=[],
            keep_workspaces=False,
            prompt_timeout=1.0,
        )
    )
    assert summary2["exit_code"] == 1
    assert len(calls) == 1  # timeout file from prior invocation was retried
    saved = json.loads(_out_json_for(out, mkey, "base", "control").read_text())
    assert saved["run_status"] == "error"
    assert saved["returncode"] == 1
    # Failed run is present in summary.json, never silently dropped from accounting.
    summary_rows = json.loads((out / "summary.json").read_text())
    assert len(summary_rows) == 1
    assert summary_rows[0]["run_status"] == "error"
    assert summary2["totals"]["attempted"] == 1


@pytest.mark.usefixtures("fast_driver")
def test_driver_wall_timeout_kills_worker_and_records_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    procs: list[_FakeProc] = []

    def hang_behavior(cmd: list[str], kwargs: dict[str, Any]) -> _FakeProc:
        calls_made = 0

        async def hang_communicate() -> tuple[bytes, bytes]:
            nonlocal calls_made
            calls_made += 1
            if calls_made == 1:
                raise asyncio.TimeoutError
            return b"", b"killed"

        proc = _FakeProc(None, returncode=None)  # type: ignore[arg-type]
        proc.communicate = hang_communicate  # type: ignore[method-assign]
        procs.append(proc)
        return proc

    _install_fake_exec(monkeypatch, hang_behavior)
    summary = asyncio.run(
        bench.run_driver(
            worktree=tmp_path,
            out=tmp_path / "out",
            auth_db=tmp_path / "auth.db",
            jobs=1,
            arms=["base"],
            models=["deepseek"],
            scenarios=["control"],
            repeats=1,
            snippets={},
            snippet_args=[],
            keep_workspaces=False,
            prompt_timeout=1.0,
        )
    )
    assert summary["exit_code"] == 1
    assert len(procs) == 1 and procs[0].killed is True
    saved = json.loads(_out_json_for(tmp_path / "out", "deepseek", "base", "control").read_text())
    assert saved["run_status"] == "timeout"
    assert "Timeout" in saved["exception"]


@pytest.mark.usefixtures("fast_driver")
def test_main_exit_codes_and_allow_incomplete_and_resume_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    state = {"mode": "missing"}

    def behavior(cmd: list[str], kwargs: dict[str, Any]) -> _FakeProc:
        if state["mode"] == "missing":
            return _FakeProc(None, returncode=2)
        out_path = Path(cmd[cmd.index("--out-path") + 1])
        bench.write_json_atomic(
            out_path, _result_row(cmd[cmd.index("--model") + 1], "base", "control")
        )
        return _FakeProc(None, returncode=0)

    calls = _install_fake_exec(monkeypatch, behavior)
    base_argv = [
        str(SCRIPT_PATH),
        "--models",
        "deepseek",
        "--scenarios",
        "control",
        "--prompt-timeout",
        "1",
        "--out",
        str(out),
    ]
    monkeypatch.setattr(sys, "argv", base_argv)
    with pytest.raises(SystemExit) as exc_info:
        bench.main()
    assert exc_info.value.code == 1

    # allow_incomplete=True exits 0, and retries the failed cell on the next invocation.
    calls.clear()
    monkeypatch.setattr(sys, "argv", [*base_argv, "--allow-incomplete"])
    bench.main()  # no SystemExit
    assert len(calls) == 1

    state["mode"] = "ok"
    monkeypatch.setattr(sys, "argv", base_argv)
    bench.main()  # retry of previously failed cell now succeeds -> exit 0 (no raise)
    assert len(calls) == 2

    # Fully valid resume skips workers entirely.
    calls.clear()
    bench.main()
    assert calls == []


@pytest.mark.usefixtures("fast_driver")
def test_driver_resolves_relative_arm_snippet_to_absolute_for_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launch_dir = tmp_path / "launch"
    launch_dir.mkdir()
    snippet_file = launch_dir / "candidate.md"
    snippet_file.write_text("- **Show the work visually.** custom test bullet\n", encoding="utf-8")
    monkeypatch.chdir(launch_dir)

    captured_cmds: list[list[str]] = []

    def snippet_behavior(cmd: list[str], kwargs: dict[str, Any]) -> _FakeProc:
        captured_cmds.append(list(cmd))
        # Worker runs with a DIFFERENT cwd than launch_dir; relative paths would fail here.
        worker_cwd = Path(kwargs["cwd"])
        assert worker_cwd.resolve() != launch_dir.resolve()
        out_path = Path(cmd[cmd.index("--out-path") + 1])
        model_sel = cmd[cmd.index("--model") + 1]
        arm = cmd[cmd.index("--arm") + 1]
        scen = cmd[cmd.index("--scenario") + 1]
        bench.write_json_atomic(out_path, _result_row(model_sel, arm, scen))
        return _FakeProc(None, returncode=0)

    calls = _install_fake_exec(monkeypatch, snippet_behavior)
    summary = asyncio.run(
        bench.run_driver(
            worktree=tmp_path,
            out=tmp_path / "out",
            auth_db=tmp_path / "auth.db",
            jobs=1,
            arms=["base", "ex"],
            models=["openrouter/openai/gpt-6.3-astra"],
            scenarios=["control"],
            repeats=1,
            snippets={"ex": snippet_file.read_text().strip()},
            snippet_args=["ex=candidate.md"],
            keep_workspaces=False,
            prompt_timeout=5.0,
        )
    )
    assert summary["exit_code"] == 0
    assert len(calls) == 2
    expected_arg = f"ex={snippet_file.resolve()}"
    for cmd in captured_cmds:
        idx = cmd.index("--arm-snippet")
        pair = cmd[idx + 1]
        assert pair == expected_arg
        path_part = Path(pair.partition("=")[2])
        assert path_part.is_absolute() and path_part.is_file()


@pytest.mark.usefixtures("fast_driver")
def test_main_worker_relative_snippet_uses_startup_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even direct --worker invocations resolve relative snippets before chdir."""
    launch_dir = tmp_path / "launch"
    launch_dir.mkdir()
    (launch_dir / "candidate.md").write_text("custom bullet", encoding="utf-8")
    seen: dict[str, Any] = {}

    async def fake_run_worker(*args: Any, **kwargs: Any) -> dict[str, Any]:
        seen["snippets"] = args[6]
        # Simulate worker changing cwd during execution.
        other = tmp_path / "elsewhere"
        other.mkdir(exist_ok=True)
        monkeypatch.chdir(other)
        return {"run_status": "ok"}

    monkeypatch.chdir(launch_dir)
    monkeypatch.setattr(bench, "run_worker", fake_run_worker)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT_PATH),
            "--worker",
            "--model",
            "openrouter/openai/gpt-6.3-astra",
            "--arm",
            "ex",
            "--scenario",
            "control",
            "--out-path",
            "result.json",
            "--temp-root",
            str(tmp_path / "troot"),
            "--arm-snippet",
            "ex=candidate.md",
        ],
    )
    bench.main()
    assert seen["snippets"] == {"ex": "custom bullet"}


# ---------------------------------------------------------------------------
# Provider stream errors, abort signals, score versioning and legacy resume
# ---------------------------------------------------------------------------


def _assistant_msg(text: str, stop_reason: str) -> Any:
    from local_operator.harness.types import Content, Message, TextContent

    content: list[Content] = [TextContent(text=text)] if text else []
    return Message(role="assistant", content=content, stop_reason=stop_reason)


def test_score_events_flags_error_stop_and_agent_end_error(tmp_path: Path) -> None:
    from local_operator.harness.types import (
        AgentEndEvent,
        MessageEndEvent,
        TurnEndEvent,
    )

    msg = _assistant_msg("", "error")
    events = [
        MessageEndEvent(message=msg),
        TurnEndEvent(message=msg),
        AgentEndEvent(
            messages=[msg],
            error="No API key configured for provider 'openrouter'",
        ),
    ]
    # exc=None, no message error_message: pre-fix scorer returned ok=True here.
    score = bench.score_events(events, str(tmp_path))
    assert score["ok"] is False
    assert score["score_version"] == bench.SCORE_VERSION
    assert score["errors"]
    assert score["stream_errors"]
    assert any("No API key configured for provider 'openrouter'" in e for e in score["errors"])
    # One failure must not emit 3 duplicate strings from Message/Turn/AgentEnd events.
    assert len(score["stream_errors"]) == len(set(score["stream_errors"]))
    assert sum("stop_reason='error'" in e for e in score["stream_errors"]) == 1
    assert bench.classify_run_status(None, score) == "error"

    # Explicit prompt timeout exception still wins over mid-prompt abort signals.
    abort_score = bench.score_events(
        [
            MessageEndEvent(message=_assistant_msg("partial", "aborted")),
            AgentEndEvent(aborted=True),
        ],
        str(tmp_path),
    )
    assert abort_score["stream_errors"]
    assert bench.classify_run_status("TimeoutError: ", abort_score) == "timeout"
    assert bench.classify_run_status(None, abort_score) == "error"


@pytest.mark.parametrize("stop_reason", ["stop", "end_turn"])
def test_score_events_empty_or_short_text_alone_is_not_error(
    tmp_path: Path, stop_reason: str
) -> None:
    from local_operator.harness.types import (
        AgentEndEvent,
        MessageEndEvent,
        TurnEndEvent,
    )

    for text in ("", "ok"):
        msg = _assistant_msg(text, stop_reason)
        events = [
            MessageEndEvent(message=msg),
            TurnEndEvent(message=msg),
            AgentEndEvent(messages=[msg], error=None),
        ]
        score = bench.score_events(events, str(tmp_path))
        assert score["stream_errors"] == []
        assert score["errors"] == []
        assert score["ok"] is True
        assert score["score_version"] == bench.SCORE_VERSION
        assert bench.classify_run_status(None, score) == "ok"
        assert bench.is_valid_result(
            {
                "model": "deepseek/deepseek-flash",
                "arm": "base",
                "scenario": "control",
                "run_status": "ok",
                "exception": None,
                "score": score,
            }
        )


@pytest.mark.usefixtures("fast_driver")
def test_driver_resume_reruns_legacy_unversioned_ok_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    mkey = "openrouter/openai/gpt-6.3-astra"
    out_json = _out_json_for(out, mkey, "ex", "control", 0)

    # Pre-fix misclassified record: claims ok with no score_version and empty text.
    legacy = {
        "model": mkey,
        "arm": "ex",
        "scenario": "control",
        "run_status": "ok",
        "exception": None,
        "finished_at": "2026-01-01T00:00:00+00:00",
        "score": {"ok": True, "errors": [], "final_text": ""},
    }
    bench.write_json_atomic(out_json, legacy)
    assert bench.is_valid_result(legacy) is False

    from local_operator.harness.types import AgentEndEvent

    state = {"mode": "provider_error"}

    def behavior(cmd: list[str], kwargs: dict[str, Any]) -> _FakeProc:
        out_path = Path(cmd[cmd.index("--out-path") + 1])
        model_sel = cmd[cmd.index("--model") + 1]
        arm = cmd[cmd.index("--arm") + 1]
        scen = cmd[cmd.index("--scenario") + 1]
        if state["mode"] == "provider_error":
            row = _result_row(model_sel, arm, scen, run_status="error")
            row["score"] = bench.score_events(
                [AgentEndEvent(error="No API key configured for provider 'openrouter'")],
                str(tmp_path),
            )
            bench.write_json_atomic(out_path, row)
            return _FakeProc(None, returncode=1)
        bench.write_json_atomic(out_path, _result_row(model_sel, arm, scen))
        return _FakeProc(None, returncode=0)

    calls = _install_fake_exec(monkeypatch, behavior)
    common = dict(
        worktree=tmp_path,
        out=out,
        auth_db=tmp_path / "auth.db",
        jobs=1,
        arms=["ex"],
        models=[mkey],
        scenarios=["control"],
        repeats=1,
        snippets={"ex": "custom bullet"},
        snippet_args=[],
        keep_workspaces=False,
        prompt_timeout=10.0,
    )

    # 1) Legacy record is deleted and re-run, not skipped on resume.
    summary = asyncio.run(bench.run_driver(**common))
    assert len(calls) == 1
    assert summary["exit_code"] == 1
    assert summary["totals"] == {"attempted": 1, "valid": 0, "failed": 1, "missing": 0}
    first = json.loads(out_json.read_text(encoding="utf-8"))
    assert first["run_status"] == "error"
    assert first["score"]["ok"] is False
    assert first["score"]["score_version"] == bench.SCORE_VERSION
    assert first["finished_at"] != legacy["finished_at"]
    assert first["attempt"] == 2

    # 2) Failed record is retried on next invocation and rewritten with fresh stamp.
    state["mode"] = "ok"
    summary2 = asyncio.run(bench.run_driver(**common))
    assert len(calls) == 2
    assert summary2["exit_code"] == 0
    assert summary2["totals"]["valid"] == 1
    second = json.loads(out_json.read_text(encoding="utf-8"))
    assert second["run_status"] == "ok"
    assert second["score"]["score_version"] == bench.SCORE_VERSION
    assert second["attempt"] == 3
    assert second["finished_at"] > first["finished_at"]

    # 3) Current-version valid record is now reused on resume.
    summary3 = asyncio.run(bench.run_driver(**common))
    assert len(calls) == 2
    assert summary3["exit_code"] == 0


@pytest.mark.usefixtures("fast_driver")
def test_driver_child_env_disables_notifications(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.tui.notify import ENV_DISABLE, notifications_enabled

    monkeypatch.delenv(ENV_DISABLE, raising=False)
    monkeypatch.delenv("LOCAL_OPERATOR_NO_DESKTOP_LAUNCH", raising=False)

    def ok_behavior(cmd: list[str], kwargs: dict[str, Any]) -> _FakeProc:
        out_path = Path(cmd[cmd.index("--out-path") + 1])
        model_sel = cmd[cmd.index("--model") + 1]
        arm = cmd[cmd.index("--arm") + 1]
        scen = cmd[cmd.index("--scenario") + 1]
        bench.write_json_atomic(out_path, _result_row(model_sel, arm, scen))
        return _FakeProc(None, returncode=0)

    calls = _install_fake_exec(monkeypatch, ok_behavior)
    summary = asyncio.run(
        bench.run_driver(
            worktree=tmp_path,
            out=tmp_path / "out",
            auth_db=tmp_path / "auth.db",
            jobs=1,
            arms=["base"],
            models=["test/model"],
            scenarios=["control"],
            repeats=1,
            snippets={},
            snippet_args=[],
            keep_workspaces=False,
            prompt_timeout=1.0,
        )
    )
    assert summary["exit_code"] == 0
    assert len(calls) == 1
    child_env = calls[0]["kwargs"]["env"]
    assert child_env[ENV_DISABLE] == "1"
    assert child_env["LOCAL_OPERATOR_NO_DESKTOP_LAUNCH"] == "1"
    assert notifications_enabled(child_env) is False


def test_run_worker_disables_notifications_before_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import local_operator
    from local_operator.tui.notify import ENV_DISABLE, notifications_enabled

    monkeypatch.delenv(ENV_DISABLE, raising=False)
    monkeypatch.setenv("BENCH_FIXTURES", str(tmp_path / "fixtures"))

    seen: list[bool] = []

    class _FakeStream:
        async def close(self) -> None:
            return None

    class _FakeAuth:
        def __init__(self, _path: Path) -> None:
            pass

        def close(self) -> None:
            return None

    class _FakeSession:
        def __init__(self, **_kwargs: Any) -> None:
            seen.append(notifications_enabled())

        def subscribe(self, _cb: Any) -> None:
            return None

        async def prompt(self, *_args: Any, **_kwargs: Any) -> None:
            seen.append(notifications_enabled())

        async def dispose(self) -> None:
            return None

    class _FakeSpec:
        def model_copy(self, **_kwargs: Any) -> _FakeSpec:
            return self

    monkeypatch.setattr(
        "local_operator.model.configure.create_stream_fn", lambda *_a, **_k: _FakeStream()
    )
    monkeypatch.setattr(
        "local_operator.model.configure.build_model_spec", lambda *_a, **_k: _FakeSpec()
    )
    monkeypatch.setattr("local_operator.providers.auth_store.AuthStore", _FakeAuth)
    monkeypatch.setattr("local_operator.session.session.Session", _FakeSession)
    monkeypatch.setattr("local_operator.session.transcript.Transcript", lambda _p: object())
    monkeypatch.setattr("local_operator.guides.discovery.discover_guides", lambda: [])
    monkeypatch.setattr("local_operator.guides.discovery.guides_available", lambda *_a: [])
    monkeypatch.setattr("local_operator.guides.discovery.make_guide_resolver", lambda _m: None)
    monkeypatch.setattr("local_operator.tools.registry.create_tools", lambda *_a, **_k: [])
    monkeypatch.setattr(
        "local_operator.prompts_api.build_system_blocks", lambda *_a, **_k: ["base"]
    )

    worktree = Path(local_operator.__file__).resolve().parent.parent
    result = asyncio.run(
        bench.run_worker(
            worktree=worktree,
            model_sel="test/model",
            arm="base",
            scenario="control",
            out_path=tmp_path / "worker-out" / "result.json",
            auth_db=tmp_path / "auth.db",
            custom_bullets={},
            keep_workspaces=True,
            temp_root=tmp_path / "worker-temp",
            prompt_timeout=1.0,
        )
    )
    assert result["exception"] is None, result
    assert seen == [False, False]
    assert os.environ[ENV_DISABLE] == "1"
    assert notifications_enabled() is False
