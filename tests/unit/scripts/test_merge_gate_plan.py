"""Unit tests for the risk-tiered PR merge-gate planner (`scripts/merge_gate_plan.py`)."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from scripts import merge_gate_plan

REPO = Path(__file__).resolve().parents[3]


def _write(root: Path, rel: str, content: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(content), encoding="utf-8")


def _make_repo(tmp_path: Path) -> Path:
    _write(tmp_path, "pyproject.toml", '[project]\nname = "local-operator"\nversion = "0.1.0"\n')
    _write(tmp_path, "local_operator/__init__.py", "")
    _write(tmp_path, "local_operator/asks/__init__.py", "")
    _write(tmp_path, "local_operator/asks/queue.py", "def enqueue():\n    return 1\n")
    _write(tmp_path, "local_operator/tui/__init__.py", "")
    _write(tmp_path, "local_operator/tui/app.py", "class OperatorApp:\n    pass\n")
    _write(tmp_path, "local_operator/tui/widget.py", "class Widget:\n    pass\n")
    _write(tmp_path, "local_operator/session/__init__.py", "")
    _write(tmp_path, "local_operator/session/session.py", "class Session:\n    pass\n")
    _write(tmp_path, "local_operator/orphan_mod.py", "X = 1\n")
    _write(tmp_path, "scripts/helper.py", "def run():\n    return 1\n")
    _write(
        tmp_path,
        "tests/unit/asks/test_queue.py",
        (
            "from local_operator.asks.queue import enqueue\n\n"
            "def test_q():\n    assert enqueue() == 1\n"
        ),
    )
    _write(
        tmp_path,
        "tests/unit/tui/test_widget.py",
        "from local_operator.tui.widget import Widget\n\ndef test_w():\n    assert Widget\n",
    )
    _write(
        tmp_path,
        "tests/unit/tui/test_boot_wait.py",
        "from local_operator.tui.app import OperatorApp\n\ndef test_b():\n    assert OperatorApp\n",
    )
    _write(
        tmp_path,
        "tests/unit/session/test_session.py",
        "from local_operator.session.session import Session\n\ndef test_s():\n    assert Session\n",
    )
    _write(
        tmp_path,
        "tests/unit/test_config.py",
        "def test_cfg():\n    assert True\n",
    )
    _write(
        tmp_path,
        "tests/unit/scripts/test_helper.py",
        "from scripts.helper import run\n\ndef test_h():\n    assert run() == 1\n",
    )
    _write(tmp_path, "tests/e2e/test_tui_e2e.py", "def test_e2e():\n    assert True\n")
    _write(tmp_path, "tests/e2e/test_fork_e2e.py", "def test_fork():\n    assert True\n")
    _write(
        tmp_path,
        "tests/durations.json",
        json.dumps(
            {
                "durations": {
                    "tests/unit/asks/test_queue.py": 1.0,
                    "tests/unit/tui/test_widget.py": 2.0,
                    "tests/unit/tui/test_boot_wait.py": 1.5,
                    "tests/unit/session/test_session.py": 10.0,
                    "tests/unit/test_config.py": 5.0,
                    "tests/unit/scripts/test_helper.py": 1.0,
                },
                "fallback_seconds": 5.0,
            }
        ),
    )
    return tmp_path


def test_core_smoke_and_e2e_packs_exist_in_real_repo() -> None:
    """Every curated smoke target in CORE_SMOKE_PACK and CORE_E2E_SMOKE must exist."""
    missing_unit = [p for p in merge_gate_plan.CORE_SMOKE_PACK if not (REPO / p).is_file()]
    missing_e2e = [p for p in merge_gate_plan.CORE_E2E_SMOKE if not (REPO / p).is_file()]
    assert not missing_unit, f"missing CORE_SMOKE_PACK files: {missing_unit}"
    assert not missing_e2e, f"missing CORE_E2E_SMOKE files: {missing_e2e}"


@pytest.mark.parametrize("event", ["push", "schedule", "workflow_dispatch"])
def test_non_pr_events_always_run_full_suite(tmp_path: Path, event: str) -> None:
    repo = _make_repo(tmp_path)
    p = merge_gate_plan.plan(repo, event=event, base="HEAD^", changed_paths=["docs/a.md"])
    assert (p.tier, p.lane, p.shards, p.e2e_mode, p.e2e_shards) == (
        "full",
        "full",
        (0, 1, 2, 3, 4, 5),
        "full",
        (0, 1),
    )


def test_tier0_skips_docs_and_verified_release_bumps(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    docs = merge_gate_plan.plan(
        repo, event="pull_request", base="HEAD^", changed_paths=["docs/guide.md"]
    )
    assert (docs.tier, docs.lane, docs.run_unit, docs.run_e2e) == ("0", "skip", False, False)
    assert docs.shards == (0,)  # non-empty matrix placeholder, skipped by run_unit=false

    bump_diff = (
        '--- a/pyproject.toml\n+++ b/pyproject.toml\n-version = "0.1.0"\n+version = "0.1.1"\n'
    )
    bump = merge_gate_plan.plan(
        repo,
        event="pull_request",
        base="HEAD^",
        changed_paths=["pyproject.toml"],
        pyproject_diff=bump_diff,
    )
    assert (bump.tier, bump.lane, bump.run_unit, bump.run_e2e) == ("0", "skip", False, False)


def test_tier1_tests_only_runs_single_shard_and_skips_unrelated_e2e(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    p = merge_gate_plan.plan(
        repo,
        event="pull_request",
        base="HEAD^",
        changed_paths=["tests/unit/asks/test_queue.py"],
    )
    assert p.tier == "1"
    assert p.lane == "tiered"
    assert p.run_unit is True
    assert p.shards == (0,)
    assert p.unit_shards == (("tests/unit/asks/test_queue.py",),)
    assert p.run_e2e is False
    assert p.e2e_mode == "skip"


def test_tier1_e2e_only_runs_changed_e2e_and_skips_unit(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    p = merge_gate_plan.plan(
        repo,
        event="pull_request",
        base="HEAD^",
        changed_paths=["tests/e2e/test_fork_e2e.py"],
    )
    assert p.tier == "1"
    assert p.run_unit is False
    assert p.run_e2e is True
    assert p.e2e_mode == "smoke"
    assert p.e2e_shards == (0,)
    assert p.e2e_targets == ("tests/e2e/test_fork_e2e.py",)


def test_tier2_non_hub_prod_skips_e2e_for_non_tui_and_runs_e2e_smoke_for_tui(
    tmp_path: Path,
) -> None:
    repo = _make_repo(tmp_path)
    asks = merge_gate_plan.plan(
        repo,
        event="pull_request",
        base="HEAD^",
        changed_paths=["local_operator/asks/queue.py"],
    )
    assert asks.tier == "2"
    assert asks.lane == "tiered"
    assert asks.shards == (0,)
    assert "tests/unit/asks/test_queue.py" in asks.unit_shards[0]
    assert asks.run_e2e is False

    tui = merge_gate_plan.plan(
        repo,
        event="pull_request",
        base="HEAD^",
        changed_paths=["local_operator/tui/widget.py"],
    )
    assert tui.tier == "2"
    assert tui.run_e2e is True
    assert tui.e2e_mode == "smoke"
    assert tui.e2e_shards == (0,)
    assert "tests/e2e/test_tui_e2e.py" in tui.e2e_targets


def test_tier2_unplaced_prod_file_escalates_safely_to_tier3b(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    p = merge_gate_plan.plan(
        repo,
        event="pull_request",
        base="HEAD^",
        changed_paths=["local_operator/asks/queue.py", "local_operator/orphan_mod.py"],
    )
    assert p.tier == "3b"
    assert p.lane == "full"
    assert p.shards == (0, 1, 2, 3, 4, 5)


def test_tier3a_hub_file_selects_owning_subsystem_plus_smoke_pack(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    p = merge_gate_plan.plan(
        repo,
        event="pull_request",
        base="HEAD^",
        changed_paths=["local_operator/session/session.py"],
    )
    assert p.tier == "3a"
    assert p.lane == "tiered"
    all_selected = {t for shard in p.unit_shards for t in shard}
    assert "tests/unit/session/test_session.py" in all_selected
    assert "tests/unit/test_config.py" in all_selected
    assert p.run_e2e is True
    assert p.e2e_mode == "smoke"
    assert p.e2e_shards == (0,)


@pytest.mark.parametrize(
    "path",
    [
        ".github/workflows/full-suite.yml",
        "conftest.py",
        "tests/conftest.py",
        "tests/unit/conftest.py",
        "tests/shard_stall_watchdog.py",
        "scripts/ci_scope.py",
        "scripts/merge_gate_plan.py",
        "uv.lock",
        "local_operator/paths.py",
        "local_operator/config.py",
    ],
)
def test_tier3b_hard_denylist_forces_full_suite(tmp_path: Path, path: str) -> None:
    repo = _make_repo(tmp_path)
    p = merge_gate_plan.plan(repo, event="pull_request", base="HEAD^", changed_paths=[path])
    assert p.tier == "3b"
    assert p.lane == "full"
    assert p.shards == (0, 1, 2, 3, 4, 5)
    assert p.e2e_mode == "full"
    assert p.e2e_shards == (0, 1)


def test_non_version_pyproject_edit_forces_tier3b(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    diff = '--- a/pyproject.toml\n+++ b/pyproject.toml\n+dependencies = ["httpx"]\n'
    p = merge_gate_plan.plan(
        repo,
        event="pull_request",
        base="HEAD^",
        changed_paths=["pyproject.toml"],
        pyproject_diff=diff,
    )
    assert p.tier == "3b" and p.lane == "full"


def test_run_full_suite_label_escalates_tier0_and_tier1_to_tier3b(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    p = merge_gate_plan.plan(
        repo,
        event="pull_request",
        base="HEAD^",
        labels=["merge-gate", "run-full-suite"],
        changed_paths=["docs/guide.md"],
    )
    assert p.tier == "3b"
    assert p.lane == "full"
    assert p.shards == (0, 1, 2, 3, 4, 5)


def test_cli_writes_outputs_and_plan_json(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    gh_out = tmp_path / "gh_out.txt"
    summary = tmp_path / "summary.md"
    plan_file = tmp_path / "plan.json"
    rc = merge_gate_plan.main(
        [
            "--event",
            "push",
            "--base",
            "HEAD^",
            "--root",
            str(repo),
            "--plan-out",
            str(plan_file),
            "--github-output",
            str(gh_out),
            "--summary",
            str(summary),
        ]
    )
    assert rc == 0
    out_map = dict(line.split("=", 1) for line in gh_out.read_text().splitlines() if "=" in line)
    assert out_map["tier"] == "full"
    assert out_map["shards_json"] == "[0, 1, 2, 3, 4, 5]"
    payload = json.loads(plan_file.read_text())
    assert payload["lane"] == "full"
    assert "Merge gate plan: Tier FULL" in summary.read_text()
