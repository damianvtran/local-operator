"""Unit tests for the risk-tiered PR merge-gate planner (`scripts/merge_gate_plan.py`)."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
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
    """Every curated smoke target and static reader target must exist in the real repo."""
    import ast
    import re

    missing_unit = [p for p in merge_gate_plan.CORE_SMOKE_PACK if not (REPO / p).is_file()]
    missing_e2e = [p for p in merge_gate_plan.CORE_E2E_SMOKE if not (REPO / p).is_file()]
    missing_server_e2e = [
        p for p in merge_gate_plan.DESKTOP_SERVER_E2E_SMOKE if not (REPO / p).is_file()
    ]
    assert not missing_unit, f"missing CORE_SMOKE_PACK files: {missing_unit}"
    assert not missing_e2e, f"missing CORE_E2E_SMOKE files: {missing_e2e}"
    assert not missing_server_e2e, f"missing DESKTOP_SERVER_E2E_SMOKE files: {missing_server_e2e}"

    for source in merge_gate_plan.STATIC_SOURCE_READERS:
        assert (REPO / source).is_file(), f"missing static reader source: {source}"

    target_re = re.compile(r"tests/unit/[\w./\-]+\.py(?:::[\w.\[\]\-]+)?")
    for entry in (
        *merge_gate_plan.GLOBAL_TEST_READERS,
        *merge_gate_plan.GLOBAL_LONG_LIVED_PY_READERS,
        *merge_gate_plan.STATIC_SOURCE_READERS.values(),
    ):
        assert target_re.fullmatch(entry), f"invalid static reader target: {entry}"
        file_part, *rest = entry.split("::", 1)
        path = REPO / file_part
        assert path.is_file(), f"missing static reader file: {file_part}"
        if rest:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            fn_names = {
                node.name
                for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            assert rest[0] in fn_names, f"missing static reader test function: {entry}"


@pytest.mark.parametrize("event", ["push", "schedule", "workflow_dispatch"])
def test_non_pr_events_always_run_full_suite(tmp_path: Path, event: str) -> None:
    repo = _make_repo(tmp_path)
    p = merge_gate_plan.plan(repo, event=event, base="HEAD^", changed_paths=["docs/a.md"])
    assert (p.tier, p.lane, p.shards, p.e2e_mode, p.e2e_shards) == (
        "full",
        "full",
        (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),
        "full",
        (0, 1, 2, 3),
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


@pytest.mark.xdist_group("real_repo_merge_gate")
def test_tier2_server_only_changes_run_desktop_e2e_smoke_on_one_linux_shard(
    tmp_path: Path,
) -> None:
    """PR #6089 regression: a server-only PR must never merge with `e2e=skip`.

    #6089 changed only `local_operator/server/` + unit tests, planned Tier 2
    `e2e=skip` (`run_e2e=False`), and skipped `tui-e2e` on its merge gate before
    turning main red on `test_desktop_ask_control_only.py`. Server-only changes
    must stay Tier 2 (no macOS, no full 2-shard e2e matrix) while running the
    desktop HTTP/ask e2e files on the single Linux smoke shard.
    """
    pr6089_files = [
        "local_operator/server/app.py",
        "local_operator/server/models/desktop_sessions.py",
        "local_operator/server/routes/desktop_answer_intents.py",
        "local_operator/server/routes/desktop_sessions.py",
        "local_operator/server/utils/answer_intents.py",
        "local_operator/server/utils/desktop_feed.py",
        "tests/unit/server/test_answer_refusal_disposition.py",
        "tests/unit/server/test_desktop_answer_intents.py",
        "tests/unit/server/test_desktop_sessions.py",
    ]
    p = merge_gate_plan.plan(REPO, event="pull_request", base="HEAD^", changed_paths=pr6089_files)
    assert p.tier == "2" and p.lane == "tiered", p.reason
    assert p.run_e2e is True and p.e2e_mode == "smoke", p.reason
    assert p.e2e_shards == (0,)
    assert len(p.e2e_targets) <= merge_gate_plan.MAX_SMOKE_E2E_FILES
    for target in merge_gate_plan.DESKTOP_SERVER_E2E_SMOKE:
        assert target in p.e2e_targets
    for smoke in merge_gate_plan.CORE_E2E_SMOKE:
        assert smoke in p.e2e_targets

    # Single desktop answer route file on a minimal synthetic repo.
    repo = _make_repo(tmp_path)
    _write(
        repo,
        "local_operator/server/routes/desktop_sessions.py",
        "async def answer():\n    return 1\n",
    )
    _write(
        repo,
        "tests/unit/server/test_desktop_sessions.py",
        "from local_operator.server.routes.desktop_sessions import answer\n\n"
        "def test_a():\n    assert answer\n",
    )
    single = merge_gate_plan.plan(
        repo,
        event="pull_request",
        base="HEAD^",
        changed_paths=["local_operator/server/routes/desktop_sessions.py"],
    )
    assert single.tier == "2", single.reason
    assert single.run_e2e is True and single.e2e_mode == "smoke"
    assert single.e2e_shards == (0,)

    # Server + non-server prod change stays e2e-armed (union only grows).
    combined = merge_gate_plan.plan(
        REPO,
        event="pull_request",
        base="HEAD^",
        changed_paths=[
            "local_operator/server/routes/desktop_sessions.py",
            "local_operator/asks/queue.py",
        ],
    )
    assert combined.run_e2e is True and combined.e2e_mode == "smoke"
    assert set(p.e2e_targets) <= set(combined.e2e_targets)

    # Pure docs stay Tier 0 skip with no e2e at all.
    docs = merge_gate_plan.plan(
        REPO,
        event="pull_request",
        base="HEAD^",
        changed_paths=["docs/guide.md"],
    )
    assert docs.tier == "0" and docs.lane == "skip"
    assert docs.run_e2e is False and docs.e2e_mode == "skip" and docs.e2e_targets == ()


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
    assert p.shards == (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)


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
    assert p.shards == (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
    assert p.e2e_mode == "full"
    assert p.e2e_shards == (0, 1, 2, 3)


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
    for paths, pyproject_diff in (
        (["docs/guide.md"], None),
        (["local_operator/mobile/web/src/App.tsx"], None),
        (
            ["pyproject.toml"],
            '--- a/pyproject.toml\n+++ b/pyproject.toml\n-version = "0.1.0"\n+version = "0.1.1"\n',
        ),
    ):
        p = merge_gate_plan.plan(
            repo,
            event="pull_request",
            base="HEAD^",
            labels=["merge-gate", "run-full-suite"],
            changed_paths=paths,
            pyproject_diff=pyproject_diff,
        )
        assert (p.tier, p.lane, p.run_unit, p.run_e2e, p.shards, p.e2e_shards) == (
            "3b",
            "full",
            True,
            True,
            (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),
            (0, 1, 2, 3),
        )


def test_tier2_and_tier3a_include_changed_e2e_tests_and_escalate_helpers(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    _write(repo, "tests/e2e/test_desktop_controls.py", "def test_dc():\n    assert True\n")
    _write(repo, "tests/e2e/test_sidebar_display_e2e.py", "def test_sb():\n    assert True\n")
    _write(repo, "tests/e2e/watchdog.py", "TIMEOUT = 10\n")

    # Tier 2 non-TUI prod + non-smoke e2e test must still run the changed e2e test.
    p_asks = merge_gate_plan.plan(
        repo,
        event="pull_request",
        base="HEAD^",
        changed_paths=["local_operator/asks/queue.py", "tests/e2e/test_desktop_controls.py"],
    )
    assert p_asks.tier == "2"
    assert p_asks.run_e2e is True
    assert p_asks.e2e_mode == "smoke"
    assert "tests/e2e/test_desktop_controls.py" in p_asks.e2e_targets

    # Tier 2 TUI prod + non-smoke e2e test runs BOTH CORE_E2E_SMOKE and the changed e2e test.
    p_tui = merge_gate_plan.plan(
        repo,
        event="pull_request",
        base="HEAD^",
        changed_paths=["local_operator/tui/widget.py", "tests/e2e/test_desktop_controls.py"],
    )
    assert p_tui.tier == "2"
    assert p_tui.e2e_mode == "smoke"
    assert "tests/e2e/test_tui_e2e.py" in p_tui.e2e_targets
    assert "tests/e2e/test_desktop_controls.py" in p_tui.e2e_targets

    # Tier 3A hub + non-smoke e2e test runs BOTH CORE_E2E_SMOKE and the changed e2e test.
    p_hub = merge_gate_plan.plan(
        repo,
        event="pull_request",
        base="HEAD^",
        changed_paths=["local_operator/tui/app.py", "tests/e2e/test_sidebar_display_e2e.py"],
    )
    assert p_hub.tier == "3a"
    assert p_hub.e2e_mode == "smoke"
    assert "tests/e2e/test_tui_e2e.py" in p_hub.e2e_targets
    assert "tests/e2e/test_sidebar_display_e2e.py" in p_hub.e2e_targets

    # Non-test e2e helper escalates e2e to full in both Tier 2 and Tier 3A.
    for prod in ("local_operator/asks/queue.py", "local_operator/tui/app.py"):
        p_helper = merge_gate_plan.plan(
            repo,
            event="pull_request",
            base="HEAD^",
            changed_paths=[prod, "tests/e2e/watchdog.py"],
        )
        assert p_helper.run_e2e is True
        assert p_helper.e2e_mode == "full"
        assert p_helper.e2e_shards == (0, 1, 2, 3)
        assert p_helper.e2e_targets == ()


@pytest.mark.xdist_group("real_repo_merge_gate")
def test_tier1_mirrors_root_script_tests_and_escalates_unmapped_scripts_and_aux(
    tmp_path: Path,
) -> None:
    repo = _make_repo(tmp_path)
    _write(repo, "scripts/slim_wheel.py", "def slim():\n    return 1\n")
    _write(repo, "tests/unit/test_slim_wheel.py", "def test_slim():\n    assert True\n")
    _write(repo, "scripts/ci_install_ripgrep.sh", "#!/usr/bin/env bash\necho ok\n")
    _write(repo, "benchmarks/harness_cost/publication.py", "X = 1\n")

    slim = merge_gate_plan.plan(
        repo, event="pull_request", base="HEAD^", changed_paths=["scripts/slim_wheel.py"]
    )
    assert slim.tier == "1"
    assert slim.lane == "tiered"
    assert slim.run_unit is True
    assert "tests/unit/test_slim_wheel.py" in slim.unit_shards[0]

    # Real repo verification for scripts/slim_wheel.py -> tests/unit/test_slim_wheel.py.
    slim_real = merge_gate_plan.plan(
        REPO, event="pull_request", base="HEAD^", changed_paths=["scripts/slim_wheel.py"]
    )
    assert slim_real.tier == "1"
    assert slim_real.run_unit is True
    assert "tests/unit/test_slim_wheel.py" in {t for s in slim_real.unit_shards for t in s}

    # Unmapped executable scripts and benchmarks must NEVER silently downgrade to Tier 0 SKIP.
    for unmapped in (
        ["scripts/ci_install_ripgrep.sh"],
        ["benchmarks/harness_cost/publication.py"],
        ["tests/unit/asks/test_queue.py", "scripts/ci_install_ripgrep.sh"],
        ["local_operator/asks/queue.py", "benchmarks/harness_cost/publication.py"],
    ):
        p = merge_gate_plan.plan(repo, event="pull_request", base="HEAD^", changed_paths=unmapped)
        assert p.tier == "3b", (unmapped, p)
        assert p.lane == "full", (unmapped, p)
        assert p.run_unit is True


def test_multiline_imports_detected_for_direct_importers(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    _write(repo, "local_operator/asks/extra.py", "def run():\n    return 1\n")
    _write(
        repo,
        "tests/unit/test_multiline_consumer.py",
        "from local_operator.asks import (\n    extra,\n)\n\ndef test_m():\n    assert extra\n",
    )
    p = merge_gate_plan.plan(
        repo,
        event="pull_request",
        base="HEAD^",
        changed_paths=["local_operator/asks/extra.py"],
    )
    assert p.tier == "2"
    all_selected = {t for s in p.unit_shards for t in s}
    assert "tests/unit/test_multiline_consumer.py" in all_selected


def test_tier3a_pulls_in_subdir_tests_when_conftest_edited_alongside_hub(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    _write(repo, "tests/unit/asks/conftest.py", "# subdir fixture\n")
    p = merge_gate_plan.plan(
        repo,
        event="pull_request",
        base="HEAD^",
        changed_paths=["local_operator/session/session.py", "tests/unit/asks/conftest.py"],
    )
    assert p.tier == "3a"
    all_selected = {t for s in p.unit_shards for t in s}
    assert "tests/unit/asks/test_queue.py" in all_selected


@pytest.mark.xdist_group("real_repo_merge_gate")
def test_hub_file_never_downgrades_unplaced_files_from_tier3b_to_tier3a(tmp_path: Path) -> None:
    """Adding a HUB_FILE must never weaken a Tier 3B unplaced-file escalation to Tier 3A."""
    repo = _make_repo(tmp_path)
    _write(repo, "local_operator/prompts_md/system.md", "# prompt\n")
    _write(repo, "scripts/ci_install_ripgrep.sh", "#!/usr/bin/env bash\necho ok\n")
    _write(repo, "benchmarks/harness_cost/publication.py", "X = 1\n")
    _write(repo, "tests/unit/fixtures/data.json", "{}\n")

    for unplaced in (
        "local_operator/prompts_md/system.md",
        "local_operator/orphan_mod.py",
        "scripts/ci_install_ripgrep.sh",
        "benchmarks/harness_cost/publication.py",
        "tests/unit/fixtures/data.json",
    ):
        alone = merge_gate_plan.plan(
            repo, event="pull_request", base="HEAD^", changed_paths=[unplaced]
        )
        with_hub = merge_gate_plan.plan(
            repo,
            event="pull_request",
            base="HEAD^",
            changed_paths=["local_operator/session_factory.py", unplaced],
        )
        assert alone.tier == "3b" and alone.lane == "full", (unplaced, alone)
        assert with_hub.tier == "3b" and with_hub.lane == "full", (unplaced, with_hub)
        assert with_hub.shards == (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
        assert with_hub.e2e_mode == "full"

    # Real-repo regression pin for PR #4880 (system.md + session_factory.py).
    real_plan = merge_gate_plan.plan(
        REPO,
        event="pull_request",
        base="HEAD^",
        changed_paths=[
            "local_operator/prompts_md/system.md",
            "local_operator/prompts_api.py",
            "local_operator/session_factory.py",
        ],
    )
    assert real_plan.tier == "3b" and real_plan.lane == "full"
    assert "local_operator/prompts_md/system.md" in real_plan.reason


@pytest.mark.xdist_group("real_repo_merge_gate")
def test_tier3a_retains_i18n_aux_mirror_subdir_fixtures_and_global_readers(
    tmp_path: Path,
) -> None:
    """When all non-hub files ARE placed, Tier 3A retains their test coverage."""
    repo = _make_repo(tmp_path)
    _write(repo, "i18n/en.json", '{"hello": "hi"}\n')
    _write(repo, "tests/unit/i18n/test_catalog.py", "def test_i18n():\n    assert True\n")
    _write(repo, "tests/unit/asks/fixture.json", '{"ok": true}\n')
    _write(repo, "local_operator/dynamic_mod.py", "VAL = 1\n")
    _write(
        repo,
        "tests/unit/test_dynamic_mod.py",
        "import importlib\n\ndef test_dyn():\n    assert importlib.import_module('math')\n",
    )
    _write(repo, "benchmarks/checked.py", "SCORE = 1\n")
    _write(
        repo,
        "tests/unit/test_checked_bench.py",
        "from benchmarks.checked import SCORE\n\ndef test_b():\n    assert SCORE == 1\n",
    )

    p = merge_gate_plan.plan(
        repo,
        event="pull_request",
        base="HEAD^",
        changed_paths=[
            "local_operator/session/session.py",
            "i18n/en.json",
            "tests/unit/asks/fixture.json",
            "local_operator/dynamic_mod.py",
            "benchmarks/checked.py",
        ],
    )
    assert p.tier == "3a" and p.lane == "tiered"
    all_selected = {t for s in p.unit_shards for t in s}
    assert "tests/unit/i18n/test_catalog.py" in all_selected
    assert "tests/unit/asks/test_queue.py" in all_selected
    assert "tests/unit/test_dynamic_mod.py" in all_selected
    assert "tests/unit/test_checked_bench.py" in all_selected

    # Real-repo checks: hub + i18n keeps i18n unit suite; hub + unit test keeps global readers.
    real_i18n = merge_gate_plan.plan(
        REPO,
        event="pull_request",
        base="HEAD^",
        changed_paths=["local_operator/session_factory.py", "i18n/en.json"],
    )
    assert real_i18n.tier == "3a"
    real_i18n_sel = {t for s in real_i18n.unit_shards for t in s}
    assert any(t.startswith("tests/unit/i18n/") for t in real_i18n_sel)

    real_unit = merge_gate_plan.plan(
        REPO,
        event="pull_request",
        base="HEAD^",
        changed_paths=["local_operator/session_factory.py", "tests/unit/asks/test_queue.py"],
    )
    assert real_unit.tier == "3a"
    real_unit_sel = {t for s in real_unit.unit_shards for t in s}
    for reader in merge_gate_plan.GLOBAL_TEST_READERS:
        file_part = reader.split("::", 1)[0]
        assert reader in real_unit_sel or file_part in real_unit_sel


@pytest.mark.xdist_group("real_repo_merge_gate")
def test_tier3a_bounds_high_fanout_modules_and_preserves_monotonicity() -> None:
    """High-fan-out modules stay bounded inside Tier 3A without dropping Tier 2 tests."""
    tui_init = merge_gate_plan.plan(
        REPO,
        event="pull_request",
        base="HEAD^",
        changed_paths=["local_operator/tui/__init__.py"],
    )
    assert tui_init.tier == "3a" and tui_init.lane == "tiered"
    tui_init_sel = {t for s in tui_init.unit_shards for t in s}
    assert len(tui_init_sel) < 250, len(tui_init_sel)
    assert tui_init.projected_unit_seconds < 4000.0, tui_init.projected_unit_seconds

    # Pairing a high-fan-out module with a HUB_FILE remains strictly set-monotonic.
    tui_init_plus_app = merge_gate_plan.plan(
        REPO,
        event="pull_request",
        base="HEAD^",
        changed_paths=["local_operator/tui/__init__.py", "local_operator/tui/app.py"],
    )
    assert tui_init_plus_app.tier == "3a"
    assert tui_init_sel <= {t for s in tui_init_plus_app.unit_shards for t in s}

    # Normal Tier 2 TUI module retains 100% of direct importers when paired with a hub.
    theme_alone = merge_gate_plan.plan(
        REPO,
        event="pull_request",
        base="HEAD^",
        changed_paths=["local_operator/tui/theme.py"],
    )
    theme_plus_app = merge_gate_plan.plan(
        REPO,
        event="pull_request",
        base="HEAD^",
        changed_paths=["local_operator/tui/theme.py", "local_operator/tui/app.py"],
    )
    assert theme_alone.tier == "2" and theme_plus_app.tier == "3a"
    assert {t for s in theme_alone.unit_shards for t in s} <= {
        t for s in theme_plus_app.unit_shards for t in s
    }

    # Cross-subsystem high-fan-out module keeps owning subsystem + bounded extras.
    transcript = merge_gate_plan.plan(
        REPO,
        event="pull_request",
        base="HEAD^",
        changed_paths=["local_operator/session/transcript.py"],
    )
    assert transcript.tier == "3a" and transcript.lane == "tiered"
    transcript_sel = {t for s in transcript.unit_shards for t in s}
    scanners = merge_gate_plan.affected_tests.tree_scan_tests(
        REPO, ["local_operator/session/transcript.py"]
    )
    assert any(t.startswith("tests/unit/session/") for t in transcript_sel)
    cross_subsys = [
        t
        for t in transcript_sel
        if not t.startswith("tests/unit/session/")
        and t not in merge_gate_plan.CORE_SMOKE_PACK
        and t not in merge_gate_plan.GLOBAL_LONG_LIVED_PY_READERS
        and t not in scanners  # selected for what they read, outside the import cap
    ]
    assert len(cross_subsys) <= merge_gate_plan.TIER3A_FANOUT_MAX_FILES, len(cross_subsys)
    # The budget bounds importer fan-out; scanners are a fixed extra on any change.
    weights, fallback = merge_gate_plan.shard_tests.load_weights(REPO / "tests/durations.json")
    fan_out = transcript.projected_unit_seconds - sum(weights.get(t, fallback) for t in scanners)
    assert fan_out < 3200.0, fan_out
    for reader in merge_gate_plan.GLOBAL_LONG_LIVED_PY_READERS:
        file_part = reader.split("::", 1)[0]
        assert reader in transcript_sel or file_part in transcript_sel


@pytest.mark.xdist_group("real_repo_merge_gate")
def test_tier3a_reuses_precomputed_importers_for_non_app_tui_and_scales_shards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-app TUI files reuse precomputed importers; heavy Tier 3A plans scale to 3-4 shards."""
    scan_calls: list[tuple[int, list[str]]] = []
    orig_scan = merge_gate_plan._find_direct_importers_by_module

    def spy_scan(root: Path, unit_tests: list[str], mods: set[str]) -> dict[str, set[str]]:
        scan_calls.append((len(unit_tests), sorted(mods)))
        return orig_scan(root, unit_tests, mods)

    monkeypatch.setattr(merge_gate_plan, "_find_direct_importers_by_module", spy_scan)
    merge_gate_plan.plan(
        REPO,
        event="pull_request",
        base="HEAD^",
        changed_paths=["local_operator/session_factory.py", "local_operator/tui/theme.py"],
    )
    assert len(scan_calls) == 1, scan_calls

    # Synthetic heavy Tier 3A shard boundaries (ONE_SHARD_MAX_SECONDS=1500, TIER3A_MAX_SHARDS=6):
    # 2 (<=3000s), 3 (3001..4500s), 4 (4501..6000s), 6 (>7500s, clamped).
    monkeypatch.undo()
    repo = _make_repo(tmp_path)
    for i in range(6):
        _write(repo, f"tests/unit/session/test_heavy_{i}.py", "def test_h():\n    assert True\n")
    durations_path = repo / "tests" / "durations.json"
    base_data = json.loads(durations_path.read_text(encoding="utf-8"))
    for per_file_sec, expected_shards in (
        (450.0, 2),  # ~2715s <= 3000s
        (700.0, 3),  # ~4215s in (3000s, 4500s]
        (950.0, 4),  # ~5715s in (4500s, 6000s]
        (2500.0, 6),  # ~15015s clamped to TIER3A_MAX_SHARDS=6
    ):
        data = {"durations": dict(base_data["durations"]), "fallback_seconds": 5.0}
        for i in range(6):
            data["durations"][f"tests/unit/session/test_heavy_{i}.py"] = per_file_sec
        durations_path.write_text(json.dumps(data), encoding="utf-8")
        heavy = merge_gate_plan.plan(
            repo,
            event="pull_request",
            base="HEAD^",
            changed_paths=["local_operator/session/session.py"],
        )
        assert heavy.tier == "3a" and heavy.lane == "tiered"
        assert len(heavy.shards) == expected_shards
        assert len(heavy.unit_shards) == expected_shards


@pytest.mark.xdist_group("real_repo_merge_gate")
def test_tier1_to_tier3a_monotonicity_for_high_fanout_test_modules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """High-fan-out tests/** modules must never drop tests when paired with a HUB_FILE."""
    real_paths = (
        "tests/__init__.py",
        "tests/unit/tui/__init__.py",
        "tests/unit/session/__init__.py",
    )
    deleted_pilot = "tests/unit/tui/test_app_pilot.py"
    all_mods = {
        "tests",
        "tests.unit.tui",
        "tests.unit.session",
        "tests.unit.tui.test_app_pilot",
    }
    real_scan = merge_gate_plan._find_direct_importers_by_module
    cached_full: dict[str, set[str]] | None = None

    def _cached_scan(
        root: Path, unit_tests: list[str], target_modules: set[str]
    ) -> dict[str, set[str]]:
        nonlocal cached_full
        if root == REPO and target_modules <= all_mods:
            if cached_full is None:
                cached_full = real_scan(root, unit_tests, all_mods)
            unit_set = set(unit_tests)
            return {m: cached_full.get(m, set()) & unit_set for m in target_modules}
        return real_scan(root, unit_tests, target_modules)

    monkeypatch.setattr(merge_gate_plan, "_find_direct_importers_by_module", _cached_scan)

    for fp in real_paths:
        alone = merge_gate_plan.plan(REPO, event="pull_request", base="HEAD^", changed_paths=[fp])
        with_hub = merge_gate_plan.plan(
            REPO,
            event="pull_request",
            base="HEAD^",
            changed_paths=[fp, "local_operator/session_factory.py"],
        )
        s_alone = {t for s in alone.unit_shards for t in s}
        s_hub = {t for s in with_hub.unit_shards for t in s}
        dropped = [t for t in s_alone if t not in s_hub and t.split("::", 1)[0] not in s_hub]
        assert not dropped, (fp, len(dropped), dropped[:5])

    # Simulated deletion of a high-fan-out unit test helper preserves all direct importers.
    orig_is_file = Path.is_file
    target_del = (REPO / deleted_pilot).resolve()

    def _without_pilot(self: Path) -> bool:
        if self.resolve() == target_del:
            return False
        return orig_is_file(self)

    monkeypatch.setattr(Path, "is_file", _without_pilot)
    del_alone = merge_gate_plan.plan(
        REPO, event="pull_request", base="HEAD^", changed_paths=[deleted_pilot]
    )
    del_with_hub = merge_gate_plan.plan(
        REPO,
        event="pull_request",
        base="HEAD^",
        changed_paths=[deleted_pilot, "local_operator/session_factory.py"],
    )
    s_del_alone = {t for s in del_alone.unit_shards for t in s}
    s_del_hub = {t for s in del_with_hub.unit_shards for t in s}
    assert not [
        t for t in s_del_alone if t not in s_del_hub and t.split("::", 1)[0] not in s_del_hub
    ]


@pytest.mark.xdist_group("real_repo_merge_gate")
def test_select_select_guard_covers_allowlisted_files_and_skips_non_target_paths(
    tmp_path: Path,
) -> None:
    """Whole-file test_no_select_select.py runs on all ALLOWED files, never on non-targets."""
    from tests.unit import test_no_select_select

    guard_file = "tests/unit/test_no_select_select.py"
    for allowed_rel in sorted(test_no_select_select.ALLOWED):
        p = merge_gate_plan.plan(
            REPO, event="pull_request", base="HEAD^", changed_paths=[allowed_rel]
        )
        sel = {t for s in p.unit_shards for t in s}
        assert guard_file in sel, (allowed_rel, p.tier)

    # Editing the guard file itself selects it once with no nodeid duplicate.
    p_self = merge_gate_plan.plan(
        REPO, event="pull_request", base="HEAD^", changed_paths=[guard_file]
    )
    self_hits = [t for s in p_self.unit_shards for t in s if t.startswith(guard_file)]
    assert self_hits == [guard_file], self_hits

    # Non-target trees do not incur the whole-tree regex scan.
    for non_target in (
        "scripts/slim_wheel.py",
        "i18n/en.json",
        "local_operator/tui/local_operator.tcss",
        "docs/guide.md",
    ):
        p = merge_gate_plan.plan(
            REPO, event="pull_request", base="HEAD^", changed_paths=[non_target]
        )
        sel = {t for s in p.unit_shards for t in s}
        assert guard_file not in sel, (non_target, sel)

    # Tier 2 recomputes selected_weight after attaching global readers (1 -> 2 shards).
    repo = _make_repo(tmp_path)
    _write(repo, guard_file, "def test_no_select_select_outside_the_allowlist():\n    pass\n")
    _write(repo, "tests/unit/other/test_bulk.py", "def test_b():\n    assert True\n")
    durations_path = repo / "tests" / "durations.json"
    data = json.loads(durations_path.read_text(encoding="utf-8"))
    data["durations"]["tests/unit/other/test_bulk.py"] = 12000.0
    data["durations"]["tests/unit/asks/test_queue.py"] = 1495.0
    data["durations"][guard_file] = 13.0
    durations_path.write_text(json.dumps(data), encoding="utf-8")
    p_bump = merge_gate_plan.plan(
        repo, event="pull_request", base="HEAD^", changed_paths=["local_operator/asks/queue.py"]
    )
    assert p_bump.tier == "2" and p_bump.shards == (0, 1)
    assert p_bump.projected_unit_seconds == 1508.0


def test_static_slash_audit_follows_exact_source_changes(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    producer = "local_operator/session/runtime/serving.py"
    renderer = "local_operator/tui/app.py"
    neighbor = "local_operator/session/runtime/control.py"
    audit = "tests/unit/tui/test_noop_consumers.py"
    for source in (producer, neighbor):
        _write(repo, source, "value = 1\n")
        _write(
            repo,
            f"tests/unit/session/runtime/test_{Path(source).stem}.py",
            "def test_value():\n    pass\n",
        )
    # Model the audit's source reads, without imports that would make the planner find it anyway.
    _write(
        repo,
        audit,
        "from pathlib import Path\n\ndef test_audit():\n"
        f"    assert Path({producer!r}).read_text()\n"
        f"    assert Path({renderer!r}).read_text()\n",
    )

    for changed, tier, expected in (
        ([producer], "2", [audit]),
        ([renderer], "3a", [audit]),
        ([neighbor], "2", []),
        ([producer, "local_operator/session/session.py"], "3a", [audit]),
        ([producer, renderer, audit], "3a", [audit]),
    ):
        p = merge_gate_plan.plan(repo, event="pull_request", base="HEAD^", changed_paths=changed)
        assert p.tier == tier, (changed, p.reason)
        hits = [t for s in p.unit_shards for t in s if t.split("::", 1)[0] == audit]
        assert hits == expected, (changed, hits)


def test_deleted_test_importers_empty_i18n_and_global_reader_dedup(tmp_path: Path) -> None:
    """Pin deleted-test helper importers, empty i18n escalation, and reader deduplication."""
    repo = _make_repo(tmp_path)
    _write(
        repo,
        "tests/unit/asks/test_consumer.py",
        "from tests.unit.asks import test_removed\n\ndef test_c():\n    assert test_removed\n",
    )
    for base_paths, expected_tier in (
        (["local_operator/asks/queue.py", "tests/unit/asks/test_removed.py"], "2"),
        (["local_operator/session_factory.py", "tests/unit/asks/test_removed.py"], "3a"),
    ):
        p = merge_gate_plan.plan(repo, event="pull_request", base="HEAD^", changed_paths=base_paths)
        assert p.tier == expected_tier
        assert "tests/unit/asks/test_consumer.py" in {t for s in p.unit_shards for t in s}

    # Empty tests/unit/i18n/ escalates i18n edits to Tier 3B in both Tier 2 and Tier 3A.
    _write(repo, "i18n/en.json", '{"hi": "hello"}\n')
    for paths in (["i18n/en.json"], ["local_operator/session_factory.py", "i18n/en.json"]):
        p = merge_gate_plan.plan(repo, event="pull_request", base="HEAD^", changed_paths=paths)
        assert p.tier == "3b" and p.lane == "full"

    # GLOBAL_TEST_READERS is not duplicated as file::node when owning file is already selected.
    reader_node = merge_gate_plan.GLOBAL_TEST_READERS[0]
    reader_file = reader_node.split("::", 1)[0]
    _write(
        repo, reader_file, "def test_no_test_still_pins_the_retired_refusal_sentence():\n    pass\n"
    )
    for paths in (
        ["local_operator/asks/queue.py", reader_file],
        ["local_operator/session_factory.py", reader_file],
    ):
        p = merge_gate_plan.plan(repo, event="pull_request", base="HEAD^", changed_paths=paths)
        sel = {t for s in p.unit_shards for t in s}
        assert reader_file in sel and reader_node not in sel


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
    assert out_map["shards_json"] == "[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]"
    payload = json.loads(plan_file.read_text())
    assert payload["lane"] == "full"
    assert "Merge gate plan: Tier FULL" in summary.read_text()


def test_allow_version_only_pyproject_strips_intermediate_release_bump(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    (repo / "local_operator" / "alpha" / "mod.py").parent.mkdir(parents=True, exist_ok=True)
    (repo / "local_operator" / "alpha" / "mod.py").write_text("X = 1\n", encoding="utf-8")
    (repo / "tests" / "unit" / "alpha").mkdir(parents=True, exist_ok=True)
    (repo / "tests" / "unit" / "alpha" / "test_mod.py").write_text(
        "from local_operator.alpha import mod\ndef test_ok(): assert mod.X == 1\n",
        encoding="utf-8",
    )
    bump_diff = (
        "diff --git a/pyproject.toml b/pyproject.toml\n"
        "index 1111111..2222222 100644\n"
        "--- a/pyproject.toml\n"
        "+++ b/pyproject.toml\n"
        "@@ -4,7 +4,7 @@\n"
        " [project]\n"
        '-version = "0.118.17"\n'
        '+version = "0.118.18"\n'
    )

    # Default (regular PRs): pyproject.toml alongside code ALWAYS stays Tier 3B.
    default_plan = merge_gate_plan.plan(
        repo,
        event="pull_request",
        base="HEAD^",
        changed_paths=["pyproject.toml", "local_operator/alpha/mod.py"],
        pyproject_diff=bump_diff,
    )
    assert default_plan.tier == "3b" and default_plan.lane == "full"

    # Opt-in release-bump cumulative delta: plain 1-line version bump is ignored.
    scoped_plan = merge_gate_plan.plan(
        repo,
        event="pull_request",
        base="HEAD^",
        changed_paths=["pyproject.toml", "local_operator/alpha/mod.py"],
        pyproject_diff=bump_diff,
        allow_version_only_pyproject=True,
    )
    assert scoped_plan.tier == "2" and scoped_plan.lane == "tiered"

    # Version bump + inert docs -> Tier 0 skip.
    inert_plan = merge_gate_plan.plan(
        repo,
        event="pull_request",
        base="HEAD^",
        changed_paths=["pyproject.toml", "docs/notes.md"],
        pyproject_diff=bump_diff,
        allow_version_only_pyproject=True,
    )
    assert inert_plan.tier == "0" and inert_plan.lane == "skip"

    # Version bump alone -> Tier 0 skip.
    solo_plan = merge_gate_plan.plan(
        repo,
        event="pull_request",
        base="HEAD^",
        changed_paths=["pyproject.toml"],
        pyproject_diff=bump_diff,
        allow_version_only_pyproject=True,
    )
    assert solo_plan.tier == "0" and solo_plan.lane == "skip"

    # Non-version / unsafe pyproject diffs MUST fail closed to Tier 3B both when
    # paired with product code AND when `pyproject.toml` is the sole changed path.
    unsafe_diffs: list[str | None] = [
        None,
        "",
        bump_diff + '+    "httpx>=0.29",\n',
        bump_diff.replace("index 1111111..2222222 100644\n", "old mode 100644\nnew mode 100755\n"),
        bump_diff.replace("index 1111111..2222222 100644\n", "index 1111111..2222222 120000\n"),
        bump_diff.replace(
            "index 1111111..2222222 100644\n", "new file mode 100644\nindex 0000000..2222222\n"
        ),
        bump_diff.replace("--- a/pyproject.toml\n", "--- /dev/null\n"),
        bump_diff.replace("+++ b/pyproject.toml\n", "+++ /dev/null\n"),
        bump_diff.replace('+version = "0.118.18"\n', '+version = {attr = "pkg.__version__"}\n'),
        bump_diff + '-version = "1.0.0"\n+version = "1.0.1"\n',
        bump_diff + "diff --git a/other.toml b/other.toml\n",
        bump_diff.replace("a/pyproject.toml b/pyproject.toml", "a/other.toml b/pyproject.toml"),
        bump_diff.replace(
            '-version = "0.118.17"\n+version = "0.118.18"\n',
            '-version = "0.118.17"\n [tool.foo]\n+version = "0.118.18"\n',
        ),
        bump_diff.replace(
            '-version = "0.118.17"\n+version = "0.118.18"\n',
            '-version = "0.118.17"\n@@ -40,3 +40,3 @@\n [tool.foo]\n+version = "0.118.18"\n',
        ),
        bump_diff + "+++injected-inside-multiline-string\n",
        bump_diff + "---removed-inside-multiline-string\n",
        (
            "diff --git a/pyproject.toml b/pyproject.toml\n"
            "rename from other.toml\n"
            "rename to pyproject.toml\n"
            "--- a/other.toml\n"
            "+++ b/pyproject.toml\n"
            "@@ -1,2 +1,2 @@\n"
            '-version = "0.118.17"\n'
            '+version = "0.118.18"\n'
        ),
    ]
    for paths in (["pyproject.toml"], ["pyproject.toml", "local_operator/alpha/mod.py"]):
        for bad in unsafe_diffs:
            bad_plan = merge_gate_plan.plan(
                repo,
                event="pull_request",
                base="HEAD^",
                changed_paths=paths,
                pyproject_diff=bad,
                allow_version_only_pyproject=True,
            )
            assert bad_plan.tier == "3b" and bad_plan.lane == "full", (paths, bad)

    # `\ No newline at end of file` between adjacent `-` and `+` lines stays accepted.
    no_nl_diff = bump_diff.replace(
        '-version = "0.118.17"\n+version = "0.118.18"\n',
        '-version = "0.118.17"\n\\ No newline at end of file\n+version = "0.118.18"\n',
    )
    no_nl_plan = merge_gate_plan.plan(
        repo,
        event="pull_request",
        base="HEAD^",
        changed_paths=["pyproject.toml", "local_operator/alpha/mod.py"],
        pyproject_diff=no_nl_diff,
        allow_version_only_pyproject=True,
    )
    assert no_nl_plan.tier == "2" and no_nl_plan.lane == "tiered"


def test_cli_allow_version_only_pyproject_reads_real_git_diff(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    (repo / "pyproject.toml").write_text('[project]\nversion = "0.1.0"\n', encoding="utf-8")
    (repo / "local_operator" / "alpha").mkdir(parents=True, exist_ok=True)
    (repo / "local_operator" / "alpha" / "mod.py").write_text("X = 1\n", encoding="utf-8")
    (repo / "tests" / "unit" / "alpha").mkdir(parents=True, exist_ok=True)
    (repo / "tests" / "unit" / "alpha" / "test_mod.py").write_text(
        "from local_operator.alpha import mod\ndef test_ok(): assert mod.X == 1\n",
        encoding="utf-8",
    )
    git_env = {
        **os.environ,
        "GIT_CONFIG_SYSTEM": "/dev/null",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_ASKPASS": "/bin/false",
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.com",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.com",
    }
    subprocess.run(["git", "init", "-q"], cwd=repo, env=git_env, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, env=git_env, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=repo, env=git_env, check=True)
    base = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()

    # Commit 1: intermediate release version bump + code change in commit 2.
    (repo / "pyproject.toml").write_text('[project]\nversion = "0.1.1"\n', encoding="utf-8")
    subprocess.run(["git", "commit", "-q", "-am", "bump"], cwd=repo, env=git_env, check=True)
    (repo / "local_operator" / "alpha" / "mod.py").write_text("X = 2\n", encoding="utf-8")
    subprocess.run(["git", "commit", "-q", "-am", "code"], cwd=repo, env=git_env, check=True)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()

    gh_out = tmp_path / "out.txt"
    plan_file = tmp_path / "plan.json"
    rc = merge_gate_plan.main(
        [
            "--event",
            "pull_request",
            "--base",
            base,
            "--head",
            head,
            "--allow-version-only-pyproject",
            "--root",
            str(repo),
            "--plan-out",
            str(plan_file),
            "--github-output",
            str(gh_out),
        ]
    )
    assert rc == 0
    out_map = dict(line.split("=", 1) for line in gh_out.read_text().splitlines() if "=" in line)
    assert out_map["tier"] == "2" and out_map["lane"] == "tiered"

    # Without the flag, the exact same real git range stays Tier 3B.
    gh_out_strict = tmp_path / "out_strict.txt"
    rc2 = merge_gate_plan.main(
        [
            "--event",
            "pull_request",
            "--base",
            base,
            "--head",
            head,
            "--root",
            str(repo),
            "--github-output",
            str(gh_out_strict),
        ]
    )
    assert rc2 == 0
    strict_map = dict(
        line.split("=", 1) for line in gh_out_strict.read_text().splitlines() if "=" in line
    )
    assert strict_map["tier"] == "3b" and strict_map["lane"] == "full"


def test_loaded_tree_change_arms_the_lost_install_e2e_and_packaging(tmp_path: Path) -> None:
    """F6 (review round 1): the import-system finder is the lost-install path.

    A PR touching only ``local_operator/loaded_tree.py`` planned Tier 2 with
    ``e2e=skip`` and ``packaging=False``, so neither the runtime-refresh e2e nor
    the wheel import scan would run for the one module that implements the fix.
    """
    from scripts import ci_scope

    repo = _make_repo(tmp_path)
    _write(repo, "local_operator/loaded_tree.py", "X = 1\n")
    _write(repo, "tests/unit/test_loaded_tree.py", "def test_lt():\n    assert True\n")
    _write(repo, "tests/e2e/test_runtime_refresh_e2e.py", "def test_rr():\n    assert True\n")
    p = merge_gate_plan.plan(
        repo,
        event="pull_request",
        base="HEAD^",
        changed_paths=["local_operator/loaded_tree.py"],
    )
    assert p.tier == "2", p.reason
    assert p.run_e2e is True and p.e2e_mode == "smoke", p.reason
    assert "tests/e2e/test_runtime_refresh_e2e.py" in p.e2e_targets
    assert "tests/unit/test_loaded_tree.py" in p.unit_shards[0]
    assert ci_scope.flags_for(["python"], ["local_operator/loaded_tree.py"], False)["packaging"]


_TREE_COUNTER = "tests/unit/scripts/test_affected_tests_tree_scan.py"


@pytest.mark.parametrize(
    ("changed", "tier", "scanner"),
    [
        # #5676 merged green and broke this scanner of local_operator/ on main.
        (
            ["local_operator/session/runtime/standby.py"],
            "2",
            "tests/unit/network/test_reason_surfaces.py",
        ),
        # #5680 likewise, through the count this file pins over tests/unit/.
        (
            [
                "local_operator/session/runtime/registry.py",
                "tests/unit/session/runtime/test_registry.py",
            ],
            "2",
            _TREE_COUNTER,
        ),
        (["tests/unit/session/runtime/test_registry.py"], "1", _TREE_COUNTER),
        # A hub file: Tier 3A is bounded, but not by dropping scanners.
        (["local_operator/cli.py"], "3a", "tests/unit/network/test_reason_surfaces.py"),
    ],
)
@pytest.mark.xdist_group("real_repo_merge_gate")
def test_the_gate_runs_every_test_that_scans_a_changed_tree(
    changed: list[str], tier: str, scanner: str
) -> None:
    p = merge_gate_plan.plan(REPO, event="pull_request", base="HEAD^", changed_paths=changed)
    planned = {t for shard in p.unit_shards for t in shard}
    assert p.tier == tier, p.reason
    assert scanner in planned
    # The gate and `scripts/affected_tests.py` share one detector, so neither can
    # select a scanner the other misses.
    assert set(merge_gate_plan.affected_tests.tree_scan_tests(REPO, changed)) <= planned


def test_the_workflow_extracts_every_module_the_planner_imports(tmp_path: Path) -> None:
    """The gate runs the planner from a copy of the listed base scripts. One left
    out would fail every plan, and so send every PR to the full suite."""
    workflow = (REPO / ".github/workflows/full-suite.yml").read_text(encoding="utf-8")
    names = re.findall(r"for f in (merge_gate_plan [\w ]+); do", workflow)
    assert len(names) == 1
    for name in names[0].split():
        assert f'"$base:scripts/{name}.py" 2>/dev/null' in workflow, name
        shutil.copy(REPO / "scripts" / f"{name}.py", tmp_path)
    run = subprocess.run(
        [sys.executable, "merge_gate_plan.py", "--help"],
        cwd=tmp_path,
        env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run.returncode == 0, run.stderr
