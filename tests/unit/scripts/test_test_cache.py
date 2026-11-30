"""Tests proving fail-closed soundness and multi-branch warmth of `scripts/test_cache.py`."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from scripts import affected_tests
from scripts import test_cache as tc

REPO_ROOT = Path(__file__).resolve().parents[3]


def _make_mini_repo(tmp_path: Path) -> Path:
    """Create a self-contained mini repo wired to the real `tests/ci_test_cache.py` plugin."""
    repo = tmp_path / "repo"
    (repo / "local_operator").mkdir(parents=True)
    (repo / "tests" / "unit").mkdir(parents=True)
    (repo / "scripts").mkdir(parents=True)
    (repo / "local_operator" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "tests" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "tests" / "unit" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "conftest.py").write_text("", encoding="utf-8")
    (repo / "tests" / "conftest.py").write_text("", encoding="utf-8")
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "mini-repo"\nversion = "0.1.0"\ndependencies = ["pydantic>=2"]\n',
        encoding="utf-8",
    )
    # Copy the real plugin & test_cache so `env_key` and `-p tests.ci_test_cache`
    # exercise the exact code shipped in this repo.
    (repo / "tests" / "ci_test_cache.py").write_text(
        (REPO_ROOT / "tests" / "ci_test_cache.py").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (repo / "scripts" / "test_cache.py").write_text(
        (REPO_ROOT / "scripts" / "test_cache.py").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    return repo


def _run_pytest_record(
    repo: Path,
    targets: list[str],
    cache_path: Path,
    *,
    extra_args: list[str] | None = None,
    workers: str = "0",
) -> tuple[int, tc.MergeStats]:
    frag_dir = repo / ".tmp_frags"
    if frag_dir.exists():
        for p in frag_dir.rglob("*"):
            if p.is_file():
                p.unlink()
    frag_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo)
    env[tc.RECORD_DIR_ENV] = str(frag_dir)
    env[tc.REPO_ROOT_ENV] = str(repo)
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-o",
        "addopts=",
        "-p",
        "tests.ci_test_cache",
        "-n",
        workers,
        "-q",
        *(extra_args or []),
        *targets,
    ]
    proc = subprocess.run(cmd, cwd=str(repo), env=env, capture_output=True, text=True)
    stats = tc.merge_fragments(repo, cache_path, frag_dir)
    return proc.returncode, stats


def test_direct_and_selective_invalidation(tmp_path: Path) -> None:
    """Editing `mod_a.py` invalidates `test_a.py` while keeping `test_b.py` warm."""
    repo = _make_mini_repo(tmp_path)
    (repo / "local_operator" / "mod_a.py").write_text(
        "def val():\n    return 1\n", encoding="utf-8"
    )
    (repo / "local_operator" / "mod_b.py").write_text(
        "def val():\n    return 2\n", encoding="utf-8"
    )
    (repo / "tests" / "unit" / "test_a.py").write_text(
        "from local_operator import mod_a\ndef test_a():\n    assert mod_a.val() == 1\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_b.py").write_text(
        "from local_operator import mod_b\ndef test_b():\n    assert mod_b.val() == 2\n",
        encoding="utf-8",
    )
    cache_path = tmp_path / "cache.json"
    targets = ["tests/unit/test_a.py", "tests/unit/test_b.py"]

    rc, stats = _run_pytest_record(repo, targets, cache_path)
    assert rc == 0
    assert stats.cached == 2

    # Warm check: both hit.
    res = tc.filter_targets(repo, cache_path, targets)
    assert list(res.hits) == targets
    assert list(res.misses) == []

    # Edit mod_a.py -> ONLY test_a.py invalidates!
    (repo / "local_operator" / "mod_a.py").write_text(
        "def val():\n    return 99\n", encoding="utf-8"
    )
    res = tc.filter_targets(repo, cache_path, targets)
    assert list(res.hits) == ["tests/unit/test_b.py"]
    assert list(res.misses) == ["tests/unit/test_a.py"]


def test_lazy_dynamic_import_edit_invalidates(tmp_path: Path) -> None:
    """A lazy `importlib.import_module` inside a function body is captured at runtime."""
    repo = _make_mini_repo(tmp_path)
    (repo / "local_operator" / "dyn_leaf.py").write_text("X = 7\n", encoding="utf-8")
    (repo / "local_operator" / "dyn_caller.py").write_text(
        "import importlib\n"
        "def load_x():\n"
        "    return importlib.import_module('local_operator.dyn_leaf').X\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_dyn.py").write_text(
        "from local_operator.dyn_caller import load_x\n"
        "def test_dyn():\n"
        "    assert load_x() == 7\n",
        encoding="utf-8",
    )
    cache_path = tmp_path / "cache.json"
    targets = ["tests/unit/test_dyn.py"]

    rc, stats = _run_pytest_record(repo, targets, cache_path)
    assert rc == 0
    assert stats.cached == 1
    assert list(tc.filter_targets(repo, cache_path, targets).hits) == targets

    (repo / "local_operator" / "dyn_leaf.py").write_text("X = 8\n", encoding="utf-8")
    assert list(tc.filter_targets(repo, cache_path, targets).misses) == targets


def test_constant_only_preloaded_module_invalidates_across_files(tmp_path: Path) -> None:
    """Module-level constants imported by a pre-loaded module still invalidate later tests."""
    repo = _make_mini_repo(tmp_path)
    (repo / "local_operator" / "consts.py").write_text("LIMIT = 10\n", encoding="utf-8")
    (repo / "local_operator" / "reader.py").write_text(
        "from local_operator.consts import LIMIT\n" "def get_limit():\n" "    return LIMIT\n",
        encoding="utf-8",
    )
    # test_first pre-loads consts.py & reader.py into sys.modules in the same worker;
    # test_second only calls reader.get_limit() (never invokes any code in consts.py!).
    (repo / "tests" / "unit" / "test_first.py").write_text(
        "from local_operator import consts, reader\n"
        "def test_first():\n"
        "    assert consts.LIMIT == reader.get_limit() == 10\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_second.py").write_text(
        "from local_operator import reader\n"
        "def test_second():\n"
        "    assert reader.get_limit() == 10\n",
        encoding="utf-8",
    )
    cache_path = tmp_path / "cache.json"
    targets = ["tests/unit/test_first.py", "tests/unit/test_second.py"]

    rc, stats = _run_pytest_record(repo, targets, cache_path, workers="0")
    assert rc == 0
    assert stats.cached == 2
    assert list(tc.filter_targets(repo, cache_path, targets).hits) == targets

    (repo / "local_operator" / "consts.py").write_text("LIMIT = 20\n", encoding="utf-8")
    res = tc.filter_targets(repo, cache_path, targets)
    assert list(res.hits) == []
    assert list(res.misses) == targets


def test_lru_cached_package_data_invalidates_second_test_file(tmp_path: Path) -> None:
    """An `@lru_cache` hit skipping `open()` in a later test file still invalidates on data edit."""
    repo = _make_mini_repo(tmp_path)
    pkg = repo / "local_operator" / "pkg_data"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "msg.json").write_text('{"greeting": "hello"}', encoding="utf-8")
    (pkg / "loader.py").write_text(
        "import functools, json\n"
        "from pathlib import Path\n"
        "@functools.lru_cache(maxsize=None)\n"
        "def greeting() -> str:\n"
        "    return json.loads((Path(__file__).parent / 'msg.json').read_text())['greeting']\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_one.py").write_text(
        "from local_operator.pkg_data.loader import greeting\n"
        "def test_one():\n"
        "    assert greeting() == 'hello'\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_two.py").write_text(
        "from local_operator.pkg_data.loader import greeting\n"
        "def test_two():\n"
        "    assert greeting() == 'hello'\n",
        encoding="utf-8",
    )
    cache_path = tmp_path / "cache.json"
    targets = ["tests/unit/test_one.py", "tests/unit/test_two.py"]

    rc, stats = _run_pytest_record(repo, targets, cache_path, workers="0")
    assert rc == 0
    assert stats.cached == 2
    assert list(tc.filter_targets(repo, cache_path, targets).hits) == targets

    # Modify msg.json -> BOTH test_one and test_two must invalidate!
    (pkg / "msg.json").write_text('{"greeting": "goodbye"}', encoding="utf-8")
    res = tc.filter_targets(repo, cache_path, targets)
    assert list(res.hits) == []
    assert list(res.misses) == targets


def test_directory_listing_invalidates_on_newly_added_file(tmp_path: Path) -> None:
    """Adding a file into a scanned repo directory invalidates the scanning test."""
    repo = _make_mini_repo(tmp_path)
    plugins_dir = repo / "local_operator" / "plugs"
    plugins_dir.mkdir(parents=True)
    (plugins_dir / "__init__.py").write_text("", encoding="utf-8")
    (plugins_dir / "alpha.py").write_text("", encoding="utf-8")
    (repo / "local_operator" / "scanner.py").write_text(
        "import os\n"
        "from pathlib import Path\n"
        "def list_plugs():\n"
        "    return sorted(os.listdir(Path(__file__).parent / 'plugs'))\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_scan.py").write_text(
        "from local_operator.scanner import list_plugs\n"
        "def test_scan():\n"
        "    assert 'alpha.py' in list_plugs()\n",
        encoding="utf-8",
    )
    cache_path = tmp_path / "cache.json"
    targets = ["tests/unit/test_scan.py"]

    rc, stats = _run_pytest_record(repo, targets, cache_path)
    assert rc == 0
    assert stats.cached == 1
    assert list(tc.filter_targets(repo, cache_path, targets).hits) == targets

    # Adding beta.py changes directory listing -> MISS!
    (plugins_dir / "beta.py").write_text("", encoding="utf-8")
    assert list(tc.filter_targets(repo, cache_path, targets).misses) == targets


def test_runtime_subprocess_and_repo_write_are_never_cached(tmp_path: Path) -> None:
    """A test spawning a subprocess or writing into repo via helper is tainted at runtime."""
    repo = _make_mini_repo(tmp_path)
    (repo / "local_operator" / "hidden_ops.py").write_text(
        "import subprocess, sys\n"
        "from pathlib import Path\n"
        "def run_child():\n"
        "    return subprocess.run([sys.executable, '-c', 'pass'], check=True).returncode\n"
        "def write_artifact():\n"
        "    out = Path(__file__).resolve().parents[1] / 'test-artifacts' / 'proof.txt'\n"
        "    out.parent.mkdir(parents=True, exist_ok=True)\n"
        "    out.write_text('ok', encoding='utf-8')\n",
        encoding="utf-8",
    )
    # Neither test file mentions subprocess or test-artifacts statically!
    (repo / "tests" / "unit" / "test_hidden_spawn.py").write_text(
        "from local_operator.hidden_ops import run_child\n"
        "def test_spawn():\n"
        "    assert run_child() == 0\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_hidden_write.py").write_text(
        "from local_operator.hidden_ops import write_artifact\n"
        "def test_write():\n"
        "    write_artifact()\n",
        encoding="utf-8",
    )
    cache_path = tmp_path / "cache.json"
    targets = ["tests/unit/test_hidden_spawn.py", "tests/unit/test_hidden_write.py"]

    rc, stats = _run_pytest_record(repo, targets, cache_path)
    assert rc == 0
    assert stats.cached == 0
    assert stats.skipped_tainted == 2
    assert list(tc.filter_targets(repo, cache_path, targets).misses) == targets


def test_partial_runs_and_failures_never_cache_and_failure_evicts(tmp_path: Path) -> None:
    """Partial runs (`-k`, `--deselect`, `::node`) never cache; a failure evicts warm entries."""
    repo = _make_mini_repo(tmp_path)
    (repo / "local_operator" / "flag.py").write_text("OK = True\n", encoding="utf-8")
    (repo / "tests" / "unit" / "test_two_cases.py").write_text(
        "from local_operator import flag\n"
        "def test_first():\n"
        "    assert flag.OK\n"
        "def test_second():\n"
        "    assert True\n",
        encoding="utf-8",
    )
    cache_path = tmp_path / "cache.json"
    target = "tests/unit/test_two_cases.py"

    # Partial run via `-k` must NOT cache.
    rc, stats = _run_pytest_record(repo, [target], cache_path, extra_args=["-k", "test_second"])
    assert rc == 0
    assert stats.cached == 0

    # Partial run via `::node` must NOT cache.
    rc, stats = _run_pytest_record(repo, [f"{target}::test_second"], cache_path)
    assert rc == 0
    assert stats.cached == 0

    # Full green run caches.
    rc, stats = _run_pytest_record(repo, [target], cache_path)
    assert rc == 0
    assert stats.cached == 1
    assert list(tc.filter_targets(repo, cache_path, [target]).hits) == [target]

    # Break code & run -> failure MUST NOT cache AND must evict stale entry.
    (repo / "local_operator" / "flag.py").write_text("OK = False\n", encoding="utf-8")
    rc, stats = _run_pytest_record(repo, [target], cache_path)
    assert rc != 0
    assert stats.cached == 0
    assert stats.evicted == 1

    # Even if reverted back to OK = True, the evicted file starts fresh (miss).
    (repo / "local_operator" / "flag.py").write_text("OK = True\n", encoding="utf-8")
    assert list(tc.filter_targets(repo, cache_path, [target]).misses) == [target]


def test_version_bump_preserves_env_key_while_dep_or_conftest_edit_invalidates(
    tmp_path: Path,
) -> None:
    """Release version bumps preserve cache warmth; dependency or conftest edits bust it."""
    repo = _make_mini_repo(tmp_path)
    k1 = tc.compute_env_key(repo)

    # 1-line [project] version bump keeps identical env_key.
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "mini-repo"\nversion = "0.1.1"\ndependencies = ["pydantic>=2"]\n',
        encoding="utf-8",
    )
    assert tc.compute_env_key(repo) == k1

    # Dependency edit busts env_key.
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "mini-repo"\nversion = "0.1.1"\ndependencies = ["pydantic>=2.5"]\n',
        encoding="utf-8",
    )
    k_dep = tc.compute_env_key(repo)
    assert k_dep != k1

    # Global tests/conftest.py edit busts env_key.
    (repo / "tests" / "conftest.py").write_text("# modified\n", encoding="utf-8")
    assert tc.compute_env_key(repo) != k_dep


def test_multi_branch_lru_keeps_both_states_warm_and_xdist_merges_cleanly(tmp_path: Path) -> None:
    """Switching between `main` and a feature branch keeps BOTH passing digests cached."""
    repo = _make_mini_repo(tmp_path)
    (repo / "local_operator" / "calc.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    (repo / "tests" / "unit" / "test_calc.py").write_text(
        "from local_operator.calc import f\n"
        "def test_1():\n"
        "    assert f() in (1, 2)\n"
        "def test_2():\n"
        "    assert f() > 0\n"
        "def test_3():\n"
        "    assert isinstance(f(), int)\n",
        encoding="utf-8",
    )
    cache_path = tmp_path / "cache.json"
    target = "tests/unit/test_calc.py"

    # Record state A (main) under xdist -n 2 to verify multi-worker fragment merge!
    rc, stats = _run_pytest_record(repo, [target], cache_path, workers="2")
    assert rc == 0
    assert stats.cached == 1

    # Switch to branch state B and record.
    (repo / "local_operator" / "calc.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    assert list(tc.filter_targets(repo, cache_path, [target]).misses) == [target]
    rc, stats = _run_pytest_record(repo, [target], cache_path, workers="0")
    assert rc == 0
    assert stats.cached == 1

    # Both state B and reverted state A hit without re-running!
    assert list(tc.filter_targets(repo, cache_path, [target]).hits) == [target]
    (repo / "local_operator" / "calc.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    assert list(tc.filter_targets(repo, cache_path, [target]).hits) == [target]


def test_static_exclusions_cover_guards_e2e_and_corrupt_cache_fails_open(tmp_path: Path) -> None:
    """Every GUARD_TESTS file is excluded, e2e is excluded, and corrupt cache never crashes."""
    for entry in affected_tests.GUARD_TESTS:
        file_rel = entry.split("::", 1)[0]
        assert tc.static_exclusion_reason(REPO_ROOT, file_rel) == "guard_test"

    assert tc.static_exclusion_reason(REPO_ROOT, "tests/e2e/test_boot.py") == "not_unit_tree"
    assert (
        tc.static_exclusion_reason(REPO_ROOT, "tests/unit/test_foo.py::test_bar") == "node_selector"
    )

    bad_cache = tmp_path / "corrupt.json"
    bad_cache.write_text("{not valid json", encoding="utf-8")
    store = tc.load_store(bad_cache)
    assert store["schema"] == tc.SCHEMA_VERSION
    assert store["envs"] == {}
    assert json.loads(json.dumps(store)) == store
