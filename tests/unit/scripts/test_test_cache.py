"""Tests proving fail-closed soundness and multi-branch warmth of `scripts/test_cache.py`."""

from __future__ import annotations

import gzip
import json
import os
import re
import subprocess
import sys
import venv
from pathlib import Path

import pytest
import yaml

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


def test_xdist_worker_crash_never_caches_via_controller_and_duration_is_not_doubled(
    tmp_path: Path,
) -> None:
    """B1: xdist controller never emits passed_nodes/duration_s; crashed worker fails closed."""
    repo = _make_mini_repo(tmp_path)
    (repo / "local_operator" / "secret_dep.py").write_text("VAL = 1\n", encoding="utf-8")
    (repo / "tests" / "unit" / "test_a.py").write_text(
        "import importlib\n"
        "def test_ok():\n"
        "    mod = importlib.import_module('local_operator.secret_dep')\n"
        "    assert mod.VAL == 1\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_z_crash.py").write_text(
        "import os\n" "def test_boom():\n" "    os._exit(137)\n",
        encoding="utf-8",
    )
    cache_path = tmp_path / "cache.json"
    # Run under xdist -n 1 so the single worker runs test_a then crashes in test_z_crash
    # before pytest_sessionfinish; the controller survives and MUST NOT cache test_a.
    rc, stats = _run_pytest_record(
        repo,
        ["tests/unit/test_a.py", "tests/unit/test_z_crash.py"],
        cache_path,
        workers="1",
    )
    assert rc != 0
    assert stats.cached == 0
    assert list(tc.filter_targets(repo, cache_path, ["tests/unit/test_a.py"]).misses) == [
        "tests/unit/test_a.py"
    ]

    # Also prove controller fragments do not double-count duration_s on clean xdist runs.
    frag_dir = tmp_path / "frags_dur"
    frag_dir.mkdir()
    (frag_dir / "fragment-gw0-100.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "worker_id": "gw0",
                "is_controller": False,
                "collected_counts": {"tests/unit/test_a.py": 1},
                "files": {
                    "tests/unit/test_a.py": {
                        "py_files": ["tests/unit/test_a.py", "local_operator/secret_dep.py"],
                        "data_files": [],
                        "dir_deps": [],
                        "tainted": False,
                        "passed_nodes": ["tests/unit/test_a.py::test_ok"],
                        "skipped_nodes": [],
                        "failed_nodes": [],
                        "duration_s": 1.25,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (frag_dir / "fragment-controller-99.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "worker_id": "main",
                "is_controller": True,
                "collected_counts": {"tests/unit/test_a.py": 1},
                "files": {
                    "tests/unit/test_a.py": {
                        "py_files": [],
                        "data_files": [],
                        "dir_deps": [],
                        "tainted": False,
                        "passed_nodes": ["tests/unit/test_a.py::test_ok"],
                        "skipped_nodes": [],
                        "failed_nodes": [],
                        "duration_s": 1.25,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    cache_dur = tmp_path / "cache_dur.json"
    mstats = tc.merge_fragments(repo, cache_dur, frag_dir)
    assert mstats.cached == 1
    fres = tc.filter_targets(repo, cache_dur, ["tests/unit/test_a.py"])
    assert fres.hits == ("tests/unit/test_a.py",)
    assert fres.estimated_saved_s == pytest.approx(1.25)


def test_chdir_inside_test_still_caches_passes_and_evicts_failures(tmp_path: Path) -> None:
    """B2: monkeypatch.chdir(tmp_path) must not drop call reports or skip failure eviction."""
    repo = _make_mini_repo(tmp_path)
    (repo / "local_operator" / "flag.py").write_text("OK = True\n", encoding="utf-8")
    (repo / "tests" / "unit" / "test_chdir.py").write_text(
        "from local_operator import flag\n"
        "def test_pass_with_chdir(tmp_path, monkeypatch):\n"
        "    monkeypatch.chdir(tmp_path)\n"
        "    assert flag.OK\n",
        encoding="utf-8",
    )
    cache_path = tmp_path / "cache.json"
    target = "tests/unit/test_chdir.py"

    rc, stats = _run_pytest_record(repo, [target], cache_path)
    assert rc == 0
    assert stats.cached == 1
    assert list(tc.filter_targets(repo, cache_path, [target]).hits) == [target]

    # Break flag so the chdir test fails — must record failure and evict stale cache.
    (repo / "local_operator" / "flag.py").write_text("OK = False\n", encoding="utf-8")
    rc, stats = _run_pytest_record(repo, [target], cache_path)
    assert rc != 0
    assert stats.evicted == 1


def test_inter_test_hook_does_not_permanently_disable_py_start(tmp_path: Path) -> None:
    """B3: code executed while _current_file is None must not DISABLE PY_START."""
    repo = _make_mini_repo(tmp_path)
    (repo / "local_operator" / "hooked.py").write_text("def compute():\n    return 42\n")
    (repo / "tests" / "conftest.py").write_text(
        "from local_operator import hooked\n"
        "def pytest_runtest_logfinish(nodeid, location):\n"
        "    hooked.compute()\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_two.py").write_text(
        "from local_operator import hooked\n"
        "def test_1():\n"
        "    assert True\n"
        "def test_2():\n"
        "    assert hooked.compute() == 42\n",
        encoding="utf-8",
    )
    cache_path = tmp_path / "cache.json"
    target = "tests/unit/test_two.py"
    rc, stats = _run_pytest_record(repo, [target], cache_path)
    assert rc == 0
    assert stats.cached == 1
    assert list(tc.filter_targets(repo, cache_path, [target]).hits) == [target]

    (repo / "local_operator" / "hooked.py").write_text("def compute():\n    return 99\n")
    assert list(tc.filter_targets(repo, cache_path, [target]).misses) == [target]


def test_parent_init_and_pep562_getattr_constants_invalidate_subsequent_tests(
    tmp_path: Path,
) -> None:
    """B4: ancestor __init__.py and PEP 562 __getattr__ cached constants are tracked."""
    repo = _make_mini_repo(tmp_path)
    sub = repo / "local_operator" / "sub"
    sub.mkdir(parents=True)
    (sub / "__init__.py").write_text("INIT_VAL = 1\n", encoding="utf-8")
    (sub / "leaf.py").write_text("def f():\n    return 7\n", encoding="utf-8")

    prov = repo / "local_operator" / "prov"
    prov.mkdir(parents=True)
    (prov / "registry.py").write_text("PROVIDER_REGISTRY = {'a': 1}\n", encoding="utf-8")
    (prov / "__init__.py").write_text(
        "import importlib\n"
        "_EXPORTS = {'PROVIDER_REGISTRY': ('.registry', 'PROVIDER_REGISTRY')}\n"
        "def __getattr__(name):\n"
        "    if name in _EXPORTS:\n"
        "        mod_name, attr = _EXPORTS[name]\n"
        "        val = getattr(importlib.import_module(mod_name, __name__), attr)\n"
        "        globals()[name] = val\n"
        "        return val\n"
        "    raise AttributeError(name)\n",
        encoding="utf-8",
    )

    (repo / "tests" / "unit" / "test_1.py").write_text(
        "from local_operator.sub.leaf import f\n"
        "from local_operator.prov import PROVIDER_REGISTRY\n"
        "def test_a():\n"
        "    assert f() == 7 and PROVIDER_REGISTRY['a'] == 1\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_2.py").write_text(
        "def test_b():\n"
        "    from local_operator.sub.leaf import f\n"
        "    from local_operator.prov import PROVIDER_REGISTRY\n"
        "    assert f() == 7 and PROVIDER_REGISTRY['a'] == 1\n",
        encoding="utf-8",
    )
    cache_path = tmp_path / "cache.json"
    targets = ["tests/unit/test_1.py", "tests/unit/test_2.py"]
    rc, stats = _run_pytest_record(repo, targets, cache_path)
    assert rc == 0
    assert stats.cached == 2

    # 4a: Editing ancestor sub/__init__.py MUST invalidate BOTH test_1 and test_2.
    (sub / "__init__.py").write_text("raise RuntimeError('broken init')\n", encoding="utf-8")
    assert set(tc.filter_targets(repo, cache_path, targets).misses) == set(targets)

    # Restore sub/__init__.py; 4b: editing prov/registry.py MUST invalidate BOTH.
    (sub / "__init__.py").write_text("INIT_VAL = 1\n", encoding="utf-8")
    assert set(tc.filter_targets(repo, cache_path, targets).hits) == set(targets)
    (prov / "registry.py").write_text("PROVIDER_REGISTRY = {'a': 2}\n", encoding="utf-8")
    assert set(tc.filter_targets(repo, cache_path, targets).misses) == set(targets)


def test_audit_root_listdir_noarg_listdir_non_open_mutations_and_dotdot_writes(
    tmp_path: Path,
) -> None:
    """B5: root/no-arg listdir tracked; mkdir/replace/rmtree and `..` writes tainted."""
    repo = _make_mini_repo(tmp_path)
    (repo / ".git").mkdir()
    (repo / "tests" / "unit" / "test_root_ls.py").write_text(
        "import os\nfrom pathlib import Path\n"
        "def test_root():\n"
        "    entries = os.listdir(Path(__file__).resolve().parents[2])\n"
        "    assert 'conftest.py' in entries\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_noarg_ls.py").write_text(
        "import os\n" "def test_cwd():\n" "    assert 'conftest.py' in os.listdir()\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_mut.py").write_text(
        "import os, shutil\nfrom pathlib import Path\n"
        "def test_mut(tmp_path):\n"
        "    root = Path(__file__).resolve().parents[2]\n"
        "    d = root / 'scratch_mut_dir'\n"
        "    os.mkdir(d)\n"
        "    src = tmp_path / 'f.txt'\n"
        "    src.write_text('x')\n"
        "    os.replace(src, d / 'f.txt')\n"
        "    shutil.rmtree(d)\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_dotdot.py").write_text(
        "from pathlib import Path\n"
        "def test_escape():\n"
        "    root = Path(__file__).resolve().parents[2]\n"
        "    p = root / '.git' / '..' / 'escaped_write.txt'\n"
        "    p.write_text('boom')\n"
        "    p.unlink()\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_tmp_rmtree.py").write_text(
        "import shutil\n"
        "def test_rmtree_in_tmp(tmp_path):\n"
        "    d = tmp_path / 'nested' / 'sub'\n"
        "    d.mkdir(parents=True)\n"
        "    (d / 'a.txt').write_text('ok')\n"
        "    shutil.rmtree(tmp_path / 'nested')\n",
        encoding="utf-8",
    )
    ls_targets = [
        "tests/unit/test_root_ls.py",
        "tests/unit/test_noarg_ls.py",
        "tests/unit/test_tmp_rmtree.py",
    ]
    mut_targets = [
        "tests/unit/test_mut.py",
        "tests/unit/test_dotdot.py",
    ]
    if os.mkdir in os.supports_dir_fd:
        (repo / "tests" / "unit" / "test_dirfd_repo_mut.py").write_text(
            "import os\nfrom pathlib import Path\n"
            "def test_dirfd_mut():\n"
            "    root = Path(__file__).resolve().parents[2]\n"
            "    fd = os.open(root, os.O_RDONLY)\n"
            "    try:\n"
            "        os.mkdir('dirfd_tmp', dir_fd=fd)\n"
            "        os.rmdir('dirfd_tmp', dir_fd=fd)\n"
            "    finally:\n"
            "        os.close(fd)\n",
            encoding="utf-8",
        )
        mut_targets.append("tests/unit/test_dirfd_repo_mut.py")
    cache_path = tmp_path / "cache.json"

    rc, stats = _run_pytest_record(repo, ls_targets + mut_targets, cache_path)
    assert rc == 0
    assert stats.cached == len(ls_targets)
    assert stats.skipped_tainted == len(mut_targets)
    assert set(tc.filter_targets(repo, cache_path, ls_targets).hits) == set(ls_targets)
    assert set(tc.filter_targets(repo, cache_path, mut_targets).misses) == set(mut_targets)

    # Adding a new file at repo root MUST invalidate both root and no-arg listdir tests,
    # while leaving the isolated tmp_path rmtree test cached.
    (repo / "brand_new_root_file.txt").write_text("hi\n", encoding="utf-8")
    f_after = tc.filter_targets(repo, cache_path, ls_targets)
    assert set(f_after.misses) == {
        "tests/unit/test_root_ls.py",
        "tests/unit/test_noarg_ls.py",
    }
    assert set(f_after.hits) == {"tests/unit/test_tmp_rmtree.py"}


def test_cold_from_import_new_ancestor_conftest_and_session_fixture_invalidate(
    tmp_path: Path,
) -> None:
    """B6: `from pkg import sub`, newly created ancestor conftest, and session fixtures."""
    repo = _make_mini_repo(tmp_path)
    # 6a: `from local_operator.pkg import sub` when `local_operator.pkg` is already loaded.
    pkg = repo / "local_operator" / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("PKG_LOADED = True\n", encoding="utf-8")
    fx = repo / "fixtures"
    fx.mkdir()
    (fx / "val.txt").write_text("v1\n", encoding="utf-8")
    (pkg / "sub.py").write_text(
        "from pathlib import Path\n"
        "DATA = (\n"
        "    Path(__file__).resolve().parents[2] / 'fixtures' / 'val.txt'\n"
        ").read_text().strip()\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_c1.py").write_text(
        "import local_operator.pkg\n"
        "def test_1():\n"
        "    from local_operator.pkg import sub\n"
        "    assert sub.DATA == 'v1'\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_c2.py").write_text(
        "def test_2():\n"
        "    from local_operator.pkg import sub\n"
        "    assert sub.DATA == 'v1'\n",
        encoding="utf-8",
    )

    # 6b: deep test with no parent conftest yet.
    deep_dir = repo / "tests" / "unit" / "parent" / "child"
    deep_dir.mkdir(parents=True)
    (deep_dir / "test_deep.py").write_text("def test_deep():\n    assert True\n", encoding="utf-8")

    # 6c: session-scoped conftest fixture loading scripts/gen.py.
    scripts_dir = repo / "scripts"
    scripts_dir.mkdir(exist_ok=True)
    (scripts_dir / "__init__.py").write_text("", encoding="utf-8")
    (scripts_dir / "gen.py").write_text("CONST = 10\n", encoding="utf-8")
    sfix_dir = repo / "tests" / "unit" / "sfix"
    sfix_dir.mkdir(parents=True)
    (sfix_dir / "conftest.py").write_text(
        "import importlib, pytest\n"
        "@pytest.fixture(scope='session')\n"
        "def gen_mod():\n"
        "    return importlib.import_module('scripts.gen')\n",
        encoding="utf-8",
    )
    (sfix_dir / "test_s1.py").write_text(
        "def test_s1(gen_mod):\n    assert gen_mod.CONST == 10\n", encoding="utf-8"
    )
    (sfix_dir / "test_s2.py").write_text(
        "def test_s2(gen_mod):\n    assert gen_mod.CONST == 10\n", encoding="utf-8"
    )

    cache_path = tmp_path / "cache.json"
    all_targets = [
        "tests/unit/test_c1.py",
        "tests/unit/test_c2.py",
        "tests/unit/parent/child/test_deep.py",
        "tests/unit/sfix/test_s1.py",
        "tests/unit/sfix/test_s2.py",
    ]
    rc, stats = _run_pytest_record(repo, all_targets, cache_path)
    assert rc == 0
    assert stats.cached == 5
    assert set(tc.filter_targets(repo, cache_path, all_targets).hits) == set(all_targets)

    # 6a: editing fixtures/val.txt invalidates BOTH test_c1 and test_c2.
    (fx / "val.txt").write_text("v2\n", encoding="utf-8")
    fres = tc.filter_targets(repo, cache_path, ["tests/unit/test_c1.py", "tests/unit/test_c2.py"])
    assert set(fres.misses) == {"tests/unit/test_c1.py", "tests/unit/test_c2.py"}

    # 6b: creating a brand-new ancestor conftest.py invalidates test_deep.py.
    (repo / "tests" / "unit" / "parent" / "conftest.py").write_text(
        "import pytest\n@pytest.fixture(autouse=True)\ndef _boom():\n    assert False\n",
        encoding="utf-8",
    )
    assert tc.filter_targets(repo, cache_path, ["tests/unit/parent/child/test_deep.py"]).misses == (
        "tests/unit/parent/child/test_deep.py",
    )

    # 6c: editing scripts/gen.py invalidates BOTH test_s1 AND test_s2.
    (scripts_dir / "gen.py").write_text("CONST = 99\n", encoding="utf-8")
    fres_s = tc.filter_targets(
        repo, cache_path, ["tests/unit/sfix/test_s1.py", "tests/unit/sfix/test_s2.py"]
    )
    assert set(fres_s.misses) == {"tests/unit/sfix/test_s1.py", "tests/unit/sfix/test_s2.py"}


def test_nested_cold_import_data_bubbles_to_parent_module_both_orders(tmp_path: Path) -> None:
    """W2-B2: `pkg.a -> pkg.b` import-time data reads bubble to `pkg.a` regardless of order."""
    # Case 1: test_1 imports pkg.a cold (which imports pkg.b cold, reading b.txt),
    # then test_2 imports pkg.a warm (no fromlist). Editing b.txt MUST miss BOTH.
    repo1 = _make_mini_repo(tmp_path / "case1")
    pkg1 = repo1 / "local_operator" / "nested"
    pkg1.mkdir(parents=True)
    (pkg1 / "__init__.py").write_text("", encoding="utf-8")
    fx1 = repo1 / "fixtures"
    fx1.mkdir()
    (fx1 / "b.txt").write_text("v1\n", encoding="utf-8")
    (pkg1 / "b.py").write_text(
        "from pathlib import Path\n"
        "VAL = (Path(__file__).resolve().parents[2] / 'fixtures' / 'b.txt').read_text().strip()\n",
        encoding="utf-8",
    )
    (pkg1 / "a.py").write_text(
        "from local_operator.nested import b\nOUT = b.VAL\n",
        encoding="utf-8",
    )
    (repo1 / "tests" / "unit" / "test_1.py").write_text(
        "def test_1():\n    import local_operator.nested.a as a\n    assert a.OUT == 'v1'\n",
        encoding="utf-8",
    )
    (repo1 / "tests" / "unit" / "test_2.py").write_text(
        "def test_2():\n    import local_operator.nested.a as a\n    assert a.OUT == 'v1'\n",
        encoding="utf-8",
    )
    cache1 = tmp_path / "cache1.json"
    t1 = ["tests/unit/test_1.py", "tests/unit/test_2.py"]
    rc, stats = _run_pytest_record(repo1, t1, cache1)
    assert rc == 0 and stats.cached == 2
    assert set(tc.filter_targets(repo1, cache1, t1).hits) == set(t1)
    (fx1 / "b.txt").write_text("v2\n", encoding="utf-8")
    assert set(tc.filter_targets(repo1, cache1, t1).misses) == set(t1)

    # Case 2: test_0 warms pkg.b first, test_1 imports pkg.a cold (pkg.b warm),
    # test_2 imports pkg.a warm. Editing b.txt MUST invalidate all three.
    repo2 = _make_mini_repo(tmp_path / "case2")
    pkg2 = repo2 / "local_operator" / "nested"
    pkg2.mkdir(parents=True)
    (pkg2 / "__init__.py").write_text("", encoding="utf-8")
    fx2 = repo2 / "fixtures"
    fx2.mkdir()
    (fx2 / "b.txt").write_text("v1\n", encoding="utf-8")
    (pkg2 / "b.py").write_text(
        "from pathlib import Path\n"
        "VAL = (Path(__file__).resolve().parents[2] / 'fixtures' / 'b.txt').read_text().strip()\n",
        encoding="utf-8",
    )
    (pkg2 / "a.py").write_text(
        "from local_operator.nested import b\nOUT = b.VAL\n",
        encoding="utf-8",
    )
    (repo2 / "tests" / "unit" / "test_0.py").write_text(
        "def test_0():\n    import local_operator.nested.b as b\n    assert b.VAL == 'v1'\n",
        encoding="utf-8",
    )
    (repo2 / "tests" / "unit" / "test_1.py").write_text(
        "def test_1():\n    import local_operator.nested.a as a\n    assert a.OUT == 'v1'\n",
        encoding="utf-8",
    )
    (repo2 / "tests" / "unit" / "test_2.py").write_text(
        "def test_2():\n    import local_operator.nested.a as a\n    assert a.OUT == 'v1'\n",
        encoding="utf-8",
    )
    cache2 = tmp_path / "cache2.json"
    t2 = ["tests/unit/test_0.py", "tests/unit/test_1.py", "tests/unit/test_2.py"]
    rc2, stats2 = _run_pytest_record(repo2, t2, cache2)
    assert rc2 == 0 and stats2.cached == 3
    assert set(tc.filter_targets(repo2, cache2, t2).hits) == set(t2)
    (fx2 / "b.txt").write_text("v2\n", encoding="utf-8")
    assert set(tc.filter_targets(repo2, cache2, t2).misses) == set(t2)


def test_env_key_cross_interpreter_parity_and_cli_passthrough_and_edge_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B7, M1, M2, M3, M4, m2: env_key parity, `-- -k` split, collect eviction, corrupt JSON."""
    repo = _make_mini_repo(tmp_path)

    # B7a & B7b: subprocess probe matches in-process format byte-for-byte, AND
    # comparing abspath (not realpath) keeps distinct venvs sharing a base
    # CPython binary from colliding onto the caller's packages.
    real_exe = sys.executable
    k_inproc = tc.compute_env_key(repo, python_exe=real_exe)
    with monkeypatch.context() as mp:
        mp.setattr(tc.sys, "executable", str(tmp_path / "other_venv" / "bin" / "python"))
        k_subproc = tc.compute_env_key(repo, python_exe=real_exe)
    assert k_inproc == k_subproc

    # An isolated empty venv sharing the same base CPython binary (identical
    # os.path.realpath on POSIX, distinct os.path.abspath) must NOT collide
    # with the caller's populated interpreter (whether caller is a venv or
    # CI's `--system` Python).
    empty_venv = tmp_path / "empty_venv"
    venv.EnvBuilder(system_site_packages=False, symlinks=(os.name != "nt"), with_pip=False).create(
        empty_venv
    )
    empty_py = empty_venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    assert empty_py.exists()
    assert tc._installed_distributions_fingerprint(
        str(empty_py)
    ) != tc._installed_distributions_fingerprint(real_exe)

    # M4: local_operator/mobile/*.py (depth 3) attaches local_operator/mobile pkg data.
    mob = repo / "local_operator" / "mobile"
    mob.mkdir(parents=True)
    (mob / "__init__.py").write_text("", encoding="utf-8")
    (mob / "server.py").write_text("X = 1\n", encoding="utf-8")
    (mob / "config.json").write_text("{}\n", encoding="utf-8")
    assert tc._touched_pkg_data_trees(repo, ["local_operator/mobile/server.py"]) == [
        "local_operator/mobile"
    ]

    # m2: _expand_local_targets discovers both test_*.py and *_test.py.
    (repo / "tests" / "unit" / "suffix_test.py").write_text(
        "def test_s():\n    assert True\n", encoding="utf-8"
    )
    (repo / "tests" / "unit" / "test_pref.py").write_text(
        "def test_p():\n    assert True\n", encoding="utf-8"
    )
    expanded = tc._expand_local_targets(repo, ["tests/unit"])
    assert "tests/unit/suffix_test.py" in expanded and "tests/unit/test_pref.py" in expanded

    # M2: collection error evicts stale cache entry.
    col_rel = "tests/unit/test_col.py"
    (repo / col_rel).write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    cache_path = tmp_path / "cache.json"
    rc, stats = _run_pytest_record(repo, [col_rel], cache_path)
    assert rc == 0 and stats.cached == 1
    (repo / col_rel).write_text("raise RuntimeError('import boom')\n", encoding="utf-8")
    rc, stats = _run_pytest_record(repo, [col_rel], cache_path)
    assert rc != 0 and stats.evicted == 1

    # M3: corrupt inner numeric field fails open during merge/save and filter.
    bad_inner = tmp_path / "bad_inner.json"
    bad_inner.write_text(
        json.dumps(
            {
                "schema": tc.SCHEMA_VERSION,
                "paths": [],
                "envs": {
                    k_inproc: {
                        "files": {
                            "tests/unit/test_pref.py": [
                                {
                                    "digest": "abc",
                                    "f": [],
                                    "d": [],
                                    "p": [],
                                    "recorded_at": "not-a-float",
                                    "duration_s": "bad",
                                }
                            ]
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    assert tc.filter_targets(repo, bad_inner, ["tests/unit/test_pref.py"]).misses == (
        "tests/unit/test_pref.py",
    )
    rc, stats = _run_pytest_record(repo, ["tests/unit/test_pref.py"], bad_inner)
    assert rc == 0 and stats.cached == 1

    # M1: `run <target> -- -k <expr>` keeps `<target>` in targets and `-k <expr>` in pytest_args.
    seen_cmd: list[str] = []

    def _fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        seen_cmd.extend(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(tc.subprocess, "run", _fake_run)
    code = tc.main(
        [
            "run",
            "--root",
            str(repo),
            "--cache",
            str(bad_inner),
            "--python",
            sys.executable,
            "tests/unit/test_pref.py",
            "--",
            "-k",
            "test_p",
        ]
    )
    assert code == 0
    assert "-k" in seen_cmd and "test_p" in seen_cmd
    assert "tests/unit/test_pref.py" in seen_cmd


def test_gzip_store_roundtrip_corrupt_fail_open_and_retention_caps(tmp_path: Path) -> None:
    """Part B: `.json.gz` round-trip, corrupt gzip fail-open, `env-key` CLI, and retention caps."""
    repo = _make_mini_repo(tmp_path)
    (repo / "local_operator" / "val.py").write_text("X = 1\n", encoding="utf-8")
    (repo / "tests" / "unit" / "test_gz.py").write_text(
        "from local_operator import val\ndef test_v():\n    assert val.X > 0\n",
        encoding="utf-8",
    )
    gz_cache = tmp_path / "ci-cache.json.gz"
    target = "tests/unit/test_gz.py"

    # CLI `env-key` prints the exact 32-hex digest matching compute_env_key().
    env_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "test_cache.py"),
            "env-key",
            "--root",
            str(repo),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    cli_env_key = env_proc.stdout.strip()
    assert cli_env_key == tc.compute_env_key(repo)
    assert len(cli_env_key) == 32

    # Record 3 distinct states with max_entries_per_file=2 -> only 2 survive on disk.
    for n in (1, 2, 3):
        (repo / "local_operator" / "val.py").write_text(f"X = {n}\n", encoding="utf-8")
        frag_dir = tmp_path / f"frags_{n}"
        frag_dir.mkdir()
        env = dict(os.environ)
        env["PYTHONPATH"] = str(repo)
        env[tc.RECORD_DIR_ENV] = str(frag_dir)
        env[tc.REPO_ROOT_ENV] = str(repo)
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-o",
                "addopts=",
                "-p",
                "tests.ci_test_cache",
                "-n",
                "0",
                "-q",
                target,
            ],
            cwd=str(repo),
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        stats = tc.merge_fragments(
            repo,
            gz_cache,
            frag_dir,
            env_key=cli_env_key,
            max_entries_per_file=2,
            max_env_keys=2,
        )
        assert stats.cached == 1

    raw = gz_cache.read_bytes()
    assert raw.startswith(b"\x1f\x8b"), "`.json.gz` cache must be gzip-compressed on disk"
    decoded = json.loads(gzip.decompress(raw).decode("utf-8"))
    entries = decoded["envs"][cli_env_key]["files"][target]
    assert len(entries) == 2

    # States 3 and 2 hit; evicted oldest state 1 misses.
    assert tc.filter_targets(repo, gz_cache, [target]).hits == (target,)
    (repo / "local_operator" / "val.py").write_text("X = 2\n", encoding="utf-8")
    assert tc.filter_targets(repo, gz_cache, [target]).hits == (target,)
    (repo / "local_operator" / "val.py").write_text("X = 1\n", encoding="utf-8")
    assert tc.filter_targets(repo, gz_cache, [target]).misses == (target,)

    # Reject malformed explicit env_key fail-closed.
    with pytest.raises(ValueError, match="invalid env_key"):
        tc.merge_fragments(repo, gz_cache, tmp_path / "frags_1", env_key="not-hex")

    # Corrupt `.json.gz` fails open to empty store without raising.
    bad_gz = tmp_path / "corrupt.json.gz"
    bad_gz.write_bytes(b"\x1f\x8b\x08corrupt-garbage")
    assert tc.load_store(bad_gz)["envs"] == {}


def test_ci_test_cache_coexists_with_pytest_cov_sysmon_without_tainting(tmp_path: Path) -> None:
    """Nightly `--cov` (`core = sysmon`) + `ci_order_owned_first` + `ci_test_cache` stay clean."""
    from tests import ci_test_cache

    # Per-worker coverage data files are never attributed as repo reads/writes.
    root = str(tmp_path)
    prefix = root + os.sep
    assert (
        ci_test_cache._normalize_repo_rel(
            os.path.join(root, ".coverage.runner.pid42.XyZ"), root, root, prefix, prefix
        )
        is None
    )
    assert (
        ci_test_cache._normalize_repo_rel(
            os.path.join(root, "local_operator", "x.json"), root, root, prefix, prefix
        )
        == "local_operator/x.json"
    )

    # A fragment write failure must never raise (fail closed, never red a shard).
    unwritable = tmp_path / "ro"
    unwritable.mkdir()
    unwritable.chmod(0o500)
    try:
        rec = ci_test_cache._DependencyRecorder(tmp_path, unwritable / "frags", "gw0")
        rec.collected_counts["tests/unit/test_x.py"] = 1
        rec.write_fragment(0)
    finally:
        unwritable.chmod(0o700)
    repo = _make_mini_repo(tmp_path)
    (repo / "tests" / "ci_order_owned_first.py").write_text(
        (REPO_ROOT / "tests" / "ci_order_owned_first.py").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (repo / "local_operator" / "math_mod.py").write_text(
        "def double(n: int) -> int:\n    return n * 2\n", encoding="utf-8"
    )
    (repo / "tests" / "unit" / "test_math.py").write_text(
        "from local_operator.math_mod import double\n"
        "def test_double():\n    assert double(3) == 6\n",
        encoding="utf-8",
    )
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "mini-repo"\nversion = "0.1.0"\ndependencies = []\n'
        '[tool.coverage.run]\nsource = ["local_operator"]\ncore = "sysmon"\n',
        encoding="utf-8",
    )
    cache_path = tmp_path / "cov_cache.json.gz"
    rc, stats = _run_pytest_record(
        repo,
        ["tests/unit/test_math.py"],
        cache_path,
        workers="1",
        extra_args=[
            "-p",
            "tests.ci_order_owned_first",
            "--cov",
            "--cov-fail-under=0",
            "--cov-report=",
        ],
    )
    assert rc == 0
    assert stats.cached == 1
    assert stats.skipped_tainted == 0
    assert tc.filter_targets(repo, cache_path, ["tests/unit/test_math.py"]).hits == (
        "tests/unit/test_math.py",
    )


def test_full_suite_ci_test_cache_wiring_invariants_and_real_shell_paths(tmp_path: Path) -> None:
    """Static + live execution pins for Part B cross-branch test-cache wiring in full-suite.yml."""
    wf = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "full-suite.yml").read_text())
    jobs = wf["jobs"]
    test_steps = jobs["test"]["steps"]
    step_by_name = {s.get("name"): s for s in test_steps}

    # 1. Precondition pins immutable shared main test-cache keys before matrix fan-out.
    prec_steps = {s.get("name"): s for s in jobs["precondition"]["steps"]}
    pin_step = prec_steps["Pin shared main test-cache keys"]
    assert "pinned_test_cache_keys" in jobs["precondition"]["outputs"]
    assert "sort=created_at&direction=desc" in str(pin_step["run"])

    # 2. Prep extracts trusted HEAD^1 scripts (all 4 modules incl. shard_tests) on pull_request,
    #    enables lookup on tiered PRs, automatic unplaced/unmapped Tier 3B PRs
    #    (never explicit `run-full-suite`), and 6-hourly main rolling batches,
    #    and records on full release-bump batches using the same lane fallback as `jobs.test`.
    prep = step_by_name["Prepare cross-branch test cache"]
    assert prep["if"] == "matrix.python-version == '3.13'"
    assert (
        prep["env"]["RECORD_TEST_CACHE"]
        == jobs["test"]["outputs"]["record_test_cache"]
        == (
            "${{ (needs.precondition.outputs.release_bump_batch != 'true' "
            "|| (needs.precondition.outputs.lane || needs.changes.outputs.lane) == 'full') "
            "&& needs.changes.outputs.record_test_cache == 'true' && 'true' || 'false' }}"
        )
    )
    prep_run = str(prep["run"])
    for token in (
        'if [ "$EVENT" = "pull_request" ] && [ "$LANE" = "tiered" ]',
        'elif [ "$EVENT" = "pull_request" ] && [ "$TIER" = "3b" ]',
        '[ "$HAS_FULL_SUITE_LABEL" != "true" ]',
        'elif [ "$EVENT" = "schedule" ] && [ "$SCHEDULE" = "41 */6 * * *" ]',
        "trusted_modules=(test_cache affected_tests ci_scope shard_tests)",
        'git show "$base:scripts/$f.py"',
        "$RUNNER_TEMP/trusted-test-cache",
    ):
        assert token in prep_run, token

    # 3. Read-only restore in `test` (NEVER actions/cache@v6 or cache/save in test).
    restore = step_by_name["Restore shared main test cache (read-only)"]
    assert restore["id"] == "test_cache_restore"
    assert restore["uses"] == "actions/cache/restore@v6"
    assert restore.get("continue-on-error") is True
    assert restore["with"]["key"] == "${{ steps.test_cache_prep.outputs.restore_key }}"
    assert (
        restore["with"]["restore-keys"]
        == "${{ steps.test_cache_prep.outputs.restore_fallback_keys }}"
    )
    # Filter's PLAN_PATH MUST match Partition test suite byte-for-byte so tiered rebalance
    # reads the exact artifact downloaded by `Download tiered merge-gate plan`.
    filter_step = step_by_name["Filter shard tests against shared main cache"]
    assert (
        filter_step["env"]["PLAN_PATH"] == step_by_name["Partition test suite"]["env"]["PLAN_PATH"]
    )
    assert filter_step["env"]["RESTORE_OUTCOME"] == "${{ steps.test_cache_restore.outcome }}"
    assert filter_step["env"]["RESTORE_HIT"] == "${{ steps.test_cache_restore.outputs.cache-hit }}"
    for s in test_steps:
        uses = str(s.get("uses", ""))
        assert not uses.startswith("actions/cache@"), f"test job must never write cache: {s}"
        assert not uses.startswith("actions/cache/save@"), f"test job must never save cache: {s}"

    # 3. Run test shard loads `-p tests.ci_test_cache` after `-p tests.ci_order_owned_first`.
    run_shard = str(step_by_name["Run test shard"]["run"])
    assert '-p tests.ci_order_owned_first "${cache_plugin_flags[@]}"' in run_shard
    assert "cache_plugin_flags=(-p tests.ci_test_cache)" in run_shard
    # Fragments go into a per-shard subdir so `merge-multiple` never overwrites
    # same-named `<worker>-<pid>` fragments from different runner VMs.
    assert 'LOP_TEST_CACHE_RECORD_DIR="$TEST_CACHE_FRAG_DIR/shard-${SHARD_INDEX}"' in run_shard

    # Every best-effort cache/artifact step is time-bounded below its job timeout.
    for s in [*test_steps, *jobs["update-test-cache"]["steps"]]:
        if s.get("continue-on-error") is True and (
            "cache" in str(s.get("uses", "")) or "artifact" in str(s.get("uses", ""))
        ):
            assert s.get("timeout-minutes") == 3, s.get("name")
    assert jobs["update-test-cache"]["timeout-minutes"] == 20

    # 4. Live test of the real Filter step: 100% cache hit keeps `head -n 1 shard_tests.txt`,
    #    and a failing filter fails open keeping original `shard_tests.txt`.
    filter_run = str(filter_step["run"])
    work = tmp_path / "filter_work"
    work.mkdir()
    rtemp = tmp_path / "rtemp"
    rtemp.mkdir()
    valid_cache_bytes = gzip.compress(
        json.dumps({"schema": 1, "paths": [], "envs": {}}).encode("utf-8")
    )
    fake_cache = rtemp / "cache.json.gz"
    fake_cache.write_bytes(valid_cache_bytes)
    trusted_dir = tmp_path / "trusted_scripts"
    trusted_dir.mkdir()
    (trusted_dir / "shard_tests.py").write_text(
        (REPO_ROOT / "scripts" / "shard_tests.py").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    stub_hit = trusted_dir / "stub_all_hit.py"
    stub_hit.write_text(
        "import pathlib, sys\n"
        "out = sys.argv[sys.argv.index('--out') + 1]\n"
        "pathlib.Path(out).write_text('', encoding='utf-8')\n",
        encoding="utf-8",
    )
    (work / "shard_tests.txt").write_text(
        "tests/unit/test_first.py\ntests/unit/test_second.py\n", encoding="utf-8"
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "python").symlink_to(sys.executable)
    (bin_dir / "python3").symlink_to(sys.executable)
    base_env = {
        "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
        "RUNNER_TEMP": str(rtemp),
        "GITHUB_WORKSPACE": str(work),
        "GITHUB_STEP_SUMMARY": str(rtemp / "summary.md"),
        "CACHE_SCRIPT": str(stub_hit),
        "CACHE_PATH": str(fake_cache),
    }
    proc_hit = subprocess.run(
        ["bash", "-e", "-c", filter_run], cwd=work, env=base_env, capture_output=True, text=True
    )
    assert proc_hit.returncode == 0, proc_hit.stderr
    assert (work / "shard_tests.txt").read_text(encoding="utf-8").splitlines() == [
        "tests/unit/test_first.py"
    ]

    # Failing filter must fail open with original shard_tests.txt intact.
    stub_fail = trusted_dir / "stub_fail.py"
    stub_fail.write_text("raise SystemExit(2)\n", encoding="utf-8")
    (work / "shard_tests.txt").write_text(
        "tests/unit/test_first.py\ntests/unit/test_second.py\n", encoding="utf-8"
    )
    proc_fail = subprocess.run(
        ["bash", "-e", "-c", filter_run],
        cwd=work,
        env={**base_env, "CACHE_SCRIPT": str(stub_fail)},
        capture_output=True,
        text=True,
    )
    assert proc_fail.returncode == 0, proc_fail.stderr
    assert (work / "shard_tests.txt").read_text(encoding="utf-8").splitlines() == [
        "tests/unit/test_first.py",
        "tests/unit/test_second.py",
    ]

    # 4b. Live test of multi-shard pinned filter-then-shard rebalancing:
    #     run all 3 shards against a synthetic plan with skewed cached vs remaining weights,
    #     and prove union == 100% of remaining with zero duplicates, zero gaps, balanced loads,
    #     isolation from untrusted PR scripts/stdlib decoys, fail-closed on missing/non-hit/corrupt
    #     pinned cache, and smoke-file fallback on empty buckets.
    rebal_work = tmp_path / "rebal_work"
    (rebal_work / "scripts").mkdir(parents=True)
    (rebal_work / "tests" / "unit").mkdir(parents=True)
    # Plant hostile untrusted PR scripts AND a stdlib-shadowing `argparse.py` decoy in
    # `$GITHUB_WORKSPACE/scripts`: Filter MUST run under `python3 -I` and load trusted
    # `shard_tests.py` from `Path(CACHE_SCRIPT).resolve().parent`, never from workspace.
    (rebal_work / "scripts" / "shard_tests.py").write_text(
        'raise RuntimeError("untrusted workspace shard_tests executed")\n',
        encoding="utf-8",
    )
    (rebal_work / "scripts" / "argparse.py").write_text(
        'raise RuntimeError("untrusted workspace argparse decoy executed")\n',
        encoding="utf-8",
    )
    for name in ("test_a.py", "test_b.py", "test_c.py", "test_d.py", "test_e.py", "test_f.py"):
        (rebal_work / "tests" / "unit" / name).write_text("def test_ok(): pass\n", encoding="utf-8")
    # 6 tests: a,b,c are heavy remaining tests all placed on shard 0 pre-cache;
    # d,e,f are cached hits. Rebalance must spread a,b,c evenly 1 per shard across 3 shards.
    (rebal_work / "tests" / "durations.json").write_text(
        json.dumps(
            {
                "durations": {
                    "tests/unit/test_a.py": 100.0,
                    "tests/unit/test_b.py": 95.0,
                    "tests/unit/test_c.py": 90.0,
                    "tests/unit/test_d.py": 10.0,
                    "tests/unit/test_e.py": 10.0,
                    "tests/unit/test_f.py": 10.0,
                },
                "fallback_seconds": 5.0,
            }
        ),
        encoding="utf-8",
    )
    plan_file = rtemp / "merge-gate-plan" / "merge-gate-plan.json"
    plan_file.parent.mkdir(parents=True, exist_ok=True)
    plan_file.write_text(
        json.dumps(
            {
                "unit_shards": [
                    ["tests/unit/test_a.py", "tests/unit/test_b.py", "tests/unit/test_c.py"],
                    ["tests/unit/test_d.py", "tests/unit/test_e.py"],
                    ["tests/unit/test_f.py"],
                ]
            }
        ),
        encoding="utf-8",
    )
    stub_partial = trusted_dir / "stub_partial.py"
    stub_partial.write_text(
        "import pathlib, sys\n"
        "out = sys.argv[sys.argv.index('--out') + 1]\n"
        "pathlib.Path(out).write_text("
        "'tests/unit/test_a.py\\ntests/unit/test_b.py\\ntests/unit/test_c.py\\n', "
        "encoding='utf-8')\n",
        encoding="utf-8",
    )
    rebal_base_env = {
        **base_env,
        "GITHUB_WORKSPACE": str(rebal_work),
        "CACHE_SCRIPT": str(stub_partial),
        "REBALANCE": "true",
        "PINNED_KEY": "test-cache-v1-linux-py3.13-0123456789abcdef-1-1",
        "RESTORE_OUTCOME": "success",
        "RESTORE_HIT": "true",
        "LANE": "tiered",
        "PLAN_PATH": str(plan_file),
        "SHARDS_JSON": "[0, 1, 2]",
        "RUN_SERIAL_CONTROLS": "false",
    }
    shard_outputs: list[list[str]] = []
    for idx in range(3):
        proc_r = subprocess.run(
            ["bash", "-e", "-c", filter_run],
            cwd=rebal_work,
            env={**rebal_base_env, "SHARD_INDEX": str(idx)},
            capture_output=True,
            text=True,
        )
        assert proc_r.returncode == 0, proc_r.stderr
        shard_outputs.append(
            (rebal_work / "shard_tests.txt").read_text(encoding="utf-8").splitlines()
        )
    # Each of the 3 heavy remaining files lands on its own shard (1 per shard, union == 100%).
    assert [len(b) for b in shard_outputs] == [1, 1, 1], shard_outputs
    assert sorted(t for b in shard_outputs for t in b) == [
        "tests/unit/test_a.py",
        "tests/unit/test_b.py",
        "tests/unit/test_c.py",
    ]

    # Full-lane rebalance also loads trusted `shard_tests.collect_test_files` cleanly
    # despite hostile `$GITHUB_WORKSPACE/scripts/{shard_tests,argparse}.py`.
    full_outputs: list[list[str]] = []
    for idx in range(3):
        proc_full = subprocess.run(
            ["bash", "-e", "-c", filter_run],
            cwd=rebal_work,
            env={**rebal_base_env, "LANE": "full", "SHARD_INDEX": str(idx)},
            capture_output=True,
            text=True,
        )
        assert proc_full.returncode == 0, proc_full.stderr
        full_outputs.append(
            (rebal_work / "shard_tests.txt").read_text(encoding="utf-8").splitlines()
        )
    assert [len(b) for b in full_outputs] == [1, 1, 1], full_outputs

    # Fail-closed when REBALANCE=true and pinned cache is missing, restore did not hit,
    # restore outcome was non-success, or the downloaded gzip/JSON store is corrupt/invalid.
    corrupt_cache = rtemp / "corrupt.json.gz"
    corrupt_cache.write_bytes(b"\x1f\x8bnot-valid-gzip")
    bad_schema_cache = rtemp / "bad_schema.json.gz"
    bad_schema_cache.write_bytes(
        gzip.compress(json.dumps({"schema": True, "paths": [], "envs": {}}).encode("utf-8"))
    )
    for extra_env, expected_msg in (
        ({"CACHE_PATH": str(rtemp / "missing.json.gz")}, "failing closed"),
        ({"RESTORE_HIT": "false"}, "failing closed"),
        ({"RESTORE_OUTCOME": "failure"}, "failing closed"),
        ({"CACHE_PATH": str(corrupt_cache)}, "integrity validation"),
        ({"CACHE_PATH": str(bad_schema_cache)}, "integrity validation"),
    ):
        proc_bad = subprocess.run(
            ["bash", "-e", "-c", filter_run],
            cwd=rebal_work,
            env={**rebal_base_env, "SHARD_INDEX": "1", **extra_env},
            capture_output=True,
            text=True,
        )
        assert proc_bad.returncode != 0, extra_env
        assert expected_msg in proc_bad.stdout, (extra_env, proc_bad.stdout, proc_bad.stderr)

    # Empty rebalanced bucket falls back cleanly to 1 deterministic smoke file.
    proc_empty_bucket = subprocess.run(
        ["bash", "-e", "-c", filter_run],
        cwd=rebal_work,
        env={**rebal_base_env, "CACHE_SCRIPT": str(stub_hit), "SHARD_INDEX": "2"},
        capture_output=True,
        text=True,
    )
    assert proc_empty_bucket.returncode == 0, proc_empty_bucket.stderr
    assert (rebal_work / "shard_tests.txt").read_text(encoding="utf-8").splitlines() == [
        "tests/unit/test_a.py"
    ]

    # 4c. Live shell tests for `Pin shared main test-cache keys` and
    #     `Prepare cross-branch test cache`.
    pin_run = str(pin_step["run"])
    curl_ok_dir = tmp_path / "curl_ok"
    curl_ok_dir.mkdir()
    (curl_ok_dir / "curl").write_text(
        "#!/bin/sh\n"
        "cat <<'JSON'\n"
        '{"actions_caches": ['
        '{"key": "test-cache-v1-linux-py3.13-0123456789abcdef-100-1"},'
        '{"key": "test-cache-v1-linux-py3.13-0123456789abcdef-100-1"},'
        '{"key": "test-cache-v1-linux-py3.13-badkey-100-1"},'
        '{"key": "other-prefix-0123456789abcdef-100-1"},'
        '{"key": "test-cache-v1-linux-py3.13-fedcba9876543210-99-2"}'
        "]}\n"
        "JSON\n",
        encoding="utf-8",
    )
    (curl_ok_dir / "curl").chmod(0o755)
    pin_out_ok = rtemp / "pin_ok.out"
    pin_out_ok.write_text("", encoding="utf-8")
    proc_pin_ok = subprocess.run(
        ["bash", "-e", "-c", pin_run],
        cwd=work,
        env={
            "PATH": f"{curl_ok_dir}:{bin_dir}:{os.environ.get('PATH', '')}",
            "GH_TOKEN": "tok",
            "GITHUB_API_URL": "https://api.example.test",
            "GITHUB_REPOSITORY": "owner/repo",
            "GITHUB_OUTPUT": str(pin_out_ok),
        },
        capture_output=True,
        text=True,
    )
    assert proc_pin_ok.returncode == 0, proc_pin_ok.stderr
    pin_ok_kv = dict(
        line.split("=", 1)
        for line in pin_out_ok.read_text(encoding="utf-8").splitlines()
        if "=" in line
    )
    assert pin_ok_kv["keys"] == (
        '["test-cache-v1-linux-py3.13-0123456789abcdef-100-1",'
        '"test-cache-v1-linux-py3.13-fedcba9876543210-99-2"]'
    )
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", pin_ok_kv["uv_exclude_newer"])
    assert "uv_exclude_newer" in jobs["precondition"]["outputs"]
    install_step = step_by_name["Install dependencies"]
    assert "UV_EXCLUDE_NEWER" not in install_step["env"]
    assert install_step["env"]["PIN_UV_EXCLUDE_NEWER"] == (
        "${{ needs.precondition.outputs.uv_exclude_newer || '' }}"
    )
    assert '${PIN_UV_EXCLUDE_NEWER:+--exclude-newer "$PIN_UV_EXCLUDE_NEWER"}' in str(
        install_step["run"]
    )

    curl_fail_dir = tmp_path / "curl_fail"
    curl_fail_dir.mkdir()
    (curl_fail_dir / "curl").write_text("#!/bin/sh\nexit 22\n", encoding="utf-8")
    (curl_fail_dir / "curl").chmod(0o755)
    pin_out_fail = rtemp / "pin_fail.out"
    pin_out_fail.write_text("", encoding="utf-8")
    proc_pin_fail = subprocess.run(
        ["bash", "-e", "-c", pin_run],
        cwd=work,
        env={
            "PATH": f"{curl_fail_dir}:{bin_dir}:{os.environ.get('PATH', '')}",
            "GH_TOKEN": "tok",
            "GITHUB_API_URL": "https://api.example.test",
            "GITHUB_REPOSITORY": "owner/repo",
            "GITHUB_OUTPUT": str(pin_out_fail),
        },
        capture_output=True,
        text=True,
    )
    assert proc_pin_fail.returncode == 0, proc_pin_fail.stderr
    pin_fail_kv = dict(
        line.split("=", 1)
        for line in pin_out_fail.read_text(encoding="utf-8").splitlines()
        if "=" in line
    )
    assert pin_fail_kv["keys"] == "[]"
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", pin_fail_kv["uv_exclude_newer"])

    # Live `Prepare cross-branch test cache` test against a real 2-commit git repo
    # so `HEAD^1` extraction of all 4 scripts is exercised end-to-end.
    prep_repo = tmp_path / "prep_repo"
    (prep_repo / "scripts").mkdir(parents=True)
    git_env = {
        **os.environ,
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_SYSTEM": "/dev/null",
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "init", "-q"], cwd=prep_repo, env=git_env, check=True)
    fake_env_key = "0123456789abcdef0123456789abcdef"
    (prep_repo / "scripts" / "test_cache.py").write_text(
        f'import sys\nif len(sys.argv) > 1 and sys.argv[1] == "env-key": print("{fake_env_key}")\n',
        encoding="utf-8",
    )
    for helper in ("affected_tests.py", "ci_scope.py", "shard_tests.py"):
        (prep_repo / "scripts" / helper).write_text("# trusted base\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=prep_repo, env=git_env, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=prep_repo, env=git_env, check=True)
    # Second commit mutates scripts/test_cache.py so HEAD != HEAD^1; PR prep must extract HEAD^1.
    (prep_repo / "scripts" / "test_cache.py").write_text(
        'raise SystemExit("untrusted PR HEAD executed")\n', encoding="utf-8"
    )
    subprocess.run(["git", "add", "."], cwd=prep_repo, env=git_env, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "pr"], cwd=prep_repo, env=git_env, check=True)

    def _run_prep(overrides: dict[str, str]) -> tuple[dict[str, str], str]:
        out_file = rtemp / f"prep_{len(list(rtemp.glob('prep_*.out')))}.out"
        out_file.write_text("", encoding="utf-8")
        prep_rtemp = rtemp / f"prep_rt_{out_file.stem}"
        prep_rtemp.mkdir()
        env = {
            "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
            "RUNNER_TEMP": str(prep_rtemp),
            "GITHUB_WORKSPACE": str(prep_repo),
            "GITHUB_OUTPUT": str(out_file),
            "EVENT": "pull_request",
            "SCHEDULE": "",
            "TIER": "2",
            "LANE": "tiered",
            "LANE_REASON": "Tier 2",
            "HAS_FULL_SUITE_LABEL": "false",
            "SHARDS_JSON": "[0, 1]",
            "PINNED_TEST_CACHE_KEYS": ('["test-cache-v1-linux-py3.13-0123456789abcdef-42-1"]'),
            "RECORD_TEST_CACHE": "false",
            **overrides,
        }
        proc = subprocess.run(
            ["bash", "-e", "-c", prep_run],
            cwd=prep_repo,
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr
        parsed_out: dict[str, str] = {}
        for line in out_file.read_text(encoding="utf-8").splitlines():
            k, _, v = line.partition("=")
            parsed_out[k] = v
        return parsed_out, proc.stdout

    # (a) Multi-shard tiered PR with matching pinned key enables exact-key rebalance and extracts
    #     all 4 trusted HEAD^1 modules (ignoring hostile HEAD `scripts/test_cache.py`).
    out_multi, _ = _run_prep({})
    assert out_multi["lookup"] == "true"
    assert out_multi["rebalance"] == "true"
    assert out_multi["restore_key"] == "test-cache-v1-linux-py3.13-0123456789abcdef-42-1"
    assert out_multi["restore_fallback_keys"] == ""
    extracted_dir = Path(out_multi["script"]).parent
    assert sorted(p.name for p in extracted_dir.glob("*.py")) == [
        "affected_tests.py",
        "ci_scope.py",
        "shard_tests.py",
        "test_cache.py",
    ]

    # (b) Single-shard tiered PR keeps pinned exact restore_key with rebalance=false.
    out_single, _ = _run_prep({"SHARDS_JSON": "[0]"})
    assert out_single["lookup"] == "true"
    assert out_single["rebalance"] == "false"
    assert out_single["restore_key"] == "test-cache-v1-linux-py3.13-0123456789abcdef-42-1"

    # (c) Automatic unplaced Tier 3B PR enables lookup + rebalance; explicit `run-full-suite`
    #     or hard-denylist Tier 3B stays 100% uncached.
    out_t3b_auto, _ = _run_prep(
        {
            "TIER": "3b",
            "LANE": "full",
            "LANE_REASON": "Tier 3B: unplaced script scripts/foo.py",
            "SHARDS_JSON": "[0, 1, 2, 3, 4, 5]",
        }
    )
    assert out_t3b_auto["lookup"] == "true"
    assert out_t3b_auto["rebalance"] == "true"

    for blocked_overrides in (
        {
            "TIER": "3b",
            "LANE": "full",
            "LANE_REASON": "Tier 3B: unplaced script scripts/foo.py",
            "HAS_FULL_SUITE_LABEL": "true",
        },
        {
            "TIER": "3b",
            "LANE": "full",
            "LANE_REASON": "Tier 3B: workflow/CI edit",
        },
    ):
        out_blocked, _ = _run_prep(blocked_overrides)
        assert out_blocked["lookup"] == "false"
        assert out_blocked["rebalance"] == "false"

    # (d) Non-list JSON in PINNED_TEST_CACHE_KEYS must not crash or drop shard_count.
    out_nonlist, stdout_nonlist = _run_prep(
        {"PINNED_TEST_CACHE_KEYS": '{"unexpected": true}', "SHARDS_JSON": "[0, 1]"}
    )
    assert out_nonlist["lookup"] == "true"
    assert out_nonlist["pinned_key"] == ""
    assert out_nonlist["rebalance"] == "false"
    assert out_nonlist["restore_fallback_keys"] == "test-cache-v1-linux-py3.13-0123456789abcdef-"
    assert "shards=2" in stdout_nonlist

    # (e) Full release-bump push on main records fragments without lookup or rebalance.
    (prep_repo / "scripts" / "test_cache.py").write_text(
        f'import sys\nif len(sys.argv) > 1 and sys.argv[1] == "env-key": print("{fake_env_key}")\n',
        encoding="utf-8",
    )
    out_push, _ = _run_prep(
        {
            "EVENT": "push",
            "TIER": "full",
            "LANE": "full",
            "RELEASE_BUMP_BATCH": "true",
            "RECORD_TEST_CACHE": "true",
            "SHARDS_JSON": "[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]",
        }
    )
    assert out_push["lookup"] == "false"
    assert out_push["record"] == "true"
    assert out_push["rebalance"] == "false"

    # (f) Tiered release-bump push on main enables lookup + rebalance (never records);
    #     non-release-bump pushes keep lookup disabled.
    out_bump_tiered, _ = _run_prep(
        {
            "EVENT": "push",
            "TIER": "2",
            "LANE": "release_bump_tiered",
            "RELEASE_BUMP_BATCH": "true",
            "RECORD_TEST_CACHE": "false",
            "SHARDS_JSON": "[0, 1]",
        }
    )
    assert out_bump_tiered["lookup"] == "true"
    assert out_bump_tiered["rebalance"] == "true"
    assert out_bump_tiered["record"] == "false"

    out_non_bump_push, _ = _run_prep(
        {
            "EVENT": "push",
            "TIER": "2",
            "LANE": "tiered",
            "RELEASE_BUMP_BATCH": "false",
            "RECORD_TEST_CACHE": "false",
            "SHARDS_JSON": "[0, 1]",
        }
    )
    assert out_non_bump_push["lookup"] == "false"
    assert out_non_bump_push["rebalance"] == "false"

    # 5. `update-test-cache` job invariants & live env-key agreement check.
    upd = jobs["update-test-cache"]
    assert upd["needs"] == ["test"]
    assert upd["permissions"] == {"contents": "read", "actions": "write"}
    assert "github." not in str(upd["if"])
    upd_steps = {s.get("name"): s for s in upd["steps"]}
    save_step = upd_steps["Save updated shared main test cache"]
    assert save_step["uses"] == "actions/cache/save@v6"
    assert "github.ref == 'refs/heads/main'" in str(save_step["if"])
    assert "steps.merge.outputs.changed == 'true'" in str(save_step["if"])
    prune_step = upd_steps["Prune older test-cache generations"]
    assert "steps.save.outcome == 'success'" in str(prune_step["if"])
    assert '--prune-prefix-only "test-cache-v1-linux-py3.13-"' in str(prune_step["run"])
    assert "--keep-main-per-family 2" in str(prune_step["run"])
    # The prune argv must parse under the real helper's argparse (a stray flag
    # such as `--apply` would exit 2 and, behind continue-on-error, silently
    # leave every generation in place).
    import shlex

    from scripts import prune_actions_caches

    prune_cmd = " ".join(
        line.strip().rstrip("\\").strip()
        for line in str(prune_step["run"]).splitlines()
        if line.strip() and not line.strip().startswith(("if ", "fi"))
    )
    argv = shlex.split(prune_cmd)
    argv = argv[argv.index("scripts/prune_actions_caches.py") + 1 :]
    parsed = prune_actions_caches.build_parser().parse_args(
        [a.replace("$GITHUB_REPOSITORY", "owner/repo") for a in argv]
    )
    assert parsed.prune_prefix_only == "test-cache-v1-linux-py3.13-"
    assert parsed.keep_main_per_family == 2
    assert parsed.dry_run is False

    # Live execution of `Resolve verified shard env key` step:
    resolve_run = str(upd_steps["Resolve verified shard env key"]["run"])
    frags_ok = tmp_path / "frags_ok"
    frags_ok.mkdir()
    good_key = "a" * 32
    (frags_ok / "env_key-0.txt").write_text(good_key + "\n", encoding="utf-8")
    (frags_ok / "env_key-1.txt").write_text(good_key + "\n", encoding="utf-8")
    (frags_ok / "fragment-gw0-1.json").write_text("{}", encoding="utf-8")
    gh_out_ok = tmp_path / "gh_out_ok.txt"
    gh_out_ok.write_text("", encoding="utf-8")
    res_ok = subprocess.run(
        ["bash", "-e", "-c", resolve_run],
        env={
            "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
            "FRAG_DIR": str(frags_ok),
            "GITHUB_OUTPUT": str(gh_out_ok),
            "RUNNER_TEMP": str(rtemp),
        },
        capture_output=True,
        text=True,
    )
    assert res_ok.returncode == 0, res_ok.stderr
    assert f"valid=true\nenv_key={good_key}\nkey_prefix={good_key[:16]}\n" in gh_out_ok.read_text()

    # Mismatched shard env keys fail closed (`valid=false`).
    (frags_ok / "env_key-1.txt").write_text("b" * 32 + "\n", encoding="utf-8")
    gh_out_bad = tmp_path / "gh_out_bad.txt"
    gh_out_bad.write_text("", encoding="utf-8")
    res_bad = subprocess.run(
        ["bash", "-e", "-c", resolve_run],
        env={
            "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
            "FRAG_DIR": str(frags_ok),
            "GITHUB_OUTPUT": str(gh_out_bad),
            "RUNNER_TEMP": str(rtemp),
        },
        capture_output=True,
        text=True,
    )
    assert res_bad.returncode == 0, res_bad.stderr
    assert "valid=false" in gh_out_bad.read_text()


def test_warm_import_fast_path_scales_and_invalidates_across_files_and_swaps(
    tmp_path: Path,
) -> None:
    """Tight-loop function-local imports stay fast and keep exact dependency attribution."""
    repo = _make_mini_repo(tmp_path)
    pkg = repo / "local_operator" / "hot"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "leaf.py").write_text("VAL = 1\n", encoding="utf-8")
    (pkg / "alt.py").write_text("VAL = 2\n", encoding="utf-8")
    (pkg / "sub.py").write_text("SUB_VAL = 3\n", encoding="utf-8")
    (pkg / "caller.py").write_text(
        "def read_rel() -> int:\n"
        "    from .leaf import VAL\n"
        "    return VAL\n"
        "def read_abs() -> int:\n"
        "    from local_operator.hot.leaf import VAL\n"
        "    return VAL\n",
        encoding="utf-8",
    )
    # M2 setup: top-level package whose __init__.py reads a data file on cold import.
    toppkg = repo / "toppkg"
    toppkg.mkdir(parents=True)
    fx = repo / "fixtures"
    fx.mkdir()
    (fx / "top.txt").write_text("v1\n", encoding="utf-8")
    (toppkg / "__init__.py").write_text(
        "from pathlib import Path\n"
        "TOP = (\n"
        "    Path(__file__).resolve().parents[1] / 'fixtures' / 'top.txt'\n"
        ").read_text().strip()\n",
        encoding="utf-8",
    )
    (toppkg / "child.py").write_text("CHILD = 1\n", encoding="utf-8")

    # Non-tautological sys.modules swap: synthesize a ModuleType pointing __file__
    # at alt.py WITHOUT importing alt.py, so ONLY the `is warm_mod` identity check
    # on the memoized fast path can attribute alt.py to test_hot_one.py!
    (repo / "tests" / "unit" / "test_hot_one.py").write_text(
        "import sys, types\n"
        "from pathlib import Path\n"
        "from local_operator.hot import caller\n"
        "def test_tight_loop():\n"
        "    total = 0\n"
        "    for _ in range(5000):\n"
        "        total += caller.read_rel() + caller.read_abs()\n"
        "    assert total == 10000\n"
        "def test_sys_modules_swap_without_importing_alt(monkeypatch):\n"
        "    alt_path = str(\n"
        "        Path(__file__).resolve().parents[2] / 'local_operator' / 'hot' / 'alt.py'\n"
        "    )\n"
        "    fake = types.ModuleType('local_operator.hot.leaf')\n"
        "    fake.__file__ = alt_path\n"
        "    fake.VAL = 2\n"
        "    monkeypatch.setitem(sys.modules, 'local_operator.hot.leaf', fake)\n"
        "    from local_operator.hot.leaf import VAL\n"
        "    assert VAL == 2\n"
        "def test_exotic_fromlist_bool_and_single_use_iterator():\n"
        "    mod_bool = __import__('local_operator.hot.leaf', fromlist=True)\n"
        "    assert mod_bool.VAL == 1\n"
        "    mod_iter = __import__('local_operator.hot', fromlist=iter(['sub']))\n"
        "    assert mod_iter.sub.SUB_VAL == 3\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_hot_two.py").write_text(
        "from local_operator.hot import caller\n"
        "def test_second_file_warm_import():\n"
        "    assert caller.read_rel() == 1 and caller.read_abs() == 1\n",
        encoding="utf-8",
    )
    # M2 regression: child already in sys.modules while top-level `toppkg` is absent;
    # test_m2_first cold-imports toppkg via `import toppkg.child` (CPython loads
    # `toppkg/__init__.py` because fromlist is empty), then test_m2_second imports
    # toppkg warm. Editing fixtures/top.txt must miss BOTH.
    (repo / "tests" / "unit" / "test_m2_first.py").write_text(
        "import sys, types\n"
        "def test_warm_child_missing_parent():\n"
        "    stub = types.ModuleType('toppkg.child')\n"
        "    stub.CHILD = 1\n"
        "    sys.modules['toppkg.child'] = stub\n"
        "    sys.modules.pop('toppkg', None)\n"
        "    import toppkg.child\n"
        "    assert toppkg.TOP == 'v1'\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_m2_second.py").write_text(
        "def test_reads_warm_toppkg():\n" "    import toppkg as tp\n" "    assert tp.TOP == 'v1'\n",
        encoding="utf-8",
    )
    cache_path = tmp_path / "hot.json.gz"
    targets = [
        "tests/unit/test_hot_one.py",
        "tests/unit/test_hot_two.py",
        "tests/unit/test_m2_first.py",
        "tests/unit/test_m2_second.py",
    ]

    import time

    t0 = time.monotonic()
    rc, stats = _run_pytest_record(repo, targets, cache_path, workers="0")
    elapsed = time.monotonic() - t0
    assert rc == 0
    assert stats.cached == 4
    assert elapsed < 15.0, f"5,000 tight-loop warm imports took {elapsed:.2f}s"
    assert set(tc.filter_targets(repo, cache_path, targets).hits) == set(targets)

    # Editing leaf.py must invalidate BOTH test_hot_one and test_hot_two.
    (pkg / "leaf.py").write_text("VAL = 99\n", encoding="utf-8")
    fres_leaf = tc.filter_targets(repo, cache_path, targets[:2])
    assert set(fres_leaf.misses) == set(targets[:2])

    # Restore leaf.py; editing alt.py (ONLY seen via synthetic sys.modules swap)
    # must invalidate test_hot_one while keeping test_hot_two warm!
    (pkg / "leaf.py").write_text("VAL = 1\n", encoding="utf-8")
    assert set(tc.filter_targets(repo, cache_path, targets[:2]).hits) == set(targets[:2])
    (pkg / "alt.py").write_text("VAL = 42\n", encoding="utf-8")
    fres_alt = tc.filter_targets(repo, cache_path, targets[:2])
    assert fres_alt.misses == ("tests/unit/test_hot_one.py",)
    assert fres_alt.hits == ("tests/unit/test_hot_two.py",)

    # M2: editing fixtures/top.txt must invalidate BOTH test_m2_first and test_m2_second!
    (fx / "top.txt").write_text("v2\n", encoding="utf-8")
    fres_m2 = tc.filter_targets(repo, cache_path, targets[2:])
    assert set(fres_m2.misses) == set(targets[2:])


def test_import_frame_does_not_splash_sibling_reads_onto_clean_leaf(tmp_path: Path) -> None:
    """Outer import frames must not attribute sibling cold-import data reads to clean leaves."""
    repo = _make_mini_repo(tmp_path)
    fx = repo / "fixtures"
    fx.mkdir(parents=True)
    (fx / "secret.txt").write_text("v1", encoding="utf-8")

    pkg = repo / "local_operator" / "sib"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "clean.py").write_text("CLEAN = 1\n", encoding="utf-8")
    (pkg / "reader.py").write_text(
        "from pathlib import Path\n"
        "DATA = (Path(__file__).resolve().parents[2] / 'fixtures' / 'secret.txt').read_text()\n",
        encoding="utf-8",
    )
    (pkg / "parent.py").write_text(
        "from local_operator.sib.clean import CLEAN\n"
        "from local_operator.sib.reader import DATA\n"
        "OUT = f'{CLEAN}:{DATA}'\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_warm_pkg.py").write_text(
        "import local_operator.sib\ndef test_w():\n    assert local_operator.sib is not None\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_parent.py").write_text(
        "def test_p():\n"
        "    from local_operator.sib import parent\n"
        "    assert parent.OUT == '1:v1'\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_parent_warm.py").write_text(
        "def test_pw():\n"
        "    from local_operator.sib import parent\n"
        "    assert parent.OUT == '1:v1'\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_clean_only.py").write_text(
        "def test_c():\n"
        "    from local_operator.sib.clean import CLEAN\n"
        "    assert CLEAN == 1\n",
        encoding="utf-8",
    )

    cache_path = tmp_path / "cache.json"
    targets = [
        "tests/unit/test_warm_pkg.py",
        "tests/unit/test_parent.py",
        "tests/unit/test_parent_warm.py",
        "tests/unit/test_clean_only.py",
    ]
    rc, stats = _run_pytest_record(repo, targets, cache_path, workers="0")
    assert rc == 0 and stats.cached == 4
    assert set(tc.filter_targets(repo, cache_path, targets).hits) == set(targets)

    # Editing fixtures/secret.txt must invalidate BOTH parent tests, NOT test_clean_only.
    (fx / "secret.txt").write_text("v2", encoding="utf-8")
    res = tc.filter_targets(repo, cache_path, targets[1:])
    assert set(res.misses) == {"tests/unit/test_parent.py", "tests/unit/test_parent_warm.py"}
    assert res.hits == ("tests/unit/test_clean_only.py",)


def test_filefinder_fill_cache_ignores_unrelated_siblings_but_fails_closed(tmp_path: Path) -> None:
    """Suppressing `FileFinder._fill_cache` keeps sibling additions warm while staying sound."""
    repo = _make_mini_repo(tmp_path)
    sub = repo / "local_operator" / "subpkg"
    sub.mkdir(parents=True)
    (sub / "__init__.py").write_text("", encoding="utf-8")
    (sub / "leaf.py").write_text("VAL = 10\n", encoding="utf-8")
    tdir = repo / "tests" / "unit" / "subt"
    tdir.mkdir(parents=True)
    (tdir / "__init__.py").write_text("", encoding="utf-8")

    (tdir / "test_good.py").write_text(
        "from local_operator.subpkg.leaf import VAL\ndef test_g():\n    assert VAL == 10\n",
        encoding="utf-8",
    )
    (tdir / "test_neg_import.py").write_text(
        "def test_neg():\n"
        "    try:\n"
        "        import local_operator.subpkg.optional_mod\n"
        "        found = True\n"
        "    except ImportError:\n"
        "        found = False\n"
        "    assert not found\n",
        encoding="utf-8",
    )
    (tdir / "test_pkgutil.py").write_text(
        "import pkgutil\n"
        "import local_operator.subpkg as sp\n"
        "def test_iter():\n"
        "    names = {m.name for m in pkgutil.iter_modules(sp.__path__)}\n"
        "    assert 'leaf' in names\n",
        encoding="utf-8",
    )
    (tdir / "test_find_spec.py").write_text(
        "import importlib.util\n"
        "def test_spec():\n"
        "    assert importlib.util.find_spec('local_operator.subpkg.leaf') is not None\n",
        encoding="utf-8",
    )

    cache_path = tmp_path / "cache.json"
    targets = [
        "tests/unit/subt/test_good.py",
        "tests/unit/subt/test_neg_import.py",
        "tests/unit/subt/test_pkgutil.py",
        "tests/unit/subt/test_find_spec.py",
    ]
    rc, stats = _run_pytest_record(repo, targets, cache_path, workers="0")
    assert rc == 0 and stats.cached == 4

    # Adding a new unrelated test file in tests/unit/subt/ must NOT invalidate any of the 4!
    (tdir / "test_brand_new.py").write_text("def test_new(): pass\n", encoding="utf-8")
    assert set(tc.filter_targets(repo, cache_path, targets).hits) == set(targets)

    # Adding a new module in local_operator/subpkg/ MUST invalidate test_neg_import & test_pkgutil
    # while keeping test_good warm!
    opt = sub / "optional_mod.py"
    opt.write_text("X = 1\n", encoding="utf-8")
    res_opt = tc.filter_targets(repo, cache_path, targets)
    assert "tests/unit/subt/test_good.py" in res_opt.hits
    assert "tests/unit/subt/test_neg_import.py" in res_opt.misses
    assert "tests/unit/subt/test_pkgutil.py" in res_opt.misses
    opt.unlink()

    # Deleting leaf.py MUST invalidate positive importlib.util.find_spec too.
    (sub / "leaf.py").unlink()
    assert tc.filter_targets(repo, cache_path, ["tests/unit/subt/test_find_spec.py"]).misses == (
        "tests/unit/subt/test_find_spec.py",
    )
    (sub / "leaf.py").write_text("VAL = 10\n", encoding="utf-8")

    # Creating a shadowing package `leaf/__init__.py` alongside `leaf.py` MUST invalidate test_good.
    shadow_dir = sub / "leaf"
    shadow_dir.mkdir()
    (shadow_dir / "__init__.py").write_text("VAL = 999\n", encoding="utf-8")
    res_shadow = tc.filter_targets(repo, cache_path, ["tests/unit/subt/test_good.py"])
    assert res_shadow.misses == ("tests/unit/subt/test_good.py",)


def test_precise_pep562_expansion_and_legacy_fallback(tmp_path: Path) -> None:
    """Ancestor-only PEP 562 packages skip lazy targets; bare/unmapped/chained fail closed."""
    repo = _make_mini_repo(tmp_path)
    prov = repo / "local_operator" / "prov"
    prov.mkdir(parents=True)
    (prov / "leaf.py").write_text("def g():\n    return 1\n", encoding="utf-8")
    (prov / "reg.py").write_text("REG = {'k': 1}\n", encoding="utf-8")
    (prov / "other.py").write_text("OTHER = 2\n", encoding="utf-8")
    (prov / "secret.py").write_text("DYN = 3\n", encoding="utf-8")
    chained = prov / "chained"
    chained.mkdir()
    (chained / "impl.py").write_text("CHAIN_VAL = 4\n", encoding="utf-8")
    (chained / "__init__.py").write_text(
        "import importlib\n"
        "_MAP = {'CHAIN_VAL': ('.impl', 'CHAIN_VAL')}\n"
        "def __getattr__(name):\n"
        "    if name in _MAP:\n"
        "        m, a = _MAP[name]\n"
        "        return getattr(importlib.import_module(m, __name__), a)\n"
        "    raise AttributeError(name)\n",
        encoding="utf-8",
    )
    (prov / "__init__.py").write_text(
        "import importlib\n"
        "_UNRELATED_DICT = {'DYN': '.leaf'}\n"
        "_EXPORTS = {\n"
        "    'REG': ('.reg', 'REG'),\n"
        "    'OTHER': ('.other', 'OTHER'),\n"
        "    'CHAIN_VAL': ('.chained', 'CHAIN_VAL'),\n"
        "}\n"
        "def __getattr__(name):\n"
        "    if name in _EXPORTS:\n"
        "        m, a = _EXPORTS[name]\n"
        "        val = getattr(importlib.import_module(m, __name__), a)\n"
        "        globals()[name] = val\n"
        "        return val\n"
        "    if name.startswith('DY'):\n"
        "        val = getattr(importlib.import_module('.secret', __name__), name)\n"
        "        globals()[name] = val\n"
        "        return val\n"
        "    raise AttributeError(name)\n",
        encoding="utf-8",
    )

    (repo / "tests" / "unit" / "test_leaf_only.py").write_text(
        "from local_operator.prov.leaf import g\ndef test_l():\n    assert g() == 1\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_reg_only.py").write_text(
        "def test_r():\n    from local_operator.prov import REG\n    assert REG['k'] == 1\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_bare_pkg.py").write_text(
        "import local_operator.prov as p\ndef test_b():\n    assert p.OTHER == 2\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_unmapped.py").write_text(
        "def test_u():\n    from local_operator.prov import DYN\n    assert DYN == 3\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_chained.py").write_text(
        "def test_ch():\n"
        "    from local_operator.prov import CHAIN_VAL\n"
        "    assert CHAIN_VAL == 4\n",
        encoding="utf-8",
    )

    cache_path = tmp_path / "cache.json"
    targets = [
        "tests/unit/test_leaf_only.py",
        "tests/unit/test_reg_only.py",
        "tests/unit/test_bare_pkg.py",
        "tests/unit/test_unmapped.py",
        "tests/unit/test_chained.py",
    ]
    rc, stats = _run_pytest_record(repo, targets, cache_path, workers="0")
    assert rc == 0 and stats.cached == 5

    # Editing other.py must NOT invalidate test_leaf_only, test_reg_only, or test_chained,
    # MUST invalidate test_bare_pkg and (via fail-closed unmapped DYN) test_unmapped!
    (prov / "other.py").write_text("OTHER = 22\n", encoding="utf-8")
    res_other = tc.filter_targets(repo, cache_path, targets)
    assert set(res_other.hits) == {
        "tests/unit/test_leaf_only.py",
        "tests/unit/test_reg_only.py",
        "tests/unit/test_chained.py",
    }
    assert set(res_other.misses) == {
        "tests/unit/test_bare_pkg.py",
        "tests/unit/test_unmapped.py",
    }
    (prov / "other.py").write_text("OTHER = 2\n", encoding="utf-8")

    # Editing chained/impl.py MUST invalidate test_chained (and bare/unmapped), NOT test_leaf_only.
    (chained / "impl.py").write_text("CHAIN_VAL = 44\n", encoding="utf-8")
    res_chain = tc.filter_targets(repo, cache_path, targets)
    assert "tests/unit/test_chained.py" in res_chain.misses
    assert "tests/unit/test_leaf_only.py" in res_chain.hits
    (chained / "impl.py").write_text("CHAIN_VAL = 4\n", encoding="utf-8")

    # Editing prov/__init__.py MUST still invalidate every consumer including test_leaf_only.
    orig_init = (prov / "__init__.py").read_text(encoding="utf-8")
    (prov / "__init__.py").write_text(orig_init + "\n# touch\n", encoding="utf-8")
    assert set(tc.filter_targets(repo, cache_path, targets).misses) == set(targets)
    (prov / "__init__.py").write_text(orig_init, encoding="utf-8")

    # Legacy fragments without `pep562_roots` fail closed to full expansion.
    legacy_dir = tmp_path / "legacy_frags"
    legacy_dir.mkdir()
    (legacy_dir / "fragment-main-1.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "is_controller": False,
                "collected_counts": {"tests/unit/test_leaf_only.py": 1},
                "files": {
                    "tests/unit/test_leaf_only.py": {
                        "py_files": [
                            "tests/unit/test_leaf_only.py",
                            "local_operator/prov/leaf.py",
                            "local_operator/prov/__init__.py",
                        ],
                        "data_files": [],
                        "dir_deps": [],
                        "tainted": False,
                        "passed_nodes": ["tests/unit/test_leaf_only.py::test_l"],
                        "skipped_nodes": [],
                        "failed_nodes": [],
                        "duration_s": 0.01,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    legacy_cache = tmp_path / "legacy_cache.json"
    tc.merge_fragments(repo, legacy_cache, legacy_dir)
    (prov / "other.py").write_text("OTHER = 99\n", encoding="utf-8")
    assert tc.filter_targets(repo, legacy_cache, ["tests/unit/test_leaf_only.py"]).misses == (
        "tests/unit/test_leaf_only.py",
    )


def test_suspend_recording_isolates_ambient_resets_but_keeps_real_calls_and_taints(
    tmp_path: Path,
) -> None:
    """`suspend_recording()` drops ambient reset reads while preserving real calls and taints."""
    repo = _make_mini_repo(tmp_path)
    (repo / "local_operator" / "stateful.py").write_text(
        "STATE = []\n"
        "def reset():\n"
        "    STATE.clear()\n"
        "def record(v):\n"
        "    STATE.append(v)\n"
        "    return len(STATE)\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "conftest.py").write_text(
        "import sys\n"
        "from contextlib import nullcontext\n"
        "import pytest\n"
        "@pytest.fixture(autouse=True)\n"
        "def _reset_stateful():\n"
        "    mod = sys.modules.get('local_operator.stateful')\n"
        "    tc_mod = sys.modules.get('tests.ci_test_cache')\n"
        "    if mod is not None:\n"
        "        with (tc_mod.suspend_recording() if tc_mod else nullcontext()):\n"
        "            mod.reset()\n"
        "    yield\n"
        "    mod = sys.modules.get('local_operator.stateful')\n"
        "    if mod is not None:\n"
        "        with (tc_mod.suspend_recording() if tc_mod else nullcontext()):\n"
        "            mod.reset()\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_1_warmer.py").write_text(
        "from local_operator import stateful\n"
        "def test_w():\n"
        "    assert stateful.record('a') == 1\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_2_clean.py").write_text(
        "def test_clean():\n    assert 2 + 2 == 4\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_3_uses_reset.py").write_text(
        "import sys\n"
        "def test_calls_reset_itself():\n"
        "    # Calls reset() directly after setup already called it while suspended.\n"
        "    sys.modules['local_operator.stateful'].reset()\n"
        "    assert True\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_4_write_while_suspended.py").write_text(
        "from pathlib import Path\n"
        "import sys\n"
        "def test_dirty():\n"
        "    tc_mod = sys.modules.get('tests.ci_test_cache')\n"
        "    p = Path(__file__).resolve().parents[2] / 'dirty.tmp'\n"
        "    with tc_mod.suspend_recording():\n"
        "        p.write_text('x', encoding='utf-8')\n"
        "    p.unlink()\n",
        encoding="utf-8",
    )

    cache_path = tmp_path / "cache.json"
    targets = [
        "tests/unit/test_1_warmer.py",
        "tests/unit/test_2_clean.py",
        "tests/unit/test_3_uses_reset.py",
        "tests/unit/test_4_write_while_suspended.py",
    ]
    rc, stats = _run_pytest_record(repo, targets, cache_path, workers="0")
    assert rc == 0
    assert stats.cached == 3
    assert stats.skipped_tainted == 1

    # Editing stateful.py MUST invalidate warmer AND test_3_uses_reset (PY_START stayed armed),
    # while leaving test_2_clean cached!
    (repo / "local_operator" / "stateful.py").write_text(
        "STATE = []\n"
        "def reset():\n"
        "    STATE.clear()\n"
        "def record(v):\n"
        "    STATE.append(v)\n"
        "    return len(STATE) + 0\n",
        encoding="utf-8",
    )
    res = tc.filter_targets(repo, cache_path, targets[:3])
    assert set(res.misses) == {
        "tests/unit/test_1_warmer.py",
        "tests/unit/test_3_uses_reset.py",
    }
    assert res.hits == ("tests/unit/test_2_clean.py",)


def test_negative_from_import_and_find_spec_and_namespace_and_syspath_fail_closed(
    tmp_path: Path,
) -> None:
    """Regression coverage for BLOCKERs #1, #2, #3 (PoCs 1, 1b, 2, 2b, 4a, 4b, 5, 13b, 13c, 14b)."""
    repo = _make_mini_repo(tmp_path)
    sub = repo / "local_operator" / "subpkg"
    sub.mkdir(parents=True)
    (sub / "__init__.py").write_text("", encoding="utf-8")
    (sub / "leaf.py").write_text("VAL = 1\n", encoding="utf-8")

    # PEP 420 namespace package under scripts/ns_pkg (no __init__.py).
    ns_dir = repo / "scripts" / "ns_pkg"
    ns_dir.mkdir(parents=True)
    (ns_dir / "helper.py").write_text("H = 7\n", encoding="utf-8")

    # Wildcard and non-sequence fromlist exposing namespace packages.
    p_star = repo / "local_operator" / "pstar"
    (p_star / "ns").mkdir(parents=True)
    (p_star / "__init__.py").write_text("__all__ = ['ns']\n", encoding="utf-8")
    p_set = repo / "local_operator" / "pset"
    (p_set / "ns").mkdir(parents=True)
    (p_set / "__init__.py").write_text("", encoding="utf-8")

    # Earlier/later repo sys.path directories.
    sp1 = repo / "local_operator" / "sp1"
    sp2 = repo / "local_operator" / "sp2"
    sp1.mkdir(parents=True)
    sp2.mkdir(parents=True)
    (sp2 / "smod.py").write_text("S = 1\n", encoding="utf-8")

    (repo / "tests" / "unit" / "test_neg_from_cold.py").write_text(
        "def test_nfc():\n"
        "    try:\n"
        "        from local_operator.subpkg import opt\n"
        "        ok = opt is not None\n"
        "    except ImportError:\n"
        "        ok = False\n"
        "    assert not ok\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_warm_and_neg_from.py").write_text(
        "from local_operator.subpkg.leaf import VAL\n"
        "def test_wnf():\n"
        "    assert VAL == 1\n"
        "    try:\n"
        "        from local_operator.subpkg import opt\n"
        "        ok = opt is not None\n"
        "    except ImportError:\n"
        "        ok = False\n"
        "    assert not ok\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_find_spec_neg.py").write_text(
        "import importlib.util\n"
        "from local_operator.subpkg.leaf import VAL\n"
        "def test_fsn():\n"
        "    assert VAL == 1\n"
        "    assert importlib.util.find_spec('local_operator.subpkg.opt') is None\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_find_spec_pos.py").write_text(
        "import importlib.util\n"
        "def test_fsp():\n"
        "    assert importlib.util.find_spec('local_operator.subpkg.leaf') is not None\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_ns_anc.py").write_text(
        "from scripts.ns_pkg.helper import H\n" "def test_ns():\n    assert H == 7\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_star_ns.py").write_text(
        "def test_sn():\n"
        "    ns = {}\n"
        "    exec('from local_operator.pstar import *', ns)\n"
        "    assert getattr(ns['ns'], '__file__', None) is None\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_set_fromlist.py").write_text(
        "def test_sf():\n"
        "    m = __import__('local_operator.pset', fromlist={'ns'})\n"
        "    assert getattr(m.ns, '__file__', None) is None\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_syspath_shadow.py").write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "def test_sp(monkeypatch):\n"
        "    root = Path(__file__).resolve().parents[2] / 'local_operator'\n"
        "    monkeypatch.syspath_prepend(str(root / 'sp2'))\n"
        "    monkeypatch.syspath_prepend(str(root / 'sp1'))\n"
        "    import smod\n"
        "    assert smod.S == 1\n"
        "    try:\n"
        "        import absent_top\n"
        "        found = absent_top is not None\n"
        "    except ImportError:\n"
        "        found = False\n"
        "    assert not found\n",
        encoding="utf-8",
    )

    targets = [
        "tests/unit/test_neg_from_cold.py",
        "tests/unit/test_warm_and_neg_from.py",
        "tests/unit/test_find_spec_neg.py",
        "tests/unit/test_find_spec_pos.py",
        "tests/unit/test_ns_anc.py",
        "tests/unit/test_star_ns.py",
        "tests/unit/test_set_fromlist.py",
        "tests/unit/test_syspath_shadow.py",
    ]
    cache_path = tmp_path / "cache.json"
    rc, stats = _run_pytest_record(repo, targets, cache_path, workers="0")
    assert rc == 0 and stats.cached == len(targets)

    # PoCs 1, 2, 2b: creating subpkg/opt.py invalidates cold/warm `from ... import` & neg find_spec.
    opt = sub / "opt.py"
    opt.write_text("X = 1\n", encoding="utf-8")
    res_opt = tc.filter_targets(repo, cache_path, targets[:4])
    assert {
        "tests/unit/test_neg_from_cold.py",
        "tests/unit/test_warm_and_neg_from.py",
        "tests/unit/test_find_spec_neg.py",
    } <= set(res_opt.misses)
    opt.unlink()

    # PoC 1b: deleting leaf.py invalidates positive `find_spec`.
    (sub / "leaf.py").unlink()
    assert tc.filter_targets(repo, cache_path, ["tests/unit/test_find_spec_pos.py"]).misses == (
        "tests/unit/test_find_spec_pos.py",
    )
    (sub / "leaf.py").write_text("VAL = 1\n", encoding="utf-8")

    # PoCs 4a & 4b: creating scripts/ns_pkg/__init__.py or ns_pkg.py invalidates test_ns_anc.
    ns_init = ns_dir / "__init__.py"
    ns_init.write_text("raise RuntimeError('boom')\n", encoding="utf-8")
    assert tc.filter_targets(repo, cache_path, ["tests/unit/test_ns_anc.py"]).misses == (
        "tests/unit/test_ns_anc.py",
    )
    ns_init.unlink()
    ns_py = repo / "scripts" / "ns_pkg.py"
    ns_py.write_text("X = 0\n", encoding="utf-8")
    assert tc.filter_targets(repo, cache_path, ["tests/unit/test_ns_anc.py"]).misses == (
        "tests/unit/test_ns_anc.py",
    )
    ns_py.unlink()

    # PoCs 13b & 13c: adding ns.py shadows namespace dir for wildcard & set fromlist.
    (p_star / "ns.py").write_text("Z = 1\n", encoding="utf-8")
    (p_set / "ns.py").write_text("Z = 1\n", encoding="utf-8")
    assert set(
        tc.filter_targets(
            repo, cache_path, ["tests/unit/test_star_ns.py", "tests/unit/test_set_fromlist.py"]
        ).misses
    ) == {"tests/unit/test_star_ns.py", "tests/unit/test_set_fromlist.py"}
    (p_star / "ns.py").unlink()
    (p_set / "ns.py").unlink()

    # PoCs 5 & 14b: shadowing earlier sys.path entry or creating absent_top invalidates.
    (sp1 / "smod.py").write_text("S = 99\n", encoding="utf-8")
    assert tc.filter_targets(repo, cache_path, ["tests/unit/test_syspath_shadow.py"]).misses == (
        "tests/unit/test_syspath_shadow.py",
    )
    (sp1 / "smod.py").unlink()
    (sp2 / "absent_top.py").write_text("A = 1\n", encoding="utf-8")
    assert tc.filter_targets(repo, cache_path, ["tests/unit/test_syspath_shadow.py"]).misses == (
        "tests/unit/test_syspath_shadow.py",
    )


def test_cyclic_import_preserves_cold_reads_before_and_after_cycle(tmp_path: Path) -> None:
    """Regression coverage for MAJOR #4 (PoCs 3 & 15)."""
    repo = _make_mini_repo(tmp_path)
    fx = repo / "fixtures"
    fx.mkdir(parents=True)
    (fx / "before.txt").write_text("v1", encoding="utf-8")
    (fx / "after.txt").write_text("v1", encoding="utf-8")

    cyc = repo / "local_operator" / "cyc"
    cyc.mkdir(parents=True)
    (cyc / "__init__.py").write_text("", encoding="utf-8")
    (cyc / "a.py").write_text(
        "from pathlib import Path\n"
        "BEFORE = (Path(__file__).resolve().parents[2] / 'fixtures' / 'before.txt').read_text()\n"
        "from local_operator.cyc import b\n"
        "AFTER = (Path(__file__).resolve().parents[2] / 'fixtures' / 'after.txt').read_text()\n",
        encoding="utf-8",
    )
    (cyc / "b.py").write_text(
        "from local_operator.cyc import a\n"
        "B_BEFORE = a.BEFORE\n"
        "def get_after():\n"
        "    return a.AFTER\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_0_warm.py").write_text(
        "import local_operator.cyc\ndef test_w():\n    assert local_operator.cyc is not None\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_1_a.py").write_text(
        "def test_a():\n"
        "    from local_operator.cyc import a\n"
        "    assert a.BEFORE == 'v1' and a.AFTER == 'v1'\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_2_b.py").write_text(
        "def test_b():\n"
        "    from local_operator.cyc import b\n"
        "    assert b.B_BEFORE == 'v1' and b.get_after() == 'v1'\n",
        encoding="utf-8",
    )

    targets = [
        "tests/unit/test_0_warm.py",
        "tests/unit/test_1_a.py",
        "tests/unit/test_2_b.py",
    ]
    cache_path = tmp_path / "cache.json"
    rc, stats = _run_pytest_record(repo, targets, cache_path, workers="0")
    assert rc == 0 and stats.cached == 3

    (fx / "before.txt").write_text("v2", encoding="utf-8")
    assert "tests/unit/test_2_b.py" in tc.filter_targets(repo, cache_path, targets).misses
    (fx / "before.txt").write_text("v1", encoding="utf-8")

    (fx / "after.txt").write_text("v2", encoding="utf-8")
    assert "tests/unit/test_2_b.py" in tc.filter_targets(repo, cache_path, targets).misses


def test_pep562_ast_edge_cases_monkeypatch_resolve_and_corrupt_meta(tmp_path: Path) -> None:
    """Regression coverage for MAJOR #5 & MINOR #2 (PoCs 6, 7, 8, 11b, 12, 17)."""
    repo = _make_mini_repo(tmp_path)

    # PoC 6: missing leaf module in TYPE_CHECKING / _EXPORTS must NOT match ancestor __init__.py.
    p6 = repo / "local_operator" / "p6"
    p6.mkdir(parents=True)
    (p6 / "real.py").write_text("X = 1\n", encoding="utf-8")
    (p6 / "__init__.py").write_text(
        "import importlib\n"
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    from local_operator.p6.missing_stub import X\n"
        "def __getattr__(name):\n"
        "    if name == 'X':\n"
        "        return importlib.import_module('.real', __name__).X\n"
        "    raise AttributeError(name)\n",
        encoding="utf-8",
    )

    # PoC 7: mutated _EXPORTS dict must abort static symbol mapping.
    p7 = repo / "local_operator" / "p7"
    p7.mkdir(parents=True)
    (p7 / "old.py").write_text("Y = 1\n", encoding="utf-8")
    (p7 / "new.py").write_text("Y = 2\n", encoding="utf-8")
    (p7 / "__init__.py").write_text(
        "import importlib\n"
        "_EXPORTS = {'Y': ('.old', 'Y')}\n"
        "_EXPORTS.update({'Y': ('.new', 'Y')})\n"
        "def __getattr__(name):\n"
        "    m, a = _EXPORTS[name]\n"
        "    return getattr(importlib.import_module(m, __name__), a)\n",
        encoding="utf-8",
    )

    # PoCs 8 & 17: fallthrough branch + wrong comparison variable in __getattr__.
    p8 = repo / "local_operator" / "p8"
    p8.mkdir(parents=True)
    (p8 / "decoy.py").write_text("Z = 0\n", encoding="utf-8")
    (p8 / "actual.py").write_text("Z = 5\n", encoding="utf-8")
    (p8 / "__init__.py").write_text(
        "import importlib\n"
        "MODE = 'Z'\n"
        "def __getattr__(name):\n"
        "    if MODE == 'Z':\n"
        "        from .decoy import Z as _unused\n"
        "    if name == 'Z':\n"
        "        from .decoy import Z as _d\n"
        "    return importlib.import_module('.actual', __name__).Z\n",
        encoding="utf-8",
    )

    # PoC 11b: submodule name shadowed by PEP 562 export.
    p11 = repo / "local_operator" / "p11"
    p11.mkdir(parents=True)
    (p11 / "foo.py").write_text("F = 0\n", encoding="utf-8")
    (p11 / "real_foo.py").write_text("F = 11\n", encoding="utf-8")
    (p11 / "__init__.py").write_text(
        "import importlib\n"
        "_EXPORTS = {'foo': ('.real_foo', 'F')}\n"
        "def __getattr__(name):\n"
        "    if name in _EXPORTS:\n"
        "        m, a = _EXPORTS[name]\n"
        "        val = getattr(importlib.import_module(m, __name__), a)\n"
        "        globals()[name] = val\n"
        "        return val\n"
        "    raise AttributeError(name)\n",
        encoding="utf-8",
    )

    # PoC 12: warm dotted monkeypatch.setattr on PEP 562 attr.
    p12 = repo / "local_operator" / "p12"
    p12.mkdir(parents=True)
    (p12 / "leaf.py").write_text("L = 1\n", encoding="utf-8")
    (p12 / "consts.py").write_text("LAZY_CONST = 12\n", encoding="utf-8")
    (p12 / "__init__.py").write_text(
        "import importlib\n"
        "_EXPORTS = {'LAZY_CONST': ('.consts', 'LAZY_CONST')}\n"
        "def __getattr__(name):\n"
        "    if name in _EXPORTS:\n"
        "        m, a = _EXPORTS[name]\n"
        "        val = getattr(importlib.import_module(m, __name__), a)\n"
        "        globals()[name] = val\n"
        "        return val\n"
        "    raise AttributeError(name)\n",
        encoding="utf-8",
    )

    res = tc._TopLevelImportResolver(repo)
    assert "local_operator/p6/real.py" in res.expand_closure(
        ["local_operator/p6/__init__.py"],
        pep562_roots=[],
        pep562_attrs=[("local_operator/p6/__init__.py", "X")],
    )
    assert "local_operator/p7/new.py" in res.expand_closure(
        ["local_operator/p7/__init__.py"],
        pep562_roots=[],
        pep562_attrs=[("local_operator/p7/__init__.py", "Y")],
    )
    assert "local_operator/p8/actual.py" in res.expand_closure(
        ["local_operator/p8/__init__.py"],
        pep562_roots=[],
        pep562_attrs=[("local_operator/p8/__init__.py", "Z")],
    )
    (repo / "tests" / "unit" / "test_p11.py").write_text(
        "from local_operator.p11 import foo\ndef test_11():\n    assert foo == 11\n",
        encoding="utf-8",
    )
    res2 = tc._TopLevelImportResolver(repo)
    assert "local_operator/p11/real_foo.py" in res2.expand_closure(
        ["tests/unit/test_p11.py"], pep562_roots=[], pep562_attrs=[]
    )

    # Live PoC 12 via monkeypatch.setattr dotted resolution.
    (repo / "tests" / "unit" / "test_p12_warm.py").write_text(
        "from local_operator.p12 import LAZY_CONST\n"
        "def test_w():\n    assert LAZY_CONST == 12\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_p12_mp.py").write_text(
        "from local_operator.p12.leaf import L\n"
        "def test_mp(monkeypatch):\n"
        "    assert L == 1\n"
        "    monkeypatch.setattr('local_operator.p12.LAZY_CONST', 99)\n",
        encoding="utf-8",
    )
    cache_path = tmp_path / "cache.json"
    rc, stats = _run_pytest_record(
        repo,
        ["tests/unit/test_p12_warm.py", "tests/unit/test_p12_mp.py"],
        cache_path,
        workers="0",
    )
    assert rc == 0 and stats.cached == 2
    (p12 / "consts.py").write_text("LAZY_CONST = 120\n", encoding="utf-8")
    assert tc.filter_targets(repo, cache_path, ["tests/unit/test_p12_mp.py"]).misses == (
        "tests/unit/test_p12_mp.py",
    )

    # MINOR #2: malformed pep562_attrs token fails closed to full expansion.
    bad_dir = tmp_path / "bad_frags"
    bad_dir.mkdir()
    (bad_dir / "fragment-main-1.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "is_controller": False,
                "collected_counts": {"tests/unit/test_p12_mp.py": 1},
                "files": {
                    "tests/unit/test_p12_mp.py": {
                        "py_files": [
                            "tests/unit/test_p12_mp.py",
                            "local_operator/p12/leaf.py",
                            "local_operator/p12/__init__.py",
                        ],
                        "pep562_roots": [],
                        "pep562_attrs": ["malformed_no_sep"],
                        "data_files": [],
                        "dir_deps": [],
                        "tainted": False,
                        "passed_nodes": ["tests/unit/test_p12_mp.py::test_mp"],
                        "skipped_nodes": [],
                        "failed_nodes": [],
                        "duration_s": 0.01,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    bad_cache = tmp_path / "bad_cache.json"
    tc.merge_fragments(repo, bad_cache, bad_dir)
    (p12 / "consts.py").write_text("LAZY_CONST = 999\n", encoding="utf-8")
    assert tc.filter_targets(repo, bad_cache, ["tests/unit/test_p12_mp.py"]).misses == (
        "tests/unit/test_p12_mp.py",
    )


def test_suspend_recording_owner_guard_cold_import_thread_local_and_uninstall(
    tmp_path: Path,
) -> None:
    """Regression coverage for MAJOR #6 & MINOR #1 (PoCs 9, 10, 16)."""
    repo = _make_mini_repo(tmp_path)
    fx = repo / "fixtures"
    fx.mkdir(parents=True)
    (fx / "guard_data.txt").write_text("g1", encoding="utf-8")
    (fx / "bg.txt").write_text("b1", encoding="utf-8")

    (repo / "local_operator" / "gated.py").write_text("X = 1\n", encoding="utf-8")
    (repo / "local_operator" / "guard_helper.py").write_text(
        "from pathlib import Path\n"
        "CFG = (Path(__file__).resolve().parents[1] / 'fixtures' / 'guard_data.txt').read_text()\n"
        "def check():\n"
        "    assert CFG == 'g1'\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "conftest.py").write_text(
        "import sys\n"
        "from contextlib import nullcontext\n"
        "import pytest\n"
        "@pytest.fixture(autouse=True)\n"
        "def _guard():\n"
        "    yield\n"
        "    if 'local_operator.gated' not in sys.modules:\n"
        "        return\n"
        "    tc_mod = sys.modules.get('tests.ci_test_cache')\n"
        "    ctx = tc_mod.suspend_recording('local_operator.gated') if tc_mod else nullcontext()\n"
        "    with ctx:\n"
        "        from local_operator import guard_helper\n"
        "        guard_helper.check()\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_1_owner.py").write_text(
        "def test_owner():\n" "    from local_operator import gated\n" "    assert gated.X == 1\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_2_ambient.py").write_text(
        "def test_ambient():\n    assert True\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_3_cold_while_suspended.py").write_text(
        "import sys\n"
        "def test_cold_susp():\n"
        "    tc_mod = sys.modules['tests.ci_test_cache']\n"
        "    with tc_mod.suspend_recording():\n"
        "        import local_operator.cold_mod\n"
        "    assert local_operator.cold_mod is not None\n",
        encoding="utf-8",
    )
    (repo / "local_operator" / "cold_mod.py").write_text(
        "from pathlib import Path\n"
        "VAL = (Path(__file__).resolve().parents[1] / 'fixtures' / 'guard_data.txt').read_text()\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_4_uses_warm_cold_mod.py").write_text(
        "def test_warm_cm():\n"
        "    from local_operator import cold_mod\n"
        "    assert cold_mod.VAL == 'g1'\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_5_bg_thread.py").write_text(
        "import sys, threading\n"
        "from pathlib import Path\n"
        "def test_bg():\n"
        "    tc_mod = sys.modules['tests.ci_test_cache']\n"
        "    ready = threading.Event()\n"
        "    done = threading.Event()\n"
        "    p = Path(__file__).resolve().parents[2] / 'fixtures' / 'bg.txt'\n"
        "    def worker():\n"
        "        ready.wait(timeout=5)\n"
        "        assert p.read_text(encoding='utf-8') == 'b1'\n"
        "        done.set()\n"
        "    t = threading.Thread(target=worker)\n"
        "    t.start()\n"
        "    with tc_mod.suspend_recording():\n"
        "        ready.set()\n"
        "        assert done.wait(timeout=5)\n"
        "    t.join(timeout=5)\n",
        encoding="utf-8",
    )

    targets = [
        "tests/unit/test_1_owner.py",
        "tests/unit/test_2_ambient.py",
        "tests/unit/test_3_cold_while_suspended.py",
        "tests/unit/test_4_uses_warm_cold_mod.py",
        "tests/unit/test_5_bg_thread.py",
    ]
    cache_path = tmp_path / "cache.json"
    rc, stats = _run_pytest_record(repo, targets, cache_path, workers="0")
    assert rc == 0 and stats.cached == 5

    # PoC 9: editing guard_helper.py invalidates test_1_owner, NOT test_2_ambient.
    orig_gh = (repo / "local_operator" / "guard_helper.py").read_text(encoding="utf-8")
    (repo / "local_operator" / "guard_helper.py").write_text(
        orig_gh + "\n# tighter assertion\n", encoding="utf-8"
    )
    res_gh = tc.filter_targets(repo, cache_path, targets[:2])
    assert res_gh.misses == ("tests/unit/test_1_owner.py",)
    assert res_gh.hits == ("tests/unit/test_2_ambient.py",)
    (repo / "local_operator" / "guard_helper.py").write_text(orig_gh, encoding="utf-8")

    # PoC 10: cold import while suspended still populates _module_import_data for test_4.
    (fx / "guard_data.txt").write_text("g2", encoding="utf-8")
    res_gd = tc.filter_targets(repo, cache_path, targets[:4])
    assert "tests/unit/test_4_uses_warm_cold_mod.py" in res_gd.misses
    assert "tests/unit/test_1_owner.py" in res_gd.misses
    assert "tests/unit/test_2_ambient.py" in res_gd.hits
    (fx / "guard_data.txt").write_text("g1", encoding="utf-8")

    # PoC 16: background thread read during main-thread suspend is still recorded.
    (fx / "bg.txt").write_text("b2", encoding="utf-8")
    assert tc.filter_targets(repo, cache_path, ["tests/unit/test_5_bg_thread.py"]).misses == (
        "tests/unit/test_5_bg_thread.py",
    )

    # MINOR #1: uninstall() during an active suspend_recording() clamps depth at 0.
    import tests.ci_test_cache as ctc

    rec = ctc._DependencyRecorder(tmp_path, tmp_path / "rec", "gw0")
    prev = ctc._ACTIVE_RECORDER
    ctc._ACTIVE_RECORDER = rec
    try:
        with ctc.suspend_recording():
            rec._installed = True
            rec.uninstall()
        assert getattr(rec._tls, "suspend_depth", 0) == 0
    finally:
        ctc._ACTIVE_RECORDER = prev


def test_wave2_delta_acyclic_depth3_transitive_suspend_findspec_ns_and_pep562(
    tmp_path: Path,
) -> None:
    """Regression coverage for Wave 2 MAJORs #1-#5 (a->b->c, N1a/b/c, N2, N4, N5, N6, N7, N9)."""
    repo = _make_mini_repo(tmp_path)
    fx = repo / "fixtures"
    fx.mkdir(parents=True)
    (fx / "a_only.txt").write_text("v1", encoding="utf-8")
    (fx / "guard_cfg.txt").write_text("g1", encoding="utf-8")

    # MAJOR #1: depth-3 acyclic chain `a -> b -> c` must NOT splash `a_only.txt` onto `b` or `c`.
    chain = repo / "local_operator" / "chain"
    chain.mkdir(parents=True)
    (chain / "__init__.py").write_text("", encoding="utf-8")
    (chain / "c.py").write_text("C = 3\n", encoding="utf-8")
    (chain / "b.py").write_text(
        "from local_operator.chain.c import C\nB = C + 1\n", encoding="utf-8"
    )
    (chain / "a.py").write_text(
        "from pathlib import Path\n"
        "from local_operator.chain.b import B\n"
        "A = f'{B}:' + "
        "(Path(__file__).resolve().parents[2] / 'fixtures' / 'a_only.txt').read_text()\n",
        encoding="utf-8",
    )

    # MAJOR #2 (N4): warm transitive importer of gated module still gets teardown guard dep.
    (repo / "local_operator" / "gated_t.py").write_text("G = 1\n", encoding="utf-8")
    (repo / "local_operator" / "helper_t.py").write_text(
        "import local_operator.gated_t\nHELPER_CONST = 42\n", encoding="utf-8"
    )
    (repo / "local_operator" / "guard_t.py").write_text(
        "from pathlib import Path\n"
        "VAL = (Path(__file__).resolve().parents[1] / 'fixtures' / 'guard_cfg.txt').read_text()\n"
        "def verify():\n    assert VAL == 'g1'\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "conftest.py").write_text(
        "import sys\n"
        "from contextlib import nullcontext\n"
        "import pytest\n"
        "@pytest.fixture(autouse=True)\n"
        "def _guard_t():\n"
        "    yield\n"
        "    if 'local_operator.gated_t' not in sys.modules:\n"
        "        return\n"
        "    tc_mod = sys.modules.get('tests.ci_test_cache')\n"
        "    ctx = (\n"
        "        tc_mod.suspend_recording('local_operator.gated_t') if tc_mod else nullcontext()\n"
        "    )\n"
        "    with ctx:\n"
        "        from local_operator import guard_t\n"
        "        guard_t.verify()\n",
        encoding="utf-8",
    )

    # MAJOR #3 (N2 & N9): module-level positive find_spec + cold find_spec while suspended.
    fsp = repo / "local_operator" / "fsp"
    fsp.mkdir(parents=True)
    (fsp / "__init__.py").write_text("", encoding="utf-8")
    (fsp / "opt.py").write_text("O = 1\n", encoding="utf-8")
    (fsp / "probe_pos.py").write_text(
        "import importlib.util\n"
        "HAS_OPT = importlib.util.find_spec('local_operator.fsp.opt') is not None\n",
        encoding="utf-8",
    )
    (fsp / "probe_neg_susp.py").write_text(
        "import importlib.util\n"
        "HAS_MISS = importlib.util.find_spec('local_operator.fsp.absent') is not None\n",
        encoding="utf-8",
    )

    # MAJOR #4 (N1a, N1b, N1c): warm PEP 420 namespace package imports.
    nsp = repo / "local_operator" / "nsp"
    (nsp / "ns").mkdir(parents=True)
    (nsp / "__init__.py").write_text("", encoding="utf-8")

    (repo / "tests" / "unit" / "test_0_warm_pkgs.py").write_text(
        "import local_operator.chain, local_operator.nsp\n"
        "def test_w():\n    assert local_operator.chain and local_operator.nsp\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_1_chain_a.py").write_text(
        "def test_a():\n    from local_operator.chain import a\n    assert a.A == '4:v1'\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_2_chain_b.py").write_text(
        "def test_b():\n    from local_operator.chain import b\n    assert b.B == 4\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_3_chain_c.py").write_text(
        "def test_c():\n    from local_operator.chain import c\n    assert c.C == 3\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_4_warm_helper.py").write_text(
        "from local_operator import helper_t\n"
        "def test_h1():\n    assert helper_t.HELPER_CONST == 42\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_5_trans_helper.py").write_text(
        "def test_h2():\n    from local_operator import helper_t\n"
        "    assert helper_t.HELPER_CONST == 42\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_6_pos_fs_cold.py").write_text(
        "def test_p1():\n    from local_operator.fsp import probe_pos\n"
        "    assert probe_pos.HAS_OPT\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_7_pos_fs_warm.py").write_text(
        "def test_p2():\n    from local_operator.fsp import probe_pos\n"
        "    assert probe_pos.HAS_OPT\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_8_susp_fs_cold.py").write_text(
        "import sys\n"
        "def test_s1():\n"
        "    with sys.modules['tests.ci_test_cache'].suspend_recording():\n"
        "        import local_operator.fsp.probe_neg_susp\n"
        "    assert True\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_9_susp_fs_warm.py").write_text(
        "def test_s2():\n"
        "    from local_operator.fsp import probe_neg_susp\n"
        "    assert not probe_neg_susp.HAS_MISS\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_a_ns_cold.py").write_text(
        "def test_n1():\n    from local_operator.nsp import ns\n"
        "    assert getattr(ns, '__file__', None) is None\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_b_ns_warm_from.py").write_text(
        "def test_n2():\n    from local_operator.nsp import ns\n"
        "    assert getattr(ns, '__file__', None) is None\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_c_ns_warm_impmod.py").write_text(
        "import importlib\n"
        "def test_n3():\n"
        "    m = importlib.import_module('local_operator.nsp.ns')\n"
        "    assert getattr(m, '__file__', None) is None\n",
        encoding="utf-8",
    )

    targets = [
        "tests/unit/test_0_warm_pkgs.py",
        "tests/unit/test_1_chain_a.py",
        "tests/unit/test_2_chain_b.py",
        "tests/unit/test_3_chain_c.py",
        "tests/unit/test_4_warm_helper.py",
        "tests/unit/test_5_trans_helper.py",
        "tests/unit/test_6_pos_fs_cold.py",
        "tests/unit/test_7_pos_fs_warm.py",
        "tests/unit/test_8_susp_fs_cold.py",
        "tests/unit/test_9_susp_fs_warm.py",
        "tests/unit/test_a_ns_cold.py",
        "tests/unit/test_b_ns_warm_from.py",
        "tests/unit/test_c_ns_warm_impmod.py",
    ]
    cache_path = tmp_path / "cache.json"
    rc, stats = _run_pytest_record(repo, targets, cache_path, workers="0")
    assert rc == 0 and stats.cached == len(targets)

    # MAJOR #1: editing a_only.txt invalidates test_1_chain_a ONLY (not b or c!).
    (fx / "a_only.txt").write_text("v2", encoding="utf-8")
    r_chain = tc.filter_targets(repo, cache_path, targets[1:4])
    assert r_chain.misses == ("tests/unit/test_1_chain_a.py",)
    assert set(r_chain.hits) == {"tests/unit/test_2_chain_b.py", "tests/unit/test_3_chain_c.py"}
    (fx / "a_only.txt").write_text("v1", encoding="utf-8")

    # MAJOR #2 (N4): editing guard_t.py invalidates warm transitive helper importer, NOT chain_c.
    orig_gt = (repo / "local_operator" / "guard_t.py").read_text(encoding="utf-8")
    (repo / "local_operator" / "guard_t.py").write_text(orig_gt + "\n# edit\n", encoding="utf-8")
    r_gt = tc.filter_targets(
        repo,
        cache_path,
        [
            "tests/unit/test_3_chain_c.py",
            "tests/unit/test_4_warm_helper.py",
            "tests/unit/test_5_trans_helper.py",
        ],
    )
    assert r_gt.hits == ("tests/unit/test_3_chain_c.py",)
    assert set(r_gt.misses) == {
        "tests/unit/test_4_warm_helper.py",
        "tests/unit/test_5_trans_helper.py",
    }
    (repo / "local_operator" / "guard_t.py").write_text(orig_gt, encoding="utf-8")

    # MAJOR #3 (N2 & N9): deleting opt.py hits warm importer; adding absent.py hits warm importer.
    (fsp / "opt.py").unlink()
    assert tc.filter_targets(repo, cache_path, ["tests/unit/test_7_pos_fs_warm.py"]).misses == (
        "tests/unit/test_7_pos_fs_warm.py",
    )
    (fsp / "opt.py").write_text("O = 1\n", encoding="utf-8")
    (fsp / "absent.py").write_text("A = 1\n", encoding="utf-8")
    assert tc.filter_targets(repo, cache_path, ["tests/unit/test_9_susp_fs_warm.py"]).misses == (
        "tests/unit/test_9_susp_fs_warm.py",
    )
    (fsp / "absent.py").unlink()

    # MAJOR #4 (N1a, N1b, N1c): creating nsp/ns.py or nsp/ns/__init__.py invalidates warm ns tests.
    (nsp / "ns.py").write_text("X = 1\n", encoding="utf-8")
    assert set(
        tc.filter_targets(
            repo,
            cache_path,
            ["tests/unit/test_b_ns_warm_from.py", "tests/unit/test_c_ns_warm_impmod.py"],
        ).misses
    ) == {"tests/unit/test_b_ns_warm_from.py", "tests/unit/test_c_ns_warm_impmod.py"}
    (nsp / "ns.py").unlink()
    (nsp / "ns" / "__init__.py").write_text("X = 1\n", encoding="utf-8")
    assert set(
        tc.filter_targets(
            repo,
            cache_path,
            ["tests/unit/test_b_ns_warm_from.py", "tests/unit/test_c_ns_warm_impmod.py"],
        ).misses
    ) == {"tests/unit/test_b_ns_warm_from.py", "tests/unit/test_c_ns_warm_impmod.py"}
    (nsp / "ns" / "__init__.py").unlink()

    # MAJOR #5 (N5, N6, N7): dynamic shadow branch, prologue import, and dynamic dict key.
    n5 = repo / "local_operator" / "n5"
    n5.mkdir(parents=True)
    (n5 / "reg.py").write_text("R = 1\n", encoding="utf-8")
    (n5 / "sub.py").write_text("S = 0\n", encoding="utf-8")
    (n5 / "alt.py").write_text("S = 5\n", encoding="utf-8")
    (n5 / "__init__.py").write_text(
        "import importlib\n"
        "_EXPORTS = {'R': ('.reg', 'R')}\n"
        "def __getattr__(name):\n"
        "    if name == 'sub':\n"
        "        return importlib.import_module('.alt', __name__).S\n"
        "    if name in _EXPORTS:\n"
        "        m, a = _EXPORTS[name]\n"
        "        return getattr(importlib.import_module(m, __name__), a)\n"
        "    raise AttributeError(name)\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "test_n5.py").write_text(
        "from local_operator.n5 import sub\ndef test_5():\n    assert sub == 5\n",
        encoding="utf-8",
    )
    n6 = repo / "local_operator" / "n6"
    n6.mkdir(parents=True)
    (n6 / "shared.py").write_text("TAG = 'a'\n", encoding="utf-8")
    (n6 / "foo.py").write_text("FOO = 1\n", encoding="utf-8")
    (n6 / "__init__.py").write_text(
        "def __getattr__(name):\n"
        "    from .shared import TAG\n"
        "    if name == 'FOO':\n"
        "        from .foo import FOO\n"
        "        return f'{TAG}:{FOO}'\n"
        "    raise AttributeError(name)\n",
        encoding="utf-8",
    )
    n7 = repo / "local_operator" / "n7"
    n7.mkdir(parents=True)
    (n7 / "a.py").write_text("X = 1\n", encoding="utf-8")
    (n7 / "b.py").write_text("X = 2\n", encoding="utf-8")
    (n7 / "__init__.py").write_text(
        "import importlib\n"
        "K = 'X'\n"
        "_EXPORTS = {'X': ('.a', 'X'), K: ('.b', 'X')}\n"
        "def __getattr__(name):\n"
        "    m, a = _EXPORTS[name]\n"
        "    return getattr(importlib.import_module(m, __name__), a)\n",
        encoding="utf-8",
    )
    res = tc._TopLevelImportResolver(repo)
    assert "local_operator/n5/alt.py" in res.expand_closure(
        ["tests/unit/test_n5.py"], pep562_roots=[], pep562_attrs=[]
    )
    assert "local_operator/n6/shared.py" in res.expand_closure(
        ["local_operator/n6/__init__.py"],
        pep562_roots=[],
        pep562_attrs=[("local_operator/n6/__init__.py", "FOO")],
    )
    assert "local_operator/n7/b.py" in res.expand_closure(
        ["local_operator/n7/__init__.py"],
        pep562_roots=[],
        pep562_attrs=[("local_operator/n7/__init__.py", "X")],
    )


def test_ci_test_cache_hooks_ignore_patched_os_path_and_stat(tmp_path: Path) -> None:
    """Patched `os.path.*` / `os.stat` must neither leak calls nor corrupt `ci_test_cache`."""
    from contextlib import ExitStack
    from types import ModuleType
    from unittest.mock import patch

    from tests import ci_test_cache

    repo = _make_mini_repo(tmp_path)
    (repo / "local_operator" / "helpers.py").write_text(
        "import os\n"
        "\n"
        "def check_dir(path: str) -> bool:\n"
        "    return os.path.isdir(os.path.expanduser(path))\n",
        encoding="utf-8",
    )
    ns_sub = repo / "local_operator" / "ns_pkg" / "sub"
    ns_sub.mkdir(parents=True)

    # 1. Direct recorder check: runtime path/import/audit helpers must make ZERO
    # calls to patched `os.path.*` / `os.stat` / `os.getcwd` / `os.fspath` / `os.fsdecode`.
    pin_sub = repo / "pin_test_pkg" / "ns_sub"
    pin_sub.mkdir(parents=True)
    rec = ci_test_cache._DependencyRecorder(repo, tmp_path / "direct_frags", "gw0")
    rec._current_file = "tests/unit/test_pin.py"

    fake_pkg = ModuleType("pin_test_pkg")
    fake_pkg.__path__ = [str(repo / "pin_test_pkg")]  # type: ignore[attr-defined]
    pin_sub_str = str(pin_sub)
    pin_data_path = pin_sub / "data.txt"
    pin_data_bytes = str(pin_data_path).encode()
    orig_sys_path = list(sys.path)
    sys.path.insert(0, str(repo))
    try:
        with ExitStack() as stack:
            for target in (
                "os.path.isdir",
                "os.stat",
                "os.getcwd",
                "os.path.abspath",
                "os.path.join",
                "os.path.normpath",
                "os.path.isabs",
                "os.path.dirname",
                "os.fspath",
                "os.fsdecode",
            ):
                stack.enter_context(
                    patch(target, side_effect=AssertionError(f"unexpected call to {target}"))
                )

            # Cold failed import (parent package not in sys.modules).
            cold_dirs: set[str] = set()
            rec._collect_failed_import_dirs("pin_test_pkg.ns_sub.missing", None, 0, cold_dirs)
            assert "pin_test_pkg/ns_sub" in cold_dirs
            assert "pin_test_pkg" in cold_dirs

            # Warm parent package with deeper namespace subdirectory on disk.
            sys.modules["pin_test_pkg"] = fake_pkg
            try:
                warm_dirs: set[str] = set()
                rec._collect_failed_import_dirs("pin_test_pkg.ns_sub.missing", None, 0, warm_dirs)
                assert "pin_test_pkg" in warm_dirs
                assert "pin_test_pkg/ns_sub" in warm_dirs
            finally:
                sys.modules.pop("pin_test_pkg", None)

            # Other runtime path/audit helpers under the same mocks.
            assert rec.repo_rel_path("pin_test_pkg/ns_sub") == "pin_test_pkg/ns_sub"
            assert rec.repo_rel_path(pin_sub) == "pin_test_pkg/ns_sub"
            assert rec.cwd_rel_path(pin_sub_str) == "pin_test_pkg/ns_sub"
            assert rec._py_owning_dirs({"pin_test_pkg/ns_sub/__init__.py"}) == {
                "pin_test_pkg/ns_sub",
                "pin_test_pkg",
            }
            rec.on_audit("os.listdir", (None,))
            rec.on_audit("open", (pin_data_bytes, "r", 0))
            rec.on_audit("open", (pin_data_path, "r", 0))
            assert "pin_test_pkg/ns_sub/data.txt" in rec._rec("tests/unit/test_pin.py").data_files
    finally:
        sys.path[:] = orig_sys_path

    # 2. End-to-end pytest recording with `-p tests.ci_test_cache`:
    # - Stacked `@patch` on `os.path.isdir` must NOT receive spurious calls from
    #   `_collect_failed_import_dirs` during `unittest.mock` decorator resolution.
    # - Failed import under patched `os.path.isdir=False` AND `os.stat` failing on
    #   `ns_pkg/sub` must still record `local_operator/ns_pkg/sub` in `dir_deps` so
    #   adding a module there invalidates the cache.
    test_file = repo / "tests" / "unit" / "test_patched_os_path.py"
    test_file.write_text(
        "import os\n"
        "from unittest.mock import patch\n"
        "from local_operator.helpers import check_dir\n"
        "\n"
        '@patch("local_operator.helpers.os.path.expanduser", return_value="/fake/bin")\n'
        '@patch("local_operator.helpers.os.path.isdir", return_value=True)\n'
        "def test_stacked_patch_does_not_leak_isdir_calls(mock_isdir, mock_expanduser):\n"
        '    assert check_dir("~/bin") is True\n'
        '    mock_expanduser.assert_called_once_with("~/bin")\n'
        '    mock_isdir.assert_called_once_with("/fake/bin")\n'
        "\n"
        "def test_failed_import_under_patched_isdir_and_stat_records_real_dir():\n"
        "    real_stat = os.stat\n"
        "\n"
        "    def _hide_sub(path, *args, **kwargs):\n"
        '        if str(path).replace("\\\\", "/").endswith("ns_pkg/sub"):\n'
        "            raise FileNotFoundError(path)\n"
        "        return real_stat(path, *args, **kwargs)\n"
        "\n"
        '    with patch("os.path.isdir", return_value=False) as mock_isdir, patch(\n'
        '        "os.stat", side_effect=_hide_sub\n'
        "    ):\n"
        "        try:\n"
        "            import local_operator.ns_pkg.sub.missing_mod  # noqa: F401\n"
        "        except ModuleNotFoundError:\n"
        "            pass\n"
        "        mock_isdir.assert_not_called()\n",
        encoding="utf-8",
    )

    cache_path = tmp_path / "cache.json.gz"
    rc, stats = _run_pytest_record(repo, ["tests/unit/test_patched_os_path.py"], cache_path)
    assert rc == 0
    assert stats.cached == 1
    assert tc.filter_targets(repo, cache_path, ["tests/unit/test_patched_os_path.py"]).hits == (
        "tests/unit/test_patched_os_path.py",
    )

    # Adding a file inside `local_operator/ns_pkg/sub` must invalidate the cache,
    # proving `_orig_isdir` recorded the real directory despite mocked `isdir` & `stat`.
    (ns_sub / "missing_mod.py").write_text("X = 1\n", encoding="utf-8")
    assert tc.filter_targets(repo, cache_path, ["tests/unit/test_patched_os_path.py"]).misses == (
        "tests/unit/test_patched_os_path.py",
    )


def test_memoized_tarjan_closure_nfkc_pep562_and_incremental_gates_equivalence(
    tmp_path: Path,
) -> None:
    """Memoized SCC closures, NFKC PEP 562 filter, and incremental gates match exact semantics."""
    repo = _make_mini_repo(tmp_path)
    (repo / "tests" / "unit" / "conftest.py").write_text(
        "from local_operator import cyc_a\n", encoding="utf-8"
    )

    # 1. Mutual eager cycle + diamond + non-ASCII file (without __getattr__) + NFKC __getattr__.
    (repo / "local_operator" / "cyc_leaf.py").write_text(
        "# em-dash — ok\nL = 1\n", encoding="utf-8"
    )
    (repo / "local_operator" / "cyc_a.py").write_text(
        "from local_operator import cyc_b\nfrom local_operator.cyc_leaf import L\nA = L\n",
        encoding="utf-8",
    )
    (repo / "local_operator" / "cyc_b.py").write_text(
        "from local_operator import cyc_a\nB = 2\n", encoding="utf-8"
    )
    (repo / "local_operator" / "dia_shared.py").write_text("S = 3\n", encoding="utf-8")
    (repo / "local_operator" / "dia_l.py").write_text(
        "from local_operator.dia_shared import S\nDL = S\n", encoding="utf-8"
    )
    (repo / "local_operator" / "dia_r.py").write_text(
        "from local_operator.dia_shared import S\nDR = S\n", encoding="utf-8"
    )
    (repo / "local_operator" / "dia_top.py").write_text(
        "from local_operator.dia_l import DL\nfrom local_operator.dia_r import DR\n",
        encoding="utf-8",
    )

    # Mutual PEP 562 cycle between two lazy packages (pep_a <-> pep_b) + leaf + unmapped sibling.
    pep_a = repo / "local_operator" / "pep_a"
    pep_b = repo / "local_operator" / "pep_b"
    pep_a.mkdir(parents=True)
    pep_b.mkdir(parents=True)
    (pep_a / "leaf_a.py").write_text("LA = 1\n", encoding="utf-8")
    (pep_a / "extra_a.py").write_text("EA = 2\n", encoding="utf-8")
    (pep_a / "__init__.py").write_text(
        "import importlib\n"
        "_EXPORTS = {\n"
        "    'LA': ('.leaf_a', 'LA'),\n"
        "    'FROM_B': ('local_operator.pep_b', 'LB'),\n"
        "}\n"
        "def __getattr__(name):\n"
        "    if name in _EXPORTS:\n"
        "        m, a = _EXPORTS[name]\n"
        "        return getattr(importlib.import_module(m, __name__), a)\n"
        "    if name == 'EXTRA':\n"
        "        return importlib.import_module('.extra_a', __name__).EA\n"
        "    raise AttributeError(name)\n",
        encoding="utf-8",
    )
    (pep_b / "leaf_b.py").write_text("LB = 10\n", encoding="utf-8")
    (pep_b / "__init__.py").write_text(
        "import importlib\n"
        "_EXPORTS = {\n"
        "    'LB': ('.leaf_b', 'LB'),\n"
        "    'BACK_TO_A': ('local_operator.pep_a', 'LA'),\n"
        "}\n"
        "def __getattr__(name):\n"
        "    if name in _EXPORTS:\n"
        "        m, a = _EXPORTS[name]\n"
        "        return getattr(importlib.import_module(m, __name__), a)\n"
        "    raise AttributeError(name)\n",
        encoding="utf-8",
    )

    # NFKC-normalized `__getattr__` (italic `g` U+1D454) must NOT bypass the fast filter.
    nfkc_pkg = repo / "local_operator" / "nfkc_pkg"
    nfkc_pkg.mkdir(parents=True)
    (nfkc_pkg / "hidden.py").write_text("H = 7\n", encoding="utf-8")
    (nfkc_pkg / "__init__.py").write_text(
        "import importlib\n"
        "_EXPORTS = {'H': ('.hidden', 'H')}\n"
        "def __\U0001d454etattr__(name):\n"
        "    m, a = _EXPORTS[name]\n"
        "    return getattr(importlib.import_module(m, __name__), a)\n",
        encoding="utf-8",
    )

    def _ref_expand_closure(
        res: tc._TopLevelImportResolver,
        seed_py_files: list[str],
        *,
        pep562_roots: list[str] | None = None,
        pep562_attrs: list[tuple[str, str]] = [],
    ) -> set[str]:
        """Unmemoized reference BFS matching the exact pre-Tarjan contract."""
        if pep562_roots is None:
            seen: set[str] = set()
            stack: list[str] = []
            for f in seed_py_files:
                if f not in seen:
                    seen.add(f)
                    if f not in tc._GLOBAL_CONFTEST_FILES:
                        stack.append(f)
                for init_rel in res._ancestor_pkg_inits(f):
                    if init_rel not in seen:
                        seen.add(init_rel)
                        if init_rel not in tc._GLOBAL_CONFTEST_FILES:
                            stack.append(init_rel)
            while stack:
                cur = stack.pop()
                for dep in res.direct_top_level_imports(cur):
                    if dep not in seen:
                        seen.add(dep)
                        stack.append(dep)
            return seen
        seen = set()
        eager_stack: list[str] = []
        pep_expanded: set[str] = set()
        pep_stack: list[str] = []
        attr_seen: set[tuple[str, str]] = set()
        attr_stack: list[tuple[str, str]] = []

        def enq_e(r: str) -> None:
            if r not in seen:
                seen.add(r)
                if r not in tc._GLOBAL_CONFTEST_FILES:
                    eager_stack.append(r)
            for init_rel in res._ancestor_pkg_inits(r):
                if init_rel not in seen:
                    seen.add(init_rel)
                    if init_rel not in tc._GLOBAL_CONFTEST_FILES:
                        eager_stack.append(init_rel)

        def enq_p(r: str) -> None:
            enq_e(r)
            if r not in pep_expanded and r not in tc._GLOBAL_CONFTEST_FILES:
                pep_expanded.add(r)
                pep_stack.append(r)

        def enq_a(pair: tuple[str, str]) -> None:
            if pair not in attr_seen and pair[0] not in tc._GLOBAL_CONFTEST_FILES:
                attr_seen.add(pair)
                enq_e(pair[0])
                attr_stack.append(pair)

        for f in seed_py_files:
            enq_e(f)
        for r in pep562_roots:
            enq_p(r)
        for p in pep562_attrs:
            enq_a(p)
        while eager_stack or pep_stack or attr_stack:
            while eager_stack:
                cur = eager_stack.pop()
                ed, pr, pa = res._eager_top_level_imports(cur)
                for d in ed:
                    enq_e(d)
                for r in pr:
                    enq_p(r)
                for p in pa:
                    enq_a(p)
            while pep_stack:
                cur = pep_stack.pop()
                has_ga, _, _, all_t, _ = res._pep562_info(cur)
                if has_ga:
                    anc = res._ancestor_pkg_inits(cur)
                    for d in all_t:
                        enq_e(d) if d in anc else enq_p(d)
            while attr_stack:
                mr, at = attr_stack.pop()
                has_ga, en, sm, _, _ = res._pep562_info(mr)
                if not has_ga or (at in en and at not in sm):
                    continue
                mapped = sm.get(at)
                if mapped:
                    for d in mapped:
                        enq_p(d) if res._pep562_info(d)[0] else enq_e(d)
                else:
                    enq_p(mr)
        return seen

    resolver = tc._TopLevelImportResolver(repo)
    assert not hasattr(resolver, "_ast_cache"), "parsed AST trees must not be retained in memory"

    cases: list[tuple[list[str], list[str] | None, list[tuple[str, str]]]] = [
        (["local_operator/cyc_a.py"], None, []),
        (["local_operator/cyc_b.py"], None, []),
        (["local_operator/dia_top.py"], [], []),
        (["local_operator/cyc_a.py"], [], []),
        (["local_operator/cyc_b.py"], [], []),
        (["local_operator/pep_a/__init__.py"], [], [("local_operator/pep_a/__init__.py", "LA")]),
        (
            ["local_operator/pep_a/__init__.py"],
            [],
            [("local_operator/pep_a/__init__.py", "FROM_B")],
        ),
        (["local_operator/pep_b/__init__.py"], ["local_operator/pep_b/__init__.py"], []),
        (
            ["local_operator/nfkc_pkg/__init__.py"],
            [],
            [("local_operator/nfkc_pkg/__init__.py", "H")],
        ),
        # Global conftest edge cases across eager, root, and attr channels.
        (["tests/unit/conftest.py"], [], []),
        ([], ["tests/unit/conftest.py"], []),
        ([], [], [("tests/unit/conftest.py", "cyc_a")]),
    ]
    # Run forward and reverse orders so warm SCC cache hits are exercised across different roots.
    for seeds, roots, attrs in cases + list(reversed(cases)):
        got = resolver.expand_closure(seeds, pep562_roots=roots, pep562_attrs=attrs)
        want = _ref_expand_closure(resolver, seeds, pep562_roots=roots, pep562_attrs=attrs)
        assert got == want, (seeds, roots, attrs, got ^ want)

    # Confirm NFKC __getattr__ actually reached hidden.py.
    assert "local_operator/nfkc_pkg/hidden.py" in resolver.expand_closure(
        ["local_operator/nfkc_pkg/__init__.py"],
        pep562_roots=[],
        pep562_attrs=[("local_operator/nfkc_pkg/__init__.py", "H")],
    )

    # 2. Incremental conditional-gate expansion: 2-hop chain AND precise->legacy downgrade!
    (repo / "local_operator" / "gate1.py").write_text("G1 = 1\n", encoding="utf-8")
    (repo / "local_operator" / "gate2.py").write_text("G2 = 2\n", encoding="utf-8")
    (repo / "local_operator" / "gate2_leaf.py").write_text("GL = 3\n", encoding="utf-8")
    (repo / "tests" / "unit" / "test_inc_gates.py").write_text(
        "from local_operator import gate1\ndef test_g():\n    assert gate1.G1 == 1\n",
        encoding="utf-8",
    )
    frags_dir = tmp_path / "inc_frags"
    frags_dir.mkdir()
    (frags_dir / "fragment-gw0-1.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "is_controller": False,
                "collected_counts": {"tests/unit/test_inc_gates.py": 1},
                "conditional_deps": {
                    # Gate 1 (precise) introduces gate2 + pep_a eager.
                    "local_operator/gate1.py": {
                        "py_files": ["local_operator/gate2.py", "local_operator/pep_a/__init__.py"],
                        "pep562_roots": [],
                        "pep562_attrs": [],
                        "data_files": [],
                        "dir_deps": [],
                    },
                    # Gate 2 (legacy / non-precise: missing pep562_roots) forces full legacy
                    # expansion so pep_a's lazy targets (extra_a.py) MUST be pulled in!
                    "local_operator/gate2.py": {
                        "py_files": ["local_operator/gate2_leaf.py"],
                        "data_files": [],
                        "dir_deps": [],
                    },
                },
                "files": {
                    "tests/unit/test_inc_gates.py": {
                        "py_files": ["tests/unit/test_inc_gates.py", "local_operator/gate1.py"],
                        "pep562_roots": [],
                        "pep562_attrs": [],
                        "conditional_gates": [
                            "local_operator/gate1.py",
                            "local_operator/gate2.py",
                        ],
                        "data_files": [],
                        "dir_deps": [],
                        "tainted": False,
                        "passed_nodes": ["tests/unit/test_inc_gates.py::test_g"],
                        "skipped_nodes": [],
                        "failed_nodes": [],
                        "duration_s": 0.02,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    inc_cache = tmp_path / "inc_cache.json"
    st = tc.merge_fragments(repo, inc_cache, frags_dir)
    assert st.cached == 1
    assert tc.filter_targets(repo, inc_cache, ["tests/unit/test_inc_gates.py"]).hits == (
        "tests/unit/test_inc_gates.py",
    )
    # Editing gate2_leaf.py (reached via 2-hop gate1->gate2) invalidates!
    (repo / "local_operator" / "gate2_leaf.py").write_text("GL = 99\n", encoding="utf-8")
    assert tc.filter_targets(repo, inc_cache, ["tests/unit/test_inc_gates.py"]).misses == (
        "tests/unit/test_inc_gates.py",
    )
    (repo / "local_operator" / "gate2_leaf.py").write_text("GL = 3\n", encoding="utf-8")
    # Editing pep_a/extra_a.py (only reached because gate2 downgraded precise->legacy!) invalidates!
    (pep_a / "extra_a.py").write_text("EA = 99\n", encoding="utf-8")
    assert tc.filter_targets(repo, inc_cache, ["tests/unit/test_inc_gates.py"]).misses == (
        "tests/unit/test_inc_gates.py",
    )

    # 3. _touched_pkg_data_trees cache parity.
    (pep_a / "data.json").write_text("{}", encoding="utf-8")
    cache_map: dict[str, bool] = {}
    deps = ["local_operator/pep_a/leaf_a.py", "local_operator/pep_b/leaf_b.py"]
    assert tc._touched_pkg_data_trees(repo, deps, has_data_cache=cache_map) == [
        "local_operator/pep_a"
    ]
    assert cache_map == {"local_operator/pep_a": True, "local_operator/pep_b": False}
    assert tc._touched_pkg_data_trees(repo, deps, has_data_cache=cache_map) == (
        tc._touched_pkg_data_trees(repo, deps)
    )


def test_env_key_ignores_non_harness_dist_bump_while_per_file_dists_invalidate_selectively(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bumping a non-harness PyPI package must NOT wipe env_key, yet MUST miss tests using it."""
    repo = _make_mini_repo(tmp_path)
    (repo / "local_operator" / "jedi_helper.py").write_text(
        "import jedi\ndef helper_ok():\n    return hasattr(jedi, 'Script')\n",
        encoding="utf-8",
    )
    t_direct = "tests/unit/test_uses_jedi.py"
    t_warm = "tests/unit/test_uses_jedi_warm.py"
    t_pure = "tests/unit/test_pure_stdlib.py"
    (repo / t_direct).write_text(
        "from local_operator import jedi_helper\n"
        "def test_direct():\n    assert jedi_helper.helper_ok()\n",
        encoding="utf-8",
    )
    (repo / t_warm).write_text(
        "from local_operator import jedi_helper\n"
        "def test_warm():\n    assert jedi_helper.helper_ok()\n",
        encoding="utf-8",
    )
    (repo / t_pure).write_text(
        "import json\ndef test_pure():\n    assert json.loads('{\"a\": 1}') == {'a': 1}\n",
        encoding="utf-8",
    )

    cache_path = tmp_path / "cache.json.gz"
    rc, stats = _run_pytest_record(repo, [t_direct, t_warm, t_pure], cache_path)
    assert rc == 0 and stats.cached == 3

    base_snap = tc._collect_dist_snapshot()
    assert "jedi" in base_snap["versions"] and "parso" in base_snap["versions"]
    assert "jedi" not in base_snap["harness_dists"]
    assert "parso" not in base_snap["harness_dists"]
    base_env = tc.compute_env_key(repo, _dist_snapshot=base_snap)

    # Confirm cache records `jedi` + transitive `parso` on the jedi tests, NOT on pure stdlib.
    store = tc.load_store(cache_path)
    dists_table = store["dists"]
    files_map = store["envs"][base_env]["files"]
    direct_dists = {dists_table[i] for i in files_map[t_direct][0]["x"]}
    warm_dists = {dists_table[i] for i in files_map[t_warm][0]["x"]}
    pure_dists = {dists_table[i] for i in files_map[t_pure][0]["x"]}
    assert {"jedi", "parso"} <= direct_dists
    assert {"jedi", "parso"} <= warm_dists
    assert "jedi" not in pure_dists and "parso" not in pure_dists

    def _bumped_snap(overrides: dict[str, str]) -> dict[str, object]:
        versions = {**base_snap["versions"], **overrides}
        harness = list(base_snap["harness_dists"])
        return {
            **base_snap,
            "versions": versions,
            "all_dists_hash": tc._sha256_bytes(
                json.dumps(sorted(versions.items()), separators=(",", ":")).encode("utf-8")
            ),
            "harness_dists_hash": tc._sha256_bytes(
                json.dumps(
                    [(d, versions[d]) for d in harness if d in versions],
                    separators=(",", ":"),
                ).encode("utf-8")
            ),
        }

    # 1. Direct non-harness dist bump (`jedi`) preserves env_key and misses ONLY jedi tests.
    jedi_snap = _bumped_snap({"jedi": "999.0.0"})
    monkeypatch.setattr(tc, "_collect_dist_snapshot", lambda _py=None: jedi_snap)
    assert tc.compute_env_key(repo) == base_env
    res_jedi = tc.filter_targets(repo, cache_path, [t_direct, t_warm, t_pure])
    assert res_jedi.hits == (t_pure,)
    assert set(res_jedi.misses) == {t_direct, t_warm}

    # 2. Transitive `Requires-Dist` bump (`parso`) preserves env_key and misses ONLY jedi tests.
    parso_snap = _bumped_snap({"parso": "999.0.0"})
    monkeypatch.setattr(tc, "_collect_dist_snapshot", lambda _py=None: parso_snap)
    assert tc.compute_env_key(repo) == base_env
    res_parso = tc.filter_targets(repo, cache_path, [t_direct, t_warm, t_pure])
    assert res_parso.hits == (t_pure,)
    assert set(res_parso.misses) == {t_direct, t_warm}

    # 3. Global pytest harness dist bump (`pytest`) DOES invalidate global env_key.
    pytest_snap = _bumped_snap({"pytest": "999.0.0"})
    monkeypatch.setattr(tc, "_collect_dist_snapshot", lambda _py=None: pytest_snap)
    assert tc.compute_env_key(repo) != base_env
    res_pytest = tc.filter_targets(repo, cache_path, [t_direct, t_warm, t_pure])
    assert res_pytest.hits == ()
    assert set(res_pytest.misses) == {t_direct, t_warm, t_pure}


def test_per_file_dist_fail_closed_on_metadata_missing_pkg_bare_merge_and_worker_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify importlib.metadata (global vs targeted vs unused), absent pkg, bare merge, skew."""
    repo = _make_mini_repo(tmp_path)
    (repo / "local_operator" / "meta_global.py").write_text(
        "import importlib.metadata as im\n"
        "def probe():\n"
        "    return any(True for _ in im.distributions())\n",
        encoding="utf-8",
    )
    (repo / "local_operator" / "meta_targeted.py").write_text(
        "from importlib.metadata import version\n"
        "def probe_jedi():\n"
        "    return bool(version('jedi'))\n",
        encoding="utf-8",
    )
    (repo / "local_operator" / "meta_unused.py").write_text(
        "from importlib.metadata import version  # noqa: F401\n"
        "def constant():\n"
        "    return 42\n",
        encoding="utf-8",
    )
    t_meta_all = "tests/unit/test_indirect_meta_all.py"
    t_meta_one = "tests/unit/test_indirect_meta_one.py"
    t_meta_unused = "tests/unit/test_indirect_meta_unused.py"
    t_opt = "tests/unit/test_optional_missing.py"
    (repo / t_meta_all).write_text(
        "from local_operator import meta_global\ndef test_m():\n    assert meta_global.probe()\n",
        encoding="utf-8",
    )
    (repo / t_meta_one).write_text(
        "from local_operator import meta_targeted\n"
        "def test_m1():\n"
        "    assert meta_targeted.probe_jedi()\n",
        encoding="utf-8",
    )
    (repo / t_meta_unused).write_text(
        "from local_operator import meta_unused\n"
        "def test_mu():\n"
        "    assert meta_unused.constant() == 42\n",
        encoding="utf-8",
    )
    (repo / t_opt).write_text(
        "def test_opt():\n"
        "    try:\n"
        "        import nonexistent_opt_pkg_xyz_999  # noqa: F401\n"
        "        present = True\n"
        "    except ImportError:\n"
        "        present = False\n"
        "    assert not present\n",
        encoding="utf-8",
    )

    real_snap = tc._collect_dist_snapshot()
    real_env = tc.compute_env_key(repo, _dist_snapshot=real_snap)
    # Record fragments without merging yet so we can prove bare-system-python merge works!
    frags = tmp_path / "bare_frags"
    env = dict(os.environ)
    env["LOP_TEST_CACHE_RECORD_DIR"] = str(frags)
    env["LOP_TEST_CACHE_REPO_ROOT"] = str(repo)
    env["PYTHONPATH"] = str(repo)
    all_targets = [t_meta_all, t_meta_one, t_meta_unused, t_opt]
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-o",
            "addopts=",
            "-p",
            "no:cacheprovider",
            "-p",
            "tests.ci_test_cache",
            *all_targets,
        ],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr

    # Merge while pretending the merge process has ZERO project dists installed
    # (mirroring `update-test-cache` on bare `ubuntu-latest` `python3`).
    bare_snap = {
        "versions": {},
        "harness_dists": [],
        "pkg_to_dists": {},
        "requires": {},
        "all_dists_hash": tc._sha256_bytes(b"[]"),
        "harness_dists_hash": tc._sha256_bytes(b"[]"),
    }
    cache_path = tmp_path / "bare_merged.json.gz"
    with monkeypatch.context() as mp:
        mp.setattr(tc, "_collect_dist_snapshot", lambda _py=None: bare_snap)
        stats = tc.merge_fragments(repo, cache_path, frags, env_key=real_env)
    assert stats.cached == 4

    # Filtering with the real interpreter hits all 4!
    assert set(tc.filter_targets(repo, cache_path, all_targets).hits) == set(all_targets)

    # 1. Bumping `jedi` misses BOTH global `distributions()` (`t_meta_all`, wildcard `*`)
    #    AND targeted `version('jedi')` (`t_meta_one`), while unused import (`t_meta_unused`)
    #    and `t_opt` still HIT!
    jedi_versions = {**real_snap["versions"], "jedi": "888.0.0"}
    jedi_snap = {
        **real_snap,
        "versions": jedi_versions,
        "all_dists_hash": tc._sha256_bytes(
            json.dumps(sorted(jedi_versions.items()), separators=(",", ":")).encode("utf-8")
        ),
    }
    with monkeypatch.context() as mp:
        mp.setattr(tc, "_collect_dist_snapshot", lambda _py=None: jedi_snap)
        res = tc.filter_targets(repo, cache_path, all_targets)
        assert set(res.hits) == {t_meta_unused, t_opt}
        assert set(res.misses) == {t_meta_all, t_meta_one}

    # 2. Bumping an UNRELATED dist (not `jedi`, not `parso`, not in harness) misses ONLY
    #    global `distributions()` (`t_meta_all`), NOT targeted `version('jedi')` (`t_meta_one`)!
    other_dist = next(
        d
        for d in sorted(real_snap["versions"])
        if d not in real_snap["harness_dists"] and d not in ("jedi", "parso")
    )
    other_versions = {**real_snap["versions"], other_dist: "777.0.0"}
    other_snap = {
        **real_snap,
        "versions": other_versions,
        "all_dists_hash": tc._sha256_bytes(
            json.dumps(sorted(other_versions.items()), separators=(",", ":")).encode("utf-8")
        ),
    }
    with monkeypatch.context() as mp:
        mp.setattr(tc, "_collect_dist_snapshot", lambda _py=None: other_snap)
        res_other = tc.filter_targets(repo, cache_path, all_targets)
        assert set(res_other.hits) == {t_meta_one, t_meta_unused, t_opt}
        assert res_other.misses == (t_meta_all,)

    # 3. Installing the previously missing optional package invalidates ONLY `t_opt`!
    installed_opt_snap = {
        **real_snap,
        "pkg_to_dists": {
            **real_snap["pkg_to_dists"],
            "nonexistent_opt_pkg_xyz_999": ["nonexistent-opt-pkg-xyz"],
        },
    }
    with monkeypatch.context() as mp:
        mp.setattr(tc, "_collect_dist_snapshot", lambda _py=None: installed_opt_snap)
        res_opt = tc.filter_targets(repo, cache_path, all_targets)
        assert set(res_opt.hits) == {t_meta_all, t_meta_one, t_meta_unused}
        assert res_opt.misses == (t_opt,)

    # Cross-worker dist disagreement on the SAME test file fails closed (`skipped_incomplete`).
    t_skew = "tests/unit/test_worker_skew.py"
    (repo / t_skew).write_text("def test_a(): pass\ndef test_b(): pass\n", encoding="utf-8")
    skew_dir = tmp_path / "skew_frags"
    skew_dir.mkdir()
    for wid, jver, node in (("gw0", "0.20.1", "test_a"), ("gw1", "0.20.2", "test_b")):
        (skew_dir / f"fragment-{wid}-1.json").write_text(
            json.dumps(
                {
                    "schema": 1,
                    "pid": 1,
                    "worker_id": wid,
                    "is_controller": False,
                    "exitstatus": 0,
                    "global_taint_reason": None,
                    "collected_counts": {t_skew: 2},
                    "deselected_files": [],
                    "partial_files": [],
                    "installed_dists": {"jedi": jver},
                    "pkg_to_dists": {"jedi": ["jedi"]},
                    "dist_requires": {},
                    "all_dists_hash": tc._sha256_bytes(jver.encode("utf-8")),
                    "session_dists": [],
                    "module_import_dists": {},
                    "conditional_deps": {},
                    "files": {
                        t_skew: {
                            "py_files": [t_skew],
                            "pep562_roots": [],
                            "pep562_attrs": [],
                            "conditional_gates": [],
                            "data_files": [],
                            "dir_deps": [],
                            "third_party_dists": ["jedi"],
                            "tainted": False,
                            "passed_nodes": [f"{t_skew}::{node}"],
                            "skipped_nodes": [],
                            "failed_nodes": [],
                            "duration_s": 0.01,
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
    skew_stats = tc.merge_fragments(repo, tmp_path / "skew.json", skew_dir, env_key=real_env)
    assert skew_stats.cached == 0 and skew_stats.skipped_incomplete == 1


def test_static_exclusion_ignores_comments_and_docstrings_but_blocks_executable_code(
    tmp_path: Path,
) -> None:
    """Comments/docstrings naming subprocess/rglob/pyproject must not exclude pure unit tests."""
    repo = _make_mini_repo(tmp_path)
    doc_only = "tests/unit/test_doc_only_mentions.py"
    (repo / doc_only).write_text(
        '"""Mentions subprocess.run, Popen, .rglob(, pyproject.toml, importlib.metadata."""\n'
        "# Also in a comment: os.system('rm -rf') and @pytest.mark.slow and Makefile\n"
        "def test_ok():\n"
        '    """Does not spawn any subprocess or call .rglob(."""\n'
        "    assert 1 + 1 == 2\n",
        encoding="utf-8",
    )
    assert tc.static_exclusion_reason(repo, doc_only) is None

    # Executable mentions (including string args passed to runtime code) stay fail-closed!
    exec_spawn = "tests/unit/test_exec_spawn.py"
    (repo / exec_spawn).write_text(
        "import subprocess\ndef test_s():\n    assert subprocess.CompletedProcess\n",
        encoding="utf-8",
    )
    assert tc.static_exclusion_reason(repo, exec_spawn) == "subprocess_or_spawn"

    exec_str_walk = "tests/unit/test_exec_walk.py"
    (repo / exec_str_walk).write_text(
        'def test_w(tmp_path):\n    assert "pyproject.toml" in str(tmp_path / "pyproject.toml")\n',
        encoding="utf-8",
    )
    assert tc.static_exclusion_reason(repo, exec_str_walk) == "repo_walk_or_manifest"

    exec_meta = "tests/unit/test_exec_meta.py"
    (repo / exec_meta).write_text(
        "import importlib.metadata\ndef test_m():\n    assert importlib.metadata\n",
        encoding="utf-8",
    )
    assert tc.static_exclusion_reason(repo, exec_meta) == "artifact_or_metadata"

    # Syntax errors fail closed instead of silently clearing exclusions.
    bad_syntax = "tests/unit/test_bad_syntax.py"
    (repo / bad_syntax).write_text("# subprocess\ndef broken(:\n", encoding="utf-8")
    assert tc.static_exclusion_reason(repo, bad_syntax) == "subprocess_or_spawn"

    # Non-\n separators (\x0c, \u2028) and UTF-8 multi-byte identifiers before
    # same-line docstrings must NEVER shift offsets into blanking executable code.
    form_feed = "tests/unit/test_form_feed_spawn.py"
    (repo / form_feed).write_text(
        "\x0c# comment\nimport subprocess\ndef test_ff():\n    assert subprocess\n",
        encoding="utf-8",
    )
    assert tc.static_exclusion_reason(repo, form_feed) == "subprocess_or_spawn"

    unicode_sep = "tests/unit/test_unicode_sep_spawn.py"
    (repo / unicode_sep).write_text(
        'x = "\u2028"\n# a comment\nimport subprocess\ndef test_u():\n    assert subprocess\n',
        encoding="utf-8",
    )
    assert tc.static_exclusion_reason(repo, unicode_sep) == "subprocess_or_spawn"

    utf8_col = "tests/unit/test_utf8_col_spawn.py"
    (repo / utf8_col).write_text(
        'def f_ééééééééé(): "x"; y = "subprocess"; return y\n'
        "def test_utf8():\n    assert f_ééééééééé()\n",
        encoding="utf-8",
    )
    assert tc.static_exclusion_reason(repo, utf8_col) == "subprocess_or_spawn"

    bare_cr = "tests/unit/test_bare_cr.py"
    (repo / bare_cr).write_bytes(b"# comment\rimport subprocess\rdef test_cr():\r    assert True\r")
    assert tc.static_exclusion_reason(repo, bare_cr) == "subprocess_or_spawn"
    assert tc._strip_comments_and_docstrings("# subprocess\rdef f(): pass\r") == (
        "# subprocess\rdef f(): pass\r"
    )

    # Real high-duration repo tests mentioning `subprocess` only in docstrings are now cacheable.
    assert tc.static_exclusion_reason(REPO_ROOT, "tests/unit/tui/test_app_pilot.py") is None
    assert tc.static_exclusion_reason(REPO_ROOT, "tests/unit/tui/test_session_sidebar.py") is None


def test_per_file_dist_wave1_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regressions: find_spec poisoning, subdir conftest, namespace pkgs, PathDistribution."""
    repo = _make_mini_repo(tmp_path)
    # 1. External PYTHONPATH module probed via `find_spec` before import must NOT
    #    poison `_mod_dist_cache` with `()`; both tests fail closed to `*`.
    ext_dir = tmp_path / "ext_vendor"
    ext_dir.mkdir()
    (ext_dir / "vendor_secret_pkg.py").write_text("VALUE = 7\n", encoding="utf-8")

    # 2. Subdir `conftest.py` loaded after `capture_session_dists()` latches on
    #    an earlier test dir must still record dynamic helper dists for its dir.
    (repo / "local_operator" / "lazy_jedi_loader.py").write_text(
        "def load_jedi():\n    import jedi\n    return jedi.__name__\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "aaa").mkdir(parents=True)
    (repo / "tests" / "unit" / "aaa" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "tests" / "unit" / "zzz").mkdir(parents=True)
    (repo / "tests" / "unit" / "zzz" / "__init__.py").write_text("", encoding="utf-8")
    t_aaa = "tests/unit/aaa/test_aaa.py"
    (repo / t_aaa).write_text(
        "import importlib.util\n"
        "def test_probe_vendor():\n"
        "    assert importlib.util.find_spec('vendor_secret_pkg') is not None\n",
        encoding="utf-8",
    )
    (repo / "tests" / "unit" / "zzz" / "conftest.py").write_text(
        "from local_operator import lazy_jedi_loader\n" "_LOADED = lazy_jedi_loader.load_jedi()\n",
        encoding="utf-8",
    )
    t_zzz = "tests/unit/zzz/test_zzz.py"
    (repo / t_zzz).write_text("def test_z():\n    assert True\n", encoding="utf-8")
    t_vendor = "tests/unit/zzz/test_vendor_import.py"
    (repo / t_vendor).write_text(
        "import vendor_secret_pkg\ndef test_v():\n    assert vendor_secret_pkg.VALUE == 7\n",
        encoding="utf-8",
    )

    # 3. Failed PEP 420 namespace subpackage imports (`import opentelemetry.sdk`
    #    and `from opentelemetry import sdk`) must invalidate if a sibling dist
    #    is later installed into the `opentelemetry` namespace.
    t_ns_direct = "tests/unit/test_ns_direct.py"
    (repo / t_ns_direct).write_text(
        "def test_ns_direct():\n"
        "    try:\n"
        "        import opentelemetry.nonexistent_sdk_999  # noqa: F401\n"
        "        ok = False\n"
        "    except ImportError:\n"
        "        ok = True\n"
        "    assert ok\n",
        encoding="utf-8",
    )
    t_ns_from = "tests/unit/test_ns_from.py"
    (repo / t_ns_from).write_text(
        "def test_ns_from():\n"
        "    try:\n"
        "        from opentelemetry import nonexistent_sdk_999  # noqa: F401\n"
        "        ok = False\n"
        "    except ImportError:\n"
        "        ok = True\n"
        "    assert ok\n",
        encoding="utf-8",
    )

    # 4. Direct `PathDistribution(path)` on an external path must fail closed to `*`.
    fake_dist = tmp_path / "external_dist-1.0.dist-info"
    fake_dist.mkdir()
    (fake_dist / "METADATA").write_text("Name: external-dist\nVersion: 1.0\n", encoding="utf-8")
    (repo / "local_operator" / "pdist_helper.py").write_text(
        "from importlib.metadata import PathDistribution\n"
        "from pathlib import Path\n"
        f"def read_ver():\n    return PathDistribution(Path({str(fake_dist)!r})).version\n",
        encoding="utf-8",
    )
    t_pdist = "tests/unit/test_path_dist.py"
    (repo / t_pdist).write_text(
        "from local_operator import pdist_helper\n"
        "def test_pd():\n    assert pdist_helper.read_ver() == '1.0'\n",
        encoding="utf-8",
    )

    # 5. Non-Python repo dir `packaging/` must NOT suppress third-party `packaging` AST tracking.
    (repo / "packaging").mkdir()
    (repo / "packaging" / "README.txt").write_text("non-python\n", encoding="utf-8")
    hasher = tc._RepoHasher(repo)
    resolver = tc._TopLevelImportResolver(repo, hasher=hasher)
    (repo / "local_operator" / "uses_packaging.py").write_text(
        "import packaging.version\n", encoding="utf-8"
    )
    assert "packaging" in resolver.external_top_level_imports("local_operator/uses_packaging.py")

    frags = tmp_path / "wave1_frags"
    env = dict(os.environ)
    env["LOP_TEST_CACHE_RECORD_DIR"] = str(frags)
    env["LOP_TEST_CACHE_REPO_ROOT"] = str(repo)
    env["PYTHONPATH"] = f"{repo}{os.pathsep}{ext_dir}"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-o",
            "addopts=",
            "-p",
            "no:cacheprovider",
            "-p",
            "tests.ci_test_cache",
            "tests/unit",
        ],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr

    cache_path = tmp_path / "wave1_cache.json.gz"
    stats = tc.merge_fragments(repo, cache_path, frags)
    all_targets = [t_aaa, t_zzz, t_vendor, t_ns_direct, t_ns_from, t_pdist]
    assert stats.cached == len(all_targets), stats

    real_snap = tc._collect_dist_snapshot()
    env_key = tc.compute_env_key(repo, _dist_snapshot=real_snap)
    store = tc.load_store(cache_path)
    dists_table = store["dists"]
    files_map = store["envs"][env_key]["files"]

    def _entry_dists(rel: str) -> set[str]:
        return {dists_table[i] for i in files_map[rel][0]["x"]}

    # find_spec + import of external PYTHONPATH module both fail closed to `*`.
    assert "*" in _entry_dists(t_aaa)
    assert "*" in _entry_dists(t_vendor)
    # Direct PathDistribution(external_path) fails closed to `*`.
    assert "*" in _entry_dists(t_pdist)
    # Subdir conftest.py dynamic jedi import pinned on zzz/test_zzz.py (NOT on ns tests).
    assert {"jedi", "parso"} <= _entry_dists(t_zzz)
    assert "jedi" not in _entry_dists(t_ns_direct)
    assert "!pkg:opentelemetry" in _entry_dists(t_ns_direct)
    assert "!pkg:opentelemetry" in _entry_dists(t_ns_from)

    # Installing a sibling namespace dist (`opentelemetry-sdk`) while keeping
    # `opentelemetry-api` version unchanged MUST invalidate both namespace tests!
    otel_providers = list(real_snap["pkg_to_dists"].get("opentelemetry", []))
    sdk_snap = {
        **real_snap,
        "pkg_to_dists": {
            **real_snap["pkg_to_dists"],
            "opentelemetry": sorted({*otel_providers, "opentelemetry-sdk"}),
        },
    }
    with monkeypatch.context() as mp:
        mp.setattr(tc, "_collect_dist_snapshot", lambda _py=None: sdk_snap)
        res_sdk = tc.filter_targets(repo, cache_path, [t_zzz, t_ns_direct, t_ns_from])
        assert res_sdk.hits == (t_zzz,)
        assert set(res_sdk.misses) == {t_ns_direct, t_ns_from}

    # Corrupt `session_dists` / non-string `third_party_dists` fail closed to `["*"]`.
    t_corrupt = "tests/unit/test_corrupt_dists.py"
    (repo / t_corrupt).write_text("def test_c(): pass\n", encoding="utf-8")
    c_frags = tmp_path / "corrupt_frags"
    c_frags.mkdir()
    (c_frags / "fragment-gw0-1.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "pid": 1,
                "worker_id": "gw0",
                "is_controller": False,
                "exitstatus": 0,
                "global_taint_reason": None,
                "collected_counts": {t_corrupt: 1},
                "deselected_files": [],
                "partial_files": [],
                "installed_dists": real_snap["versions"],
                "pkg_to_dists": real_snap["pkg_to_dists"],
                "dist_requires": real_snap["requires"],
                "all_dists_hash": real_snap["all_dists_hash"],
                "session_dists": "corrupt-not-a-list",
                "module_import_dists": {},
                "conditional_deps": {},
                "files": {
                    t_corrupt: {
                        "py_files": [t_corrupt],
                        "pep562_roots": [],
                        "pep562_attrs": [],
                        "conditional_gates": [],
                        "data_files": [],
                        "dir_deps": [],
                        "third_party_dists": [123],
                        "tainted": False,
                        "taint_reasons": [],
                        "passed_nodes": [f"{t_corrupt}::test_c"],
                        "skipped_nodes": [],
                        "failed_nodes": [],
                        "duration_s": 0.01,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    c_cache = tmp_path / "corrupt_cache.json.gz"
    c_stats = tc.merge_fragments(repo, c_cache, c_frags, env_key=env_key)
    assert c_stats.cached == 1
    c_store = tc.load_store(c_cache)
    c_dists = [c_store["dists"][i] for i in c_store["envs"][env_key]["files"][t_corrupt][0]["x"]]
    assert c_dists == ["*"]


def test_dir_fd_open_avoids_tmp_false_taint_and_tracks_repo_reads_and_writes(
    tmp_path: Path,
) -> None:
    """`os.open(..., dir_fd=...)` resolves via `dir_fd`, not CWD, keeping `supports_dir_fd`."""
    from tests import ci_test_cache

    supports_dir_fd = getattr(os, "supports_dir_fd", None)
    if not (isinstance(supports_dir_fd, set) and os.open in supports_dir_fd):
        pytest.skip("Platform does not support dir_fd on os.open")

    repo = _make_mini_repo(tmp_path)
    fx = repo / "fixtures"
    fx.mkdir(parents=True)
    (fx / "secret.txt").write_text("v1", encoding="utf-8")

    # 1. Clean test using dir_fd-scoped atomic writes inside tmp_path (str, bytes, Path,
    #    and __index__ dir_fd wrapper) must NOT falsely taint as `repo_write:open` and must
    #    preserve exact 1-for-1 `os.supports_dir_fd` membership (no duplicate `"open"`).
    t_tmp_ok = "tests/unit/test_dirfd_tmp_ok.py"
    (repo / t_tmp_ok).write_text(
        "import os\n"
        "from pathlib import Path\n"
        "\n"
        "class _FdBox:\n"
        "    def __init__(self, fd: int) -> None:\n"
        "        self._fd = fd\n"
        "    def __index__(self) -> int:\n"
        "        return self._fd\n"
        "\n"
        "def test_tmp_dirfd_writes(tmp_path):\n"
        "    assert os.open in os.supports_dir_fd\n"
        "    assert sum(1 for fn in os.supports_dir_fd if fn.__name__ == 'open') == 1\n"
        "    assert 'open' not in {fn.__name__ for fn in (os.supports_dir_fd - {os.open})}\n"
        "    dfd = os.open(tmp_path, os.O_RDONLY)\n"
        "    try:\n"
        "        for name in ('cwd.json.deadbeef.tmp', b'.guard-sealed', Path('.lock')):\n"
        "            fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=dfd)\n"
        "            os.write(fd, b'ok')\n"
        "            os.close(fd)\n"
        "        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL\n"
        "        fd = os.open('indexed.tmp', flags, 0o600, dir_fd=_FdBox(dfd))\n"
        "        os.write(fd, b'ok')\n"
        "        os.close(fd)\n"
        "    finally:\n"
        "        os.close(dfd)\n",
        encoding="utf-8",
    )

    # 2. Reading a repo file via dir_fd while chdir'd to tmp_path MUST record the repo dep.
    t_repo_read = "tests/unit/test_dirfd_repo_read.py"
    (repo / t_repo_read).write_text(
        "import os\n"
        "from pathlib import Path\n"
        "\n"
        "def test_repo_read_under_chdir(tmp_path, monkeypatch):\n"
        "    fx = Path(__file__).resolve().parents[2] / 'fixtures'\n"
        "    monkeypatch.chdir(tmp_path)\n"
        "    dfd = os.open(fx, os.O_RDONLY)\n"
        "    try:\n"
        "        fd = os.open('secret.txt', os.O_RDONLY, dir_fd=dfd)\n"
        "        try:\n"
        "            assert os.read(fd, 64) == b'v1'\n"
        "        finally:\n"
        "            os.close(fd)\n"
        "    finally:\n"
        "        os.close(dfd)\n",
        encoding="utf-8",
    )

    # 3. Writing inside repo via dir_fd (including `__index__` dir_fd) while chdir'd to
    #    tmp_path MUST taint via `repo_write:open`.
    t_repo_write = "tests/unit/test_dirfd_repo_write.py"
    (repo / t_repo_write).write_text(
        "import os\n"
        "from pathlib import Path\n"
        "\n"
        "class _FdBox:\n"
        "    def __init__(self, fd: int) -> None:\n"
        "        self._fd = fd\n"
        "    def __index__(self) -> int:\n"
        "        return self._fd\n"
        "\n"
        "def test_repo_write_under_chdir(tmp_path, monkeypatch):\n"
        "    fx = Path(__file__).resolve().parents[2] / 'fixtures'\n"
        "    monkeypatch.chdir(tmp_path)\n"
        "    dfd = os.open(fx, os.O_RDONLY)\n"
        "    try:\n"
        "        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL\n"
        "        fd = os.open('dirty.tmp', flags, 0o600, dir_fd=dfd)\n"
        "        os.close(fd)\n"
        "        os.unlink('dirty.tmp', dir_fd=dfd)\n"
        "        fd2 = os.open('idx_dirty.tmp', flags, 0o600, dir_fd=_FdBox(dfd))\n"
        "        os.close(fd2)\n"
        "        os.unlink('idx_dirty.tmp', dir_fd=dfd)\n"
        "    finally:\n"
        "        os.close(dfd)\n",
        encoding="utf-8",
    )

    # 4. Unresolvable dir_fd (closed fd -> EBADF) MUST fail closed on both read and write opens.
    t_bad_fd = "tests/unit/test_dirfd_unresolved.py"
    (repo / t_bad_fd).write_text(
        "import os\n"
        "import pytest\n"
        "\n"
        "def test_bad_dirfd_fails_closed(tmp_path):\n"
        "    dfd = os.open(tmp_path, os.O_RDONLY)\n"
        "    os.close(dfd)\n"
        "    with pytest.raises(OSError):\n"
        "        os.open('nope.txt', os.O_RDONLY, dir_fd=dfd)\n"
        "    with pytest.raises(OSError):\n"
        "        os.open('nope.tmp', os.O_WRONLY | os.O_CREAT, 0o600, dir_fd=dfd)\n",
        encoding="utf-8",
    )

    frag_dir = tmp_path / "dirfd_frags"
    env = dict(os.environ)
    env["LOP_TEST_CACHE_RECORD_DIR"] = str(frag_dir)
    env["LOP_TEST_CACHE_REPO_ROOT"] = str(repo)
    all_targets = [t_tmp_ok, t_repo_read, t_repo_write, t_bad_fd]
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-o",
            "addopts=",
            "-p",
            "no:cacheprovider",
            "-p",
            "tests.ci_test_cache",
            *all_targets,
        ],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr

    # Verify exact per-file taint reasons directly from the recorded worker fragment.
    frag_files = sorted(frag_dir.glob("fragment-*.json"))
    assert len(frag_files) == 1
    frag_data = json.loads(frag_files[0].read_text(encoding="utf-8"))["files"]
    assert frag_data[t_tmp_ok]["tainted"] is False
    assert frag_data[t_repo_read]["tainted"] is False
    assert "repo_write:open:fixtures/dirty.tmp" in frag_data[t_repo_write]["taint_reasons"]
    assert "repo_write:open:fixtures/idx_dirty.tmp" in frag_data[t_repo_write]["taint_reasons"]
    assert "audit_unresolved_fd:open" in frag_data[t_bad_fd]["taint_reasons"]
    assert "repo_write_unresolved_fd:open" in frag_data[t_bad_fd]["taint_reasons"]

    cache_path = tmp_path / "dirfd_cache.json.gz"
    stats = tc.merge_fragments(repo, cache_path, frag_dir)
    assert stats.cached == 2, stats
    assert stats.skipped_tainted == 2, stats

    res_warm = tc.filter_targets(repo, cache_path, all_targets)
    assert set(res_warm.hits) == {t_tmp_ok, t_repo_read}
    assert set(res_warm.misses) == {t_repo_write, t_bad_fd}

    # Editing fixtures/secret.txt invalidates the dir_fd repo-read test while tmp_ok stays warm.
    (fx / "secret.txt").write_text("v2", encoding="utf-8")
    res_after = tc.filter_targets(repo, cache_path, [t_tmp_ok, t_repo_read])
    assert res_after.hits == (t_tmp_ok,)
    assert res_after.misses == (t_repo_read,)

    # Direct recorder install/uninstall must swap os.open 1-for-1 in os.supports_dir_fd.
    orig_open = os.open
    orig_supports = set(supports_dir_fd)
    rec = ci_test_cache._DependencyRecorder(repo, tmp_path / "rec_dir", "main")
    rec.install()
    try:
        assert os.open is not orig_open
        assert os.open in supports_dir_fd
        assert orig_open not in supports_dir_fd
        assert sum(1 for fn in supports_dir_fd if fn.__name__ == "open") == 1
        assert "open" not in {fn.__name__ for fn in (supports_dir_fd - {os.open})}
    finally:
        rec.uninstall()
    assert os.open is orig_open
    assert supports_dir_fd == orig_supports


def test_runtime_spawn_hardening_catches_forkpty_and_multiprocessing_spawn(tmp_path: Path) -> None:
    """`os.forkpty` and `_posixsubprocess.fork_exec` taint files even when hidden in helpers."""
    if os.name != "posix":
        pytest.skip("POSIX-only forkpty / _posixsubprocess test")

    import _posixsubprocess

    from tests import ci_test_cache

    repo = _make_mini_repo(tmp_path)
    (repo / "local_operator" / "spawn_helpers.py").write_text(
        "import multiprocessing\n"
        "import os\n"
        "import pty\n"
        "\n"
        "def noop_child() -> None:\n"
        "    return None\n"
        "\n"
        "def do_forkpty() -> None:\n"
        "    pid, fd = pty.fork()\n"
        "    if pid == 0:\n"
        "        os._exit(0)\n"
        "    os.close(fd)\n"
        "    os.waitpid(pid, 0)\n"
        "\n"
        "def do_mp_spawn() -> None:\n"
        "    ctx = multiprocessing.get_context('spawn')\n"
        "    proc = ctx.Process(target=noop_child)\n"
        "    proc.start()\n"
        "    proc.join(timeout=15)\n"
        "    assert proc.exitcode == 0\n"
        "\n"
        "def do_mp_forkserver() -> None:\n"
        "    ctx = multiprocessing.get_context('forkserver')\n"
        "    proc = ctx.Process(target=noop_child)\n"
        "    proc.start()\n"
        "    proc.join(timeout=15)\n"
        "    assert proc.exitcode == 0\n",
        encoding="utf-8",
    )
    # None of these test files mention pty.fork or multiprocessing (so _SPAWN_RE does NOT
    # trigger); runtime audit/wrapper hooks MUST catch forkpty, spawn, AND repeated
    # forkserver spawns across separate files in the same worker!
    t_pty = "tests/unit/test_indirect_forkpty.py"
    (repo / t_pty).write_text(
        "from local_operator.spawn_helpers import do_forkpty\n"
        "def test_pty():\n"
        "    do_forkpty()\n",
        encoding="utf-8",
    )
    t_mp = "tests/unit/test_indirect_mp_spawn.py"
    (repo / t_mp).write_text(
        "from local_operator.spawn_helpers import do_mp_spawn\n"
        "def test_mp():\n"
        "    do_mp_spawn()\n",
        encoding="utf-8",
    )
    t_fs1 = "tests/unit/test_indirect_forkserver_1.py"
    (repo / t_fs1).write_text(
        "from local_operator.spawn_helpers import do_mp_forkserver\n"
        "def test_fs1():\n"
        "    do_mp_forkserver()\n",
        encoding="utf-8",
    )
    t_fs2 = "tests/unit/test_indirect_forkserver_2.py"
    (repo / t_fs2).write_text(
        "from local_operator.spawn_helpers import do_mp_forkserver\n"
        "def test_fs2():\n"
        "    do_mp_forkserver()\n",
        encoding="utf-8",
    )
    spawn_targets = [t_pty, t_mp, t_fs1, t_fs2]
    for target in spawn_targets:
        assert tc.static_exclusion_reason(repo, target) is None

    frag_dir = tmp_path / "spawn_frags"
    env = dict(os.environ)
    env["LOP_TEST_CACHE_RECORD_DIR"] = str(frag_dir)
    env["LOP_TEST_CACHE_REPO_ROOT"] = str(repo)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-o",
            "addopts=",
            "-p",
            "no:cacheprovider",
            "-p",
            "tests.ci_test_cache",
            *spawn_targets,
        ],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr

    frag_files = sorted(frag_dir.glob("fragment-*.json"))
    assert len(frag_files) == 1
    frag_data = json.loads(frag_files[0].read_text(encoding="utf-8"))["files"]
    assert "audit:os.forkpty" in frag_data[t_pty]["taint_reasons"]
    assert "audit:_posixsubprocess.fork_exec" in frag_data[t_mp]["taint_reasons"]
    assert "audit:multiprocessing.forkserver" in frag_data[t_fs1]["taint_reasons"]
    assert "audit:multiprocessing.forkserver" in frag_data[t_fs2]["taint_reasons"]

    cache_path = tmp_path / "spawn_cache.json.gz"
    stats = tc.merge_fragments(repo, cache_path, frag_dir)
    assert stats.cached == 0, stats
    assert stats.skipped_tainted == len(spawn_targets), stats
    assert set(tc.filter_targets(repo, cache_path, spawn_targets).misses) == set(spawn_targets)

    # Direct recorder install/uninstall must restore fork_exec & ForkServer.connect_to_new_process.
    import multiprocessing.forkserver as mp_forkserver

    orig_fork_exec = _posixsubprocess.fork_exec
    orig_fs_connect = mp_forkserver.ForkServer.connect_to_new_process
    orig_fs_mod_connect = mp_forkserver.connect_to_new_process
    rec = ci_test_cache._DependencyRecorder(repo, tmp_path / "rec_dir_spawn", "main")
    rec.install()
    try:
        assert _posixsubprocess.fork_exec is not orig_fork_exec
        assert mp_forkserver.ForkServer.connect_to_new_process is not orig_fs_connect
        assert mp_forkserver.connect_to_new_process != orig_fs_mod_connect
    finally:
        rec.uninstall()
    assert _posixsubprocess.fork_exec is orig_fork_exec
    assert mp_forkserver.ForkServer.connect_to_new_process is orig_fs_connect
    assert mp_forkserver.connect_to_new_process == orig_fs_mod_connect


def test_rglob_and_os_walk_cache_soundly_with_dir_hash_kind_and_symlink_tracking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`.rglob(` / `os.walk(` cache via `dir_deps`, covering missing roots & symlink kind flips."""
    repo = _make_mini_repo(tmp_path)
    tree = repo / "fixtures" / "tree"
    (tree / "sub").mkdir(parents=True)
    (tree / "sub" / "a.txt").write_text("alpha", encoding="utf-8")
    (tree / "sibling.txt").write_text("sib1", encoding="utf-8")
    other = repo / "fixtures" / "other"
    other.mkdir(parents=True)
    (other / "target").write_text("hello", encoding="utf-8")
    if os.name == "posix":
        (tree / "ext_link").symlink_to("../other/target")

    # 1. Pure tmp_path .rglob( and os.walk( tests are cacheable and unaffected by repo tree edits.
    t_tmp_walk = "tests/unit/test_tmp_walk.py"
    (repo / t_tmp_walk).write_text(
        "import os\n"
        "def test_tmp_walks(tmp_path):\n"
        "    (tmp_path / 'x.txt').write_text('x', encoding='utf-8')\n"
        "    assert len(list(tmp_path.rglob('*.txt'))) == 1\n"
        "    assert sum(len(fs) for _, _, fs in os.walk(tmp_path)) == 1\n",
        encoding="utf-8",
    )

    # 2. Repo-walking .rglob( test records every traversed repo dir in dir_deps.
    t_repo_walk = "tests/unit/test_repo_rglob.py"
    (repo / t_repo_walk).write_text(
        "from pathlib import Path\n"
        "def test_repo_rglob():\n"
        "    root = Path(__file__).resolve().parents[2] / 'fixtures' / 'tree'\n"
        "    names = sorted(\n"
        "        p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()\n"
        "    )\n"
        "    assert 'sub/a.txt' in names\n",
        encoding="utf-8",
    )

    # 3. Missing-root rglob and os.walk tests MUST bind absent dirs via `<missing>` sentinels
    #    so creating the missing directory invalidates the cache immediately.
    t_missing_rglob = "tests/unit/test_missing_rglob.py"
    (repo / t_missing_rglob).write_text(
        "from pathlib import Path\n"
        "def test_missing_rglob():\n"
        "    root = Path(__file__).resolve().parents[2] / 'fixtures' / 'absent_rglob'\n"
        "    assert list(root.rglob('*.py')) == []\n",
        encoding="utf-8",
    )
    t_missing_walk = "tests/unit/test_missing_walk.py"
    (repo / t_missing_walk).write_text(
        "import os\n"
        "from pathlib import Path\n"
        "def test_missing_walk():\n"
        "    root = Path(__file__).resolve().parents[2] / 'fixtures' / 'absent_walk'\n"
        "    assert list(os.walk(root)) == []\n",
        encoding="utf-8",
    )

    # 4. Manifest/package walks remain statically excluded.
    t_manifest = "tests/unit/test_manifest_walk.py"
    (repo / t_manifest).write_text(
        "def test_m():\n    assert 'walk_packages' != ''\n",
        encoding="utf-8",
    )

    walk_targets = [t_tmp_walk, t_repo_walk, t_missing_rglob, t_missing_walk]
    for target in walk_targets:
        assert tc.static_exclusion_reason(repo, target) is None
    assert tc.static_exclusion_reason(repo, t_manifest) == "repo_walk_or_manifest"

    cache_path = tmp_path / "walk_cache.json.gz"
    rc, stats = _run_pytest_record(repo, walk_targets, cache_path, workers="0")
    assert rc == 0
    assert stats.cached == len(walk_targets), stats
    assert set(tc.filter_targets(repo, cache_path, walk_targets).hits) == set(walk_targets)

    # Creating a previously missing walked directory MUST invalidate only that test.
    absent_rglob = repo / "fixtures" / "absent_rglob"
    absent_rglob.mkdir()
    (absent_rglob / "new.py").write_text("X = 1\n", encoding="utf-8")
    res_mr = tc.filter_targets(repo, cache_path, [t_missing_rglob, t_missing_walk])
    assert res_mr.misses == (t_missing_rglob,)
    assert res_mr.hits == (t_missing_walk,)
    (absent_rglob / "new.py").unlink()
    absent_rglob.rmdir()

    absent_walk = repo / "fixtures" / "absent_walk"
    absent_walk.mkdir()
    res_mw = tc.filter_targets(repo, cache_path, [t_missing_rglob, t_missing_walk])
    assert res_mw.hits == (t_missing_rglob,)
    assert res_mw.misses == (t_missing_walk,)
    absent_walk.rmdir()

    # Creating a regular file where a missing walked dir stood also invalidates (`<not_dir>`).
    absent_walk.write_text("not a dir", encoding="utf-8")
    assert tc.filter_targets(repo, cache_path, [t_missing_walk]).misses == (t_missing_walk,)
    absent_walk.unlink()
    assert tc.filter_targets(repo, cache_path, [t_missing_walk]).hits == (t_missing_walk,)

    # Editing an unopened sibling file's content does NOT spuriously invalidate dir_hash.
    (tree / "sibling.txt").write_text("sib2", encoding="utf-8")
    assert set(tc.filter_targets(repo, cache_path, [t_tmp_walk, t_repo_walk]).hits) == {
        t_tmp_walk,
        t_repo_walk,
    }

    # Adding a new file under a nested traversed subdir invalidates repo_walk only.
    added = tree / "sub" / "b.txt"
    added.write_text("beta", encoding="utf-8")
    res_add = tc.filter_targets(repo, cache_path, [t_tmp_walk, t_repo_walk])
    assert res_add.hits == (t_tmp_walk,)
    assert res_add.misses == (t_repo_walk,)
    added.unlink()

    # Back to clean state -> hit again.
    assert tc.filter_targets(repo, cache_path, [t_repo_walk]).hits == (t_repo_walk,)

    # Swapping a regular file for a directory of the exact same name invalidates dir_hash!
    sib = tree / "sibling.txt"
    sib.unlink()
    sib.mkdir()
    assert tc.filter_targets(repo, cache_path, [t_repo_walk]).misses == (t_repo_walk,)
    sib.rmdir()
    sib.write_text("sib2", encoding="utf-8")
    assert tc.filter_targets(repo, cache_path, [t_repo_walk]).hits == (t_repo_walk,)

    # Symlink target kind flips (file <-> dir <-> dangling) AND target string changes invalidate!
    if os.name == "posix":
        # Flipping fixtures/other/target from file -> directory keeps `readlink()` identical
        # (`../other/target`), yet MUST invalidate `t_repo_walk`!
        target_path = other / "target"
        h_file = tc._RepoHasher(repo).dir_hash("fixtures/tree")
        target_path.unlink()
        target_path.mkdir()
        h_dir = tc._RepoHasher(repo).dir_hash("fixtures/tree")
        assert h_file != h_dir
        assert tc.filter_targets(repo, cache_path, [t_repo_walk]).misses == (t_repo_walk,)
        target_path.rmdir()
        h_dangling = tc._RepoHasher(repo).dir_hash("fixtures/tree")
        assert h_dangling != h_dir
        assert h_dangling != h_file
        target_path.write_text("hello", encoding="utf-8")
        assert tc.filter_targets(repo, cache_path, [t_repo_walk]).hits == (t_repo_walk,)

        # Swapping a regular file for a symlink and changing target string both alter dir_hash.
        sib.unlink()
        sib.symlink_to("sub/a.txt")
        h_link1 = tc._RepoHasher(repo).dir_hash("fixtures/tree")
        assert tc.filter_targets(repo, cache_path, [t_repo_walk]).misses == (t_repo_walk,)
        sib.unlink()
        sib.symlink_to("sub/other.txt")
        h_link2 = tc._RepoHasher(repo).dir_hash("fixtures/tree")
        assert h_link1 != h_link2

        # Unreadable symlink (`os.readlink` raises OSError) MUST fail closed (`dir_hash -> None`).
        with monkeypatch.context() as mp:
            mp.setattr(os, "readlink", lambda _p: (_ for _ in ()).throw(OSError("denied")))
            assert tc._RepoHasher(repo).dir_hash("fixtures/tree") is None
