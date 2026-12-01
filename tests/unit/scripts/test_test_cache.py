"""Tests proving fail-closed soundness and multi-branch warmth of `scripts/test_cache.py`."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import venv
from pathlib import Path

import pytest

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
