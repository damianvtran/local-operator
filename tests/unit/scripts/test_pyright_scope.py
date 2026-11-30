"""Unit tests for PR-scoped pyright target selection (`scripts/pyright_scope.py`)."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from scripts import pyright_scope


def _write(root: Path, rel: str, content: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(content), encoding="utf-8")


def _make_repo(tmp_path: Path) -> Path:
    _write(
        tmp_path,
        "pyproject.toml",
        """
        [tool.pyright]
        exclude = ["excluded_dir", "**/generated/**"]
        """,
    )
    _write(tmp_path, "local_operator/__init__.py", "")
    _write(tmp_path, "local_operator/alpha.py", "def f() -> int:\n    return 1\n")
    _write(
        tmp_path,
        "local_operator/beta.py",
        "from local_operator.alpha import f\n\ndef g() -> int:\n    return f()\n",
    )
    _write(
        tmp_path,
        "local_operator/gamma.py",
        "from local_operator.beta import g\n\ndef h() -> int:\n    return g()\n",
    )
    _write(tmp_path, "local_operator/unrelated.py", "X = 1\n")
    _write(tmp_path, "excluded_dir/ignored.py", "from local_operator.alpha import f\n")
    _write(
        tmp_path,
        "tests/unit/test_alpha.py",
        "from local_operator.alpha import f\n\ndef test_f():\n    assert f() == 1\n",
    )
    return tmp_path


@pytest.mark.parametrize("event", ["push", "schedule", "workflow_dispatch"])
def test_non_pr_events_always_run_full_pyright(tmp_path: Path, event: str) -> None:
    repo = _make_repo(tmp_path)
    res = pyright_scope.select(repo, event=event)
    assert res.mode == "full"
    assert res.benchmarks_changed is True


@pytest.mark.parametrize(
    "path",
    [
        "pyproject.toml",
        "pyrightconfig.json",
        "uv.lock",
        ".github/workflows/ci.yml",
        "scripts/pyright_scope.py",
        "local_operator/stubs/foo.pyi",
    ],
)
def test_config_workflow_or_stub_change_falls_back_to_full(tmp_path: Path, path: str) -> None:
    repo = _make_repo(tmp_path)
    res = pyright_scope.select(
        repo,
        event="pull_request",
        all_changed=[path],
        existing_py_changed=[],
    )
    assert res.mode == "full"


def test_pr_scopes_to_changed_py_plus_depth1_importers_and_respects_excludes(
    tmp_path: Path,
) -> None:
    repo = _make_repo(tmp_path)
    res = pyright_scope.select(
        repo,
        event="pull_request",
        all_changed=["local_operator/alpha.py"],
        existing_py_changed=["local_operator/alpha.py"],
    )
    assert res.mode == "changed"
    assert res.benchmarks_changed is False
    assert set(res.files) == {
        "local_operator/alpha.py",
        "local_operator/beta.py",
        "tests/unit/test_alpha.py",
    }
    assert "local_operator/gamma.py" not in res.files  # depth-2 not pulled in
    assert "local_operator/unrelated.py" not in res.files
    assert "excluded_dir/ignored.py" not in res.files


def test_non_python_only_diff_selects_mode_none(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    res = pyright_scope.select(
        repo,
        event="pull_request",
        all_changed=["docs/README.md"],
        existing_py_changed=[],
    )
    assert res.mode == "none"
    assert res.files == ()


def test_benchmark_change_sets_benchmarks_changed_flag(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    _write(repo, "benchmarks/harness_cost/test_kit.py", "X = 1\n")
    res = pyright_scope.select(
        repo,
        event="pull_request",
        all_changed=["benchmarks/harness_cost/test_kit.py"],
        existing_py_changed=["benchmarks/harness_cost/test_kit.py"],
    )
    assert res.mode == "changed"
    assert res.benchmarks_changed is True


def test_empty_diff_fails_open_to_full(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    res = pyright_scope.select(repo, event="pull_request", all_changed=[], existing_py_changed=[])
    assert res.mode == "full"


def test_exceeding_max_scoped_files_falls_back_to_full(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _make_repo(tmp_path)
    monkeypatch.setattr(pyright_scope, "MAX_SCOPED_FILES", 2)
    res = pyright_scope.select(
        repo,
        event="pull_request",
        all_changed=["local_operator/alpha.py"],
        existing_py_changed=["local_operator/alpha.py"],
    )
    assert res.mode == "full"


def test_real_git_diff_places_revisions_before_pathspec(tmp_path: Path) -> None:
    """Regression: `git diff --name-only --diff-filter=ACMR base head -- *.py`.

    Putting `-- *.py` before `base head` causes git to treat revision names as
    pathspecs and diff the working tree instead of `base..head`.
    """
    import subprocess

    repo = _make_repo(tmp_path)
    env = {
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "t@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "t@example.com",
        "GIT_CONFIG_SYSTEM": "/dev/null",
        "GIT_TERMINAL_PROMPT": "0",
        "PATH": "/usr/bin:/bin:/opt/homebrew/bin:/usr/local/bin",
    }

    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=repo, env=env, check=True, capture_output=True)

    git("init", "-q")
    git("add", ".")
    git("commit", "-q", "-m", "base")
    _write(repo, "local_operator/alpha.py", "ALPHA = 2\n")
    git("add", "local_operator/alpha.py")
    git("commit", "-q", "-m", "change alpha")
    # Dirty working tree edit to an unrelated module must NOT leak into HEAD~1..HEAD.
    _write(repo, "local_operator/gamma.py", "GAMMA = 99\n")

    res = pyright_scope.select(repo, event="pull_request", base="HEAD~1", head="HEAD")
    assert res.mode == "changed"
    assert set(res.files) == {
        "local_operator/alpha.py",
        "local_operator/beta.py",
        "tests/unit/test_alpha.py",
    }
