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
    assert pyright_scope.MAX_SCOPED_FILES == 2000
    repo = _make_repo(tmp_path)
    monkeypatch.setattr(pyright_scope, "MAX_SCOPED_FILES", 2)
    res = pyright_scope.select(
        repo,
        event="pull_request",
        all_changed=["local_operator/alpha.py"],
        existing_py_changed=["local_operator/alpha.py"],
    )
    assert res.mode == "full"


def test_wide_importer_fanout_stays_scoped_up_to_max_scoped_files(tmp_path: Path) -> None:
    """Edits with 1,500 depth-1 importers stay on the scoped path under MAX_SCOPED_FILES=2000."""
    repo = _make_repo(tmp_path)
    for idx in range(1500):
        _write(
            repo,
            f"tests/unit/test_fanout_{idx:04d}.py",
            "from local_operator.alpha import f\n",
        )
    res = pyright_scope.select(
        repo,
        event="pull_request",
        all_changed=["local_operator/alpha.py"],
        existing_py_changed=["local_operator/alpha.py"],
    )
    assert res.mode == "changed", res.reason
    assert len(res.files) == 1503  # alpha + beta + test_alpha + 1500 fanout files


def test_is_excluded_and_discover_project_files_match_pyright_glob_semantics(
    tmp_path: Path,
) -> None:
    """Directory globs with `**/` exclude descendants without false-excluding siblings."""
    repo = _make_repo(tmp_path)
    _write(
        repo,
        "pyproject.toml",
        (
            "[tool.pyright]\n"
            "exclude = [\n"
            '  "**/node_modules",\n'
            '  "**/__pycache__",\n'
            '  "**/.*",\n'
            '  "**/__editable__.*",\n'
            '  "docs",\n'
            '  "benchmarks/osworld_v2_adapter/**/evaluation_examples",\n'
            '  "benchmarks/replay.py",\n'
            "]\n"
        ),
    )
    _write(repo, "docs/tool.py", "X = 1\n")
    _write(repo, "docs_extra/keep.py", "X = 1\n")
    _write(repo, "local_operator/buildwatch.py", "X = 1\n")
    _write(repo, "benchmarks/osworld_v2_adapter/src/evaluation_examples/__init__.py", "")
    _write(repo, "benchmarks/osworld_v2_adapter/evaluation_examples/zero_seg.py", "X = 1\n")
    _write(repo, "benchmarks/osworld_v2_adapter/src/keep.py", "X = 1\n")
    _write(repo, "benchmarks/replay.py", "X = 1\n")
    _write(repo, "local_operator/stub.pyi", "X: int\n")
    _write(repo, ".hidden/skip.py", "X = 1\n")

    discovered = pyright_scope.discover_project_files(repo)
    assert discovered is not None
    assert "docs/tool.py" not in discovered
    assert "benchmarks/osworld_v2_adapter/src/evaluation_examples/__init__.py" not in discovered
    assert "benchmarks/osworld_v2_adapter/evaluation_examples/zero_seg.py" not in discovered
    assert "benchmarks/replay.py" not in discovered
    assert ".hidden/skip.py" not in discovered
    assert "docs_extra/keep.py" in discovered
    assert "local_operator/buildwatch.py" in discovered
    assert "benchmarks/osworld_v2_adapter/src/keep.py" in discovered
    assert "local_operator/stub.pyi" in discovered

    # Explicit `[tool.pyright].include` or `pyrightconfig.json` fails safe to None.
    _write(repo, "pyrightconfig.json", "{}\n")
    assert pyright_scope.discover_project_files(repo) is None
    (repo / "pyrightconfig.json").unlink()
    _write(repo, "pyproject.toml", '[tool.pyright]\ninclude = ["local_operator"]\n')
    assert pyright_scope.discover_project_files(repo) is None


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


def _init_git_repo(repo: Path):
    import subprocess

    env = {
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "t@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "t@example.com",
        "GIT_CONFIG_SYSTEM": "/dev/null",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_TERMINAL_PROMPT": "0",
        "PATH": "/usr/bin:/bin:/opt/homebrew/bin:/usr/local/bin",
    }

    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=repo, env=env, check=True, capture_output=True)

    git("init", "-q")
    git("add", ".")
    git("commit", "-q", "-m", "base")
    return git


def test_deleted_module_selects_importers_and_omits_missing_path(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    git = _init_git_repo(repo)

    git("rm", "-q", "local_operator/alpha.py")
    git("commit", "-q", "-m", "delete alpha")

    res = pyright_scope.select(repo, event="pull_request", base="HEAD~1", head="HEAD")
    assert res.mode == "changed"
    assert "local_operator/alpha.py" not in res.files
    assert set(res.files) == {
        "local_operator/beta.py",
        "tests/unit/test_alpha.py",
    }


def test_deleted_unimported_module_selects_mode_none(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    git = _init_git_repo(repo)

    git("rm", "-q", "local_operator/unrelated.py")
    git("commit", "-q", "-m", "delete unrelated")

    res = pyright_scope.select(repo, event="pull_request", base="HEAD~1", head="HEAD")
    assert res.mode == "none"
    assert res.files == ()


def test_renamed_module_selects_new_path_and_callers_of_old_name(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    git = _init_git_repo(repo)

    git("mv", "local_operator/alpha.py", "local_operator/alpha_v2.py")
    git("commit", "-q", "-m", "rename alpha")

    res = pyright_scope.select(repo, event="pull_request", base="HEAD~1", head="HEAD")
    assert res.mode == "changed"
    assert "local_operator/alpha.py" not in res.files
    assert set(res.files) == {
        "local_operator/alpha_v2.py",
        "local_operator/beta.py",
        "tests/unit/test_alpha.py",
    }


def test_relative_and_multiline_imports_detected(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    _write(repo, "local_operator/pkg/__init__.py", "")
    _write(repo, "local_operator/pkg/store.py", "class Store:\n    pass\n")
    _write(repo, "local_operator/pkg/sibling_from.py", "from .store import Store\n")
    _write(repo, "local_operator/pkg/sibling_dot.py", "from . import store\n")
    _write(
        repo,
        "local_operator/pkg/sub/__init__.py",
        "",
    )
    _write(
        repo,
        "local_operator/pkg/sub/child.py",
        "from .. import (\n    store,\n)\n",
    )
    _write(
        repo,
        "local_operator/multiline_caller.py",
        "from typing import TYPE_CHECKING\n\nif TYPE_CHECKING:\n"
        "    from local_operator.pkg import (\n        store,\n    )\n",
    )

    res = pyright_scope.select(
        repo,
        event="pull_request",
        all_changed=["local_operator/pkg/store.py"],
    )
    assert res.mode == "changed"
    assert {
        "local_operator/pkg/store.py",
        "local_operator/pkg/sibling_from.py",
        "local_operator/pkg/sibling_dot.py",
        "local_operator/pkg/sub/child.py",
        "local_operator/multiline_caller.py",
    } <= set(res.files)


def test_real_repo_team_bridge_store_finds_all_relative_importers() -> None:
    real_repo = Path(__file__).resolve().parents[3]
    res = pyright_scope.select(
        real_repo,
        event="pull_request",
        all_changed=["local_operator/team_bridge/store.py"],
    )
    assert res.mode == "changed"
    for sibling in (
        "ask_issuance.py",
        "authority.py",
        "card_body.py",
        "host.py",
        "pending_turn.py",
        "tool.py",
    ):
        assert f"local_operator/team_bridge/{sibling}" in res.files


def test_invalid_base_commit_and_git_errors_fail_open_fast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    repo = _make_repo(tmp_path)
    _init_git_repo(repo)

    res = pyright_scope.select(
        repo,
        event="pull_request",
        base="deadbeef" * 5,
        head="HEAD",
    )
    assert res.mode == "full"
    assert "unresolvable" in res.reason

    def raise_timeout(*args: object, **kwargs: object) -> object:
        raise subprocess.TimeoutExpired(cmd="git", timeout=1)

    monkeypatch.setattr(pyright_scope.subprocess, "run", raise_timeout)
    res_timeout = pyright_scope.select(repo, event="pull_request", base="HEAD~1", head="HEAD")
    assert res_timeout.mode == "full"

    def raise_oserror(*args: object, **kwargs: object) -> object:
        raise OSError("git missing")

    monkeypatch.setattr(pyright_scope.subprocess, "run", raise_oserror)
    res_os = pyright_scope.select(repo, event="pull_request", base="HEAD~1", head="HEAD")
    assert res_os.mode == "full"


def test_self_modification_of_pyright_scope_falls_back_to_full(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    _write(repo, "scripts/pyright_scope.py", "X = 1\n")
    git = _init_git_repo(repo)
    _write(repo, "scripts/pyright_scope.py", "X = 2\n")
    git("add", "scripts/pyright_scope.py")
    git("commit", "-q", "-m", "edit pyright_scope")

    res = pyright_scope.select(repo, event="pull_request", base="HEAD~1", head="HEAD")
    assert res.mode == "full"
    assert "scripts/pyright_scope.py" in res.reason


def test_fast_import_extractor_matches_full_ast_on_tricky_syntax() -> None:
    """Fast pre-extraction must stay exact on compact/multiline/quoted edge cases."""
    import ast

    source = (
        '"""Fake docstring:\n'
        "import fake_docstring_mod\n"
        "from fake_pkg import fake_item\n"
        '"""\n'
        's = \'"""\'; import semi_mod\n'
        "from .import compact_rel\n"
        "from local_operator.pkg import(a_mod, b_mod)\n"
        "from . import(\n"
        "    nested_rel,\n"
        ")\n"
        "if True:\n"
        "    from ..up_pkg import \\\n"
        "        continued_mod\n"
        "# import commented_out\n"
        "def fn(): import inline_colon_mod\n"
    )
    rel = "local_operator/pkg/sub/mod.py"
    expected = pyright_scope._modules_from_import_nodes(
        list(ast.walk(ast.parse(source))),
        rel=rel,
    )
    actual = pyright_scope.direct_imported_modules(source, rel=rel)
    assert actual == expected
    assert "fake_docstring_mod" not in actual
    assert "commented_out" not in actual
    assert {
        "semi_mod",
        "local_operator.pkg.sub.compact_rel",
        "local_operator.pkg.a_mod",
        "local_operator.pkg.b_mod",
        "local_operator.pkg.sub.nested_rel",
        "local_operator.pkg.up_pkg.continued_mod",
        "inline_colon_mod",
    } <= actual


def test_fast_import_extractor_handles_semicolons_compact_forms_and_pep701() -> None:
    """Wave-1 regressions: semicolon chains, compact relative/star, PEP 701 f-strings."""
    import ast

    cases = [
        # (a) Semicolon-chained imports (top-level, after `:`, and after multiline parens).
        (
            "import alpha_mod; import beta_mod\n"
            "if True: import gamma_mod; import delta_mod\n"
            "from local_operator.pkg import (\n"
            "    eps_mod,\n"
            "); import zeta_mod\n",
            {
                "alpha_mod",
                "beta_mod",
                "gamma_mod",
                "delta_mod",
                "local_operator.pkg.eps_mod",
                "zeta_mod",
            },
        ),
        # (b) Compact relative and star imports without spaces.
        (
            "from.sibling import item_a\n"
            "from..parent_mod import item_b\n"
            "from local_operator.star_pkg import*\n"
            "from.import*\n",
            {
                "local_operator.pkg.sub.sibling",
                "local_operator.pkg.parent_mod",
                "local_operator.star_pkg",
            },
        ),
        # (c) Python 3.12+ PEP 701 f-strings with nested triple quotes and multiline `{...}`.
        (
            'x = f"a {"""\nb\n"""} c"\n'
            "import after_nested_triple\n"
            'y = f"start {\n    1 + 2\n} end"; import after_multiline_fstring\n',
            {"after_nested_triple", "after_multiline_fstring"},
        ),
    ]
    rel = "local_operator/pkg/sub/mod.py"
    for source, required in cases:
        expected = pyright_scope._modules_from_import_nodes(
            list(ast.walk(ast.parse(source))),
            rel=rel,
        )
        actual = pyright_scope.direct_imported_modules(source, rel=rel)
        assert actual == expected, (source, expected, actual)
        assert required <= actual
