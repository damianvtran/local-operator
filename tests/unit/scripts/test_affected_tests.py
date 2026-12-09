"""``scripts/affected_tests.py``: diff -> targeted tests, never the whole tree.

The helper replaced PR CI's full unit matrix with targeted local evidence, so the
properties that matter are the ones that keep that evidence honest: it selects
what a change names or directly imports, it reports what it cannot place
instead of silently widening to ``tests/unit``, it always carries the guard
list, and a large selection is kept and warned about rather than replaced.

Every case builds a small synthetic tree under ``tmp_path``. Git runs with the
system/global config disabled and prompts off (AGENTS.md keychain rule), so no
credential helper or ambient config can reach the result.
"""

from __future__ import annotations

import os
import shutil
import signal
import stat
import subprocess
import sys
import sysconfig
import time
from pathlib import Path
from typing import Any

import pytest

from scripts import affected_tests

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "affected_tests.py"


def _tree(root: Path, files: dict[str, str]) -> Path:
    for rel, body in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
    return root


@pytest.fixture
def tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(affected_tests, "GUARD_TESTS", ("tests/unit/test_guard.py",))
    return _tree(
        tmp_path,
        {
            "local_operator/__init__.py": "",
            "local_operator/alpha.py": "X = 1\n",
            "local_operator/beta.py": "from local_operator import alpha\n",
            "local_operator/tui/__init__.py": "",
            "local_operator/tui/app.tcss": "Screen {}\n",
            "tests/unit/test_guard.py": "def test_g(): pass\n",
            "tests/unit/test_alpha.py": "def test_a(): pass\n",
            "tests/unit/test_alpha_more.py": "def test_a2(): pass\n",
            "tests/unit/test_alphabet.py": "def test_not_alpha(): pass\n",
            "tests/unit/pkg/conftest.py": "",
            "tests/unit/pkg/test_direct.py": "from local_operator.alpha import X\n",
            "tests/unit/pkg/test_transitive.py": "import local_operator.beta\n",
            "tests/unit/pkg/test_relative.py": "from .helpers import thing\n",
            "tests/unit/pkg/helpers.py": "thing = 1\n",
            "tests/unit/tui/test_widget.py": "def test_w(): pass\n",
        },
    )


def test_name_and_direct_import_select_but_transitive_does_not(tree: Path) -> None:
    sel = affected_tests.select(tree, ["local_operator/alpha.py"])
    assert "tests/unit/test_alpha.py" in sel.targets
    assert "tests/unit/test_alpha_more.py" in sel.targets
    assert (
        "tests/unit/test_alphabet.py" not in sel.targets
    ), "stem match must stop at a word boundary"
    assert "tests/unit/pkg/test_direct.py" in sel.targets
    # Depth 1 by design: the transitive closure through hub modules is the
    # whole-tree run this helper replaces.
    assert "tests/unit/pkg/test_transitive.py" not in sel.targets
    assert sel.reasons["tests/unit/pkg/test_direct.py"] == "imports local_operator.alpha"


def test_relative_import_in_a_test_resolves(tree: Path) -> None:
    sel = affected_tests.select(tree, ["tests/unit/pkg/helpers.py"])
    assert "tests/unit/pkg/test_relative.py" in sel.targets


def test_changed_and_deleted_test_files(tree: Path) -> None:
    sel = affected_tests.select(tree, ["tests/unit/tui/test_widget.py", "tests/unit/test_gone.py"])
    assert "tests/unit/tui/test_widget.py" in sel.targets
    assert "tests/unit/test_gone.py" not in sel.targets
    assert not sel.unplaced, "a deleted test is a placed change, not an unknown one"


def test_unplaced_path_takes_nearest_directory_never_the_whole_tree(tree: Path) -> None:
    sel = affected_tests.select(
        tree, ["local_operator/tui/app.tcss", "docs/notes.md", "tests/unit/conftest.py"]
    )
    assert "tests/unit/tui" in sel.targets
    assert "tests/unit" not in sel.targets and "tests" not in sel.targets
    assert sel.unplaced == ("docs/notes.md",)
    assert sel.wide == ("tests/unit/conftest.py",), "a root conftest is WIDE, not unplaced"


def test_conftest_selects_its_directory(tree: Path) -> None:
    sel = affected_tests.select(tree, ["tests/unit/pkg/conftest.py"])
    assert "tests/unit/pkg" in sel.targets


def test_guards_always_ride_along_unless_opted_out(tree: Path) -> None:
    assert "tests/unit/test_guard.py" in affected_tests.select(tree, ["docs/notes.md"]).targets
    assert affected_tests.select(tree, ["docs/notes.md"], include_guards=False).targets == ()


def test_large_selection_is_kept_and_warned(tree: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(affected_tests, "WARN_SELECTION_FILES", 1)
    sel = affected_tests.select(tree, ["local_operator/alpha.py"])
    assert len(sel.targets) > 1, "the selection must be kept, not replaced"
    assert sel.warnings and "narrow it by" in sel.warnings[0]


def test_parse_counts_reads_the_final_summary() -> None:
    out = "..F\n=== 1 failed, 2 passed, 1 error in 3.20s ===\n"
    assert affected_tests.parse_counts(out) == {"failed": 1, "passed": 2, "error": 1}
    assert affected_tests.parse_counts("4 passed in 0.1s\n") == {"passed": 4}
    assert affected_tests.parse_counts("no summary\n") == {}


def test_evidence_markdown_shape(tree: Path) -> None:
    sel = affected_tests.select(tree, ["local_operator/alpha.py", "docs/notes.md"])
    md = affected_tests.evidence_markdown(
        base="a" * 40,
        head="b" * 40 + "+worktree",
        selection=sel,
        command=["pytest", "-q", "tests/unit/test_alpha.py"],
        rc=0,
        counts={"passed": 3},
        wall=1.25,
    )
    assert md.startswith("## Targeted test evidence\n")
    assert f"`{'a' * 12}..{'b' * 12}+worktree`" in md
    assert "**PASS** — 3 passed" in md and "1.2 s" in md
    assert "1 unplaced: `docs/notes.md`" in md
    assert "pytest -q tests/unit/test_alpha.py" in md
    # Q3 on #3592: explicit paths still name the commit they were selected at.
    explicit = affected_tests.evidence_markdown(
        base=affected_tests.EXPLICIT,
        head="c" * 40,
        selection=sel,
        command=["pytest"],
        rc=0,
        counts={},
        wall=0.0,
    )
    assert f"- range: explicit paths at `{'c' * 12}`" in explicit


def _env(tmp_path: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "CMUX_"))}
    env.update(
        HOME=str(tmp_path / "home"),
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_SYSTEM="/dev/null",
        GIT_CONFIG_GLOBAL="/dev/null",
        GIT_TERMINAL_PROMPT="0",
        GIT_AUTHOR_NAME="t",
        GIT_AUTHOR_EMAIL="t@example.invalid",
        GIT_COMMITTER_NAME="t",
        GIT_COMMITTER_EMAIL="t@example.invalid",
    )
    return env


def test_cli_since_runs_and_prints_evidence(tmp_path: Path) -> None:
    """The real path: git diff since a base, run through run_bounded, evidence."""
    root = _tree(
        tmp_path / "repo",
        {
            ".gitignore": ".venv/\n",
            "local_operator/__init__.py": "",
            "local_operator/alpha.py": "X = 1\n",
            "tests/unit/test_alpha.py": (
                "from local_operator.alpha import X\n\ndef test_x():\n    assert X == 2\n"
            ),
            "tests/unit/test_other.py": "def test_never_selected():\n    raise AssertionError\n",
        },
    )
    env = _env(tmp_path)

    def git(*argv: str) -> None:
        subprocess.run(["git", *argv], cwd=root, env=env, check=True, capture_output=True)

    git("init", "-q", "-b", "main")
    git("add", "-A")
    git("commit", "-qm", "base")
    (root / "local_operator/alpha.py").write_text("X = 2\n")
    _venv(root / ".venv", root)

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--root",
            str(root),
            "--since",
            "HEAD",
            "--no-guards",
            "--evidence",
        ],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "## Targeted test evidence" in result.stdout
    assert "**PASS** — 1 passed" in result.stdout
    assert "tests/unit/test_alpha.py" in result.stdout
    assert "test_other.py" not in result.stdout + result.stderr
    assert "- changed paths: 1" in result.stdout


def test_cli_guards_prints_the_list() -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--guards"],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    assert tuple(result.stdout.split()) == affected_tests.GUARD_TESTS


def test_data_as_text_selects_tests_that_name_the_file(tree: Path) -> None:
    """Escape class DATA-AS-TEXT: a test reads a seed/guide as data, imports nothing."""
    _tree(
        tree,
        {
            "local_operator/agent_seeds/coder.md": "# coder\n",
            "local_operator/guides/delivery/GUIDE.md": "# guide\n",
            "tests/unit/test_seeds.py": 'SEEDS = ROOT / "agent_seeds"\n',
            "tests/unit/test_guides.py": 'paths = ROOT.glob("guides/*/GUIDE.md")\n',
            "tests/unit/test_by_path.py": 'P = "local_operator/agent_seeds/coder.md"\n',
            "tests/unit/test_unrelated.py": 'X = "GUIDE.mdx agent_seedsx"\n',
            # Cited in a docstring/comment only: not a reader of the file.
            "tests/unit/test_cites.py": (
                '"""See local_operator/agent_seeds/coder.md and GUIDE.md."""\n'
                "# agent_seeds/coder.md\n"
            ),
        },
    )
    seeds = affected_tests.select(tree, ["local_operator/agent_seeds/coder.md"])
    assert "tests/unit/test_seeds.py" in seeds.targets
    assert "tests/unit/test_by_path.py" in seeds.targets
    guide = affected_tests.select(tree, ["local_operator/guides/delivery/GUIDE.md"])
    assert "tests/unit/test_guides.py" in guide.targets
    assert "tests/unit/test_unrelated.py" not in seeds.targets + guide.targets
    assert "tests/unit/test_cites.py" not in seeds.targets + guide.targets


def test_name_match_is_scoped_to_the_mirroring_directory(tree: Path) -> None:
    """R1/Q1 on #3592: a generic stem must not pull same-named tests tree-wide."""
    _tree(
        tree,
        {
            "local_operator/tunnels/__init__.py": "",
            "local_operator/tunnels/cli.py": "",
            "local_operator/team_bridge/__init__.py": "",
            "local_operator/team_bridge/store.py": "",
            "tests/unit/tunnels/test_cli.py": "",
            "tests/unit/tunnels/sub/test_cli_more.py": "",
            "tests/unit/test_tunnels_cli.py": "",
            "tests/unit/i18n/test_cli_catalogue.py": "",
            "tests/unit/i18n/test_tunnels_cli_copy.py": "",
            "tests/unit/test_cli.py": "",
            # Names the TOP-LEVEL cli.py by path: not a reader of tunnels/cli.py.
            "tests/unit/asks/test_wake_row.py": 'P = "local_operator/cli.py"\n',
            "tests/unit/team_bridge/test_store.py": "",
            "tests/unit/analytics/test_store.py": "",
            "tests/unit/test_tunnels.py": "",
            "tests/unit/tunnels/test_tunnels_init.py": "",
        },
    )
    cli = affected_tests.select(tree, ["local_operator/tunnels/cli.py"], include_guards=False)
    assert set(cli.targets) == {
        "tests/unit/tunnels/test_cli.py",
        "tests/unit/tunnels/sub/test_cli_more.py",
        "tests/unit/test_tunnels_cli.py",
        "tests/unit/i18n/test_tunnels_cli_copy.py",
    }, cli.reasons
    store = affected_tests.select(
        tree, ["local_operator/team_bridge/store.py"], include_guards=False
    )
    assert set(store.targets) == {"tests/unit/team_bridge/test_store.py"}, store.reasons
    # A top-level module mirrors tests/unit itself: only that directory's files.
    top = affected_tests.select(tree, ["local_operator/alpha.py"], include_guards=False)
    assert "tests/unit/test_alpha.py" in top.targets
    root_cli = affected_tests.select(tree, ["local_operator/cli.py"], include_guards=False)
    assert "tests/unit/test_cli.py" in root_cli.targets
    assert "tests/unit/i18n/test_cli_catalogue.py" not in root_cli.targets
    assert "tests/unit/asks/test_wake_row.py" in root_cli.targets, "full path still matches"
    # A package __init__ is tested beside the package and inside it.
    init = affected_tests.select(tree, ["local_operator/tunnels/__init__.py"], include_guards=False)
    assert {"tests/unit/test_tunnels.py", "tests/unit/tunnels/test_tunnels_init.py"} <= set(
        init.targets
    )


def test_dotted_module_name_in_a_literal_selects(tree: Path) -> None:
    _tree(tree, {"tests/unit/pkg/test_patch.py": 'T = "local_operator.alpha.X"\n'})
    sel = affected_tests.select(tree, ["local_operator/alpha.py"], include_guards=False)
    assert (
        sel.reasons["tests/unit/pkg/test_patch.py"] == "names local_operator/alpha.py in its source"
    )
    near = affected_tests.select(tree, ["local_operator/beta.py"], include_guards=False)
    assert "tests/unit/pkg/test_patch.py" not in near.targets


def test_parent_folder_needs_a_path_shaped_literal(tree: Path) -> None:
    """Q2 on #3592: the parent of `i18n/audit-history/hi/x.json` is `hi`."""
    _tree(
        tree,
        {
            "i18n/audit-history/hi/wire.settings.json": "{}\n",
            "tests/unit/i18n/test_audit_history.py": 'P = "i18n/audit-history/hi/"\n',
            "tests/unit/test_greets.py": 'MSG = "hi"\nOTHER = "say hi/bye"\n',
            "tests/unit/test_hi_dir.py": 'D = ROOT / "locale/hi"\n',
            # A slash command, not a path.
            "tests/unit/test_slash.py": 'CMD = "/hi"\n',
            # Same basename, another catalogue: not a reader of the ledger shard.
            "tests/unit/i18n/test_messages.py": 'P = root / "en" / "wire.settings.json"\n',
            "local_operator/guides/team-bridge/GUIDE.md": "# guide\n",
            "tests/unit/test_setup.py": 'G = ROOT / "guides" / "team-bridge"\nT = G / "GUIDE.md"\n',
        },
    )
    sel = affected_tests.select(
        tree, ["i18n/audit-history/hi/wire.settings.json"], include_guards=False
    )
    for spurious in (
        "tests/unit/test_greets.py",
        "tests/unit/test_slash.py",
        "tests/unit/i18n/test_messages.py",
    ):
        assert spurious not in sel.targets, sel.reasons
    guide = affected_tests.select(
        tree, ["local_operator/guides/team-bridge/GUIDE.md"], include_guards=False
    )
    assert "tests/unit/test_setup.py" in guide.targets, "a compound parent as a whole literal"
    _tree(tree, {"tests/unit/test_sibling.py": 'P = "/guides/browser/GUIDE.md"\n'})
    other = affected_tests.select(
        tree, ["local_operator/guides/delivery/GUIDE.md"], include_guards=False
    )
    assert "tests/unit/test_sibling.py" not in other.targets, "a sibling guide's path"
    # A whole `"GUIDE.md"` literal reads every guide, inside the mirror scope only.
    _tree(
        tree,
        {
            "tests/unit/guides/test_all_guides.py": 'BODY = base / "GUIDE.md"\n',
            "tests/unit/other/test_one_guide.py": 'BODY = base / "GUIDE.md"\n',
        },
    )
    every = affected_tests.select(
        tree, ["local_operator/guides/delivery/GUIDE.md"], include_guards=False
    )
    assert "tests/unit/guides/test_all_guides.py" in every.targets
    assert "tests/unit/other/test_one_guide.py" not in every.targets
    assert "tests/unit/i18n/test_audit_history.py" in sel.targets
    # A `/`-bounded segment inside a path literal is still a reader.
    assert "tests/unit/test_hi_dir.py" in sel.targets


def test_infra_paths_print_wide_and_never_select_the_tree(tree: Path) -> None:
    """Escape class INFRA: conftest/run_bounded/ci_scope/plugins reach every test."""
    sel = affected_tests.select(
        tree,
        [
            "conftest.py",
            "tests/unit/conftest.py",
            "scripts/run_bounded.py",
            "tests/unit/pkg/conftest.py",
        ],
    )
    assert set(sel.wide) == {
        "conftest.py",
        "tests/unit/conftest.py",
        "scripts/run_bounded.py",
        "tests/unit/pkg/conftest.py",
    }
    assert "tests/unit" not in sel.targets and "tests" not in sel.targets
    assert "tests/unit/pkg" in sel.targets, "a nested conftest still selects its own directory"
    line = affected_tests.wide_directive(sel.wide)
    assert line.startswith("WIDE: infra change")
    assert "gh workflow run full-suite.yml --ref" in line
    assert affected_tests.select(tree, ["local_operator/alpha.py"]).wide == ()


# --- worker cap and --chunk (shared-host memory guard, 2026-11-08) ----------
#
# A 109-target selection under addopts' `-n auto` was SIGKILLed four times by
# the host memory guard, so `--run`/`--evidence` now pass an explicit, narrow
# `-n`. These cases pin the argv the helper builds and the chunk aggregation
# with an injected runner: none of them fans out a real pytest subprocess.


@pytest.mark.parametrize(
    ("targets", "cpus", "expected"),
    [
        (1, 14, 0),
        (3, 14, 0),  # SERIAL_TARGETS boundary: in-process
        (4, 14, 4),
        (109, 14, 4),  # the measured selection: capped at 4, not -n auto
        (109, 2, 2),  # never more workers than cores
        (5, 14, 4),
    ],
)
def test_default_worker_cap(targets: int, cpus: int, expected: int) -> None:
    workers, reason = affected_tests.resolve_workers(targets, env={}, cpu_count=cpus)
    assert workers == expected
    assert reason.startswith("default")


def test_worker_override_precedence() -> None:
    env = {affected_tests.WORKERS_ENV: "2"}
    assert affected_tests.resolve_workers(109, override=1, env=env, cpu_count=14) == (
        1,
        "--workers",
    )
    assert affected_tests.resolve_workers(109, env=env, cpu_count=14) == (
        2,
        "$LOP_AFFECTED_WORKERS",
    )
    # The env var may widen past the default cap: it is an explicit choice.
    assert (
        affected_tests.resolve_workers(1, env={"LOP_AFFECTED_WORKERS": "6"}, cpu_count=14)[0] == 6
    )
    # A typo never silently re-widens to `-n auto`: the cap applies, and says why.
    workers, reason = affected_tests.resolve_workers(
        109, env={"LOP_AFFECTED_WORKERS": "lots"}, cpu_count=14
    )
    assert workers == 4 and "ignored non-integer" in reason
    assert affected_tests.resolve_workers(9, override=-3, env={}, cpu_count=14)[0] == 0


def test_pytest_command_places_explicit_width_before_targets() -> None:
    argv = affected_tests.pytest_command(["tests/unit/a.py"], "py", 4)
    assert argv[-4:] == ["-q", "-n", "4", "tests/unit/a.py"]
    assert affected_tests.pytest_command(["t"], "py", 0)[-3:] == ["-n", "0", "t"]
    # Listing-only path leaves addopts in charge.
    assert "-n" not in affected_tests.pytest_command(["t"], "py")


def test_run_chunked_sums_counts_and_names_failures() -> None:
    outputs = {
        "a.py": (0, "3 passed in 0.1s\n"),
        "b.py": (1, "1 failed, 2 passed in 0.2s\n"),
        "c.py": (5, "1 deselected in 0.0s\n"),  # all deselected: not a failure
        "d.py": (0, "1 passed, 1 skipped in 0.1s\n"),
    }
    calls: list[str] = []

    def run_one(target: str) -> tuple[int, str]:
        calls.append(target)
        return outputs[target]

    result = affected_tests.run_chunked(list(outputs), run_one)
    assert calls == list(outputs)  # serial, in selection order, one each
    assert result.rc == 1 and result.failed == ["b.py"]
    assert result.invocations == 4
    assert result.counts == {"passed": 6, "failed": 1, "skipped": 1, "deselected": 1}
    # rc 5 only when EVERY chunk collected nothing.
    assert affected_tests.run_chunked(["x", "y"], lambda t: (5, "")).rc == 5
    assert affected_tests.run_chunked(["x", "y"], lambda t: (5 if t == "x" else 0, "")).rc == 0


def test_evidence_markdown_says_chunked_and_workers(tree: Path) -> None:
    sel = affected_tests.select(tree, ["local_operator/alpha.py"])
    chunked = affected_tests.ChunkedResult(
        rc=1, counts={"passed": 2, "failed": 1}, invocations=3, failed=["tests/unit/test_alpha.py"]
    )
    md = affected_tests.evidence_markdown(
        base="a" * 40,
        head="b" * 40,
        selection=sel,
        command=["pytest", "-q", "-n", "0", "<target>"],
        rc=1,
        counts=chunked.counts,
        wall=2.0,
        workers=(0, "default: <= 3 targets run in-process"),
        chunked=chunked,
    )
    assert "- workers: `-n 0` (default: <= 3 targets run in-process)" in md
    assert "**chunked** — 3 serial pytest invocations" in md
    assert "- failing targets: `tests/unit/test_alpha.py`" in md
    assert "**FAIL (rc=1)** — 1 failed, 2 passed" in md


class _FakePopen:
    """Records the argv main() launches; prints a canned pytest summary."""

    launched: list[list[str]] = []
    envs: list[dict[str, str]] = []
    # (exists, mode) of the child's TMPDIR at launch time: it must be a live
    # private dir while the child runs, and gone once main() returns.
    tmp_seen: list[tuple[bool, int]] = []

    def __init__(self, argv: list[str], **kwargs: object) -> None:
        type(self).launched.append(list(argv))
        raw = kwargs.get("env")
        env: dict[str, str] = dict(raw) if isinstance(raw, dict) else {}
        type(self).envs.append(env)
        tmp = env.get("TMPDIR", "")
        exists = bool(tmp) and os.path.isdir(tmp)
        type(self).tmp_seen.append((exists, os.stat(tmp).st_mode & 0o777 if exists else 0))
        self.stdout = iter(["1 passed in 0.0s\n"])

    def wait(self) -> int:
        return 0


def _main_argv(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], *extra: str
) -> tuple[list[list[str]], str]:
    launched, out, _ = _main_run(tree, monkeypatch, capsys, *extra)
    return launched, out


def _main_run(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], *extra: str
) -> tuple[list[list[str]], str, str]:
    _FakePopen.launched = []
    _FakePopen.envs = []
    _FakePopen.tmp_seen = []
    # Popen is the module-global one, so git must not run under the fake:
    # pin the head identity instead of letting `_head_identity` shell out.
    monkeypatch.setattr(affected_tests, "_head_identity", lambda root: "c" * 40)
    # The same goes for the interpreter probe (real-path tested below).
    monkeypatch.setattr(affected_tests, "check_interpreter", lambda chosen, root, env: [])
    monkeypatch.delenv("TEST_PYTHON", raising=False)
    monkeypatch.setattr(affected_tests.subprocess, "Popen", _FakePopen)
    monkeypatch.setattr(affected_tests.os, "cpu_count", lambda: 14)
    monkeypatch.delenv(affected_tests.WORKERS_ENV, raising=False)
    paths = [
        "tests/unit/test_alpha.py",
        "tests/unit/test_alpha_more.py",
        "tests/unit/test_alphabet.py",
        "tests/unit/tui/test_widget.py",
        "tests/unit/test_guard.py",
    ]
    rc = affected_tests.main(["--root", str(tree), "--evidence", *paths, *extra])
    assert rc == 0
    captured = capsys.readouterr()
    return _FakePopen.launched, captured.out, captured.err


def _width(argv: list[str]) -> str:
    inner = argv[argv.index("--") + 1 :]
    return inner[inner.index("-n") + 1]


def test_main_evidence_runs_capped(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    launched, out = _main_argv(tree, monkeypatch, capsys)
    assert len(launched) == 1 and _width(launched[0]) == "4"
    assert "- workers: `-n 4` (default cap: min(4, 14 cpus, 5 targets))" in out
    assert "chunked" not in out

    monkeypatch.setenv(affected_tests.WORKERS_ENV, "2")
    _FakePopen.launched = []
    affected_tests.main(["--root", str(tree), "--evidence", "tests/unit/test_alpha.py"])
    assert _width(_FakePopen.launched[0]) == "2"


def test_main_chunk_runs_one_invocation_per_target(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    launched, out = _main_argv(tree, monkeypatch, capsys, "--chunk")
    assert len(launched) == 5
    assert all(_width(argv) == "0" for argv in launched)
    assert sorted(argv[-1] for argv in launched) == sorted(
        [
            "tests/unit/test_alpha.py",
            "tests/unit/test_alpha_more.py",
            "tests/unit/test_alphabet.py",
            "tests/unit/tui/test_widget.py",
            "tests/unit/test_guard.py",
        ]
    )
    assert "**chunked** — 5 serial pytest invocations" in out
    assert "**PASS** — 5 passed" in out

    launched, _ = _main_argv(tree, monkeypatch, capsys, "--chunk", "--workers", "2")
    assert len(launched) == 5 and all(_width(argv) == "2" for argv in launched)


# --- the child's TMPDIR ------------------------------------------------------
#
# A confined shell's TMPDIR is `<session root>/tmp`; under it pytest's tmp_path
# socket paths run ~145 bytes against the ~103-byte AF_UNIX limit. 100 bytes
# stands in for that inherited value in every case below.


def _long_tmpdir(base: Path) -> Path:
    """An existing directory whose path is at least 100 bytes."""
    pad = max(1, 100 - len(os.fsencode(str(base))) - 1)
    path = base / ("t" * pad)
    path.mkdir(parents=True)
    assert len(os.fsencode(str(path))) >= 100
    return path


def test_child_gets_a_short_private_tmpdir_that_is_removed_afterwards(
    tree: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    if not os.access("/tmp", os.W_OK):
        pytest.skip("/tmp is not writable here (covered by the warning case)")
    long_tmp = _long_tmpdir(tmp_path / "inherited")
    for name in ("TMPDIR", "TMP", "TEMP"):
        monkeypatch.setenv(name, str(long_tmp))
    _, out, _ = _main_run(tree, monkeypatch, capsys)
    env = _FakePopen.envs[0]
    child_tmp = env["TMPDIR"]
    assert child_tmp.startswith("/tmp/lt-")
    assert len(os.fsencode(child_tmp)) < 20
    assert env["TMP"] == env["TEMP"] == child_tmp
    # Live and 0700 while the child ran; gone once main() returned.
    assert _FakePopen.tmp_seen[0] == (True, 0o700)
    assert not os.path.exists(child_tmp)
    assert f"- TMPDIR: private `{child_tmp}` ({len(child_tmp)} bytes, mode 0700), removed" in out


def test_child_tmpdir_is_removed_even_when_the_run_raises(
    tree: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    if not os.access("/tmp", os.W_OK):
        pytest.skip("/tmp is not writable here")
    seen: list[str] = []

    class _Interrupted(_FakePopen):
        def __init__(self, argv: list[str], **kwargs: object) -> None:
            raw = kwargs.get("env")
            seen.append(raw["TMPDIR"] if isinstance(raw, dict) else "")
            raise KeyboardInterrupt

    monkeypatch.setattr(affected_tests, "_head_identity", lambda root: "c" * 40)
    monkeypatch.setattr(affected_tests, "check_interpreter", lambda *a: [])
    monkeypatch.delenv("TEST_PYTHON", raising=False)
    monkeypatch.setattr(affected_tests.subprocess, "Popen", _Interrupted)
    with pytest.raises(KeyboardInterrupt):
        affected_tests.main(["--root", str(tree), "--run", "tests/unit/test_alpha.py"])
    assert seen and seen[0].startswith("/tmp/lt-")
    assert not os.path.exists(seen[0])


def test_unwritable_tmp_parent_warns_with_the_byte_length(
    tree: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    if os.geteuid() == 0:
        pytest.skip("root writes through a 0500 directory")
    long_tmp = _long_tmpdir(tmp_path / "inherited")
    monkeypatch.setenv("TMPDIR", str(long_tmp))
    locked = tmp_path / "locked"
    locked.mkdir(mode=0o500)
    monkeypatch.setattr(affected_tests, "SHORT_TMP_PARENT", str(locked), raising=False)
    try:
        _, out, err = _main_run(tree, monkeypatch, capsys)
    finally:
        locked.chmod(0o700)
    size = len(os.fsencode(str(long_tmp)))
    assert "WARNING: cannot create a private temp dir under" in err
    assert f"({size} bytes)" in err
    # Nothing was created, so the child keeps (and the evidence names) the
    # inherited path, and it is never removed: it is not ours.
    assert _FakePopen.envs[0]["TMPDIR"] == str(long_tmp)
    assert long_tmp.is_dir()
    assert f"- TMPDIR: inherited `{long_tmp}` ({size} bytes)" in out
    assert list(locked.iterdir()) == []


def test_real_run_binds_a_tmp_path_socket_under_a_long_inherited_tmpdir(tmp_path: Path) -> None:
    """The reproduction, on the real path: with a 100-byte inherited TMPDIR a
    tmp_path AF_UNIX bind fails with "AF_UNIX path too long" (it did before
    the private dir); through the private /tmp/lt-* dir it binds."""
    if not os.access("/tmp", os.W_OK):
        pytest.skip("/tmp is not writable here")
    root = _tree(
        tmp_path / "repo",
        {
            "local_operator/__init__.py": "",
            "tests/unit/test_sock.py": (
                "import socket\n\n"
                "def test_bind(tmp_path):\n"
                "    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\n"
                "    try:\n"
                "        sock.bind(str(tmp_path / 'broker-control.sock'))\n"
                "    finally:\n"
                "        sock.close()\n"
            ),
        },
    )
    _venv(root / ".venv", root)
    long_tmp = _long_tmpdir(tmp_path / "inherited")
    env = _env(tmp_path)
    env.pop("TEST_PYTHON", None)
    env.update(TMPDIR=str(long_tmp), TMP=str(long_tmp), TEMP=str(long_tmp))
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--root",
            str(root),
            "--no-guards",
            "--evidence",
            "tests/unit/test_sock.py",
        ],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert "AF_UNIX path too long" not in result.stdout + result.stderr
    assert result.returncode == 0, result.stdout + result.stderr
    assert "**PASS** — 1 passed" in result.stdout
    assert "- TMPDIR: private `/tmp/lt-" in result.stdout
    assert ", removed" in result.stdout


# --- the child's interpreter -------------------------------------------------
#
# The stand-in for "a checkout's own venv" is a REAL venv (stdlib `venv`, no
# pip) holding a path-based editable install of the checkout (`.pth`, the form
# uv/hatchling write) plus this interpreter's site-packages for pytest/xdist.
# No PYTHONPATH anywhere: the script's `-P` probe and the child see exactly what
# a product child would.


def _venv(path: Path, *sources: Path, deps: bool = True) -> Path:
    subprocess.run(
        [sys.executable, "-m", "venv", "--without-pip", str(path)],
        check=True,
        capture_output=True,
        timeout=120,
    )
    python = path / "bin" / "python"
    site = subprocess.run(
        [str(python), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout.strip()
    if sources:
        Path(site, "_editable_local_operator.pth").write_text(
            "".join(f"{source.resolve()}\n" for source in sources)
        )
    if deps:
        Path(site, "zz_test_deps.pth").write_text(sysconfig.get_paths()["purelib"] + "\n")
    return python


def _git(root: Path, env: dict[str, str], *argv: str) -> None:
    subprocess.run(["git", *argv], cwd=root, env=env, check=True, capture_output=True)


_PYPROJECT = '[project]\nname = "local-operator"\nrequires-python = ">=3.12"\n'


def _script(
    root: Path, env: dict[str, str], *extra: str, timeout: int = 300
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--root", str(root), "--no-guards", *extra],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _primary_with_worktree(tmp_path: Path) -> tuple[Path, Path, dict[str, str]]:
    """A primary checkout WITH its own real venv and a `.worktrees/wt`
    WITHOUT one — the layout the borrowing fallback used to paper over."""
    primary = _tree(
        tmp_path / "primary",
        {
            ".gitignore": ".venv/\n.worktrees/\n",
            "pyproject.toml": _PYPROJECT,
            "local_operator/__init__.py": "",
            "tests/unit/test_alpha.py": "def test_a():\n    assert True\n",
        },
    )
    env = _env(tmp_path)
    env.pop("TEST_PYTHON", None)
    _git(primary, env, "init", "-q", "-b", "main")
    _git(primary, env, "add", "-A")
    _git(primary, env, "commit", "-qm", "base")
    _git(primary, env, "worktree", "add", "-q", str(primary / ".worktrees" / "wt"))
    _venv(primary / ".venv", primary)
    return primary, primary / ".worktrees" / "wt", env


def _setup_line(stderr: str) -> str:
    return next(line.strip() for line in stderr.splitlines() if line.strip().startswith("cd "))


def test_a_worktree_without_its_own_venv_is_refused_never_borrows(tmp_path: Path) -> None:
    """Replaces the old fallback test: the primary's venv is never used."""
    primary, worktree, env = _primary_with_worktree(tmp_path)
    result = _script(worktree, env, "--evidence", "tests/unit/test_alpha.py")
    assert result.returncode == 2, result.stdout + result.stderr
    assert "## Targeted test evidence" not in result.stdout
    assert "passed" not in result.stdout + result.stderr
    assert ".venv/bin/python does not exist" in result.stderr
    assert str(primary / ".venv") not in result.stderr
    assert _setup_line(result.stderr) == (
        f"cd {worktree} && uv venv --python 3.12 .venv && "
        'uv pip install -e ".[all,dev]" --python .venv/bin/python'
    )
    assert "warm uv cache" in result.stderr

    # Naming the primary's venv explicitly is refused too: it imports the
    # primary's local_operator, which is exactly what a real child would run.
    env["TEST_PYTHON"] = str(primary / ".venv" / "bin" / "python")
    named = _script(worktree, env, "--evidence", "tests/unit/test_alpha.py")
    assert named.returncode == 2, named.stdout + named.stderr
    assert f"from {primary / 'local_operator' / '__init__.py'}" in named.stderr
    assert "passed" not in named.stdout + named.stderr

    # Its own venv, installed from itself, runs — and the evidence says so.
    _venv(worktree / ".venv", worktree)
    env.pop("TEST_PYTHON")
    own = _script(worktree, env, "--evidence", "tests/unit/test_alpha.py")
    assert own.returncode == 0, own.stdout + own.stderr
    assert "**PASS** — 1 passed" in own.stdout
    line = next(x for x in own.stdout.splitlines() if x.startswith("- interpreter:"))
    assert "(this checkout's .venv)" in line
    assert ".worktrees/wt/local_operator/__init__.py" in line
    assert "uv.lock" not in own.stdout


def test_a_real_editable_install_of_another_checkout_is_refused(tmp_path: Path) -> None:
    """The reviewer's case on the real artifact: `uv pip install -e` of a
    DIFFERENT checkout (setuptools' generated finder), used for this one."""
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv is not installed")
    other = _tree(
        tmp_path / "other",
        {
            "local_operator/__init__.py": "",
            "pyproject.toml": (
                '[project]\nname = "local-operator"\nversion = "0.0.1"\n'
                '[build-system]\nrequires = ["setuptools>=64"]\n'
                'build-backend = "setuptools.build_meta"\n'
                '[tool.setuptools]\npackages = ["local_operator"]\n'
            ),
        },
    )
    venv = tmp_path / "foreign-venv"
    subprocess.run(
        [uv, "venv", "-q", "--python", sys.executable, str(venv)],
        check=True,
        capture_output=True,
        timeout=120,
    )
    python = venv / "bin" / "python"
    for offline in (["--offline"], []):
        installed = subprocess.run(
            [uv, "pip", "install", "-q", *offline, "-e", str(other), "--python", str(python)],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if installed.returncode == 0:
            break
    else:
        pytest.skip(f"uv could not build the editable install: {installed.stderr[-300:]}")
    site = subprocess.run(
        [str(python), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert any(name.endswith("_finder.py") for name in os.listdir(site))
    # Give it pytest/xdist so the refusal is about identity alone.
    Path(site, "zz_test_deps.pth").write_text(sysconfig.get_paths()["purelib"] + "\n")

    root = _tree(
        tmp_path / "repo",
        {
            "pyproject.toml": _PYPROJECT,
            "local_operator/__init__.py": "",
            "tests/unit/test_alpha.py": "def test_a():\n    assert True\n",
        },
    )
    env = _env(tmp_path)
    env["TEST_PYTHON"] = str(python)
    result = _script(root, env, "--evidence", "tests/unit/test_alpha.py")
    assert result.returncode == 2, result.stdout + result.stderr
    assert f"imports `local_operator` from {other / 'local_operator' / '__init__.py'}" in (
        result.stderr
    )
    assert "cannot import" not in result.stderr
    assert "passed" not in result.stdout + result.stderr
    assert _setup_line(result.stderr).startswith(f"cd {root} && uv venv --python 3.12 .venv")


def test_old_python_and_missing_test_deps_are_refused(tmp_path: Path) -> None:
    root = _tree(
        tmp_path / "repo",
        {
            "pyproject.toml": _PYPROJECT.replace(">=3.12", ">=3.99"),
            "local_operator/__init__.py": "",
            "tests/unit/test_alpha.py": "def test_a():\n    assert True\n",
        },
    )
    _venv(root / ".venv", root)
    env = _env(tmp_path)
    env.pop("TEST_PYTHON", None)
    old = _script(root, env, "--run", "tests/unit/test_alpha.py")
    assert old.returncode == 2, old.stdout + old.stderr
    assert "pyproject.toml requires >=3.99" in old.stderr
    assert "uv venv --python 3.99 .venv" in old.stderr

    (root / "pyproject.toml").write_text(_PYPROJECT)
    shutil.rmtree(root / ".venv")
    _venv(root / ".venv", root, deps=False)
    bare = _script(root, env, "--run", "tests/unit/test_alpha.py")
    assert bare.returncode == 2, bare.stdout + bare.stderr
    assert "cannot import pytest (ModuleNotFoundError)" in bare.stderr
    assert "cannot import xdist (ModuleNotFoundError)" in bare.stderr
    assert "passed" not in bare.stdout + bare.stderr


def test_python_older_than_3_11_is_refused_for_its_version(tmp_path: Path) -> None:
    """A python3 too old for `-P` (this host's is 3.9) is refused by the
    version probe, not by an "unknown option" error."""
    fake = tmp_path / "bin" / "python3"
    fake.parent.mkdir()
    fake.write_text(
        '#!/bin/sh\ncase "$1" in -P) echo "Unknown option: -P" >&2; exit 2;; esac\necho 3.9.25\n'
    )
    fake.chmod(0o755)
    root = _tree(
        tmp_path / "repo", {"pyproject.toml": _PYPROJECT, "local_operator/__init__.py": ""}
    )
    chosen = affected_tests.Interpreter(str(fake), "$TEST_PYTHON")
    problems = affected_tests.check_interpreter(chosen, root, {"PATH": os.environ["PATH"]})
    assert problems == ["is Python 3.9.25; pyproject.toml requires >=3.12"]


def test_named_interpreters_are_validated_and_made_absolute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _tree(tmp_path / "repo", {"local_operator/__init__.py": ""})
    named = _venv(tmp_path / "elsewhere", root)
    chosen = affected_tests.resolve_interpreter(root, None, {"TEST_PYTHON": str(named)})
    assert not isinstance(chosen, str)
    assert chosen.path == str(named) and chosen.source == "$TEST_PYTHON"
    # --python beats $TEST_PYTHON, and a relative one is anchored at the cwd
    # it was typed in, not at the root the child runs in.
    monkeypatch.chdir(tmp_path)
    explicit = affected_tests.resolve_interpreter(
        root, "elsewhere/bin/python", {"TEST_PYTHON": "/nonexistent/python"}
    )
    assert not isinstance(explicit, str)
    assert explicit.path == str(tmp_path / "elsewhere" / "bin" / "python")
    assert explicit.source == "--python"
    # A named interpreter that does not exist is an error, never a fall-through.
    for result in (
        affected_tests.resolve_interpreter(root, None, {"TEST_PYTHON": str(tmp_path / "nope")}),
        affected_tests.resolve_interpreter(root, str(tmp_path / "nope"), {}),
    ):
        assert isinstance(result, str) and "is not an executable interpreter" in result
    # Without either, it is this checkout's .venv — reported absent, not swapped.
    default = affected_tests.resolve_interpreter(root, None, {})
    assert not isinstance(default, str) and not default.present
    assert default.path == str(root / ".venv" / "bin" / "python")

    # On the real path an invalid --python exits 2 even for a listing.
    env = _env(tmp_path)
    result = _script(root, env, "--python", str(tmp_path / "nope"), "local_operator/__init__.py")
    assert result.returncode == 2 and "--python" in result.stderr


def test_setup_line_is_pasteable_with_a_tilde_and_a_space(tmp_path: Path) -> None:
    """The refusal's one line, run as printed by a shell, cds into the
    checkout and calls uv with the documented arguments."""
    home = tmp_path / "home"
    root = _tree(
        home / "my repo",
        {
            "pyproject.toml": _PYPROJECT,
            "local_operator/__init__.py": "",
            "tests/unit/test_a.py": "",
        },
    )
    env = _env(tmp_path)
    env.pop("TEST_PYTHON", None)
    result = _script(root, env, "--run", "tests/unit/test_a.py")
    assert result.returncode == 2
    line = _setup_line(result.stderr)
    assert line.startswith("cd ~/'my repo' && ")
    bin_dir = tmp_path / "fakebin"
    bin_dir.mkdir()
    log = tmp_path / "uv.log"
    (bin_dir / "uv").write_text(f'#!/bin/sh\necho "$(pwd)|$*" >> "{log}"\n')
    (bin_dir / "uv").chmod(0o755)
    shell_env = dict(env, PATH=f"{bin_dir}{os.pathsep}{env['PATH']}")
    subprocess.run(["bash", "-c", line], env=shell_env, check=True, cwd=tmp_path, timeout=30)
    assert log.read_text().splitlines() == [
        f"{root}|venv --python 3.12 .venv",
        f"{root}|pip install -e .[all,dev] --python .venv/bin/python",
    ]


# --- removing the private TMPDIR --------------------------------------------


def _leave_read_only_debris(top: Path, outside: Path) -> None:
    """What tests leave behind: tests/unit/team_bridge/test_responder_jail.py
    leaves a 0500 dir; plus an unreadable dir, a write-only dir and a symlink
    to a read-only dir OUTSIDE `top` that must be neither chmodded nor emptied."""
    locked = top / "pytest-of-u" / "jail"
    locked.mkdir(parents=True)
    (locked / "ro.txt").write_text("x")
    (locked / "ro.txt").chmod(0o400)
    locked.chmod(0o500)
    hidden = top / "hidden"
    hidden.mkdir()
    (hidden / "f").write_text("x")
    hidden.chmod(0o000)
    write_only = top / "write-only"
    write_only.mkdir()
    (write_only / "f").write_text("x")
    write_only.chmod(0o300)
    outside.mkdir()
    (outside / "keep.txt").write_text("x")
    outside.chmod(0o500)
    (top / "link-out").symlink_to(outside, target_is_directory=True)


def test_rmtree_restores_owner_write_inside_and_never_follows_links(tmp_path: Path) -> None:
    if os.geteuid() == 0:
        pytest.skip("root removes read-only entries without any chmod")
    top = tmp_path / "lt-x"
    top.mkdir(mode=0o700)
    outside = tmp_path / "outside"
    _leave_read_only_debris(top, outside)
    # The defect: a plain rmtree stops at the first read-only dir.
    with pytest.raises(PermissionError):
        shutil.rmtree(top)
    tmp = affected_tests.ChildTmp(path=str(top), private=True)
    affected_tests.remove_child_tmp(tmp)
    assert tmp.outcome == "removed"
    assert not os.path.lexists(top)
    # The symlink's target is untouched: same mode, same contents.
    assert stat.S_IMODE(outside.stat().st_mode) == 0o500
    assert (outside / "keep.txt").read_text() == "x"
    outside.chmod(0o700)


def test_rmtree_gives_up_on_a_path_chmod_cannot_fix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One retry per path, then the error surfaces: no unbounded loop."""
    if os.geteuid() == 0:
        pytest.skip("root removes read-only entries without any chmod")
    top = tmp_path / "lt-y"
    (top / "jail").mkdir(parents=True)
    (top / "jail" / "f").write_text("x")
    (top / "jail").chmod(0o500)
    monkeypatch.setattr(affected_tests.os, "chmod", lambda *a, **k: None)
    tmp = affected_tests.ChildTmp(path=str(top), private=True)
    affected_tests.remove_child_tmp(tmp)
    assert tmp.outcome.startswith("NOT removed")
    monkeypatch.undo()
    (top / "jail").chmod(0o700)


@pytest.mark.parametrize("raises", [False, True], ids=["normal-exit", "interrupted"])
def test_main_removes_a_tmpdir_left_read_only_on_every_exit_path(
    tree: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    raises: bool,
) -> None:
    if os.geteuid() == 0 or not os.access("/tmp", os.W_OK):
        pytest.skip("needs a non-root user and a writable /tmp")
    seen: list[str] = []

    class _Debris(_FakePopen):
        def __init__(self, argv: list[str], **kwargs: object) -> None:
            super().__init__(argv, **kwargs)
            raw = kwargs.get("env")
            child_tmp = raw["TMPDIR"] if isinstance(raw, dict) else ""
            seen.append(child_tmp)
            jail = Path(child_tmp) / "jail"
            jail.mkdir()
            (jail / "ro.txt").write_text("x")
            (jail / "ro.txt").chmod(0o400)
            jail.chmod(0o500)

        def poll(self) -> int:
            return 0

        def wait(self) -> int:
            if raises:
                raise KeyboardInterrupt
            return 0

    monkeypatch.setattr(affected_tests, "_head_identity", lambda root: "c" * 40)
    monkeypatch.setattr(affected_tests, "check_interpreter", lambda *a: [])
    monkeypatch.delenv("TEST_PYTHON", raising=False)
    monkeypatch.setattr(affected_tests.subprocess, "Popen", _Debris)
    argv = ["--root", str(tree), "--evidence", "tests/unit/test_alpha.py"]
    if raises:
        with pytest.raises(KeyboardInterrupt):
            affected_tests.main(argv)
    else:
        assert affected_tests.main(argv) == 0
        assert ", removed" in capsys.readouterr().out
    assert seen and seen[0].startswith("/tmp/lt-")
    assert not os.path.lexists(seen[0])


# --- stopping the child before the cleanup -----------------------------------


def _default_sigint_spawn(*args: Any, **kwargs: Any) -> subprocess.Popen[str]:
    """`subprocess.Popen(*args, **kwargs)` with the child's SIGINT at SIG_DFL.

    Hardening, not the CI cause: an ignored disposition survives fork/exec, so
    a worker whose SIGINT is SIG_IGN (a nohup/background launcher or a
    `trap '' INT` shell) hands it to every child, and a child the test then
    stops with SIGINT shrugs it off. That is a reproduced *sufficient*
    condition for 'killed after 10s' (and for `affected_tests.py` never
    installing its KeyboardInterrupt handler, so the script test times out),
    but per-test snapshots of the CI workers' dispositions showed no leak; the
    hosted failure was dash losing the SIGINT in its vfork window (see
    `_polite_child`). Installing a Python handler for the spawn makes SIGINT *caught*
    in the parent, and exec resets a caught signal to SIG_DFL — the same
    mechanism the product relies on (main() installs `_raise_on_signals`
    before it spawns). Chosen over `preexec_fn` (unsafe with threads; workers
    carry leaked threads) and over an exec shim (it would reset SIGINT only
    after Popen returns, a window in which the test's SIGINT is silently
    discarded).

    Main thread only: `signal.signal` raises ValueError on any other thread.
    The worker's own disposition is restored afterwards; a prior handler of
    `None` (set outside Python, unrepresentable here) is restored as SIG_DFL
    rather than leaving `default_int_handler` installed."""
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        return subprocess.Popen(*args, **kwargs)
    finally:
        signal.signal(signal.SIGINT, signal.SIG_DFL if previous is None else previous)


def _session(script: str, **kwargs: Any) -> subprocess.Popen[str]:
    """Spawn `sh -c script` in its own session with a DEFAULT SIGINT."""
    return _default_sigint_spawn(["sh", "-c", script], start_new_session=True, text=True, **kwargs)


# The polite child is `sleep` ITSELF, never `sh -c "sleep 60"`. WHY: where
# /bin/sh is dash (Ubuntu CI runners), dash vforks `sleep` instead of exec'ing
# it, inside `evalcommand`'s INTOFF + `sigblockall()` -> `vfork()` window
# (dash eval.c:900, jobs.c:961-985 `vforkexec`). A SIGINT landing there,
# ~200-400 us after Popen returns, is lost: the vforked child drops it
# (`onsig`: `if (vforked) return;`) and the parent only records `intpending`
# until `waitforjob` returns, so `sleep` runs out its 60 s and stop_child
# reports 'killed after 10s' (merge-gate job 148321998986). bash execs a lone
# command, which is why only dash hosts failed. With no shell there is no
# window: once Popen returns the group is just `sleep`, with SIGINT at SIG_DFL.
_POLITE_ARGV = ("sleep", "60")
_SHELLS = frozenset({"sh", "dash", "bash", "ash", "ksh", "mksh", "zsh", "busybox"})


def _proc_signal_state(pid: int | str, *, argv: bool = True) -> str:
    """`State`/`SigBlk`/`SigIgn`/`SigCgt` from /proc/<pid>/status (plus argv and
    child pids) for a failure message. Read while the process still exists:
    once stop_child reaps it there is nothing left to read."""
    try:
        lines = Path(f"/proc/{pid}/status").read_text().splitlines()
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes() if argv else b""
        tid = Path(f"/proc/{pid}").resolve().name
        children = Path(f"/proc/{pid}/task/{tid}/children").read_text().split()
    except OSError as exc:
        return f"{pid}: /proc unavailable ({type(exc).__name__})"
    keep = ("State", "SigBlk", "SigIgn", "SigCgt")
    fields = " ".join(" ".join(line.split()) for line in lines if line.startswith(keep))
    args = [part.decode(errors="replace") for part in cmdline.split(b"\0") if part]
    shown = f" argv={args}" if argv else ""
    return f"{pid}:{shown} {fields} children={children}"


def _polite_child() -> subprocess.Popen[str]:
    """Spawn the polite child: no shell, its own session, default SIGINT."""
    return _default_sigint_spawn(list(_POLITE_ARGV), start_new_session=True, text=True)


def _signal_snapshot(proc: subprocess.Popen[str]) -> str:
    """The child's and the worker's signal state, taken before stop_child reaps."""
    return f"child {_proc_signal_state(proc.pid)}; worker {_proc_signal_state('self', argv=False)}"


def _assert_stops_on_sigint(proc: subprocess.Popen[str], spawned: str) -> None:
    """stop_child(SIGINT, grace=10) must report the polite stop; on failure the
    message carries the spawn-time /proc snapshot, the worker's state now and
    the child's argv, so a hosted failure says which side held the signal."""
    result = affected_tests.stop_child(proc, signal.SIGINT, grace=10)
    assert result == f"stopped on signal {int(signal.SIGINT)}", (
        f"{result!r}; child argv={proc.args!r}; at spawn: {spawned}; "
        f"worker after: {_proc_signal_state('self', argv=False)}"
    )


def test_the_polite_child_is_not_a_shell() -> None:
    """Structural guard for the dash vfork window: whatever the polite child
    runs, its argv[0] (and, on Linux, the exec'd image's argv[0]) is no shell."""
    assert Path(_POLITE_ARGV[0]).name not in _SHELLS
    proc = _polite_child()
    spawned = _signal_snapshot(proc)
    try:
        assert isinstance(proc.args, list), proc.args
        assert Path(str(proc.args[0])).name not in _SHELLS, proc.args
        cmdline = Path(f"/proc/{proc.pid}/cmdline")
        if cmdline.exists():
            argv0 = cmdline.read_bytes().split(b"\0")[0].decode()
            assert Path(argv0).name not in _SHELLS, spawned
    finally:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def test_stop_child_stops_a_polite_child_even_when_the_worker_ignores_sigint() -> None:
    """Regression: the polite-child precondition must not depend on what the
    worker inherited. With a plain Popen this fails deterministically with
    'killed after 10s'."""
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        polite = _polite_child()
    finally:
        signal.signal(signal.SIGINT, previous)
    _assert_stops_on_sigint(polite, _signal_snapshot(polite))
    # The worker's own disposition is left exactly as it was.
    assert signal.getsignal(signal.SIGINT) is previous


_SIGINT_BIT = 1 << (signal.SIGINT - 1)


def _status(pid: int) -> dict[str, str]:
    lines = Path(f"/proc/{pid}/status").read_text().splitlines()
    return {key: value.strip() for key, _, value in (line.partition(":") for line in lines)}


def _group(pid: int) -> list[int]:
    """`pid` and its descendants (the only members of its new session)."""
    found: list[int] = []
    queue = [pid]
    while queue:
        member = queue.pop()
        found.append(member)
        try:
            queue += [
                int(c) for c in Path(f"/proc/{member}/task/{member}/children").read_text().split()
            ]
        except OSError:
            pass
    return found


def _freeze_in_a_spawn_window(pid: int, budget: float = 5.0) -> str:
    """Leave `pid`'s group SIGSTOPped, inside a shell's spawn window if it has one.

    Steps the group with SIGSTOP/SIGCONT until it is frozen with SIGINT in the
    leader's SigBlk and no `sleep` running yet: dash's `sigblockall()` ->
    `vfork()` window, where a SIGINT is lost. A child already running `sleep`
    (no shell) has no such window and is frozen at once. Each step lets the
    leader run only until its CPU time (/proc/<pid>/schedstat) moves, so the
    steps are a few microseconds of shell progress: an immediate re-stop
    never lets it run, and a slower step jumps the window. Returns what it
    saw, for the failure message."""
    deadline = time.monotonic() + budget
    # One fd, re-read with pread: reopening /proc per spin is slow enough to
    # step the shell straight past its window.
    schedstat = os.open(f"/proc/{pid}/schedstat", os.O_RDONLY)
    try:
        return _step_until_frozen(pid, schedstat, deadline)
    finally:
        os.close(schedstat)


def _step_until_frozen(pid: int, schedstat: int, deadline: float) -> str:
    for step in range(1, 1_000_000):
        os.killpg(pid, signal.SIGSTOP)
        # Read only a settled group: every member stopped (T), except a parent
        # parked in vfork() (D), which cannot stop until its now-stopped child
        # execs - and that parked parent is exactly the window being sought.
        while not all(_status(m)["State"][:1] in "TD" for m in _group(pid)):
            assert time.monotonic() < deadline + 5, _proc_signal_state(pid)
        members = _group(pid)
        names = [_status(m)["Name"] for m in members]
        blocked = int(_status(pid)["SigBlk"], 16) & _SIGINT_BIT
        if "sleep" not in names and blocked:
            return f"frozen in a spawn window after {step} steps: {names}"
        if "sleep" in names or time.monotonic() > deadline:
            return f"frozen outside any spawn window after {step} steps: {names}"
        ran = os.pread(schedstat, 64, 0).split()[0]  # ns on CPU; not run-queue wait
        os.killpg(pid, signal.SIGCONT)
        # Cap the spin: a leader parked in vfork() uses no CPU while its child
        # does, and that parked state was already checked at this stop.
        step_end = time.monotonic() + 0.001
        while os.pread(schedstat, 64, 0).split()[0] == ran and time.monotonic() < step_end:
            pass
    raise AssertionError("unreachable")


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="gates the freeze on /proc/<pid>/status"
)
def test_a_polite_child_frozen_mid_spawn_still_stops_on_sigint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression for the dash vfork window, made deterministic: freeze the
    group where a shell would lose the SIGINT, let stop_child send it there,
    then resume. With `sh -c "sleep 60"` as the polite child this failed 25/25
    under dash ('killed after 10s'); a single unguided SIGSTOP failed only
    4/10, hence the gate. The shell-less polite child stops on the signal."""
    polite = _polite_child()
    try:
        # Freeze first: anything slower (the /proc snapshot) lets a shell
        # run past its window before the first SIGSTOP.
        frozen = _freeze_in_a_spawn_window(polite.pid)
        spawned = _signal_snapshot(polite)
        real_killpg = os.killpg

        def killpg_then_resume(pgid: int, sig: int) -> None:
            # stop_child's own SIGINT reaches the frozen group; only then may
            # it run on, so the signal is the one queued inside the window.
            real_killpg(pgid, sig)
            if sig == signal.SIGINT:
                real_killpg(pgid, signal.SIGCONT)

        monkeypatch.setattr(os, "killpg", killpg_then_resume)
        _assert_stops_on_sigint(polite, f"{spawned}; {frozen}")
    finally:
        monkeypatch.undo()
        if polite.poll() is None:
            os.killpg(polite.pid, signal.SIGKILL)
            polite.wait()


def test_default_sigint_spawn_restores_an_unknown_prior_handler_as_sig_dfl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A prior handler of None (installed outside Python) cannot be put back;
    SIG_DFL is the honest fallback, not the helper's own default_int_handler."""
    real = signal.signal
    calls: list[object] = []

    def first_returns_none(signum: int, handler: Any) -> Any:
        previous = real(signum, handler)
        calls.append(handler)
        return None if len(calls) == 1 else previous

    saved = signal.getsignal(signal.SIGINT)
    monkeypatch.setattr(signal, "signal", first_returns_none)
    try:
        proc = _default_sigint_spawn(["true"])
        proc.wait()
        assert calls == [signal.default_int_handler, signal.SIG_DFL]
        assert signal.getsignal(signal.SIGINT) is signal.SIG_DFL
    finally:
        monkeypatch.undo()
        if saved is not None:
            signal.signal(signal.SIGINT, saved)


def test_stop_child_signals_the_group_then_kills_it_after_the_grace() -> None:
    polite = _polite_child()
    _assert_stops_on_sigint(polite, _signal_snapshot(polite))
    # A group that ignores the signal is SIGKILLed once the grace is spent.
    # The shell reports `ready` only AFTER its trap is installed: a SIGINT
    # before that kills sh outright and reads 'stopped on signal 2' (a fixed
    # sleep merely made that race unlikely).
    stubborn = _session("trap '' INT TERM; echo ready; sleep 60 & wait", stdout=subprocess.PIPE)
    try:
        assert stubborn.stdout is not None
        assert stubborn.stdout.readline() == "ready\n"
        started = time.monotonic()
        result = affected_tests.stop_child(stubborn, signal.SIGINT, grace=0.5)
        assert result == "killed after 0.5s"
        assert time.monotonic() - started < 5
        assert stubborn.returncode == -signal.SIGKILL
        # Already gone: nothing is signalled (its group id may be reused).
        assert affected_tests.stop_child(stubborn, signal.SIGINT) == "already exited"
    finally:
        if stubborn.poll() is None:
            os.killpg(stubborn.pid, signal.SIGKILL)
            stubborn.wait()
        if stubborn.stdout is not None:
            stubborn.stdout.close()


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM], ids=["SIGINT", "SIGTERM"])
def test_a_signal_to_the_script_alone_stops_pytest_before_removing_the_tmpdir(
    tmp_path: Path, signum: int
) -> None:
    """The real path: signal ONLY the script's pid (not its group). Before,
    the finally removed the dir and exited while run_bounded/pytest ran on."""
    if not os.access("/tmp", os.W_OK):
        pytest.skip("/tmp is not writable here")
    marker = tmp_path / "child.txt"
    root = _tree(
        tmp_path / "repo",
        {
            "pyproject.toml": _PYPROJECT,
            "local_operator/__init__.py": "",
            "tests/unit/test_slow.py": (
                "import os, time\n\n"
                "def test_slow():\n"
                f"    with open({str(marker)!r}, 'w') as f:\n"
                "        f.write('%d %s' % (os.getpid(), os.environ['TMPDIR']))\n"
                "    time.sleep(120)\n"
            ),
        },
    )
    _venv(root / ".venv", root)
    env = _env(tmp_path)
    env.pop("TEST_PYTHON", None)
    # The SIGINT case only means anything if the script can receive it: on a
    # worker that ignores SIGINT a plain Popen hands the script SIG_IGN too and
    # this test times out. Spawn from a deliberately SIGINT-ignoring worker so
    # that regression is caught however pytest itself was launched.
    worker = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        proc = _default_sigint_spawn(
            [
                sys.executable,
                str(SCRIPT),
                "--root",
                str(root),
                "--no-guards",
                "--run",
                "tests/unit/test_slow.py",
            ],
            cwd=root,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,  # so the signal below reaches the script alone
        )
    finally:
        signal.signal(signal.SIGINT, worker)
    try:
        deadline = time.monotonic() + 120
        while not (marker.exists() and marker.read_text()) and time.monotonic() < deadline:
            assert proc.poll() is None, proc.communicate()[0]
            time.sleep(0.1)
        pid_text, child_tmp = marker.read_text().split(" ", 1)
        pytest_pid = int(pid_text)
        assert os.path.isdir(child_tmp)
        os.kill(proc.pid, signum)
        out, _ = proc.communicate(timeout=60)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    assert proc.returncode == 128 + signum or proc.returncode == -signum, out
    # pytest is gone by the time the script exits, and so is its TMPDIR.
    with pytest.raises(ProcessLookupError):
        os.kill(pytest_pid, 0)
    assert not os.path.lexists(child_tmp)
