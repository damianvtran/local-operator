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

import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import sysconfig
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.heavy_scope import scope_ceiling
from scripts import affected_tests

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "affected_tests.py"


@pytest.fixture(autouse=True)
def _no_real_heavy_run(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No test here may take the node's REAL heavy-job slot through the `lop`
    on PATH: every run (in-process or a subprocess inheriting os.environ)
    gets a `lop` override that does not exist, so it plans "not under heavy
    run". Tests of the wrapper point the override (or PATH) at a fake."""
    # Spelled out (not the script's constants) so the fixture itself cannot
    # fail against an older script: a negative control must fail in the test.
    missing = tmp_path_factory.getbasetemp() / "no-lop-here"
    monkeypatch.setenv("LOP_AFFECTED_LOP", str(missing))
    monkeypatch.delenv("LOCAL_OPERATOR_HEAVY_LEASE", raising=False)
    monkeypatch.delenv("LOCAL_OPERATOR_HEAVY_SCOPE", raising=False)
    # A child script must read the /proc a test hands it, never one leaked in.
    monkeypatch.delenv("LOP_AFFECTED_PROC_ROOT", raising=False)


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
    #: The done-ids file's content at launch (None: no resume deselection).
    done_seen: list[list[str] | None] = []
    plugin_lines: list[dict[str, Any]] = []
    #: Every launch's Popen keyword arguments (pass_fds, start_new_session …).
    kwargs_seen: list[dict[str, object]] = []
    summary = "1 passed in 0.0s\n"
    rc = 0
    #: The launched process's pid (heavy run's, when wrapped).
    pid = 4242

    def __init__(self, argv: list[str], **kwargs: object) -> None:
        type(self).launched.append(list(argv))
        type(self).kwargs_seen.append(dict(kwargs))
        raw = kwargs.get("env")
        env: dict[str, str] = dict(raw) if isinstance(raw, dict) else {}
        type(self).envs.append(env)
        tmp = env.get("TMPDIR", "")
        exists = bool(tmp) and os.path.isdir(tmp)
        type(self).tmp_seen.append((exists, os.stat(tmp).st_mode & 0o777 if exists else 0))
        done = env.get(affected_tests.DONE_ENV)
        type(self).done_seen.append(Path(done).read_text().split() if done else None)
        # Stand in for the progress plugin the real child loads from the env.
        record = env.get(affected_tests.RECORD_ENV)
        if record and type(self).plugin_lines:
            with open(record, "a", encoding="utf-8") as fh:
                fh.writelines(json.dumps(line) + "\n" for line in type(self).plugin_lines)
        self.stdout = iter([type(self).summary])

    def wait(self) -> int:
        return type(self).rc


def _main_argv(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], *extra: str
) -> tuple[list[list[str]], str]:
    launched, out, _ = _main_run(tree, monkeypatch, capsys, *extra)
    return launched, out


#: The selection `_main_run` passes, in order.
MAIN_PATHS = [
    "tests/unit/test_alpha.py",
    "tests/unit/test_alpha_more.py",
    "tests/unit/test_alphabet.py",
    "tests/unit/tui/test_widget.py",
    "tests/unit/test_guard.py",
]


def _fake_proc(
    root: Path,
    *,
    cgroup: str | None = None,
    limits: dict[str, str] | None = None,
    available_kb: int | None = 64 * 1024 * 1024,
) -> tuple[Path, Path]:
    """A fake /proc and /sys/fs/cgroup: `cgroup` is this process's v2 path,
    `limits` maps cgroup dirs (relative) to their memory.max content."""
    proc, cg = root / "proc", root / "cgroup"
    (proc / "self").mkdir(parents=True, exist_ok=True)
    cg.mkdir(parents=True, exist_ok=True)
    if cgroup is not None:
        (proc / "self" / "cgroup").write_text(f"0::{cgroup}\n")
    for rel, value in (limits or {}).items():
        (cg / rel).mkdir(parents=True, exist_ok=True)
        (cg / rel / "memory.max").write_text(value + "\n")
    if available_kb is not None:
        (proc / "meminfo").write_text(
            f"MemTotal: {available_kb * 2} kB\nMemAvailable: {available_kb} kB\n"
        )
    return proc, cg


def _use_proc(monkeypatch: pytest.MonkeyPatch, proc_cg: tuple[Path, Path]) -> None:
    monkeypatch.setattr(affected_tests, "PROC_ROOT", proc_cg[0])
    monkeypatch.setattr(affected_tests, "CGROUP_ROOT", proc_cg[1])


#: #5008's shape: a 6000M systemd scope inside an unlimited slice.
SCOPE = "/system.slice/lop-heavy-1.scope"
SCOPE_LIMITS = {"system.slice": "max", SCOPE.lstrip("/"): str(6000 * 1024 * 1024)}


def _main_run(
    tree: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    *extra: str,
    rc: int = 0,
    head: str = "c" * 40,
    paths: list[str] | None = None,
    inherited: str | None = None,
) -> tuple[list[list[str]], str, str]:
    _FakePopen.launched = []
    _FakePopen.envs = []
    _FakePopen.tmp_seen = []
    _FakePopen.done_seen = []
    _FakePopen.kwargs_seen = []
    # Popen is the module-global one, so git must not run under the fake:
    # pin the head identity instead of letting `_head_identity` shell out,
    # and the record dir instead of `git rev-parse --absolute-git-dir`.
    monkeypatch.setattr(affected_tests, "_head_identity", lambda root: head)
    monkeypatch.setattr(affected_tests, "record_dir", lambda root: tree / ".git-records")
    # No cgroup limit and plenty available unless a test pins its own, so the
    # memory term never binds by accident on the host running the suite.
    if affected_tests.PROC_ROOT == Path("/proc"):
        _use_proc(monkeypatch, _fake_proc(tree / ".fakeproc"))
    if inherited is None:
        monkeypatch.delenv(affected_tests.RESOLVED_MEMORY_MB_ENV, raising=False)
    else:
        monkeypatch.setenv(affected_tests.RESOLVED_MEMORY_MB_ENV, inherited)
    # The same goes for the interpreter probe (real-path tested below).
    monkeypatch.setattr(affected_tests, "check_interpreter", lambda chosen, root, env: [])
    monkeypatch.delenv("TEST_PYTHON", raising=False)
    monkeypatch.setattr(affected_tests.subprocess, "Popen", _FakePopen)
    monkeypatch.setattr(affected_tests.os, "cpu_count", lambda: 14)
    monkeypatch.delenv(affected_tests.WORKERS_ENV, raising=False)
    selected = MAIN_PATHS if paths is None else paths
    got = affected_tests.main(["--root", str(tree), "--evidence", *selected, *extra])
    assert got == rc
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
    assert "- workers: `-n 4` (default cap: min(4, 14 cpus, 5 targets, 32 by memory:" in out
    assert "memory binds" not in out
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


# --- memory budget and width (#5008) ----------------------------------------
#
# #5008: 239 targets from a bash call with memory_mb=0 ran `-n 4` with the
# guard off and the 6000M scope OOM-killed it at ~81%. Every case reads fake
# cgroup/procfs files through the PROC_ROOT/CGROUP_ROOT seam: no real run.


@pytest.mark.parametrize("inherited", [None, "0"])
def test_no_budget_in_a_6000m_scope_turns_the_guard_on_and_sizes_n3(
    tree: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    inherited: str | None,
) -> None:
    _use_proc(monkeypatch, _fake_proc(tree / "p", cgroup=SCOPE, limits=SCOPE_LIMITS))
    env = {} if inherited is None else {affected_tests.RESOLVED_MEMORY_MB_ENV: inherited}
    budget = affected_tests.resolve_memory_budget(None, env)
    assert (budget.ceiling_mb, budget.flag) == (5400, 5400)  # 90% of 6000 MiB
    assert "cgroup memory.max 6000 MiB" in budget.source
    workers, reason = affected_tests.resolve_workers(
        239, env={}, cpu_count=8, memory_mb=budget.sizing_mb
    )
    assert workers == 3  # #5008 ran -n 4 here
    assert "3 by memory" in reason and reason.endswith("memory binds")

    # The real main path: run_bounded is handed the ceiling, pytest the width.
    launched, out, _ = _main_run(tree, monkeypatch, capsys, inherited=inherited)
    argv = launched[0]
    assert argv[argv.index("--memory-mb") + 1] == "5400"
    assert _width(argv) == "3"
    assert "- memory budget: 5400 MiB (default: 90% of cgroup memory.max 6000 MiB at " in out
    assert ("inherited budget 0" in out) == (inherited == "0")
    assert "memory binds" in out


def test_the_smallest_finite_ancestor_limit_wins_and_fallbacks_are_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    limits = {**SCOPE_LIMITS, "system.slice": str(4000 * 1024 * 1024)}
    _use_proc(monkeypatch, _fake_proc(tmp_path / "a", cgroup=SCOPE, limits=limits))
    assert affected_tests.cgroup_limit() == (4000, str(tmp_path / "a/cgroup/system.slice"))

    _use_proc(monkeypatch, _fake_proc(tmp_path / "b", cgroup="/", available_kb=8000 * 1024))
    budget = affected_tests.resolve_memory_budget(None, {})
    assert budget.ceiling_mb == 6000 and "75% of MemAvailable 8000 MiB" in budget.source

    _use_proc(monkeypatch, _fake_proc(tmp_path / "c", available_kb=None))
    budget = affected_tests.resolve_memory_budget(None, {})
    assert budget.ceiling_mb == affected_tests.FALLBACK_BUDGET_MB
    assert "fallback constant" in budget.source
    # A budget too small for one worker runs in-process, never negative.
    assert affected_tests.resolve_workers(50, env={}, cpu_count=8, memory_mb=900)[0] == 0


def test_explicit_workers_and_memory_mb_still_win(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _use_proc(monkeypatch, _fake_proc(tree / "p", cgroup=SCOPE, limits=SCOPE_LIMITS))
    launched, out, _ = _main_run(tree, monkeypatch, capsys, "--workers", "4")
    assert _width(launched[0]) == "4"
    assert "- workers: `-n 4` (--workers)" in out
    # The guard stays on under an explicit width: only the width was chosen.
    assert launched[0][launched[0].index("--memory-mb") + 1] == "5400"

    monkeypatch.setenv(affected_tests.WORKERS_ENV, "2")
    assert affected_tests.resolve_workers(239, env=os.environ, cpu_count=8, memory_mb=5400) == (
        2,
        f"${affected_tests.WORKERS_ENV}",
    )
    monkeypatch.delenv(affected_tests.WORKERS_ENV)

    # An explicit --memory-mb 0 is the caller's opt-out: passed through as is,
    # disclosed, and the width is still sized by the scope it runs in.
    launched, out, _ = _main_run(tree, monkeypatch, capsys, "--memory-mb", "0")
    assert launched[0][launched[0].index("--memory-mb") + 1] == "0"
    assert "guard OFF (explicit --memory-mb); width sized for 5400 MiB" in out
    assert _width(launched[0]) == "3"


def test_an_inherited_positive_budget_is_never_raised(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _use_proc(monkeypatch, _fake_proc(tree / "p", cgroup=SCOPE, limits=SCOPE_LIMITS))
    # Below the scope's default: kept, and run_bounded takes it itself.
    launched, out, _ = _main_run(tree, monkeypatch, capsys, inherited="3000")
    assert "--memory-mb" not in launched[0]
    assert "- memory budget: 3000 MiB (inherited, kept)" in out
    assert _width(launched[0]) == "1"  # (3000 - 500) // 1500
    # Above it: only ever TIGHTENED, to the scope's default.
    launched, out, _ = _main_run(tree, monkeypatch, capsys, inherited="8000")
    assert launched[0][launched[0].index("--memory-mb") + 1] == "5400"
    assert "tightens inherited 8000 MiB" in out
    # MemAvailable is a snapshot, never a reason to tighten a granted budget.
    _use_proc(monkeypatch, _fake_proc(tree / "q", available_kb=1024 * 1024))
    budget = affected_tests.resolve_memory_budget(
        None, {"LOCAL_OPERATOR_RESOLVED_MEMORY_MB": "3000"}
    )
    assert (budget.ceiling_mb, budget.flag) == (3000, None)
    # An explicit value at or under the inherited one is passed through.
    budget = affected_tests.resolve_memory_budget(
        2000, {"LOCAL_OPERATOR_RESOLVED_MEMORY_MB": "3000"}
    )
    assert budget.flag == 2000
    # Above it, run_bounded refuses: so does the plan (review round 1, MINOR 4).
    with pytest.raises(ValueError, match="cannot disable or widen inherited 3000 MiB"):
        affected_tests.resolve_memory_budget(9000, {"LOCAL_OPERATOR_RESOLVED_MEMORY_MB": "3000"})


def _run_bounded_module(monkeypatch: pytest.MonkeyPatch) -> Any:
    """This tree's run_bounded, loaded without running it (it bootstraps
    `local_operator` from its own tree; the path change is undone at teardown)."""
    import importlib.util

    monkeypatch.syspath_prepend(str(REPO_ROOT))
    spec = importlib.util.spec_from_file_location(
        "bounded_for_parity", REPO_ROOT / "scripts" / "run_bounded.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_budget_refusals_match_run_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    """`memory_budget_refusal` mirrors run_bounded's `_memory_budget` refusals
    (it cannot import them: this script is stdlib-only). Pins parity over a
    grid, so a rule changed on one side alone fails here."""
    bounded = _run_bounded_module(monkeypatch)
    assert bounded.memory_guard.RESOLVED_MEMORY_MB_ENV == affected_tests.RESOLVED_MEMORY_MB_ENV
    # The auto branch probes the host; any enabled budget stands in for it.
    monkeypatch.setattr(
        bounded.memory_guard,
        "compute_budget",
        lambda override_mb=None, **_: SimpleNamespace(ceiling_mb=override_mb, source="auto"),
    )
    raws = [None, "", "0", "3000", "abc", "-5", " 100", "1.5", "\u00b2"]
    explicits = [None, 0, 1, 2999, 3000, 3001, 9000, -1]
    checked = 0
    for raw in raws:
        for explicit in explicits:
            if raw is None:
                monkeypatch.delenv(affected_tests.RESOLVED_MEMORY_MB_ENV, raising=False)
            else:
                monkeypatch.setenv(affected_tests.RESOLVED_MEMORY_MB_ENV, raw)
            try:
                bounded._memory_budget(explicit)
                theirs = False
            except ValueError:
                theirs = True
            ours = affected_tests.memory_budget_refusal(explicit, raw) is not None
            assert ours == theirs, (raw, explicit, ours, theirs)
            checked += 1
    assert checked == len(raws) * len(explicits)


@pytest.mark.parametrize(
    ("inherited", "extra"),
    [
        ("3000", ("--memory-mb", "9000")),  # widens a positive inherited budget
        ("3000", ("--memory-mb", "0")),  # disables it
        ("lots", ()),  # unparsable inherited value
    ],
)
@pytest.mark.parametrize("dry_run", [False, True])
def test_a_refused_budget_exits_before_the_record_is_touched(
    tree: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    inherited: str,
    extra: tuple[str, ...],
    dry_run: bool,
) -> None:
    path = _seed_record(tree, "c" * 40, KILLED)
    before = path.read_bytes()
    flags = (*extra, *(("--dry-run",) if dry_run else ()))
    launched, out, err = _main_run(tree, monkeypatch, capsys, *flags, rc=2, inherited=inherited)
    assert launched == []
    assert path.read_bytes() == before  # a fresh run would have truncated it
    assert "affected_tests: refusing: " in err
    # No plan for a budget that cannot run: no width, record line or command.
    assert "workers:" not in err and "record:" not in err and "dry run" not in err
    assert out == ""


def test_a_negative_memory_mb_is_an_argument_error(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as stopped:
        _main_run(tree, monkeypatch, capsys, "--memory-mb", "-1")
    assert stopped.value.code == 2
    assert "--memory-mb: must be >= 0, got -1" in capsys.readouterr().err


# --- the per-test record and --resume ---------------------------------------


def _ids(*names: str) -> list[str]:
    return [f"tests/unit/test_alpha.py::{name}" for name in names]


def _seed_record(tree: Path, head: str, lines: list[dict[str, Any]], *, key_head: str = "") -> Path:
    path = (
        tree / ".git-records" / f"{(key_head or head)[:12]}-"
        f"{affected_tests.selection_hash(MAIN_PATHS)}.jsonl"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {
        "kind": "attempt",
        "head": head,
        "selection": affected_tests.selection_hash(MAIN_PATHS),
    }
    path.write_text("".join(json.dumps(line) + "\n" for line in [header, *lines]))
    return path


ALL = _ids("t1", "t2", "t3", "t4", "t5")
#: An attempt killed after three of five (#5008's shape: no finish line, and
#: a torn last write).
KILLED = [
    {"kind": "collected", "ids": ALL},
    *({"kind": "done", "nodeid": i, "outcome": "passed"} for i in ALL[:3]),
]


def test_resume_runs_only_the_remainder_and_the_totals_add_up(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _seed_record(tree, "c" * 40, KILLED)
    with path.open("a") as fh:
        fh.write('{"kind": "done", "nodeid": "tests/unit/te')  # torn by the kill
    monkeypatch.setattr(
        _FakePopen,
        "plugin_lines",
        [
            {"kind": "collected", "ids": ALL[3:]},
            *({"kind": "done", "nodeid": i, "outcome": "passed"} for i in ALL[3:]),
        ],
    )
    monkeypatch.setattr(_FakePopen, "summary", "2 passed, 3 deselected in 0.1s\n")
    launched, out, err = _main_run(tree, monkeypatch, capsys, "--resume")
    assert len(launched) == 1
    # Only the remainder reaches pytest: the three done ids are deselected.
    assert _FakePopen.done_seen == [ALL[:3]]
    assert "resume: 3 done of 5 collected in 1 earlier attempt(s)" in err
    assert f"- record: `{path}`" in out
    assert "- completed: 5 of 5 collected (3 from earlier attempts + 2 this attempt)" in out
    assert "**PASS** — 5 passed" in out
    assert "INCOMPLETE" not in out


def test_a_resumed_verdict_answers_for_the_union(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    failed = [*KILLED[:-1], {"kind": "done", "nodeid": ALL[2], "outcome": "failed"}]
    _seed_record(tree, "c" * 40, failed)
    monkeypatch.setattr(
        _FakePopen,
        "plugin_lines",
        [{"kind": "collected", "ids": ALL[3:]}, {"kind": "done", "nodeid": ALL[3]}],
    )
    _, out, err = _main_run(tree, monkeypatch, capsys, "--resume", rc=1)
    # This attempt's pytest said 0; the earlier failure and the unrun t5 win.
    assert "**FAIL (rc=1)** — 1 failed, 3 passed" in out
    # The earlier failure is deselected, so no pytest output names it: we do.
    named = f"failed in earlier attempts (not re-run): `{ALL[2]}`"
    assert f"- {named}\n" in out and f"record {named}\n" in err
    assert "- completed: 4 of 5 collected (3 from earlier attempts + 1 this attempt)" in out
    assert "**INCOMPLETE**: 1 not run; resume with --resume" in out


def test_a_complete_record_launches_nothing(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    done = [*KILLED, *({"kind": "done", "nodeid": i, "outcome": "passed"} for i in ALL[3:])]
    _seed_record(tree, "c" * 40, done)
    launched, out, err = _main_run(tree, monkeypatch, capsys, "--resume")
    assert launched == []
    assert "nothing left to run" in err and "**PASS** — 5 passed" in out
    # This attempt ran nothing: its share is 0, never the earlier totals again
    # (review round 1, MAJOR 1: "64 from earlier + 43 this attempt", a WARNING).
    assert "- completed: 5 of 5 collected (5 from earlier attempts + 0 this attempt)" in out
    assert "WARNING" not in out and "WARNING" not in err
    assert "running the remainder" not in err
    assert "resume: 5 done of 5 collected in 1 earlier attempt(s); nothing left to run" in err


def test_a_crash_in_an_earlier_attempt_stays_on_the_record_after_its_rerun(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    crashed = [*KILLED, {"kind": "crashed", "nodeid": ALL[3]}]
    _seed_record(tree, "c" * 40, crashed)
    monkeypatch.setattr(
        _FakePopen,
        "plugin_lines",
        [
            {"kind": "collected", "ids": ALL[3:]},
            *({"kind": "done", "nodeid": i, "outcome": "passed"} for i in ALL[3:]),
        ],
    )
    _, out, err = _main_run(tree, monkeypatch, capsys, "--resume")
    # The re-run's pass decides the verdict; the crash is still disclosed.
    assert "**PASS** — 5 passed" in out
    assert "- crashed in an earlier attempt: 1 (re-run: passed)\n" in out
    assert "record crashed in an earlier attempt: 1 (re-run: passed)\n" in err
    assert "worker crashes (not done" not in out

    # Mixed re-run outcomes are tallied; a crash with no re-run stays "not done".
    record = affected_tests.Record(collected=set(ALL))
    record.recovered = {ALL[0]: "passed", ALL[1]: "failed"}
    record.crashed = {ALL[2]}
    lines = affected_tests.record_lines(record, None)
    assert "- crashed in an earlier attempt: 2 (re-run: 1 failed, 1 passed)" in lines
    assert "- worker crashes (not done, re-run on resume): 1" in lines


def test_a_resumed_fail_names_earlier_failures_capped(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ids = _ids(*(f"t{n:02d}" for n in range(26)))
    _seed_record(
        tree,
        "c" * 40,
        [
            {"kind": "collected", "ids": ids},
            *({"kind": "done", "nodeid": i, "outcome": "failed"} for i in ids[:25]),
        ],
    )
    monkeypatch.setattr(
        _FakePopen,
        "plugin_lines",
        [{"kind": "collected", "ids": ids[25:]}, {"kind": "done", "nodeid": ids[25]}],
    )
    _, out, _ = _main_run(tree, monkeypatch, capsys, "--resume", rc=1)
    line = next(x for x in out.splitlines() if x.startswith("- failed in earlier attempts"))
    assert line.count("`") == 2 * affected_tests.FAILED_SHOWN == 40
    assert f"`{ids[19]}`" in line and f"`{ids[20]}`" not in line
    assert line.endswith(" +5 more")
    assert ids[25] not in line  # this attempt's pass is not an earlier failure


@pytest.mark.parametrize(
    ("case", "expect"),
    [
        ("other-head", "stale record not reused (recorded for head dddddddddddd"),
        ("other-selection", "no record for this head and selection"),
        ("dirty", "refused, the tree has uncommitted changes"),
    ],
)
def test_a_stale_record_is_not_reused(
    tree: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    case: str,
    expect: str,
) -> None:
    head = "c" * 40 + ("+worktree" if case == "dirty" else "")
    if case == "other-head":
        # Right file name, wrong content: a copied record lends nothing.
        path = _seed_record(tree, "d" * 40, KILLED, key_head="c" * 40)
    else:
        path = _seed_record(tree, head, KILLED)
    # (MAIN_PATHS[1:], not [:4]: the guard rides along with any selection.)
    paths = MAIN_PATHS[1:] if case == "other-selection" else None
    launched, out, err = _main_run(tree, monkeypatch, capsys, "--resume", head=head, paths=paths)
    assert len(launched) == 1
    assert _FakePopen.done_seen == [None]  # nothing deselected: everything runs
    assert expect in err
    assert "from earlier attempts" not in out
    if case == "other-head":
        # A fresh attempt replaced the stale one rather than appending to it.
        fresh = affected_tests.read_record(path, "c" * 40, path.stem[-16:])
        assert fresh is not None and fresh.attempts == 1 and fresh.stale == ""


def test_a_fresh_run_records_and_names_its_record(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _seed_record(tree, "c" * 40, KILLED)
    _, out, err = _main_run(tree, monkeypatch, capsys)
    # Without --resume the old attempt is not reused: the record starts over.
    assert _FakePopen.done_seen == [None]
    assert path.read_text().count('"kind": "attempt"') == 1
    assert "re-run with --resume (make test-affected RESUME=1)" in err
    env = _FakePopen.envs[0]
    assert env[affected_tests.RECORD_ENV] == str(path)
    assert affected_tests.PLUGIN in env["PYTEST_PLUGINS"].split(",")
    assert env["PYTHONPATH"].split(os.pathsep)[0] == str(affected_tests.PLUGIN_DIR)


def _make_n(*cmdline: str, env_extra: dict[str, str] | None = None) -> tuple[int, str]:
    """`make -n test-affected` in this tree: the recipe as make expands it."""
    # MAKEFLAGS carries a parent make's command-line variables into a sub-make
    # as "command line" ones: a suite launched by `make ... RESUME=1` must not
    # leak that into the case under test.
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("RESUME", "MEMORY_MB", "HEAVY", "MAKEFLAGS", "MFLAGS", "MAKELEVEL")
    }
    env.update(env_extra or {})
    done = subprocess.run(
        ["make", "-s", "-n", "-C", str(REPO_ROOT), "test-affected", *cmdline],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return done.returncode, done.stdout + done.stderr


@pytest.mark.skipif(shutil.which("make") is None, reason="needs GNU make")
def test_make_takes_resume_and_memory_mb_from_the_command_line_only() -> None:
    """Review round 1, MINOR 5: an exported RESUME (any non-0 value) used to
    turn resume on, and an exported MEMORY_MB to move the ceiling."""
    rc, recipe = _make_n(env_extra={"RESUME": "1", "MEMORY_MB": "1200"})
    assert rc == 0 and "--evidence" in recipe
    assert "--resume" not in recipe and "--memory-mb" not in recipe

    rc, recipe = _make_n("RESUME=1", "MEMORY_MB=1200")
    assert rc == 0 and "--resume" in recipe and '--memory-mb "1200"' in recipe

    rc, recipe = _make_n("RESUME=0")
    assert rc == 0 and "--resume" not in recipe and "RESUME must be" not in recipe
    # Anything but 1 or 0 is refused (the recipe's first line exits 2), never "on".
    rc, recipe = _make_n("RESUME=yes")
    assert "RESUME must be 1 or 0 (got 'yes')\" >&2; exit 2" in recipe
    assert "--resume" not in recipe


# The progress plugin on the real path: a real pytest child, SIGKILLed
# mid-run (the #5008 shape, minus the 239 targets), then resumed by union.
_KILLED_ONCE = """\
import os, signal, pathlib

MARKER = pathlib.Path({marker!r})

def test_a():
    pass

def test_b():
    if not MARKER.exists():
        MARKER.write_text("killed once")
        os.kill(os.getpid(), signal.SIGKILL)

def test_c():
    # The plugin's variables are gone before any test runs, so a pytest the
    # test spawns cannot write into (or deselect by) the outer record.
    assert "{record_env}" not in os.environ
    assert "affected_progress" not in os.environ.get("PYTEST_PLUGINS", "")

def test_d():
    pass
"""


@pytest.mark.parametrize("workers", ["0", "2"])
def test_the_plugin_record_survives_a_kill_and_resume_runs_the_remainder(
    tmp_path: Path, workers: str
) -> None:
    root = tmp_path / "proj"
    root.mkdir()
    (root / "pytest.ini").write_text("[pytest]\n")
    (root / "test_k.py").write_text(
        _KILLED_ONCE.format(marker=str(tmp_path / "marker"), record_env=affected_tests.RECORD_ENV)
    )
    record = tmp_path / "rec.jsonl"
    affected_tests.start_attempt(record, "h", "s", 1, resume=False)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "LOP_AFFECTED"))}
    argv = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        "-n",
        workers,
        "test_k.py",
    ]
    child = dict(env)
    affected_tests.record_env(child, record, None)
    first = subprocess.run(argv, cwd=root, env=child, capture_output=True, text=True, timeout=120)
    assert first.returncode != 0, first.stdout
    state = affected_tests.read_record(record, "h", "s")
    assert state is not None and state.collected == {f"test_k.py::test_{n}" for n in "abcd"}
    assert "test_k.py::test_a" in state.done and "test_k.py::test_b" not in state.done
    assert not state.complete

    done_file = tmp_path / "done"
    done_file.write_text("".join(f"{i}\n" for i in state.done))
    affected_tests.start_attempt(record, "h", "s", 1, resume=True)
    child = dict(env)
    affected_tests.record_env(child, record, done_file)
    second = subprocess.run(argv, cwd=root, env=child, capture_output=True, text=True, timeout=120)
    assert second.returncode == 0, second.stdout + second.stderr
    final = affected_tests.read_record(record, "h", "s")
    assert final is not None and final.complete and not final.stale
    assert set(final.done.values()) == {"passed"}
    # Completed earlier + remainder collected now = everything collected.
    assert len(state.done) + final.last[0] == len(final.collected) == 4
    if workers == "0":
        # xdist deselects on the workers, so only the in-process summary says so.
        assert f"{len(state.done)} deselected" in second.stdout
    else:
        # A worker killed mid-test is recorded as crashed, not done: it re-ran.
        assert state.crashed == {"test_k.py::test_b"} and not final.crashed


def test_cli_a_killed_evidence_run_resumes_by_union(tmp_path: Path) -> None:
    """The whole real path: script -> run_bounded -> pytest with the plugin,
    killed mid-run, then `--resume` runs only the remainder and the evidence
    adds up. Committed tree, so the head names its content."""
    marker = tmp_path / "marker"
    root = _tree(
        tmp_path / "repo",
        {
            # As in this repo: pytest's caches must not dirty the keyed head.
            ".gitignore": ".venv/\n.pytest_cache/\n__pycache__/\n",
            "local_operator/__init__.py": "",
            "tests/unit/test_k.py": _KILLED_ONCE.format(
                marker=str(marker), record_env=affected_tests.RECORD_ENV
            ),
        },
    )
    env = _env(tmp_path)
    for argv in (("init", "-q", "-b", "main"), ("add", "-A"), ("commit", "-qm", "base")):
        subprocess.run(["git", *argv], cwd=root, env=env, check=True, capture_output=True)
    _venv(root / ".venv", root)

    def run(*extra: str) -> subprocess.CompletedProcess[str]:
        argv = [sys.executable, str(SCRIPT), "--root", str(root), "--no-guards", "--evidence"]
        return subprocess.run(
            [*argv, *extra, "tests/unit/test_k.py"],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )

    first = run()
    assert first.returncode != 0, first.stdout + first.stderr
    assert "- completed: 1 of 4 collected" in first.stdout
    assert "**INCOMPLETE**: 3 not run; resume with --resume" in first.stdout
    record = next((root / ".git" / "lop-affected" / "main").glob("*.jsonl"))
    assert f"- record: `{record}`" in first.stdout

    second = run("--resume")
    assert second.returncode == 0, second.stdout + second.stderr
    assert "resume: 1 done of 4 collected in 1 earlier attempt(s)" in second.stderr
    assert (
        "- completed: 4 of 4 collected (1 from earlier attempts + 3 this attempt)" in second.stdout
    )
    assert "**PASS** — 4 passed" in second.stdout
    # The union WARNING only: the host's own budget may warn (inside a small
    # scope, a budget under one worker's need does), and that is not this test.
    union = "WARNING: this attempt collected"
    assert "INCOMPLETE" not in second.stdout and union not in second.stdout
    # pytest itself ran only the remainder: the done id was deselected.
    assert "3 passed, 1 deselected" in second.stderr

    # Resuming the now-complete record launches nothing and counts nothing
    # twice: "+ 0 this attempt", no union WARNING (review round 1, MAJOR 1).
    third = run("--resume")
    assert third.returncode == 0, third.stdout + third.stderr
    assert "- completed: 4 of 4 collected (4 from earlier attempts + 0 this attempt)" in (
        third.stdout
    )
    assert "**PASS** — 4 passed" in third.stdout
    assert union not in third.stdout + third.stderr
    assert "running the remainder" not in third.stderr and "nothing left to run" in third.stderr
    # The record lives in the git dir: the head it is keyed by stays clean.
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=root, env=env, capture_output=True, text=True
    )
    assert status.stdout == ""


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


# --- running under `lop services heavy run` (release owner's decision A) -----
#
# Every test below fails on the pre-change script: it had no heavy-run plan,
# no `--no-heavy-run`, no LOP_AFFECTED_LOP seam and no cgroup record line.

#: A stand-in `lop`: logs each argv (and whether the inherited lease fd named
#: by LOCAL_OPERATOR_HEAVY_LEASE is open in it) to $FAKE_LOP_LOG, answers
#: `services heavy run --help` with $FAKE_LOP_HELP_RC (default 0), and runs a
#: `services heavy run -- <cmd>` payload by exec, as the real one does in its
#: scope. Stdlib only, so it runs under any python3.
_FAKE_LOP = """\
#!{python}
import json, os, sys
argv = sys.argv[1:]
marker = os.environ.get("LOCAL_OPERATOR_HEAVY_LEASE", "")
fd_open = None
if ":" in marker:
    try:
        os.fstat(int(marker.split(":", 1)[1]))
        fd_open = True
    except (OSError, ValueError):
        fd_open = False
with open(os.environ["FAKE_LOP_LOG"], "a") as log:
    record = {{"argv": argv, "lease_fd_open": fd_open}}
    record["pythonpath"] = os.environ.get("PYTHONPATH")
    record["no_notifications"] = os.environ.get("LOCAL_OPERATOR_NO_NOTIFICATIONS")
    log.write(json.dumps(record) + "\\n")
if argv[:3] == ["services", "heavy", "run"] and "--help" in argv:
    sys.exit(int(os.environ.get("FAKE_LOP_HELP_RC", "0")))
if argv[:4] == ["services", "heavy", "run", "--"]:
    os.execvp(argv[4], argv[4:])
sys.exit(2)
"""


def _fake_lop(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    lop = directory / "lop"
    lop.write_text(_FAKE_LOP.format(python=sys.executable))
    lop.chmod(0o755)
    return lop


def _fake_lop_calls(log: Path) -> list[dict[str, Any]]:
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text().splitlines() if line.strip()]


def _wrap_with(monkeypatch: pytest.MonkeyPatch, lop: Path, broken: str = "") -> None:
    """Point the script at `lop` and stub its capability probe (in-process
    runs fake Popen, which subprocess.run would also go through)."""
    monkeypatch.setenv(affected_tests.HEAVY_LOP_ENV, str(lop))
    monkeypatch.setattr(affected_tests, "heavy_cli_works", lambda lop, env: broken)


def _after(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


def _bounded_at(argv: list[str]) -> int:
    """Where run_bounded.py sits in a launched argv."""
    return next(i for i, token in enumerate(argv) if Path(token).name == "run_bounded.py")


def test_heavy_run_goes_outside_run_bounded_and_carries_the_budget(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    lop = _fake_lop(tree / "bin")
    _wrap_with(monkeypatch, lop)
    # An inherited budget kept as-is used to be left implicit (no --memory-mb):
    # under heavy run it is passed explicitly, so the scope's MemoryMax (read
    # from run_bounded's argv) is exactly the budget that sized -n.
    # The caller points the primary .venv at a worktree (PYTHONPATH=<it>):
    # `lop` must not import that tree, the payload must (m2).
    monkeypatch.setenv("PYTHONPATH", str(tree))
    monkeypatch.setenv("PYTHONUSERBASE", str(tree / "userbase"))
    launched, out, err = _main_run(tree, monkeypatch, capsys, inherited="3926")
    argv = launched[0]
    assert argv[:5] == [str(lop), "services", "heavy", "run", "--"]
    # run_bounded (its interpreter, then the script) comes straight after
    # heavy run's `--`: the scope runs run_bounded, not a wrapper.
    assert _bounded_at(argv) == 6, argv
    assert argv[7] == "--contract=command-status"
    lop_env = _FakePopen.envs[0]
    assert "PYTHONPATH" not in lop_env and "PYTHONUSERBASE" not in lop_env
    assert _after(argv, "--memory-mb") == "3926"
    assert _width(argv) == "2"  # (3926 - 500) // 1500
    # run_bounded's own `--` still separates the payload from the guard, and
    # the payload gets the scrubbed variables back right after it (m2).
    payload = argv[argv.index("--timeout") + 3 :]
    assert argv[argv.index("--timeout") + 2] == "--"
    plugin_dir = str(affected_tests.PLUGIN_DIR)
    assert Path(payload[0]).name == "env" and payload[1:3] == [
        f"PYTHONPATH={plugin_dir}{os.pathsep}{tree}",
        f"PYTHONUSERBASE={tree / 'userbase'}",
    ], payload
    # ...then pytest_command's own `env -u NO_COLOR …` and the same interpreter.
    assert payload[3] == "env" and payload[payload.index("-m") - 1] == argv[5], payload
    assert _FakePopen.kwargs_seen[0]["pass_fds"] == ()
    line = f"under `lop services heavy run` ({lop}): takes the node's heavy-job slot"
    assert line in err and f"- {line}" in out


def test_a_wrapped_run_keeps_run_bounded_the_scopes_program(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """M2 (review round 2): a real run always sets PYTHONPATH (record_env), so
    the `env VAR=value` hop handing it back to the payload used to sit IN
    FRONT of run_bounded: the scope's program was `env`, a wrapper heavy_scope
    gives no headroom, and `--run` lost the guard's headroom (a 300 MiB budget
    got MemoryMax 300, the kernel OOM'd before the guard could act). The argv
    main() really launches, read the way heavy run reads it, must resolve to
    run_bounded's headroom; the payload must still carry PYTHONPATH."""
    from local_operator import heavy_scope

    lop = _fake_lop(tree / "bin")
    _wrap_with(monkeypatch, lop)
    monkeypatch.setenv("PYTHONPATH", str(tree))
    launched, _, _ = _main_run(tree, monkeypatch, capsys, "--memory-mb", "300")
    heavy_prefix = [str(lop), "services", "heavy", "run", "--"]
    assert launched[0][:5] == heavy_prefix
    scope_argv = launched[0][5:]  # what `heavy run` runs in its scope
    monkeypatch.setattr(heavy_scope, "_host_total_mb", lambda: 32768)
    limits = heavy_scope.resolve_limits(scope_argv, _FakePopen.envs[0], cwd=str(tree))
    assert (limits.memory_max_mb, limits.memory_budget_mb) == (812, 300), scope_argv
    assert limits.memory_source in ("run_bounded", "run_bounded+inherited")
    # argv[0] is the interpreter that runs run_bounded, its first argument the script.
    assert Path(scope_argv[1]).name == "run_bounded.py"
    assert heavy_scope.heavy_lease._PYTHON.fullmatch(Path(scope_argv[0]).name), scope_argv
    payload = scope_argv[scope_argv.index("--") + 1 :]
    assert Path(payload[0]).name == "env"
    assert f"PYTHONPATH={affected_tests.PLUGIN_DIR}{os.pathsep}{tree}" in payload[1:3], payload
    # ...and the payload's pytest runs under that same interpreter.
    assert payload[payload.index("-m") - 1] == scope_argv[0], payload


def test_dry_run_lists_the_wrapped_command(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    lop = _fake_lop(tree / "bin")
    _wrap_with(monkeypatch, lop)
    launched, _, err = _main_run(tree, monkeypatch, capsys, "--dry-run", inherited="3000")
    assert launched == []
    planned = next(line for line in err.splitlines() if line.startswith("dry run, not launched:"))
    assert planned.startswith(f"dry run, not launched: {lop} services heavy run -- ")
    assert "run_bounded.py --contract=command-status --memory-mb 3000 --timeout" in planned


@pytest.mark.parametrize("case", ["missing-override", "no-lop-on-path", "old-lop", "opt-out"])
def test_without_heavy_run_the_run_proceeds_and_says_why(
    case: str,
    tree: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    extra: tuple[str, ...] = ()
    if case == "missing-override":
        why = f"${affected_tests.HEAVY_LOP_ENV}="  # the autouse fixture's missing path
    elif case == "no-lop-on-path":
        monkeypatch.delenv(affected_tests.HEAVY_LOP_ENV)
        empty = tree / "empty-bin"
        empty.mkdir()
        monkeypatch.setenv("PATH", str(empty))
        why = "no `lop` CLI on PATH"
    elif case == "old-lop":
        _wrap_with(
            monkeypatch, _fake_lop(tree / "bin"), broken="`lop services heavy run --help` exited 2"
        )
        why = "`lop services heavy run --help` exited 2"
    else:
        _wrap_with(monkeypatch, _fake_lop(tree / "bin"))
        extra = ("--no-heavy-run",)
        why = "opted out (--no-heavy-run / make test-affected HEAVY=0)"
    launched, out, err = _main_run(tree, monkeypatch, capsys, *extra)
    assert len(launched) == 1 and Path(launched[0][1]).name == "run_bounded.py"
    assert "--memory-mb" not in launched[0][: launched[0].index("--timeout")] or case
    plan = next(line for line in err.splitlines() if line.startswith("not under heavy run: "))
    assert why in plan and plan.endswith("; sampled guard only")
    assert f"- {plan}" in out
    # The run still happened and the verdict is pytest's.
    assert "**PASS**" in out


def test_find_lop_never_picks_this_checkouts_own(tmp_path: Path) -> None:
    root = tmp_path / "wt"
    own = _fake_lop(root / ".venv" / "bin")
    other = _fake_lop(tmp_path / "installed")
    env = {"PATH": os.pathsep.join([str(own.parent), str(other.parent)])}
    assert affected_tests.find_lop(env, root) == (str(other), "")
    lop, why = affected_tests.find_lop({"PATH": str(own.parent)}, root)
    assert lop is None and "skipped its own" in why and ".venv/bin/lop" in why


def test_heavy_cli_probe_reads_the_real_exit_status(tmp_path: Path) -> None:
    lop = _fake_lop(tmp_path / "bin")
    env = {**os.environ, "FAKE_LOP_LOG": str(tmp_path / "log")}
    assert affected_tests.heavy_cli_works(str(lop), env) == ""
    env["FAKE_LOP_HELP_RC"] = "2"
    assert affected_tests.heavy_cli_works(str(lop), env).endswith("exited 2")
    assert [c["argv"] for c in _fake_lop_calls(tmp_path / "log")] == [
        ["services", "heavy", "run", "--help"]
    ] * 2


def _proc_with_real_fds(root: Path, cgroup: str) -> Path:
    """A fake /proc whose cgroup is `cgroup` but whose fd table is the real one."""
    proc = root / "proc"
    (proc / "self").mkdir(parents=True, exist_ok=True)
    (proc / "self" / "cgroup").write_text(f"0::{cgroup}\n")
    (proc / "self" / "fd").symlink_to("/proc/self/fd")
    return proc


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="needs /proc fd links")
def test_an_inherited_lease_fd_is_shared_never_queued_behind(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The bash tool holds the slot and exports LOCAL_OPERATOR_HEAVY_LEASE:
    heavy run must get that fd (Popen closes all others) or it would queue
    behind this run's own caller until its queue limit."""
    monkeypatch.setattr(
        affected_tests, "PROC_ROOT", _proc_with_real_fds(tree / "p", "/app.slice/x")
    )
    lop = _fake_lop(tree / "bin")
    _wrap_with(monkeypatch, lop)
    lock = os.open(tree / "slot-0.lock", os.O_RDWR | os.O_CREAT, 0o600)
    other = os.open(tree / "elsewhere.txt", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        monkeypatch.setenv(affected_tests.HEAVY_LEASE_ENV, f"0:{lock}")
        launched, out, err = _main_run(tree, monkeypatch, capsys)
        assert launched[0][0] == str(lop)
        assert _FakePopen.kwargs_seen[0]["pass_fds"] == (lock,)
        assert "sharing heavy-job slot 0 the caller already holds" in err

        # A marker naming another file, or an fd not open here, cannot be
        # verified by heavy run: not wrapped, and said so.
        monkeypatch.setenv(affected_tests.HEAVY_LEASE_ENV, f"0:{other}")
        launched, _, err = _main_run(tree, monkeypatch, capsys)
        assert launched[0][0] != str(lop) and "not slot-0.lock" in err
        closed = 1000
        with pytest.raises(OSError):
            os.fstat(closed)
        monkeypatch.setenv(affected_tests.HEAVY_LEASE_ENV, f"0:{closed}")
        launched, _, err = _main_run(tree, monkeypatch, capsys)
        assert launched[0][0] != str(lop)
        assert f"names fd {closed}, which is not open in this process" in err
        assert "would queue behind this run's own caller; sampled guard only" in err
    finally:
        os.close(lock)
        os.close(other)


def test_inside_a_heavy_scope_already_the_run_is_not_wrapped_again(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _use_proc(monkeypatch, _fake_proc(tree / "fp", cgroup=SCOPE, limits=SCOPE_LIMITS))
    _wrap_with(monkeypatch, _fake_lop(tree / "bin"))
    launched, out, err = _main_run(tree, monkeypatch, capsys)
    assert Path(launched[0][1]).name == "run_bounded.py"
    assert "already inside `lop-heavy-1.scope`: an outer `lop services heavy run`" in err
    # The budget is already sized below that scope's MemoryMax.
    assert _after(launched[0], "--memory-mb") == str(int(6000 * 0.9))


_SCOPE_CG = "/user.slice/user-1000.slice/user@1000.service/app.slice/lop-heavy-0-77-1.scope"


def test_evidence_names_the_scope_and_memory_max_the_pytest_saw(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _wrap_with(monkeypatch, _fake_lop(tree / "bin"))
    # The plugin's session-start line, as the child pytest prints it.
    seen = f"test-affected: pytest pid 4242 cgroup {_SCOPE_CG} memory.max 4116709376\n"
    monkeypatch.setattr(_FakePopen, "summary", seen + "1 passed in 0.0s\n")
    _, out, err = _main_run(tree, monkeypatch, capsys, inherited="3926")
    line = (
        f"pytest cgroup: `{_SCOPE_CG}` memory.max 4116709376 (3926 MiB), inside a heavy run scope"
    )
    assert f"- {line}" in out and line in err


def test_wrapped_without_a_scope_says_sampled_guard_only(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _wrap_with(monkeypatch, _fake_lop(tree / "bin"))
    monkeypatch.setenv(affected_tests.HEAVY_SCOPE_ENV, "off")
    seen = "test-affected: pytest pid 1 cgroup /app.slice/x.service memory.max max\n"
    monkeypatch.setattr(_FakePopen, "summary", seen + "1 passed in 0.0s\n")
    _, out, err = _main_run(tree, monkeypatch, capsys)
    assert "LOCAL_OPERATOR_HEAVY_SCOPE=off, so heavy run makes no scope" in err
    assert (
        "- pytest cgroup: `/app.slice/x.service` memory.max max; not under a heavy run scope: "
        "LOCAL_OPERATOR_HEAVY_SCOPE=off; sampled guard only"
    ) in out


def test_a_queue_timeout_is_named_as_nothing_ran(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _wrap_with(monkeypatch, _fake_lop(tree / "bin"))
    monkeypatch.setattr(_FakePopen, "rc", affected_tests.EXIT_HEAVY_QUEUE_TIMEOUT)
    monkeypatch.setattr(_FakePopen, "summary", "")
    _, out, _ = _main_run(tree, monkeypatch, capsys, rc=affected_tests.EXIT_HEAVY_QUEUE_TIMEOUT)
    assert "heavy run gave up queueing for the slot (exit 75) and nothing ran" in out


def test_the_plugin_reads_its_own_cgroup_and_memory_max(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.pytest_plugins import affected_progress

    proc, cg = _fake_proc(tmp_path, cgroup=_SCOPE_CG, limits={_SCOPE_CG.lstrip("/"): "4116709376"})
    monkeypatch.setattr(affected_progress, "PROC_SELF_CGROUP", proc / "self" / "cgroup")
    monkeypatch.setattr(affected_progress, "CGROUP_ROOT", cg)
    assert affected_progress.cgroup_view() == {
        "pid": os.getpid(),
        "cgroup": _SCOPE_CG,
        "memory_max": "4116709376",
    }
    monkeypatch.setattr(affected_progress, "PROC_SELF_CGROUP", tmp_path / "absent")
    assert affected_progress.cgroup_view() is None


def _has_cgroup2() -> bool:
    # Read here, not through the script, so collection never depends on it.
    try:
        return any(line.startswith("0::") for line in Path("/proc/self/cgroup").read_text().split())
    except OSError:
        return False


@pytest.mark.skipif(not _has_cgroup2(), reason="needs cgroup v2 /proc/self/cgroup")
def test_a_real_pytest_reports_the_cgroup_it_runs_in(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    root.mkdir()
    (root / "pytest.ini").write_text("[pytest]\n")
    (root / "test_c.py").write_text("def test_c():\n    pass\n")
    record = tmp_path / "rec.jsonl"
    affected_tests.start_attempt(record, "h", "s", 1, resume=False)
    child = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "LOP_AFFECTED"))}
    affected_tests.record_env(child, record, None)
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-n", "0", "test_c.py"],
        cwd=root,
        env=child,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    seen = affected_tests.parse_cgroup_lines(done.stdout)
    # The child inherits this process's cgroup: no scope was made for it.
    assert [v["cgroup"] for v in seen] == [affected_tests.own_cgroup()]
    assert seen[0]["pid"].isdigit() and seen[0]["memory_max"]


@pytest.mark.skipif(shutil.which("make") is None, reason="needs GNU make")
def test_make_takes_heavy_0_from_the_command_line_only() -> None:
    rc, recipe = _make_n("HEAVY=0")
    assert rc == 0 and "--no-heavy-run" in recipe
    rc, recipe = _make_n(env_extra={"HEAVY": "0"})
    assert rc == 0 and "--no-heavy-run" not in recipe
    rc, recipe = _make_n("HEAVY=1")
    assert rc == 0 and "--no-heavy-run" not in recipe and "HEAVY must be" not in recipe
    rc, recipe = _make_n("HEAVY=no")
    assert "HEAVY must be 1 or 0 (got 'no')\" >&2; exit 2" in recipe
    assert "--no-heavy-run" not in recipe


def _committed_alpha_tree(
    tmp_path: Path, test_body: str = "def test_x():\n    pass\n"
) -> tuple[Path, dict[str, str]]:
    root = _tree(
        tmp_path / "repo",
        {
            ".gitignore": ".venv/\n.pytest_cache/\n__pycache__/\n",
            "local_operator/__init__.py": "",
            "local_operator/alpha.py": "X = 1\n",
            "tests/unit/test_alpha.py": test_body,
        },
    )
    env = _env(tmp_path)
    for argv in (("init", "-q", "-b", "main"), ("add", "-A"), ("commit", "-qm", "base")):
        _git(root, env, *argv)
    _venv(root / ".venv", root)
    return root, env


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="needs /proc fd links")
def test_cli_runs_under_a_fake_lop_on_path_with_the_inherited_fd(tmp_path: Path) -> None:
    """The script as a process: `lop` found on PATH (no override), probed,
    and given the bash tool's lease fd through a real Popen."""
    root, env = _committed_alpha_tree(tmp_path)
    lop = _fake_lop(tmp_path / "fakebin")
    log = tmp_path / "lop.log"
    env.pop(affected_tests.HEAVY_LOP_ENV, None)
    env.update(PATH=f"{lop.parent}{os.pathsep}{env['PATH']}", FAKE_LOP_LOG=str(log))
    # Hermetic inside a `lop-heavy-*` scope (where the suite now runs by
    # default): the script reads a /proc whose cgroup is no heavy scope, so
    # it does not take "already inside" and skip the very `lop` under test.
    # The fd table stays the real one: the lease fd check reads it.
    env[affected_tests.PROC_ROOT_ENV] = str(_proc_with_real_fds(tmp_path / "p", "/app.slice/x"))
    # The worktree convention (PYTHONPATH=<tree>): kept from `lop`, handed on.
    env["PYTHONPATH"] = str(root)
    # A caller WITHOUT the notification gate: `lop` must get it from the
    # script, not by inheriting this suite's armed environment.
    env.pop(affected_tests.NO_NOTIFICATIONS_ENV, None)
    lock = os.open(tmp_path / "slot-0.lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        env[affected_tests.HEAVY_LEASE_ENV] = f"0:{lock}"
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--root", str(root), "--no-guards", "--evidence"]
            + ["--memory-mb", "1024", "tests/unit/test_alpha.py"],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
            pass_fds=(lock,),
        )
    finally:
        os.close(lock)
    assert result.returncode == 0, result.stdout + result.stderr
    calls = _fake_lop_calls(log)
    assert [c["argv"] for c in calls[:1]] == [["services", "heavy", "run", "--help"]]
    run = calls[1]["argv"]
    assert run[:4] == ["services", "heavy", "run", "--"]
    # run_bounded is the scope's program; the payload gets PYTHONPATH after its `--`.
    assert _bounded_at(run) == 5
    payload = run[run.index("--timeout") + 3 :]
    assert Path(payload[0]).name == "env"
    assert f"PYTHONPATH={affected_tests.PLUGIN_DIR}{os.pathsep}{root}" in payload[1:]
    assert _after(run, "--memory-mb") == "1024"
    assert calls[1]["lease_fd_open"] is True
    # Neither the probe nor the run's `lop` saw the worktree's PYTHONPATH.
    assert [c["pythonpath"] for c in calls] == [None, None]
    # ...and both ran with notifications gated off (the probe and the launch).
    assert [c["no_notifications"] for c in calls] == ["1", "1"]
    # ...yet the payload's pytest loaded the progress plugin through it.
    assert "- completed: 1 of 1 collected" in result.stdout
    assert "sharing heavy-job slot 0 the caller already holds" in result.stdout
    if affected_tests.own_cgroup():
        assert f"- pytest cgroup: `{affected_tests.own_cgroup()}` memory.max " in result.stdout


def _real_heavy_lop() -> str | None:
    lop = shutil.which("lop")
    if lop is None or os.path.realpath(lop).startswith(str(REPO_ROOT.resolve()) + os.sep):
        return None
    if affected_tests.heavy_cli_works(lop, os.environ):
        return None
    return lop


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="systemd scopes are Linux-only")
def test_real_heavy_run_with_an_isolated_lease_dir(tmp_path: Path) -> None:
    """ONE real `lop services heavy run`, against a lease dir of its own
    (LOCAL_OPERATOR_CONFIG_DIR), so it never takes the node's real slot."""
    lop = _real_heavy_lop()
    if lop is None:
        pytest.skip("no installed `lop` with `services heavy run` outside this checkout")
    root, env = _committed_alpha_tree(tmp_path)
    config = tmp_path / "lop-config"
    env.update({affected_tests.HEAVY_LOP_ENV: lop, "LOCAL_OPERATOR_CONFIG_DIR": str(config)})
    # Inside a `lop-heavy-*` scope (the suite's default now) the script must
    # still wrap, so it reads a /proc that is not in one; heavy run itself
    # then sees the real outer scope and declines to nest a second (the
    # "not under a heavy run scope" branch below), which is its contract.
    env[affected_tests.PROC_ROOT_ENV] = str(_proc_with_real_fds(tmp_path / "p", "/app.slice/x"))
    env.pop(affected_tests.HEAVY_LEASE_ENV, None)
    env.pop(affected_tests.RESOLVED_MEMORY_MB_ENV, None)
    result = _script(root, env, "--evidence", "--memory-mb", "1024", "tests/unit/test_alpha.py")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "takes the node's heavy-job slot" in result.stdout
    trail = config / "run" / "heavy-jobs" / "heavy-lease.jsonl"
    rows = [json.loads(line) for line in trail.read_text().splitlines()]
    release = [row for row in rows if row["event"] == "release"]
    assert len(release) == 1 and release[0]["exit"] == 0
    if release[0].get("contained") == "scope":
        # `--memory-mb 1024` is the run's BUDGET; the release row's
        # `memory_max_mb` is the scope's kernel MemoryMax, which #5026 derives
        # from it through the shared ceiling rule (headroom, capped at half of
        # RAM). Computed through that same function on this host, never pinned:
        # the bare budget is what a pre-#5026 `lop` recorded.
        limit_mb = scope_ceiling(1024).limit_mb
        assert release[0]["memory_max_mb"] == limit_mb
        memory_max = f"{limit_mb * 1024 * 1024} ({limit_mb} MiB)"
        assert f".scope` memory.max {memory_max}, inside a heavy run scope" in result.stdout
    elif affected_tests.heavy_scope_of(affected_tests.own_cgroup()):
        # Nested: pytest ran in the OUTER scope, and the evidence names it.
        outer = affected_tests.own_cgroup()
        assert f"- pytest cgroup: `{outer}` memory.max " in result.stdout
        assert "inside a heavy run scope" in result.stdout
    else:
        assert "not under a heavy run scope" in result.stdout


# --- #5024 Wave 1 remediation ----------------------------------------------
#
# Each test below fails on 56b6e2e2c (the head Wave 1 reviewed), except the
# last, which pins the plugin behaviour the F2 diagnosis rests on.


def test_find_lop_skips_relative_path_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """m1: a relative PATH entry names another directory at launch (cwd=root)
    than at the check (our cwd), so it is never a candidate."""
    root = tmp_path / "wt"
    root.mkdir()
    _fake_lop(tmp_path / "bin")
    installed = _fake_lop(tmp_path / "installed")
    monkeypatch.chdir(tmp_path)
    for relative in ("bin", ""):  # "" is POSIX for "."
        env = {"PATH": os.pathsep.join([relative, str(installed.parent)])}
        assert affected_tests.find_lop(env, root) == (str(installed), "")
    lop, why = affected_tests.find_lop({"PATH": "bin"}, root)
    assert lop is None and why == "no `lop` CLI on PATH"


def test_lop_never_inherits_interpreter_injection_but_the_payload_does() -> None:
    """m2, as a unit: what `lop` runs with, and what the payload gets back."""
    env = {"PATH": "/usr/bin:/bin", "PYTHONPATH": "/wt", "PYTHONHOME": "/h", "KEEP": "1"}
    assert affected_tests.lop_env(env) == {
        "PATH": "/usr/bin:/bin",
        "KEEP": "1",
        affected_tests.NO_NOTIFICATIONS_ENV: affected_tests.NO_NOTIFICATIONS_VALUE,
    }
    wrapped = affected_tests.HeavyPlan(line="x", prefix=("lop", "services", "heavy", "run", "--"))
    prefix, restore, launch_env = affected_tests.launch_argv(wrapped, env)
    # heavy run's argv alone goes before run_bounded; the `env` hop is the
    # payload's, after run_bounded's `--` (see bounded_command).
    assert prefix == list(wrapped.prefix)
    assert Path(restore[0]).name == "env"
    assert restore[1:] == ["PYTHONPATH=/wt", "PYTHONHOME=/h"]
    assert launch_env == affected_tests.lop_env(env)
    # Nothing to hand back: no `env` hop at all.
    assert affected_tests.launch_argv(wrapped, {"PATH": "/bin"})[:2] == (list(wrapped.prefix), [])
    # Not wrapped: the payload is the direct child and keeps everything.
    plain = affected_tests.HeavyPlan(line="x")
    assert affected_tests.launch_argv(plain, env) == ([], [], env)


def test_lop_env_always_gates_notifications_with_the_products_switch() -> None:
    """`lop` (the heavy-run launch and its --help probe) is a local-operator
    process: a test runner must never let it notify the operator. Forced, not
    defaulted: an empty inherited value would read as "notifications on"."""
    from local_operator.tui.notify import ENV_DISABLE, ENV_DISABLE_VALUE

    # The script is stdlib-only, so it spells the switch as a literal: pin it.
    assert (affected_tests.NO_NOTIFICATIONS_ENV, affected_tests.NO_NOTIFICATIONS_VALUE) == (
        ENV_DISABLE,
        ENV_DISABLE_VALUE,
    )
    for inherited in ({}, {ENV_DISABLE: ""}, {ENV_DISABLE: "1"}):
        built = affected_tests.lop_env({"PATH": "/bin", **inherited})
        assert built[ENV_DISABLE] == ENV_DISABLE_VALUE, inherited
    wrapped = affected_tests.HeavyPlan(line="x", prefix=("lop", "services", "heavy", "run", "--"))
    assert affected_tests.launch_argv(wrapped, {"PATH": "/bin"}).env[ENV_DISABLE] == "1"


def test_the_heavy_cli_probe_runs_gated_and_without_the_callers_pythonpath(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The probe `plan_heavy_run` really calls gets the gated `lop` env."""
    monkeypatch.setattr(affected_tests, "PROC_ROOT", tmp_path / "noproc")
    monkeypatch.setenv(affected_tests.HEAVY_LOP_ENV, str(_fake_lop(tmp_path / "bin")))
    log = tmp_path / "log"
    dropped = (affected_tests.NO_NOTIFICATIONS_ENV, affected_tests.HEAVY_LEASE_ENV)
    env = {k: v for k, v in os.environ.items() if k not in dropped}
    env.update(PYTHONPATH=str(tmp_path), FAKE_LOP_LOG=str(log))
    plan = affected_tests.plan_heavy_run(env, tmp_path, opt_out=False)
    assert plan.wrapped, plan.line
    calls = _fake_lop_calls(log)
    assert [c["argv"] for c in calls] == [["services", "heavy", "run", "--help"]]
    assert calls[0]["no_notifications"] == "1" and calls[0]["pythonpath"] is None


def test_the_heavy_cli_probe_runs_without_the_callers_pythonpath(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(affected_tests, "PROC_ROOT", tmp_path / "noproc")
    monkeypatch.setenv(affected_tests.HEAVY_LOP_ENV, str(_fake_lop(tmp_path / "bin")))
    seen: list[dict[str, str]] = []

    def probe(lop: str, env: Any) -> str:
        seen.append(dict(env))
        return ""

    env = {**os.environ, "PYTHONPATH": str(tmp_path)}
    plan = affected_tests.plan_heavy_run(env, tmp_path, opt_out=False, probe=probe)
    assert plan.wrapped and seen and "PYTHONPATH" not in seen[0]


def test_wrapped_without_any_cgroup_report_says_no_scope_evidence() -> None:
    """m3: Darwin / no cgroup v2 under heavy run: no line may imply a ceiling."""
    wrapped = affected_tests.HeavyPlan(line="x", prefix=("lop",))
    line = affected_tests.containment_line(wrapped, [], {}, 0)
    assert line.endswith("; no scope evidence; sampled guard only"), line
    plain = affected_tests.containment_line(affected_tests.HeavyPlan(line="x"), [], {}, 0)
    assert "no scope evidence" not in plain


#: heavy run's release row for a scope the kernel OOM-killed, as node-2's
#: trail recorded it in #5024's probe (pid swapped for the fake Popen's).
_OOM_ROW = {
    "event": "release",
    "slot": 0,
    "held_s": 167.193,
    "exit": 143,
    "pid": _FakePopen.pid,
    "label": "python",
    "memory_max_mb": 600,
    "memory_source": "run_bounded+inherited",
    "unit": "lop-heavy-0-4242-1796843333511.scope",
    "result": "oom-kill",
    "contained": "scope",
    "oom_kills": 1,
}
_OOM_LINE = (
    "the heavy-run scope lop-heavy-0-4242-1796843333511.scope was killed at its memory "
    "limit of 600 MiB (kernel oom-kill); raise MEMORY_MB or narrow the selection"
)


def _trail(config: Path, *rows: dict[str, Any]) -> None:
    path = config / "run" / "heavy-jobs" / "heavy-lease.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write('{"torn half of an older row"\n')
        fh.writelines(json.dumps(row) + "\n" for row in rows)


@pytest.mark.parametrize("case", ["oom", "other-pid", "before-launch", "no-row", "clean-exit"])
def test_a_scope_oom_kill_is_named_from_heavy_runs_release_row(
    case: str,
    tree: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """F3: an OOM-killed scope leaves no pytest output; heavy run's release
    row for OUR launch (pid, after the launch) says what happened."""
    config = tree / "cfg"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    _wrap_with(monkeypatch, _fake_lop(tree / "bin"))
    later = time.time() + 5  # heavy run writes it after the launch
    row = {**_OOM_ROW, "ts": later}
    if case == "other-pid":
        row["pid"] = 999_999  # another holder's OOM, same trail
    elif case == "before-launch":
        row["ts"] = time.time() - 3600  # our pid, reused: an old run's row
    elif case == "clean-exit":
        row.update(result="success", oom_kills=0, exit=0)
    if case != "no-row":
        _trail(config, {"event": "take", "pid": _FakePopen.pid, "ts": later}, row)
    rc = 0 if case == "clean-exit" else 143
    monkeypatch.setattr(_FakePopen, "rc", rc)
    monkeypatch.setattr(_FakePopen, "summary", "" if rc else "1 passed in 0.0s\n")
    _, out, err = _main_run(tree, monkeypatch, capsys, rc=rc)
    if case == "oom":
        assert _OOM_LINE in err and f"- {_OOM_LINE}" in out
        assert "**FAIL (rc=143)** — no pytest summary parsed" in out
    elif case == "clean-exit":
        assert "oom-kill" not in out + err and "outcome unknown" not in out + err
    else:
        assert "oom-kill" not in out + err
        unknown = (
            f"- heavy-run scope outcome unknown: no release row for heavy run pid "
            f"{_FakePopen.pid} in {config}/run/heavy-jobs/heavy-lease.jsonl"
        )
        assert unknown in out, out


def test_an_unwrapped_kill_never_reads_the_lease_trail(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tree / "cfg"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    _trail(config, {**_OOM_ROW, "ts": time.time() + 5})
    monkeypatch.setattr(_FakePopen, "rc", 143)
    monkeypatch.setattr(_FakePopen, "summary", "")
    _, out, err = _main_run(tree, monkeypatch, capsys, rc=143)
    assert "heavy-run scope" not in out + err


@pytest.mark.parametrize(
    ("budget", "warned"), [("600", True), ("1999", True), ("2000", False), ("0", False)]
)
def test_a_budget_below_one_workers_need_is_warned_not_refused(
    budget: str,
    warned: bool,
    tree: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """F4: #5024's probe inherited 600 MiB, ran `-n 0` and was OOM-killed
    with no word that the budget, not the code, was short."""
    launched, out, err = _main_run(tree, monkeypatch, capsys, "--memory-mb", budget)
    assert len(launched) == 1  # never refused
    need = affected_tests.PER_WORKER_MB + affected_tests.CONTROLLER_MB
    warning = (
        f"WARNING: memory budget {budget} MiB is below one worker's measured need of "
        f"{need} MiB ({affected_tests.PER_WORKER_MB} MiB a worker + "
        f"{affected_tests.CONTROLLER_MB} MiB controller)"
    )
    assert (warning in err) is warned and (f"- {warning}" in out) is warned


def test_a_record_without_collection_never_reads_of_0() -> None:
    """F2 wording: done lines with no `collected` on record (the run ended
    first, or lost it): the total is unknown, never "of 0 collected"."""
    record = affected_tests.Record(attempts=1, done={f"t{i}": "passed" for i in range(721)})
    lines = affected_tests.record_lines(record, None)
    assert lines[0] == (
        "- completed: 721 done; collected total unknown (run ended before collection "
        "was recorded)"
    )
    assert not any("of 0 collected" in line for line in lines)
    assert "- **INCOMPLETE**: the record has no collection (the run ended first)" in lines


@pytest.mark.skipif(os.name == "nt", reason="flock is POSIX")
def test_a_record_another_run_holds_is_refused_before_it_is_touched(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """F2's cause: a second run of one head and selection truncated the
    record the first was still appending to (its `collected` line went)."""
    path = _seed_record(tree, "c" * 40, KILLED)
    before = path.read_text()
    fd, why = affected_tests.claim_record(path)
    assert fd is not None and fd >= 0 and why == ""
    try:
        launched, _, err = _main_run(tree, monkeypatch, capsys, rc=2)
        assert launched == [] and path.read_text() == before
        assert f"another run of this head and selection (pid {os.getpid()})" in err
        # A dry run plans only: never refused, never claims.
        _main_run(tree, monkeypatch, capsys, "--dry-run")
    finally:
        os.close(fd)
    # Released (as a killed holder's would be, by the kernel): runs again.
    launched, _, _ = _main_run(tree, monkeypatch, capsys)
    assert len(launched) == 1
    # ...and main() released its own claim on return.
    again, _ = affected_tests.claim_record(path)
    assert again is not None and again >= 0
    os.close(again)


@pytest.mark.skipif(os.name == "nt", reason="flock is POSIX")
def test_two_concurrent_cli_runs_never_mix_their_records(tmp_path: Path) -> None:
    """F2 on the real path: run A holds its record while its test runs; run
    B of the same head and selection is refused, and A's totals stay A's."""
    gate = tmp_path / "gate"
    body = (
        "import os, time\n\n\ndef test_x():\n"
        "    deadline = time.time() + 120\n"
        f"    while not os.path.exists({str(gate)!r}) and time.time() < deadline:\n"
        "        time.sleep(0.05)\n"
    )
    root, env = _committed_alpha_tree(tmp_path, body)
    cmd = [sys.executable, str(SCRIPT), "--root", str(root), "--no-guards", "--evidence"]
    cmd += ["--no-heavy-run", "tests/unit/test_alpha.py"]

    def spawn() -> subprocess.Popen[str]:
        return subprocess.Popen(
            cmd, cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )

    first = spawn()
    second: subprocess.Popen[str] | None = None
    try:
        records = root / ".git" / "lop-affected" / "main"
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline and first.poll() is None:
            if any('"collected"' in p.read_text() for p in records.glob("*.jsonl")):
                break
            time.sleep(0.05)
        assert first.poll() is None, first.communicate()
        second = spawn()
        try:
            # Refused at once. The pre-fix script instead truncated A's
            # record and waited on the gate too.
            second.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass
    finally:
        gate.touch()
    assert second is not None
    out_b, err_b = second.communicate(timeout=120)
    out_a, err_a = first.communicate(timeout=120)
    assert second.returncode == 2, out_b + err_b
    assert "another run of this head and selection" in err_b
    assert first.returncode == 0, out_a + err_a
    assert "- completed: 1 of 1 collected" in out_a


@pytest.mark.parametrize("workers", ["0", "1"])
def test_the_plugin_records_the_collected_total_before_any_result(
    tmp_path: Path, workers: str
) -> None:
    """Both modes write `collected` at collection finish, ahead of every
    `done`: in-process (`-n 0`) and xdist (`-n 1`). So a record with done
    lines and no `collected` was truncated by another run, not unrecorded."""
    root = tmp_path / "proj"
    root.mkdir()
    (root / "pytest.ini").write_text("[pytest]\n")
    (root / "test_c.py").write_text("def test_a():\n    pass\n\n\ndef test_b():\n    pass\n")
    record = tmp_path / "rec.jsonl"
    affected_tests.start_attempt(record, "h", "s", 1, resume=False)
    child = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "LOP_AFFECTED"))}
    affected_tests.record_env(child, record, None)
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-n", workers],
        cwd=root,
        env=child,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    kinds = [json.loads(line)["kind"] for line in record.read_text().splitlines()]
    assert kinds[:2] == ["attempt", "collected"], kinds
    assert kinds.count("collected") == 1 and kinds.count("done") == 2
    parsed = affected_tests.read_record(record, "h", "s")
    assert parsed is not None and parsed.last == (2, 2)
