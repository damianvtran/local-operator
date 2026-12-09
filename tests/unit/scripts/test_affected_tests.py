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
import subprocess
import sys
from pathlib import Path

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
    # The same goes for the interpreter's git-common-dir lookup and its
    # import probe (both real-path tested below). raising=False keeps these
    # helpers usable as a negative control against a script without them.
    monkeypatch.setattr(affected_tests, "_primary_checkout", lambda root: None, raising=False)
    monkeypatch.setattr(
        affected_tests,
        "probe_local_operator",
        lambda python, root, env: (0, str(root / "local_operator" / "__init__.py")),
        raising=False,
    )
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
    monkeypatch.setattr(affected_tests, "_primary_checkout", lambda root: None, raising=False)
    monkeypatch.setattr(
        affected_tests, "probe_local_operator", lambda *a: (0, str(tree / "x")), raising=False
    )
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


def _fake_python(path: Path, body: str = "", flags: str = "") -> Path:
    """An executable interpreter stand-in that execs the real one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'#!/bin/sh\n{body}exec "{sys.executable}" {flags}"$@"\n')
    path.chmod(0o755)
    return path


def _git(root: Path, env: dict[str, str], *argv: str) -> None:
    subprocess.run(["git", *argv], cwd=root, env=env, check=True, capture_output=True)


def _primary_with_worktree(tmp_path: Path) -> tuple[Path, Path, dict[str, str]]:
    """A primary checkout WITH a .venv and a `.worktrees/wt` WITHOUT one."""
    primary = _tree(
        tmp_path / "primary",
        {
            ".gitignore": ".venv/\n.worktrees/\n",
            "uv.lock": "version = 1\n",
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
    _fake_python(primary / ".venv" / "bin" / "python")
    return primary, primary / ".worktrees" / "wt", env


def test_worktree_without_a_venv_uses_the_primary_checkouts_interpreter(
    tmp_path: Path,
) -> None:
    primary, worktree, env = _primary_with_worktree(tmp_path)
    assert not (worktree / ".venv").exists()
    chosen = affected_tests.resolve_interpreter(worktree.resolve(), None, {})
    assert not isinstance(chosen, str)
    assert chosen.path == str(primary.resolve() / ".venv" / "bin" / "python")
    assert "primary checkout's .venv" in chosen.source

    # The real path: the worktree's evidence names the borrowed interpreter,
    # the import it proved, and that uv.lock matches.
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--root",
            str(worktree),
            "--no-guards",
            "--evidence",
            "tests/unit/test_alpha.py",
        ],
        cwd=worktree,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "**PASS** — 1 passed" in result.stdout
    line = next(x for x in result.stdout.splitlines() if x.startswith("- interpreter:"))
    assert "primary/.venv/bin/python" in line and "primary checkout's .venv" in line
    assert ".worktrees/wt/local_operator/__init__.py" in line
    assert "uv.lock: identical to" in line

    # Disclosed, never refused: a differing lock still runs.
    (worktree / "uv.lock").write_text("version = 2\n")
    assert "**DIFFERS**" in affected_tests.lock_disclosure(
        worktree.resolve(), str(primary.resolve() / ".venv" / "bin" / "python")
    )


def test_test_python_wins_over_every_venv(tmp_path: Path) -> None:
    primary, worktree, _ = _primary_with_worktree(tmp_path)
    _fake_python(worktree / ".venv" / "bin" / "python")
    named = _fake_python(tmp_path / "elsewhere" / "python3")
    chosen = affected_tests.resolve_interpreter(
        worktree.resolve(), None, {"TEST_PYTHON": str(named)}
    )
    assert not isinstance(chosen, str)
    assert chosen.path == str(named) and chosen.source == "$TEST_PYTHON"
    # Without it, the worktree's own .venv beats the primary's.
    own = affected_tests.resolve_interpreter(worktree.resolve(), None, {})
    assert not isinstance(own, str) and own.source == "this checkout's .venv"
    # A named interpreter that does not exist is an error, not a fall-through.
    missing = affected_tests.resolve_interpreter(
        worktree.resolve(), None, {"TEST_PYTHON": str(tmp_path / "nope")}
    )
    assert isinstance(missing, str) and "TEST_PYTHON" in missing


def test_an_interpreter_importing_a_foreign_local_operator_is_refused(
    tmp_path: Path,
) -> None:
    root = _tree(
        tmp_path / "repo",
        {
            "local_operator/__init__.py": "",
            "tests/unit/test_alpha.py": "def test_a():\n    assert True\n",
        },
    )
    foreign = _tree(tmp_path / "foreign", {"local_operator/__init__.py": ""})
    # `-P` drops the cwd entry and PYTHONPATH is replaced: this interpreter
    # imports the OTHER checkout, as a shadowing editable install would.
    python = _fake_python(
        tmp_path / "bin" / "python", f'PYTHONPATH="{foreign}"; export PYTHONPATH\n', "-P "
    )
    env = _env(tmp_path)
    env["TEST_PYTHON"] = str(python)
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--root",
            str(root),
            "--no-guards",
            "--evidence",
            "tests/unit/test_alpha.py",
        ],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 2, result.stdout + result.stderr
    assert "refusing" in result.stderr
    assert "foreign/local_operator/__init__.py" in result.stderr
    assert "## Targeted test evidence" not in result.stdout
    # Never ran: no pytest summary anywhere.
    assert "passed" not in result.stdout + result.stderr

    # And an explicitly named interpreter that does not exist exits 2 too.
    env["TEST_PYTHON"] = str(tmp_path / "nope")
    missing = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--root",
            str(root),
            "--no-guards",
            "--run",
            "tests/unit/test_alpha.py",
        ],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert missing.returncode == 2 and "TEST_PYTHON" in missing.stderr
