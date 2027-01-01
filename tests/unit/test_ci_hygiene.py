"""Guards for CI topology, lint formatters, test sharding, and serial controls."""

from __future__ import annotations

import ast
import functools
import json
import os
import re
import shlex
import stat
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path
from typing import Any

import pytest

from scripts import check_serial_controls, shard_tests
from tests.unit import _ci_hygiene_helpers as _helpers
from tests.unit._ci_hygiene_helpers import (  # noqa: F401
    CI_SCOPE_REL,
    CI_YML,
    DARWIN_STEP_ID,
    DEPENDENCY_DIFF,
    E2E_STEP_ID,
    FULL_SUITE_JOBS,
    FULL_SUITE_YML,
    MAKEFILE,
    ORDINARY_STEP_ID,
    PYPROJECT,
    REPO,
    SERIAL_STEP_ID,
    VERSION_BUMP_DIFF,
    _changes_run,
    _ci_jobs,
    _commit_all,
    _eval_full_shard_fallback,
    _eval_pr_conditional_bool,
    _eval_pr_conditional_matrix,
    _executed_program,
    _git_run,
    _if,
    _job_evidence,
    _load_yaml_cached,
    _make_repo,
    _makefile_recipe_blocks,
    _makefile_recipes,
    _needs,
    _pr_jobs,
    _pytest_steps,
    _read_flags,
    _run_step,
    _scope,
    _steps,
    _strip_cost_gate_clauses,
    _tool_key,
)


def test_tui_e2e_does_not_need_the_unit_suite_or_pip_audit() -> None:
    """The freeze guard must still run when `test` is red.

    `needs: test` is how GitHub Actions *skips* a job, not how it waits
    politely. A skipped freeze guard is indistinguishable from a passing
    one on the PR checks list. `pip-audit` has the same shape: a CVE
    published today would skip the macOS resume-liveness assertion on an
    unmodified tree. lint/type-check stay — they are cheap syntax gates
    and a broken install is not a freeze.

    `changes` was added by the scope-gating change (A15) and does not weaken
    either claim: it is the classifier, it always runs, and a job that `needs:`
    it is skipped only through the `tui` flag — whose predicate is deliberately
    equal to `unit`, so the guard cannot be narrowed away from the unit suite
    by this route. The re-stated defect is unchanged: `test` and `pip-audit`
    are absent, and adding either back fails here.
    """
    needs = _needs("tui-e2e")
    assert "test" not in needs, (
        "tui-e2e needs `test`, so a flaky unit suite skips the freeze "
        "guard (the #428 defect, observed on PR #426)"
    )
    assert "pip-audit" not in needs, (
        "tui-e2e needs `pip-audit`, so a newly-published CVE skips the "
        "freeze guard — the same latent disarm as `needs: test`"
    )
    # Only the classifier since the move to full-suite.yml: lint/type-check
    # are PR-only jobs, and every commit on `main` already passed them.
    # Plus the #4074 COST gate (`precondition`, fast CI known green): a cost
    # prerequisite is not a unit-suite dependency. `test`/`pip-audit` stay banned.
    assert needs == {"changes", *_scope().COST_GATES}, (
        f"tui-e2e.needs={sorted(needs)!r}; expected the classifier plus the cost "
        "gate (full-suite.yml has no lint/type-check jobs to depend on)"
    )


def test_cli_and_server_sanity_still_wait_on_the_cheap_gates() -> None:
    """Consolidated live-LLM sanity job waits on lint, then runs alongside type-check/guards."""
    expected = {"changes", "lint"}
    assert (
        _needs("live-sanity") == expected
    ), "live-sanity.needs drifted; live-LLM jobs must wait on lint before spending tokens"


@pytest.mark.parametrize(
    ("case", "expected_exit", "message"),
    [
        ("exact", 0, "CLI sanity test passed successfully"),
        ("newline", 0, "CLI sanity test passed successfully"),
        ("scratchpad", 1, "Probe file was not created"),
        ("cwd", 1, "Probe file was not created"),
        ("missing", 1, "Probe file was not created"),
        ("wrong", 1, "does not contain exactly 'hello world'"),
        ("tool-error", 1, "synthetic CLI error"),
    ],
)
def test_cli_sanity_checks_the_destination_named_in_the_live_prompt(
    tmp_path: Path, case: str, expected_exit: int, message: str
) -> None:
    # Exercise the actual workflow shell, not a copy of its assertions. The
    # stand-in gets the destination only from the prompt; CI owns the live call.
    step = next(step for step in _steps("live-sanity") if step.get("name") == "Run CLI Sanity Test")
    run = tmp_path / "run.sh"
    run.write_text(step["run"], encoding="utf-8")
    subprocess.run(["bash", "-n", str(run)], check=True, timeout=10)

    runner_temp = tmp_path / "runner temp"
    runner_temp.mkdir()
    stub = tmp_path / "local-operator"
    stub.write_text(
        """#!/usr/bin/env bash
        set -euo pipefail
        [[ "$*" == *"exec --yolo"* ]] || exit 90
        IFS="'" read -r _ probe _ <<< "${!#}"
        [[ "$probe" == "$RUNNER_TEMP"/cli-sanity.*/probe.txt ]] || exit 91
        case "$PROBE_CASE" in
          exact) printf 'hello world' > "$probe" ;;
          newline) printf 'hello world\\n' > "$probe" ;;
          scratchpad) mkdir scratchpad; printf 'hello world' > scratchpad/probe.txt ;;
          cwd) printf 'hello world' > probe.txt; cp probe.txt test.txt ;;
          missing) ;;
          wrong) printf 'not hello world\\n' > "$probe" ;;
          tool-error) printf 'hello world' > "$probe"; echo 'synthetic CLI error'; exit 3 ;;
        esac
        """,
        encoding="utf-8",
    )
    stub.chmod(0o755)
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", str(run)],
        cwd=tmp_path,
        env={
            "PATH": f"{tmp_path}:{os.defpath}",
            "RUNNER_TEMP": str(runner_temp),
            "PROBE_CASE": case,
        },
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == expected_exit, (result.stdout, result.stderr)
    assert message in result.stdout


def test_type_check_does_not_force_latest_pyright() -> None:
    """FORCE_VERSION=latest ignores the bundled analyzer.

    That is how CI drifted onto npm 1.1.413 while pip resolved 1.1.411
    and the lint job (which never ran pyright) pinned 1.1.408. The pin
    lives in the dev extra; bump that, not an env override.
    """
    job = _ci_jobs()["type-check"]
    assert isinstance(job, dict)
    env = job.get("env") or {}
    assert "PYRIGHT_PYTHON_FORCE_VERSION" not in env, (
        "type-check sets PYRIGHT_PYTHON_FORCE_VERSION, which downloads "
        "whatever npm currently calls latest instead of the pinned "
        f"analyzer (env={env!r})"
    )
    # The lint job used to install pyright==1.1.408 and never invoke it.
    # A third unused pin is how the versions diverged in the first place.
    lint_install = "\n".join(step.get("run", "") for step in _steps("lint"))
    assert "pyright" not in lint_install, (
        "lint job still installs pyright — it does not run it, and a "
        "second pin is how 1.1.408 / 1.1.411 / latest coexisted"
    )


def test_dev_extra_pins_the_same_pyright_the_type_check_job_installs() -> None:
    """One version across the extra, the local gate, and CI.

    An unpinned `pyright` in the extra is what let FORCE_VERSION=latest
    and a leftover lint-job pin silently disagree.
    """
    extras = tomllib.loads(PYPROJECT.read_text())["project"]["optional-dependencies"]["dev"]
    pins = [dep for dep in extras if dep.startswith("pyright")]
    assert pins == ["pyright==1.1.414"], (
        f"dev extra pyright pin drifted: {pins!r}. Bump this together "
        "with the exclude-superset guard, not by setting FORCE_VERSION."
    )


def test_configured_pyright_excludes_are_a_superset_of_the_running_defaults() -> None:
    """`exclude` replaces pyright's built-in defaults, it does not extend them.

    The running analyzer reports those defaults on `--verbose` as
    `Auto-excluding <pattern>` — that is a behavioural source, not a
    restatement of an upstream constant we would then have to keep in
    sync by hand. If a future pyright adds a fourth default, this test
    goes red until we restate it.

    The probe runs against an empty config so our restated `exclude`
    cannot mask a missing default: with `exclude` set, pyright does not
    auto-exclude anything (the replacement semantics this test exists
    to catch).
    """
    configured = set(tomllib.loads(PYPROJECT.read_text())["tool"]["pyright"]["exclude"])
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "pyrightconfig.json").write_text("{}")
        proc = subprocess.run(
            [sys.executable, "-m", "pyright", "--verbose", "."],
            cwd=tmp,
            capture_output=True,
            text=True,
            check=False,
        )
    auto = {
        line.split("Auto-excluding ", 1)[1].strip()
        for line in (proc.stdout + proc.stderr).splitlines()
        if "Auto-excluding " in line
    }
    assert auto, (
        "pyright --verbose printed no Auto-excluding lines; the "
        "defaults probe cannot see drift if the analyzer stopped "
        f"reporting them (rc={proc.returncode}, stderr={proc.stderr!r})"
    )
    missing = sorted(auto - configured)
    assert not missing, (
        f"[tool.pyright] exclude is missing pyright's built-in "
        f"defaults {missing}. exclude REPLACES the defaults, so these "
        "patterns are currently type-checked. Restate them alongside "
        f"`docs`. configured={sorted(configured)}"
    )


def test_pipeline_does_not_swallow_a_126_from_a_broken_console_script() -> None:
    """`cmd | tail` reports tail's 0 even when cmd failed.

    That is the #423 mechanism: a stale shebang makes `.venv/bin/black`
    fail (macOS bash: 126 "bad interpreter"; Linux bash: 127 "required
    file not found"), and a gate script that pipes the output looks
    green because it reports `tail`'s 0. The documented gates
    (`python -m`, `uvx`) and `make lint`/`format`/`type-check` must
    not be that pipeline.

    Pinning rc==126 is how this assertion passed on macOS 3.14, then
    failed on CI 3.12 (PATH continuation found the real flake8, rc=0)
    and CI 3.13 (absolute path, rc=127). The defect is the swallow,
    not the errno. Accept any non-zero from the fake as "the script
    failed"; assert the pipeline then reports 0.

    The fake is a unique name invoked by absolute path. Linux
    bash/dash continue searching PATH after a bad shebang, so a fake
    named `flake8` on PATH is skipped and the real flake8 runs —
    which is not the defect.
    """
    with tempfile.TemporaryDirectory() as tmp:
        fake = Path(tmp) / "lop-stale-script"
        # A shebang pointing at a path that does not exist is how the
        # real console scripts fail after a worktree is deleted. The
        # body is unreachable on purpose.
        fake.write_text("#!/this/interpreter/does/not/exist\n")
        fake.chmod(fake.stat().st_mode | stat.S_IXUSR)

        # Direct execve of a missing-interpreter shebang raises
        # FileNotFoundError; a gate script sees the *shell*
        # translation. Drive bash explicitly so we are not at the
        # mercy of `/bin/sh` being dash vs bash.
        bash = ["/bin/bash", "-c"]
        direct = subprocess.run(
            [*bash, f"{fake} --version"],
            capture_output=True,
            text=True,
        )
        assert direct.returncode != 0, (
            "the fake succeeded at its own boundary "
            f"(rc={direct.returncode}, stderr={direct.stderr!r}); "
            "the rest of this test is not exercising the defect"
        )

        piped = subprocess.run(
            [*bash, f"{fake} --version | tail -1"],
            capture_output=True,
            text=True,
        )
        assert piped.returncode == 0, (
            "the #423 mechanism itself changed: a failing console "
            "script inside a pipeline no longer reports 0 "
            f"(direct rc={direct.returncode}, piped rc={piped.returncode}). "
            "If shells started honouring pipefail by default this "
            "test would need rewriting, but the Makefile still must "
            "not pipe."
        )

        # `python -m` looks up the module on sys.path; it never execs
        # a console-script shebang. Pointing PATH at the fake must
        # therefore not change the module invocation's rc.
        env = {**os.environ, "PATH": tmp + os.pathsep + os.environ.get("PATH", "")}
        via_module = subprocess.run(
            [sys.executable, "-m", "flake8", "--version"],
            env=env,
            capture_output=True,
            text=True,
        )
        assert via_module.returncode == 0, (
            "`python -m flake8` consulted the stale PATH shebang "
            f"(rc={via_module.returncode}, stderr={via_module.stderr!r})"
        )


def test_makefile_quality_targets_do_not_invoke_console_scripts() -> None:
    """`make lint` used to be a bare `flake8`, which is the 126 path.

    After this change the quality targets go through `python -m` / `uvx`,
    matching AGENTS.md. A regression to `black .` / `flake8` / `pyright`
    re-exposes every agent on this machine to a swallowed 126.
    """
    recipes = _makefile_recipes()
    for tool in ("black", "flake8", "isort", "pyright"):
        # A recipe whose first token is the tool name is the console
        # script. `python -m flake8` and `uvx --from black==… black`
        # have a different first token.
        bare = [r for r in recipes if r == tool or r.startswith(tool + " ")]
        assert not bare, (
            f"Makefile still invokes the `{tool}` console script "
            f"({bare!r}); that is the #423 shebang path. Use "
            "`python -m` or `uvx`."
        )
        # `check-changed` (A11) reaches its gates through the classifier, so the
        # first-token rule above cannot see a `.venv/bin/<tool>` written into its
        # recipe. Assert the path directly: an absolute console-script path is
        # the same 126 trap whichever recipe spells it.
        absolute = [r for r in recipes if f".venv/bin/{tool}" in r]
        assert not absolute, (
            f"a Makefile recipe calls `.venv/bin/{tool}` ({absolute!r}); a "
            "stale shebang there exits 126, which a pipeline swallows"
        )


def test_tui_e2e_still_runs_on_macos() -> None:
    """The freeze is a macOS/BSD property; PR merge gates and 6-hourly batches
    run Linux-only while nightly schedule, main push, and workflow_dispatch
    MUST still run macOS."""
    from scripts.fast_gate_check import HOURLY_CRON

    raw_os = _ci_jobs()["tui-e2e"]["strategy"]["matrix"]["os"]
    assert _eval_pr_conditional_matrix(raw_os, "pull_request") == ["ubuntu-latest"]
    assert _eval_pr_conditional_matrix(raw_os, "schedule", schedule=HOURLY_CRON) == [
        "ubuntu-latest"
    ]
    for event, sched in (("push", None), ("schedule", "17 7 * * *"), ("workflow_dispatch", None)):
        oses = _eval_pr_conditional_matrix(raw_os, event, schedule=sched)
        assert (
            "macos-latest" in oses
        ), f"tui-e2e lost its macOS leg on {event} ({sched}); os={raw_os!r}"


def test_every_e2e_shard_runs_on_both_platforms() -> None:
    """Nightly, main push, and workflow_dispatch run both ubuntu-latest and
    macos-latest across the full 4-shard e2e fallback; PR merge gates and
    6-hourly batches run ubuntu-latest."""
    from scripts.fast_gate_check import HOURLY_CRON

    matrix = _ci_jobs()["tui-e2e"]["strategy"]["matrix"]
    raw_os = matrix["os"]
    shards = _eval_full_shard_fallback(matrix["shard"])
    assert _eval_pr_conditional_matrix(raw_os, "pull_request") == ["ubuntu-latest"]
    assert _eval_pr_conditional_matrix(raw_os, "schedule", schedule=HOURLY_CRON) == [
        "ubuntu-latest"
    ]
    for event, sched in (("push", None), ("schedule", "17 7 * * *"), ("workflow_dispatch", None)):
        oses = _eval_pr_conditional_matrix(raw_os, event, schedule=sched)
        assert sorted(oses) == [
            "macos-latest",
            "ubuntu-latest",
        ], f"tui-e2e must run on macOS and ubuntu on {event} ({sched}); os={raw_os!r}"
    assert shards == [
        0,
        1,
        2,
        3,
    ], f"tui-e2e full-shard fallback must be [0, 1, 2, 3], got {shards!r}"
    # Negative controls: helper rejects malformed expressions.
    with pytest.raises(AssertionError):
        _eval_pr_conditional_matrix("${{ fromJSON(matrix.bad) }}", "push")
    dropped_macos = (
        "${{ fromJSON(github.event_name == 'pull_request' "
        "&& '[\"ubuntu-latest\"]' || '[\"ubuntu-latest\"]') }}"
    )
    assert _eval_pr_conditional_matrix(dropped_macos, "push") == ["ubuntu-latest"]


#: The trees CI shards, and the job whose matrix runs each one. Which tree a
#: job shards and how many shards it makes are READ from ci.yml (see
#: `_shard_plan`); this mapping only says which job owns which tree, and is
#: asserted to be exhaustive by `test_every_shard_matrix_job_uses_a_known_tree`.
SHARD_JOBS: dict[str, str] = {"test": "unit", "tui-e2e": "e2e"}

#: The job names the parametrized shard guards run against, sorted so a
#: failure names the job it is about in a stable order.
SHARD_JOB_IDS = sorted(SHARD_JOBS)


def _shard_step(job: str) -> dict[str, Any]:
    """`job`'s partition step dict, found by what it invokes.

    Found by the script it calls rather than by step NAME: a name is prose, so
    renaming a step would silently detach every assertion below from the thing
    it guards (the same mistake `_partition_step_run` used to make).
    """
    steps = [s for s in _steps(job) if "scripts/shard_tests.py" in (s.get("run") or "")]
    assert len(steps) == 1, f"{job} must have exactly one shard partition step, got {len(steps)}"
    return steps[0]


def _shard_step_run(job: str) -> str:
    """The `run:` body of `job`'s partition step."""
    return str(_shard_step(job)["run"])


#: A shell command substitution: `$(cat e2e_tests.txt | tr '\n' ' ')`. Replaced
#: by `_SUBSTITUTION_TOKEN` before the argv is split, because a naive split
#: cannot see the shell text inside as separate arguments and `shlex` would
#: raise on its quotes.
_SUBSTITUTION = re.compile(r"\$\([^)]*\)")
_SUBSTITUTION_TOKEN = "__substitution__"


def _pytest_argv(run: str) -> list[str]:
    """The arguments of a step's pytest invocation, substitutions included.

    `pytest $(cat list.txt) tests/e2e -q` therefore yields
    `['pytest', '__substitution__', 'tests/e2e', '-q']` -- the directory is
    visible AS an argument. That is the whole point: an assertion that looks
    for the substring `pytest tests/e2e` is evaded by appending the tree to a
    correct command (`pytest $(cat list.txt) tests/e2e`), which collects the
    list AND the whole tree, and by any reordering or extra whitespace.
    """
    return shlex.split(_SUBSTITUTION.sub(_SUBSTITUTION_TOKEN, run))


def _shard_plan(job: str) -> tuple[str, int]:
    """`(tree, total)` as `job` declares them, read from full-suite.yml.

    Accepts either a literal ``--total N`` or dynamic ``--total "$shard_total"``
    derived from ``SHARDS_JSON`` / ``E2E_SHARDS_JSON`` (whose fail-open fallback
    must agree with both the inline default and the matrix fallback).
    """
    step = _shard_step(job)
    run = str(step["run"])
    total_match = re.search(r"--total\s+(\d+)", run)
    if total_match:
        total = int(total_match.group(1))
    else:
        assert re.search(
            r'--total\s+"?\$shard_total"?', run
        ), f"no --total in {job}'s partition step: {run!r}"
        dyn_match = re.search(
            r'shard_total="\$\(python3 -c \'[^\']*os\.environ\.get\("([A-Z0-9_]+)"\)'
            r"[^\']*else\s+(\d+)\)\'\)\"",
            run,
        )
        assert dyn_match, f"dynamic --total in {job} must derive shard_total from env: {run!r}"
        env_var, fallback_total = dyn_match.group(1), int(dyn_match.group(2))
        step_env = step.get("env") or {}
        assert env_var in step_env, f"{job}'s partition step must bind {env_var} in env:"
        env_fallback = re.search(r"\|\|\s*'(\[[^\']+\])'", str(step_env[env_var]))
        assert env_fallback, f"{job}'s {env_var} env must declare a literal JSON list fallback"
        env_list = json.loads(env_fallback.group(1))
        assert len(env_list) == fallback_total, (
            f"{job}'s {env_var} fallback has {len(env_list)} shard(s) while "
            f"shard_total defaults to {fallback_total}"
        )
        total = fallback_total
    tree_match = re.search(r"--tree\s+(\w+)", run)
    tree = tree_match.group(1) if tree_match else "unit"
    assert tree in shard_tests.TREES, f"{job} shards unknown tree {tree!r}"
    assert tree == SHARD_JOBS[job], (
        f"{job} shards tree {tree!r}, expected {SHARD_JOBS[job]!r}: the two jobs "
        "would otherwise shard the same tree to two different degrees"
    )
    return tree, total


@pytest.mark.parametrize(
    ("job", "env_var", "skew_json", "skew_total", "default_total"),
    [
        ("test", "SHARDS_JSON", "[0, 1, 2, 3, 4, 5]", 6, 12),
        ("tui-e2e", "E2E_SHARDS_JSON", "[0, 1]", 2, 4),
    ],
)
def test_partition_step_derives_total_dynamically_from_shards_json(
    job: str, env_var: str, skew_json: str, skew_total: int, default_total: int
) -> None:
    """Base/head shard-count skew must never orphan trailing shards."""
    run = _shard_step_run(job)
    line = next(
        (ln.strip() for ln in run.splitlines() if ln.strip().startswith("shard_total=")),
        "",
    )
    assert line, f"{job} partition step does not compute shard_total dynamically"
    for raw, expected in ((skew_json, skew_total), ("", default_total)):
        proc = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", f'{line}\nprintf "%s" "$shard_total"'],
            env={**os.environ, env_var: raw},
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc.stdout == str(expected), (job, raw, proc.stdout, proc.stderr)


@pytest.mark.parametrize("job", SHARD_JOB_IDS)
def test_the_committed_manifest_belongs_to_the_tree_that_reads_it(job: str) -> None:
    """Every weight in a tree's manifest must name a file that tree collects.

    Coverage is deliberately NOT the property here -- a file may legitimately
    be missing, and `test_unmeasured_test_files_are_still_scheduled` pins that
    it runs anyway. The property is that no COMMITTED weight is dead. A
    manifest written for the other tree passes every other guard in this file:
    the partition finds 0 measured files, schedules everything at the fallback
    weight, reports a perfectly balanced split, and has discarded every real
    measurement it was given. `gen_test_durations.py --tree` refuses to write
    such a file (see the next test); this catches one that is already
    committed, including the stale-path case where a test file was renamed and
    its weight was never removed.
    """
    tree = SHARD_JOBS[job]
    files = set(shard_tests.collect_test_files(tree=tree))
    weights, fallback = shard_tests.load_weights(shard_tests.TREES[tree].manifest)

    assert weights, (
        f"{tree}'s manifest is empty or unreadable; every shard would then be "
        f"balanced by the {fallback}s fallback, which measures nothing"
    )
    assert fallback > 0, (
        f"{tree}'s manifest has a non-positive fallback ({fallback}); an "
        "unmeasured file would be treated as free and pile onto the first shard"
    )
    dead = sorted(set(weights) - files)
    assert not dead, (
        f"{tree}'s manifest weighs {len(dead)} file(s) the tree never collects, " f"e.g. {dead[:5]}"
    )

    # A zero weight is WORSE than an absent one: absent files are scheduled at
    # `fallback_seconds`, while zero tells LPT the file is free. JUnit reports
    # 0.0 for a file whose tests all skipped, which is how one gets in there --
    # `gen_test_durations.py` floors the value, and this pins the floor.
    nonpositive = sorted(f for f, v in weights.items() if v <= 0)
    assert not nonpositive, (
        f"{tree}'s manifest has {len(nonpositive)} non-positive weight(s), e.g. "
        f"{nonpositive[:3]}; the partitioner would treat them as free"
    )


def test_gen_refuses_a_report_from_the_other_tree(tmp_path: Path) -> None:
    """`--tree X` must refuse a JUnit report of tree Y, before writing.

    Run through the real entry point: the guard's entire value is that it fires
    BEFORE the write, and a written manifest of dead paths is indistinguishable
    from a good one afterwards (see the test above for what that costs).
    """
    from scripts import gen_test_durations

    report = tmp_path / "wrong-tree.xml"
    report.write_text(
        '<?xml version="1.0"?>\n<testsuites><testsuite name="p">'
        '<testcase classname="tests.unit.test_paths" time="1.0"/>'
        "</testsuite></testsuites>\n"
    )
    out = tmp_path / "durations-e2e.json"

    with pytest.raises(SystemExit) as excinfo:
        gen_test_durations.main(["--tree", "e2e", "--junit", str(report), "--out", str(out)])

    assert excinfo.value.code == 2, "argparse must report the mismatch as a usage error"
    assert not out.exists(), "the mismatched manifest was written anyway"


def test_a_measured_zero_never_becomes_a_free_file_or_a_free_fallback() -> None:
    """The floor applies to `fallback_seconds` too, not only to per-file weights.

    JUnit reports 0.0 for a file whose tests all skipped, so a small input -- or
    a regeneration over an unlucky one -- can put the p90 quantile AT zero. A
    zero fallback is worse than no fallback: an unmeasured file then weighs
    nothing, LPT hands it to whichever shard is next, and every unknown piles
    onto the first shard instead of being scattered across all of them. Latent
    with today's tree, wrong the moment a regeneration sees such an input.
    """
    from scripts import gen_test_durations

    per_file = {"tests/unit/test_all_skipped.py": 0.0}
    manifest = gen_test_durations.build_manifest(per_file)

    # `build_manifest` is typed loosely (`dict[str, object]`), so narrow before
    # comparing: the assertion is about the VALUES it writes, and pyright will
    # not check a comparison against `object`.
    fallback = manifest["fallback_seconds"]
    durations = manifest["durations"]
    assert isinstance(fallback, float) and fallback > 0, manifest
    assert isinstance(durations, dict), manifest
    assert durations["tests/unit/test_all_skipped.py"] > 0, manifest


def _junit_report(tmp_path: Path, *testcases: str) -> Path:
    """A minimal JUnit report holding `testcases` verbatim.

    Built as text rather than through ElementTree because the point of the
    tests below is a `classname` pytest really emits, including the empty one
    an XML writer would be within its rights to drop.
    """
    report = tmp_path / "junit.xml"
    report.write_text(
        '<?xml version="1.0"?>\n<testsuites><testsuite name="p">'
        + "".join(testcases)
        + "</testsuite></testsuites>\n"
    )
    return report


def test_a_module_level_skip_resolves_through_its_name(tmp_path: Path) -> None:
    """`classname=""` must not stop the documented CI regeneration route.

    pytest reports a MODULE-level skip (`pytest.skip(...,
    allow_module_level=True)`) with an EMPTY `classname` and the module's
    dotted path in `name` -- pytest 8, observed on CI 2026-10-19 with
    `tests/unit/tui/test_hub_links_capture.py`. That empty string used to reach
    `Path("").with_suffix(".py")` and raise `ValueError: PosixPath('.') has an
    empty name`, which took down the whole run BEFORE anything was written: the
    manifest did not refresh and went 630 files stale instead, with no CI job
    failing to say so. Driven through `main`, because the property is that the
    route completes and writes, not that one helper returns a string.
    """
    from scripts import gen_test_durations

    report = _junit_report(
        tmp_path, '<testcase classname="" name="tests.unit.test_ci_hygiene" time="2.5"/>'
    )
    out = tmp_path / "durations.json"

    assert gen_test_durations.main(["--junit", str(report), "--out", str(out)]) == 0
    written = json.loads(out.read_text())
    assert written["durations"] == {"tests/unit/test_ci_hygiene.py": 2.5}, written


@pytest.mark.parametrize("classname", ["", ".", "..", "tests."])
def test_a_classname_of_only_separators_is_rejected(classname: str, tmp_path: Path) -> None:
    """Unresolvable inputs fail with attribution context, not a Path crash.

    Even a positive duration with a malformed classname cannot silently vanish
    from the regenerated weights. Valid empty-classname skips resolve by name
    in the separate real-pytest-shape regression above.
    """
    from scripts import gen_test_durations

    report = _junit_report(tmp_path, f'<testcase classname="{classname}" time="1.0"/>')

    with pytest.raises(ValueError, match="did not map"):
        gen_test_durations.aggregate([report])


def test_the_unresolved_error_names_the_string_that_was_tried(
    tmp_path: Path,
) -> None:
    """A rejected mapping must be actionable: name the string actually tried.

    On the empty-classname path the string tried is `name`, and the warning
    recorded the raw `classname` instead -- so the message printed `['']`,
    which names no testcase the reader could go and look at. A silently
    dropped mapping understates a file's cost, which is the failure the
    warning exists to make loud.
    """
    from scripts import gen_test_durations

    report = _junit_report(
        tmp_path, '<testcase classname="" name="tests.unit.test_never_written" time="1.0"/>'
    )

    with pytest.raises(ValueError, match="tests.unit.test_never_written"):
        gen_test_durations.aggregate([report])


def test_unit_shard_capacity_changes_without_relaxing_timeout() -> None:
    """The fleet repair buys parallel capacity, never fewer tests or a higher cap."""
    assert _shard_plan("test") == ("unit", 12)
    assert shard_tests.TREES["unit"].default_shards == 12
    assert _ci_jobs()["test"]["timeout-minutes"] == 38


def test_every_shard_matrix_job_uses_a_known_tree() -> None:
    """Every job whose matrix has a `shard` axis must name one known tree.

    The failure this catches is a THIRD sharded job added later with a matrix
    of its own and no entry here: it would run whatever its inline command
    said, unguarded, and the guards below would keep passing while covering
    only the two trees they know about.
    """
    sharded = [
        name
        for name, job in _ci_jobs().items()
        if isinstance(job.get("strategy", {}).get("matrix"), dict)
        and "shard" in job["strategy"]["matrix"]
    ]
    assert sorted(sharded) == sorted(SHARD_JOBS), (
        "a CI job has a `shard` matrix axis that this module does not know "
        f"about (sharded={sorted(sharded)}, known={sorted(SHARD_JOBS)})"
    )
    for job, tree in SHARD_JOBS.items():
        _shard_plan(job)


@pytest.mark.parametrize("job", SHARD_JOB_IDS)
def test_every_test_file_lands_in_exactly_one_shard(job: str) -> None:
    """Each tree's partition must never drop or duplicate a test file.

    This is the load-bearing invariant of the duration-balanced split, and it
    is asserted PER TREE, because the two trees fail differently. For the unit
    tree a dropped file is a unit test that stops running while CI stays
    green. For `tests/e2e` it is worse: that tree is the only thing that drives
    the assembled application, so a dropped file is a slice of the #401 freeze
    guard that no longer executes — and with the tree now split across runners,
    a dropped file is also invisible in a way it was not before, since no leg's
    log contains the whole suite to compare against.

    Mutation-tested: filtering the file list through the manifest
    (`[f for f in files if f in weights]`) fails this test for both trees.
    """
    tree, total = _shard_plan(job)
    files = shard_tests.collect_test_files(tree=tree)
    weights, fallback = shard_tests.load_weights(shard_tests.TREES[tree].manifest)
    assert files, f"no {tree} test files collected; the glob is wrong"

    shards = shard_tests.partition(files, weights, fallback, total, tree=tree)
    assigned = [f for shard in shards for f in shard]

    assert len(assigned) == len(set(assigned)), "a test file was assigned twice"
    assert set(assigned) == set(files), (
        f"the {tree} partition does not cover every collected test file; "
        f"missing={sorted(set(files) - set(assigned))[:5]}"
    )


@pytest.mark.parametrize("job", SHARD_JOB_IDS)
def test_unmeasured_test_files_are_still_scheduled(job: str) -> None:
    """A file absent from a tree's manifest must still run.

    The manifests are committed, so they are stale the moment anyone adds a
    test. Staleness is allowed to cost BALANCE and must never cost COVERAGE: an
    unknown file is weighted at `fallback_seconds` and scheduled like any
    other. The e2e tree makes this concrete rather than theoretical: its
    manifest did not exist before the sharding PR, so EVERY e2e file is
    unmeasured on the first run, and a partition that skipped unknowns would
    have run nothing at all while all six legs reported success.
    """
    tree, total = _shard_plan(job)
    files = shard_tests.collect_test_files(tree=tree)
    weights, fallback = shard_tests.load_weights(shard_tests.TREES[tree].manifest)
    unknown = f"{shard_tests.TREES[tree].root}/test_not_in_the_manifest_at_all.py"
    assert unknown not in weights

    shards = shard_tests.partition(files + [unknown], weights, fallback, total, tree=tree)
    holders = [i for i, shard in enumerate(shards) if unknown in shard]
    assert (
        len(holders) == 1
    ), f"an unmeasured test file must land in exactly one shard, got {holders}"
    assert fallback > 0, "the fallback weight must be positive"


@pytest.mark.parametrize("job", SHARD_JOB_IDS)
def test_shard_partition_is_deterministic(job: str) -> None:
    """The same commit must always produce the same split, per tree.

    If the partition varied between the shard jobs of one run, a file could be
    run twice or not at all; if it varied between runs, a shard failure would
    be unreproducible. Determinism comes from sorting on (-weight, path) and
    breaking load ties on the lowest shard index. The e2e tree has a second
    reason to require it: the same `--total` runs on both OS legs, so a
    partition that varied would have macOS and ubuntu running DIFFERENT slices
    of the same commit, and no leg's pass would mean the whole tree passed.
    """
    tree, total = _shard_plan(job)
    files = shard_tests.collect_test_files(tree=tree)
    weights, fallback = shard_tests.load_weights(shard_tests.TREES[tree].manifest)
    first = shard_tests.partition(files, weights, fallback, total, tree=tree)
    for _ in range(5):
        assert shard_tests.partition(files, weights, fallback, total, tree=tree) == first


@pytest.mark.parametrize("job", SHARD_JOB_IDS)
def test_ci_partitions_each_tree_by_measured_duration(job: str) -> None:
    """CI must invoke the balanced partitioner for every sharded job.

    For the unit tree, the `i % 5` split left the heaviest shard ~47 seconds
    under a 20-minute cap and migrated that load between shards as files were
    added, so a PR was failed by a cap while its log read `3693 passed`.
    Reverting to an inline split silently restores that. For the e2e tree the
    inline split is worse than unbalanced — the tree is lumpy enough that a
    file-count split puts several of the slowest pilot files in one leg and
    leaves another leg nearly idle, which is the opposite of the wall-time cut
    the matrix exists for.
    """
    run = _shard_step_run(job)
    assert (
        "scripts/shard_tests.py" in run
    ), f"{job} no longer calls the duration-balanced partitioner"
    assert "i % total" not in run and "i % 5" not in run, "the inline positional split is back"


#: Measured overhead per shard job: everything that is not the tests —
#: checkout, `pip install -e`, collection, the coverage/artifact steps.
#:
#: Calibrated from run 35416005688 (the 02:33 main run), job wall minus the
#: pytest-reported duration in the same log: the 3.12 unit shard 0 was 688 s
#: against 650 s of tests, and the tui-e2e ubuntu leg was 1164 s against
#: 1112 s. Observed overhead is therefore 38-52 s; 60 s is that rounded up,
#: not a guess with room in it.
#:
#: The unit job's later `Install ripgrep` step postdates that run and is
#: overhead too. As an apt install it cost 7-18 s per shard (#2997 round 1,
#: review R2), enough to push the top of the range past 60 s. It now fetches
#: one ~2.2 MB pinned release tarball, about 1-2 s, which keeps the measured
#: range inside 60 s. Re-measure before you add another setup step here.
SHARD_JOB_OVERHEAD_SECONDS = 60

#: Workers the unit shard job actually gets (`PYTEST_XDIST_AUTO_NUM_WORKERS=4`
#: on `full-suite.yml`'s `test` job, matching the 4-vCPU / 16 GB `ubuntu-latest`
#: runner without OOM-killing xdist workers). The e2e tree divides by 1 by
#: design: it runs `-n0` because a hang cannot be interrupted in-process and
#: `faulthandler`'s timer is process-global, which is exactly why its sharding
#: axis had to be runners rather than workers.
CI_UNIT_WORKERS = 4


@pytest.mark.parametrize("job", SHARD_JOB_IDS)
def test_each_shard_job_timeout_exceeds_its_projected_wall(job: str) -> None:
    """The job ceiling must fit the work the partition gives that job.

    A timeout shorter than the shard is not a faster job, it is a cancelled
    one: GitHub reports it as a failure with a partial log, and (for the unit
    matrix) the shard's coverage artifact never uploads. Retuning the partition
    without revisiting the ceiling is the mistake this guards, and it matters
    more than it did with one serial e2e leg, because the e2e matrix now
    multiplies whatever ceiling that job carries by six jobs.

    The bound uses each shard's file weight divided by the job's workers,
    plus any serial wall-time ceiling, rather than a wall time recorded in
    this file. A recorded wall is a fact about yesterday's tree; this is a
    fact about the tree the partition just read, so a suite
    that grows by a factor of two fails here before it fails CI. What validates
    the divisor: run 35416005688's heaviest 3.12 unit shard reported 1031 s of
    pytest time for 2084 s of serial weight (ratio 2.0 against the modelled
    4 workers, i.e. the model is CONSERVATIVE by 2x on that shard), and the
    unsharded e2e leg reported 1112 s for 1112 s (ratio 1.0).
    """
    tree, total = _shard_plan(job)
    files = shard_tests.collect_test_files(tree=tree)
    weights, fallback = shard_tests.load_weights(shard_tests.TREES[tree].manifest)
    shards = shard_tests.partition(files, weights, fallback, total, tree=tree)
    workers = 1 if tree == "e2e" else CI_UNIT_WORKERS
    projected_walls = [sum(weights.get(f, fallback) for f in shard) / workers for shard in shards]
    if job == "test":
        # SHARD 0 ALSO RUNS THE SERIAL CONTROLS, after its ordinary run, and that
        # step's whole declared ceiling is added undivided — not spread across the
        # four workers it does not use, and with nothing subtracted for the six
        # tests the ordinary run no longer executes (their weight is not itemised
        # in the manifest, so subtracting would be invention). The ceiling is a
        # declared bound, not a measurement; the first CI run reports the real time.
        projected_walls[0] += _serial_step_ceiling_seconds()

    heaviest = max(range(total), key=projected_walls.__getitem__)
    projected_wall = projected_walls[heaviest]
    timeout = _ci_jobs()[job]["timeout-minutes"]
    assert isinstance(timeout, int)
    budget = timeout * 60 - SHARD_JOB_OVERHEAD_SECONDS
    assert budget >= projected_wall, (
        f"{job}'s {timeout}-minute ceiling leaves {budget:.0f}s for tests after "
        f"{SHARD_JOB_OVERHEAD_SECONDS}s of job overhead, but {tree} shard "
        f"{heaviest} projects {projected_wall:.0f}s with {workers} worker(s)"
    )


@pytest.mark.parametrize("job", SHARD_JOB_IDS)
def test_the_shard_job_runs_the_partitioned_list_not_the_whole_tree(job: str) -> None:
    """A partition nothing consumes is a matrix of identical jobs.

    This is the failure with the worst cost-to-noise ratio in the file: revert
    the run step to the tree root (`pytest tests/e2e -m e2e -n0 -q`) while the
    matrix still has three shards, and every leg runs the FULL tree, reports
    success, and multiplies the critical path instead of cutting it — six jobs
    each doing 19 minutes of work. The unit job has the same shape (`pytest
    tests/unit` instead of the file list from `shard_tests.txt`). Nothing else
    in CI would notice: the shards would still be balanced, deterministic and
    fully covered; they would each just run everything.

    `-m e2e`, `-n0` and the colour env are asserted alongside the file list
    because they are the properties AGENTS.md calls load-bearing for this
    stage, and a run step rewritten to consume the list is exactly when they
    get dropped.

    The tree-root check is PATH-AWARE (it parses the pytest argv) rather than a
    substring search, because a substring search asserts the absence of one
    spelling rather than the absence of the behaviour: `pytest $(cat
    e2e_tests.txt | tr '\n' ' ') tests/e2e -m e2e -n0 -q` contains the file
    list, does not contain the literal `pytest tests/e2e`, and collects the
    whole tree in addition to the shard. Mutation-tested both ways: appending
    the root to a correct command fails this test, as does replacing the list
    with the root.
    """
    run = _run_step(job)
    tree = SHARD_JOBS[job]
    root = shard_tests.TREES[tree].root
    argv = _pytest_argv(run)

    assert (
        _SUBSTITUTION_TOKEN in argv
    ), f"{job}'s run step does not pass the partition's file list: {run!r}"
    # The filename lives INSIDE the substitution, so it is checked there rather
    # than against the parsed argv (`pytest $(cat wrong_list.txt)` would
    # otherwise pass as "the list is passed").
    substitutions = _SUBSTITUTION.findall(run)
    assert any(
        "_tests.txt" in sub for sub in substitutions
    ), f"{job}'s run step reads something other than the partition's file list: {substitutions!r}"

    # The tree root must not appear as an ARGUMENT at all. A directory argument
    # (`pytest tests/e2e ...`) collects the whole tree and makes the partition
    # pointless, and it can be appended to a correct command, so this compares
    # parsed arguments rather than searching the raw text.
    roots = [a for a in argv if a.rstrip("/") == root]
    assert not roots, (
        f"{job} passes the whole {root} tree as a pytest argument ({roots}); "
        "the shard matrix would then multiply the run instead of cutting it"
    )
    if tree == "e2e":
        assert re.search(r"-m\s*e2e\b", run), "the e2e shard run lost `-m e2e`"
        assert re.search(r"(?<!\w)-n\s*0(?!\d)", run), (
            "the e2e shard run lost serial execution (`-n0`): a hang cannot be "
            "ended in-process and the timer is process-global, so under xdist a "
            "worker would strand the run and lose its stacks (see AGENTS.md)"
        )
        assert (
            "NO_COLOR" in run and "xterm-256color" in run
        ), "the e2e shard run lost the environment the TUI suite composes a frame with"


def _serial_ids(env: dict[str, Any] | None = None) -> list[str]:
    """The six serial control ids, from the unit job's single source of truth."""
    source = env if env is not None else _ci_jobs()["test"]["env"]
    raw = source.get("SERIAL_CONTROLS")
    assert isinstance(raw, str), "the unit job lost its SERIAL_CONTROLS list"
    return raw.split()


def _serial_step_ceiling_seconds() -> int:
    step = next(s for s in _steps("test") if s.get("id") == SERIAL_STEP_ID)
    minutes = step["timeout-minutes"]
    assert isinstance(minutes, int)
    return minutes * 60


@functools.lru_cache(maxsize=None)
def _top_level_names(path: Path) -> tuple[str, ...]:
    """Names a pytest node id can START with after ``file::`` (functions and classes).

    Cached across the 18 mutation audits in
    :func:`test_every_wiring_defect_is_caught_by_the_audit` so the immutable
    serial-control test files are parsed once per file instead of ~228 times.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return tuple(
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    )


def _flag_value(argv: list[str], flag: str) -> str | None:
    """The token after ``flag`` in a parsed command line, or None when absent."""
    if flag not in argv:
        return None
    index = argv.index(flag) + 1
    return argv[index] if index < len(argv) else None


def _audit_unit_serial_wiring(steps: list[dict[str, Any]], env: dict[str, Any]) -> list[str]:
    """Every way the serial-control wiring can be wrong, as sentences ([] when right).

    A function of plain data, so the NEGATIVE tests below can mutate a copy of the
    real steps and prove each defect is caught — an audit that has only ever been run
    on the correct input has never shown it can fail.
    """
    problems: list[str] = []
    ids = _serial_ids(env)
    if len(ids) != 6 or len(set(ids)) != 6:
        problems.append(f"expected six unique serial ids, got {ids}")
    for node_id in ids:
        file_part, _, name = node_id.partition("::")
        path = REPO / file_part
        if not path.is_file():
            problems.append(f"{node_id}: no such file")
            continue
        if "::" in name or name not in _top_level_names(path):
            problems.append(f"{node_id}: not a top-level test function of that file")
            continue
        # `--deselect` is a PREFIX match on the node id, so a longer name that merely
        # starts with this one would be deselected with it.
        clashes = [n for n in _top_level_names(path) if n != name and n.startswith(name)]
        if clashes:
            problems.append(f"{node_id}: prefix-collides with {clashes}")
    by_id = {s.get("id"): s for s in steps if s.get("id")}
    ordinary, serial = by_id.get(ORDINARY_STEP_ID), by_id.get(SERIAL_STEP_ID)
    if ordinary is None or serial is None:
        return problems + ["the ordinary or the serial pytest step is missing"]
    ordinary_run = ordinary.get("run") or ""
    serial_run = serial.get("run") or ""
    if "--deselect" not in ordinary_run or "$SERIAL_CONTROLS" not in ordinary_run:
        problems.append("the ordinary run does not deselect $SERIAL_CONTROLS")
    if "--cov-append" in ordinary_run or ".coverage." in ordinary_run:
        problems.append("the ordinary run must not append or rename coverage data")
    # #4074: shard 0 only, and only when full or a serial-control file is in the tiered plan.
    expected_serial_if = (
        "matrix.shard == 0 && needs.changes.outputs.run_serial_controls != 'false' "
        "&& needs.precondition.outputs.run_serial_controls != 'false'"
    )
    if serial.get("if") != expected_serial_if:
        problems.append(f"the serial step must run on shard 0 only, has if={serial.get('if')!r}")
    if serial.get("continue-on-error"):
        problems.append("the serial step must not continue-on-error")
    argv = shlex.split(serial_run.replace("\\\n", " "))
    if "-n0" not in argv:
        problems.append("the serial run lost -n0")
    if "$SERIAL_CONTROLS" not in argv:
        problems.append("the serial run does not select $SERIAL_CONTROLS")
    # Coverage flags are assembled conditionally (`cov_flags=(--cov=local_operator ...)`)
    # so PR merge gates and 6-hourly batches skip coverage while nightly/main/dispatch
    # still append coverage to the shard's `.coverage` file.
    stripped = serial_run.replace("cov_flags=(", "").replace(")", "")
    cov_tokens = shlex.split(stripped.replace("\\\n", " "))
    for required in ("--cov=local_operator", "--cov-append", "--cov-fail-under=0", "--cov-report="):
        if required not in cov_tokens:
            problems.append(f"the serial run lost {required}")
    if "--cov" in cov_tokens:
        problems.append("a bare --cov resets the coverage selection")
    if "scripts/run_bounded.py" not in serial_run:
        problems.append("the serial run is not bounded by run_bounded")
    minutes = serial.get("timeout-minutes")
    if minutes != 1:
        problems.append(f"the serial step ceiling must be the declared 1 minute, is {minutes!r}")
    # THE WRAPPER'S OWN BOUND MUST FIRE INSIDE THE STEP'S: SIGTERM at --timeout, SIGKILL
    # --grace later, both before the step's timeout-minutes cancels it from outside (an
    # outside cancel is the path the in-child orphan guard exists for). Parsed from the
    # real command, so an edit to either number is judged, not assumed.
    try:
        bound = float(_flag_value(argv, "--timeout") or "nan")
        grace = float(_flag_value(argv, "--grace") or "nan")
    except ValueError:
        bound = grace = float("nan")
    if isinstance(minutes, int) and not bound + grace < minutes * 60:
        problems.append(
            f"the wrapper's bound plus grace ({bound}+{grace}s) must be shorter than the "
            f"step's {minutes} minutes, and both must be given"
        )
    # NO INVENTED MEMORY CAP: this job has no memory policy today, a guessed ceiling
    # could kill a healthy test, and the wrapper refuses to start with no resolvable
    # auto budget. Zero is passed EXPLICITLY (it reports "disabled (explicit)") so the
    # absence is visible and a future cap is a deliberate decision.
    if _flag_value(argv, "--memory-mb") != "0":
        problems.append("the serial run must pass an explicit --memory-mb 0 (no invented cap)")
    order = [ORDINARY_STEP_ID, "serial_absent", SERIAL_STEP_ID, "serial_proof"]
    positions = [next((i for i, s in enumerate(steps) if s.get("id") == k), -1) for k in order]
    if -1 in positions or positions != sorted(positions):
        problems.append(f"serial steps missing or out of order: {positions}")
    final = [i for i, s in enumerate(steps) if "mv .coverage" in (s.get("run") or "")]
    if len(final) != 1 or final[0] <= max(positions):
        problems.append("the coverage rename must be one step, AFTER every pytest step")
    proof = by_id.get("serial_proof")
    if proof is not None and "steps.serial_controls.outcome" not in str(proof.get("if")):
        problems.append("the proof step is not gated on the serial step being attempted")
    if proof is not None and "always()" not in str(proof.get("if")):
        # Without it the implicit success() skips the proof exactly when the serial
        # step FAILED or hit its bound, and a failed run would carry no verdict.
        problems.append("the proof step must run under always(), not only on success")
    absent = by_id.get("serial_absent")
    if absent is not None and "always()" not in str(absent.get("if")):
        problems.append("the absence proof must run even when the ordinary run failed")
    uploads = [s for s in steps if "upload-artifact" in str(s.get("uses"))]
    junit = next(
        (s for s in uploads if "junit-timings" in str((s.get("with") or {}).get("name"))), None
    )
    if junit is None or "junit-serial-controls-" not in str((junit.get("with") or {}).get("path")):
        problems.append("the junit-timings artifact does not carry the serial XML")
    if junit is not None and str(junit.get("if")).strip() != "always()":
        problems.append("the junit upload must stay `if: always()`")
    return problems


def _lint_tool_invocations(run: str, tool: str) -> list[str]:
    """Lines actually invoking ``tool`` as a command token (not paths, echo or comments).

    ``$HOME/.cache/black`` or ``ci-cache/black-py312`` contain the tool name as part of
    a path token; a real invocation has ``tool`` bounded by whitespace/start and
    followed by whitespace/end (``black ...`` or ``xargs ... black ...``).
    """
    found: list[str] = []
    for raw in run.splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", "echo ", "printf ")):
            continue
        if re.search(rf"(?<![\w/.-]){re.escape(tool)}(?=\s|$)", line):
            found.append(line)
    return found


def _lint_format_problems(steps: list[dict[str, Any]]) -> list[str]:
    """How the lint job's formatter steps can fail to report the whole answer.

    Pure data in, sentences out, so the cases below can corrupt a copy of the real
    steps. Covers: formatters must run after a successful install under
    ``!cancelled()`` and never mask failure with ``continue-on-error``. ``isort`` and
    changed-mode ``black`` pass ``--check --diff`` inline. Full-tree ``black`` must
    run cached ``black --check .`` (``--diff`` disables black's content-hash cache,
    causing a 12-15m cold parse), with a companion ``failure()``-gated step replaying
    ``black --check --diff`` on the failing files so a red run still prints diffs.
    """
    problems: list[str] = []
    install = next((s for s in steps if "pip install" in (s.get("run") or "")), None)
    install_id = (install or {}).get("id")
    if not install_id:
        problems.append("the lint tool-install step has no id to gate the formatters on")

    def check_gate_and_mask(step: dict[str, Any], label: str) -> None:
        gate = " ".join(str(step.get("if") or "").split())
        if (
            install_id
            and (
                "!cancelled()" not in gate or f"steps.{install_id}.outcome == 'success'" not in gate
            )
        ) or (not install_id and "!cancelled()" not in gate):
            problems.append(f"{label} is not gated on !cancelled() and a successful install")
        if step.get("continue-on-error"):
            problems.append(f"{label} masks its failure with continue-on-error")

    black_step = next((s for s in steps if s.get("name") == "Run black"), None)
    if black_step is None:
        problems.append("no black --check step")
    else:
        run_lines = (black_step.get("run") or "").splitlines()
        else_idx = next((i for i, line in enumerate(run_lines) if line.strip() == "else"), None)
        if else_idx is None:
            problems.append("black step has no changed/full branch split")
            changed_inv = full_inv = _lint_tool_invocations(black_step.get("run") or "", "black")
        else:
            changed_inv = _lint_tool_invocations("\n".join(run_lines[:else_idx]), "black")
            full_inv = _lint_tool_invocations("\n".join(run_lines[else_idx + 1 :]), "black")
        if not changed_inv or any(
            "--check" not in inv or "--diff" not in inv for inv in changed_inv
        ):
            problems.append("black changed-mode --check does not print its diff")
        if not full_inv or any("--check" not in inv for inv in full_inv):
            problems.append("black full-mode does not pass --check")
        elif any("--diff" in inv for inv in full_inv) or not any(
            inv.startswith("black --check .") for inv in full_inv
        ):
            problems.append(
                "black full-mode must run cached 'black --check .' without --diff "
                "(--diff bypasses the content-hash cache)"
            )
        check_gate_and_mask(black_step, "black")

    diff_step = next((s for s in steps if s.get("name") == "Print black diffs on failure"), None)
    if diff_step is None:
        problems.append(
            "missing Print black diffs on failure step so a failed full-tree run prints no diff"
        )
    else:
        diff_inv = _lint_tool_invocations(diff_step.get("run") or "", "black")
        if not diff_inv or any("--check" not in inv or "--diff" not in inv for inv in diff_inv):
            problems.append(
                "Print black diffs on failure must invoke black --check --diff on failing files"
            )
        diff_gate = " ".join(str(diff_step.get("if") or "").split())
        if (
            "failure()" not in diff_gate
            or (
                install_id is not None
                and f"steps.{install_id}.outcome == 'success'" not in diff_gate
            )
            or "steps.lint_targets.outputs.mode == 'full'" not in diff_gate
        ):
            problems.append(
                "Print black diffs on failure not gated on failure(), install success, full mode"
            )
        if diff_step.get("continue-on-error"):
            problems.append("Print black diffs on failure masks its step with continue-on-error")

    isort_step = next((s for s in steps if s.get("name") == "Run isort"), None)
    if isort_step is None:
        problems.append("no isort --check step")
    else:
        isort_inv = _lint_tool_invocations(isort_step.get("run") or "", "isort")
        if not isort_inv or any("--check" not in inv or "--diff" not in inv for inv in isort_inv):
            problems.append("isort --check does not print its diff")
        check_gate_and_mask(isort_step, "isort")
    return problems


def test_the_lint_formatters_print_their_diff_and_run_after_a_successful_install() -> None:
    """Full/changed black and isort report diffs, gate on install and never mask failure."""
    import copy

    steps = _steps("lint")
    assert _lint_format_problems(steps) == []

    def gated(mutate: Any) -> list[str]:
        changed = copy.deepcopy(steps)
        mutate(changed)
        return _lint_format_problems(changed)

    def black(changed: list[dict[str, Any]]) -> dict[str, Any]:
        return next(s for s in changed if s.get("name") == "Run black")

    def black_diffs(changed: list[dict[str, Any]]) -> dict[str, Any]:
        return next(s for s in changed if s.get("name") == "Print black diffs on failure")

    def isort(changed: list[dict[str, Any]]) -> dict[str, Any]:
        return next(s for s in changed if s.get("name") == "Run isort")

    def install(changed: list[dict[str, Any]]) -> dict[str, Any]:
        return next(s for s in changed if "pip install" in (s.get("run") or ""))

    # Full-tree black must use the cached `black --check .`, never `--diff`.
    assert any(
        "without --diff" in p
        for p in gated(
            lambda c: black(c).update(
                run=black(c)["run"].replace("black --check .", "black --check --diff .")
            )
        )
    )
    assert any(
        "black full-mode does not pass --check" in p
        for p in gated(
            lambda c: black(c).update(run=black(c)["run"].replace("black --check .", "black ."))
        )
    )
    assert any("branch split" in p for p in gated(lambda c: black(c).update(run="black --check .")))

    # Changed-mode black and isort still print --diff inline.
    assert any(
        "diff" in p
        for p in gated(
            lambda c: black(c).update(
                run=black(c)["run"].replace("black --check --diff --", "black --check --")
            )
        )
    )
    assert any(
        "diff" in p
        for p in gated(
            lambda c: isort(c).update(
                run=isort(c)["run"].replace("isort --check --diff", "isort --check")
            )
        )
    )

    # Companion failure-diff step must exist, replay --check --diff and gate on failure().
    assert any(
        "no diff" in p
        for p in gated(
            lambda c: c.__setitem__(
                slice(None), [s for s in c if s.get("name") != "Print black diffs on failure"]
            )
        )
    )
    assert any(
        "must invoke black --check --diff" in p
        for p in gated(
            lambda c: black_diffs(c).update(
                run=black_diffs(c)["run"].replace("--check --diff", "--check")
            )
        )
    )
    assert any(
        "failure()" in p
        for p in gated(
            lambda c: black_diffs(c).update({"if": black_diffs(c)["if"].replace("failure()", "")})
        )
    )
    assert any(
        "full mode" in p
        for p in gated(
            lambda c: black_diffs(c).update(
                {
                    "if": black_diffs(c)["if"].replace(
                        " && steps.lint_targets.outputs.mode == 'full'", ""
                    )
                }
            )
        )
    )
    assert any(
        "continue-on-error" in p
        for p in gated(lambda c: black_diffs(c).update({"continue-on-error": True}))
    )

    # Gates and failure masking on the primary formatters.
    assert any("gated" in p for p in gated(lambda c: black(c).pop("if")))
    assert any(
        "gated" in p
        for p in gated(
            lambda c: black(c).update({"if": black(c)["if"].replace("!cancelled()", "")})
        )
    )
    assert any(
        "gated" in p
        for p in gated(
            lambda c: black(c).update(
                {
                    "if": black(c)["if"].replace(
                        "steps.lint_install.outcome == 'success'", "'always'"
                    )
                }
            )
        )
    )
    assert any("masks" in p for p in gated(lambda c: black(c).update({"continue-on-error": True})))
    assert any("masks" in p for p in gated(lambda c: isort(c).update({"continue-on-error": True})))
    assert any("no id" in p for p in gated(lambda c: install(c).pop("id")))


def test_the_unit_job_runs_exactly_its_two_audited_pytest_steps() -> None:
    """The ordinary run and the serial controls are the ONLY pytest invocations.

    Mutation-tested below: a third pytest step, the serial step under another id, or
    a missing one all fail ``_pytest_steps``.
    """
    steps = _pytest_steps("test")
    assert [s["id"] for s in steps] == [ORDINARY_STEP_ID, SERIAL_STEP_ID]


def test_the_serial_controls_are_wired_once_deselected_everywhere_and_run_on_shard_zero() -> None:
    """The deselect/serial/proof/coverage wiring of the unit job is exactly as designed."""
    job = _ci_jobs()["test"]
    assert _audit_unit_serial_wiring(job["steps"], job["env"]) == []
    # The ordinary run's deselect list is the SAME list the serial run selects: both
    # read $SERIAL_CONTROLS, so they cannot name different tests.
    assert "--deselect" in _run_step("test")


def _in_run(step_id: str, old: str, new: str) -> Any:
    """A mutation: replace ``old`` by ``new`` inside one step's ``run:`` body."""

    def mutate(steps: list[dict[str, Any]]) -> None:
        step = next(s for s in steps if s.get("id") == step_id)
        assert old in step["run"], f"mutation target {old!r} is not in step {step_id}"
        step["run"] = step["run"].replace(old, new)

    return mutate


def _set_field(step_id: str, **fields: Any) -> Any:
    """A mutation: set top-level keys of one step (``if``, ``timeout-minutes``, ...)."""

    def mutate(steps: list[dict[str, Any]]) -> None:
        next(s for s in steps if s.get("id") == step_id).update(fields)

    return mutate


def _serial_xml_not_uploaded(steps: list[dict[str, Any]]) -> None:
    upload = next(
        s
        for s in steps
        if "upload-artifact" in str(s.get("uses")) and "junit" in str(s["with"]["name"])
    )
    upload["with"].update(path="junit-3.12-0.xml")


def _five_ids(env: dict[str, Any]) -> None:
    env.update(SERIAL_CONTROLS="\n".join(env["SERIAL_CONTROLS"].split()[:5]))


def _duplicate_id(env: dict[str, Any]) -> None:
    ids = env["SERIAL_CONTROLS"].split()
    env.update(SERIAL_CONTROLS="\n".join(ids[:5] + ids[:1]))


def _missing_selector(env: dict[str, Any]) -> None:
    gone = "test_cell_a_control_the_old_observer_setup_fails_its_precondition"
    env.update(SERIAL_CONTROLS=env["SERIAL_CONTROLS"].replace(gone, "test_nope"))


#: (label, the problem text that corruption MUST produce, step mutation, env mutation).
#: Keyed to the EXPECTED sentence, not merely "some problem": a corruption that trips a
#: different guard would otherwise count as caught while its own guard is dead.
_WIRING_MUTATIONS: list[tuple[str, str, Any, Any]] = [
    (
        "no deselect",
        "does not deselect",
        _in_run(ORDINARY_STEP_ID, "--deselect", "--ignore"),
        None,
    ),
    (
        "serial on every shard",
        "shard 0 only",
        _set_field(SERIAL_STEP_ID, **{"if": "true"}),
        None,
    ),
    (
        "serial under xdist",
        "lost -n0",
        _in_run(SERIAL_STEP_ID, "-n0", "-n4"),
        None,
    ),
    (
        "bare --cov",
        "a bare --cov resets",
        _in_run(SERIAL_STEP_ID, "--cov=local_operator", "--cov"),
        None,
    ),
    (
        "no append",
        "lost --cov-append",
        _in_run(SERIAL_STEP_ID, "--cov-append", ""),
        None,
    ),
    (
        "masked failure",
        "continue-on-error",
        _set_field(SERIAL_STEP_ID, **{"continue-on-error": True}),
        None,
    ),
    (
        "unbounded",
        "is not bounded by run_bounded",
        _in_run(SERIAL_STEP_ID, "scripts/run_bounded.py", ""),
        None,
    ),
    (
        "ceiling bumped",
        "must be the declared 1 minute",
        _set_field(SERIAL_STEP_ID, **{"timeout-minutes": 20}),
        None,
    ),
    (
        "wrapper bound overflows the step",
        "must be shorter than the step's 1 minutes",
        _in_run(SERIAL_STEP_ID, "--timeout 48", "--timeout 60"),
        None,
    ),
    (
        "no explicit memory policy",
        "explicit --memory-mb 0",
        _in_run(SERIAL_STEP_ID, "--memory-mb 0", ""),
        None,
    ),
    (
        "proof only always()",
        "not gated on the serial step being attempted",
        _set_field("serial_proof", **{"if": "always()"}),
        None,
    ),
    (
        "proof loses always()",
        "must run under always()",
        _set_field("serial_proof", **{"if": "steps.serial_controls.outcome != 'skipped'"}),
        None,
    ),
    (
        "absence not always",
        "the absence proof must run even when",
        _set_field("serial_absent", **{"if": None}),
        None,
    ),
    (
        "rename inside the ordinary run",
        "must not append or rename coverage data",
        _in_run(
            ORDINARY_STEP_ID,
            "--cov-fail-under=0",
            "--cov-fail-under=0; mv .coverage .coverage.x",
        ),
        None,
    ),
    (
        "serial XML not uploaded",
        "does not carry the serial XML",
        _serial_xml_not_uploaded,
        None,
    ),
    ("five ids", "expected six unique serial ids", None, _five_ids),
    ("duplicate id", "expected six unique serial ids", None, _duplicate_id),
    ("missing selector", "not a top-level test function", None, _missing_selector),
]


def _mutated_wiring() -> list[tuple[str, str, list[str]]]:
    """(label, expected problem text, problems found) per deliberate corruption."""
    import copy

    job = _ci_jobs()["test"]
    results: list[tuple[str, str, list[str]]] = []
    for label, expected, mutate_steps, mutate_env in _WIRING_MUTATIONS:
        steps = copy.deepcopy(job["steps"])
        env = copy.deepcopy(job["env"])
        if mutate_steps is not None:
            mutate_steps(steps)
        if mutate_env is not None:
            mutate_env(env)
        results.append((label, expected, _audit_unit_serial_wiring(steps, env)))
    return results


def test_every_wiring_defect_is_caught_by_the_audit() -> None:
    """Each corruption is reported, and by the guard written for it (not just any guard)."""
    missed = [
        (label, expected, problems)
        for label, expected, problems in _mutated_wiring()
        if not any(expected in problem for problem in problems)
    ]
    assert not missed, f"the audit did not report these corruptions as expected: {missed}"
    assert (
        _audit_unit_serial_wiring(_ci_jobs()["test"]["steps"], _ci_jobs()["test"]["env"]) == []
    ), "the real wiring must be clean"


def test_a_third_or_misnamed_pytest_step_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """``_pytest_steps`` refuses an extra pytest command and a renamed or missing serial step."""
    import copy

    steps = copy.deepcopy(_ci_jobs()["test"]["steps"])
    third = steps + [{"name": "sneak", "run": "python -m pytest tests/unit -q"}]
    renamed = [dict(s, id="other") if s.get("id") == SERIAL_STEP_ID else s for s in steps]
    missing = [s for s in steps if s.get("id") != SERIAL_STEP_ID]
    for broken in (third, renamed, missing):
        monkeypatch.setattr(_helpers, "_steps", lambda _job, _s=broken: _s)
        with pytest.raises(AssertionError, match="two audited pytest steps"):
            _pytest_steps("test")


@pytest.mark.parametrize(
    ("job", "delta", "first_shard", "last_shard"),
    [("test", -1, 1, 1), ("test", 0, 1, 0), ("tui-e2e", -1, 0, 3)],
)
def test_lpt_reserves_serial_load_before_assigning_files(
    job: str, delta: int, first_shard: int, last_shard: int
) -> None:
    """At the exact preload, shard 0 wins the first tie; one second below, it waits.

    Five equal files fill shards 1–5. This distinguishes a real initial load
    from a reservation made only in reporting; e2e still starts at zero.
    """
    tree, total = _shard_plan(job)
    load = _serial_step_ceiling_seconds() * CI_UNIT_WORKERS
    files = [f"test_{i:02d}.py" for i in range(total)]
    shards = shard_tests.partition(files, {}, load + delta, total, tree=tree)
    assert files[0] in shards[first_shard]
    assert files[-1] in shards[last_shard]


def test_the_serial_budget_is_accounted_in_full_and_fits_the_unchanged_job_ceiling() -> None:
    """Shard 0 must fit its file weight/4 PLUS the full serial step ceiling.

    The serial step runs ``-n0`` and nothing is subtracted for the six deselected
    tests. Check the scheduler's preload against the workflow bound, not against
    observed runtimes or a value read back from the scheduler itself.
    """
    job = _ci_jobs()["test"]
    assert job["runs-on"] == "ubuntu-latest", "recheck the worker model if the runner changes"
    serial_seconds = _serial_step_ceiling_seconds()
    assert serial_seconds == 60
    tree, total = _shard_plan("test")
    assert shard_tests.TREES[tree].shard_zero_fixed_load_seconds == serial_seconds * CI_UNIT_WORKERS
    assert shard_tests.TREES["e2e"].shard_zero_fixed_load_seconds == 0
    files = shard_tests.collect_test_files(tree=tree)
    weights, fallback = shard_tests.load_weights(shard_tests.TREES[tree].manifest)
    shards = shard_tests.partition(files, weights, fallback, total, tree=tree)
    zero = sum(weights.get(f, fallback) for f in shards[0]) / CI_UNIT_WORKERS + serial_seconds
    timeout = job["timeout-minutes"]
    assert zero <= timeout * 60 - SHARD_JOB_OVERHEAD_SECONDS, (
        f"shard 0 projects {zero:.0f}s with the serial step against a "
        f"{timeout * 60 - SHARD_JOB_OVERHEAD_SECONDS}s budget"
    )


# ---------------------------------------------------------------------------
# scripts/check_serial_controls.py — exercised on SYNTHETIC XML only
# ---------------------------------------------------------------------------


def _serial_pairs() -> list[tuple[str, str]]:
    """(JUnit classname, function) for each id of the real SERIAL_CONTROLS list."""
    return [check_serial_controls.split_id(node_id) for node_id in _serial_ids()]


_SERIAL = _serial_pairs()


def _ids() -> str:
    return " ".join(_serial_ids())


def _case(module: str, name: str, *, verdict: str = "", drop: str = "", oracle: str = "") -> str:
    required = check_serial_controls.REQUIRED_PROPERTIES[name]
    props = []
    for prop in required:
        if prop == drop:
            continue
        value = "x"
        if prop in ("walk_oracle", "status_oracle"):
            value = oracle or (
                "passed"
                if name in check_serial_controls._POSITIVE
                else "precondition: the observer saw 60 of 60"
            )
        props.append(f'<property name="{prop}" value="{value}"/>')
    inner = f"<properties>{''.join(props)}</properties>{verdict}"
    return f'<testcase classname="{module}" name="{name}" time="0.1">{inner}</testcase>'


def _xml(tmp_path: Path, *cases: str, name: str = "j.xml") -> Path:
    path = tmp_path / name
    path.write_text(f"<testsuites><testsuite>{''.join(cases)}</testsuite></testsuites>")
    return path


def _run_checker(mode: str, junit: Path, tmp_path: Path) -> tuple[int, str]:
    import contextlib
    import io

    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = check_serial_controls.main(
            [mode, "--junit", str(junit), "--ids", _ids(), "--summary", str(tmp_path / "s.md")]
        )
    return code, buffer.getvalue()


def _all_cases(**override: Any) -> list[str]:
    return [_case(m, n, **override.get(n, {})) for m, n in _SERIAL]


def test_the_checker_proves_six_present_once_with_receipts(tmp_path: Path) -> None:
    code, out = _run_checker("present", _xml(tmp_path, *_all_cases()), tmp_path)
    assert code == 0, out
    assert out.startswith("PASS (present)")
    assert (tmp_path / "s.md").read_text().startswith("### Serial controls — PASS")


@pytest.mark.parametrize(
    "label",
    [
        "missing",
        "skipped",
        "failure",
        "error",
        "duplicate",
        "extra",
        "no_property",
        "positive_failed",
        "control_passed",
    ],
)
def test_the_checker_fails_every_violation_of_the_present_contract(
    tmp_path: Path, label: str
) -> None:
    cases = _all_cases()
    first_module, first_name = _SERIAL[0]
    control = _SERIAL[1][1]
    if label == "missing":
        cases = cases[1:]
    elif label == "skipped":
        cases[0] = _case(first_module, first_name, verdict="<skipped/>")
    elif label == "failure":
        cases[0] = _case(first_module, first_name, verdict="<failure>x</failure>")
    elif label == "error":
        cases[0] = _case(first_module, first_name, verdict="<error>x</error>")
    elif label == "duplicate":
        cases.append(cases[0])
    elif label == "extra":
        cases.append('<testcase classname="tests.unit.test_other" name="test_z" time="0"/>')
    elif label == "no_property":
        cases[0] = _case(first_module, first_name, drop="walk_report")
    elif label == "positive_failed":
        cases[0] = _case(first_module, first_name, oracle="failed: precondition")
    elif label == "control_passed":
        cases[1] = _case(_SERIAL[1][0], control, oracle="passed")
    code, out = _run_checker("present", _xml(tmp_path, *cases), tmp_path)
    assert code == 1, out
    assert out.startswith("FAIL (present)")


def test_the_checker_never_reads_a_missing_empty_or_garbled_xml_as_proof(
    tmp_path: Path,
) -> None:
    assert _run_checker("present", tmp_path / "nope.xml", tmp_path)[0] == 2
    assert _run_checker("absent", tmp_path / "nope.xml", tmp_path)[0] == 2
    empty = _xml(tmp_path, name="empty.xml")
    assert _run_checker("present", empty, tmp_path)[0] == 2
    garbled = tmp_path / "bad.xml"
    garbled.write_text("<testsuites><oops")
    assert _run_checker("absent", garbled, tmp_path)[0] == 2


def test_the_checker_proves_absence_and_fails_when_a_control_ran_in_the_shard(
    tmp_path: Path,
) -> None:
    other = '<testcase classname="tests.unit.test_other" name="test_z" time="0"/>'
    assert _run_checker("absent", _xml(tmp_path, other), tmp_path)[0] == 0
    code, out = _run_checker("absent", _xml(tmp_path, other, _all_cases()[0]), tmp_path)
    assert code == 1, out
    assert "ran in the ordinary shard run" in out


def test_the_checker_help_survives_stripped_docstrings(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``python -OO`` strips docstrings, so ``__doc__`` is None and ``--help`` must still work.

    The description used to be ``__doc__.split(...)``, which pyright rejects
    (``reportOptionalMemberAccess``) and which would raise ``AttributeError`` here. The
    module attribute is set to None in-process, so no child is started.
    """
    monkeypatch.setattr(check_serial_controls, "__doc__", None)
    with pytest.raises(SystemExit) as stop:
        check_serial_controls.main(["--help"])
    assert stop.value.code == 0
    assert "usage:" in capsys.readouterr().out


def test_the_checker_blocks_an_id_it_has_no_receipt_contract_for(tmp_path: Path) -> None:
    junit = _xml(tmp_path, *_all_cases())
    code = check_serial_controls.main(
        ["present", "--junit", str(junit), "--ids", "tests/unit/test_x.py::test_unknown"]
    )
    assert code == 2


@pytest.mark.parametrize("job", SHARD_JOB_IDS)
def test_ci_shard_matrix_covers_every_shard_the_partitioner_is_told_to_make(
    job: str, tmp_path: Path
) -> None:
    """The matrix must run every shard `--total` splits that tree into, and
    `main()` must emit all of them.

    This asserts the coverage invariant on the REAL entry point. The other
    guards call `partition()` directly, which leaves the layer CI actually
    invokes -- argument parsing, `--tree`/`--shard` selection,
    `shards[args.shard]` lookup, the `--out` write -- untested. Review round 1
    (MAJOR-2) demonstrated three mutations that silently stop test files from
    running while all guards stayed green:

      - `selected = shards[args.shard][:1]` in `main()`  -> 91 of 92 files skipped
      - matrix `[0, 1, 2, 3]` while `--total` stays 5    -> ~92 files never run
      - `--total 6` while the matrix stays 5             -> shard 5 orphaned

    The same three shapes exist for the e2e tree, where the matrix is a
    product: a `shard` axis of `[0, 1]` against `--total 3` orphans a third of
    the freeze guard on BOTH operating systems, with every leg reporting a
    pass. `--tree` is part of the plan read here, so a job pointed at the
    wrong tree (or at none, defaulting to `unit`) fails rather than sharding
    the wrong suite.

    None of those is caught by asserting the step merely *calls* the script,
    because nothing coupled the matrix length to `--total`. Both numbers are
    read from ci.yml here rather than from constants, so changing one without
    the other fails; and the union of what `main()` actually WRITES is
    compared against the collected suite, so a truncated or misselected
    write fails too.
    """
    run = _shard_step_run(job)
    tree, total = _shard_plan(job)

    matrix = _eval_full_shard_fallback(_ci_jobs()[job]["strategy"]["matrix"]["shard"])
    assert sorted(matrix) == list(range(total)), (
        f"the shard matrix fallback {sorted(matrix)} does not cover every shard of "
        f"--total {total}; files in the uncovered shards would never run"
    )

    # The step passes `--shard ${{ matrix.shard }}`, so the matrix value is
    # the argument. Drive main() the same way CI does, once per shard.
    assert "--shard" in run, f"{job}'s partition step no longer passes --shard"

    written: list[str] = []
    for shard in matrix:
        out = tmp_path / f"shard_{shard}.txt"
        rc = shard_tests.main(
            ["--tree", tree, "--shard", str(shard), "--total", str(total), "--out", str(out)]
        )
        assert rc == 0, f"main() failed for shard {shard}"
        written.extend(out.read_text().split())

    expected = shard_tests.collect_test_files(tree=tree)
    assert len(written) == len(set(written)), "a test file was written to two shards"
    assert set(written) == set(expected), (
        f"the files main() writes for the {tree} tree do not cover it; "
        f"missing={sorted(set(expected) - set(written))[:5]}"
    )


# ===========================================================================
# Change-scope gating: the classifier in scripts/ci_scope.py, and the wiring in
# ci.yml's `changes` job that reads it. Assertions A1-A14 and A16-A17 of the
# design review — A15 is cited by name in two comments below but is an assertion
# of the scope-gating change, not one in this file.
# ===========================================================================
