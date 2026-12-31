"""Guards for full-suite preconditions, merge-gate ritual, required aggregates, and pyright."""

from __future__ import annotations

import copy
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
import yaml

from scripts import merge_gate_advisory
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

MERGE_GATE_IF = "always() && needs.precondition.outputs.superseded != 'true'"


def test_every_heavy_full_suite_job_is_gated_on_the_precondition() -> None:
    """GH #4074: `!cancelled()` overrides `needs` success, so the gate must be explicit.

    A heavy job that forgot `needs.precondition.outputs.ok == 'true'` would run
    ~380 runner-minutes after a red precondition. The aggregate must also need
    the precondition so a red one turns the required check red.
    """
    jobs = yaml.safe_load(FULL_SUITE_YML.read_text())["jobs"]
    for job_id in ("test", "tui-e2e"):
        assert "precondition" in jobs[job_id]["needs"], job_id
        assert "needs.precondition.outputs.ok == 'true'" in jobs[job_id]["if"], job_id
        # `ok` alone could survive a late post-step failure of the precondition.
        assert "needs.precondition.result == 'success'" in jobs[job_id]["if"], job_id
        assert "needs.changes.outputs" in jobs[job_id]["if"], job_id
    # coverage-report rides `needs: test`: a skipped test skips it by default.
    assert jobs["coverage-report"]["needs"] == "test"
    assert "precondition" in jobs["merge-gate"]["needs"]
    assert jobs["precondition"]["permissions"] == {"contents": "read", "actions": "read"}

    # The fast-gate helper must always come from the trusted API fetch, never
    # from any checkout. A post-gate checkout is permitted ONLY for verified
    # `release_bump_batch` pushes already on `refs/heads/main` (so PRs never
    # run `actions/checkout` in `precondition`).
    def _conjunctive_clauses(expr: str) -> set[str]:
        assert "||" not in expr and "always()" not in expr, expr
        assert "(" not in expr and ")" not in expr, expr
        clauses = {part.strip() for part in expr.split("&&") if part.strip()}
        assert not any(c.startswith("!") for c in clauses), expr
        return clauses

    required_bump_clauses = {
        "github.event_name == 'push'",
        "github.ref == 'refs/heads/main'",
        "steps.gate.outputs.ok == 'true'",
        "steps.gate.outputs.release_bump_batch == 'true'",
    }
    pre_steps = jobs["precondition"]["steps"]
    gate_idx = next(i for i, st in enumerate(pre_steps) if st.get("id") == "gate")
    for st in pre_steps[: gate_idx + 1]:
        assert "actions/checkout" not in str(st), st.get("name")
    for st in pre_steps[gate_idx + 1 :]:
        if "actions/checkout" in str(st):
            clauses = _conjunctive_clauses(str(st.get("if") or ""))
            assert required_bump_clauses <= clauses, clauses
            assert (st.get("with") or {}).get("ref") == "${{ github.sha }}", st
    # Exact release-bump planner step overrides gate outputs cleanly and fails
    # closed to full 6-shard + 2-e2e on any error; PR `changes` must NEVER pass
    # `--allow-version-only-pyproject`.
    plan_bump = next(st for st in pre_steps if st.get("id") == "plan_bump")
    assert required_bump_clauses <= _conjunctive_clauses(str(plan_bump.get("if") or ""))
    assert "--allow-version-only-pyproject" in plan_bump["run"]
    assert "shards_json=[0, 1, 2, 3, 4, 5, 6, 7]" in plan_bump["run"]
    assert "e2e_shards_json=[0, 1, 2, 3]" in plan_bump["run"]
    assert "--allow-version-only-pyproject" not in str(jobs["changes"])
    # The trusted tree is the live main tip `changes` resolved, never the stale
    # event base SHA (which can predate the helper). `changes` must not depend
    # on `precondition` (a cycle) and must not be gated by it.
    assert jobs["precondition"]["needs"] == ["changes"]
    assert "precondition" not in jobs["changes"].get("needs", [])
    assert "needs.changes.outputs.gate_base" in str(jobs["precondition"])
    assert "pull_request.base.sha" not in str(jobs["precondition"])
    # Every heavy job names both gates, and the aggregate sees both.
    for job_id in ("test", "tui-e2e"):
        assert "changes" in jobs[job_id]["needs"], job_id
    assert {"changes", "precondition"} <= set(jobs["merge-gate"]["needs"])


def _full_suite_group(**kw: Any) -> tuple[str, bool]:
    concurrency = yaml.safe_load(FULL_SUITE_YML.read_text())["concurrency"]
    return _eval_ci_concurrency(concurrency, workflow="Main Full Suite", **kw)


def test_full_suite_concurrency_groups_by_role() -> None:
    """GH #4074 cut 1, evaluated, not string-matched.

    * the NIGHTLY keeps its own group (never replaced by a push or the hourly);
    * the HOURLY batch and main dispatches share `full-suite-main` (newest tip
      pending, cancel-in-progress false);
    * every main PUSH is isolated per SHA, so a pending RELEASE push run -- the
      run `make release-check` needs on that exact SHA -- can never be replaced
      by a later merge or the next hourly;
    * a PR gate keeps exactly its old per-ref group.
    """
    from scripts.fast_gate_check import HOURLY_CRON

    main = {"ref": "refs/heads/main"}
    assert _full_suite_group(event_name="schedule", sha="a1", schedule="17 7 * * *", **main) == (
        "full-suite-nightly",
        False,
    )
    assert _full_suite_group(event_name="schedule", sha="a1", schedule=HOURLY_CRON, **main) == (
        "full-suite-main",
        False,
    )
    assert (
        _full_suite_group(event_name="workflow_dispatch", sha="a1", **main)[0] == "full-suite-main"
    )
    release = _full_suite_group(
        event_name="push",
        sha="cccc3333",
        commit_message="chore(release): bump version to 1.0.0",
        **main,
    )
    ordinary = _full_suite_group(event_name="push", sha="dddd4444", **main)
    assert release[1] is False and "cccc3333" in release[0] and "dddd4444" in ordinary[0]
    assert len({release[0], ordinary[0], "full-suite-main", "full-suite-nightly"}) == 4
    assert _full_suite_group(
        ref="refs/pull/7/merge", event_name="pull_request", sha="eeee5555"
    ) == ("full-suite-refs/pull/7/merge", False)
    assert _full_suite_group(ref="refs/heads/train/x", event_name="workflow_dispatch", sha="f")[
        0
    ] == ("full-suite-refs/heads/train/x")


def test_hourly_cron_is_the_one_the_helper_gates() -> None:
    """The 6-hourly cron string is the ONLY rolling-batch-vs-nightly discriminator: pin the pair."""
    from scripts.fast_gate_check import HOURLY_CRON

    full = yaml.safe_load(FULL_SUITE_YML.read_text())
    crons = [entry["cron"] for entry in full.get("on", full.get(True))["schedule"]]
    assert sorted(crons) == sorted(["17 7 * * *", HOURLY_CRON]), crons
    fields = HOURLY_CRON.split()
    assert fields[0] not in ("0", "17") and fields[1] == "*/6" and fields[2:] == ["*"] * 3
    step = next(st for st in full["jobs"]["precondition"]["steps"] if st.get("id") == "gate")
    assert step["env"]["SCHEDULE"] == "${{ github.event.schedule }}"
    assert '--schedule "$SCHEDULE"' in step["run"] and '--run-id "$GITHUB_RUN_ID"' in step["run"]


def _base_helper_source() -> str | None:
    """The trusted base's fast_gate_check.py: origin/main locally; HEAD^1 in CI.

    CI checks out the PR merge ref with fetch-depth 2 and no origin/main, and
    a merge ref's first parent IS the base tip the precondition fetches from.
    """
    for rev in ("origin/main", "HEAD^1"):
        proc = subprocess.run(
            ["git", "show", f"{rev}:scripts/fast_gate_check.py"],
            cwd=REPO,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout
    return None


def _precondition_argv(tmp_path: Path, event: str) -> list[str]:
    """Execute the precondition step's real `run:` script with python3 stubbed."""
    full = yaml.safe_load(FULL_SUITE_YML.read_text())
    step = next(st for st in full["jobs"]["precondition"]["steps"] if st.get("id") == "gate")
    stub_dir = tmp_path / "bin"
    stub_dir.mkdir(exist_ok=True)
    argv_file = tmp_path / f"argv-{event}"
    stub = stub_dir / "python3"
    stub.write_text(
        f"#!{sys.executable}\nimport json, sys\n"
        f"open({str(argv_file)!r}, 'w').write(json.dumps(sys.argv[1:]))\n"
    )
    stub.chmod(0o755)
    env = {
        "PATH": f"{stub_dir}:/usr/bin:/bin",
        "EVENT": event,
        "PR_NUMBER": "4527" if event == "pull_request" else "",
        "PR_HEAD_SHA": "a" * 40 if event == "pull_request" else "",
        "PR_HEAD_REPO": "damianvtran/local-operator" if event == "pull_request" else "",
        "SCHEDULE": "41 * * * *" if event == "schedule" else "",
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_REPOSITORY": "damianvtran/local-operator",
        "GITHUB_REF": "refs/pull/4527/merge" if event == "pull_request" else "refs/heads/main",
        "GITHUB_REF_NAME": "4527/merge" if event == "pull_request" else "main",
        "GITHUB_SHA": "b" * 40,
        "GITHUB_RUN_ID": "123",
        "GITHUB_OUTPUT": str(tmp_path / "out"),
        "GITHUB_STEP_SUMMARY": str(tmp_path / "sum"),
    }
    # Actions' default `run` shell on ubuntu-latest: bash -e.
    subprocess.run(["bash", "-e", "-c", step["run"]], env=env, check=True, timeout=30)
    argv = json.loads(argv_file.read_text())
    assert argv[0] == f"{tmp_path}/fast_gate_check.py"
    return argv[1:]


def test_pr_path_argv_parses_under_the_base_helper(tmp_path: Path) -> None:
    """PR #4527 QA Q1: the PR-path precondition argv must parse under main's helper.

    On `pull_request` the precondition runs the TRUSTED BASE helper while the
    workflow comes from the PR, so a new flag on the PR path makes the old
    argparse exit 2 and turns the required `Merge gate (full suite)` red. New
    flags belong on the non-PR path only (where the helper is the run's own).
    """
    import importlib.util

    pr_argv = _precondition_argv(tmp_path, "pull_request")
    assert "--schedule" not in pr_argv and "--run-id" not in pr_argv, pr_argv
    source = _base_helper_source()
    if source is None:
        pytest.skip("no base revision (origin/main or HEAD^1) to read the helper from")
    base = tmp_path / "base_fast_gate_check.py"
    base.write_text(source)
    spec = importlib.util.spec_from_file_location("base_fast_gate_check", base)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    parsed = module._parse(pr_argv)  # argparse raises SystemExit(2) on an unknown flag
    assert parsed.event == "pull_request" and parsed.pr == 4527

    # Off pull_request the run's own helper gets the batching inputs.
    from scripts.fast_gate_check import _parse

    sched = _parse(_precondition_argv(tmp_path, "schedule"))
    assert sched.schedule == "41 * * * *" and sched.run_id == 123


def test_release_check_axes_match_the_non_pr_matrix() -> None:
    """`make release-check` requires these axes; they must be what nightly/push/dispatch run."""
    from scripts.fast_gate_check import RELEASE_OSES, RELEASE_PYTHONS

    jobs = yaml.safe_load(FULL_SUITE_YML.read_text())["jobs"]
    for event, sched in (("push", None), ("schedule", "17 7 * * *"), ("workflow_dispatch", None)):
        for job in ("test", "coverage-report"):
            raw = jobs[job]["strategy"]["matrix"]["python-version"]
            assert (
                tuple(_eval_pr_conditional_matrix(raw, event, schedule=sched)) == RELEASE_PYTHONS
            ), job
        raw_os = jobs["tui-e2e"]["strategy"]["matrix"]["os"]
        assert tuple(_eval_pr_conditional_matrix(raw_os, event, schedule=sched)) == RELEASE_OSES
    makefile = (REPO / "Makefile").read_text()
    assert "release-check:" in makefile and "--release-check" in makefile
    agents = (REPO / "AGENTS.md").read_text()
    # QA Q4: the runbook runs origin/main's helper, never the shared
    # checkout's (whatever branch or dirty state it is in), right before the cut.
    check = (
        "git -C ~/local-operator show origin/main:scripts/fast_gate_check.py | python3 - --local"
    )
    assert check in agents and "--release-check" in agents[agents.index(check) :][:200]
    assert "make -C ~/local-operator release-check" not in agents
    assert agents.index(check) < agents.index("gh release create vX.Y.Z --target")


def test_pr_merge_gate_path_still_runs_every_shard() -> None:
    """Risk-tiered PR merge gates must stay fail-open to full [0..5] / [0, 1],
    run Python 3.13 + Linux-only without coverage on PRs, and keep the fail-soft
    red-range step after the verdict."""
    jobs = yaml.safe_load(FULL_SUITE_YML.read_text())["jobs"]
    unit_gate = (
        "!cancelled() && needs.precondition.result == 'success' && "
        "needs.precondition.outputs.ok == 'true' && needs.changes.outputs.unit != 'false' && "
        "needs.changes.outputs.run_unit != 'false' && "
        "needs.precondition.outputs.run_unit != 'false'"
    )
    e2e_gate = (
        "!cancelled() && needs.precondition.result == 'success' && "
        "needs.precondition.outputs.ok == 'true' && needs.changes.outputs.tui != 'false' && "
        "needs.changes.outputs.run_e2e != 'false' && "
        "needs.precondition.outputs.run_e2e != 'false'"
    )
    assert " ".join(jobs["test"]["if"].split()) == unit_gate
    assert " ".join(jobs["tui-e2e"]["if"].split()) == e2e_gate
    assert _eval_full_shard_fallback(jobs["test"]["strategy"]["matrix"]["shard"]) == [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
    ]
    assert _eval_full_shard_fallback(jobs["tui-e2e"]["strategy"]["matrix"]["shard"]) == [0, 1, 2, 3]
    assert _eval_pr_conditional_matrix(
        jobs["test"]["strategy"]["matrix"]["python-version"], "pull_request"
    ) == ["3.13"]
    assert _eval_pr_conditional_matrix(
        jobs["tui-e2e"]["strategy"]["matrix"]["os"], "pull_request"
    ) == ["ubuntu-latest"]
    # Coverage is skipped on PR merge gates (only nightly/main/dispatch enforce it).
    assert "needs.test.outputs.run_coverage != 'false'" in jobs["coverage-report"]["if"]
    steps = jobs["merge-gate"]["steps"]
    names = [st.get("name") for st in steps]
    red = steps[names.index("Name the merge range of a red main run")]
    assert names.index("Fail unless every needed job succeeded or was skipped") < names.index(
        red["name"]
    )
    assert red["if"] == "failure() && github.ref == 'refs/heads/main'"
    assert red["continue-on-error"] is True
    assert "--red-range" in red["run"] and "|| true" in red["run"]
    assert jobs["merge-gate"]["permissions"] == {"contents": "read", "actions": "read"}


def test_merge_gate_aggregates_every_full_suite_job() -> None:
    """One stable required name, `always()`, unconditional, over every suite job.

    `needs` is derived, not listed: a new suite job that the aggregate does not
    wait on is a job that can go red while the required check stays green —
    the whole defect this gate exists to prevent.
    """
    jobs = yaml.safe_load(FULL_SUITE_YML.read_text())["jobs"]
    gate = jobs["merge-gate"]
    assert gate["name"] == "Merge gate (full suite)", (
        f"the required check name drifted to {gate['name']!r}: branch protection "
        "names this exact string, and a rename stops gating silently"
    )
    assert gate["if"] == MERGE_GATE_IF, (
        "the aggregate must report on EVERY run of this workflow, whatever event "
        "started it — a condition that can be false publishes `skipped`, which "
        f"satisfies a required check (if: {gate['if']!r})"
    )
    assert set(gate["needs"]) == set(jobs) - {"merge-gate"}, (
        "merge-gate must need every job that can go red, or a red suite passes "
        f"it (needs={gate['needs']!r}, jobs={sorted(jobs)!r})"
    )
    assert not gate.get(
        "continue-on-error"
    ), "continue-on-error makes a required check report success for a red run"
    # The verdict step by name: the fail-soft red-range step follows it.
    _assert_gate_allowlists_results(_gate_step_runs()["merge-gate"])


def test_no_merge_gate_job_is_conditional_on_the_label_name() -> None:
    """Hostile case: GitHub counts `skipped` as a passed required check.

    A job whose `if:` read the label would report `skipped` on a run started by
    ANY OTHER label, and a red PR would then merge on a check that never ran.
    The invariant is about the label CONTEXT, so both spellings are refused:
    `github.event.label.name` (singular, one label) is as good a hole as
    `github.event.pull_request.labels.*.name`, and so is any `contains(` written
    over either — a name test can be built from any of them. Asserted over
    EVERY job, not just the aggregate: a conditional suite job skips the
    coverage while the gate goes on reporting `success` for it.
    """
    jobs = yaml.safe_load(FULL_SUITE_YML.read_text())["jobs"]
    for job_id, job in jobs.items():
        condition = str(job.get("if") or "")
        assert not re.search(r"\blabels?\b", condition), (
            f"full-suite `{job_id}` tests the pull-request label in its `if:` "
            f"({condition!r}). A label-gated job reports `skipped` on a run "
            "started by another label, and `skipped` satisfies a required "
            "status check — a red PR would merge"
        )
        assert not re.search(r"contains\([^()]*\blabels?\b", condition), (
            f"full-suite `{job_id}` builds a label-name test with `contains(` "
            f"({condition!r}); the same `skipped` hole, written the long way"
        )
        # The ritual's own label, named directly: the context rules above are the
        # invariant, this is the instance the repository actually uses.
        assert "ready-to-merge" not in condition, (
            f"full-suite `{job_id}` names the re-arm label in its `if:` " f"({condition!r})"
        )


def test_no_full_suite_job_is_conditional_on_the_triggering_event() -> None:
    """A job `if:` must never depend on WHICH event started the run.

    This workflow starts on four events (`labeled` PRs, `push`, `schedule`,
    `workflow_dispatch`) and every run publishes its checks on its OWN SHA, so
    an event condition is a way to publish `skipped` on a head whose suite ran
    red — and GitHub counts `skipped` as a satisfied required check. The
    aggregate carried exactly that hole until PR #3631: `if: always() &&
    github.event_name == 'pull_request'` left `Merge gate (full suite)` =
    `skipped` on a PR head after the documented `WIDE:` `workflow_dispatch`,
    while that dispatch's suite was red (run 42501880282).

    What stays legitimate is data about the DIFF, not about the event:
    `always()`, `!cancelled()` and the `needs.changes.outputs.*` classifier
    flags. Those may skip a job — the aggregate passes a classifier skip on
    purpose, because a docs-only head must stay mergeable.
    """
    jobs = yaml.safe_load(FULL_SUITE_YML.read_text())["jobs"]
    for job_id, job in jobs.items():
        condition = str(job.get("if") or "")
        assert "github." not in condition, (
            f"full-suite `{job_id}` conditions its `if:` on the triggering event "
            f"or the repo context ({condition!r}). Every run lands its checks on "
            "the SHA it ran on and a `skipped` job satisfies a required status "
            "check, so a job must be scheduled by the classifier "
            "(`needs.changes.outputs.*`), never by which event ran"
        )
    assert (
        jobs["merge-gate"]["if"] == MERGE_GATE_IF
    ), "the aggregate is the required check: only the push-superseded data may skip it"


def test_the_makefile_rearms_the_merge_gate_with_the_label_ritual() -> None:
    """Hostile cases: a push after the gate, and a ritual that arms nothing.

    A push AFTER the gate leaves the check on the old head, where it blocks the
    merge — the intended block, but it has to be exitable by an agent with no
    UI access and no way to re-point a check at a SHA. Removing and re-adding
    the label is that exit, so the target is pinned like any other gate.

    It is also pinned for the opposite failure (QA round 1, Q-3): a ritual that
    PRINTS success without arming anything. `.[0]` on an empty run list renders
    `null`, `--limit 1` returns the PREVIOUS run on any re-arm (so `gh run
    watch` exits on an old verdict immediately), and an `|| true` removal leaves
    the label on, which makes the add a no-op, fires no `labeled` event and
    strands the head in "Expected".
    """
    makefile = MAKEFILE.read_text()
    assert re.search(r"^merge-gate: ##", makefile, re.M), (
        "`make merge-gate PR=<n>` is gone: after a push the required check "
        "sits in Expected forever with no documented way out"
    )
    recipe = _makefile_recipe_blocks()["merge-gate"]
    for needle in (
        "--remove-label ready-to-merge",
        "--add-label ready-to-merge",
        "gh label create ready-to-merge",
        "gh run watch",
        "gh pr checks",
        "PR=<number>",
    ):
        assert needle in recipe, f"the merge-gate ritual lost {needle!r}"
    # Remove-THEN-add is load-bearing, not cosmetic: `--add-label` on a label
    # that is already present is a no-op, so no `labeled` event fires and the
    # head stays in "Expected" while the ritual reports success.
    assert recipe.index("--remove-label ready-to-merge") < recipe.index(
        "--add-label ready-to-merge"
    ), "the ritual must remove the label before adding it, or no event fires"
    # It must be able to TELL whether it armed anything: the PR is validated
    # open first, the new run is resolved by head SHA + created-after (never by
    # row order), and a missing run is a non-zero exit with the next commands,
    # not a `gh run watch null`.
    assert '!= "OPEN"' in recipe, "a closed or nonexistent PR must be refused"
    assert "headRefOid" in recipe, "the ritual must know the PR's head SHA"
    assert (
        "headSha" in recipe and "createdAt" in recipe
    ), "the new run must be resolved by head SHA + created-after, not row order"
    assert (
        'jq -r --arg sha "$$head_sha"' in recipe
    ), "the run list must be filtered by the system `jq`, which does accept `--arg`"
    assert '--arg prev "$$prev"' in recipe, "the previous run's id must not match"
    # R6, measured on gh 2.100.0: `gh` has NO `--arg` flag and its `--jq` takes
    # exactly one token, so `--jq --arg sha … --arg since … --arg prev …` exits 1
    # with `unknown flag: --arg`. The recipe discarded that stderr, so `prev`
    # was always empty and the poll — which passed the same flags — never
    # matched: the success branch was unreachable and every arming reported
    # failure. The values must travel to `jq` by pipe, never to `gh`.
    for segment in re.split(r"[|;\n]", recipe):
        if re.search(r"\bgh\s+\w", segment):
            assert "--arg" not in segment, (
                "`gh` has no `--arg` flag (`unknown flag: --arg` on 2.100.0); a "
                f"jq argument must go to `jq`, not to gh: {segment.strip()!r}"
            )
    assert "--jq --" not in recipe, (
        "`--jq` takes exactly one token, so `--jq --arg` hands gh a flag it does "
        "not have and the query never runs"
    )
    # The bound is arithmetic the failure message promises out loud: 12 polls
    # 5 s apart is the "60 s" an operator reads when it gives up.
    attempts = int(re.search(r"-lt (\d+)", recipe).group(1))
    poll_pause = int(re.findall(r"sleep (\d+)", recipe)[-1])
    assert attempts * poll_pause == 60, (
        f"the poll is {attempts} attempts x {poll_pause} s = {attempts * poll_pause} s "
        "but its failure message promises 60 s"
    )
    assert "within 60 s" in recipe, "the bound must be stated where it fails"
    assert (
        "--limit 1\n" not in recipe and "--limit 1 " not in recipe
    ), "`--limit 1` cannot tell the new run from the previous one"
    assert "exit 1" in recipe, "arming nothing must exit non-zero, not print null"
    # The removal is the one call that may NOT be softened: `|| true` there is
    # what let a failed removal pass as a successful arm (QA round 1, Q-3).
    assert (
        "could not remove ready-to-merge" in recipe
    ), "a failed label removal must fail loudly, not be swallowed"
    assert recipe.count("|| true") == 1, (
        "the only tolerated soft failure is the idempotent `gh label create`; a "
        "swallowed `--remove-label` leaves the label on, so the add is a no-op, "
        "no event fires and the ritual still reports success"
    )


#: The head SHA the stubbed `gh` reports. Hex, as GitHub's `headRefOid` is.
_MERGE_GATE_SHA = "0123456789abcdef0123456789abcdef01234567"
#: Format-identical to the recipe's `date -u +%Y-%m-%dT%H:%M:%SZ` (which is what
#: it compares `createdAt` against): one run comfortably after that instant and
#: one comfortably before it, so both of the poll's predicates are exercised
#: rather than the test racing the wall clock.
_MERGE_GATE_AFTER = "2999-01-01T00:00:00Z"
_MERGE_GATE_BEFORE = "2000-01-01T00:00:00Z"
#: A stubbed `gh`: records every call, answers with the OUTPUT of the queries the
#: ritual reads, and reproduces the one flag real `gh` does not have (R6). On gh
#: 2.100.0 `gh run list … --jq --arg sha …` exits 1 with `unknown flag: --arg`;
#: the recipe discarded that stderr, so `prev` stayed empty, the poll matched
#: nothing and the ritual reported failure for every run it armed. The stub
#: rejects `--arg` the same way, so a regression fails here instead of only on a
#: real arming. Historical `run list` answers raw JSON for the real `jq`;
#: the active-run existence query also returns raw JSON for response validation.
_MERGE_GATE_GH_BODY = """
import json
import os
import sys
from pathlib import Path

args = sys.argv[1:]
with Path(os.environ["STUB_LOG"]).open("a") as handle:
    handle.write(" ".join(args) + "\\n")


def answer(message, code):
    print(message, file=sys.stderr if code else sys.stdout)
    raise SystemExit(code)


if "--arg" in args:
    answer("unknown flag: --arg", 1)

if args[:2] == ["pr", "view"]:
    if "state,headRefOid,headRefName,headRepository,headRepositoryOwner" in args:
        if os.environ.get("STUB_PR_MISSING") == "1":
            answer("graphql: Could not resolve to a PullRequest", 1)
        print(
            os.environ["STUB_STATE"],
            os.environ["STUB_SHA"],
            os.environ["STUB_HEAD"],
            "damianvtran/local-operator",
        )
        raise SystemExit(0)
    if "labels" in args:
        for label in json.loads(Path(os.environ["STUB_LABEL_STATE"]).read_text()):
            print(label)
        raise SystemExit(0)
    answer("unexpected pr view: " + " ".join(args), 3)

if args[:2] == ["repo", "view"]:
    print("damianvtran/local-operator")
    raise SystemExit(0)

if args[:2] == ["label", "create"]:
    answer("Label already exists", 1)

if args[:2] == ["pr", "edit"]:
    if "--remove-label" in args and os.environ.get("STUB_REMOVE_FAIL") == "1":
        answer("could not update label", 1)
    label_state = Path(os.environ["STUB_LABEL_STATE"])
    labels = json.loads(label_state.read_text())
    if "--remove-label" in args:
        labels.remove(args[args.index("--remove-label") + 1])
    if "--add-label" in args:
        label = args[args.index("--add-label") + 1]
        if label not in labels:
            labels.append(label)
    label_state.write_text(json.dumps(labels))
    with Path(os.environ["STUB_LABEL_TRANSITIONS"]).open("a") as handle:
        handle.write(json.dumps(labels) + "\\n")
    raise SystemExit(0)

if args[:2] == ["run", "rerun"]:
    # Failed-only rerun (GH #4074 cut 2): refuse like the real API when asked.
    if os.environ.get("STUB_RERUN_FAIL"):
        answer(os.environ["STUB_RERUN_FAIL"], 1)
    Path(os.environ["STUB_RERUN_DONE"]).write_text("1")
    raise SystemExit(0)

if args[:2] == ["run", "view"]:
    # `--json attempt --jq .attempt`: the attempt moves only once a rerun was
    # accepted, unless the case pins it (STUB_VIEW_ATTEMPT) to model a stall.
    if os.environ.get("STUB_VIEW_ATTEMPT"):
        print(os.environ["STUB_VIEW_ATTEMPT"])
    else:
        done = Path(os.environ["STUB_RERUN_DONE"]).exists()
        print(int(os.environ.get("STUB_PREV_ATTEMPT", "1")) + (1 if done else 0))
    raise SystemExit(0)

if args[:2] == ["run", "list"]:
    if "--status" in args:
        if "--commit" not in args or "--event=pull_request" not in args:
            answer("active lookup must filter head and eligible event", 3)
        status = args[args.index("--status") + 1]
        sha = args[args.index("--commit") + 1]
        failure = os.environ.get("STUB_ACTIVE_FAIL", "0")
        if failure != "0":
            counter = Path(os.environ["STUB_ACTIVE_COUNT"])
            failures = int(counter.read_text()) if counter.exists() else 0
            counter.write_text(str(failures + 1))
            if failures < int(os.environ.get("STUB_ACTIVE_FAILURES", "999")):
                answer(failure, 1)
        if os.environ.get("STUB_ACTIVE_RESPONSE"):
            answer(os.environ["STUB_ACTIVE_RESPONSE"], 0)
        print(json.dumps([
            {"databaseId": run["databaseId"], "url": run["url"]}
            for run in json.loads(os.environ.get("STUB_ACTIVE_RUNS", "[]"))
            if run["headSha"] == sha and run["status"] == status
        ][:1]))
        raise SystemExit(0)
    counter = Path(os.environ["STUB_RUN_LIST_COUNT"])
    calls = int(counter.read_text()) if counter.exists() else 0
    counter.write_text(str(calls + 1))
    # Call 1 is the pre-arm lookup for the run to exclude; every later call is
    # one attempt of the bounded poll.
    print(os.environ["STUB_PREV_RUNS" if calls == 0 else "STUB_POLL_RUNS"])
    raise SystemExit(0)

answer("unexpected gh call: " + " ".join(args), 3)
"""
#: Stands in for scripts/fast_gate_check.py (unit-tested on its own against a
#: fake API in tests/unit/test_fast_gate_check.py): records its argv and exits
#: with the verdict code the case asks for, printing the helper's line shape.
_FAST_GATE_STUB_BODY = """
import os
import sys
from pathlib import Path

Path(os.environ["STUB_FAST_ARGV"]).write_text(" ".join(sys.argv[1:]))
rc = int(os.environ.get("STUB_FAST_RC", "0"))
LINES = {
    0: "FAST-CI OK: stub green",
    1: "FAST-CI NOT GREEN: ci.yml run 9 is queued, not finished. Full suite not started.",
    3: "FAST-CI NOT GREEN: GitHub API unavailable (stub); unknown is not green.",
}
print(LINES[rc])
raise SystemExit(rc)
"""


def _merge_gate_runs(*runs: tuple[int, str]) -> str:
    """A `gh run list --json databaseId,url,headSha,createdAt` payload."""
    return json.dumps(
        [
            {
                "databaseId": run_id,
                "url": "https://github.com/damianvtran/local-operator/actions/runs/" f"{run_id}",
                "headSha": _MERGE_GATE_SHA,
                "createdAt": created_at,
            }
            for run_id, created_at in runs
        ]
    )


def _arm_merge_gate(
    tmp_path: Path,
    *,
    state: str = "OPEN",
    labels: str = "",
    remove_fail: str = "0",
    pr_missing: str = "0",
    prev_runs: str = "[]",
    poll_runs: str = "[]",
    active_runs: str = "[]",
    active_fail: str = "0",
    active_failures: int = 999,
    active_response: str = "",
    know_run_exists: bool = False,
    fast_rc: int = 0,
    makefile: Path | None = None,
    cwd: Path | None = None,
    fast_helper: str | None = "stub",
    extra_env: dict[str, str] | None = None,
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    """Run the REAL `make merge-gate` target with a stubbed `gh` on PATH.

    `makefile`/`cwd` default to the repo Makefile run from `tmp_path` (not a git
    checkout, so helpers fall back to the Makefile's directory). `fast_helper`
    is the FAST_GATE_HELPER override: "stub" (default) for the recording stub,
    a path to point it elsewhere, or None for no override at all.

    `make` runs it, not the extracted recipe text: `$$` is make's escape for a
    literal `$`, so a shell handed that text directly would read every variable
    as its own process id. `sleep` is stubbed as well — the real bound is 12
    attempts 5 s apart plus a 3 s pause after a removal, which is 63 s per case;
    the bound's ARITHMETIC is pinned in the test above instead.

    Returns the process and every `gh` invocation, in order, as argv joined by
    spaces.
    """
    shim = tmp_path / "bin"
    shim.mkdir(exist_ok=True)
    (shim / "gh").write_text(f"#!{sys.executable}\n{_MERGE_GATE_GH_BODY}")
    (shim / "gh").chmod(0o755)
    (shim / "sleep").write_text(f"#!{sys.executable}\n")
    (shim / "sleep").chmod(0o755)
    fast_stub = tmp_path / "fast_gate_stub.py"
    fast_stub.write_text(_FAST_GATE_STUB_BODY)
    (tmp_path / "home").mkdir(exist_ok=True)
    log = tmp_path / "gh.log"
    # Persist boundary state: a re-arm must really remove/add the existing label,
    # not merely record an add intention that would emit no labeled event.
    (tmp_path / "labels.json").write_text(json.dumps(labels.split()))
    env = {
        **{k: v for k, v in os.environ.items() if not k.startswith("CMUX_")},
        "PATH": f"{shim}{os.pathsep}{os.environ.get('PATH', '')}",
        "HOME": str(tmp_path / "home"),
        "STUB_LOG": str(log),
        "STUB_RUN_LIST_COUNT": str(tmp_path / "runlist.count"),
        "STUB_SHA": _MERGE_GATE_SHA,
        "STUB_HEAD": "ci/merge-gate-merge-gate",
        "STUB_STATE": state,
        "STUB_LABEL_STATE": str(tmp_path / "labels.json"),
        "STUB_LABEL_TRANSITIONS": str(tmp_path / "label-transitions.jsonl"),
        "STUB_REMOVE_FAIL": remove_fail,
        "STUB_PR_MISSING": pr_missing,
        "STUB_PREV_RUNS": prev_runs,
        "STUB_POLL_RUNS": poll_runs,
        "STUB_ACTIVE_RUNS": active_runs,
        "STUB_ACTIVE_FAIL": active_fail,
        "STUB_ACTIVE_FAILURES": str(active_failures),
        "STUB_ACTIVE_COUNT": str(tmp_path / "active.count"),
        "STUB_ACTIVE_RESPONSE": active_response,
        "STUB_FAST_RC": str(fast_rc),
        "STUB_FAST_ARGV": str(tmp_path / "fast.argv"),
        "STUB_RERUN_DONE": str(tmp_path / "rerun.done"),
        **(extra_env or {}),
    }
    proc = subprocess.run(
        [
            "make",
            "-f",
            str(makefile or MAKEFILE),
            "merge-gate",
            "PR=3631",
            *(
                []
                if fast_helper is None
                else [f"FAST_GATE_HELPER={fast_stub if fast_helper == 'stub' else fast_helper}"]
            ),
            *(["I_KNOW_A_GATE_RUN_EXISTS=1"] if know_run_exists else []),
        ],
        cwd=str(cwd or tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    return proc, (log.read_text().splitlines() if log.exists() else [])


def _makefile_copy(tmp_path: Path) -> Path:
    """A byte copy of the repo Makefile in a directory with no scripts/ beside it."""
    copy = tmp_path / "elsewhere" / "Makefile"
    copy.parent.mkdir()
    copy.write_bytes(MAKEFILE.read_bytes())
    return copy


def test_merge_gate_from_a_makefile_copy_resolves_helpers_from_the_repo_root(
    tmp_path: Path,
) -> None:
    """`make -f <copy> merge-gate` inside the checkout uses the checkout's helpers.

    Before the fix both helpers resolved next to the Makefile copy: the missing
    advisory read as a lookup outage ("lookup unavailable … proceeding to arm
    without duplicate detection") and the missing fast-gate helper as an unmet
    precondition. Neither FAST_GATE_HELPER nor any helper path is overridden.
    """
    proc, calls = _arm_merge_gate(
        tmp_path,
        labels="synthetic",
        poll_runs=_merge_gate_runs((5678, _MERGE_GATE_AFTER)),
        makefile=_makefile_copy(tmp_path),
        cwd=MAKEFILE.parent,
        fast_helper=None,
        # The REAL fast-gate helper runs here; keep it off the network: a
        # synthetic token against a closed local port is "could not decide"
        # (rc 3), which warns and arms by design and proves the helper was FOUND.
        extra_env={"GH_TOKEN": "synthetic-token", "GITHUB_API_URL": "http://127.0.0.1:9"},
    )
    assert "can't open file" not in proc.stderr, proc.stderr
    assert "lookup unavailable" not in proc.stderr, proc.stderr
    assert "WARNING: could not confirm fast CI locally" in proc.stderr, proc.stderr
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    assert sum("--status" in call for call in calls) == 5, calls
    assert json.loads((tmp_path / "labels.json").read_text()) == ["synthetic", "ready-to-merge"]


@pytest.mark.parametrize("missing", ["fast_gate_check.py", "merge_gate_advisory.py"])
def test_merge_gate_refuses_when_a_helper_is_missing(tmp_path: Path, missing: str) -> None:
    """A missing helper is a named refusal before any `gh` label write, never a degraded arm."""
    if missing == "fast_gate_check.py":
        # Repo Makefile (advisory present), fast-gate helper pointed at nothing.
        absent = tmp_path / "nowhere" / "fast_gate_check.py"
        stub: dict[str, Any] = {"fast_helper": str(absent)}
    else:
        # A copy run outside any checkout falls back to its own directory, which
        # has no scripts/; the fast-gate stub override is still present.
        copy = _makefile_copy(tmp_path)
        absent = copy.parent / "scripts" / "merge_gate_advisory.py"
        stub = {"makefile": copy}
    proc, calls = _arm_merge_gate(
        tmp_path,
        labels="synthetic",
        poll_runs=_merge_gate_runs((5678, _MERGE_GATE_AFTER)),
        **stub,
    )
    assert proc.returncode == 2, f"{proc.stdout}\n{proc.stderr}"
    assert f"make merge-gate: helper not found: {absent}" in proc.stderr, proc.stderr
    assert "no label changed" in proc.stderr
    assert "WARNING" not in proc.stderr and "re-armed" not in proc.stdout
    assert json.loads((tmp_path / "labels.json").read_text()) == ["synthetic"]
    assert not any(call.startswith(("pr edit", "label create")) for call in calls), calls
    assert not (tmp_path / "label-transitions.jsonl").exists()


def test_the_merge_gate_ritual_prints_the_run_it_armed(tmp_path: Path) -> None:
    """The success branch must be reachable: it prints the NEW run's URL.

    R6, as a behaviour. The poll used to hand jq's own flags to `gh`
    (`--jq --arg sha …`), which exits 1 with `unknown flag: --arg`; the recipe
    assigned empty on failure, so no attempt of the bounded poll could ever
    match and the ritual reported "armed … but no NEW run" for an arming it had
    just performed. Mutation that must fail this: put `--arg` back on the `gh`
    call, or drop the `!= prev` / `createdAt >= since` predicates.
    """
    previous, armed = 1111, 2222
    proc, calls = _arm_merge_gate(
        tmp_path,
        # Already labelled, so the remove-then-add order is exercised too: a
        # `--add-label` over a present label is a no-op, fires no `labeled`
        # event and strands the head in "Expected" while printing success.
        labels="ready-to-merge",
        prev_runs=_merge_gate_runs((previous, _MERGE_GATE_BEFORE)),
        poll_runs=_merge_gate_runs((armed, _MERGE_GATE_AFTER), (previous, _MERGE_GATE_BEFORE)),
    )
    assert proc.returncode == 0, f"the ritual failed: {proc.stdout}\n{proc.stderr}"
    url = f"https://github.com/damianvtran/local-operator/actions/runs/{armed}"
    assert url in proc.stdout, (
        f"the ritual did not print the URL of the run it armed ({url}); it said: " f"{proc.stdout}"
    )
    assert (
        f"gh run watch {armed} --exit-status" in proc.stdout
    ), f"the follow command must name the armed run, not the previous one: {proc.stdout}"
    assert (
        f"runs/{previous}" not in proc.stdout
    ), f"the ritual printed the PREVIOUS run on this head: {proc.stdout}"
    edits = [call for call in calls if call.startswith("pr edit")]
    assert (
        edits[:1] and "--remove-label" in edits[0]
    ), f"a present label must be removed first, or no event fires: {calls}"
    assert len(edits) > 1 and "--add-label" in edits[1], f"the add must follow the removal: {calls}"


@pytest.mark.parametrize("labels", ["", "ready-to-merge"])
def test_merge_gate_refuses_to_arm_while_fast_ci_is_not_green(tmp_path: Path, labels: str) -> None:
    """GH #4194/#4215/#4145: arming on a queued ci.yml run bought a red gate.

    The runner's precondition fails closed without waiting, so a label armed
    before `CI Gate` is green produced `Merge gate (full suite)` = failure with
    no test run. The ritual must ask the SAME helper first and, on a decided
    not-green (exit 1), change NO label (a present label stays present, so no
    stale gate is disturbed either) and say how to retry. Mutation that must
    fail this: drop the pre-check, or arm on exit 1.
    """
    proc, calls = _arm_merge_gate(tmp_path, labels=labels, fast_rc=1)
    assert proc.returncode != 0, proc.stdout + proc.stderr
    assert "NOT ARMED on PR #3631" in proc.stderr and "no label changed" in proc.stderr
    assert "is queued, not finished" in proc.stderr
    assert "then re-run: make merge-gate PR=3631" in proc.stderr
    assert not [c for c in calls if c.startswith(("pr edit", "label create", "run list"))], calls
    assert json.loads((tmp_path / "labels.json").read_text()) == labels.split()
    argv = (tmp_path / "fast.argv").read_text()
    for needle in (
        "--local",
        "--event pull_request",
        "--repo damianvtran/local-operator",
        "--pr 3631",
        f"--head-sha {_MERGE_GATE_SHA}",
        "--head-repo damianvtran/local-operator",
    ):
        assert needle in argv, (needle, argv)


@pytest.mark.parametrize(("fast_rc", "warns"), [(0, False), (3, True)])
def test_merge_gate_arms_on_green_or_on_an_undecidable_local_check(
    tmp_path: Path, fast_rc: int, warns: bool
) -> None:
    """Green arms; exit 3 (API/token unavailable locally) warns and arms.

    A local outage must not block an arm: the runner's precondition re-decides
    fail-closed with its own token, so arming on "unknown" can cost at most a
    cheap red precondition, never a full suite on a non-green head.
    """
    armed = 2222
    proc, calls = _arm_merge_gate(
        tmp_path,
        poll_runs=_merge_gate_runs((armed, _MERGE_GATE_AFTER)),
        fast_rc=fast_rc,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert any(c.startswith("pr edit") and "--add-label" in c for c in calls), calls
    assert ("could not confirm fast CI locally" in proc.stderr) is warns, proc.stderr


@pytest.mark.parametrize(
    ("scenario", "stub", "expected", "arms"),
    [
        (
            "no-new-run",
            {
                "prev_runs": _merge_gate_runs((1111, _MERGE_GATE_BEFORE)),
                # The only run for this head is the OLD one: created before the
                # arm time and equal to `prev`, so neither predicate matches.
                "poll_runs": _merge_gate_runs((1111, _MERGE_GATE_BEFORE)),
            },
            "no NEW full-suite",
            # This one DOES arm — the add runs — and then cannot confirm the
            # run; the error must then name what to check, not claim success.
            True,
        ),
        (
            "removal-fails",
            {"labels": "ready-to-merge", "remove_fail": "1"},
            "could not remove ready-to-merge",
            False,
        ),
        ("pr-missing", {"pr_missing": "1"}, "not found (gh pr view failed)", False),
        ("pr-closed", {"state": "CLOSED"}, "not OPEN", False),
    ],
)
def test_the_merge_gate_ritual_refuses_without_arming(
    tmp_path: Path, scenario: str, stub: dict[str, Any], expected: str, arms: bool
) -> None:
    """Every refusal is non-zero, actionable, and happens BEFORE the add.

    A ritual that prints success without arming anything is the failure mode
    this target exists to prevent (QA round 1, Q-3), and a failed `--remove-label`
    must abort: with the label still on, the add is a no-op. Mutation that must
    fail this: swallow the removal (`|| true`), drop the bounded poll's non-zero
    exit, or skip the PR state check.
    """
    proc, calls = _arm_merge_gate(tmp_path, **stub)
    assert (
        proc.returncode != 0
    ), f"{scenario}: the ritual reported success after arming nothing: {proc.stdout}"
    assert (
        expected in proc.stderr
    ), f"{scenario}: expected {expected!r} on stderr, got {proc.stderr!r}"
    if not arms:
        assert not [
            call for call in calls if "--add-label" in call
        ], f"{scenario}: a refusal before the add must leave the label alone: {calls}"
        assert (
            "re-armed the merge gate" not in proc.stdout
        ), f"{scenario}: a failed ritual must not print the success line: {proc.stdout}"
    if scenario.startswith("pr-"):
        assert calls == [
            call for call in calls if call.startswith("pr view")
        ], f"{scenario}: a PR that cannot be re-armed must not be mutated: {calls}"


@pytest.mark.parametrize("status", ["queued", "in_progress", "pending", "waiting", "requested"])
def test_merge_gate_refuses_an_existing_live_gate(tmp_path: Path, status: str) -> None:
    """Exercise the real target: a duplicate refusal precedes ALL label writes."""
    active = [
        {
            "databaseId": 4242,
            "url": "https://example.test/runs/4242",
            "headSha": _MERGE_GATE_SHA,
            "status": status,
        }
    ]
    proc, calls = _arm_merge_gate(
        tmp_path, labels="ready-to-merge synthetic", active_runs=json.dumps(active)
    )
    assert proc.returncode == 2
    assert json.loads((tmp_path / "labels.json").read_text()) == ["ready-to-merge", "synthetic"]
    assert "refusing to arm" in proc.stderr and "4242" in proc.stderr
    assert "I_KNOW_A_GATE_RUN_EXISTS=1" in proc.stderr
    assert not any(call.startswith(("pr edit", "label create")) for call in calls)


@pytest.mark.parametrize("existing_head", [_MERGE_GATE_SHA, "f" * 40])
def test_merge_gate_explicit_duplicate_override_and_other_head_control(
    tmp_path: Path, existing_head: str
) -> None:
    """The override is visible; a queued gate on another head is not a match."""
    same_head = existing_head == _MERGE_GATE_SHA
    active = [
        {
            "databaseId": 4242,
            "url": "https://example.test/runs/4242",
            "headSha": existing_head,
            "status": "queued",
        }
    ]
    proc, calls = _arm_merge_gate(
        tmp_path,
        active_runs=json.dumps(active),
        know_run_exists=same_head,
        poll_runs=_merge_gate_runs((5678, _MERGE_GATE_AFTER)),
    )
    assert proc.returncode == 0, proc.stderr
    assert "--add-label" in "\n".join(calls)
    assert ("WARNING: I_KNOW_A_GATE_RUN_EXISTS=1" in proc.stderr) is same_head
    if same_head:
        assert "lookup did not run (skipped)" in proc.stderr
        assert not any("--status" in call for call in calls)


@pytest.mark.parametrize(
    ("failure", "arms"),
    [
        ("HTTP 500: Internal Server Error", True),
        ("HTTP 503: Service Unavailable", True),
        ("request timed out", True),
        ("HTTP 429: rate limit exceeded", True),
        ("HTTP 403: API rate limit exceeded", True),
        ("error connecting to api.github.com", True),
        ("", True),
        ("HTTP 401: Bad credentials", False),
        ("HTTP 401: Bad credentials (after connection timeout)", False),
        ("HTTP 403: Resource not accessible by integration", False),
        ("unexpected unauthorised response", False),
    ],
)
def test_merge_gate_lookup_availability_is_advisory(
    tmp_path: Path, failure: str, arms: bool
) -> None:
    """Outages must not become a fleet-wide gate; configuration errors stay loud."""
    proc, calls = _arm_merge_gate(
        tmp_path,
        labels="ready-to-merge synthetic",
        active_fail=failure,
        poll_runs=_merge_gate_runs((5678, _MERGE_GATE_AFTER)),
    )
    assert proc.returncode == (0 if arms else 2), proc.stderr
    labels = json.loads((tmp_path / "labels.json").read_text())
    if arms:
        assert "WARNING: existing-gate lookup unavailable" in proc.stderr
        assert (failure or "no response") in proc.stderr
        assert "proceeding to arm" in proc.stderr
        assert "I_KNOW_A_GATE_RUN_EXISTS=1" in proc.stderr
        assert sum("--status" in call for call in calls) == 3
        assert "retry 1/2" in proc.stderr and "retry 2/2" in proc.stderr
        assert labels == ["synthetic", "ready-to-merge"]
        assert (tmp_path / "label-transitions.jsonl").read_text().splitlines() == [
            '["synthetic"]',
            '["synthetic", "ready-to-merge"]',
        ]
    else:
        assert sum("--status" in call for call in calls) == 1
        assert "retry" not in proc.stderr
        assert "no label changed" in proc.stderr
        assert labels == ["ready-to-merge", "synthetic"]
        assert not any(call.startswith(("pr edit", "label create")) for call in calls)
        assert not (tmp_path / "label-transitions.jsonl").exists()


def test_merge_gate_retry_recovers_before_matching_active_run(tmp_path: Path) -> None:
    """Retry is not permission to arm: a recovered queued match still wins."""
    proc, calls = _arm_merge_gate(
        tmp_path,
        labels="ready-to-merge synthetic",
        active_fail="HTTP 503 Service Unavailable",
        active_failures=1,
        active_runs=json.dumps(
            [
                {
                    "databaseId": 4242,
                    "url": "https://example.test/runs/4242",
                    "headSha": _MERGE_GATE_SHA,
                    "status": "queued",
                }
            ]
        ),
    )
    assert proc.returncode == 2, proc.stderr
    assert "retry 1/2" in proc.stderr and "retry 2/2" not in proc.stderr
    assert "queued gate run 4242" in proc.stderr
    assert "proceeding to arm" not in proc.stderr
    assert sum("--status" in call for call in calls) == 2
    assert json.loads((tmp_path / "labels.json").read_text()) == ["ready-to-merge", "synthetic"]
    assert not any(call.startswith(("pr edit", "label create")) for call in calls)


@pytest.mark.parametrize("response", ["not json", '{"message":"Unauthorized"}', "null", "[{}]"])
def test_merge_gate_malformed_lookup_refuses(tmp_path: Path, response: str) -> None:
    proc, calls = _arm_merge_gate(
        tmp_path, labels="ready-to-merge synthetic", active_response=response
    )
    assert proc.returncode == 2, proc.stderr
    assert "malformed existing-gate response" in proc.stderr
    assert "lane-owner manual recovery only:" in proc.stderr
    assert "I_KNOW_A_GATE_RUN_EXISTS=1" in proc.stderr
    assert json.loads((tmp_path / "labels.json").read_text()) == ["ready-to-merge", "synthetic"]
    assert not any(call.startswith(("pr edit", "label create")) for call in calls)


def test_merge_gate_completed_success_history_arms(tmp_path: Path) -> None:
    """A historical green is not an active duplicate or a reason to skip arming."""
    proc, calls = _arm_merge_gate(
        tmp_path,
        labels="ready-to-merge synthetic",
        active_runs=json.dumps(
            [
                {
                    "databaseId": 4242,
                    "url": "https://example.test/runs/4242",
                    "headSha": _MERGE_GATE_SHA,
                    "status": "completed",
                    "conclusion": "success",
                }
            ]
        ),
        prev_runs=_merge_gate_runs((4242, _MERGE_GATE_BEFORE)),
        poll_runs=_merge_gate_runs((5678, _MERGE_GATE_AFTER)),
    )
    assert proc.returncode == 0, proc.stderr
    assert "WARNING" not in proc.stderr
    assert sum("--status" in call for call in calls) == 5
    assert json.loads((tmp_path / "labels.json").read_text()) == ["synthetic", "ready-to-merge"]


def _gate_history(*runs: tuple[int, str, str, int], sha: str = _MERGE_GATE_SHA) -> str:
    """Newest-first `gh run list --json databaseId,headSha,status,conclusion,attempt,url`."""
    return json.dumps(
        [
            {
                "databaseId": run_id,
                "url": f"https://github.com/damianvtran/local-operator/actions/runs/{run_id}",
                "headSha": sha,
                "status": status,
                "conclusion": conclusion,
                "attempt": attempt,
                "createdAt": _MERGE_GATE_BEFORE,
            }
            for run_id, status, conclusion, attempt in runs
        ]
    )


@pytest.mark.parametrize("conclusion", ["failure", "cancelled", "timed_out"])
def test_merge_gate_reruns_only_failed_shards_of_a_red_gate_on_the_same_head(
    tmp_path: Path, conclusion: str
) -> None:
    """GH #4074 cut 2: a red gate on the CURRENT head reruns failed jobs, not the suite.

    The label dance starts a whole new run (every shard, both e2e OSes,
    coverage); `gh run rerun <id> --failed` re-runs only the failed and
    fail-fast-cancelled jobs plus their dependents on the same run, head and
    gate base. Mutation that must fail this: drop `--failed`, rerun a run of
    another head, or still touch the label after a successful rerun.
    """
    proc, calls = _arm_merge_gate(
        tmp_path,
        labels="ready-to-merge synthetic",
        prev_runs=_gate_history((4242, "completed", conclusion, 1)),
        extra_env={"STUB_PREV_ATTEMPT": "1"},
    )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    assert "run rerun 4242 --failed" in calls, calls
    assert "path: RERUN-FAILED" in proc.stdout and "attempt 1 -> 2" in proc.stdout, proc.stdout
    assert "gh run watch 4242 --exit-status" in proc.stdout
    assert "actions/runs/4242" in proc.stdout
    # Same run, so no label event: a label write here would ALSO start a fresh
    # full run and double the spend the rerun exists to save.
    assert not any(call.startswith(("pr edit", "label create")) for call in calls), calls
    assert json.loads((tmp_path / "labels.json").read_text()) == ["ready-to-merge", "synthetic"]


@pytest.mark.parametrize(
    "history,why",
    [
        ("[]", "no earlier gate run"),
        (_gate_history((4242, "completed", "failure", 1), sha="f" * 40), "no earlier gate run"),
        (_gate_history((4242, "completed", "success", 1)), "completed/success"),
        (_gate_history((4242, "completed", "startup_failure", 1)), "completed/startup_failure"),
        # Newest first: an OLDER red beside a newer green is not a red gate.
        (
            _gate_history((4343, "completed", "success", 1), (4242, "completed", "failure", 1)),
            "completed/success",
        ),
    ],
    ids=["no-run", "other-head", "green", "startup-failure", "older-red-newer-green"],
)
def test_merge_gate_takes_the_fresh_label_arm_when_there_is_no_red_run_to_rerun(
    tmp_path: Path, history: str, why: str
) -> None:
    """A new head, a green, or a never-started run has nothing to rerun: label arm."""
    proc, calls = _arm_merge_gate(
        tmp_path,
        labels="ready-to-merge",
        prev_runs=history,
        poll_runs=_merge_gate_runs((5678, _MERGE_GATE_AFTER)),
    )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    assert not any(call.startswith("run rerun") for call in calls), calls
    assert "path: FRESH" in proc.stdout and why in proc.stdout, proc.stdout
    assert "gh run watch 5678 --exit-status" in proc.stdout
    assert any("--remove-label" in c for c in calls) and any("--add-label" in c for c in calls)


def test_merge_gate_falls_back_to_a_fresh_arm_when_the_rerun_is_refused(tmp_path: Path) -> None:
    """GitHub refuses reruns (e.g. past its 30-day window): the label arm still gates."""
    proc, calls = _arm_merge_gate(
        tmp_path,
        labels="",
        prev_runs=_gate_history((4242, "completed", "failure", 3)),
        poll_runs=_merge_gate_runs((5678, _MERGE_GATE_AFTER)),
        extra_env={
            "STUB_RERUN_FAIL": (
                "HTTP 403: Unable to retry this workflow run "
                "because it was created over a month ago"
            )
        },
    )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    assert "run rerun 4242 --failed" in calls, calls
    assert "path: FRESH (fallback)" in proc.stderr and "over a month ago" in proc.stderr
    assert "gh run watch 5678 --exit-status" in proc.stdout
    assert json.loads((tmp_path / "labels.json").read_text()) == ["ready-to-merge"]


def test_merge_gate_fresh_override_skips_the_rerun(tmp_path: Path) -> None:
    """MERGE_GATE_FRESH=1: the owner wants today's main tip, not the run's old gate base."""
    proc, calls = _arm_merge_gate(
        tmp_path,
        labels="",
        prev_runs=_gate_history((4242, "completed", "failure", 1)),
        poll_runs=_merge_gate_runs((5678, _MERGE_GATE_AFTER)),
        extra_env={"MERGE_GATE_FRESH": "1"},
    )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    assert not any(call.startswith("run rerun") for call in calls), calls
    assert "path: FRESH: MERGE_GATE_FRESH=1" in proc.stdout
    assert json.loads((tmp_path / "labels.json").read_text()) == ["ready-to-merge"]


def test_merge_gate_rerun_that_never_starts_fails_without_a_label_arm(tmp_path: Path) -> None:
    """Accepted but the attempt never moves: say so, and do not ALSO start a full run."""
    proc, calls = _arm_merge_gate(
        tmp_path,
        labels="",
        prev_runs=_gate_history((4242, "completed", "failure", 2)),
        extra_env={"STUB_VIEW_ATTEMPT": "2"},
    )
    # make reports a failed recipe as 2.
    assert proc.returncode == 2, f"{proc.stdout}\n{proc.stderr}"
    assert "did not move past 2" in proc.stderr and "MERGE_GATE_FRESH=1" in proc.stderr
    assert sum(call.startswith("run view 4242") for call in calls) == 12
    assert not any(call.startswith("pr edit") for call in calls), calls


@pytest.mark.parametrize("blocker", ["fast-ci-red", "live-gate"])
def test_merge_gate_prechecks_still_gate_the_rerun_path(tmp_path: Path, blocker: str) -> None:
    """The fast-CI pre-check and the duplicate-arm advisory run BEFORE any rerun."""
    proc, calls = _arm_merge_gate(
        tmp_path,
        labels="",
        prev_runs=_gate_history((4242, "completed", "failure", 1)),
        fast_rc=1 if blocker == "fast-ci-red" else 0,
        active_runs=json.dumps(
            [
                {
                    "databaseId": 9999,
                    "url": "https://example.test/runs/9999",
                    "headSha": _MERGE_GATE_SHA,
                    "status": "in_progress",
                }
            ]
            if blocker == "live-gate"
            else []
        ),
    )
    # make reports a failed recipe as 2.
    assert proc.returncode == 2, f"{proc.stdout}\n{proc.stderr}"
    assert not any(call.startswith(("run rerun", "pr edit")) for call in calls), calls


@pytest.mark.parametrize("failure", ["request timed out", "lookup unusable"])
def test_merge_gate_override_skips_unreachable_advisory_lookup(
    tmp_path: Path, failure: str
) -> None:
    proc, calls = _arm_merge_gate(
        tmp_path,
        labels="ready-to-merge synthetic",
        active_fail=failure,
        know_run_exists=True,
        poll_runs=_merge_gate_runs((5678, _MERGE_GATE_AFTER)),
    )
    assert proc.returncode == 0, proc.stderr
    assert "WARNING: I_KNOW_A_GATE_RUN_EXISTS=1" in proc.stderr
    assert "existing-gate lookup did not run (skipped)" in proc.stderr
    assert not any("--status" in call for call in calls)
    assert json.loads((tmp_path / "labels.json").read_text()) == ["synthetic", "ready-to-merge"]


@pytest.mark.parametrize("scenario", ["recovers", "exhausted", "deadline", "auth", "unusable"])
def test_merge_gate_advisory_retry_budget(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], scenario: str
) -> None:
    """A synthetic clock proves the budget even when a request consumes its cap.

    This is a policy budget, not a latency benchmark. The deadline is shared by
    the Makefile across statuses; an already-spent budget must issue no request.
    """
    clock = [0.0]
    calls: list[float] = []
    sleeps: list[float] = []
    deadline = 1 if scenario == "deadline" else 17
    monkeypatch.setattr(merge_gate_advisory.time, "monotonic", lambda: clock[0])

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock[0] += seconds

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert command == ["gh", "run", "list"]
        calls.append(kwargs["timeout"])
        if scenario == "recovers" and len(calls) == 2:
            return subprocess.CompletedProcess(command, 0, "[]", "")
        if scenario in {"auth", "unusable"}:
            return subprocess.CompletedProcess(
                command, 1, "", "HTTP 401" if scenario == "auth" else "unknown failure"
            )
        clock[0] += kwargs["timeout"]
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(merge_gate_advisory.time, "sleep", sleep)
    monkeypatch.setattr(merge_gate_advisory.subprocess, "run", run)
    monkeypatch.setattr(sys, "argv", ["advisory", str(deadline), "gh", "run", "list"])
    assert merge_gate_advisory.BUDGET_SECONDS == 3 * 5 + 2 * 1 == 17
    assert "time.monotonic() + 17" in MAKEFILE.read_text()
    assert merge_gate_advisory.main() == (0 if scenario == "recovers" else 1)
    output = capsys.readouterr()
    if scenario == "recovers":
        assert calls == [5, 5] and sleeps == [1]
        assert output.out == "[]"
    elif scenario == "exhausted":
        assert calls == [5, 5, 5] and sleeps == [1, 1]
        assert clock[0] == 17
    elif scenario == "deadline":
        assert calls == [1] and clock[0] == 1
        assert "timed out" in output.out
        assert merge_gate_advisory.main() == 1
        assert calls == [1], "a spent shared budget must not start another status request"
    else:
        assert calls == [5] and sleeps == []
        assert "retry" not in output.err


def test_full_suite_run_name_identifies_the_owning_lane_and_trigger() -> None:
    """Ownership must be visible in gh run list, before any runner starts."""
    full = yaml.safe_load(FULL_SUITE_YML.read_text())
    name = full["run-name"]
    for token in (
        "owner=",
        "github.actor",
        "lane-",
        "github.event.pull_request.number",
        "github.ref_name",
        "arm/re-arm:",
        "github.event.label.name",
        "github.event_name",
        "github.event.pull_request.head.sha",
        "github.sha",
        "github.run_attempt",
    ):
        assert token in name, f"run-name lost its ownership/trigger field: {token}"


def test_full_suite_keeps_both_interpreters_and_bounded_concurrency() -> None:
    """PR merge gates & 6-hourly batches run Python 3.13; nightly/main/dispatch
    keep both 3.12 and 3.13 with fail-fast disabled; bounded concurrency stays intact."""
    from scripts.fast_gate_check import HOURLY_CRON

    full = yaml.safe_load(FULL_SUITE_YML.read_text())
    raw_py = full["jobs"]["test"]["strategy"]["matrix"]["python-version"]
    assert _eval_pr_conditional_matrix(raw_py, "pull_request") == ["3.13"]
    assert _eval_pr_conditional_matrix(raw_py, "schedule", schedule=HOURLY_CRON) == ["3.13"]
    for event, sched in (("push", None), ("schedule", "17 7 * * *"), ("workflow_dispatch", None)):
        assert _eval_pr_conditional_matrix(raw_py, event, schedule=sched) == ["3.12", "3.13"]
    assert full["jobs"]["coverage-report"]["strategy"]["matrix"]["python-version"] == [
        "3.12",
        "3.13",
    ]
    assert full["jobs"]["coverage-report"]["strategy"]["fail-fast"] is False
    for job in ("test", "tui-e2e"):
        raw_ff = full["jobs"][job]["strategy"]["fail-fast"]
        assert (
            _eval_pr_conditional_bool(raw_ff, "pull_request") is True
        ), f"{job} must fail-fast on pull_request to stop burning sibling shards, got {raw_ff!r}"
        for event in ("push", "schedule", "workflow_dispatch"):
            assert (
                _eval_pr_conditional_bool(raw_ff, event) is False
            ), f"{job} must keep fail-fast false on {event}, got {raw_ff!r}"
    # Negative controls for fail-fast parser.
    with pytest.raises(AssertionError):
        _eval_pr_conditional_bool("${{ github.event_name != 'pull_request' }}", "pull_request")
    group = full["concurrency"]["group"]
    assert full["concurrency"]["cancel-in-progress"] is False
    assert "'full-suite-main'" in group and "github.ref" in group, group
    assert "workflow_dispatch" in (full.get("on", full.get(True)) or {})
    assert full["permissions"] == {"contents": "read"}, "test jobs must keep a read-only token"
    assert "report" not in full["jobs"]
    text = FULL_SUITE_YML.read_text()
    for needle in ("gh issue", "ci-main-red", "issues: write"):
        assert needle not in text, needle


def test_full_suite_changes_job_matches_ci() -> None:
    """`full-suite.yml` and `ci.yml` share the `ci_scope.py` classifier outputs and trust model."""
    full = copy.deepcopy(yaml.safe_load(FULL_SUITE_YML.read_text())["jobs"]["changes"])
    ci_changes = copy.deepcopy(_pr_jobs()["changes"])
    # Both export the exact same 12 ci_scope flags.
    scope = _scope()
    for flag in scope.FLAGS:
        expected = f"${{{{ steps.classify.outputs.{flag} }}}}"
        assert full["outputs"][flag] == expected
        assert ci_changes["outputs"][flag] == expected
    # Full-suite adds gate_base + risk-tier planner (`merge_gate_plan.py`) + run_coverage.
    assert full["outputs"]["gate_base"] == "${{ steps.gate_base.outputs.gate_base }}"
    gate_steps = [s for s in full["steps"] if "scripts/gate_merge_base.py" in str(s.get("run"))]
    assert [s["run"] for s in gate_steps] == [
        "python3 scripts/gate_merge_base.py resolve",
        "python3 scripts/gate_merge_base.py apply",
    ]
    lane_steps = [s for s in full["steps"] if s.get("id") == "lane"]
    assert len(lane_steps) == 1 and "scripts/merge_gate_plan.py" in lane_steps[0]["run"]
    for key in (
        "tier",
        "lane",
        "lane_reason",
        "run_unit",
        "shards_json",
        "shard_count",
        "e2e_mode",
        "run_e2e",
        "e2e_shards_json",
        "run_serial_controls",
        "lane_planner_base",
        "lane_planner_blob",
        "run_coverage",
    ):
        assert key in full["outputs"], f"full-suite changes missing output {key}"
    # Both execute scripts/ci_scope.py from trusted HEAD^1 base.
    full_classify = next(s for s in full["steps"] if s.get("id") == "classify")
    ci_classify = next(s for s in ci_changes["steps"] if s.get("id") == "classify")
    assert 'git show "$base:scripts/ci_scope.py"' in full_classify["run"]
    assert 'git show "$base:scripts/ci_scope.py"' in ci_classify["run"]


#: Every full-suite job that checks out code. A new one must join this set,
#: and so inherit the fresh-merge step below, or the pin goes red.
GATE_MERGE_JOBS = {
    "changes": "steps.gate_base.outputs.gate_base",
    "test": "needs.changes.outputs.gate_base",
    "coverage-report": "needs.test.outputs.gate_base",
    "update-test-cache": "needs.test.outputs.gate_base",
    "tui-e2e": "needs.changes.outputs.gate_base",
}


def test_every_full_suite_checkout_is_rebuilt_on_the_run_main_tip() -> None:
    """A labeled-event gate must test the PR against TODAY's main, once per run.

    WHY: `actions/checkout` on `pull_request: labeled` checks out the cached
    `refs/pull/<n>/merge`, which GitHub recomputes only on a push to the PR.
    On 2026-11-10 three re-armed gates (#3723, #3720, #3732) tested merges
    22-38 commits behind main and one re-failed a test main had fixed. The
    fix resolves the tip ONCE in `changes` and every checking-out job merges
    the PR head into exactly that SHA right after its checkout. This pins:
    every checkout job runs `apply` immediately after the checkout (step 2,
    so the `test` checkout stays the bare first step gen_test_durations.py
    binds to), each reads the SAME run-wide base through job outputs (never
    its own `ls-remote`, which would let shards drift), and the head is the
    event's PR head SHA.
    """
    jobs = yaml.safe_load(FULL_SUITE_YML.read_text())["jobs"]

    # Checkouts gated strictly to `push` on `refs/heads/main` with `ref: github.sha`
    # (such as `precondition`'s post-gate release-bump planner checkout) never execute
    # on `pull_request` events and therefore have no PR merge ref to rebuild.
    def _is_main_push_only_checkout(step: dict[str, Any]) -> bool:
        cond = str(step.get("if") or "")
        if "||" in cond or "always()" in cond or "(" in cond or ")" in cond:
            return False
        clauses = {part.strip() for part in cond.split("&&") if part.strip()}
        if any(c.startswith("!") for c in clauses):
            return False
        return {"github.event_name == 'push'", "github.ref == 'refs/heads/main'"} <= clauses and (
            step.get("with") or {}
        ).get("ref") == "${{ github.sha }}"

    checkout_jobs = {
        job_id
        for job_id, job in jobs.items()
        if any(
            "actions/checkout" in str(step.get("uses")) and not _is_main_push_only_checkout(step)
            for step in job.get("steps", [])
        )
    }
    assert checkout_jobs == set(GATE_MERGE_JOBS), checkout_jobs
    for job_id, base_expr in GATE_MERGE_JOBS.items():
        steps = jobs[job_id]["steps"]
        assert steps[0]["uses"] == "actions/checkout@v7", job_id
        apply = [s for s in steps if s.get("run") == "python3 scripts/gate_merge_base.py apply"]
        assert len(apply) == 1, f"{job_id}: expected exactly one apply step"
        index = steps.index(apply[0])
        # `changes` resolves first (step 2) then applies (step 3); every other
        # job applies straight after its checkout.
        assert index == (2 if job_id == "changes" else 1), (job_id, index)
        assert apply[0]["env"] == {
            "GATE_BASE": "${{ " + base_expr + " }}",
            "GATE_HEAD": "${{ github.event.pull_request.head.sha }}",
        }, job_id
        assert "if" not in apply[0], f"{job_id}: the apply step must not be skippable"
    assert jobs["changes"]["steps"][1] == {
        "name": "Resolve the main tip this run tests against",
        "id": "gate_base",
        "run": "python3 scripts/gate_merge_base.py resolve",
    }
    assert jobs["test"]["outputs"] == {
        "gate_base": "${{ needs.changes.outputs.gate_base }}",
        # #4074: pass-through so `coverage-report` (needs: test only) can skip itself
        "lane": "${{ needs.precondition.outputs.lane || needs.changes.outputs.lane }}",
        "run_coverage": (
            "${{ needs.precondition.outputs.release_bump_batch == 'true' "
            "&& 'false' || needs.changes.outputs.run_coverage }}"
        ),
        "record_test_cache": (
            "${{ (needs.precondition.outputs.release_bump_batch != 'true' "
            "|| (needs.precondition.outputs.lane || needs.changes.outputs.lane) == 'full') "
            "&& needs.changes.outputs.record_test_cache == 'true' && 'true' || 'false' }}"
        ),
    }
    # The greppable per-job line the requester asked for, and the comment
    # that tells a log reader how to check it.
    from scripts import gate_merge_base

    assert gate_merge_base.LOG_PREFIX == "full-suite tested-base="
    assert "full-suite tested-base=<base> head=<head> tree=<tree>" in FULL_SUITE_YML.read_text()


def test_guards_job_reads_the_one_guard_list() -> None:
    """The guard list is spelled once (GUARD_TESTS), and every entry exists."""
    from scripts import affected_tests

    assert affected_tests.GUARD_TESTS, "an empty guard list runs nothing on PRs"
    # File discovery alone cannot catch a deleted namespace or locale directory;
    # keep the manifest's tree-wide coverage assertion on fast PR admission.
    assert "tests/unit/i18n/test_language_manifest.py" in affected_tests.GUARD_TESTS
    for node in affected_tests.GUARD_TESTS:
        rel, _, name = node.partition("::")
        assert (REPO / rel).is_file(), f"GUARD_TESTS names a missing file: {rel}"
        # A renamed test function would make pytest error "not found" in CI;
        # catch it here first, where the fix is obvious.
        assert not name or f"def {name}(" in (REPO / rel).read_text(), node
    job = _pr_jobs()["guards"]
    assert "needs.changes.outputs.unit != 'false'" in _if("guards")
    run = "\n".join(step.get("run", "") for step in job["steps"])
    assert "scripts/affected_tests.py --guards" in run
    assert "tests/unit/" not in run, "the guard list must not be re-spelled in ci.yml"


# The two required aggregates (`CI Gate`, `Merge gate (full suite)`) must FAIL
# CLOSED: a need passes only on exactly `success` or `skipped`. They used to
# reject only `failure`/`cancelled`, and during GitHub's 2026-11-11 Actions
# incident both reported SUCCESS on PR #3804 over jobs whose result was
# `abandoned` (never ran). A text pin cannot tell an allowlist from a denylist
# that happens to mention the same words, so the behavioural test below runs
# the REAL step script, extracted from the workflow, under bash with jq.
_GATE_PASSING_RESULTS = ("success", "skipped")


def _assert_gate_allowlists_results(run: str) -> None:
    assert (
        '.value.result != "success" and .value.result != "skipped"' in run
    ), "the aggregate must allowlist success/skipped, not denylist failures"
    assert "exit 1" in run
    assert '== "failure"' not in run and '== "cancelled"' not in run, (
        "a denylist of bad results passes any result it does not name "
        "(`abandoned`, empty, future values)"
    )


def _gate_step_runs() -> dict[str, str]:
    ci = yaml.safe_load(CI_YML.read_text())["jobs"]["ci-gate"]
    full = yaml.safe_load(FULL_SUITE_YML.read_text())["jobs"]["merge-gate"]
    # By NAME for merge-gate: the fail-soft red-range step now follows the
    # verdict step, so "last step" would test the wrong script.
    (verdict,) = [
        step["run"]
        for step in full["steps"]
        if step.get("name") == "Fail unless every needed job succeeded or was skipped"
    ]
    return {"ci-gate": ci["steps"][-1]["run"], "merge-gate": verdict}


@pytest.mark.skipif(
    shutil.which("jq") is None or shutil.which("bash") is None,
    reason="the real gate script needs bash and jq",
)
@pytest.mark.parametrize("gate", ["ci-gate", "merge-gate"])
@pytest.mark.parametrize(
    ("results", "passes"),
    [
        ({"a": "success", "b": "skipped"}, True),
        ({"a": "success"}, True),
        ({"a": "success", "b": "abandoned"}, False),
        ({"a": "success", "b": "failure"}, False),
        ({"a": "skipped", "b": "cancelled"}, False),
        ({"a": "success", "b": ""}, False),
        ({"a": "success", "b": None}, False),
        ({"a": "success", "b": "some-future-result"}, False),
    ],
)
def test_required_gate_script_fails_closed_on_non_success_results(
    gate: str, results: dict[str, str | None], passes: bool
) -> None:
    """Run the gate's own step script against a synthetic `toJSON(needs)`."""
    needs = {key: {"result": value, "outputs": {}} for key, value in results.items()}
    proc = subprocess.run(
        ["bash", "-c", _gate_step_runs()[gate]],
        env={"PATH": os.environ.get("PATH", ""), "NEEDS": json.dumps(needs)},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert (proc.returncode == 0) is passes, (proc.returncode, proc.stdout, proc.stderr)
    if not passes:
        bad = {k: v for k, v in results.items() if v not in _GATE_PASSING_RESULTS}
        for key, value in bad.items():
            # The error must name the job AND its result, so a reader of the
            # check sees `b=abandoned`, not just a red gate.
            assert f"{key}={'null' if value is None else value}" in proc.stdout


@pytest.mark.skipif(
    shutil.which("jq") is None or shutil.which("bash") is None,
    reason="the real gate script needs bash and jq",
)
@pytest.mark.parametrize(
    ("precondition", "test_result", "named"),
    [("failure", "skipped", True), ("success", "failure", False), ("success", "success", False)],
)
def test_merge_gate_names_an_unmet_precondition_as_not_a_test_failure(
    precondition: str, test_result: str, named: bool
) -> None:
    """GH #4194/#4215/#4145: a red cost gate must not read like a red suite.

    The verdict is unchanged (a failed precondition still fails the gate);
    only an unmet precondition gets the distinct PRECONDITION NOT MET line, and
    a real test failure never does.
    """
    needs = {
        "precondition": {"result": precondition, "outputs": {}},
        "changes": {"result": "success", "outputs": {}},
        "test": {"result": test_result, "outputs": {}},
    }
    proc = subprocess.run(
        ["bash", "-c", _gate_step_runs()["merge-gate"]],
        env={"PATH": os.environ.get("PATH", ""), "NEEDS": json.dumps(needs), "PR_NUMBER": "4215"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert (proc.returncode == 0) is (precondition == test_result == "success"), proc.stdout
    assert ("PRECONDITION NOT MET (not a test failure)" in proc.stdout) is named, proc.stdout
    if named:
        assert "make merge-gate PR=4215" in proc.stdout
        assert "precondition=failure" in proc.stdout


def test_ci_gate_aggregates_every_pr_job() -> None:
    """`CI Gate` is the single required check: it must see every job."""
    jobs = _pr_jobs()
    gate = jobs["ci-gate"]
    assert gate["name"] == "CI Gate"
    assert gate["if"] == "always()"
    assert set(gate["needs"]) == set(jobs) - {"ci-gate"}
    _assert_gate_allowlists_results(gate["steps"][-1]["run"])


def test_cost_gate_contract_rejects_unknown_dependencies_and_scope_true_compares() -> None:
    """Negative controls for the COST_GATES policy (GH #4074).

    The exemption is exact: only a declared gate's own `ok == 'true'` clause is
    stripped, so a scope flag compared to 'true' and an undeclared dependency
    are still caught by the guards that now know about cost gates.
    """
    scope = _scope()
    assert set(scope.COST_GATES) == {"precondition"}
    gate_clause = "needs.precondition.outputs.ok == 'true'"
    assert "== 'true'" not in _strip_cost_gate_clauses(scope, f"!cancelled() && {gate_clause}")
    # A scope flag compared to 'true' survives stripping and would be flagged.
    assert "== 'true'" in _strip_cost_gate_clauses(
        scope, f"!cancelled() && {gate_clause} && needs.changes.outputs.unit == 'true'"
    )
    # An undeclared gate-shaped output is not exempt.
    assert "== 'true'" in _strip_cost_gate_clauses(scope, "needs.other.outputs.ok == 'true'")
    # Every heavy job names every declared gate in needs, result and output.
    jobs = yaml.safe_load(FULL_SUITE_YML.read_text())["jobs"]
    for job_id in ("test", "tui-e2e"):
        for gate in scope.COST_GATES:
            assert gate in jobs[job_id]["needs"]
            assert f"needs.{gate}.result == 'success'" in jobs[job_id]["if"]


@pytest.mark.skipif(
    shutil.which("jq") is None or shutil.which("bash") is None,
    reason="the real gate script needs bash and jq",
)
@pytest.mark.parametrize("precondition", ["skipped", "failure", "cancelled", "", None, "future"])
def test_merge_gate_is_red_unless_the_precondition_succeeded(precondition: str | None) -> None:
    """A skipped/dead cost gate with every heavy job skipped must NOT read green."""
    needs = {
        "precondition": {"result": precondition, "outputs": {}},
        "changes": {"result": "success", "outputs": {}},
        "test": {"result": "skipped", "outputs": {}},
        "coverage-report": {"result": "skipped", "outputs": {}},
        "tui-e2e": {"result": "skipped", "outputs": {}},
    }
    proc = subprocess.run(
        ["bash", "-c", _gate_step_runs()["merge-gate"]],
        env={"PATH": os.environ.get("PATH", ""), "NEEDS": json.dumps(needs)},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 1, (proc.returncode, proc.stdout, proc.stderr)
    assert "precondition=" in proc.stdout
    needs["precondition"]["result"] = "success"
    ok = subprocess.run(
        ["bash", "-c", _gate_step_runs()["merge-gate"]],
        env={"PATH": os.environ.get("PATH", ""), "NEEDS": json.dumps(needs)},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert ok.returncode == 0, (ok.stdout, ok.stderr)


# --------------------------------------------------------------------------
# Core CI pipeline reduction guards: main coalescing, PR diff-scoped lint,
# and bounded helpdesk sweep timeout.
# --------------------------------------------------------------------------

HELPDESK_YML = REPO / ".github" / "workflows" / "helpdesk.yml"


def _eval_ci_concurrency(
    concurrency: Mapping[str, Any],
    *,
    ref: str,
    event_name: str,
    sha: str,
    commit_message: str = "feat(cli): ordinary merge (#4200)",
    workflow: str = "Pre-release CI Testing",
    schedule: str = "",
) -> tuple[str, bool]:
    """Evaluate ci.yml's concurrency `group` and `cancel-in-progress` expressions.

    Parses the actual `${{ ... }}` expressions from `ci.yml` into a small
    deterministic evaluator over GitHub Actions expression primitives (`==`,
    `!=`, `&&`, `||`, `startsWith`, `format`), so mutations to `ci.yml`
    (reintroducing unconditional `github.sha` on `main`, dropping the
    `chore(release)` / `workflow_dispatch` isolation arm, or leaving
    `cancel-in-progress: true` on `main`) fail behaviourally rather than via
    fragile string matching.
    """

    def strip_expr(raw: Any) -> str:
        if isinstance(raw, bool):
            return "true" if raw else "false"
        text = " ".join(str(raw).split()).strip()
        assert text.startswith("${{") and text.endswith("}}"), f"expected ${{ ... }}, got {raw!r}"
        return text[3:-2].strip()

    ctx = {
        "github.ref": ref,
        "github.event_name": event_name,
        "github.sha": sha,
        "github.event.head_commit.message": commit_message,
        "github.workflow": workflow,
        "github.event.schedule": schedule,
    }

    # Translate the Actions subset (`&&`, `||`, `==`, `!=`, string literals,
    # context refs, `startsWith`, `format`) into a safe Python AST and evaluate
    # with `&&` / `||` preserving Actions value-returning short-circuit semantics.
    token_re = re.compile(
        r"""\s*(?:
            (\|\||&&|==|!=|\(|\)|,)
            |('(?:''|[^'])*')
            |([A-Za-z_][A-Za-z0-9_.]*)
        )""",
        re.VERBOSE,
    )

    def tokenize(expr: str) -> list[tuple[str, str]]:
        pos = 0
        out: list[tuple[str, str]] = []
        while pos < len(expr):
            m = token_re.match(expr, pos)
            assert m is not None, f"unrecognised token at {expr[pos:]!r} in {expr!r}"
            op, lit, ident = m.groups()
            if op:
                out.append(("OP", op))
            elif lit:
                out.append(("STR", lit[1:-1].replace("''", "'")))
            elif ident:
                out.append(("ID", ident))
            pos = m.end()
        return out

    def eval_expr(expr: str) -> Any:
        tokens = tokenize(expr)
        idx = 0

        def peek() -> tuple[str, str] | None:
            return tokens[idx] if idx < len(tokens) else None

        def consume(
            expected_kind: str | None = None, expected_val: str | None = None
        ) -> tuple[str, str]:
            nonlocal idx
            tok = peek()
            assert tok is not None, f"unexpected EOF in {expr!r}"
            if expected_kind is not None:
                assert tok[0] == expected_kind, f"expected {expected_kind}, got {tok!r}"
            if expected_val is not None:
                assert tok[1] == expected_val, f"expected {expected_val!r}, got {tok!r}"
            idx += 1
            return tok

        def parse_or() -> Any:
            val = parse_and()
            while peek() == ("OP", "||"):
                consume("OP", "||")
                rhs = parse_and()
                val = val if val else rhs
            return val

        def parse_and() -> Any:
            val = parse_eq()
            while peek() == ("OP", "&&"):
                consume("OP", "&&")
                rhs = parse_eq()
                val = rhs if val else val
            return val

        def parse_eq() -> Any:
            val = parse_atom()
            while peek() in (("OP", "=="), ("OP", "!=")):
                _, op = consume("OP")
                rhs = parse_atom()
                val = (val == rhs) if op == "==" else (val != rhs)
            return val

        def parse_atom() -> Any:
            tok = peek()
            assert tok is not None, f"unexpected EOF in {expr!r}"
            if tok == ("OP", "("):
                consume("OP", "(")
                val = parse_or()
                consume("OP", ")")
                return val
            if tok[0] == "STR":
                return consume("STR")[1]
            kind, name = consume("ID")
            assert kind == "ID"
            if peek() == ("OP", "("):
                consume("OP", "(")
                args: list[Any] = []
                if peek() != ("OP", ")"):
                    args.append(parse_or())
                    while peek() == ("OP", ","):
                        consume("OP", ",")
                        args.append(parse_or())
                consume("OP", ")")
                if name == "startsWith":
                    assert len(args) == 2
                    return str(args[0]).startswith(str(args[1]))
                if name == "contains":
                    assert len(args) == 2
                    return str(args[1]).lower() in str(args[0]).lower()
                if name == "format":
                    assert len(args) >= 1
                    return str(args[0]).format(*args[1:])
                raise AssertionError(f"unsupported Actions function {name!r}")
            if name == "true":
                return True
            if name == "false":
                return False
            assert name in ctx, f"unknown context var {name!r}"
            return ctx[name]

        res = parse_or()
        assert idx == len(tokens), f"trailing tokens {tokens[idx:]!r}"
        return res

    group = str(eval_expr(strip_expr(concurrency["group"])))
    cancel = bool(eval_expr(strip_expr(concurrency["cancel-in-progress"])))
    return group, cancel


def _ci_concurrency_problems(concurrency: Mapping[str, Any]) -> list[str]:
    """Audit ci.yml concurrency: coalesce main, isolate release/dispatch, cancel PRs."""
    problems: list[str] = []
    g_a, c_a = _eval_ci_concurrency(
        concurrency, ref="refs/heads/main", event_name="push", sha="aaaa1111"
    )
    g_b, c_b = _eval_ci_concurrency(
        concurrency, ref="refs/heads/main", event_name="push", sha="bbbb2222"
    )
    if g_a != "ci-main" or g_b != "ci-main":
        problems.append(f"ordinary main pushes must coalesce into 'ci-main', got {g_a!r} / {g_b!r}")
    if c_a or c_b:
        problems.append("main runs must have cancel-in-progress=false")

    g_rel1, c_rel1 = _eval_ci_concurrency(
        concurrency,
        ref="refs/heads/main",
        event_name="push",
        sha="cccc3333",
        commit_message="chore(release): bump version to 0.99.0 (#4250)",
    )
    g_rel2, _ = _eval_ci_concurrency(
        concurrency,
        ref="refs/heads/main",
        event_name="push",
        sha="dddd4444",
        commit_message="Merge pull request #4251\n\nchore(release): bump version to 0.99.1",
    )
    if (
        g_rel1 == "ci-main"
        or g_rel2 == "ci-main"
        or "cccc3333" not in g_rel1
        or "dddd4444" not in g_rel2
        or g_rel1 == g_rel2
        or c_rel1
    ):
        problems.append(
            "chore(release) pushes on main must be isolated per SHA with cancel=false, "
            f"got {g_rel1!r}/{g_rel2!r} cancel={c_rel1}"
        )

    disp_ev = "workflow" + "_dispatch"
    g_disp1, c_disp1 = _eval_ci_concurrency(
        concurrency, ref="refs/heads/main", event_name=disp_ev, sha="eeee5555"
    )
    g_disp2, _ = _eval_ci_concurrency(
        concurrency, ref="refs/heads/main", event_name=disp_ev, sha="ffff6666"
    )
    if g_disp1 in ("ci-main", g_rel1) or "eeee5555" not in g_disp1 or g_disp1 == g_disp2 or c_disp1:
        problems.append(
            "manual dispatch on main must be isolated per SHA with cancel=false, "
            f"got {g_disp1!r}/{g_disp2!r} cancel={c_disp1}"
        )

    g_pr1, c_pr1 = _eval_ci_concurrency(
        concurrency, ref="refs/pull/42/merge", event_name="pull_request", sha="1111aaaa"
    )
    g_pr1_next, _ = _eval_ci_concurrency(
        concurrency, ref="refs/pull/42/merge", event_name="pull_request", sha="2222bbbb"
    )
    g_pr2, _ = _eval_ci_concurrency(
        concurrency, ref="refs/pull/43/merge", event_name="pull_request", sha="1111aaaa"
    )
    if g_pr1 != g_pr1_next or g_pr1 == g_pr2 or g_pr1 == "ci-main" or not c_pr1:
        problems.append(
            "PR pushes must group per PR ref and cancel in progress, "
            f"got {g_pr1!r}/{g_pr1_next!r}/{g_pr2!r} cancel={c_pr1}"
        )
    return problems


def test_ci_concurrency_coalesces_main_isolates_release_and_cancels_prs() -> None:
    """ci.yml coalesces intermediate main pushes into ci-main while protecting release/dispatch."""
    doc = yaml.safe_load(CI_YML.read_text())
    concurrency = doc["concurrency"]
    assert _ci_concurrency_problems(concurrency) == []

    # Mutation 1: old per-SHA main group fails coalescing.
    old_per_sha = {
        "group": "${{ format('{0}-{1}-{2}', github.workflow, github.ref, github.sha) }}",
        "cancel-in-progress": True,
    }
    assert any("coalesce" in p for p in _ci_concurrency_problems(old_per_sha))

    # Mutation 2: dropping chore(release) isolation fails release protection.
    no_release = {
        "group": (
            "${{ github.ref == 'refs/heads/main' && 'ci-main' "
            "|| format('{0}-{1}', github.workflow, github.ref) }}"
        ),
        "cancel-in-progress": "${{ github.ref != 'refs/heads/main' }}",
    }
    assert any("chore(release)" in p for p in _ci_concurrency_problems(no_release))

    # Mutation 3: cancel-in-progress=true on main fails.
    cancel_main = dict(concurrency, **{"cancel-in-progress": True})
    assert any("cancel-in-progress=false" in p for p in _ci_concurrency_problems(cancel_main))


def _extract_lint_targets_python(steps: list[dict[str, Any]]) -> str:
    target_step = next((s for s in steps if s.get("id") == "lint_targets"), None)
    assert target_step is not None, "lint job is missing `id: lint_targets` step"
    run = str(target_step.get("run") or "")
    match = re.search(r"python - <<'PY'\n(.*)\nPY\s*\Z", run, re.DOTALL)
    assert match is not None, f"could not extract python heredoc from lint_targets: {run!r}"
    return match.group(1)


def _run_lint_targets(
    script: str, repo: Path, scratch: Path, *, event: str
) -> tuple[dict[str, str], subprocess.CompletedProcess[str], dict[str, list[str]]]:
    scratch.mkdir(parents=True, exist_ok=True)
    gh_out = scratch / "github_output.txt"
    gh_out.write_text("", encoding="utf-8")
    runner_tmp = scratch / "runner_temp"
    runner_tmp.mkdir(parents=True, exist_ok=True)
    env = {
        "PATH": os.environ.get("PATH", ""),
        "GITHUB_EVENT_NAME": event,
        "GITHUB_OUTPUT": str(gh_out),
        "RUNNER_TEMP": str(runner_tmp),
        "GIT_CONFIG_SYSTEM": "/dev/null",
        "GIT_TERMINAL_PROMPT": "0",
    }
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(repo),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    outputs = _read_flags(gh_out)
    lists: dict[str, list[str]] = {}
    for tool in ("flake8", "black", "isort"):
        p = runner_tmp / f"lint_{tool}_files.txt"
        if p.exists():
            raw = p.read_bytes().decode("utf-8")
            lists[tool] = [item for item in raw.split("\0") if item]
    return outputs, proc, lists


def test_ci_lint_scopes_pull_requests_to_changed_python_files_and_falls_back_safely(
    tmp_path: Path,
) -> None:
    """PR lint checks changed .py files with per-tool exclusions and falls back to full safely."""
    steps = _steps("lint")
    checkout = steps[0]
    assert str(checkout.get("uses") or "").startswith("actions/checkout@")
    assert (checkout.get("with") or {}).get(
        "fetch-depth"
    ) == 2, "lint checkout must set fetch-depth: 2 so HEAD^1 resolves locally"
    step_script = _extract_lint_targets_python(steps)

    for tool_name, count_key in (
        ("flake8", "flake8_count"),
        ("black", "black_count"),
        ("isort", "isort_count"),
    ):
        tool_step = next(s for s in steps if s.get("name") == f"Run {tool_name}")
        cond = " ".join(str(tool_step.get("if") or "").split())
        assert "steps.lint_targets.outputs.mode == 'full'" in cond
        assert f"steps.lint_targets.outputs.{count_key} != '0'" in cond
        run_body = str(tool_step.get("run") or "")
        assert f"lint_{tool_name}_files.txt" in run_body
        assert f"{tool_name} " in run_body and "." in run_body

    repo = _make_repo(tmp_path)
    shutil.copy2(REPO / ".flake8", repo / ".flake8")
    shutil.copy2(REPO / "pyproject.toml", repo / "pyproject.toml")
    _commit_all(repo, "initial base")

    # 1. Unresolvable HEAD^1 (single-commit repo, no parent) fails open to mode=full + warning.
    out_init, proc_init, _ = _run_lint_targets(
        step_script, repo, tmp_path / "init", event="pull_request"
    )
    assert out_init == {"mode": "full"} and "::warning" in proc_init.stdout

    # 2. Normal PR Python edit + an excluded audit-evidence `.py` file:
    #    `mode=changed`; `local_operator/foo.py` included across all three tools;
    #    `i18n/audits/evidence/...` excluded from all three tools;
    #    vendored `evaluation_examples/...` excluded from black and isort.
    (repo / "local_operator").mkdir()
    (repo / "local_operator" / "foo.py").write_text("x = 1\n", encoding="utf-8")
    ev_dir = repo / "i18n" / "audits" / "evidence" / "es" / "probe"
    ev_dir.mkdir(parents=True)
    (ev_dir / "checks.py").write_text("import sys, os\n", encoding="utf-8")
    vend_dir = repo / "benchmarks" / "osworld_v2_adapter" / "src" / "evaluation_examples"
    vend_dir.mkdir(parents=True)
    (vend_dir / "vendored.py").write_text("import sys, os\n", encoding="utf-8")
    _commit_all(repo, "feat: change python files")

    out_pr, _, lists = _run_lint_targets(step_script, repo, tmp_path / "pr", event="pull_request")
    assert out_pr == {
        "mode": "changed",
        "flake8_count": "2",
        "black_count": "1",
        "isort_count": "1",
    }
    assert lists["flake8"] == [
        "benchmarks/osworld_v2_adapter/src/evaluation_examples/vendored.py",
        "local_operator/foo.py",
    ]
    assert lists["black"] == ["local_operator/foo.py"]
    assert lists["isort"] == ["local_operator/foo.py"]

    # End-to-end execution of the real `Run flake8` step in `changed` mode against
    # the generated NUL-delimited target file: clean files exit 0, a real lint
    # violation exits non-zero, and the excluded `checks.py` (with `import sys, os`)
    # was never passed to flake8.
    (vend_dir / "vendored.py").write_text("y = 2\n", encoding="utf-8")
    _commit_all(repo, "feat: clean vendored file")
    _, _, _ = _run_lint_targets(step_script, repo, tmp_path / "pr-clean", event="pull_request")
    flake8_run = str(next(s for s in steps if s.get("name") == "Run flake8")["run"]).replace(
        "flake8 ", f"{shlex.quote(sys.executable)} -m flake8 "
    )
    clean_exec = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", flake8_run],
        cwd=str(repo),
        env={
            "PATH": os.environ.get("PATH", ""),
            "LINT_MODE": "changed",
            "RUNNER_TEMP": str(tmp_path / "pr-clean" / "runner_temp"),
        },
        capture_output=True,
        text=True,
    )
    assert clean_exec.returncode == 0, (clean_exec.stdout, clean_exec.stderr)

    (repo / "local_operator" / "foo.py").write_text("import os, sys\n", encoding="utf-8")
    _commit_all(repo, "feat: introduce lint error")
    _, _, _ = _run_lint_targets(step_script, repo, tmp_path / "pr-dirty", event="pull_request")
    dirty_exec = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", flake8_run],
        cwd=str(repo),
        env={
            "PATH": os.environ.get("PATH", ""),
            "LINT_MODE": "changed",
            "RUNNER_TEMP": str(tmp_path / "pr-dirty" / "runner_temp"),
        },
        capture_output=True,
        text=True,
    )
    assert dirty_exec.returncode != 0 and "E401" in dirty_exec.stdout

    # 3. Non-PR events (`push`, `workflow_dispatch`) always run whole-tree `full`.
    for non_pr in ("push", "workflow_dispatch"):
        out_ev, _, _ = _run_lint_targets(step_script, repo, tmp_path / f"ev-{non_pr}", event=non_pr)
        assert out_ev == {"mode": "full"}, f"{non_pr} must run whole-tree lint"

    # 4. PR with zero unexcluded `.py` changes (e.g. non-Python asset) -> `mode=none`.
    (repo / "i18n" / "en.json").write_text("{}\n", encoding="utf-8")
    _commit_all(repo, "chore(i18n): non-py change")
    out_none, _, _ = _run_lint_targets(step_script, repo, tmp_path / "none", event="pull_request")
    assert out_none["mode"] == "none"

    # 5. Touching any unconditional lint config or ci.yml falls back to `mode=full`;
    #    mutating FULL_FALLBACK_PATHS to drop that path must break the fallback.
    for cfg_rel in (".flake8", ".github/workflows/ci.yml"):
        cfg_path = repo / cfg_rel
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        existing = cfg_path.read_text(encoding="utf-8") if cfg_path.exists() else ""
        cfg_path.write_text(existing + "\n# touch\n", encoding="utf-8")
        (repo / "local_operator" / "foo.py").write_text(f"x = {len(cfg_rel)}\n", encoding="utf-8")
        _commit_all(repo, f"chore: touch {cfg_rel}")

        out_cfg, _, _ = _run_lint_targets(
            step_script, repo, tmp_path / f"cfg-{Path(cfg_rel).name}", event="pull_request"
        )
        assert out_cfg == {"mode": "full"}, f"touching {cfg_rel} did not fall back to mode=full"

        mutated_script = step_script.replace(f'    "{cfg_rel}",\n', "")
        assert mutated_script != step_script, f"expected {cfg_rel!r} in FULL_FALLBACK_PATHS"
        out_mut, _, _ = _run_lint_targets(
            mutated_script, repo, tmp_path / f"mut-{Path(cfg_rel).name}", event="pull_request"
        )
        assert (
            out_mut["mode"] == "changed"
        ), f"mutation control failed: removing {cfg_rel} still yielded full"

    # 6. pyproject.toml edits stay scoped when only non-lint metadata (version,
    #    dependencies, comments) changes, but fall back to `mode=full` when any
    #    lint-relevant section changes or TOML parsing fails (with mutation controls).
    pyproject_path = repo / "pyproject.toml"
    base_pyproject = pyproject_path.read_text(encoding="utf-8")

    # 6a. Real non-lint TOML value edits (version, dependencies, non-lint tool section)
    #     alone -> mode=none; paired with a .py edit -> mode=changed.
    assert 'version = "' in base_pyproject
    bumped_pyproject = re.sub(
        r'(?m)^version = "[^"]+"', 'version = "9.9.9"', base_pyproject, count=1
    )
    assert bumped_pyproject != base_pyproject
    pyproject_path.write_text(bumped_pyproject, encoding="utf-8")
    _commit_all(repo, "chore: non-lint pyproject version value edit only")
    out_pyproj_none, _, _ = _run_lint_targets(
        step_script, repo, tmp_path / "pyproj-non-lint-none", event="pull_request"
    )
    assert out_pyproj_none["mode"] == "none"

    non_lint_dep = bumped_pyproject + "\n[tool.non_lint_probe]\nenabled = true\n"
    pyproject_path.write_text(non_lint_dep, encoding="utf-8")
    (repo / "local_operator" / "foo.py").write_text("x = 42\n", encoding="utf-8")
    _commit_all(repo, "feat: non-lint pyproject tool table + python file")
    out_pyproj_changed, _, lists_pyproj = _run_lint_targets(
        step_script, repo, tmp_path / "pyproj-non-lint-changed", event="pull_request"
    )
    assert out_pyproj_changed["mode"] == "changed"
    assert lists_pyproj["black"] == ["local_operator/foo.py"]
    assert lists_pyproj["isort"] == ["local_operator/foo.py"]

    # Restore clean base before section fallback matrix.
    pyproject_path.write_text(base_pyproject, encoding="utf-8")
    _commit_all(repo, "chore: restore clean base pyproject")

    # 6b. Lint-section edits in pyproject.toml fall back to mode=full (mutation controlled).
    lint_section_cases = (
        ("black", "line-length = 100", "line-length = 88"),
        ("isort", 'profile = "black"', 'profile = "attrs"'),
        ("requires-python", 'requires-python = ">=3.12"', 'requires-python = ">=3.13"'),
    )
    for idx, (key_name, old_snip, new_snip) in enumerate(lint_section_cases, start=1):
        current = pyproject_path.read_text(encoding="utf-8")
        assert old_snip in current, f"expected {old_snip!r} in fixture pyproject.toml"
        pyproject_path.write_text(current.replace(old_snip, new_snip, 1), encoding="utf-8")
        (repo / "local_operator" / "foo.py").write_text(f"x = {idx + 100}\n", encoding="utf-8")
        _commit_all(repo, f"chore: edit pyproject {key_name}")

        out_sec, _, _ = _run_lint_targets(
            step_script, repo, tmp_path / f"pyproj-sec-{key_name}", event="pull_request"
        )
        assert out_sec == {"mode": "full"}, f"editing {key_name} did not fall back to mode=full"

        mutated_sec = step_script.replace(f'    "{key_name}",\n', "")
        assert mutated_sec != step_script, f"expected {key_name!r} in pyproject lint keys"
        out_sec_mut, _, _ = _run_lint_targets(
            mutated_sec, repo, tmp_path / f"pyproj-sec-mut-{key_name}", event="pull_request"
        )
        assert (
            out_sec_mut["mode"] == "changed"
        ), f"mutation control failed: removing {key_name} still yielded full"

        # Restore valid base pyproject before next case so diffs stay single-section.
        pyproject_path.write_text(base_pyproject, encoding="utf-8")
        _commit_all(repo, f"chore: restore pyproject after {key_name}")

    # 6c. Adding an empty [tool.flake8] table triggers mode=full; deleting or corrupting
    #     pyproject.toml (or invalid UTF-8 at HEAD^1) fails open to mode=full with a warning.
    pyproject_path.write_text(base_pyproject + "\n[tool.flake8]\n", encoding="utf-8")
    (repo / "local_operator" / "foo.py").write_text("x = 201\n", encoding="utf-8")
    _commit_all(repo, "chore: add empty tool.flake8 table")
    out_empty_tbl, _, _ = _run_lint_targets(
        step_script, repo, tmp_path / "pyproj-empty-flake8", event="pull_request"
    )
    assert out_empty_tbl == {"mode": "full"}
    pyproject_path.write_text(base_pyproject, encoding="utf-8")
    _commit_all(repo, "chore: restore after tool.flake8")

    pyproject_path.write_text("[tool.black\nbroken = true\n", encoding="utf-8")
    (repo / "local_operator" / "foo.py").write_text("x = 999\n", encoding="utf-8")
    _commit_all(repo, "chore: malformed pyproject.toml")
    out_bad, proc_bad, _ = _run_lint_targets(
        step_script, repo, tmp_path / "pyproj-malformed", event="pull_request"
    )
    assert out_bad == {"mode": "full"} and "::warning" in proc_bad.stdout

    pyproject_path.write_bytes(b"\xff\xfeinvalid utf8\n")
    _commit_all(repo, "chore: invalid utf8 pyproject at parent")
    pyproject_path.write_text(base_pyproject, encoding="utf-8")
    (repo / "local_operator" / "foo.py").write_text("x = 1001\n", encoding="utf-8")
    _commit_all(repo, "chore: restore valid utf8 pyproject")
    out_utf8, proc_utf8, _ = _run_lint_targets(
        step_script, repo, tmp_path / "pyproj-bad-parent-utf8", event="pull_request"
    )
    assert out_utf8 == {"mode": "full"} and "::warning" in proc_utf8.stdout

    pyproject_path.unlink()
    (repo / "local_operator" / "foo.py").write_text("x = 1002\n", encoding="utf-8")
    _commit_all(repo, "chore: delete pyproject.toml")
    out_del, proc_del, _ = _run_lint_targets(
        step_script, repo, tmp_path / "pyproj-deleted", event="pull_request"
    )
    assert out_del == {"mode": "full"} and "::warning" in proc_del.stdout

    # 7. Full-tree isort uses parallel workers (-j -1) AND replays serial --diff
    #    for failing files (working around isort==5.13.2 dropping show_diff under -j).
    isort_step = next(s for s in steps if s.get("name") == "Run isort")
    isort_run = str(isort_step.get("run") or "")
    assert "isort --check --diff -j -1 ." in isort_run

    shim_bin = tmp_path / "isort_shim_bin"
    shim_bin.mkdir()
    shim_log = tmp_path / "isort_shim_calls.txt"
    shim_script = shim_bin / "isort"
    shim_script.write_text(
        f"#!{sys.executable}\n"
        "import os, pathlib, sys\n"
        "argv = sys.argv[1:]\n"
        f"with open({str(shim_log)!r}, 'a', encoding='utf-8') as fh:\n"
        "    fh.write(repr(argv) + '\\n')\n"
        "mode = os.environ['SHIM_MODE']\n"
        "if mode == 'clean':\n"
        "    sys.stderr.write('advisory warning\\n')\n"
        "    raise SystemExit(0)\n"
        "if mode == 'fatal':\n"
        "    sys.stderr.write('CRITICAL: broken config\\n')\n"
        "    raise SystemExit(2)\n"
        "if '-j' in argv:\n"
        "    # Replicate isort==5.13.2: -j prints ERROR on stderr and omits diff on stdout.\n"
        "    sys.stderr.write(\n"
        "        'ERROR: dir with space/bad.py Imports are incorrectly sorted '\n"
        "        'and/or formatted.\\n'\n"
        "    )\n"
        "    raise SystemExit(1)\n"
        "if '--diff' in argv and 'dir with space/bad.py' in argv:\n"
        "    sys.stdout.write(\n"
        "        '--- dir with space/bad.py\\n+++ dir with space/bad.py\\n'\n"
        "        '@@ -1,2 +1,2 @@\\n-import sys\\n+import os\\n'\n"
        "    )\n"
        "    raise SystemExit(1)\n"
        "raise SystemExit(99)\n",
        encoding="utf-8",
    )
    shim_script.chmod(0o755)
    shim_run = isort_run.replace("python - ", f"{shlex.quote(sys.executable)} - ")
    base_env = {
        "PATH": f"{shim_bin}:{os.environ.get('PATH', '')}",
        "LINT_MODE": "full",
    }

    for mode, expected_rc in (("clean", 0), ("dirty", 1), ("fatal", 2)):
        rt = tmp_path / f"isort-rt-{mode}"
        rt.mkdir()
        shim_log.write_text("", encoding="utf-8")
        proc = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", shim_run],
            cwd=str(repo),
            env={**base_env, "RUNNER_TEMP": str(rt), "SHIM_MODE": mode},
            capture_output=True,
            text=True,
        )
        assert proc.returncode == expected_rc, (mode, proc.returncode, proc.stdout, proc.stderr)
        calls = shim_log.read_text(encoding="utf-8").splitlines()
        if mode == "clean":
            assert len(calls) == 1 and "'-j'" in calls[0]
            assert "advisory warning" in proc.stderr
        elif mode == "dirty":
            assert len(calls) == 2 and "'-j'" in calls[0] and "'-j'" not in calls[1]
            assert "@@ -1,2 +1,2 @@" in proc.stdout
            assert "dir with space/bad.py" in proc.stderr
        else:
            assert len(calls) == 1 and "CRITICAL: broken config" in proc.stderr


def _helpdesk_reconcile_timeout_problems(doc: Mapping[str, Any]) -> list[str]:
    problems: list[str] = []
    reconcile = (doc.get("jobs") or {}).get("reconcile") or {}
    timeout = reconcile.get("timeout-minutes")
    if not isinstance(timeout, int) or timeout > 3 or timeout < 1:
        problems.append(
            f"helpdesk reconcile timeout-minutes={timeout!r}; "
            "expected 1..3 so hung sweeps cannot burn 15m"
        )
    return problems


def test_helpdesk_reconcile_sweep_timeout_is_bounded() -> None:
    """Hung helpdesk sweeps must time out within 3m rather than waiting for the 15m cron."""
    import copy

    doc = yaml.safe_load(HELPDESK_YML.read_text())
    assert _helpdesk_reconcile_timeout_problems(doc) == []

    widen = copy.deepcopy(doc)
    widen["jobs"]["reconcile"]["timeout-minutes"] = 10
    assert _helpdesk_reconcile_timeout_problems(widen) != []

    missing = copy.deepcopy(doc)
    missing["jobs"]["reconcile"].pop("timeout-minutes", None)
    assert _helpdesk_reconcile_timeout_problems(missing) != []


def _full_suite_uploads() -> list[tuple[str, dict[str, Any]]]:
    """(job id, step) for every upload-artifact step in full-suite.yml."""
    jobs = yaml.safe_load(FULL_SUITE_YML.read_text())["jobs"]
    return [
        (job_id, step)
        for job_id, job in jobs.items()
        for step in job.get("steps", [])
        if str(step.get("uses", "")).startswith("actions/upload-artifact@")
    ]


def test_full_suite_artifacts_survive_a_failed_only_rerun() -> None:
    """GH #4074 cut 2: `make merge-gate` reruns failed jobs on the SAME run.

    Artifacts are run-scoped and v4+ uploads are immutable: a re-run job that
    uploads a name its earlier attempt already uploaded gets a 409 and goes red
    on the upload, not on its tests, on every rerun. So an upload that can run
    in a FAILED or cancelled attempt (`always()`) must carry the attempt in its
    name; the coverage data, which coverage-report must find across attempts
    under one pattern, stays unsuffixed and overwrites instead. Mutation that
    must fail this: drop `-attempt-${{ github.run_attempt }}` from the e2e
    junit name, or drop `overwrite: true` / add an attempt to coverage-data.
    """
    for job_id, step in _full_suite_uploads():
        name = str(step["with"]["name"])
        if str(step.get("if", "")).startswith("always()") and job_id != "coverage-report":
            assert name.endswith("-attempt-${{ github.run_attempt }}"), (
                f"{job_id}: always() upload {name!r} would collide with its own "
                "earlier attempt on a failed-only rerun"
            )
    coverage = [
        s for j, s in _full_suite_uploads() if str(s["with"]["name"]).startswith("coverage-data-")
    ]
    assert len(coverage) == 1, coverage
    assert (
        coverage[0]["with"]["name"]
        == "coverage-data-${{ matrix.python-version }}-${{ matrix.shard }}"
    )
    assert coverage[0]["with"].get("overwrite") is True
    jobs = yaml.safe_load(FULL_SUITE_YML.read_text())["jobs"]
    downloads = [
        s["with"]["pattern"]
        for s in jobs["coverage-report"]["steps"]
        if str(s.get("uses", "")).startswith("actions/download-artifact@")
    ]
    # The carried shards' attempt-1 data must still match the combine's pattern.
    assert downloads == ["coverage-data-${{ matrix.python-version }}-*"], downloads
    report = [s for j, s in _full_suite_uploads() if j == "coverage-report"]
    assert all(s["with"].get("overwrite") is True for s in report), report


def test_pyproject_enables_sysmon_coverage_core() -> None:
    """PEP 669 sys.monitoring avoids CTracer's ~3x coverage overhead on Python 3.12+."""
    import tomllib

    data = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["tool"]["coverage"]["run"].get("core") == "sysmon"


def test_required_check_names_are_preserved_verbatim() -> None:
    """Branch protection pins literal check names `CI Gate` and `Merge gate (full suite)`."""
    ci = yaml.safe_load(CI_YML.read_text(encoding="utf-8"))
    full = yaml.safe_load(FULL_SUITE_YML.read_text(encoding="utf-8"))
    assert ci["jobs"]["ci-gate"]["name"] == "CI Gate"
    assert full["jobs"]["merge-gate"]["name"] == "Merge gate (full suite)"


def test_ci_and_full_suite_use_uv_with_cache() -> None:
    """Both core workflows use `astral-sh/setup-uv` + cache instead of uncached pip upgrades."""
    for path in (CI_YML, FULL_SUITE_YML):
        text = path.read_text(encoding="utf-8")
        assert "astral-sh/setup-uv@" in text, f"{path.name} missing astral-sh/setup-uv"
        assert (
            "python -m pip install --upgrade pip" not in text
        ), f"{path.name} still upgrades pip serially instead of using cached uv"


def test_ci_type_check_scopes_pull_requests_via_pyright_scope(tmp_path: Path) -> None:
    """PR type-check runs trusted base `pyright_scope.py`, parallelizes via `--threads 2`
    with bounded combined heap + aggregate process-tree RSS tracking, and fails open to `mode=full`.
    """
    steps = _steps("type-check")
    selector = next((s for s in steps if s.get("id") == "pyright_targets"), None)
    assert selector is not None, "type-check missing pyright_targets selector step"
    run_script = str(selector.get("run", ""))
    assert "scripts/pyright_scope.py" in run_script
    assert 'git show "$base:scripts/pyright_scope.py"' in run_script
    assert "$RUNNER_TEMP/pyright_scope.py" in run_script
    assert "mode=full" in run_script
    pyright_step = next((s for s in steps if s.get("name") == "Run pyright"), None)
    assert pyright_step is not None
    step_env = pyright_step.get("env") or {}
    threads = int(step_env.get("PYRIGHT_THREADS", "0"))
    assert threads == 2
    batch_size = int(step_env.get("PYRIGHT_BATCH_SIZE", "0"))
    assert 500 <= batch_size <= 1500, batch_size
    match = re.search(r"--max-old-space-size=(\d+)", str(step_env.get("NODE_OPTIONS", "")))
    assert match is not None
    per_worker_mb = int(match.group(1))
    # Pyright CLI `--threads N` spawns N separate Node processes; combined heap cap must
    # stay bounded on the 16 GB ubuntu-latest runner (<= 12288 MB).
    assert threads * per_worker_mb <= 12288, (threads, per_worker_mb)
    pyright_run = str(pyright_step.get("run", ""))
    assert '["pyright", "--threads", threads, *batch]' in pyright_run
    assert '["pyright", "--threads", threads]' in pyright_run
    assert "aggregate peak RSS" in pyright_run
    # Pyright rejects a bare `--` end-of-options separator; valid `--threads` flags are allowed.
    assert '"--"' not in pyright_run
    assert re.search(r"pyright\b[^\n]*\s--(?:\s|$)", pyright_run) is None

    # Live execution of the single unified `Run pyright` shell body with a stub `pyright`
    # verifying: (a) single-batch & multi-batch `changed` and `full` argv forwarding,
    # (b) non-zero exit propagation without short-circuiting later batches,
    # (c) empty target list fail-closed, (d) `[tool.pyright].exclude` parity in batched
    # `full` mode + fail-safe monolithic fallback, and (e) aggregate multi-child RSS
    # sampling + >warn-threshold warning emission.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    argv_log = tmp_path / "argv.jsonl"
    stub = bin_dir / "pyright"
    stub.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, subprocess, sys\n"
        'log = pathlib.Path(os.environ["ARGV_LOG"])\n'
        'calls = [json.loads(ln) for ln in log.read_text(encoding="utf-8").splitlines() if ln] '
        "if log.exists() else []\n"
        "call_idx = len(calls) + 1\n"
        'with log.open("a", encoding="utf-8") as fh:\n'
        '    fh.write(json.dumps(sys.argv[1:]) + "\\n")\n'
        'if os.environ.get("SPAWN_CHILDREN") == "1":\n'
        '    kid_code = "import time; b = bytearray(8 * 1024 * 1024); time.sleep(0.5)"\n'
        "    kids = [subprocess.Popen([sys.executable, '-c', kid_code]) for _ in range(2)]\n"
        "    for k in kids:\n"
        "        k.wait()\n"
        'fail_on = os.environ.get("FAIL_ON_CALL", "")\n'
        "if fail_on and str(call_idx) == fail_on:\n"
        "    sys.exit(1)\n"
        'sys.exit(int(os.environ.get("STUB_RC", "0")))\n',
        encoding="utf-8",
    )
    stub.chmod(0o755)
    rtemp = tmp_path / "rtemp"
    rtemp.mkdir()
    (rtemp / "pyright_files.txt").write_bytes(b"local_operator/a.py\0tests/unit/test_a.py\0")
    summary = rtemp / "summary.md"
    empty_cwd = tmp_path / "empty_cwd"
    empty_cwd.mkdir()
    base_env = {
        "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
        "RUNNER_TEMP": str(rtemp),
        "GITHUB_STEP_SUMMARY": str(summary),
        "PYRIGHT_THREADS": "2",
        "PYRIGHT_BATCH_SIZE": "1100",
        "PYRIGHT_AGG_WARN_MB": "12288",
        "ARGV_LOG": str(argv_log),
    }

    def _read_calls() -> list[list[str]]:
        return [
            json.loads(line) for line in argv_log.read_text(encoding="utf-8").splitlines() if line
        ]

    argv_log.unlink(missing_ok=True)
    proc_changed = subprocess.run(
        ["bash", "-c", pyright_run],
        cwd=empty_cwd,
        env={**base_env, "PYRIGHT_MODE": "changed"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_changed.returncode == 0, proc_changed.stderr
    assert _read_calls() == [["--threads", "2", "local_operator/a.py", "tests/unit/test_a.py"]]

    argv_log.unlink(missing_ok=True)
    proc_changed_fail = subprocess.run(
        ["bash", "-c", pyright_run],
        cwd=empty_cwd,
        env={**base_env, "PYRIGHT_MODE": "changed", "STUB_RC": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_changed_fail.returncode == 1

    # Multi-batch `changed` mode: 5 files with batch_size=2 -> 3 balanced batches [2, 2, 1];
    # failure on batch 2 still executes batch 3 and exits non-zero.
    multi_rtemp = tmp_path / "multi_rtemp"
    multi_rtemp.mkdir()
    five_files = [f"local_operator/m{i}.py" for i in range(5)]
    (multi_rtemp / "pyright_files.txt").write_bytes("\0".join(five_files).encode("utf-8") + b"\0")
    argv_log.unlink(missing_ok=True)
    proc_changed_batched = subprocess.run(
        ["bash", "-c", pyright_run],
        cwd=empty_cwd,
        env={
            **base_env,
            "RUNNER_TEMP": str(multi_rtemp),
            "PYRIGHT_MODE": "changed",
            "PYRIGHT_BATCH_SIZE": "2",
            "FAIL_ON_CALL": "2",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_changed_batched.returncode == 1
    changed_calls = _read_calls()
    assert [len(c) - 2 for c in changed_calls] == [2, 2, 1]
    assert [f for c in changed_calls for f in c[2:]] == five_files

    # Small/empty workspace `full` mode falls back to monolithic `["--threads", "2"]` and
    # samples aggregate multi-child RSS + emits warning past threshold.
    argv_log.unlink(missing_ok=True)
    proc_full_multi = subprocess.run(
        ["bash", "-c", pyright_run],
        cwd=empty_cwd,
        env={
            **base_env,
            "PYRIGHT_MODE": "full",
            "SPAWN_CHILDREN": "1",
            "PYRIGHT_AGG_WARN_MB": "1",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_full_multi.returncode == 0, proc_full_multi.stderr
    assert _read_calls() == [["--threads", "2"]]
    rss_match = re.search(
        r"aggregate peak RSS (\d+) MB \(max single proc (\d+) MB, max procs (\d+),",
        proc_full_multi.stdout,
    )
    assert rss_match is not None, proc_full_multi.stdout
    agg_mb, single_mb, max_procs = (int(rss_match.group(i)) for i in (1, 2, 3))
    assert max_procs >= 3, proc_full_multi.stdout
    assert agg_mb > single_mb, proc_full_multi.stdout
    assert "::warning::" in proc_full_multi.stdout
    assert "lower PYRIGHT_THREADS or per-worker --max-old-space-size" in proc_full_multi.stdout

    # Batched `full` mode over a mini-repo with `[tool.pyright].exclude`: checks all 5
    # non-excluded files across 3 balanced batches [2, 2, 1] and skips excluded subtrees.
    mini_repo = tmp_path / "mini_repo"
    mini_repo.mkdir()
    (mini_repo / "pyproject.toml").write_text(
        "[tool.pyright]\n"
        'exclude = ["**/.*", "docs", "benchmarks/osworld_v2_adapter/**/evaluation_examples"]\n',
        encoding="utf-8",
    )
    expected_full = [
        "local_operator/a.py",
        "local_operator/b.py",
        "local_operator/c.py",
        "tests/t1.py",
        "tests/t2.py",
    ]
    for rel in expected_full + [
        "docs/skip.py",
        ".hidden/skip.py",
        "benchmarks/osworld_v2_adapter/src/evaluation_examples/skip.py",
    ]:
        fp = mini_repo / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text("X = 1\n", encoding="utf-8")
    argv_log.unlink(missing_ok=True)
    proc_full_batched = subprocess.run(
        ["bash", "-c", pyright_run],
        cwd=mini_repo,
        env={
            **base_env,
            "PYRIGHT_MODE": "full",
            "PYRIGHT_BATCH_SIZE": "2",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_full_batched.returncode == 0, proc_full_batched.stderr
    full_calls = _read_calls()
    assert [len(c) - 2 for c in full_calls] == [2, 2, 1]
    assert [f for c in full_calls for f in c[2:]] == expected_full

    argv_log.unlink(missing_ok=True)
    proc_full_fail = subprocess.run(
        ["bash", "-c", pyright_run],
        cwd=empty_cwd,
        env={**base_env, "PYRIGHT_MODE": "full", "STUB_RC": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_full_fail.returncode == 1

    empty_rtemp = tmp_path / "empty_rtemp"
    empty_rtemp.mkdir()
    (empty_rtemp / "pyright_files.txt").write_bytes(b"")
    proc_empty = subprocess.run(
        ["bash", "-c", pyright_run],
        cwd=empty_cwd,
        env={**base_env, "RUNNER_TEMP": str(empty_rtemp), "PYRIGHT_MODE": "changed"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_empty.returncode != 0


def test_release_gate_and_ci_unsuffixed_artifact_uploads_enable_overwrite() -> None:
    """Unsuffixed `upload-artifact@v7` steps must set `overwrite: true` for reruns."""
    release_gate_yml = REPO / ".github" / "workflows" / "release-gate.yml"
    rg_jobs = yaml.safe_load(release_gate_yml.read_text(encoding="utf-8"))["jobs"]
    rg_uploads = [
        (job_id, step)
        for job_id, job in rg_jobs.items()
        for step in job.get("steps", [])
        if str(step.get("uses", "")).startswith("actions/upload-artifact@")
    ]
    assert rg_uploads, "release-gate.yml should upload its shared release wheel"
    for job_id, step in rg_uploads:
        assert step.get("with", {}).get("overwrite") is True, (
            f"release-gate.yml:{job_id} upload {step['with'].get('name')!r} "
            "must set overwrite: true so Re-run all jobs does not hit HTTP 409"
        )

    ci_jobs = yaml.safe_load(CI_YML.read_text(encoding="utf-8"))["jobs"]
    for job_id, job in ci_jobs.items():
        for step in job.get("steps", []):
            if str(step.get("uses", "")).startswith("actions/upload-artifact@"):
                name = str(step.get("with", {}).get("name", ""))
                if "${{ github.run_attempt }}" not in name:
                    assert (
                        step.get("with", {}).get("overwrite") is True
                    ), f"ci.yml:{job_id} unsuffixed upload {name!r} must set overwrite: true"


def test_ci_concurrency_matches_merge_commit_releases() -> None:
    """ci.yml concurrency uses `contains(..., 'chore(release)')` like release-gate.yml."""
    ci_doc = yaml.safe_load(CI_YML.read_text(encoding="utf-8"))
    group = str(ci_doc["concurrency"]["group"])
    assert "contains(github.event.head_commit.message, 'chore(release)')" in group
    assert "startsWith(github.event.head_commit.message, 'chore(release)')" not in group


def test_full_suite_run_full_suite_label_forces_all_flags_and_merge_gate_enforces_tier3b(
    tmp_path: Path,
) -> None:
    """MAJOR-2: `run-full-suite` on a Tier 0 diff must emit unit=true/tui=true and run tests."""
    full_doc = yaml.safe_load(FULL_SUITE_YML.read_text(encoding="utf-8"))
    changes_steps = full_doc["jobs"]["changes"]["steps"]
    classify_step = next(s for s in changes_steps if s.get("id") == "classify")
    classify_run = str(classify_step.get("run", ""))
    assert "run-full-suite" in classify_run
    assert "--all" in classify_run

    # Execute the real `classify` shell step on a throwaway git repo with a docs-only diff
    # carrying `run-full-suite` to prove `unit=true` and `tui=true` are emitted.
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "scripts").mkdir()
    (repo / "scripts" / "ci_scope.py").write_text(
        (REPO / "scripts" / "ci_scope.py").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (repo / "docs").mkdir()
    (repo / "docs" / "guide.md").write_text("v1\n", encoding="utf-8")
    git_env = {
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "t@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "t@example.com",
        "GIT_CONFIG_SYSTEM": "/dev/null",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_TERMINAL_PROMPT": "0",
        "PATH": os.environ["PATH"],
    }
    subprocess.run(["git", "init", "-q"], cwd=repo, env=git_env, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, env=git_env, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=repo, env=git_env, check=True)
    (repo / "docs" / "guide.md").write_text("v2\n", encoding="utf-8")
    subprocess.run(["git", "add", "docs/guide.md"], cwd=repo, env=git_env, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "docs edit"], cwd=repo, env=git_env, check=True)

    gh_out = tmp_path / "gh_output.txt"
    gh_sum = tmp_path / "gh_summary.md"
    runner_tmp = tmp_path / "runner_tmp"
    runner_tmp.mkdir()
    # Provide a PATH containing the current Python interpreter as both `python` and `python3`.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "python").symlink_to(sys.executable)
    (bin_dir / "python3").symlink_to(sys.executable)
    step_env = {
        **git_env,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "GITHUB_EVENT_NAME": "pull_request",
        "GITHUB_WORKSPACE": str(repo),
        "GITHUB_OUTPUT": str(gh_out),
        "GITHUB_STEP_SUMMARY": str(gh_sum),
        "RUNNER_TEMP": str(runner_tmp),
        "PR_LABELS_JSON": '["ready-to-merge", "run-full-suite"]',
        "LANE_TIER": "3b",
    }
    proc = subprocess.run(
        ["bash", "-c", classify_run],
        cwd=repo,
        env=step_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    emitted = dict(line.split("=", 1) for line in gh_out.read_text().splitlines() if "=" in line)
    assert emitted["unit"] == "true", emitted
    assert emitted["tui"] == "true", emitted

    # Execute the real `merge-gate` verification step to prove `tier=3b` refuses skipped jobs.
    merge_gate_step = next(
        s
        for s in full_doc["jobs"]["merge-gate"]["steps"]
        if s.get("name") == "Report the merge-gate tier and verify verdict"
    )
    mg_run = str(merge_gate_step["run"])
    base_mg_env = {
        "PATH": os.environ["PATH"],
        "GITHUB_STEP_SUMMARY": str(tmp_path / "mg_summary.md"),
        "TIER": "3b",
        "LANE": "full",
        "UNIT": "true",
        "RUN_UNIT": "true",
        "RUN_E2E": "true",
        "SHARDS_JSON": "[0, 1, 2, 3, 4, 5]",
        "E2E_MODE": "full",
        "REASON": "Tier 3B: PR carries run-full-suite label",
        "PLANNER_BASE": "abc",
        "PLANNER_BLOB": "def",
        "PRECONDITION_RESULT": "success",
        "RELEASE_BUMP_SKIP": "false",
        "COVERAGE_RESULT": "skipped",
    }
    bad_test = subprocess.run(
        ["bash", "-c", mg_run],
        env={**base_mg_env, "TEST_RESULT": "skipped", "E2E_RESULT": "success"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_test.returncode != 0, "tier=3b must fail when test=skipped"
    bad_e2e = subprocess.run(
        ["bash", "-c", mg_run],
        env={**base_mg_env, "TEST_RESULT": "success", "E2E_RESULT": "skipped"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_e2e.returncode != 0, "tier=3b must fail when tui-e2e=skipped"
    good = subprocess.run(
        ["bash", "-c", mg_run],
        env={**base_mg_env, "TEST_RESULT": "success", "E2E_RESULT": "success"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert good.returncode == 0, (good.stdout, good.stderr)


def test_local_check_changed_runs_folded_i18n_and_budget_checks() -> None:
    """MINOR-1: folding i18n and context-budget into `lint` preserves local gate commands."""
    scope = _scope()
    lint_evidence = _tool_key(_job_evidence("lint"))
    for flag, cmds in scope.LINT_FLAG_COMMANDS.items():
        assert flag in scope.JOB_FLAGS["lint"]
        for cmd in cmds:
            tool = _tool_key(scope._invoked_tool(cmd))
            assert tool in lint_evidence, (flag, cmd, tool)

    i18n_flags = scope.classify(["i18n/audit-history.json"])
    assert i18n_flags["i18n"] is True
    i18n_scoped = scope.scope_plan(["lint"], ["i18n/audit-history.json"], REPO).commands()
    i18n_cmds = scope._commands_for_run(["lint"], i18n_flags, i18n_scoped)
    for cmd in scope.LINT_FLAG_COMMANDS["i18n"]:
        assert cmd in i18n_cmds["lint"]

    budget_flags = scope.classify(["scripts/bench_context_budget.py"])
    assert budget_flags["budget"] is True
    budget_cmds = scope._commands_for_run(
        ["lint"],
        budget_flags,
        {"lint": (".venv/bin/python -m flake8 scripts/bench_context_budget.py",)},
    )
    for cmd in scope.LINT_FLAG_COMMANDS["budget"]:
        assert cmd in budget_cmds["lint"]

    tests_only_flags = scope.classify(["tests/unit/test_ci_hygiene.py"])
    assert tests_only_flags["i18n"] is False and tests_only_flags["budget"] is False
    tests_only_cmds = scope._commands_for_run(
        ["lint"],
        tests_only_flags,
        {"lint": (".venv/bin/python -m flake8 tests/unit/test_ci_hygiene.py",)},
    )
    assert tests_only_cmds["lint"] == (".venv/bin/python -m flake8 tests/unit/test_ci_hygiene.py",)


def test_ci_release_bump_skip_snippet_executes_cleanly_on_real_git_repo(tmp_path: Path) -> None:
    """Regression guard: `ci.yml` push-main release-bump skip detects 1-line bumps."""
    changes_steps = yaml.safe_load(CI_YML.read_text(encoding="utf-8"))["jobs"]["changes"]["steps"]
    classify_run = next(s["run"] for s in changes_steps if s.get("id") == "classify")
    pattern = (
        r'is_bump="\$\(python - "\$RUNNER_TEMP/ci_scope\.py" '
        r'"\$base" "\$GITHUB_WORKSPACE" <<\'PY\'\n(.*?)\nPY'
    )
    m = re.search(pattern, classify_run, re.DOTALL)
    assert m is not None, "release-bump skip snippet missing from ci.yml classify step"
    snippet = m.group(1)

    git_env = {
        **os.environ,
        "GIT_CONFIG_SYSTEM": "/dev/null",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_AUTHOR_NAME": "test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }

    def run_git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=tmp_path, env=git_env, text=True).strip()

    run_git("init", "-b", "main")
    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "0.1.0"\n', encoding="utf-8")
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    run_git("add", ".")
    run_git("commit", "-m", "init")
    base = run_git("rev-parse", "HEAD")

    # 1-line version bump -> snippet MUST print "true".
    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "0.1.1"\n', encoding="utf-8")
    run_git("commit", "-am", "chore(release): bump version to 0.1.1")
    out = subprocess.check_output(
        [sys.executable, "-c", snippet, str(REPO / "scripts" / "ci_scope.py"), base, str(tmp_path)],
        cwd=tmp_path,
        env=git_env,
        text=True,
    ).strip()
    assert out == "true", f"expected release-bump snippet to print 'true', got {out!r}"

    # Touching an extra file -> snippet MUST print "false".
    (tmp_path / "app.py").write_text("x = 2\n", encoding="utf-8")
    run_git("commit", "-am", "feat: extra file")
    out2 = subprocess.check_output(
        [sys.executable, "-c", snippet, str(REPO / "scripts" / "ci_scope.py"), base, str(tmp_path)],
        cwd=tmp_path,
        env=git_env,
        text=True,
    ).strip()
    assert out2 == "false", f"expected non-bump snippet to print 'false', got {out2!r}"


def test_mobile_web_cache_key_covers_all_build_inputs_across_workflows() -> None:
    """Every workflow caching `mobile/web/dist` must hash all mobile web inputs (incl. scripts)."""
    for wf_path in (
        CI_YML,
        REPO / ".github" / "workflows" / "release-gate.yml",
        REPO / ".github" / "workflows" / "publish.yml",
    ):
        data = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
        cache_steps = [
            step
            for job in data["jobs"].values()
            for step in job.get("steps", [])
            if step.get("id") == "mobile_web_cache"
        ]
        assert len(cache_steps) == 1, f"{wf_path.name} missing mobile_web_cache step"
        key = str(cache_steps[0]["with"]["key"])
        assert "local_operator/mobile/web/**" in key, (wf_path.name, key)
        assert "!local_operator/mobile/web/dist/**" in key, (wf_path.name, key)
        assert "!local_operator/mobile/web/node_modules/**" in key, (wf_path.name, key)
