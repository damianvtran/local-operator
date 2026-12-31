"""Guards for ci_scope predicates, workflow scope gates, bounded wrappers, and xplat inputs."""

from __future__ import annotations

import itertools
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from scripts import ci_scope, run_bounded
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


def test_every_ci_job_is_either_flag_gated_or_explicitly_ungated() -> None:
    """A1. A job in neither map pays full price on every diff, unnoticed.

    `JOB_FLAGS` is the set of jobs the classifier gates; `UNGATED_JOBS` is the
    set that must not be gated. Every job in ci.yml has to be in exactly one of
    them — both directions, so a stale name in the module cannot sit there
    pretending to gate a job that no longer exists — and a gated job that
    references a flag the `changes` job does not export is gated on an output
    that is always empty (''), which reads as "always run".

    Mutations that must fail this: delete one job's `if:`; or add a job to
    ci.yml and to neither map.
    """
    scope = _scope()
    jobs = set(_ci_jobs())

    assert set(scope.JOB_FLAGS) <= jobs, (
        "JOB_FLAGS names jobs that are not in ci.yml: " f"{sorted(set(scope.JOB_FLAGS) - jobs)}"
    )
    assert set(scope.UNGATED_JOBS) <= jobs, (
        "UNGATED_JOBS names jobs that are not in ci.yml: "
        f"{sorted(set(scope.UNGATED_JOBS) - jobs)}"
    )
    assert set(scope.COST_GATES) <= jobs, "COST_GATES names jobs that do not exist"
    assert not set(scope.COST_GATES) & (set(scope.JOB_FLAGS) | set(scope.UNGATED_JOBS))
    unclassified = jobs - set(scope.JOB_FLAGS) - set(scope.UNGATED_JOBS) - set(scope.COST_GATES)
    assert not unclassified, (
        f"{sorted(unclassified)} are in ci.yml but in neither JOB_FLAGS nor "
        "UNGATED_JOBS: they run on every diff with nothing saying why"
    )

    for job, flags in scope.JOB_FLAGS.items():
        assert flags, f"{job} is in JOB_FLAGS with no flag — nothing gates it"
        unknown = sorted(set(flags) - set(scope.FLAGS))
        assert not unknown, (
            f"{job} is gated on {unknown}, which the `changes` job does not "
            "export: an absent output is '' and the gate would never skip"
        )
        assert "changes" in _needs(job), (
            f"{job} reads a scope flag but does not `need: changes`, so the flag "
            "is undefined and the gate is not a decision"
        )
        for flag in flags:
            assert f"needs.changes.outputs.{flag}" in _if(job), (
                f"{job}'s `if:` does not read `needs.changes.outputs.{flag}` " f"(if: {_if(job)!r})"
            )

    for job, reason in scope.UNGATED_JOBS.items():
        assert reason.strip(), f"{job} is declared ungated with no reason"


def test_a_gated_job_escapes_the_implicit_success_without_hiding_a_failure() -> None:
    """A2. `needs:` skips a job when a needed job was SKIPPED.

    GitHub applies an implicit `success()` to any `if:` that contains no
    status-check function, so a job that reads a scope flag but omits
    `!cancelled()` is skipped whenever ANY dependency was skipped. That is the
    collateral skip: `lint` deliberately skipping an inert diff would silently
    skip `tui-e2e` — the #426 shape in a new costume. The `.result` clauses are
    the other half: escaping `success()` must not also escape a FAILED cheaper
    gate, or the escape is a hole.

    Mutations that must fail this: remove `!cancelled()` from a gated job's
    `if:`; then remove `needs.lint.result == 'success'` from tui-e2e's.
    """
    checked = 0
    for job in _ci_jobs():
        expression = _if(job)
        if "needs.changes.outputs" not in expression:
            continue
        checked += 1
        assert "!cancelled()" in expression, (
            f"{job} reads a scope flag but has no status-check function, so an "
            "implicit `success()` is applied and a SKIPPED dependency skips it "
            f"(if: {expression!r})"
        )
        for dependency in sorted(_needs(job) - {"changes"}):
            assert f"needs.{dependency}.result" in expression, (
                f"{job} needs `{dependency}` without a `.result` clause, so a "
                f"failed {dependency} no longer blocks it (if: {expression!r})"
            )
    assert checked >= 2, "no job reads a scope flag; the gating wiring is gone from ci.yml"


def test_scope_gates_fail_open_and_never_compare_against_true() -> None:
    """A3. `== 'true'` is a fail-CLOSED trap in the dangerous direction.

    An unset, misnamed or never-written output renders as EMPTY, and
    `'' == 'true'` is false — so a classifier that crashed would produce a fully
    green PR that ran nothing. Every gate therefore reads `!= 'false'`, and the
    writer is the second, independent layer: it RAISES rather than emitting ''
    for a value it cannot render.

    Mutations that must fail this: flip one gate to `== 'true'`; or make
    `_flag_value` return '' instead of raising.
    """
    scope = _scope()
    for job in _ci_jobs():
        # The ONE sanctioned `== 'true'`: a declared cost gate's own `ok` output,
        # which is fail-CLOSED on purpose. Anything else (a scope flag, an
        # undeclared output) is still rejected.
        expression = _strip_cost_gate_clauses(scope, _if(job))
        assert "== 'true'" not in expression and '== "true"' not in expression, (
            f"{job} compares a scope output against 'true' (if: {expression!r}); "
            "an output that was never written is EMPTY, so this skips the job "
            "whenever the classifier fails"
        )
    for job, flags in scope.JOB_FLAGS.items():
        for flag in flags:
            assert f"needs.changes.outputs.{flag} != 'false'" in _if(
                job
            ), f"{job} does not gate `{flag}` on != 'false'"

    with pytest.raises(scope.ScopeError):
        scope._flag_value("lint", {"lint": ""})
    with pytest.raises(scope.ScopeError):
        scope._flag_value("lint", {})
    assert scope._flag_value("lint", {"lint": True}) == "true"
    assert scope._flag_value("lint", {"lint": False}) == "false"


#: One representative path per category, used to sample change sets for the
#: D8a implication check (A4). Every category is covered, asserted below, so a
#: new category cannot be added to the module and left unexercised here.
_SAMPLE_PATHS: dict[str, str] = {
    "ci": ".github/workflows/ci.yml",
    "python": "local_operator/cli.py",
    "web": "local_operator/mobile/web/src/app.tsx",
    "tests": "tests/unit/test_ci_hygiene.py",
    "scripts": "scripts/shard_tests.py",
    "aux_python": "benchmarks/osworld_v2_adapter/src/adapter.py",
    "extension": "extension/src/protocol.gen.ts",
    "manifest": "pyproject.toml",
    "deps_lock": "uv.lock",
    "gate_config": "Makefile",
    "docs": "docs/store/release-record.md",
    "i18n": "i18n/ledger.json",
    "other": "newdir/unrecognised.bin",
}


def _sample_change_sets() -> list[list[str]]:
    """Change sets spanning every category, plus the path-keyed special cases.

    Pairs as well as singletons: several predicates (`budget`, `windows`) turn on
    a path that is neither the most- nor the least-live thing in the diff, and a
    singleton-only sample would never exercise those combinations.
    """
    paths = list(_SAMPLE_PATHS.values())
    samples = [[path] for path in paths]
    samples.extend(list(pair) for pair in itertools.combinations(paths, 2))
    samples.extend(
        [
            ["tests/unit/test_agent_import_boundary.py"],
            ["tests/unit/server/test_edit_workspace_boundary.py"],
            ["tests/conftest.py"],
            ["scripts/bench_context_budget.py"],
            ["scripts/real_tool_surface.py"],
        ]
    )
    return samples


def test_every_dependency_clause_is_justified_by_the_flag_implication() -> None:
    """A4 (D8a). A needed job that was SKIPPED skips its dependent silently.

    For each `(job, dependency)` pair: either the module guarantees
    `types(job) => types(dependency)` for every sampled change set — so the
    dependency can only have been skipped on a diff where the dependent is also
    skipped — or the pair must be in `PERMISSIVE_DEPS` with a non-empty reason
    AND the workflow must use the permissive clause. The implication is measured
    on the module's own `classify()`, so a narrowed predicate fails here rather
    than in production.

    This is the assertion that catches the design's sharpest trap: a flag
    narrower than its dependent's flag (or a dependency whose own flag is
    narrower) disarms an expensive job on exactly the diffs it exists for.

    Mutations that must fail this: narrow `tui` to the docs-only inert set (it
    stops implying `lint`); or delete a `PERMISSIVE_DEPS` reason string.
    """
    scope = _scope()
    samples = _sample_change_sets()
    covered = {scope.category_of(sample[0]) for sample in samples if len(sample) == 1}
    assert covered == set(scope.CATEGORIES), (
        "the sample change sets no longer cover every category: "
        f"missing={sorted(set(scope.CATEGORIES) - covered)}"
    )

    def runs(flags: dict[str, bool], job_flags: tuple[str, ...]) -> bool:
        return any(flags[flag] for flag in job_flags)

    for job, job_flags in scope.JOB_FLAGS.items():
        for dependency in sorted(_needs(job) - {"changes"} - set(scope.COST_GATES)):
            assert dependency in scope.JOB_FLAGS, (
                f"{job} needs `{dependency}`, which is not a gated job; if it is "
                "genuinely ungated say so in UNGATED_JOBS"
            )
            dependency_flags = scope.JOB_FLAGS[dependency]
            holds = all(
                not runs(scope.classify(paths), job_flags)
                or runs(scope.classify(paths), dependency_flags)
                for paths in samples
            )
            permissive = scope.is_permissive_dependency(job, dependency)
            expression = _if(job)
            clause = f"needs.{dependency}.result"
            if holds:
                assert not permissive, (
                    f"PERMISSIVE_DEPS declares ({job}, {dependency}) but the "
                    "module already guarantees the implication; the permissive "
                    "clause would accept a skip that cannot happen"
                )
                assert f"{clause} == 'success'" in expression, (
                    f"{job} does not require `{dependency}` to have succeeded "
                    f"(if: {expression!r})"
                )
                assert f"{clause} == 'skipped'" not in expression, (
                    f"{job} accepts a SKIPPED `{dependency}` although the module "
                    "guarantees it cannot be skipped when this job runs"
                )
            else:
                assert permissive, (
                    f"({job}, {dependency}) does not satisfy the implication "
                    "`types(" + job + ") => types(" + dependency + ")`, so a "
                    "deliberately skipped dependency silently skips this job. "
                    "Declare the pair in PERMISSIVE_DEPS with a reason, or widen "
                    f"the `{dependency}` predicate."
                )
                reason = scope.PERMISSIVE_DEPS[(job, dependency)]
                assert reason.strip(), f"PERMISSIVE_DEPS has no reason for ({job}, {dependency})"
                assert f"({clause} == 'success' || {clause} == 'skipped')" in (expression), (
                    f"{job} declares ({job}, {dependency}) permissive but does "
                    f"not use the permissive clause (if: {expression!r})"
                )


def test_a_docs_only_diff_runs_two_cheap_checks_and_code_still_runs_everything() -> None:
    """A5. PR #1238's payload is the case: `docs/store/release-record.md` only.

    Docs-only must set every heavy flag false — that is the whole point of the
    change, and 16 checks for a file no gate reads was the measured pain. The
    same list with ONE `local_operator/**` path appended must set them all true,
    so a docs-heavy PR that also touches code cannot slip past a gate.

    §7's per-class minima are pinned here too, because "everything always runs"
    and "nothing runs" are the two ways this classification can regress and the
    second is invisible without naming a class that must keep its gates.

    Mutations that must fail this: invert one predicate's default; drop
    `local_operator/**` from the `python` category.
    """
    scope = _scope()
    docs_only = scope.classify(["docs/store/release-record.md"])
    for flag in scope.FLAGS:
        assert docs_only[flag] is False, f"a docs-only diff set {flag}=True"
    assert docs_only["release_bump"] is False
    pr_jobs = set(_pr_jobs())
    ran = {
        job
        for job, verdict in scope.job_plan(docs_only).items()
        if verdict == "run" and job in pr_jobs
    }
    assert ran == {"changes", "ci-gate"}, (
        "a docs-only PR must cost only two checks — the classifier (which also "
        "runs the stdlib PR version-bump guard step) and the CI Gate aggregate. "
        f"This run would report {sorted(ran)}"
    )

    with_code = scope.classify(["docs/store/release-record.md", "local_operator/cli.py"])
    for flag in (
        "lint",
        "types",
        "budget",
        "unit",
        "packaging",
        "tui",
        "windows",
        "xplat",
        "cli",
        "server",
        "i18n",
    ):
        assert (
            with_code[flag] is True
        ), f"a docs file next to `local_operator/cli.py` left {flag}=False"
    # `pip-audit` (`audit`) is gated strictly to dependency manifests/lockfiles/CI.
    assert with_code["audit"] is False
    with_manifest = scope.classify(["pyproject.toml"], DEPENDENCY_DIFF)
    assert all(with_manifest[flag] is True for flag in scope.FLAGS)

    # §7: `tests/**`-only may safely skip the audit, both sanity jobs, the
    # Windows leg and the context budget (none of them reads tests/), while a
    # `scripts/**`-only diff keeps the context budget only when it touches the
    # two scripts that job is built from.
    tests_only = scope.classify(["tests/unit/test_ci_hygiene.py"])
    for flag in ("lint", "types", "unit", "tui"):
        assert tests_only[flag] is True, f"a tests-only diff must still run {flag}"
    for flag in ("budget", "windows", "audit", "cli", "server", "packaging"):
        assert tests_only[flag] is False, (
            f"a tests-only diff set {flag}=True, but nothing in that job reads "
            "tests/ (see the design's per-class cost analysis)"
        )
    scripts_only = scope.classify(["scripts/shard_tests.py"])
    assert scripts_only["budget"] is False
    assert scope.classify(["scripts/bench_context_budget.py"])["budget"] is True


def test_server_only_answer_route_changes_trigger_linux_e2e_smoke_on_pr_gates() -> None:
    """PR #6089 regression: server-only desktop route PRs must run `tui-e2e`.

    `tui-e2e` lives only in `full-suite.yml` (the PR merge gate) and requires
    BOTH `needs.changes.outputs.tui != 'false'` (from `ci_scope.py`) AND
    `needs.changes.outputs.run_e2e != 'false'` (from `merge_gate_plan.py`).
    `ci_scope.tui` was already true for PR #6089's server-only diff, but
    `merge_gate_plan` planned Tier 2 `e2e=skip` because `E2E_PROD_PREFIXES`
    omitted `local_operator/server/`, so `tui-e2e` was skipped and main went red.
    """
    from scripts import merge_gate_plan

    scope = _scope()
    pr6089_server_only = [
        "local_operator/server/app.py",
        "local_operator/server/models/desktop_sessions.py",
        "local_operator/server/routes/desktop_answer_intents.py",
        "local_operator/server/routes/desktop_sessions.py",
        "local_operator/server/utils/answer_intents.py",
        "local_operator/server/utils/desktop_feed.py",
        "tests/unit/server/test_answer_refusal_disposition.py",
        "tests/unit/server/test_desktop_answer_intents.py",
        "tests/unit/server/test_desktop_sessions.py",
    ]
    flags = scope.classify(pr6089_server_only)
    assert flags["tui"] is True and flags["unit"] is True
    docs_flags = scope.classify(["docs/guide.md"])
    assert docs_flags["tui"] is False and docs_flags["unit"] is False

    planned = merge_gate_plan.plan(
        REPO, event="pull_request", base="HEAD^", changed_paths=pr6089_server_only
    )
    assert planned.tier == "2" and planned.lane == "tiered", planned.reason
    assert planned.run_e2e is True and planned.e2e_mode == "smoke"
    assert planned.e2e_shards == (0,)
    # The exact cells #6089 broke on main must be in the smoke target list.
    for required in (
        "tests/e2e/test_desktop_ask_control_only.py",
        "tests/e2e/test_desktop_ask_images.py",
        "tests/e2e/test_desktop_sessions.py",
    ):
        assert required in planned.e2e_targets

    # Evaluate the real `tui-e2e` output gates for a PR merge gate whose
    # precondition passed (`precondition.outputs.run_e2e` is unset on PRs).
    jobs = yaml.safe_load(FULL_SUITE_YML.read_text())["jobs"]
    tui_e2e = jobs["tui-e2e"]
    runs_tui_e2e = (
        ("true" if flags["tui"] else "false") != "false"
        and ("true" if planned.run_e2e else "false") != "false"
        and "" != "false"  # needs.precondition.outputs.run_e2e on pull_request
    )
    assert runs_tui_e2e is True
    # On PR merge gates `tui-e2e` runs Linux-only on one smoke shard [0]; the
    # unit matrix is Python 3.13-only (never forced to 3.12 or macOS).
    assert _eval_pr_conditional_matrix(tui_e2e["strategy"]["matrix"]["os"], "pull_request") == [
        "ubuntu-latest"
    ]
    assert list(planned.e2e_shards) == [0]
    assert _eval_pr_conditional_matrix(
        jobs["test"]["strategy"]["matrix"]["python-version"], "pull_request"
    ) == ["3.13"]

    # Pure docs stays fully skipped (Tier 0 `run_e2e=False`, `tui=False`).
    docs_plan = merge_gate_plan.plan(
        REPO, event="pull_request", base="HEAD^", changed_paths=["docs/guide.md"]
    )
    assert docs_plan.lane == "skip" and docs_plan.run_e2e is False
    assert not (
        (str(docs_flags["tui"]).lower() != "false")
        and (("true" if docs_plan.run_e2e else "false") != "false")
    )


def test_a_python_file_under_docs_is_live_because_flake8_walks_the_whole_tree() -> None:
    """A6. Six tracked `.py` files live under `docs/` (`git ls-files docs/**/*.py`).

    `flake8 .` and `isort --check .` walk the whole tree — `.flake8` excludes
    only `.venv` — and `[tool.pyright] exclude` is the only reason pyright spares
    them. A `docs/**` prefix allowlist would therefore skip `lint` on a diff the
    linter reads, which is the correction this assertion exists to make.

    The named file is asserted to exist so the case cannot rot into a path
    nobody has.

    Mutation that must fail this: gate `lint` on `not path.startswith("docs/")`.
    """
    scope = _scope()
    sample = "docs/store/assets/build_assets.py"
    assert (REPO / sample).is_file(), f"{sample} is gone; this case is stale"
    flags = scope.classify([sample])
    assert (
        flags["lint"] is True
    ), "a `docs/**/*.py` file left lint=false; `flake8 .` reads that file"
    assert flags["types"] is True
    assert scope.category_of(sample) != scope.CAT_DOCS, (
        "a Python file under docs/ was classified inert; only non-.py/.pyi docs " "paths are inert"
    )


def test_extension_and_web_only_diffs_route_to_the_right_jobs() -> None:
    """A7. Two inertness claims that point in opposite directions.

    `extension/**` is NOT inert: `tests/unit/browser_bridge/test_bridge_wedge.py`
    asserts `gen_ts.main(["--check"]) == 0` against the committed
    `extension/src/protocol.gen.ts`, so a UNIT test reads that tree — the unit
    matrix gates on it, not just the type-check job.
    `local_operator/mobile/web/**` IS inert for every Python job: it ships as
    package data, but no test reads it, its `dist/` is gitignored so a
    source-only change alters no committed artifact, and `mobile-web.yml` owns it
    behind its own paths filter.

    Mutations that must fail this: add `extension` to the `unit` inert set; or
    drop `web` from it.
    """
    scope = _scope()
    protocol = "extension/src/protocol.gen.ts"
    assert (REPO / protocol).is_file(), f"{protocol} is gone; this case is stale"
    extension = scope.classify([protocol])
    assert extension["unit"] is True, (
        "an `extension/**` change skipped the unit matrix, but "
        "tests/unit/browser_bridge/test_bridge_wedge.py reads "
        "extension/src/protocol.gen.ts"
    )

    web = scope.classify(["local_operator/mobile/web/src/app.tsx"])
    for flag in ("lint", "types", "budget", "unit", "tui"):
        assert web[flag] is False, (
            f"a web-only diff set {flag}=True; `local_operator/mobile/web/**` is "
            "inert for every Python job"
        )


def test_packaging_is_a_separate_question_from_unit() -> None:
    """A19. `unit` asks whether the suite must run; `packaging` whether the wheel
    must be rebuilt. They differ on exactly one class, and that class is the
    reason the flag exists.

    Sharing `unit` was safe but expensive: the jobs build and install the
    distribution the release ships, and `tests/` is in no distribution this
    repository builds (`[tool.setuptools.packages.find] include =
    ["local_operator*"]`, and `MANIFEST.in` grafts nothing test-shaped). So a
    tests-only PR paid for a wheel build plus three install-smoke legs whose
    inputs it could not touch -- four jobs per run, measured on run
    41233849362 (`test/fallback-sweep`: 19 jobs, of which packaging contributed
    4).

    The two adversarial cases Aida's rule names are here as assertions, not as
    prose: a file under `docs/` that the linter or a test actually reads is NOT
    the `docs` category (A6 pins the same rule from the other side), and a
    mobile-web change that also touches a shared i18n catalogue is a live diff
    (the catalogue is read by the i18n job, and this predicate is a SUBSET test
    on a closed set, so any unenumerated category arms the flag).

    Mutations that must fail this: derive `packaging` from `live`/`unit`; drop
    the `PACKAGING_SCRIPTS` arm; widen `PACKAGING_INERT_CATEGORIES` with any
    live category (e.g. `scripts` or `i18n`).
    """
    scope = _scope()

    tests_only = scope.classify(["tests/unit/test_ci_hygiene.py"])
    assert tests_only["unit"] is True, "a changed test must still run the suite"
    assert tests_only["packaging"] is False, (
        "a tests-only diff would rebuild the wheel, but no distribution this repo "
        "builds contains tests/"
    )
    plan = scope.job_plan(tests_only)
    assert plan["packaging-smoke-build"] == "skip", f"packaging still runs: {plan}"
    assert (
        scope.classify(["docs/a.md", "tests/unit/test_x.py"])["packaging"] is False
    ), "docs next to tests must not arm a wheel rebuild either"

    # The packaging jobs' own inputs always arm it, so a change to the slimmer or
    # the size budget still exercises what it changed.
    for script in sorted(scope.PACKAGING_SCRIPTS):
        assert (REPO / script).is_file(), f"{script} is gone; this case is stale"
        assert scope.classify([script])["packaging"] is True, f"{script} did not arm packaging"

    # Adversarial 1: a `docs/**` path that is really code. `category_of` sends
    # `.py`/`.pyi` under docs/ to `other` (live), so it can never be the inert
    # class this flag keys on.
    docs_code = "docs/store/assets/build_assets.py"
    assert scope.category_of(docs_code) != scope.CAT_DOCS
    assert (
        scope.classify([docs_code])["packaging"] is True
    ), "a Python file under docs/ skipped the wheel rebuild"

    # Adversarial 2: a mobile-web change that also edits a shared i18n catalogue.
    # The catalogue is a live category, so the subset test fails and packaging
    # runs -- and i18n does too.
    mixed = scope.classify(["local_operator/mobile/web/src/app.tsx", "i18n/ledger.json"])
    assert mixed["packaging"] is True, "an i18n catalogue edit skipped the wheel rebuild"
    assert mixed["i18n"] is True, "an i18n catalogue edit skipped the i18n job"
    for audit_path in ("i18n/audit-history.json", "i18n/audit-history/fr/wire.settings.json"):
        assert scope.classify([audit_path])["i18n"] is True

    # Manifest, unenumerated path, entry-point/server/session code, and non-.py
    # package data arm packaging; unrelated non-packaging scripts skip it.
    for paths in (
        ["pyproject.toml"],
        ["newdir/unknown.bin"],
        ["local_operator/cli.py"],
        ["local_operator/server/app.py"],
        ["local_operator/tui/local_operator.tcss"],
    ):
        assert scope.classify(paths)["packaging"] is True, f"{paths} skipped the wheel rebuild"
    assert scope.classify(["scripts/shard_tests.py"])["packaging"] is False
    assert scope.classify(["local_operator/asks/queue.py"])["packaging"] is False


def test_a_version_only_manifest_edit_is_a_release_bump_and_a_dependency_edit_is_not() -> None:
    """A8. `release_bump` is decided by the LINE PAIR, not by the filename.

    A version-only `pyproject.toml` diff is the release procedure's own diff, and
    it runs `version-bump-guard` and nothing else — the release owner should not
    pay for a matrix on a one-line number change. A dependency or metadata edit
    in the SAME file must NOT be read as a bump: it changes what gets installed,
    so it keeps the whole matrix and the audit.

    Mutations that must fail this: match the filename instead of the `version =`
    line pair; or accept any `-`/`+` pair.
    """
    scope = _scope()
    bump = scope.classify(["pyproject.toml"], VERSION_BUMP_DIFF)
    for flag in scope.FLAGS:
        assert bump[flag] is False, f"a version-only bump set {flag}=True"
    assert bump["release_bump"] is True

    dependency = scope.classify(["pyproject.toml"], DEPENDENCY_DIFF)
    assert dependency["release_bump"] is False, (
        "a dependency edit was read as a release bump; that would drop the audit "
        "and the whole matrix from the PR that changed the install"
    )
    assert all(
        dependency[flag] is True for flag in scope.FLAGS
    ), "a dependency edit must keep every gate: it changes what gets installed"

    # No diff at all cannot be a bump (the refinement needs the line pair).
    assert scope.classify(["pyproject.toml"])["release_bump"] is False


def test_a_diff_the_classifier_cannot_read_fails_open(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A9. Fail-open paths must run EVERY job, warn, and exit 0.

    Three ways the classifier can be unable to decide: an unrecognised path, a
    base commit it cannot resolve, and a `git diff` that failed. All three must
    produce every flag true, a `::warning::` naming why, and exit code 0 — the
    run must proceed rather than refuse, because this module's verdict is only
    "how much to run" and refusing would red a PR for an infrastructure reason
    and teach people to bypass the gate. The warning is what keeps a full run
    legible as "could not decide" rather than as "decided everything matters".

    Mutations that must fail this: return all-false in the failure branch; drop
    the warning; or exit non-zero.
    """
    scope = _scope()

    unknown = scope.classify(["foo.bar", "newdir/x"])
    assert all(unknown[flag] is True for flag in scope.FLAGS), (
        "an unrecognised path did not fail open; an unenumerated path is exactly "
        "the case a denylist gets wrong"
    )

    def output_flags(path: Path) -> dict[str, str]:
        return dict(line.split("=", 1) for line in path.read_text().splitlines() if "=" in line)

    # (a) An unresolvable base.
    unresolvable = tmp_path / "out-a"
    rc = scope.main(
        [
            "--event",
            "pull_request",
            "--base",
            "0000000000000000000000000000000000000000",
            "--github-output",
            str(unresolvable),
            "--root",
            str(REPO),
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0, "an unresolvable base must not fail the run"
    assert "::warning" in captured.out, "an unresolvable base must warn"
    assert set(output_flags(unresolvable).values()) == {
        "true"
    }, "an unresolvable base must set every flag true"

    # (b) A `git diff` failure, with the base itself resolvable.
    monkeypatch.setattr(
        scope,
        "collect_paths",
        lambda *args, **kwargs: None,
    )
    diff_failed = tmp_path / "out-b"
    rc = scope.main(
        [
            "--event",
            "pull_request",
            "--base",
            "HEAD",
            "--github-output",
            str(diff_failed),
            "--root",
            str(REPO),
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0, "a failed `git diff` must not fail the run"
    assert "::warning" in captured.out, "a failed `git diff` must warn"
    assert set(output_flags(diff_failed).values()) == {"true"}

    # (c) A real unrecognised path reaching the writer, warning included.
    monkeypatch.setattr(
        scope,
        "collect_paths",
        lambda *args, **kwargs: ["newdir/unrecognised.bin"],
    )
    monkeypatch.setattr(scope, "manifest_diff", lambda *args, **kwargs: "")
    unrecognised = tmp_path / "out-c"
    rc = scope.main(
        [
            "--event",
            "pull_request",
            "--base",
            "HEAD",
            "--github-output",
            str(unrecognised),
            "--root",
            str(REPO),
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0
    assert "::warning" in captured.out and "Unrecognised" in captured.out, (
        "an unrecognised path must warn with the path named: " f"{captured.out!r}"
    )
    assert set(output_flags(unrecognised).values()) == {"true"}
    # Every written value is exactly 'true'/'false': the empty-string case is
    # what `!= 'false'` would read as "run", and an Actions UI cannot tell it
    # apart from a step that never ran.
    for path in (unresolvable, diff_failed, unrecognised):
        for line in path.read_text().splitlines():
            name, _, value = line.partition("=")
            assert value in {"true", "false"}, f"{name} was written as {value!r}"


def test_a_rename_out_of_the_inert_set_classifies_both_sides() -> None:
    """A10. `--name-status -M` emits `R100<TAB>old<TAB>new`.

    A rename out of `docs/` is a Python change, and a rename INTO `docs/` is
    only inert if nothing live moved. Classifying the new path alone gets the
    second case wrong in the dangerous direction: `local_operator/a.py ->
    docs/a.md` would read as a docs-only diff and skip every Python gate even
    though a module left the tree.

    Mutation that must fail this: classify only the new path.
    """
    scope = _scope()
    into_docs = scope._parse_name_status("R100\tlocal_operator/a.py\tdocs/a.md\n")
    assert set(into_docs) == {
        "local_operator/a.py",
        "docs/a.md",
    }, f"a rename's old side was dropped: {into_docs!r}"
    assert (
        scope.classify(into_docs)["lint"] is True
    ), "a rename out of `local_operator/` into `docs/` classified as inert"
    assert (
        scope.classify(["docs/a.md"])["lint"] is False
    ), "the new side alone is inert, which is exactly why both sides are read"
    out_of_docs = scope._parse_name_status("R100\tdocs/a.md\tlocal_operator/a.py\n")
    assert scope.classify(out_of_docs)["lint"] is True


def test_local_commands_are_safe_and_track_the_ci_steps_they_mirror() -> None:
    """A11. `make check-changed` must run the same tools CI runs, safely.

    Four claims: every gated job that can run locally has commands; no job is
    excluded locally without a reason; every command's TOOL appears in that
    job's `run:`/`uses:` evidence in ci.yml; and no command execs a console
    script directly. The first-or-two-token comparison the design sketched is
    deliberately widened to the tool name, because the local spelling differs
    from CI's BY DESIGN — `.venv/bin/python -m flake8 .` versus `flake8 .` — and
    a literal token comparison would force the bare console script back in, the
    #423 path this repo has already been bitten by once.

    Mutations that must fail this: change the module's flake8 invocation to a
    tool the job does not run; drop a command from a local job; or spell a gate
    as `.venv/bin/flake8`.
    """
    scope = _scope()

    assert not (
        set(scope.JOB_COMMANDS) & set(scope.LOCAL_EXCLUSIONS)
    ), "a job is both given local commands and declared locally excluded"
    assert set(scope.JOB_COMMANDS) | set(scope.LOCAL_EXCLUSIONS) == set(scope.JOB_FLAGS), (
        "every gated job must either have local commands or a stated reason it "
        "cannot: missing="
        f"{sorted(set(scope.JOB_FLAGS) - set(scope.JOB_COMMANDS) - set(scope.LOCAL_EXCLUSIONS))}"
    )

    for job, reason in scope.LOCAL_EXCLUSIONS.items():
        assert reason.strip(), f"{job} is excluded from the local run with no reason"

    for job, commands in scope.JOB_COMMANDS.items():
        assert commands, f"{job} has no local commands"
        evidence = _tool_key(_job_evidence(job))
        for command in commands:
            tool = _tool_key(scope._invoked_tool(command))
            assert tool, f"{job}: {command!r} invokes nothing recognisable"
            assert tool in evidence, (
                f"{job}: the local command {command!r} runs `{tool}`, which does "
                f"not appear in that job's run:/uses: steps in ci.yml — the "
                "local gate has drifted from CI"
            )
            program = _executed_program(command)
            name = Path(program).name
            # Only the interpreter and the tool runners are acceptable, and the
            # test is on the BASENAME deliberately: `_executed_program` returns
            # the whole token, so `.venv/bin/flake8` and `/abs/path/black` used
            # to pass the old `"/" in program` form — i.e. the one spelling that
            # IS the #423 hazard was the one the guard could not see (QA Q3).
            assert name == "uvx" or name == "env" or name.startswith("python"), (
                f"{job}: {command!r} execs `{program}`. Only the interpreter "
                "(`python -m …`) and `uvx` are safe spellings; a path-qualified "
                "console script (`.venv/bin/flake8`, an absolute `black`) is the "
                "#423 path — a stale shebang exits 126 and a pipeline reports 0."
            )


def test_the_local_typed_gate_is_bounded_and_reaped_by_the_wrapper() -> None:
    """A16. The typed gate is bounded and reaped, and never narrowed.

    `pyright` is a Python wrapper around an npm/node analyzer that runs as a
    SEPARATE process, and the fleet measured what a group nobody reaps leaves
    behind: node children re-parented to `ppid 1` holding 2.28 GB and 1.50 GB,
    one alive 81 minutes after its parent died. The tidy "`timeout` kills only the
    wrapper" story is NOT what was measured — GNU `timeout(1)` signals the group
    here, and no `timeout` spelling left an orphan on demand; what IS measured,
    and what the wrapper's own tests drive, is a leader that exits while a
    descendant lives on. So the local command must go through
    `scripts/run_bounded.py`, the bound must be at least ci.yml's own provision
    for the job AND at least the measured whole-tree range — a local bound tighter
    than either reds a loaded host, which is the worse failure — the wrapped
    command must still be the WHOLE-TREE one, and the wrapper must exist: a typo
    in the path would otherwise surface only on a real run.

    Mutations that must fail this: drop the wrapper from the command; drop the
    bound below ci.yml's own provision; narrow the wrapped command; or point the
    command at a wrapper path that is not there.
    """
    scope = _scope()
    command = scope.JOB_COMMANDS["type-check"][0]
    assert f"scripts/{scope.BOUNDED_WRAPPER_NAME}" in command, command
    wrapper = REPO / "scripts" / scope.BOUNDED_WRAPPER_NAME
    assert wrapper.is_file(), "the local gate names a wrapper script that does not exist"

    minutes = _ci_jobs()["type-check"].get("timeout-minutes")
    assert isinstance(minutes, int), "type-check has no timeout-minutes to mirror"
    tokens = shlex.split(command)
    assert "--timeout" in tokens, tokens
    bound = float(tokens[tokens.index("--timeout") + 1])
    assert bound >= minutes * 60, (
        f"the local bound {bound!r} is TIGHTER than ci.yml's provision for this job "
        f"({minutes} min, which also covers checkout, install and the protocol-sync "
        "step) — host load alone would then red a gate CI passes, which is a worse "
        "failure than a slow gate"
    )
    assert bound >= 1800.0, (
        f"the local bound ({bound}s) leaves no headroom over the measured whole-tree "
        "range (508 s quiet, 1170 s under load) on this fleet"
    )
    tool = scope._invoked_tool(command)
    assert tool == "pyright", "the drift assertion must see the wrapped tool, not the wrapper"
    assert "pyright" in tokens, "the wrapper must still wrap pyright itself"
    wrapper_at = next(
        index
        for index, token in enumerate(tokens)
        if Path(token).name == scope.BOUNDED_WRAPPER_NAME
    )
    inner = ci_scope._unwrap_bounded(tokens[wrapper_at + 1 :])
    # The reader splits at the SEPARATOR. The flag-counting body it replaced came
    # out right for flags BEFORE the separator and wrong once the PAYLOAD carried
    # one of its own — the two shapes asserted below — which is how a directory
    # (`tests`) once got compared against ci.yml.
    assert scope._unwrap_bounded(
        ["--timeout", "10", "--grace", "2", "--", ".venv/bin/python", "-m", "pyright", "tests"]
    ) == [".venv/bin/python", "-m", "pyright", "tests"]
    assert scope._unwrap_bounded(["--timeout", "10", "--grace", "2"]) == []
    # The shapes that actually mis-sliced: a wrapper invoked with NO flags (the
    # payload's own `--timeout` used to be treated as the wrapper's), and a payload
    # carrying its own `--grace`. Both returned `[]`/`tests` through the flag-counting
    # version, so these are the assertions that fail if it ever comes back.
    assert scope._unwrap_bounded(["--", ".venv/bin/python", "-m", "pyright", "--timeout", "5"]) == [
        ".venv/bin/python",
        "-m",
        "pyright",
        "--timeout",
        "5",
    ]
    assert scope._unwrap_bounded(["--timeout", "10", "--", "pyright", "tests", "--grace", "2"]) == [
        "pyright",
        "tests",
        "--grace",
        "2",
    ]
    # rc=124 is only attributable to the bound when the command really is wrapped:
    # anything else returning 124 must NOT be told to raise this bound (review
    # round 2, N3), so the remedy is gated on this answer rather than on the code.
    assert scope._command_bound("/bin/sh -c 'exit 124'") is None
    assert scope._command_bound(".venv/bin/python scripts/run_bounded.py -- cmd") is None
    assert str(scope._command_bound(command)).startswith("--timeout ")
    assert inner[-1] == ".", f"the bound wraps a whole-tree pyright, not a file list: {inner!r}"
    assert not any(token.endswith(".py") and "/" in token for token in inner), inner


def test_status_only_gates_request_the_command_status_contract() -> None:
    """The local status-only gates name `--contract=command-status` explicitly.

    The default `cleanup-required` contract refuses before spawn wherever no
    authoritative census backend exists (Darwin), which turned `make type-check`
    and `make check-changed` into 125 on every Mac (PR #3274, review R3/Q1).
    These gates consume pyright's status, not a cleanup certificate, so they opt
    into command-status -- which still enforces the memory grant and sweeps the
    group. CI's Linux serial-control wrapper deliberately stays strict.

    Mutations that must fail this: drop the flag from the Makefile, from
    JOB_COMMANDS, from either AGENTS.md gate spelling or from the bench script.
    """
    flag = "--contract=command-status"
    scope = _scope()
    assert flag in shlex.split(scope.JOB_COMMANDS["type-check"][0])
    recipe = _makefile_recipe_blocks()["type-check"].replace("\\\n", " ")
    assert flag in shlex.split(recipe), recipe
    agents = (REPO / "AGENTS.md").read_text()
    spellings = re.findall(r"scripts/run_bounded\.py[^\n`]*-m pyright", agents)
    assert len(spellings) >= 2, spellings
    assert all(flag in spelling for spelling in spellings), spellings
    bench = (REPO / "scripts" / "bench_send_admission_ab.sh").read_text()
    assert re.search(r"run_bounded\.py\" " + re.escape(flag), bench), "bench wrapper"
    serial = FULL_SUITE_YML.read_text()  # the serial controls moved with `test`
    assert "run_bounded.py --timeout 48" in serial, "CI serial wrapper stays strict"


def test_the_makefile_typed_gate_is_the_same_command_as_the_job() -> None:
    """A17. The Makefile target is a SECOND copy of the command, so it is guarded.

    `make type-check` spells the bounded pyright out itself; `JOB_COMMANDS` spells
    it for `make check-changed`. Two spellings of one gate is exactly the drift
    this file exists to prevent, and de-wrapping the recipe alone used to leave
    both A16 and A11 green (review round 1, MINOR 2). The forms are compared with
    the bound value abstracted, so a change to either the wrapper, the flags, the
    payload or the bound fails here, and the two DEFAULTS are asserted equal so the
    Makefile cannot quietly bound itself differently from the runner.

    Mutations that must fail this: textually unwrap the recipe; change its
    `BOUND_TIMEOUT` default; add a SECOND `BOUND_TIMEOUT` assignment (which wins
    silently, since the token comparison abstracts the value); narrow its
    payload to a file list; or raise the wrapper's node heap floor to a value
    ci.yml does not set.
    """
    scope = _scope()
    job_tokens = shlex.split(scope.JOB_COMMANDS["type-check"][0])
    job_tokens[job_tokens.index(str(scope.BOUNDED_GATE_TIMEOUT))] = "BOUND"

    # Read from the file rather than through `make -n`: `make` would resolve the
    # override and print whatever it was given, not the default a developer gets.
    # `_makefile_recipe_blocks` keeps the target association a flat list loses.
    recipe = _makefile_recipe_blocks()["type-check"].replace("\\\n", " ")
    make_tokens = shlex.split(recipe)
    assert "$(BOUND_TIMEOUT)" in make_tokens, make_tokens

    # Heap sizing lives in the shared wrapper, so compare the entire recipe:
    # neither spelling may quietly add flags or bypass the wrapper's environment.
    make_tokens[make_tokens.index("$(BOUND_TIMEOUT)")] = "BOUND"
    assert make_tokens == job_tokens, (
        "the Makefile target and JOB_COMMANDS have drifted apart: "
        f"make={' '.join(make_tokens)!r} job={' '.join(job_tokens)!r}"
    )
    text = MAKEFILE.read_text()
    assignments = re.findall(r"^BOUND_TIMEOUT\s*[:?+]?=", text, re.MULTILINE)
    assert len(assignments) == 1, (
        f"the Makefile assigns BOUND_TIMEOUT {len(assignments)} times: a second "
        "assignment silently wins, and the token comparison above abstracts the "
        "value away (review round 2, M2)"
    )
    default = re.search(r"^BOUND_TIMEOUT \?= (\d+)$", text, re.MULTILINE)
    assert default, "the Makefile has no BOUND_TIMEOUT default"
    assert int(default.group(1)) == scope.BOUNDED_GATE_TIMEOUT, (
        f"the Makefile bounds itself at {default.group(1)}s while the runner uses "
        f"{scope.BOUNDED_GATE_TIMEOUT}s"
    )
    # The shared wrapper owns local heap sizing; guard its floor against CI so
    # the scoped fallback cannot regress to node's OOM-prone default cap.
    local_heap = run_bounded.NODE_HEAP_MB
    ci_heaps = []
    for step in _steps("type-check"):
        node_options = str((step.get("env") or {}).get("NODE_OPTIONS"))
        match = re.search(r"--max-old-space-size=(\d+)", node_options)
        if match:
            ci_heaps.append(match)
    assert ci_heaps, "ci.yml's type-check job no longer sets a node old-space NODE_OPTIONS"
    # CI runs pyright with `--threads N` batched across workers; the combined
    # heap across workers must cover the single-process local floor, while each
    # worker keeps at least 3072 MB so batches never regress to Node's default.
    pyright_step = next(s for s in _steps("type-check") if s.get("name") == "Run pyright")
    ci_threads = int((pyright_step.get("env") or {}).get("PYRIGHT_THREADS", "1"))
    ci_per_worker_mb = int(ci_heaps[0].group(1))
    assert ci_per_worker_mb >= 3072, (
        f"ci.yml sets only {ci_per_worker_mb} MB per pyright worker — "
        "must keep at least 3072 MB per batched worker"
    )
    assert ci_per_worker_mb * ci_threads >= local_heap, (
        f"the wrapper raises node's heap to {local_heap} MB while ci.yml "
        f"provisions only {ci_per_worker_mb} MB x {ci_threads} workers"
    )
    # The pyright step's recorded cap must match the NODE_OPTIONS it measures against.
    assert (
        f"heap_mb={ci_heaps[0].group(1)}\n" in pyright_step["run"]
    ), "the pyright step's heap_mb warning threshold drifted from its NODE_OPTIONS"
    assert job_tokens[-1] == ".", "both spellings stay whole-tree"


@pytest.mark.parametrize(
    ("node_options", "raise_heap"),
    [
        (None, True),
        ("", True),
        ("--trace-warnings", True),
        ("--trace-warnings --max-old-space-size=2048", True),
        (f"--max-old-space-size={run_bounded.NODE_HEAP_MB}", False),
        ("--max-old-space-size=8192", False),
        ("--max-old-space-size=8192 --max-old-space-size=2048", True),
        ("--max-old-space-size=2048 --max-old-space-size=8192", False),
        ("--max-old-space-size 8192", True),
        ('"--max-old-space-size=8192', True),
        ("--max_old_space_size=8192", False),
    ],
)
def test_the_bounded_wrapper_raises_the_node_heap_only_when_needed(
    node_options: str | None, raise_heap: bool
) -> None:
    """A18. Exercise the child environment, not just A17's constant/command text.

    An always-raise mutant would lower larger operator values; a missing-value-
    only mutant would leave smaller values exposed. Probe a real wrapped child
    so deleting Popen's env argument also fails, without allocating node's heap.
    """
    env = dict(os.environ)
    env.pop("NODE_OPTIONS", None)
    if node_options is not None:
        env["NODE_OPTIONS"] = node_options
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts/run_bounded.py"),
            # command-status: both contracts build the child env through the one
            # `_child_environment`, and the default refuses before spawn on Darwin.
            "--contract=command-status",
            "--timeout",
            "15",
            "--",
            sys.executable,
            "-c",
            "import os; print(os.environ.get('NODE_OPTIONS', ''))",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert proc.returncode == 0, (proc.returncode, proc.stderr)
    expected = node_options or ""
    if raise_heap:
        expected = (f"{expected} " if expected else "") + (
            f"--max-old-space-size={run_bounded.NODE_HEAP_MB}"
        )
    assert proc.stdout.rstrip("\n") == expected


@pytest.mark.skipif(shutil.which("node") is None, reason="real heap probe requires node")
@pytest.mark.parametrize(
    ("node_options", "expected_cap"),
    [
        ('"--max-old-space-size=8192"', 8192),
        ('--max-old-space-size="8192"', 8192),
        ('--trace-warnings "--max_old_space_size=8192" --no-warnings', 8192),
        ("--max-old-space-size=+8192", 8192),
        ('--title=" --max-old-space-size=8192 "', run_bounded.NODE_HEAP_MB),
        ('--max-old-space-size=8192 --max-old-space-size="2048"', run_bounded.NODE_HEAP_MB),
        ('--max-old-space-size=2048 "--max-old-space-size=8192"', 8192),
    ],
)
def test_the_bounded_wrapper_preserves_real_node_heap_semantics(
    node_options: str, expected_cap: int
) -> None:
    """R1: quoting belongs to option tokens, not substrings inside other values.

    Compare real V8 limits with a same-node control rather than hard-coding its
    non-old-space overhead. These are limit probes, not multi-GB allocations.
    The old raw regex lowers quoted/positive caps and mistakes --title's value
    for an option; each of those mutants must fail on an actual node child.
    """
    node = shutil.which("node")
    assert node is not None
    probe = [node, "-e", 'console.log(require("v8").getHeapStatistics().heap_size_limit/1048576)']
    env = dict(os.environ)
    env["NODE_OPTIONS"] = f"--max-old-space-size={expected_cap}"
    control = subprocess.run(probe, env=env, capture_output=True, text=True, timeout=30)
    assert control.returncode == 0, control.stderr
    env["NODE_OPTIONS"] = node_options
    wrapped = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts/run_bounded.py"),
            "--contract=command-status",  # same env builder; strict refuses on Darwin
            "--timeout",
            "15",
            "--",
            *probe,
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert wrapped.returncode == 0, wrapped.stderr
    assert float(wrapped.stdout.strip()) == float(control.stdout.strip()), (
        node_options,
        wrapped.stdout,
        control.stdout,
    )


def test_ci_and_make_share_one_classifier_module() -> None:
    """A12. Two hand-written mappings are how CI and the local gate drift apart.

    The `changes` job and `make check-changed` must name the SAME module, and
    the outputs that job exports must be exactly the module's `FLAGS`: a flag
    added in one place and not the other is either dead YAML or a gate reading
    an output that does not exist.

    Mutations that must fail this: inline the mapping in the Makefile; add a
    flag to the module and not to the `outputs:` block; replace the merge base
    with `git rev-parse origin/main` (the assertion reads the target's whole
    recipe, so that still has to fail — a bare `"--since" in recipe` check
    could not see it).
    """
    scope = _scope()
    classify_run = "\n".join(str(step.get("run") or "") for step in _steps("changes"))
    assert classify_run.count(f"{CI_SCOPE_REL}") >= 2, (
        "the `changes` job must invoke the classifier from the base revision AND "
        f"have the checked-in fallback; run: {classify_run!r}"
    )
    assert set(_ci_jobs()["changes"]["outputs"]) == set(scope.FLAGS), (
        "the `changes` job's outputs and the module's FLAGS disagree: "
        f"outputs-only={sorted(set(_ci_jobs()['changes']['outputs']) - set(scope.FLAGS))}, "
        f"module-only={sorted(set(scope.FLAGS) - set(_ci_jobs()['changes']['outputs']))}"
    )
    blocks = {
        target: body for target, body in _makefile_recipe_blocks().items() if CI_SCOPE_REL in body
    }
    assert list(blocks) == ["check-changed"], (
        "expected exactly one Makefile target invoking the shared classifier, "
        f"found {sorted(blocks)}"
    )
    recipe = blocks["check-changed"]
    assert "merge-base" in recipe, (
        "the classifier target must pass the MERGE BASE with `--since` rather "
        "than `origin/main` itself: a two-dot diff against a moved origin/main "
        "sweeps in every commit main landed since this branch was cut. "
        f"recipe: {recipe!r}"
    )
    assert "--since" in recipe, f"no `--since` in the target: {recipe!r}"
    assert (
        "--run" in recipe
    ), f"the classifier target must actually run the selected gates: {recipe!r}"


def test_the_classifier_runs_from_the_base_revision_not_the_pull_request_copy(
    tmp_path: Path,
) -> None:
    """A13. A PR that edits the classifier must not disarm the gates it classifies.

    The `changes` step reads the BASE commit's copy (`git show
    "$base:scripts/ci_scope.py"` into `$RUNNER_TEMP`) and runs that; the only
    reason to run the checked-in copy is the window in which the base has none,
    and that path is `--all` (every flag true) with a warning. The whole scheme
    is self-consistent because any `.github/**` diff also sets every flag true,
    so this PR itself runs the full job set.

    Mutations that must fail this: run the working-tree copy; make `--all`
    return false for one flag.
    """
    classify_run = "\n".join(str(step.get("run") or "") for step in _steps("changes"))
    assert (
        "git rev-parse HEAD^1" in classify_run
    ), "the classifier no longer pins the base to the merge commit's first parent"
    assert (
        "git cat-file -e" in classify_run
    ), "the classifier does not check that the base revision HAS a classifier"
    assert f'git show "$base:{CI_SCOPE_REL}"' in classify_run, (
        "the classifier is not read from the base revision, so a PR could edit "
        "the code that decides whether its own gates run"
    )
    assert (
        "$RUNNER_TEMP/ci_scope.py" in classify_run
    ), "the base copy must be run from a path outside the PR's tree"
    assert "--all" in classify_run, "the no-classifier-at-base fallback must run everything"
    assert "::warning" in classify_run, (
        "the fallback must warn, or a full run is indistinguishable from a "
        "classification that decided everything matters"
    )

    scope = _scope()
    output = tmp_path / "all-output"
    rc = scope.main(["--all", "--github-output", str(output)])
    assert rc == 0
    values = dict(line.split("=", 1) for line in output.read_text().splitlines() if "=" in line)
    assert set(values) == set(scope.FLAGS), f"`--all` wrote {sorted(values)}, not every flag"
    assert set(values.values()) == {"true"}, f"`--all` must set every flag true, got {values!r}"

    # An EMPTY change set is a different thing from an unreadable one: it is a
    # local no-op and selects nothing. `collect_paths` returns None (not []) when
    # git failed, which is the fail-open case asserted above.
    empty = scope.classify([])
    assert all(empty[flag] is False for flag in scope.FLAGS), (
        "an empty change set is not a full run; the fail-open case is an "
        "UNRESOLVABLE diff, which is asserted separately"
    )


def test_a_local_run_classifies_the_diff_instead_of_running_everything(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A gap the design did not name: `make check-changed` must CLASSIFY.

    "Every flag true" is the answer for a real CI event that is not a
    `pull_request` (D5/D7). It is NOT the answer for a local run, which has no
    event at all — and a module that resolved a missing event to `local` and
    then compared `event != 'pull_request'` would run the entire job set on
    every `make check-changed`, making the local command a slower spelling of
    "run everything" and silently dropping the diff it was handed.

    Mutation that must fail this: resolve a missing event to a non-
    `pull_request` name, or short-circuit on the resolved event rather than on
    the presence of an actual CI event.
    """
    scope = _scope()
    monkeypatch.delenv("GITHUB_EVENT_NAME", raising=False)
    monkeypatch.setattr(
        scope, "collect_paths", lambda *args, **kwargs: ["docs/store/release-record.md"]
    )
    monkeypatch.setattr(scope, "manifest_diff", lambda *args, **kwargs: "")

    local_output = tmp_path / "local-output"
    rc = scope.main(["--since", "HEAD", "--github-output", str(local_output), "--root", str(REPO)])
    assert rc == 0
    local_flags = dict(
        line.split("=", 1) for line in local_output.read_text().splitlines() if "=" in line
    )
    assert set(local_flags) == set(scope.FLAGS)
    assert set(local_flags.values()) == {"false"}, (
        "a local run with no CI event ran every job instead of classifying the "
        f"docs-only diff it was handed: {local_flags!r}"
    )

    # The CI events still short-circuit: `main` must stay unconditional.
    for event in ("push", "workflow_dispatch"):
        event_output = tmp_path / f"event-{event}"
        rc = scope.main(
            [
                "--event",
                event,
                "--base",
                "HEAD",
                "--github-output",
                str(event_output),
                "--root",
                str(REPO),
            ]
        )
        assert rc == 0
        values = dict(
            line.split("=", 1) for line in event_output.read_text().splitlines() if "=" in line
        )
        assert set(values.values()) == {
            "true"
        }, f"a `{event}` run must not be gated (D5): {values!r}"


# #4074: the ONE `if:` coverage-report may carry. It has no status-check
# function, so GitHub still ANDs it with an implicit `success()` and the job
# inherits a skipped/failed `test` (no `always()` override). It only adds the
# lane filter so an `affected` run does not combine one partial shard artifact
# and fail `--fail-under`. Exact match, not a substring/`always` denylist, so
# `|| true`, a status function or a looser mode comparison cannot slip in.
_COVERAGE_REPORT_AFFECTED_IF = (
    "needs.test.outputs.run_coverage != 'false' && "
    "needs.test.outputs.lane != 'tiered' && "
    "needs.test.outputs.lane != 'skip'"
)


def _coverage_report_if_is_approved(expression: str) -> bool:
    return expression == _COVERAGE_REPORT_AFFECTED_IF


@pytest.mark.parametrize(
    "expression",
    [
        "",
        "always()",
        "always() && needs.test.outputs.lane != 'affected'",
        "needs.test.outputs.lane != 'affected' || true",
        "needs.test.outputs.lane == 'full'",
        "needs.test.outputs.lane != 'unknown'",
        "success() || needs.test.outputs.lane != 'affected'",
    ],
)
def test_coverage_report_guard_rejects_unapproved_if_expressions(
    expression: str,
) -> None:
    """Negative control for A14: only the exact lane filter passes the guard."""
    assert not _coverage_report_if_is_approved(expression)


def test_coverage_report_inherits_a_skipped_test_job_and_has_no_always() -> None:
    """A14. `coverage-report` must not get an `always()`.

    It combines the six shard artifacts. If `test` was skipped there are zero
    artifacts, and `coverage combine` over nothing goes red on a PR that changed
    nothing the unit suite reads. GitHub's default — a skipped need skips the
    dependent — is exactly the wanted behaviour here, so this job keeps
    `needs: test` and acquires no status-check function. That is the deliberate
    "do nothing" answer to the whole gating change, which is why it is pinned.

    Mutation that must fail this: add `if: always()` or widen the lane filter.
    """
    expression = _if("coverage-report")
    scope = _scope()
    assert "always()" not in expression, (
        f"coverage-report grew `always()` (if: {expression!r}); a combine over "
        "zero shard artifacts goes red on a docs-only PR"
    )
    assert _coverage_report_if_is_approved(expression), (
        f"coverage-report's `if:` ({expression!r}) is not the one approved "
        f"expression {_COVERAGE_REPORT_AFFECTED_IF!r}; anything else either "
        "breaks the inherited skip or lets the affected lane publish partial "
        "coverage"
    )
    assert _needs("coverage-report") == {
        "test"
    }, "coverage-report's only dependency must stay `test`"
    assert scope.INHERITS_SKIP == {
        "coverage-report": ("test",),
        "update-test-cache": ("test",),
    }, (
        "the module's job plan must model the inherited skip: the `--summary` "
        "job list is the only place the real per-run job set is written down, so "
        "listing a job as running when GitHub will skip it is a false report"
    )
    plan = scope.job_plan(scope.classify(["docs/store/release-record.md"]))
    assert plan["coverage-report"] == "skip", (
        "on a docs-only diff the coverage job must be reported as skipped, "
        "because a skipped `test` skips it"
    )


def test_the_classifier_resolves_its_repo_from_the_invocation_not_its_own_path(
    tmp_path: Path,
) -> None:
    """R1/Q2. The classifier must classify in CI, from a copy run out of tree.

    This is the assertion the first round did not have, and its absence is why
    the gate shipped dead: the `changes` step runs the BASE revision's copy from
    `$RUNNER_TEMP`, so a module that derived its repository from `__file__`'s
    grandparent looked at `/home/runner/work` — one level ABOVE the checkout and
    inside no repository. `root` is also the `cwd` of every git call, so
    `git diff` exited 128, the fail-open branch fired, and EVERY pull request ran
    the whole job set behind a `::warning::` annotation. Correct classifier,
    never engaged.

    The shape here is the CI one exactly: a real checkout as the invocation
    directory, the module copied outside it, no `--root`. Both directions are
    covered, because "always all true" would also pass a one-sided test: a code
    diff must classify as every flag true, and a docs-only diff as every flag
    false.

    Mutations that must fail this: restore the `Path(__file__)…parent.parent`
    default; or drop `--root` from the `changes` step while breaking the
    default (the step passes it explicitly, and this test is what keeps the
    default honest on its own).
    """
    repo = _make_repo(tmp_path)
    (repo / "docs").mkdir()
    (repo / "docs" / "probe.md").write_text("base\n")
    docs_base = _commit_all(repo, "base")
    (repo / "local_operator").mkdir()
    (repo / "local_operator" / "probe.py").write_text("x = 1\n")
    code_head = _commit_all(repo, "code")
    (repo / "docs" / "notes.md").write_text("more\n")
    _commit_all(repo, "docs on top of code")

    # The module, copied OUT of the repository exactly as the step does it.
    runner_temp = tmp_path / "_temp"
    runner_temp.mkdir()
    copied = runner_temp / Path(CI_SCOPE_REL).name
    shutil.copyfile(REPO / CI_SCOPE_REL, copied)

    def classify_out_of_tree(base: str, output: Path) -> dict[str, str]:
        proc = subprocess.run(
            [
                sys.executable,
                str(copied),
                "--event",
                "pull_request",
                "--base",
                base,
                "--github-output",
                str(output),
            ],
            cwd=str(repo),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (
            "the classifier failed on a copy run from outside the checkout:\n"
            f"{proc.stdout}\n{proc.stderr}"
        )
        assert "::warning" not in proc.stdout, (
            "the classifier fell back to failing open, so it did not resolve the "
            f"checkout as its repository:\n{proc.stdout}"
        )
        return _read_flags(output)

    code = classify_out_of_tree(docs_base, tmp_path / "code-flags")
    assert set(code) == set(_scope().FLAGS)
    for flag in ("lint", "types", "budget", "unit", "tui", "cli", "server", "i18n"):
        assert (
            code[flag] == "true"
        ), f"a `local_operator/**` diff from a copy in $RUNNER_TEMP left {flag}={code[flag]!r}"
    # Scoped gates (`audit` = manifest/lock/CI; `packaging`/`windows`/`xplat` = targeted paths)
    # deliberately stay false on an arbitrary non-boundary module.
    assert code["audit"] == "false"

    docs = classify_out_of_tree(code_head, tmp_path / "docs-flags")
    assert all(value == "false" for value in docs.values()), (
        "a docs-only diff from a copy in $RUNNER_TEMP did not classify as inert "
        f"({docs!r}); the whole point of the gate is this case"
    )


def test_the_step_executes_the_base_revision_copy(tmp_path: Path) -> None:
    """Q4. WHICH copy of the classifier runs, tested by running the step.

    A13's substring assertions could not see the realistic defect: swap the
    invocation for the checked-in copy, keep the `git show … >
    $RUNNER_TEMP/ci_scope.py` line, and every substring still matches while the
    PR's own code decides its own gates. So this executes the step's shell body
    in a throwaway repository where the two copies write different markers, and
    asserts the BASE one ran.

    Mutation that must fail this: change the invocation from
    `python "$RUNNER_TEMP/ci_scope.py"` to the checked-in
    `python scripts/ci_scope.py` (leaving the `git show` line alone).
    """
    repo = _make_repo(tmp_path)
    marker = tmp_path / "marker.txt"
    scripts_dir = repo / "scripts"
    scripts_dir.mkdir()

    def stub(tag: str) -> str:
        # The step passes real flags; the stub ignores them and records which
        # copy of the module the shell actually executed.
        return (
            "import os\n"
            "with open(os.environ['CI_SCOPE_MARKER'], 'a') as handle:\n"
            f"    handle.write({tag!r} + '\\n')\n"
        )

    (scripts_dir / "ci_scope.py").write_text(stub("base-copy"))
    _commit_all(repo, "base")
    (scripts_dir / "ci_scope.py").write_text(stub("head-copy"))
    _commit_all(repo, "head")

    shim = tmp_path / "bin"
    shim.mkdir()
    # The step calls `python`, which on a runner is the interpreter
    # setup-python just put on PATH.
    (shim / "python").symlink_to(sys.executable)
    runner_temp = tmp_path / "_temp"
    runner_temp.mkdir()
    env = {
        **os.environ,
        "PATH": f"{shim}{os.pathsep}{os.environ.get('PATH', '')}",
        "RUNNER_TEMP": str(runner_temp),
        "GITHUB_EVENT_NAME": "pull_request",
        "GITHUB_OUTPUT": str(tmp_path / "github_output"),
        "GITHUB_STEP_SUMMARY": str(tmp_path / "github_summary"),
        "GITHUB_WORKSPACE": str(repo),
        "CI_SCOPE_MARKER": str(marker),
    }
    proc = subprocess.run(
        ["/bin/bash", "-c", _changes_run()],
        cwd=str(repo),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"the step failed: {proc.stdout}\n{proc.stderr}"
    assert marker.read_text().split() == ["base-copy"], (
        "the step did not execute the BASE revision's classifier copy; a pull "
        "request that edits the classifier could therefore disarm its own gates "
        f"(marker: {marker.read_text()!r})"
    )


def test_the_cli_sanity_job_keeps_its_named_script_input() -> None:
    """R2. `cli-sanity` is the only CI surface for the streaming-contract script.

    `ci.yml` runs `python scripts/check_streaming_contract.py run.jsonl` inside
    that job, and nothing else in the repository imports the script — so without
    a named input the `cli` flag covers `{python, manifest, deps_lock, ci,
    other}` and a scripts-only diff skips the only place the script is
    exercised: the diff that changes a guard is the diff that skips it.

    The named set rather than `scripts/**` in the predicate is deliberate (see
    the module comment): widening would run both live-LLM jobs, with real spend,
    on every scripts-only diff, which the per-class cost analysis rates as safe
    to skip. The last assertion pins that the widening did NOT happen.

    Mutation that must fail this: drop the script from `CLI_SANITY_SCRIPTS`.
    """
    scope = _scope()
    script = "scripts/check_streaming_contract.py"
    assert (REPO / script).is_file(), f"{script} is gone; this case is stale"
    assert any(
        script in str(step.get("run") or "") for step in _steps("live-sanity")
    ), f"live-sanity no longer runs {script}; this assertion's premise is stale"

    flags = scope.classify([script])
    for flag in ("cli", "server", "lint", "types", "unit", "tui"):
        assert (
            flags[flag] is True
        ), f"a {script}-only diff left {flag}=False; live-sanity would skip its only surface"
    # `pip-audit` is gated strictly to dependency/manifest/CI changes (PERMISSIVE_DEPS).
    assert flags["audit"] is False
    plan = scope.job_plan(flags)
    assert plan["live-sanity"] == "run"

    # The deliberate non-widening: some other script keeps the old behaviour.
    other = scope.classify(["scripts/shard_tests.py"])
    assert other["cli"] is False and other["audit"] is False, (
        "the `cli`/`audit` predicate was widened to all of scripts/**; that runs "
        "the live-LLM jobs on every scripts-only diff, which is the cost this "
        "change exists to remove"
    )


def test_the_windows_input_set_covers_what_that_job_loads() -> None:
    """R3. The Windows job loads more than the test files it names.

    Its pytest run imports the `conftest.py` chain, and the root conftest
    imports the shard-side test helpers at module scope; pytest also imports
    the `__init__.py` markers for the selected modules. A change to any of
    them can change that job's behaviour without touching a file it lists, which
    is the "flag narrower than the guard's real input" pattern this classifier
    exists to avoid.

    Mutation that must fail this: drop either shard-side helper from
    `WINDOWS_LOADED_PATHS`, or drop its import from the root conftest without
    revisiting this case.
    """
    scope = _scope()
    loaded = (
        "conftest.py",
        "tests/conftest.py",
        "tests/shard_memory_dump.py",
        "tests/shard_stall_watchdog.py",
        "tests/__init__.py",
        "tests/unit/__init__.py",
        "tests/unit/server/__init__.py",
        "tests/unit/test_agent_import_boundary.py",
        "tests/unit/server/test_edit_workspace_boundary.py",
        "tests/unit/network/test_credentials_private_paths.py",
        "tests/unit/conftest.py",
        "tests/unit/network/conftest.py",
        "tests/unit/network/test_credential_inherit.py",
        "tests/unit/network/test_credentials_consent.py",
        "tests/unit/network/test_approvals_store.py",
        "tests/unit/network/test_credentials_real_link.py",
        "tests/unit/network/test_credentials_owner.py",
        "tests/unit/network/test_relay_e2e.py",
        "tests/unit/team_bridge/test_connector_platforms.py",
        "tests/unit/team_bridge/__init__.py",
    )
    conftest = (REPO / "conftest.py").read_text()
    for helper in ("shard_memory_dump", "shard_stall_watchdog"):
        assert helper in conftest, (
            f"the root conftest no longer imports {helper}; WINDOWS_LOADED_PATHS "
            "can drop that name, and this assertion is why it must be revisited"
        )
    for path in loaded:
        assert (REPO / path).is_file(), f"{path} is gone; this case is stale"
        assert scope.classify([path])["windows"] is True, (
            f"a {path} change would skip filesystem-boundaries-windows, which " "loads it"
        )

    # …and a test file with no relationship to that job still skips it: the
    # point is a curated input set, not "anything under tests/".
    assert scope.classify(["tests/unit/test_ci_hygiene.py"])["windows"] is False


@pytest.mark.parametrize(
    ("path", "selected"),
    (
        ("tests/unit/network/test_credentials_private_paths.py", True),
        ("tests/unit/network/test_mobility_windows.py", True),
        ("tests/unit/test_windows_guard_startup.py", True),
        ("tests/unit/test_windows_shell_and_scratchpad.py", True),
        ("tests/unit/test_windows_functional_smoke.py", True),
        ("tests/unit/network/test_windows_file_pull.py", True),
        ("tests/unit/network/test_windows_control_approvals.py", True),
        ("tests/unit/network/test_mentioned_file_read_audit.py", True),
        ("local_operator/guardrails/provenance.py", True),
        ("local_operator/guardrails/evidence.py", True),
        ("local_operator/guardrails/classify.py", True),
        ("local_operator/harness_import/service.py", True),
        ("local_operator/scratchpad.py", True),
        ("local_operator/disk_pressure.py", True),
        ("local_operator/session/scratchpad_audit.py", True),
        ("local_operator/exec_startup.py", True),
        ("local_operator/session_factory.py", True),
        ("local_operator/session/runtime/control.py", True),
        ("tests/unit/conftest.py", True),
        ("tests/unit/network/conftest.py", True),
        ("tests/unit/network/test_credential_inherit.py", True),
        ("tests/unit/network/test_credentials_consent.py", True),
        ("tests/unit/network/test_approvals_store.py", True),
        ("tests/unit/network/test_credentials_real_link.py", True),
        ("tests/unit/network/test_credentials_owner.py", True),
        ("tests/unit/network/test_relay_e2e.py", True),
        ("tests/unit/test_ci_hygiene.py", False),
    ),
)
def test_windows_root_input_only_changes_select_the_native_job(path: str, selected: bool) -> None:
    """A test-only diff must reach its native lane, but not widen all tests/**.

    The helpers are module-level imports of the newly selected module, not
    optional fixture bodies. Removing one curated input must fail its own row;
    broadening CAT_TESTS must fail the unrelated-test negative control.
    """
    entrypoint = "tests/unit/network/test_credentials_private_paths.py::"
    assert any(
        entrypoint in str(step.get("run") or "") for step in _steps("xplat-probe-windows")
    ), "the ROOT nodes left the consolidated Windows job; revisit its curated inputs"
    scope = _scope()
    if path in scope.WINDOWS_TEST_PATHS:
        assert any(
            path == token.partition("::")[0]
            for step in _steps("xplat-probe-windows")
            for token in str(step.get("run") or "").split()
        ), f"{path} is not run by the native Windows job"
    flags = scope.classify([path])
    assert flags["windows"] is selected
    assert scope.job_plan(flags)["xplat-probe-windows"] == ("run" if selected else "skip")


def test_every_file_the_windows_job_runs_starts_it_when_changed() -> None:
    """The update code's native tests ran there, yet changing them ran nothing."""
    scope = _scope()
    named = {
        token.partition("::")[0]
        for step in _steps("xplat-probe-windows")
        for token in str(step.get("run") or "").split()
        if token.startswith("tests/")
    }
    assert named and named <= scope.WINDOWS_TEST_PATHS
    for path in ("update.py", "windows_install.py", "install_transaction.py", "heavy_scope.py"):
        assert scope.classify([f"local_operator/{path}"])["windows"], path


def test_the_xplat_input_set_covers_what_the_battery_reads() -> None:
    """R4. The two probe legs read more than the battery script itself.

    `scripts/xplat_probe.py` is only half of the job's input: the `tui.boot`
    probe's `--driver tui` child imports `scripts.probe_isolation`,
    `scripts.visual_capture` and — this is the one a path-shaped guess gets
    wrong — `tests.unit.tui.test_app_pilot`, the fake session the TUI's own
    tests are written against. So a change to any of the three changes what the
    probe measures, and a predicate that names only `scripts/xplat*.py` would
    skip both legs on exactly the PR that changed the probe's own machinery.

    Both directions are pinned, because the failure modes are opposite: the
    package and the app double must SET the flag (a flag narrower than the
    job's real inputs), and an unrelated script or test file must NOT (a flag
    widened to `scripts/**` or `tests/**` would put a Windows runner and a full
    battery on every one of those diffs).

    Mutations that must fail this: drop `scripts/visual_capture.py` or
    `tests/unit/tui/test_app_pilot.py` from the input sets; add `scripts/**` or
    `tests/**` to the predicate.
    """
    scope = _scope()

    # The premise, read from the probe rather than assumed: if the driver stops
    # importing either script or the app double, this set can shrink.
    probe = (REPO / "scripts" / "xplat_probe.py").read_text()
    for imported in ("scripts.probe_isolation", "scripts.visual_capture"):
        assert imported in probe, (
            f"scripts/xplat_probe.py no longer imports {imported}; that name can "
            "leave XPLAT_SCRIPT_INPUTS, and this assertion is why it must be revisited"
        )
    loaded = (
        "local_operator/tui/app.py",
        "scripts/xplat_probe.py",
        "scripts/xplat_report.py",
        "scripts/xplat/Dockerfile.probe",
        "scripts/probe_isolation.py",
        "scripts/visual_capture.py",
        "pyproject.toml",
        "tests/unit/tui/test_app_pilot.py",
        "tests/unit/tui/__init__.py",
    )
    for path in loaded:
        assert (REPO / path).is_file(), f"{path} is gone; this case is stale"
        assert scope.classify([path])["xplat"] is True, (
            f"a {path} change would skip the xplat probe legs, which read it "
            "(the battery walks and imports the package, and its TUI driver "
            "imports the test suite's app double)"
        )

    plan = scope.job_plan(scope.classify(["scripts/xplat_probe.py"]))
    assert plan["xplat-probe-linux"] == "run" and plan["xplat-probe-windows"] == "run", (
        "a change to the battery itself did not select both probe legs: " f"{plan!r}"
    )

    # …and the deliberate non-widening, in both directions.
    other_script = scope.classify(["scripts/shard_tests.py"])
    assert other_script["xplat"] is False, (
        "the `xplat` predicate was widened to all of scripts/**; a script no "
        "probe reads now pays for a Windows runner and a full battery"
    )
    assert scope.classify(["tests/unit/test_ci_hygiene.py"])["xplat"] is False, (
        "the `xplat` predicate was widened to all of tests/**; the apps double "
        "is a curated input, not the whole suite"
    )
    assert scope.classify(["docs/store/release-record.md"])["xplat"] is False


def test_a_local_run_does_not_run_a_shared_command_twice(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The two probe legs share ONE local spelling, so it runs once.

    Both legs run the battery against whatever host they are handed, and a
    developer's machine is a single host — so the pair's local command is
    identical, and the battery takes minutes. Running it once per leg would
    double the slowest gate in a local run to produce the same reading twice.

    Printing nothing for the second job would be the worse fix: a selected job
    with no output reads as a job that ran nothing, which is exactly the
    "a skipped job is a claim" failure this module exists to prevent. So the
    suppression line is part of the contract, not an implementation detail.

    Mutation that must fail this: drop the dedup (two calls), or drop the line
    that names the job whose command was reused (only one banner printed).
    """
    scope = _scope()
    assert scope.JOB_COMMANDS["xplat-probe-linux"] == scope.JOB_COMMANDS["xplat-probe-windows"], (
        "the two probe legs no longer share a local spelling, which is the fact "
        "the dedup below is pinned to"
    )
    calls: list[str] = []

    class _Done:
        returncode = 0

    def fake_run(command: str, **kwargs: object) -> _Done:
        calls.append(command)
        return _Done()

    monkeypatch.setattr(scope.subprocess, "run", fake_run)
    assert scope.run_jobs(["xplat-probe-linux", "xplat-probe-windows"], REPO) == 0
    assert calls == [
        scope.JOB_COMMANDS["xplat-probe-linux"][0]
    ], f"a shared local command ran {len(calls)} times: {calls!r}"
    printed = capsys.readouterr().out
    for job in ("xplat-probe-linux", "xplat-probe-windows"):
        assert f"=== {job}:" in printed, f"{job} was selected but never mentioned: {printed!r}"
    assert "not re-run" in printed, printed


def test_an_explicit_root_is_authoritative_for_base_resolution(tmp_path: Path) -> None:
    """F2. `--root` must decide the repository for BASE resolution too.

    `resolve_base` was the only pair of git calls in the module with no `cwd`, so
    it read the PROCESS cwd while everything downstream read the resolved root.
    With the process started outside any repository — the case `default_root`'s
    middle branch exists for — a valid `--root` naming a real checkout and a
    valid base SHA still failed to resolve, the fail-open branch fired, and that
    middle branch could never turn the situation into a classification: the
    resolution order the docstring described was unreachable in a successful run.

    The discriminating direction is the DOCS-ONLY case: a fail-open run sets
    every flag true, so asserting "all true" would pass on the defect.

    Mutation that must fail this: drop `cwd` from `resolve_base`'s git calls.
    """
    repo = _make_repo(tmp_path)
    (repo / "docs").mkdir()
    (repo / "docs" / "probe.md").write_text("base\n")
    base = _commit_all(repo, "base")
    (repo / "docs" / "notes.md").write_text("more\n")
    _commit_all(repo, "docs on top")

    outside = tmp_path / "not-a-repository"
    outside.mkdir()
    output = tmp_path / "flags"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO / CI_SCOPE_REL),
            "--event",
            "pull_request",
            "--base",
            base,
            "--root",
            str(repo),
            "--github-output",
            str(output),
        ],
        cwd=str(outside),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "::warning" not in proc.stdout, (
        "the base did not resolve even though `--root` named a repository that "
        f"contains it, so `--root` is not authoritative:\n{proc.stdout}"
    )
    flags = _read_flags(output)
    assert set(flags) == set(_scope().FLAGS)
    assert all(value == "false" for value in flags.values()), (
        "a docs-only diff classified as live from a cwd outside any repository "
        f"({flags!r}); this is the fail-open answer, not a classification"
    )


# Through twelve so a correct doc update past seven reads as a match, not as an
# unknown word that fails with "says 'eight'; the workflows give 8".
_COUNT_WORDS = {
    word: n
    for n, word in enumerate(
        "one two three four five six seven eight nine ten eleven twelve".split(), start=1
    )
}


def test_shard_plugin_bootstrap_does_not_export_a_cwd_pythonpath():
    """Child -P isolation must survive loading the checkout's ordering plugin.

    Exporting PYTHONPATH=. makes every spawned interpreter search its own cwd,
    including children deliberately protected with -P. Module launch resolves
    the early plugin without changing the environment inherited by user code.
    """
    run = _run_step("test")
    assert "python -m pytest -p tests.ci_order_owned_first" in run
    assert "PYTHONPATH=" not in run


# --- slim PR CI: the unit suites run at the merge gate ----------------------
#
# The PR path dropped `test`, `coverage-report` and `tui-e2e` (89% of its
# runner time, measured 2026-10-24..11-07) in favour of targeted local
# evidence (`scripts/affected_tests.py`) plus a `guards` job. The full suite
# then runs ONCE, at the merge gate (`pull_request: [labeled]`), and
# post-merge/nightly on `main` (a red run opens no issue; it is swept on a cadence). These pins
# keep each half of that bargain from eroding silently.


def test_pull_requests_do_not_run_the_unit_suites() -> None:
    """The moved jobs exist ONLY in full-suite.yml, and run on a PR only when
    the merge gate asks for them.

    The bargain has two halves: review rounds stay cheap (no unit matrix on
    `opened`/`synchronize`), and `main` cannot go without the full suite. Both
    are pinned here — the trigger list is what keeps the first, and the
    aggregate (`test_merge_gate_aggregates_every_full_suite_job`) is what keeps
    the second from being a red pipeline reaching `main` through the label.
    """
    pr_jobs = _pr_jobs()
    assert not ({"test", "coverage-report", "tui-e2e"} & set(pr_jobs)), sorted(pr_jobs)
    full = yaml.safe_load(FULL_SUITE_YML.read_text())
    triggers = full.get("on", full.get(True))
    # `labeled` ONLY: `opened`, `synchronize` and `reopened` are the three that
    # would put the matrix back on every push, so they are refused by name.
    assert triggers["pull_request"] == {"types": ["labeled"]}, (
        "full-suite.yml's pull_request trigger widened: the full suite is a "
        "merge-gate run, not a per-push one "
        f"(pull_request={triggers.get('pull_request')!r})"
    )
    assert "pull_request_target" not in triggers
    assert triggers["push"]["branches"] == ["main"]
    assert triggers["schedule"] and "workflow_dispatch" in triggers
    assert set(full["jobs"]) == FULL_SUITE_JOBS | {"changes"}
    for job in pr_jobs.values():
        needs = job.get("needs") or []
        needs = [needs] if isinstance(needs, str) else needs
        assert not (set(needs) & FULL_SUITE_JOBS), f"a PR job still needs a moved job: {needs}"


# --- the merge gate: the full suite runs ONCE, for a labeled PR ------------
#
# Review rounds must not pay for the full suite, and a red pipeline must never
# reach `main`. Merge queue is not available to this repository (user-owned,
# so `enableMergeQueue` does not exist and `repository.mergeQueue` is null), so
# the gate is a `labeled`-triggered run plus one required aggregate check. The
# pins below keep the trigger narrow, the aggregate unskippable, and the re-arm
# ritual present: each is a way the gate could be made to *look* green.


#: `always()` plus the ONE data-driven skip: `superseded` is only ever true on a
#: push to main that a newer tested tip replaced (scripts/fast_gate_check.py).
