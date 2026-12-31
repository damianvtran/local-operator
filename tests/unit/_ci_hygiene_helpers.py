"""Guards for CI topology and local-gate invocation.

These exist because three defects all produced a *silent* green:

- #428: ``tui-e2e`` needed ``test``, so a flaky unit suite skipped the freeze
  guard (observed on PR #426, which *fixed* a deadlock while the deadlock
  job reported ``skipping``).
- #423: a stale ``.venv/bin/black`` shebang exits 126, and ``cmd | tail``
  reports ``tail``'s 0, so a lint gate that never ran looks passing.
- #381: ``[tool.pyright] exclude`` *replaces* pyright's built-in defaults.
  Dropping ``**/.*`` makes a local run type-check all of site-packages.
- #1238: the whole job set ran on every diff, so a one-line docs edit paid for
  the six-shard matrix, a Windows run, a macOS TUI run, a live-LLM run and a
  dependency audit — 16 checks for a file no gate reads. The gate is a
  classifier (`scripts/ci_scope.py`) shared with `make check-changed`; the
  assertions below pin its predicates, its fail-open direction, and the wiring
  in `ci.yml` that reads it.
- #1245 round 1: the classifier shipped with a default repository root derived
  from `__file__`, and CI runs a COPY of it from `$RUNNER_TEMP` — so the root was
  the checkout's PARENT, `git diff` exited 128, and the fail-open branch ran the
  full job set on every pull request behind a `::warning::`. Every assertion
  passed an explicit `--root`, so none of them saw it: correct code, dead gate,
  green suite. The tests here now drive the real invocation shape (module copy in
  a temp dir, a checkout as the working directory, no `--root`) and execute the
  step's own shell to check WHICH copy of the module runs.

A comment in ci.yml is not a test. Each assertion below is mutation-tested
against the defect it claims to catch.
"""

from __future__ import annotations

import copy
import functools
import json
import re
import shlex
import subprocess
from pathlib import Path
from typing import Any

import yaml

from scripts import ci_scope

REPO = Path(__file__).resolve().parents[2]
CI_YML = REPO / ".github" / "workflows" / "ci.yml"
#: The unit suites (`test`, `coverage-report`, `tui-e2e`) moved here from
#: ci.yml; it runs on `main` plus the merge gate's `labeled` pull request. See
#: `_ci_jobs` for how the pins follow them.
FULL_SUITE_YML = REPO / ".github" / "workflows" / "full-suite.yml"
#: Jobs that live in full-suite.yml, not ci.yml. `changes` is in both.
FULL_SUITE_JOBS = frozenset(
    {"test", "coverage-report", "update-test-cache", "tui-e2e", "merge-gate", "precondition"}
)
PYPROJECT = REPO / "pyproject.toml"
MAKEFILE = REPO / "Makefile"

#: The classifier both CI and `make check-changed` call. Named here so the
#: drift assertions below can say what they mean without re-deriving it.
CI_SCOPE_REL = "scripts/ci_scope.py"

#: A version-only `pyproject.toml` diff, in the shape `git diff` produces it.
#: Used to pin the `release_bump` refinement (A8): the rule is the LINE PAIR,
#: not the filename.
VERSION_BUMP_DIFF = (
    "diff --git a/pyproject.toml b/pyproject.toml\n"
    "--- a/pyproject.toml\n"
    "+++ b/pyproject.toml\n"
    "@@ -4 +4 @@\n"
    '-version = "0.54.33"\n'
    '+version = "0.54.34"\n'
)

#: The negative case for the same rule: a `pyproject.toml` diff that is NOT a
#: bump, because it changes what gets installed.
DEPENDENCY_DIFF = (
    "diff --git a/pyproject.toml b/pyproject.toml\n"
    "--- a/pyproject.toml\n"
    "+++ b/pyproject.toml\n"
    "@@ -20 +20 @@\n"
    '-    "httpx>=0.27",\n'
    '+    "httpx>=0.28",\n'
)


@functools.lru_cache(maxsize=None)
def _load_yaml_cached(path: Path) -> Any:
    return yaml.safe_load(path.read_text())


def _ci_jobs() -> dict[str, Any]:
    """Every job the classifier models: ci.yml's plus full-suite.yml's.

    The classifier (`scripts/ci_scope.py`) still models the moved unit jobs —
    `make check-changed` runs them locally and full-suite.yml gates them with
    the same `changes` job — so every pin on them keeps reading the real
    definition, now from the file it lives in. `changes` exists in both files
    and must be identical (`test_full_suite_changes_job_matches_ci`), so
    taking ci.yml's copy loses nothing. Any OTHER id in both files is an
    ambiguity this union would hide, so it is refused.
    """
    jobs = copy.deepcopy(_load_yaml_cached(CI_YML)["jobs"])
    moved = copy.deepcopy(_load_yaml_cached(FULL_SUITE_YML)["jobs"])
    assert isinstance(jobs, dict) and isinstance(moved, dict)
    clash = (set(jobs) & set(moved)) - {"changes"}
    assert not clash, f"job ids defined in both ci.yml and full-suite.yml: {sorted(clash)}"
    return {**moved, **jobs}


def _pr_jobs() -> dict[str, Any]:
    """ci.yml's jobs alone: what a pull request actually runs."""
    jobs = copy.deepcopy(_load_yaml_cached(CI_YML)["jobs"])
    assert isinstance(jobs, dict)
    return jobs


def _needs(job: str) -> set[str]:
    """`needs` of a CI job, as a set. A missing key is an empty set, which
    is a legitimate topology (no dependencies), not an error.

    `needs: test` (the scalar form GitHub also accepts) is normalised to
    `{"test"}`: `coverage-report` deliberately uses it, and a helper that
    asserted a list would turn a legitimate spelling into a test error.
    """
    declared = _ci_jobs()[job].get("needs") or []
    if isinstance(declared, str):
        return {declared}
    assert isinstance(declared, list)
    return set(declared)


def _steps(job: str) -> list[dict[str, Any]]:
    steps = _ci_jobs()[job]["steps"]
    assert isinstance(steps, list)
    return steps


def _if(job: str) -> str:
    """A job's `if:` expression, with the folded whitespace collapsed.

    `yaml.safe_load` folds a `>-` scalar onto one line, but collapsing here too
    means a future block-scalar style cannot break a substring assertion.
    """
    return " ".join(str(_ci_jobs()[job].get("if") or "").split())


def _job_evidence(job: str) -> str:
    """Everything a job invokes: its `run:` bodies, `uses:` actions and `with:`.

    `uses:` is included because one gated job (`pip-audit`) IS an action rather
    than a shell step, and the drift assertion is about *the same tool*, not
    about how the step happens to be spelled.
    """
    blobs: list[str] = []
    for step in _steps(job):
        blobs.append(str(step.get("run") or ""))
        blobs.append(str(step.get("uses") or ""))
        options = step.get("with")
        if isinstance(options, dict):
            blobs.append(" ".join(str(value) for value in options.values()))
    return "\n".join(blobs)


def _tool_key(text: str) -> str:
    """Normalise a tool name for comparison (`pip_audit` vs `pip-audit`).

    Applied to BOTH sides — the module's local command and the job's ci.yml
    evidence — so the normalisation cannot make a mismatch disappear.
    """
    return text.replace("_", "-")


def _makefile_recipes() -> list[str]:
    """The recipe lines of the Makefile (tab-indented, comments excluded)."""
    return [
        line.lstrip("\t")
        for line in MAKEFILE.read_text().splitlines()
        if line.startswith("\t") and not line.lstrip().startswith("#")
    ]


def _executed_program(command: str) -> str:
    """The first token a shell would exec for `command`, after any `env` prefix."""
    tokens = shlex.split(command)
    index = 0
    if tokens[:1] == ["env"]:
        index = 1
        while index < len(tokens):
            token = tokens[index]
            if token in ("-u", "--unset"):
                # `env -u NO_COLOR`: the value is not the program.
                index += 2
            elif token.startswith("-") or "=" in token:
                index += 1
            else:
                break
    return tokens[index] if index < len(tokens) else ""


def _makefile_recipe_blocks() -> dict[str, str]:
    """target -> its recipe text (the tab-indented lines that follow it).

    Distinct from `_makefile_recipes`, which loses the association: an assertion
    that needs two facts of the SAME target (`--since` and `merge-base`, say)
    cannot get them from a flat list, and the flat-list form of exactly that
    assertion is what made A12's named mutation survive review (R4).
    """
    blocks: dict[str, str] = {}
    current: str | None = None
    for line in MAKEFILE.read_text().splitlines():
        if line.startswith("\t"):
            if current:
                blocks[current] += "\n" + line.lstrip("\t")
            continue
        match = re.match(r"^([A-Za-z0-9_.-]+):", line)
        current = match.group(1) if match else None
        if current:
            blocks.setdefault(current, "")
    return blocks


def _changes_run() -> str:
    """The `run:` body of the `changes` job's classify step."""
    steps = [step for step in _steps("changes") if step.get("id") == "classify"]
    assert len(steps) == 1, "expected exactly one `classify` step in `changes`"
    return str(steps[0].get("run") or "")


def _git_run(repo: Path, *args: str) -> str:
    """Run git in a throwaway repository; identity/signing are pinned per call so
    a developer's global config cannot change the result."""
    proc = subprocess.run(
        [
            "git",
            "-c",
            "user.email=ci-scope@example.invalid",
            "-c",
            "user.name=ci-scope",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


def _make_repo(root: Path) -> Path:
    """A throwaway git repository, so a test can exercise the module in a real
    checkout without touching this one."""
    repo = root / "checkout"
    repo.mkdir(parents=True)
    _git_run(repo, "init", "-q")
    return repo


def _commit_all(repo: Path, message: str) -> str:
    _git_run(repo, "add", "-A")
    _git_run(repo, "commit", "-q", "-m", message)
    return _git_run(repo, "rev-parse", "HEAD").strip()


def _read_flags(path: Path) -> dict[str, str]:
    return dict(line.split("=", 1) for line in path.read_text().splitlines() if "=" in line)


_PR_MATRIX_EXPR_RE = re.compile(
    r"^\$\{\{\s*fromJSON\(\s*"
    r"(?:github\.event_name\s*==\s*'pull_request'"
    r"|\(\s*github\.event_name\s*==\s*'pull_request'\s*\|\|\s*"
    r"\(\s*github\.event_name\s*==\s*'schedule'\s*&&\s*"
    r"github\.event\.schedule\s*==\s*'([^']+)'\s*\)"
    r"(?:\s*\|\|\s*needs\.precondition\.outputs\.release_bump_batch\s*==\s*'true')?\s*\))\s*"
    r"&&\s*'([^']+)'\s*\|\|\s*'([^']+)'\s*\)\s*\}\}$"
)
_DYNAMIC_SHARD_EXPR_RE = re.compile(
    r"^\$\{\{\s*fromJSON\(\s*(?:needs\.precondition\.outputs\.[A-Za-z0-9_]+\s*\|\|\s*)?"
    r"needs\.changes\.outputs\.[A-Za-z0-9_]+\s*\|\|\s*'([^']+)'\s*\)\s*\}\}$"
)
_PR_BOOL_EXPR_RE = re.compile(r"^\$\{\{\s*github\.event_name\s*==\s*'pull_request'\s*\}\}$")


def _eval_pr_conditional_matrix(
    raw: Any, event_name: str, *, schedule: str | None = None
) -> list[str]:
    """Evaluate a literal list or a guarded PR/batch-conditional `fromJSON(...)` matrix axis."""
    if isinstance(raw, list):
        return raw
    assert isinstance(raw, str), f"expected matrix axis list or expression string, got {raw!r}"
    match = _PR_MATRIX_EXPR_RE.match(raw.strip())
    assert match, (
        "matrix axis expression does not match the guarded PR/6h-batch "
        f"`fromJSON(...)` shape: {raw!r}"
    )
    batch_cron = match.group(1)
    reduced_values = json.loads(match.group(2))
    full_values = json.loads(match.group(3))
    assert (
        isinstance(reduced_values, list) and reduced_values
    ), f"empty/invalid reduced branch: {raw!r}"
    assert isinstance(full_values, list) and full_values, f"empty/invalid full branch: {raw!r}"
    is_reduced = event_name == "pull_request" or (
        batch_cron is not None and event_name == "schedule" and schedule == batch_cron
    )
    return reduced_values if is_reduced else full_values


def _eval_full_shard_fallback(raw: Any) -> list[int]:
    """Extract the literal shard list or fail-open fallback of a dynamic `fromJSON` matrix."""
    if isinstance(raw, list):
        return raw
    assert isinstance(raw, str), f"expected shard list or dynamic fromJSON expression, got {raw!r}"
    match = _DYNAMIC_SHARD_EXPR_RE.match(raw.strip())
    assert match, f"dynamic shard matrix expression must declare a fail-open fallback: {raw!r}"
    values = json.loads(match.group(1))
    assert isinstance(values, list) and all(isinstance(v, int) for v in values), raw
    return values


def _eval_pr_conditional_bool(raw: Any, event_name: str) -> bool:
    """Evaluate a literal bool or `${{ github.event_name == 'pull_request' }}`."""
    if isinstance(raw, bool):
        return raw
    assert isinstance(raw, str) and _PR_BOOL_EXPR_RE.match(
        raw.strip()
    ), f"expected boolean or `github.event_name == 'pull_request'` expression, got {raw!r}"
    return event_name == "pull_request"


#: The unit job's SECOND pytest invocation, by step id: the serial run of the six
#: controls (see ``SERIAL_CONTROLS`` in ci.yml). Audited by name, not ignored — a
#: third pytest step, or this one under another id, fails ``_pytest_steps``.
SERIAL_STEP_ID = "serial_controls"
ORDINARY_STEP_ID = "shard_pytest"
#: tui-e2e's own pair. The Darwin evidence step is there because the sharded unit
#: job is ubuntu-only: the macOS leg is the only place a group census's treatment
#: of an unreaped zombie leader can be measured, and an unnamed extra pytest
#: invocation is exactly what this audit exists to refuse.
E2E_STEP_ID = "e2e_shard_pytest"
DARWIN_STEP_ID = "darwin_pin"


def _pytest_steps(job: str) -> list[dict[str, Any]]:
    """Every step of `job` that invokes pytest, with the job's allowance enforced.

    One step for every job but the two audited pairs: the unit job's ordinary shard
    run (`shard_pytest`) and serial controls (`serial_controls`), and tui-e2e's
    partitioned e2e run (`e2e_shard_pytest`) and Darwin evidence step
    (`darwin_pin`). The old rule ("exactly one pytest step") would reject either
    addition, and relaxing it to "at least one" would let an arbitrary extra
    command ride along unaudited; naming the ids keeps both honest.
    """
    steps = [s for s in _steps(job) if "pytest" in (s.get("run") or "")]
    if job == "test":
        ids = [s.get("id") for s in steps]
        assert ids == [ORDINARY_STEP_ID, SERIAL_STEP_ID], (
            f"{job} must run exactly its two audited pytest steps "
            f"({ORDINARY_STEP_ID}, {SERIAL_STEP_ID}) in that order, got {ids}"
        )
    elif job == "tui-e2e":
        ids = [s.get("id") for s in steps]
        assert ids == [E2E_STEP_ID, DARWIN_STEP_ID], (
            f"{job} must run exactly its two audited pytest steps "
            f"({E2E_STEP_ID}, {DARWIN_STEP_ID}) in that order, got {ids}"
        )
    else:
        assert len(steps) == 1, f"{job} must have exactly one pytest step, got {len(steps)}"
    return steps


def _run_step(job: str) -> str:
    """The `run:` body of `job`'s step that runs its SHARD of the tests.

    Found by the `pytest` invocation rather than by step name, for the same
    reason `_shard_step_run` is: the assertions built on it are about what the
    step EXECUTES (does it run the partitioned list, does it keep `-n0`), and a
    renamed step must not be able to detach them. For the unit job this is the
    ordinary run; the serial controls have their own audit below.
    """
    return _pytest_steps(job)[0]["run"]


def _scope() -> Any:
    """The classifier module under test.

    Imported rather than re-implemented: every predicate assertion below drives
    the module's own `classify()`, so a change to a predicate fails a test
    instead of silently re-defining the contract in this file.
    """
    assert ci_scope is not None
    return ci_scope


def _strip_cost_gate_clauses(scope: Any, expression: str) -> str:
    """Remove each declared cost gate's exact `ok == 'true'` clause from an `if:`."""
    for gate in scope.COST_GATES:
        expression = expression.replace(f"needs.{gate}.outputs.ok == 'true'", "")
    return expression
