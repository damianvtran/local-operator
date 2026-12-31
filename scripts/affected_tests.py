#!/usr/bin/env python3
"""Map a diff to the unit tests it affects, run them, and print PR evidence.

WHY THIS EXISTS
---------------
Pull-request CI used to run the whole unit suite (six shards, ~25 min each, 89%
of the workflow's runner time) on every push, and the job queue it created was
the slowest part of every review cycle (median 15.6 min, p90 77 min of waiting
before a job even started; measured 2026-10-24..11-07). The unit suite now runs
on `main` only (`.github/workflows/full-suite.yml`, post-merge and nightly), and
a PR carries TARGETED local evidence instead: the agent runs the tests its diff
can reach and pastes the command and result under `## Targeted test evidence`.

This module is the "which tests" half of that bargain. It is deliberately
SIMPLE and EXPLAINABLE, not complete:

* the changed test files themselves;
* `test_<stem>*.py` for every changed module `<stem>`, in the mirroring
  `tests/unit/<pkg>` directory (or below/above it, never `tests/unit`
  tree-wide), and `test_<pkg>_<stem>*.py` anywhere;
* tests that DIRECTLY import a changed module (depth 1 — not the transitive
  closure: through hub modules that closure is most of the tree, which is the
  whole-tree run this replaces);
* a changed `conftest.py` selects its own directory;
* a path none of those place selects the nearest `tests/unit/<subdir>` that
  mirrors its package directory — NEVER `tests/unit` itself; a path with no
  such directory is reported as unplaced and selects nothing extra;
* TREE-SCAN guards: tests that scan (`rglob("*.py")`, `os.walk`) a directory a
  changed `local_operator/`, `scripts/` or `tests/` path is under, detected
  from their AST, not listed (see "tree-scan guards" below);
* always `GUARD_TESTS`, the tree-wide ratchets that PR CI also runs.

What it is NOT: `scripts/ci_scope.py`'s scoped `test` job, which proves a
selection complete over the full parse graph and falls back to the whole tree
whenever it cannot. That proof is the right tool for an authoritative gate and
the wrong one here — on this tree it almost always falls back, and its graph
build alone exceeded 300 s under fleet load (measured 2026-11-07). Completeness
now comes from the `main` full-suite run, which files an issue when red; this
helper's job is a fast, judged first pass whose reasoning is printed per test,
so the agent can widen or narrow it deliberately.

A LARGE SELECTION IS KEPT, NOT REPLACED. Above `WARN_SELECTION_FILES` the
helper prints a warning that the agent should narrow it by judgement, and still
runs exactly what it selected. A silent whole-tree fallback is the behaviour
this replaces.

Stdlib only, like `ci_scope.py`, so a broken dependency set can never decide
what runs. It reuses `ci_scope`'s git helpers (merge base, both sides of a
rename, untracked files) so the two tools agree about what "the diff" is.

Usage:
    .venv/bin/python scripts/affected_tests.py                 # list, base = merge-base origin/main
    .venv/bin/python scripts/affected_tests.py --since <rev>   # another base
    .venv/bin/python scripts/affected_tests.py path/a.py ...   # explicit paths, no git
    .venv/bin/python scripts/affected_tests.py --run           # run through run_bounded.py
    .venv/bin/python scripts/affected_tests.py --evidence      # run + markdown for the PR
    .venv/bin/python scripts/affected_tests.py --guards        # the guard list, one per line
    .venv/bin/python scripts/affected_tests.py --evidence --workers 2  # explicit xdist width
    .venv/bin/python scripts/affected_tests.py --evidence --chunk      # one pytest per target
    make test-affected                                         # == --evidence
    make test-affected HEAVY=0                                 # == --no-heavy-run

--run/--evidence go under `lop services heavy run` by default (the node's
heavy-job slot and a scope MemoryMax equal to the memory budget); see "the
node's heavy-job slot" below for which `lop`, nesting and every fallback.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import fnmatch
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable, Mapping, NamedTuple, Sequence

# Imported as `scripts.affected_tests` (tests) or run as a script, whose own
# directory is then `sys.path[0]`; no sys.path mutation either way.
if __package__:
    from . import ci_scope
else:  # pragma: no cover - exercised by the subprocess tests
    import ci_scope

#: THE GUARD LIST — the one place it is spelled. `ci.yml`'s `guards` job runs
#: `--guards`, this helper appends it to every selection, and
#: `tests/unit/test_ci_hygiene.py` asserts the job reads it from here.
#:
#: Membership rule: a test that scans the WHOLE tree (or a workflow/packaging
#: manifest) for a forbidden shape, so a change ANYWHERE can break it and no
#: path-based selection would pick it. These are the regressions targeted local
#: runs miss by construction — measured in the 2026-11 flaky sweep, PR CI's
#: full suite caught undeclared mutating calls only through
#: `test_sync_copy_set.py` and `test_no_session_deletion.py`. Behavioural tests
#: of one module do not belong here, however important: the diff selects them.
#:
#: Local wall time for the whole list (984 tests), measured 2026-11-07 on this
#: 14-core host under load average 110-260, isolated HOME, through
#: run_bounded: n=3, 158 / 114 / 99 s, median 114 s, max 158 s. CI's `guards`
#: job is sized from that (see its `timeout-minutes`). Keep the list fast: a
#: large behavioural file joins as its inventory NODES, not whole.
GUARD_TESTS: tuple[str, ...] = (
    # CI/workflow structure, including the release-safety jobs it pins (split
    # across three files so `guards` parallelises them cleanly under loadfile).
    "tests/unit/test_ci_hygiene.py",
    "tests/unit/test_ci_hygiene_workflows.py",
    "tests/unit/test_ci_hygiene_gates.py",
    "tests/unit/test_publish_workflow.py",
    # Startup import-graph ratchets.
    "tests/unit/test_import_graph.py",
    "tests/unit/test_startup_imports.py",
    # Undeclared mutating calls / deletion paths (escapes: 4 of the 7 GUARD).
    "tests/unit/network/test_sync_copy_set.py",
    "tests/unit/session/test_no_session_deletion.py",
    # Tree-wide censuses: transcript probes, cwd producers, env reads,
    # Pydantic annotation shadowing.
    "tests/unit/session/test_transcript_reads_are_archive_aware.py",
    "tests/unit/session/runtime/test_cwd_omission_census.py",
    "tests/unit/test_ambient_env_isolation.py",
    "tests/unit/test_pydantic_annotation_shadowing.py",
    "tests/unit/test_no_select_select.py",
    # Names Windows Python lacks (os.fchmod, fcntl, SIGKILL), wherever they are.
    "tests/unit/test_windows_posix_calls.py",
    # Shipping contracts: package-data globs cover the files a wheel needs.
    "tests/unit/i18n/test_package_data.py",
    "tests/unit/skills/test_builtin_package_data.py",
    "tests/unit/mobile/test_web_package_data.py",
    # i18n catalogue snapshots, non-translatable-sink counts, ledger shards
    # (escapes: #3449, feat/i18n-relay-hi-catalogues).
    "tests/unit/i18n/test_catalogues.py",
    # Admission checks every manifest locale, even absent namespace/locale files;
    # runtime fallback is intentional, but must not defer debt to the full gate.
    "tests/unit/i18n/test_language_manifest.py",
    "tests/unit/i18n/test_non_translatable_sinks.py",
    "tests/unit/i18n/test_ledger_shards.py",
    # Tree-wide deferred-namespace reference & render-wrapper census
    # (escape: #4864 added wire_settings_default in session/session.py).
    "tests/unit/i18n/test_deferred_references.py",
    # Inventory NODES inside large behavioural files — the whole files are
    # Textual-pilot heavy, so only the registry/field-count pins ride along.
    # Slash registry + argument-mode inventory (escape: /sound).
    "tests/unit/tui/test_approvals_ux.py::test_the_registry_states_which_commands_offer_values",
    "tests/unit/tui/test_command_picker.py::test_bare_slash_suggests_the_full_registry_in_order",
    # Viewer-protocol member inventory (escape: viewer_only 75 -> 76).
    "tests/unit/session/test_viewer_protocol.py"
    "::test_the_viewer_protocol_covers_what_only_the_facade_has",
    "tests/unit/session/test_viewer_protocol.py"
    "::test_the_quoted_isinstance_member_count_is_still_true",
    # GATE R3-HASH tripwire: a tree-wide AST scan, so ANY module that starts
    # wiring the responder runner fails it -- exactly the "change anywhere"
    # shape this list exists for. Its parametrised negative control rides
    # along so the guard cannot silently become a probe that cannot fail.
    "tests/unit/team_bridge/test_responders.py"
    "::test_nothing_wires_the_responder_runner_before_gate_r3_hash",
    "tests/unit/team_bridge/test_responders.py::test_the_gate_r3_hash_tripwire_fires",
    # GATE S17-UID (PR #4549 security round 2), PERMANENT until its own removal
    # condition holds: a seatbelt jail under the operator's uid exposes every
    # same-uid process's argv and environment (KERN_PROCARGS2, measured, not
    # closable in the profile). Remove these two only in the PR that runs
    # responder children under a distinct uid AND adds the macOS kernel test
    # proving a jailed child reads no canary from an operator-uid non-platform
    # process, with its own security round. Removing GATE R3-HASH, or the
    # TEMPORARY whole-file entry below, does not lift this gate.
    "tests/unit/team_bridge/test_responders.py"
    "::test_nothing_uses_the_responder_jail_before_gate_s17_uid",
    "tests/unit/team_bridge/test_responders.py::test_the_gate_s17_uid_tripwire_fires",
    # TEMPORARY, behavioural (an exception to the membership rule above, ~12 s
    # measured on a Linux node): the responder jail/credential/materializer
    # pins for an UNWIRED security boundary (PR #4549, QA r1 Q-1). Nothing
    # imports these modules yet, so no PR but their own would select them, and
    # PR CI runs only this list. Slice C2 wires them and removes this entry.
    # The macOS kernel cases skip here (Linux); real-path probes cover them.
    "tests/unit/team_bridge/test_responder_jail.py",
)

#: Above this many selected FILES the helper warns (and still runs them all).
#: 150 is ~7% of the 2,179 files under tests/unit on 2026-11-07: past that the
#: selection has stopped being "the tests this change touches" and is usually a
#: hub module's importer fan-out, which judgement should narrow.
WARN_SELECTION_FILES = 150

#: The unit tree this helper selects from. e2e is a separate, opt-in stage.
UNIT_ROOT = "tests/unit"

#: INFRA paths: a change here alters isolation, ordering, bounding or test
#: selection for EVERY test, so no targeted selection is evidence for it and a
#: local whole-tree run is what this helper exists to avoid. The helper prints
#: a `WIDE:` directive to dispatch full-suite.yml on the branch instead. The
#: escaped-regression analysis (35 red PR runs, 2026-11) found isolation
#: breaks from exactly these files that no import/name selection reached.
#: Exact paths; `conftest.py` anywhere under tests/ is matched by name below.
INFRA_PATHS: frozenset[str] = frozenset(
    {
        "conftest.py",
        "scripts/run_bounded.py",
        "scripts/ci_scope.py",
        # Root-conftest-loaded and `-p`-loaded pytest plugins.
        "tests/ci_order_owned_first.py",
        "tests/ci_test_cache.py",
        "scripts/test_cache.py",
        "tests/shard_memory_dump.py",
        "tests/shard_stall_watchdog.py",
        "tests/tree_identity.py",
    }
)

#: Basenames too generic to grep for (they would select most of the tree).
_GENERIC_BASENAMES = frozenset({"__init__.py", "conftest.py", "__main__.py", "README.md"})

#: The `base` sentinel for explicit positional paths (no diff range).
EXPLICIT = "explicit"

#: run_bounded's bound for `--run`, seconds. Generous on purpose — a bound that
#: fires on a legitimately slow, loaded host is a false red — and overridable.
DEFAULT_TIMEOUT = 3600

#: WORKER CAP for `--run`/`--evidence`. The repo's addopts say `-n auto`, and
#: even through conftest's `pytest_xdist_auto_num_workers` cap (2..8) that is
#: too wide for a targeted run on this shared host: measured 2026-11-08, a
#: 12-file docs/seed diff selected 109 targets, launched xdist on a 14-core /
#: 36 GB machine, and the machine memory guard SIGKILLed the run four times at
#: 1.1-2.0 GB per process group, so no targeted evidence could be produced at
#: all. A targeted selection is small by construction, so a narrow pool loses
#: little wall time and keeps the group under the guard. An explicit `-n N`
#: on the command line overrides addopts' `-n auto` (pytest takes the last).
MAX_DEFAULT_WORKERS = 4
#: At or below this many targets xdist's worker start-up costs more than it
#: buys, and `-n0` is also the cheapest memory shape: run in-process.
SERIAL_TARGETS = 3
#: Per-session override, same precedence slot as `--workers` but below it, so a
#: memory-starved agent can pin the width once (`LOP_AFFECTED_WORKERS=0`)
#: without threading a flag through `make test-affected`.
WORKERS_ENV = "LOP_AFFECTED_WORKERS"

# --- the memory budget -------------------------------------------------------
#
# WHY: #5008's `make test-affected` ran 239 targets from a bash call with
# memory_mb=0, so run_bounded inherited budget 0 ("guard off"), the cap above
# allowed `-n 4`, and the 6000M systemd scope was OOM-killed at ~81% (rc 143)
# with nothing recorded. A launch with no usable budget now gets a default from
# the cgroup it actually runs in, passed down as `--memory-mb`, and the width
# is sized from the same number. run_bounded's own rules stand unchanged: a
# positive inherited budget can only be tightened (never raised or disabled
# here), and an explicit `--memory-mb` (incl. 0) is the caller's choice and is
# passed through untouched. An inherited 0 is the outer bash call's ambient
# setting, not a choice made for this run, so it gets the default like a
# missing one; `--memory-mb 0` (MEMORY_MB=0) is the way to opt out.

#: run_bounded's inherited-budget variable (local_operator.memory_guard's
#: RESOLVED_MEMORY_MB_ENV, spelled here: this script is stdlib-only).
RESOLVED_MEMORY_MB_ENV = "LOCAL_OPERATOR_RESOLVED_MEMORY_MB"
#: Per-worker and controller MiB for width sizing. Measured on #5008's 239-target
#: selection (2026-12-09): `-n 3` cohorts of ~120 targets peaked at 2.67-3.96 GB
#: for the whole pytest group (<= ~1.32 GB per worker with the controller's
#: share), and `-n 4` over all 239 exceeded the 6000M scope (> 1.5 GB a
#: worker). 1500 + 500 sits above the measured max, and gives a 6000M scope
#: `-n 3`: floor((5400 - 500) / 1500) with the 90% share below.
PER_WORKER_MB = 1500
CONTROLLER_MB = 500
#: Guard ceilings as a share of the detected limit. The cgroup's memory.max is
#: the kernel's OOM line for the whole scope (this script, run_bounded and page
#: cache included, which the guard does not price), so the guard fires 10%
#: below it and run_bounded reports MEMORY LIMIT EXCEEDED instead of the kernel
#: killing everything. MemAvailable moves with ~25 sessions on the host, so it
#: gets memory_guard's own share (_MEMORY_SHARE = 0.75).
CGROUP_SHARE = 0.9
AVAILABLE_SHARE = 0.75
#: Neither a finite cgroup limit nor /proc/meminfo (macOS, a cgroup v1 host
#: without one): 4 GiB, which sizes `-n 2` and is above the measured `-n 2`
#: peak (~2.6 GB from the cohort shapes above).
FALLBACK_BUDGET_MB = 4096
#: Seams for tests: where the cgroup v2 hierarchy and procfs are read from.
#: In-process tests patch the constants; a test that runs this script as a
#: process sets $LOP_AFFECTED_PROC_ROOT instead. WHY the env seam: the suite
#: now runs inside a `lop-heavy-*` scope by default, and a child script
#: reading the real /proc/self/cgroup would see that outer scope and take the
#: "already inside" branch, so a CLI test of the wrapper would test nothing.
#: Test-only; never set by the Makefile or any runner.
PROC_ROOT_ENV = "LOP_AFFECTED_PROC_ROOT"
PROC_ROOT = Path(os.environ.get(PROC_ROOT_ENV) or "/proc")
CGROUP_ROOT = Path("/sys/fs/cgroup")

_SUMMARY = re.compile(r"(\d+) (passed|failed|error|errors|skipped|xfailed|xpassed|deselected)")


@dataclass
class Selection:
    """What to run and why. `reasons` maps each target to its first reason."""

    paths: tuple[str, ...]
    targets: tuple[str, ...]
    reasons: Mapping[str, str]
    unplaced: tuple[str, ...]
    warnings: tuple[str, ...] = field(default=())
    #: INFRA paths in the diff; non-empty means "dispatch the full suite".
    wide: tuple[str, ...] = field(default=())
    #: Tree-scan guards the diff reached (see `tree_scan_places`), excluding
    #: entries already in `GUARD_TESTS`, so the count is what the rule ADDED to
    #: the always-run list (a scanner also reached by import still counts).
    tree_scans: tuple[str, ...] = field(default=())


def _is_test_file(rel: str) -> bool:
    name = rel.rsplit("/", 1)[-1]
    return (
        rel.startswith("tests/")
        and name.endswith(".py")
        and (name.startswith("test_") or name.endswith("_test.py"))
    )


def _module_of(rel: str) -> str | None:
    """The dotted name a repo `.py` file is imported as, or None."""
    if not rel.endswith(".py"):
        return None
    return ci_scope._module_name(rel)


def _index(
    rel: str, source: str, root: Path | None = None
) -> tuple[frozenset[str], str, frozenset[tuple[str, str]]]:
    """A test's direct imports, string literals and tree scans, from ONE parse.

    `select` walks all ~2,200 unit test files on every call, so the AST parse
    is the bulk of its cost; parsing each file once (not once per index) is
    what keeps a single-path call cheap (review R3/QA Q4 on #3592). `root`
    places `Path(<product module>.__file__)` receivers; without it the scans
    are not computed (empty).
    """
    hinted = root is not None and _may_scan(source, root)
    try:
        tree = ast.parse(source, filename=rel)
    except (SyntaxError, ValueError):
        # See the two helpers: no imports, and raw source as the literals. A
        # scan-shaped file we cannot read fails CLOSED as a scanner of every
        # product root; pytest then reports its syntax error.
        return frozenset(), source, (frozenset({(_ANY_PRODUCT, "*.py")}) if hinted else frozenset())
    scans = tree_scan_places(rel, tree, root) if hinted and root is not None else frozenset()
    return _imported_names(rel, tree), _string_literals(tree), scans


def _imported_names(rel: str, tree: ast.AST) -> frozenset[str]:
    """Dotted names a file imports, DIRECT only.

    `from a.b import c` yields both `a.b` and `a.b.c`, because `c` may be a
    submodule; an over-match there costs one extra test file, an under-match a
    missed one. Relative imports are resolved against the file's package.
    Unparseable files import nothing (the changed-test rule still selects them,
    and pytest reports the syntax error).
    """
    package = ci_scope._package_parts(rel)
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                anchor = package[: len(package) - (node.level - 1)] if node.level > 1 else package
                head = ".".join([*anchor, *([node.module] if node.module else [])])
            else:
                head = node.module or ""
            if head:
                names.add(head)
                names.update(f"{head}.{alias.name}" for alias in node.names if alias.name != "*")
    return frozenset(names)


def _string_literals(tree: ast.AST) -> str:
    """A test's string constants, docstrings excluded, one per line.

    DATA-AS-TEXT matching runs over these, not the raw source: a test that
    READS `AGENTS.md` spells it in a literal (`ROOT / "AGENTS.md"`), while
    155 tests merely cite it in a docstring or comment — measured on this
    branch, where raw-source matching selected 190 files for a four-word
    AGENTS.md edit. Unparseable files fall back to the raw source (over-select).
    """
    docstrings: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                docstrings.add(id(body[0].value))
    return "\n".join(
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in docstrings
    )


def _unit_test_files(root: Path) -> list[str]:
    base = root / UNIT_ROOT
    if not base.is_dir():
        return []
    return sorted(
        p.relative_to(root).as_posix()
        for p in base.rglob("*.py")
        if _is_test_file(p.relative_to(root).as_posix())
    )


def is_infra(rel: str) -> bool:
    """Whether `rel` is an INFRA path (see `INFRA_PATHS`)."""
    return rel in INFRA_PATHS or (rel.startswith("tests/") and rel.endswith("/conftest.py"))


def _mirror_parts(rel: str) -> tuple[str, ...]:
    """`rel`'s directory as the `tests/unit/<...>` path that would mirror it.

    `local_operator/tunnels/cli.py` -> (`tunnels`,); `local_operator/cli.py`
    -> (); `tests/unit/pkg/helpers.py` -> (`pkg`,); `scripts/x.py` ->
    (`scripts`,). Shared by the name rule and `_nearest_test_dir`.
    """
    parts = rel.split("/")[:-1]
    if parts and parts[0] in ("local_operator", "tests"):
        parts = parts[1:]
        if parts and parts[0] == "unit":
            parts = parts[1:]
    return tuple(parts)


def _in_mirror_scope(test: str, pkg: tuple[str, ...]) -> bool:
    """Whether `test` sits in `tests/unit/<pkg>`, below it, or in an ancestor
    short of `tests/unit`; for `pkg == ()`, in `tests/unit` itself only."""
    test_dir = tuple(test.split("/")[2:-1])  # below `tests/unit`
    if not pkg:
        return not test_dir
    return test_dir[: len(pkg)] == pkg or (bool(test_dir) and pkg[: len(test_dir)] == test_dir)


def _named_after(test: str, pkg: tuple[str, ...], stem: str) -> bool:
    """Whether `test` is named for module `stem` of mirrored package `pkg`.

    SCOPED, not tree-wide (review R1/QA Q1 on #3592): `test_<stem>*.py`
    counts only where it can be about THIS module, i.e. in the mirroring
    directory `tests/unit/<pkg>`, below it, or in one of its ancestors short
    of `tests/unit` itself. A top-level module (`pkg == ()`) mirrors
    `tests/unit` and matches only that directory's own files. Elsewhere a
    test must carry the package in its name, `test_<pkg[-1]>_<stem>*.py`.
    Without the scope a generic stem pulled every same-named test in the
    tree: `tunnels/cli.py` selected 42 `i18n/test_cli_*` files and
    `team_bridge/store.py` selected `analytics/test_store.py`.
    """
    name = test.rsplit("/", 1)[-1]
    prefixes = [f"test_{stem}"] if _in_mirror_scope(test, pkg) else []
    if pkg:
        prefixes.append(f"test_{pkg[-1]}_{stem}")
    return any(
        name.startswith(prefix) and (len(name) == len(prefix) + 3 or name[len(prefix)] in "_.")
        for prefix in prefixes
    )


def _shared_basenames(root: Path) -> frozenset[str]:
    """Basenames that more than one tracked file carries (`GUIDE.md` x33,
    `wire.settings.json` x15 on 2026-11-07). Without git every basename
    counts as shared, which only narrows the bare-basename needle."""
    rc, out, _ = ci_scope._git(["ls-files", "-z"], cwd=root)
    if rc != 0:
        return frozenset({"*"})
    seen: set[str] = set()
    shared: set[str] = set()
    for path in out.split("\0"):
        name = path.rsplit("/", 1)[-1]
        (shared if name in seen else seen).add(name)
    return frozenset(shared)


def _text_needles(rel: str, *, shared_basename: bool = True) -> tuple[re.Pattern[str], ...]:
    """What a test that reads `rel` AS DATA would spell in its string literals.

    * The repo-relative path, always. For a `.py` file the dotted module name
      too (`importlib.import_module("local_operator.x")`, `monkeypatch.setattr
      ("local_operator.x.f", ...)`). A `.py` file gets NO bare-basename needle:
      the import rule covers its real readers, and `cli.py`/`store.py` occur in
      unrelated literals (`"local_operator/cli.py"` matched `tunnels/cli.py`;
      review R1/QA Q1 on #3592).
    * A non-Python file's basename unless generic. Bare when no other tracked
      file shares it; when one does (`shared_basename`), only after its own
      parent directory or after an ancestor plus a glob
      (`glob("guides/*/GUIDE.md")` for `local_operator/guides/x/GUIDE.md`),
      because `en/wire.settings.json` in a catalogue test is not a reader of
      `i18n/audit-history/hi/wire.settings.json` (QA Q2 on #3592).
    * A non-Python file's parent directory as a PATH SEGMENT, only inside a
      path-shaped literal: `/`-bounded within a literal that contains a `/`
      (`f"local_operator/agent_seeds/{name}.md"`). Never a bare word: the
      parent of `i18n/audit-history/hi/x.json` is `hi`, and `"hi"` is a test
      message in ~200 files (QA Q2 on #3592). The segment needs a path
      segment before it or a `/` after it, so the slash command `"/hi"` is
      not a path. One exception, a WHOLE literal naming the parent when its
      name is a compound identifier (contains `_` or `-`): `tmp_path /
      "agent_seeds"` is how test_agent_profiles.py spells the seeds it copies,
      `... / "guides" / "team-bridge"` how test_setup_cli.py reaches its
      guide, and a compound name is never an English word in a test message.
    """
    needles = [re.compile(re.escape(rel))]
    module = _module_of(rel)
    if module:
        needles.append(re.compile(r"(?<![\w.])" + re.escape(module) + r"(?![\w])"))
        return tuple(needles)
    parts = rel.split("/")
    name = parts[-1]
    if name not in _GENERIC_BASENAMES:
        bare = r"(?<![\w.-])" + re.escape(name) + r"(?![\w-])"
        if not shared_basename:
            needles.append(re.compile(bare))
        elif len(parts) >= 3:
            # Its own parent (`team-bridge/GUIDE.md`), or an ancestor and a
            # glob (`guides/*/GUIDE.md`, `audit-history/**/x.json`). Another
            # sibling's path (`/guides/browser/GUIDE.md`) is not a reader.
            parent = re.escape(parts[-2])
            dirs = "|".join(re.escape(d) for d in parts[1:-1])
            needles.append(
                re.compile(
                    rf"(?:^|/){parent}/{bare}|(?:^|/)(?:{dirs})/[^\n]*\*[^\n]*{bare}",
                    re.MULTILINE,
                )
            )
    if len(parts) >= 3:
        # Over string LITERALS (see `_string_literals`), one per line, so `^`
        # and `$` bound one literal and the required `/` sits inside it.
        segment = re.escape(parts[-2])
        needles.append(
            re.compile(
                rf"(?:^|/){segment}/|[^/\s]/{segment}(?=$|/)",
                re.MULTILINE,
            )
        )
        if re.search(r"[_-]", parts[-2]):
            needles.append(re.compile(rf"^{segment}$", re.MULTILINE))
    return tuple(needles)


def _nearest_test_dir(root: Path, rel: str) -> str | None:
    """The deepest `tests/unit/<pkg path>` mirroring `rel`'s directory.

    `local_operator/tui/styles/app.tcss` -> `tests/unit/tui/styles` if it
    exists, else `tests/unit/tui`. Stops BEFORE `tests/unit` itself: that would
    be the whole tree, which this helper never selects implicitly.
    """
    parts = _mirror_parts(rel)
    while parts:
        candidate = root / UNIT_ROOT / Path(*parts)
        if candidate.is_dir() and next(candidate.rglob("test_*.py"), None) is not None:
            return candidate.relative_to(root).as_posix()
        parts = parts[:-1]
    return None


# --- tree-scan guards --------------------------------------------------------
#
# WHY: a test that SCANS a product root (`(ROOT / "local_operator").rglob("*.py")`,
# `os.walk(scripts)`) and asserts a shape over every file it finds is broken by
# a change to ANY file under that root, yet it imports none of them and names
# none of them, so the import, name and data-as-text rules never select it. Two
# merge gates went red on exactly that after a green `make test-affected`:
# `tests/unit/test_notification_isolation.py` on #5024 (a `scripts/` change) and
# `tests/unit/network/test_reason_surfaces.py` on #5026 (a `tools/builtin.py`
# change). A static list of scanners (the interim workaround had 44) misses the
# next one silently, so scanners are DETECTED: every unit test file that spells
# a scan API is parsed (`select` already parses all of them) and each scan's
# directory is evaluated to a repo-relative place. A changed path under a place
# selects the scanner, narrowed to the place the scan really reads
# (`Path(keychain.__file__).parent` reads `local_operator/operator/` only).
#
# The scan's file-name pattern narrows it too: `glob("*/record.json")` under a
# place is not selected by a `.py` change there.
#
# FAILS CLOSED: a PYTHON scan whose directory cannot be evaluated (a fixture
# argument, a helper's constant) reads "every product root". A scan is a Python
# scan when its pattern asks for `*.py`, when it is `pkgutil.walk_packages` /
# `iter_modules`, or when its function spells a `.py` literal (directly or
# through a string constant in the same file: `PY = ".py"`, `f"*{PY}"`) or
# imports what it finds (`import_module`), or when a caller of that function
# in the SAME file does (`_files(root)` walks, the test filters `.py`):
# `rglob("*")` + `p.suffix == ".py"` reads Python whatever its pattern says,
# so its `*` counts as `*.py` there, and its other patterns (`*.md` beside
# `*.py`) are kept too.
#
# A scan inside a helper the test IMPORTS from `scripts/` or `tests/` is read with
# the arguments of that call (`imported_scans`). The merge gate selects by this
# rule too, through `tree_scan_tests`: until 2026-12-23 it had only its own
# import and mirror rules, so a guard detected here still did not run there.
#
# STILL UNSEEN: a tree read through `git ls-files` or a subprocess, a helper's
# helper, a `.py` filter in an IMPORTED predicate (`keep(n)` from a
# helper module), in an imported constant (`from helpers import PY`), in a
# caller in ANOTHER file, in a same-file pytest FIXTURE consumer (the test
# that takes `files` as an argument is no call of the fixture), in a METHOD
# caller (`self._files(root)`: only bare-name calls are followed), or in a
# caller more than `_SCAN_HOPS` calls up. Such a walk of an unresolved
# root with an open pattern (`rglob("*")`) is a non-Python scan to the
# detector and is dropped below. Failing all of them closed would select 179
# mostly tmp-tree walking files (415 walks, 2026-12-10) on every product diff,
# so instead `test_the_unseen_walks_in_tests_unit_are_pinned` pins how many
# such walks tests/unit holds: a new one fails it, and someone checks whether
# it scans product code. A NON-Python scan
# (`iterdir()`, `rglob("*.json")`) of an unresolved directory is dropped: most
# of the ~480 unit test files that call a scan API walk pytest's tmp trees that
# way, and selecting them all on every diff would be the whole-tree run this
# helper replaces. Roots the evaluator can show lie outside the repository
# (tmp fixtures, absolute literals, `Path.home()`, `pw_dir`, an environment
# variable without a product default) are dropped as such.
#
# A ratchet in `tests/unit/scripts/test_affected_tests_tree_scan.py` runs
# `tree_scan_audit` over every unit test: each Python scan CALL (not file) that
# the detector neither places in the product nor shows to lie outside the
# repository is flagged, unless it is reviewed into that test's list.
#
# Cost, measured 2026-12-10 on this host over all 2,827 unit test files: the
# parse `select` already did takes ~28 s, the scan evaluation adds ~3.5 s.

#: The roots a tree-scan guard is selected for. `tests` is one because a guard
#: may read or COUNT the test tree: #5680 merged green and left `main` red on
#: `scripts/test_affected_tests_tree_scan.py`, whose pinned count its test change
#: moved. A docs-only change selects no scanner.
TREE_SCAN_ROOTS: tuple[str, ...] = ("local_operator", "scripts", "tests")
#: Changed paths that reach every scanner: the root conftests load into
#: every test (they are WIDE too).
_TREE_SCAN_ALL_TRIGGERS = frozenset(
    {"conftest.py", "tests/conftest.py", f"{UNIT_ROOT}/conftest.py"}
)
#: The scan APIs, by call name. The pre-filter and the AST pass share it.
_SCAN_CALLS = frozenset(
    {"rglob", "glob", "iglob", "walk", "listdir", "scandir", "iterdir"}
    | {"walk_packages", "iter_modules"}
)
#: `pkgutil`'s module walkers: they read Python modules whatever else is there.
_MODULE_WALKS = frozenset({"walk_packages", "iter_modules"})
#: Calls that import what a scan found: its scan reads Python (`.py`) files.
_IMPORTS_FOUND = frozenset(
    {"import_module", "__import__", "spec_from_file_location", "run_path"} | _MODULE_WALKS
)
_TREE_SCAN_HINT = re.compile(r"\b(?:" + "|".join(sorted(_SCAN_CALLS)) + r")\(")
#: Pytest's temporary-directory fixtures: a scan of one reads the test's own
#: scratch tree, never the product.
_TMP_FIXTURES = frozenset({"tmp_path", "tmpdir", "tmp_path_factory", "tmpdir_factory"})
#: Path constructors: the place is their arguments joined.
_PATH_TYPES = frozenset({"Path", "PurePath", "PosixPath", "PurePosixPath"})
#: Calls whose result is a path at (or under) their FIRST argument.
_PATH_PASSTHROUGH = frozenset(
    {"sorted", "list", "tuple", "set", "frozenset", "reversed", "iter", "str", "fspath"}
    | {"abspath", "realpath", "normpath", "expanduser", "next"}
)
#: Methods whose result is a path at (or under) their receiver.
_PATH_METHODS = frozenset({"resolve", "absolute", "expanduser", "rglob", "glob", "iterdir", "walk"})
#: Name/call hops while evaluating one scan directory. A cycle (`A = B; B = A`)
#: or a longer chain evaluates to UNRESOLVED, which fails closed. Measured over
#: tests/unit on 2026-12-10: the detected places at 8 equal those at 16, and at
#: 4 they already differ, so 8 is the smallest setting above the observed need.
_SCAN_HOPS = 8
#: Most strings one `f"..."` / `+` fold may stand for. Each part multiplies
#: the alternatives (a name re-bound 6 times, doubled three times, is 6**8
#: strings: past 1 GiB), so a larger product is unread: the scan's pattern
#: falls back to `*`, which fails closed. Measured over tests/unit on
#: 2026-12-10: the largest fold any scan pattern or `.py` check makes is 1.
_FOLD_LIMIT = 64
#: Places the evaluator returns besides a repo-relative path ("." is the root).
_UNRESOLVED = "?"  # could not evaluate
_OUTSIDE = "!"  # outside the repository: a tmp dir, an absolute literal
#: A scanner of every product root: an unresolved `*.py` scan.
_ANY_PRODUCT = "*"


class _Scan(NamedTuple):
    """One scan call: its line, API, places, the file-name patterns it keeps,
    and whether it reads Python (see the section comment)."""

    line: int
    api: str
    #: `(places, name_glob)` per pattern: `glob("a/*.json")` and
    #: `glob("b/*.py")` in one loop keep each pattern with its own directory.
    entries: tuple[tuple[frozenset[str], str], ...]
    python: bool


def _python_pattern(pattern: str) -> bool:
    """Whether a glob pattern asks for Python files (`*.py`, `**/test_*.py`)."""
    return pattern.split("/")[-1].endswith(".py")


def _literal_place(value: str) -> str:
    """A path literal as a place: glob components (and what follows) dropped."""
    if value.startswith(("/", "~")):
        return _OUTSIDE
    if value in ("", "."):
        # The cwd, not a repository path (`def scandir(self, path=".")`).
        return _UNRESOLVED
    kept: list[str] = []
    for part in value.split("/"):
        if any(c in part for c in "*?[") or part.endswith(".py"):
            break
        if part not in ("", "."):
            kept.append(part)
    # A `..` stays RAW: as a join component (`os.path.join(here, "..", "scripts")`)
    # it climbs from the left side, which only `_join_places` knows.
    return "/".join(kept) if ".." in kept else _normalise_place("/".join(kept))


def _normalise_place(place: str) -> str:
    parts: list[str] = []
    for part in place.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            if not parts:
                return _OUTSIDE
            parts.pop()
        else:
            parts.append(part)
    return "/".join(parts) or "."


def _join_places(left: set[str], right: set[str]) -> set[str]:
    out: set[str] = set()
    for a in left:
        for b in right:
            if a in (_OUTSIDE, _UNRESOLVED) or b == _OUTSIDE:
                out.add(_OUTSIDE if b == _OUTSIDE else a)
            elif b == _UNRESOLVED:
                # `ROOT / name`: somewhere under ROOT, which a prefix still bounds.
                out.add(a)
            else:
                out.add(_normalise_place(f"{a}/{b}"))
    return out


def _parent_place(place: str) -> str:
    if place in (_OUTSIDE, _UNRESOLVED):
        return place
    place = _normalise_place(place)
    if place in (".", _OUTSIDE):
        return _OUTSIDE
    return place.rsplit("/", 1)[0] if "/" in place else "."


class _TreeScans:
    """The directories one test file's scans read, as repo-relative places.

    WHY its own evaluator, not `ci_scope._scan_directory`: that one maps each
    name to its FIRST binding in the whole file, so `root = ROOT / "tests"` in
    one function and `root = ROOT / "local_operator"` in the next places the
    second scan in `tests/`, a silent miss, the one outcome this rule exists to
    prevent. Here a name resolves through its own scope chain (function,
    enclosing functions, module) and EVERY binding counts (an over-approximation),
    parameters through their default, every call site in the file, or the
    same-file pytest fixture of that name. It also evaluates
    `Path(<product module>.__file__)`, how `network/test_reason_surfaces.py` (#5026)
    spells `local_operator/`, which `ci_scope` leaves unplaced.
    """

    def __init__(self, rel: str, tree: ast.Module, root: Path) -> None:
        self.rel = rel
        self.tree = tree
        self.root = root
        #: node -> its innermost function/lambda (or the module), and each
        #: function -> the scope it is defined in: the scope chain `_scopes`
        #: walks, recorded in the ONE pass below (a parent map plus separate
        #: walks cost ~3x on the 480 test files that call a scan API).
        self.scope_of: dict[ast.AST, ast.AST] = {}
        self.enclosing: dict[ast.AST, ast.AST] = {}
        self.scan_calls: list[ast.Call] = []
        self.functions: dict[str, list[ast.FunctionDef | ast.AsyncFunctionDef]] = {}
        self.calls: dict[str, list[ast.Call]] = {}
        #: (function, parameter) -> the places an IMPORTING file passes for it,
        #: set only while `imported_scans` reads that function's scans.
        self.bound: dict[tuple[str, str], set[str]] = {}
        #: Name -> how often it is READ (call targets included).
        self.loads: dict[str, int] = {}
        #: A name bound to a PRODUCT import -> its dotted name (`t` for
        #: `from local_operator import tools as t` -> `local_operator.tools`).
        self.modules: dict[str, str] = {}
        #: Names bound to a pathlib path type (`from pathlib import Path as _Path`).
        self.path_types: set[str] = set(_PATH_TYPES)
        #: A bare name -> the module it was imported from (`from os import
        #: walk` -> `os`): tells a bare `walk(` from `ast.walk`.
        self.imported_from: dict[str, str] = {}
        #: scope -> name -> bound values; built once per scope, because a big
        #: test module answers many lookups and each would rescan it.
        self._scope_bindings: dict[ast.AST, dict[str, list[ast.expr]]] = {}
        #: The bound values that are a loop's iterable (`for x in VALUE`): the
        #: name is an ELEMENT of it, not the value itself (`_sequence`).
        self._loop_iters: set[ast.expr] = set()
        self._python_scopes: dict[ast.AST, bool] = {}
        stack: list[tuple[ast.AST, ast.AST]] = [(tree, tree)]
        while stack:
            parent, scope = stack.pop()
            for node in ast.iter_child_nodes(parent):
                self.scope_of[node] = scope
                inner = scope
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                    self.enclosing[node] = scope
                    inner = node
                stack.append((node, inner))
                self._note(node)

    def _note(self, node: ast.AST) -> None:
        """Index one node: functions, call sites, scan calls, imports."""
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            self.functions.setdefault(node.name, []).append(node)
        elif isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load):
                self.loads[node.id] = self.loads.get(node.id, 0) + 1
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                self.calls.setdefault(node.func.id, []).append(node)
            if _scan_api(node) is not None:
                self.scan_calls.append(node)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in TREE_SCAN_ROOTS:
                    dotted = alias.name if alias.asname else top
                    self.modules[alias.asname or top] = dotted
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for alias in node.names:
                self.imported_from[alias.asname or alias.name] = node.module
            if node.module.split(".")[0] in TREE_SCAN_ROOTS:
                for alias in node.names:
                    dotted = f"{node.module}.{alias.name}"
                    self.modules[alias.asname or alias.name] = dotted
            elif node.module == "pathlib":
                self.path_types.update(
                    alias.asname or alias.name for alias in node.names if alias.name in _PATH_TYPES
                )

    def _module_file(self, dotted: str, *, package_dir: bool = False) -> str:
        """The file `<dotted>.__file__` names (its directory for `__path__`,
        `package_dir`), or UNRESOLVED when `dotted` is not a module here: an
        imported constant (`PACKAGED_SKILL_ROOT`) is a path the product
        computes, which may lie anywhere."""
        base = dotted.replace(".", "/")
        if (self.root / base / "__init__.py").is_file():
            return base if package_dir else f"{base}/__init__.py"
        if package_dir:
            # A plain module has no `__path__`.
            return _UNRESOLVED
        if (self.root / f"{base}.py").is_file():
            return f"{base}.py"
        return _UNRESOLVED

    def _scopes(self, node: ast.AST) -> list[ast.AST]:
        """`node`'s scopes, innermost first; class bodies are skipped, as in
        Python's own name resolution."""
        # A node the pass never saw (none today) resolves at module scope.
        chain: list[ast.AST] = [self.scope_of.get(node, self.tree)]
        while chain[-1] is not self.tree:
            chain.append(self.enclosing.get(chain[-1], self.tree))
        return chain

    @staticmethod
    def _own(scope: ast.AST) -> Iterable[ast.AST]:
        """The nodes of `scope` itself, not of a function nested in it."""
        stack = list(ast.iter_child_nodes(scope))
        while stack:
            node = stack.pop()
            yield node
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                stack.extend(ast.iter_child_nodes(node))

    def _bindings(self, scope: ast.AST, name: str) -> list[ast.expr]:
        """Every value `name` is bound to in `scope`: assignment, loop, with."""
        table = self._scope_bindings.get(scope)
        if table is None:
            table = {}
            for node in self._own(scope):
                bound: list[tuple[ast.expr, ast.expr]] = []
                if isinstance(node, ast.Assign):
                    bound = [(target, node.value) for target in node.targets]
                elif isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
                    if node.value is not None:
                        bound = [(node.target, node.value)]
                elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
                    bound = [(node.target, node.iter)]
                    self._loop_iters.add(node.iter)
                elif isinstance(node, ast.withitem) and node.optional_vars is not None:
                    bound = [(node.optional_vars, node.context_expr)]
                for target, value in bound:
                    # Unpacking binds every name in the target to (part of)
                    # the value: over-approximated as the whole value.
                    for n in ast.walk(target):
                        if isinstance(n, ast.Name):
                            table.setdefault(n.id, []).append(value)
            self._scope_bindings[scope] = table
        return table.get(name, [])

    def _parameter(self, function: ast.AST, name: str, hops: int) -> set[str] | None:
        """What parameter `name` of `function` can hold, or None when it is not
        one of its parameters: the default, the matching argument at every call
        site in this file, else the same-file fixture of that name."""
        if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            return None
        spec = function.args
        positional = [*spec.posonlyargs, *spec.args]
        names = [a.arg for a in (*positional, *spec.kwonlyargs)]
        if name not in names:
            star = (spec.vararg, spec.kwarg)
            return {_UNRESOLVED} if any(a is not None and a.arg == name for a in star) else None
        if name in _TMP_FIXTURES:
            return {_OUTSIDE}
        given = self.bound.get((getattr(function, "name", ""), name))
        if given is not None:
            return given
        index = names.index(name)
        values: list[ast.expr | None] = []
        if index < len(positional):
            offset = index - (len(positional) - len(spec.defaults))
            if offset >= 0:
                values.append(spec.defaults[offset])
        elif spec.kw_defaults[index - len(positional)] is not None:
            values.append(spec.kw_defaults[index - len(positional)])
        sites = [] if isinstance(function, ast.Lambda) else self.calls.get(function.name, [])
        for call in sites:
            if index < len(positional) and index < len(call.args):
                argument = call.args[index]
                values.append(None if isinstance(argument, ast.Starred) else argument)
            for keyword in call.keywords:
                if keyword.arg in (name, None):
                    values.append(keyword.value if keyword.arg else None)
        out: set[str] = set()
        if not sites and name in self.functions:
            # No caller in this file: pytest fills it, from a fixture that is
            # often defined right here.
            out |= self._returns(name, hops)
        elif not sites or (
            not isinstance(function, ast.Lambda) and self.loads.get(function.name, 0) > len(sites)
        ):
            # No call site, or the function is also passed around (a callback,
            # `map(scan, roots)`): some caller is not visible here.
            out.add(_UNRESOLVED)
        for value in values:
            out |= self.places(value, hops)
        # Empty only when every value is a non-path (`stages=None` never
        # overridden): the parameter then places nothing.
        return out if out or values else {_UNRESOLVED}

    def _returns(self, function: str, hops: int) -> set[str]:
        out: set[str] = set()
        for node in self.functions.get(function, []):
            for inner in self._own(node):
                if isinstance(inner, (ast.Return, ast.Yield)) and inner.value is not None:
                    out |= self.places(inner.value, hops)
        return out or {_UNRESOLVED}

    def places(self, expr: ast.expr | None, hops: int = _SCAN_HOPS) -> set[str]:
        """The places `expr` can denote, over-approximated. `hops` bounds the
        name and call indirections only, never plain expression depth."""
        if expr is None or hops <= 0:
            return {_UNRESOLVED}
        if isinstance(expr, ast.Constant):
            if expr.value is None:
                # `stages=None`: not a path, so it places nothing.
                return set()
            return {_literal_place(expr.value)} if isinstance(expr.value, str) else {_UNRESOLVED}
        if isinstance(expr, ast.JoinedStr):
            # An f-string: its leading literal is a prefix of the real path.
            head = expr.values[0] if expr.values else None
            if isinstance(head, ast.Constant) and isinstance(head.value, str):
                prefix = head.value.rsplit("/", 1)[0] if "/" in head.value else ""
                return {_literal_place(prefix)} if prefix else {_UNRESOLVED}
            if isinstance(head, ast.FormattedValue):
                return self.places(head.value, hops)
            return {_UNRESOLVED}
        if isinstance(expr, ast.Name):
            return self._name(expr, hops - 1)
        if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
            out: set[str] = set()
            for element in expr.elts:
                out |= self.places(element, hops)
            return out or {_UNRESOLVED}
        if isinstance(expr, ast.Starred):
            return self.places(expr.value, hops)
        if isinstance(expr, ast.IfExp):
            return self.places(expr.body, hops) | self.places(expr.orelse, hops)
        if isinstance(expr, ast.BoolOp):
            out = set()
            for value in expr.values:
                out |= self.places(value, hops)
            return out
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Div):
            return _join_places(self.places(expr.left, hops), self.places(expr.right, hops))
        if isinstance(expr, ast.Attribute):
            if expr.attr in ("__file__", "__path__"):
                # `mod.__file__`, `local_operator.tools.__file__`: the dotted
                # chain from a product import names a module file; a
                # package's `__path__` (what `pkgutil.walk_packages` takes)
                # names its directory.
                chain: list[str] = []
                value: ast.expr = expr.value
                while isinstance(value, ast.Attribute):
                    chain.insert(0, value.attr)
                    value = value.value
                if isinstance(value, ast.Name) and value.id in self.modules:
                    dotted = ".".join([self.modules[value.id], *chain])
                    return {self._module_file(dotted, package_dir=expr.attr == "__path__")}
                return {_UNRESOLVED}
            if expr.attr == "pw_dir":
                # `pwd.getpwuid(uid).pw_dir`: a home directory, never the repo.
                return {_OUTSIDE}
            if expr.attr == "parent":
                return {_parent_place(p) for p in self.places(expr.value, hops)}
            return {_UNRESOLVED}
        if isinstance(expr, ast.Subscript):
            value = expr.value
            if isinstance(value, ast.Attribute) and value.attr == "parents":
                index = expr.slice
                if isinstance(index, ast.Constant) and isinstance(index.value, int):
                    out = self.places(value.value, hops)
                    for _ in range(index.value + 1):
                        out = {_parent_place(p) for p in out}
                    return out
                return {_UNRESOLVED}
            if _is_environ(value):
                # `os.environ["X"]`: a machine path (no default to fall to).
                return {_OUTSIDE}
            # `ROOTS[0]`, `pair[1]`: any element of the container.
            return self.places(value, hops)
        if isinstance(expr, ast.Call):
            return self._call(expr, hops)
        return {_UNRESOLVED}

    def _name(self, expr: ast.Name, hops: int) -> set[str]:
        name = expr.id
        if name == "__file__":
            return {self.rel}
        for scope in self._scopes(expr):
            values = self._bindings(scope, name)
            if values:
                out: set[str] = set()
                for value in values:
                    out |= self.places(value, hops)
                return out
            if scope is not self.tree:
                parameter = self._parameter(scope, name, hops)
                if parameter is not None:
                    return parameter
        if name in self.modules:
            # A module object is not a path (its `.__file__` is, above); an
            # imported constant is unresolved (see `_module_file`).
            return {_UNRESOLVED}
        if name in _TMP_FIXTURES:
            return {_OUTSIDE}
        return {_UNRESOLVED}

    def _call(self, expr: ast.Call, hops: int) -> set[str]:
        func = expr.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        args = expr.args
        if name in self.path_types or (isinstance(func, ast.Attribute) and name in _PATH_TYPES):
            # `Path(a, b)`, `_Path(x)`, `__import__("pathlib").Path(x)`.
            if not args:
                return {_UNRESOLVED}
            out = self.places(args[0], hops)
            for extra in args[1:]:
                out = _join_places(out, self.places(extra, hops))
            return out
        os_getenv = name == "getenv" and (
            (isinstance(func, ast.Attribute) and _is_name(func.value, "os"))
            or (isinstance(func, ast.Name) and self.imported_from.get(name) == "os")
        )
        if os_getenv or (
            name == "get" and isinstance(func, ast.Attribute) and _is_environ(func.value)
        ):
            # `os.environ.get("X", default)`, `os.getenv("X", default)`: the
            # override is a machine path, but the DEFAULT still counts, so an
            # env-overridable product root (`get("ROOT", REPO / "scripts")`)
            # stays a product scan.
            default = args[1] if len(args) > 1 else None
            for keyword in expr.keywords:
                if keyword.arg == "default":
                    default = keyword.value
            return {_OUTSIDE} | (self.places(default, hops) if default is not None else set())
        if isinstance(func, ast.Attribute):
            if name == "dirname" and args:
                return {_parent_place(p) for p in self.places(args[0], hops)}
            if name in ("join", "joinpath"):
                parts = list(args) if name == "join" else [func.value, *args]
                if not parts:
                    return {_UNRESOLVED}
                out = self.places(parts[0], hops)
                for extra in parts[1:]:
                    out = _join_places(out, self.places(extra, hops))
                return out
            if name in ("files", "as_file") and args:
                # `importlib.resources.files("local_operator")`.
                first = args[0]
                if isinstance(first, ast.Constant) and isinstance(first.value, str):
                    return {first.value.replace(".", "/")}
                return self.places(first, hops)
            if name in ("home", "gettempdir", "mkdtemp", "mktemp", "getbasetemp"):
                return {_OUTSIDE}
            if name in ("with_name", "with_suffix", "with_stem"):
                return {_parent_place(p) for p in self.places(func.value, hops)}
            if name in _PATH_METHODS:
                return self.places(func.value, hops)
            if name in _PATH_PASSTHROUGH and args:
                return self.places(args[0], hops)
            return {_UNRESOLVED}
        if isinstance(func, ast.Name):
            if name in _PATH_PASSTHROUGH and args:
                return self.places(args[0], hops)
            if name in self.functions:
                return self._returns(name, hops - 1)
        return {_UNRESOLVED}

    def _filters_python(self, node: ast.AST) -> bool:
        """Whether the function around `node` reads Python from what it walks:
        it spells a `.py` literal (`p.suffix == ".py"`, `endswith(".py")`,
        a `*.py` pattern beside a `*.md` one), names a string constant that is
        one (`PY = ".py"` then `p.suffix == PY`), or imports what it found
        (`import_module`, `pkgutil.walk_packages`); or a same-file CALLER of
        that function does (`_files(root)` walks, the test filters `.py`)."""
        scope = self._scopes(node)[0]
        seen: set[ast.AST] = set()
        pending = [scope]
        # Callers are followed `_SCAN_HOPS` deep, like the place evaluator.
        for _hop in range(_SCAN_HOPS):
            callers: list[ast.AST] = []
            for current in pending:
                if current in seen:
                    continue
                seen.add(current)
                if self._scope_python(current):
                    return True
                if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    callers += [self._scopes(c)[0] for c in self.calls.get(current.name, [])]
            if not callers:
                break
            pending = callers
        return False

    def _scope_python(self, scope: ast.AST) -> bool:
        """`_filters_python` for one scope, without its callers (cached)."""
        if scope not in self._python_scopes:
            # A function with its nested helpers; the module by its OWN
            # statements only (every `.py` literal in a big test module
            # would otherwise make each module-level scan a Python one).
            nodes = self._own(scope) if scope is self.tree else ast.walk(scope)
            self._python_scopes[scope] = any(
                (
                    isinstance(n, ast.Constant)
                    and isinstance(n.value, str)
                    and n.value.endswith(".py")
                )
                or (
                    # A `.py` filter spelled through a constant (N3): `PY =
                    # ".py"` then `== PY`, `endswith(PY)`, `f"*{PY}"`, `"*" + PY`.
                    isinstance(n, ast.Name)
                    and isinstance(n.ctx, ast.Load)
                    and any(s.endswith(".py") for s in self._strings(n) or ())
                )
                or (isinstance(n, ast.Call) and _call_name(n) in _IMPORTS_FOUND)
                for n in nodes
            )
        return self._python_scopes[scope]

    def _strings(self, expr: ast.expr, hops: int = _SCAN_HOPS) -> list[str] | None:
        """The string constants `expr` can be (`for pattern in ("*.py",
        "*.md")`), or None when any of its values is not one."""
        if hops <= 0:
            return None
        if isinstance(expr, ast.Constant):
            return [expr.value] if isinstance(expr.value, str) else None
        if isinstance(expr, ast.JoinedStr) or (
            isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add)
        ):
            # `f"*{PY}"`, `"*" + PY`: every combination of the parts' values.
            if isinstance(expr, ast.JoinedStr):
                parts = [v.value if isinstance(v, ast.FormattedValue) else v for v in expr.values]
            elif self._sequence(expr.left, hops - 1) or self._sequence(expr.right, hops - 1):
                # `("*.py",) + ("*.md",)` is a tuple, not the string "*.py*.md":
                # unread, so the scan keeps `*` and fails closed (f1e7b3544).
                return None
            else:
                parts = [expr.left, expr.right]
            combined = [""]
            for part in parts:
                strings = self._strings(part, hops - 1)
                if strings is None or len(combined) * len(strings) > _FOLD_LIMIT:
                    return None
                combined = [a + b for a in combined for b in strings]
            return combined
        values: list[ast.expr] = []
        if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
            values = list(expr.elts)
        elif isinstance(expr, ast.Name):
            for scope in self._scopes(expr):
                values = self._bindings(scope, expr.id)
                if values:
                    break
        out: list[str] = []
        for value in values:
            strings = self._strings(value, hops - 1)
            if strings is None:
                return None
            out += strings
        return out or None

    def _sequence(self, expr: ast.expr, hops: int, depth: int = 0) -> bool:
        """Whether `expr`, `depth` loop levels in, may be a list, tuple or set
        (`("*.py",)`, a name assigned one, `A + B` of one) rather than a string.

        Only the shapes `_strings` reads are followed; anything else it would
        not fold anyway. Out of hops counts as a sequence: unread, so closed.
        """
        if hops <= 0:
            return True
        if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
            # `for x in ("*.py", "*.md")` binds `x` to an element, a string.
            return depth == 0 or any(self._sequence(e, hops - 1, depth - 1) for e in expr.elts)
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
            return self._sequence(expr.left, hops - 1, depth) or self._sequence(
                expr.right, hops - 1, depth
            )
        if isinstance(expr, ast.Name):
            for scope in self._scopes(expr):
                values = self._bindings(scope, expr.id)
                if values:
                    return any(
                        self._sequence(v, hops - 1, depth + (v in self._loop_iters)) for v in values
                    )
        return False

    def imported_scans(self) -> list[_Scan]:
        """The scans of each repository function this file calls by import, read
        with THIS call's arguments.

        WHY: `affected_tests._unit_test_files(root)` lists every unit test, but
        the `rglob` is in `scripts/`, so the caller's own scans place nothing.
        One level only, and an unresolved directory is dropped, not failed
        closed: most such calls hand a helper the test's own tmp tree. Helpers
        under `local_operator/` are not followed: what those scan is the data
        they load, which the import and data-as-text rules cover.
        """
        found: list[_Scan] = []
        for node in self.scope_of:
            if not isinstance(node, ast.Call):
                continue
            chain: list[str] = []
            func: ast.expr = node.func
            while isinstance(func, ast.Attribute):
                chain.insert(0, func.attr)
                func = func.value
            if not isinstance(func, ast.Name) or func.id not in self.modules:
                continue
            dotted, _, name = ".".join([self.modules[func.id], *chain]).rpartition(".")
            helper = _helper_scans(self.root, dotted)
            for function in helper.functions.get(name, []) if helper is not None else []:
                assert helper is not None
                spec = function.args
                positional = [a.arg for a in (*spec.posonlyargs, *spec.args)]
                passed = [*zip(positional, node.args)]
                passed += [(k.arg, k.value) for k in node.keywords if k.arg]
                helper.bound = {(name, arg): self.places(value) for arg, value in passed}
                found += helper.scans(within=function)
                helper.bound = {}
        return found

    def scans(self, *, within: ast.AST | None = None) -> list[_Scan]:
        """One `_Scan` per scan call in the file, or in the function `within` (a
        glob over several patterns is still one call: the ratchet checks calls).

        Each entry's name glob is the file-name pattern the scan keeps (`*.py`,
        `record.json`, `*` for a pattern-less walk), so a scan of `*.md` is
        not selected by a `.py` change under its directory. `line` is the line
        of the API name.
        """
        found: list[_Scan] = []
        for node in self.scan_calls:
            if within is not None and within not in self._scopes(node):
                continue
            name = _scan_api(node) or ""
            func = node.func
            owner = (
                func.value.id
                if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
                else None
            )
            if isinstance(func, ast.Name) and (
                name in self.functions or self.imported_from.get(name) == "ast"
            ):
                # A local helper named `walk` (`network/test_mesh_origin.py`)
                # is not `os.walk` (the scans in its body are their own
                # calls), nor is `from ast import walk`. Any other bare
                # `walk(` / `glob(` (`from os import walk`, a helper's) is
                # evaluated as a scan of its first argument: fail closed.
                continue
            line = func.end_lineno or node.lineno
            # A scan whose pattern cannot be read keeps "*" (any file).
            entries: list[tuple[set[str], str]] = []
            if name in _MODULE_WALKS:
                # `pkgutil.walk_packages(path)`: `path` (first argument or
                # keyword) lists directories; none (or None) is sys.path,
                # unresolved. It reads Python modules only.
                path = node.args[0] if node.args else None
                for keyword in node.keywords:
                    if keyword.arg == "path":
                        path = keyword.value
                places = self.places(path) if path is not None else set()
                found.append(
                    _Scan(line, name, ((frozenset(places or {_UNRESOLVED}), "*.py"),), True)
                )
                continue
            if (
                isinstance(func, ast.Attribute)
                and name in ("glob", "iglob", "rglob")
                and owner != "glob"
            ):
                # `<dir>.glob(pattern)`: leading literal components of the
                # pattern are directories under the receiver.
                receiver = self.places(func.value)
                patterns = self._strings(node.args[0]) if node.args else None
                for pattern in patterns or ["*"]:
                    places = receiver
                    directory = _literal_place(pattern)
                    if directory not in (".", _OUTSIDE, _UNRESOLVED):
                        places = _join_places(places, {directory})
                    entries.append((places, _name_glob(pattern)))
            elif name in ("glob", "iglob"):
                # `glob.glob(os.path.join(root, "**", "*.py"))`: the argument
                # is both the directory and the pattern.
                literals = [
                    n.value
                    for arg in node.args[:1]
                    for n in ast.walk(arg)
                    if isinstance(n, ast.Constant) and isinstance(n.value, str)
                ]
                pattern = next((p for p in reversed(literals) if "*" in p or "?" in p), "*")
                places = self.places(node.args[0]) if node.args else {_UNRESOLVED}
                entries.append((places, _name_glob(pattern)))
            else:
                if node.args:
                    # `os.walk(d)`, `os.listdir(d)`, `os.scandir(d)`, a bare
                    # `walk(d)`.
                    places = self.places(node.args[0])
                elif isinstance(func, ast.Attribute) and owner != "os":
                    # `d.iterdir()`, `d.walk()`; `os.listdir()` is the cwd.
                    places = self.places(func.value)
                else:
                    places = {_UNRESOLVED}
                entries.append((places, "*"))
            # A Python scan: a pattern asks for `.py`, or one that can keep a
            # `.py` name (`*`, `test_*`) sits in a function that filters for
            # `.py` or imports what it finds; that `*` then reads `*.py`
            # (`rglob("*")` + `p.suffix == ".py"`). An explicit non-Python
            # pattern (`*.json`) beside an unrelated `.py` literal is not one.
            if any(g.endswith("*") for _p, g in entries) and self._filters_python(node):
                entries = [(p, "*.py" if g == "*" else g) for p, g in entries]
                python = True
            else:
                python = any(_python_pattern(g) for _p, g in entries)
            # An empty set is a non-path argument (`walk(None)`): unresolved.
            found.append(
                _Scan(
                    line,
                    name,
                    tuple((frozenset(p or {_UNRESOLVED}), g) for p, g in entries),
                    python,
                )
            )
        return found


#: A test's imports of a helper module, as text: the module, then the rest of the
#: line or parentheses, whose words may name submodules (`from scripts import x`).
_HELPER_IMPORT = re.compile(
    r"^[ \t]*(?:from|import)[ \t]+((?:scripts|tests)[\w.]*)([^(\n]*(?:\([^)]*)?)", re.MULTILINE
)


def _may_scan(source: str, root: Path) -> bool:
    """Whether `source` is worth evaluating: it spells a scan API or imports a
    helper module that does. Text only, so ~2,400 other files are not parsed."""
    if _TREE_SCAN_HINT.search(source) is not None:
        return True
    # `_HELPER_IMPORT` only matches `scripts.*` / `tests.*` imports; skip the
    # line-by-line regex completely when neither token appears in the file.
    if "scripts" not in source and "tests" not in source:
        return False
    for match in _HELPER_IMPORT.finditer(source):
        module, names = match.group(1), match.group(2)
        dotted = [module, *(f"{module}.{name}" for name in re.findall(r"\w+", names))]
        if any(_helper_scans(root, name) is not None for name in dotted):
            return True
    return False


@lru_cache(maxsize=None)
def _helper_scans(root: Path, dotted: str) -> _TreeScans | None:
    """The evaluator of helper module `dotted` (`scripts.x`, `tests.y`), or None
    when it is not one or spells no scan API."""
    if dotted.split(".", 1)[0] not in ("scripts", "tests"):
        return None
    rel = dotted.replace(".", "/")
    rel += "/__init__.py" if (root / rel).is_dir() else ".py"
    try:
        source = (root / rel).read_text(encoding="utf-8")
        if _TREE_SCAN_HINT.search(source) is None:
            return None
        return _TreeScans(rel, ast.parse(source, filename=rel), root)
    except (OSError, SyntaxError, ValueError):
        return None


def _is_name(expr: ast.expr, name: str) -> bool:
    return isinstance(expr, ast.Name) and expr.id == name


def _is_environ(expr: ast.expr) -> bool:
    """`os.environ` (or a bare `environ`)."""
    if isinstance(expr, ast.Attribute):
        return expr.attr == "environ" and _is_name(expr.value, "os")
    return _is_name(expr, "environ")


def _call_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr
    return func.id if isinstance(func, ast.Name) else ""


def _scan_api(node: ast.AST) -> str | None:
    """The scan API `node` calls (`rglob`, `os.walk`, bare `glob`), or None;
    `ast.walk` is the AST, not a directory."""
    if not isinstance(node, ast.Call):
        return None
    func = node.func
    if isinstance(func, ast.Attribute):
        if isinstance(func.value, ast.Name) and func.value.id == "ast":
            return None
        name = func.attr
    elif isinstance(func, ast.Name):
        name = func.id
    else:
        return None
    return name if name in _SCAN_CALLS else None


def _name_glob(pattern: str) -> str:
    """The file-name part of a scan pattern: `**/test_*.py` -> `test_*.py`."""
    last = pattern.rsplit("/", 1)[-1]
    return "*" if last in ("", "**") else last


def _scan_places(scan: _Scan) -> set[tuple[str, str]]:
    """The product `(place, name_glob)` pairs one scan reads (see
    `tree_scan_places`)."""
    out: set[tuple[str, str]] = set()
    for places, name_glob in scan.entries:
        for raw in places:
            place = raw if raw in (_UNRESOLVED, _OUTSIDE) else _normalise_place(raw)
            if place == _UNRESOLVED:
                # Fails closed only for a Python scan, and then for ALL its
                # patterns (`("*.py", "*.md")` in one loop: guides/test_guides
                # asserts over the `.md` files too). See the section comment
                # for the `.py` filters this cannot see.
                if scan.python:
                    out.add((_ANY_PRODUCT, name_glob))
            elif place == "." or place.split("/", 1)[0] in TREE_SCAN_ROOTS:
                out.add((place, name_glob))
    return out


def tree_scan_places(rel: str, tree: ast.Module, root: Path) -> frozenset[tuple[str, str]]:
    """The product places a test file's scans read, as `(place, name_glob)`.

    `place` is a repo-relative path under a `TREE_SCAN_ROOTS` root, "." (the
    repository), or `_ANY_PRODUCT` (a Python scan whose directory could not be
    evaluated: fails closed). Places outside those roots (tmp dirs, benchmarks/)
    are dropped, and so is an unresolved scan that does not read
    Python (see the section comment).
    """
    out: set[tuple[str, str]] = set()
    scans = _TreeScans(rel, tree, root)
    for scan in scans.scans():
        out |= _scan_places(scan)
    for scan in scans.imported_scans():
        out |= {entry for entry in _scan_places(scan) if entry[0] != _ANY_PRODUCT}
    return frozenset(out)


#: Stat-keyed per-file scan cache: `(root, rel)` -> `(mtime_ns, size, ino, places | None)`.
#: `None` records that `_may_scan` was False so repeated `tree_scan_tests(REPO, ...)` calls
#: do not re-read and re-scan 3,300+ unit files.
_SCAN_FILE_CACHE: dict[
    tuple[Path, str], tuple[int, int, int, frozenset[tuple[str, str]] | None]
] = {}


def _cached_scan_places(root: Path, rel: str) -> frozenset[tuple[str, str]] | None:
    path = root / rel
    try:
        st = path.stat()
    except OSError:
        return None
    key = (root, rel)
    stamp = (st.st_mtime_ns, st.st_size, st.st_ino)
    cached = _SCAN_FILE_CACHE.get(key)
    if cached is not None and cached[:3] == stamp:
        return cached[3]
    try:
        source = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    places = _source_places(rel, source, root) if _may_scan(source, root) else None
    _SCAN_FILE_CACHE[key] = (*stamp, places)
    return places


def tree_scan_tests(root: Path, paths: Sequence[str]) -> list[str]:
    """Every unit test whose directory scans read one of `paths`.

    For `merge_gate_plan.py`, which has its own import and mirror rules but no
    rule for a test that names nothing: only files that may scan are parsed.
    """
    root = root.resolve()
    out: list[str] = []
    for rel in _unit_test_files(root):
        places = _cached_scan_places(root, rel)
        if places is not None and _tree_scan_hit(places, paths):
            out.append(rel)
    return out


@lru_cache(maxsize=None)
def _source_places(rel: str, source: str, root: Path) -> frozenset[tuple[str, str]]:
    """`tree_scan_places` of a file that may scan. One that does not parse fails
    CLOSED as a scanner of every root; pytest then reports its syntax error."""
    try:
        tree = ast.parse(source, filename=rel)
    except (SyntaxError, ValueError):
        return frozenset({(_ANY_PRODUCT, "*.py")})
    return tree_scan_places(rel, tree, root)


def tree_scan_audit(rel: str, source: str, root: Path) -> list[tuple[int, str, str]]:
    """The ratchet's view: `(line, api, place)` for every Python scan CALL in
    `source` that the detector does NOT place in the product, where `place` is
    each repository place it reads instead (`tests`, `benchmarks/x`).

    WHY per call and on the detector's own scan list: a ratchet that matched
    `rglob("*.py")` text missed `rglob("*")` + a `.py` filter, a bare `walk(`
    and `pkgutil.walk_packages`, and one that checked per file passed a file
    whose OTHER scan was placed. A scan the evaluator shows to lie outside the
    repository (tmp fixtures, absolute paths, home, environment) is classified
    and not reported; anything else that reads Python and selects nothing is
    reported, so a misplaced scanner needs a reviewed entry, never a silent
    pass. A file that does not parse reports `(0, "?", "?")` (the detector
    fails it closed, but its scans cannot be audited).
    """
    if _TREE_SCAN_HINT.search(source) is None:
        return []
    try:
        tree = ast.parse(source, filename=rel)
    except (SyntaxError, ValueError):
        return [(0, "?", _UNRESOLVED)]
    found: list[tuple[int, str, str]] = []
    for scan in _TreeScans(rel, tree, root).scans():
        if not scan.python or _scan_places(scan):
            continue
        elsewhere = sorted(
            {
                _normalise_place(raw)
                for places, _glob in scan.entries
                for raw in places
                if raw not in (_UNRESOLVED, _OUTSIDE)
            }
        )
        # (An unresolved Python scan never lands here: `_scan_places` fails it
        # closed as `_ANY_PRODUCT`, which a product change always selects.)
        found += [(scan.line, scan.api, place) for place in elsewhere]
    return found


def _tree_scan_hit(places: Iterable[tuple[str, str]], paths: Sequence[str]) -> str | None:
    """The first place (sorted, so the reason is stable) holding a changed
    path the scan keeps, or None. Only `TREE_SCAN_ROOTS` paths and the root
    conftests count: a docs-only diff selects no scanner. Concrete places sort
    before "." and `_ANY_PRODUCT`, so the reason names the narrowest one."""
    ordered = sorted(places, key=lambda entry: (entry[0] in (_ANY_PRODUCT, "."), entry))
    for rel in paths:
        if rel in _TREE_SCAN_ALL_TRIGGERS and ordered:
            return ordered[0][0]
        if rel.split("/", 1)[0] not in TREE_SCAN_ROOTS:
            continue
        basename = rel.rsplit("/", 1)[-1]
        for place, name_glob in ordered:
            if not fnmatch.fnmatchcase(basename, name_glob):
                continue
            if place in (_ANY_PRODUCT, ".") or rel == place or rel.startswith(place + "/"):
                return place
    return None


def _describe_place(place: str) -> str:
    if place == _ANY_PRODUCT:
        return "an unresolved *.py root, read as any of " + ", ".join(
            f"{r}/" for r in TREE_SCAN_ROOTS
        )
    if place == ".":
        return "the repository root"
    return f"{place}/"


def select(root: Path, paths: Sequence[str], *, include_guards: bool = True) -> Selection:
    """The targeted node set for `paths` (repo-relative), with reasons."""
    root = root.resolve()
    tests = _unit_test_files(root)
    imports: dict[str, frozenset[str]] = {}
    sources: dict[str, str] = {}
    scans: dict[str, frozenset[tuple[str, str]]] = {}
    for rel in tests:
        try:
            text = (root / rel).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            text = ""
        imports[rel], sources[rel], scans[rel] = _index(rel, text, root)

    reasons: dict[str, str] = {}
    unplaced: list[str] = []
    shared: frozenset[str] | None = None

    def _is_shared(rel: str) -> bool:
        # Lazily: one `git ls-files` per call, and only when a non-Python
        # path needs the basename rule.
        nonlocal shared
        if shared is None:
            shared = _shared_basenames(root)
        name = rel.rsplit("/", 1)[-1]
        return "*" in shared or name in shared

    def add(target: str, why: str) -> None:
        reasons.setdefault(target, why)

    wide = [rel for rel in paths if is_infra(rel)]
    for rel in paths:
        placed = False
        if rel in ("conftest.py", "tests/conftest.py", f"{UNIT_ROOT}/conftest.py"):
            # A root conftest reaches every test and has no tests of its own:
            # reported as WIDE, never widened to the tree. Other INFRA paths
            # (run_bounded, ci_scope, plugins) still select their own tests.
            continue
        if _is_test_file(rel):
            if (root / rel).is_file():
                add(rel, "changed test file")
            # A deleted test file selects nothing; its absence is the change.
            placed = True
        elif rel.endswith("/conftest.py") and rel.startswith("tests/"):
            directory = rel.rsplit("/", 1)[0]
            # The root conftests reach every test; selecting their directory
            # would be the implicit whole-tree run, so they fall through to the
            # unplaced report instead (the main full-suite run covers them).
            if directory not in ("tests", UNIT_ROOT) and (root / directory).is_dir():
                add(directory, f"its conftest.py changed ({rel})")
                placed = True
        module = _module_of(rel) if not _is_test_file(rel) else None
        if module:
            stem = rel.rsplit("/", 1)[-1][:-3]
            if stem == "__init__":
                stem = module.rsplit(".", 1)[-1]
            pkg = _mirror_parts(rel)
            # A package's `__init__` is tested both beside the package
            # (`tests/unit/test_tunnels.py`) and inside it (`tests/unit/tunnels/`).
            scopes = (pkg, pkg[:-1]) if rel.endswith("/__init__.py") and pkg else (pkg,)
            for test in tests:
                if any(_named_after(test, scope, stem) for scope in scopes):
                    add(test, f"named after {rel}")
                    placed = True
                if module in imports[test]:
                    add(test, f"imports {module}")
                    placed = True
        # DATA-AS-TEXT: tests that read this file as data (a seed prompt, a
        # GUIDE.md, a catalogue) import nothing from it; their source names it.
        if not _is_test_file(rel):
            shared_name = not rel.endswith(".py") and _is_shared(rel)
            needles = _text_needles(rel, shared_basename=shared_name)
            # A shared basename as a WHOLE literal (`base / "GUIDE.md"`) is how
            # a test reads EVERY file of that kind (guides/test_guides.py
            # validates all guides through `discover_guides()`), so it counts
            # for tests in the package's mirror scope. Only under
            # `local_operator/`: `tests/unit` mirrors the package, not repo-root
            # data such as `i18n/audit-history/`, where `"wire.settings.json"`
            # in i18n/test_messages.py is a fixture of its own (QA Q2).
            scoped: re.Pattern[str] | None = None
            # Bound on every path so the `scoped is not None` guard below is the
            # only gate on reading it; `()` is never consulted while `scoped` is None.
            pkg: tuple[str, ...] = ()
            name = rel.rsplit("/", 1)[-1]
            if shared_name and rel.startswith("local_operator/") and name not in _GENERIC_BASENAMES:
                scoped = re.compile(rf"^{re.escape(name)}$", re.MULTILINE)
                pkg = _mirror_parts(rel)
            for test in tests:
                if test == rel:
                    continue
                if any(n.search(sources[test]) for n in needles) or (
                    scoped is not None
                    and _in_mirror_scope(test, pkg)
                    and scoped.search(sources[test])
                ):
                    add(test, f"names {rel} in its source")
                    placed = True
        if not placed:
            nearest = _nearest_test_dir(root, rel)
            if nearest:
                add(nearest, f"nearest test directory for {rel} (no name or import match)")
            else:
                unplaced.append(rel)

    # TREE-SCAN GUARDS: tests that read a product root by directory scan
    # (`rglob("*.py")`, `os.walk`) import nothing from the module that breaks
    # them and never spell its name, so none of the rules above reaches them.
    # Selected by the changed path itself, not by `include_guards`: they are
    # this diff's readers, like an importer.
    guard_files = {g for g in GUARD_TESTS if "::" not in g}
    tree_scans: list[str] = []
    for test in tests:
        place = _tree_scan_hit(scans[test], paths)
        if place is not None:
            add(test, f"tree-scan guard (scans {_describe_place(place)})")
            if test not in guard_files:
                tree_scans.append(test)

    if include_guards:
        for guard in GUARD_TESTS:
            add(guard, "guard (tree-wide ratchet, always run)")

    targets = tuple(sorted(reasons))
    warnings: list[str] = []
    files = sum(1 for t in targets if t.split("::", 1)[0].endswith(".py"))
    if files > WARN_SELECTION_FILES:
        warnings.append(
            f"{files} test files selected (> {WARN_SELECTION_FILES}): this is usually a hub "
            "module's importer fan-out. The full selection is kept; narrow it by "
            "judgement (pass the paths you mean) if it is more than the change warrants."
        )
    return Selection(
        paths=tuple(paths),
        targets=targets,
        reasons={t: reasons[t] for t in targets},
        unplaced=tuple(unplaced),
        warnings=tuple(warnings),
        wide=tuple(wide),
        tree_scans=tuple(tree_scans),
    )


def wide_directive(wide: Sequence[str]) -> str:
    """The `WIDE:` line for an infra change, with the exact dispatch command.

    A recommendation, not a local run: the whole tree locally is the cost
    this helper removes, and full-suite.yml runs it on clean runners in
    shards. `workflow_dispatch` runs on any ref, in its own concurrency group,
    and does not file or close the `ci-main-red` issue off `main`.
    """
    return (
        f"WIDE: infra change ({', '.join(wide)}), recommend dispatching full-suite.yml "
        "via workflow_dispatch on this branch: "
        'gh workflow run full-suite.yml --ref "$(git branch --show-current)"'
    )


@dataclass(frozen=True)
class MemoryBudget:
    """The guard ceiling run_bounded enforces and the MiB the width is sized by.

    `flag` is the `--memory-mb` passed to run_bounded; None lets it take the
    inherited budget itself. `sizing_mb` differs from `ceiling_mb` only for an
    explicit `--memory-mb 0`: the guard is off by choice, but the scope's
    memory still bounds how many workers fit in it.
    """

    ceiling_mb: int
    sizing_mb: int
    source: str
    flag: int | None

    def describe(self) -> str:
        if self.ceiling_mb == 0:
            return f"guard OFF ({self.source}); width sized for {self.sizing_mb} MiB"
        return f"{self.ceiling_mb} MiB ({self.source})"

    def warning(self) -> str | None:
        """Why this budget is likely too small, or None.

        WHY: a budget under one worker's measured need still runs (`-n 0`),
        but a selection that needs more is then stopped at the budget (a
        scope OOM kill, under heavy run) with nothing up front saying the
        budget, not the code, was the problem. Warn, never refuse: a small
        selection fits. 0 (guard off) has no ceiling to fall below.
        """
        need = PER_WORKER_MB + CONTROLLER_MB
        if not 0 < self.ceiling_mb < need:
            return None
        return (
            f"memory budget {self.ceiling_mb} MiB is below one worker's measured need of "
            f"{need} MiB ({PER_WORKER_MB} MiB a worker + {CONTROLLER_MB} MiB controller); "
            "a selection that needs more is stopped at the budget: raise MEMORY_MB or "
            "narrow the selection"
        )


def cgroup_limit(
    proc_root: Path | None = None, cgroup_root: Path | None = None
) -> tuple[int, str] | None:
    """The smallest finite cgroup v2 `memory.max` over this process's cgroup
    and its ancestors, as (MiB, directory), or None.

    Ancestors count because a parent's limit binds every child (a systemd
    scope inside a capped slice). The root cgroup has no memory.max; "max"
    means unlimited. cgroup v1 is not read (falls through to MemAvailable).
    """
    proc_root = PROC_ROOT if proc_root is None else proc_root
    cgroup_root = CGROUP_ROOT if cgroup_root is None else cgroup_root
    try:
        lines = (proc_root / "self" / "cgroup").read_text().splitlines()
    except OSError:
        return None
    rel = next((line[3:] for line in lines if line.startswith("0::")), None)
    if rel is None:
        return None
    parts = [p for p in rel.strip().split("/") if p and p not in (".", "..")]
    best: tuple[int, str] | None = None
    while parts:
        directory = cgroup_root.joinpath(*parts)
        try:
            raw = (directory / "memory.max").read_text().strip()
        except OSError:
            raw = ""
        if raw.isdigit():
            mib = int(raw) // (1024 * 1024)
            if best is None or mib < best[0]:
                best = (mib, str(directory))
        parts.pop()
    return best


def available_mb(proc_root: Path | None = None) -> int | None:
    """/proc/meminfo's MemAvailable in MiB, or None."""
    proc_root = PROC_ROOT if proc_root is None else proc_root
    try:
        text = (proc_root / "meminfo").read_text()
    except OSError:
        return None
    found = re.search(r"^MemAvailable:\s+(\d+)\s*kB", text, re.MULTILINE)
    return int(found.group(1)) // 1024 if found else None


def detected_budget() -> tuple[int, str, bool]:
    """The default ceiling, its honest source, and whether it is a cgroup's."""
    limit = cgroup_limit()
    if limit is not None:
        mib, where = limit
        share = int(mib * CGROUP_SHARE)
        return share, f"{CGROUP_SHARE:.0%} of cgroup memory.max {mib} MiB at {where}", True
    avail = available_mb()
    if avail is not None:
        share = int(avail * AVAILABLE_SHARE)
        return share, f"{AVAILABLE_SHARE:.0%} of MemAvailable {avail} MiB", False
    return FALLBACK_BUDGET_MB, "fallback constant: no cgroup limit or MemAvailable", False


def memory_budget_refusal(explicit_mb: int | None, raw: str | None) -> str | None:
    """Why run_bounded would refuse this budget, or None when it accepts it.

    A MIRROR of `scripts/run_bounded.py::_memory_budget`'s refusals, not an
    import of it: that module loads `local_operator` (memory_guard and its
    imports), and this script must stay stdlib-only so its interpreter refusal
    can print from a bare `python3`. Refusing here, before the record is
    truncated or a plan is printed, keeps `--dry-run` from sizing a width for a
    budget the real run can never get. `test_budget_refusals_match_run_bounded`
    pins the two rule sets together over a grid of inputs.

    `raw` is the inherited $LOCAL_OPERATOR_RESOLVED_MEMORY_MB (None: unset).
    """
    if raw is not None and re.fullmatch(r"[0-9]+", raw) is None:
        return f"{RESOLVED_MEMORY_MB_ENV} must be nonnegative integer MiB, got {raw!r}"
    if explicit_mb is not None and explicit_mb < 0:
        return "--memory-mb must be nonnegative integer MiB"
    inherited = int(raw) if raw is not None else 0
    if inherited > 0 and explicit_mb is not None and (explicit_mb == 0 or explicit_mb > inherited):
        return (
            f"--memory-mb {explicit_mb} cannot disable or widen inherited {inherited} MiB; "
            f"choose a positive value no higher than {inherited}, or raise the granting "
            "caller's ceiling (memory_mb on the outer bash tool call)"
        )
    return None


def resolve_memory_budget(
    explicit_mb: int | None, env: Mapping[str, str] | None = None
) -> MemoryBudget:
    """Which ceiling the run's guard gets, without overriding anyone's choice.

    0. A budget run_bounded would refuse (`memory_budget_refusal`) raises
       ValueError: an unparsable inherited value, or an explicit value that
       disables or widens a positive inherited budget.
    1. `--memory-mb N` (any accepted N, 0 included): passed through as given.
    2. A positive inherited budget: kept, and only TIGHTENED, to the cgroup's
       default when that is lower (the scope will kill before the guard
       otherwise). MemAvailable never tightens: it is a moment's snapshot.
    3. Missing or 0 inherited: the detected default, passed as --memory-mb.
    """
    env = os.environ if env is None else env
    raw = env.get(RESOLVED_MEMORY_MB_ENV)
    refusal = memory_budget_refusal(explicit_mb, raw)
    if refusal is not None:
        raise ValueError(refusal)
    if explicit_mb is not None:
        sizing = explicit_mb if explicit_mb > 0 else detected_budget()[0]
        return MemoryBudget(explicit_mb, sizing, "explicit --memory-mb", explicit_mb)
    detected, source, from_cgroup = detected_budget()
    inherited = int(raw) if raw is not None else None
    if inherited:
        if from_cgroup and detected < inherited:
            return MemoryBudget(
                detected, detected, f"{source}; tightens inherited {inherited} MiB", detected
            )
        return MemoryBudget(inherited, inherited, "inherited, kept", None)
    why = (
        "inherited budget 0 is the outer call's guard-off, not a choice for this run; "
        "opt out with --memory-mb 0"
        if inherited == 0
        else "no inherited budget"
    )
    return MemoryBudget(detected, detected, f"default: {source}; {why}", detected)


def resolve_workers(
    targets: int,
    *,
    override: int | None = None,
    env: Mapping[str, str] | None = None,
    cpu_count: int | None = None,
    memory_mb: int | None = None,
) -> tuple[int, str]:
    """The xdist worker count for a run, and the term that decided it.

    Precedence: `--workers` > `$LOP_AFFECTED_WORKERS` > the default cap
    `min(MAX_DEFAULT_WORKERS, cpu_count, targets, memory term)`, which drops
    to 0 (`-n0`, in-process) at `SERIAL_TARGETS` or fewer. The memory term is
    `floor((memory_mb - CONTROLLER_MB) / PER_WORKER_MB)`, at least 0, when a
    budget is given. `targets` counts selection entries (a directory is one
    entry), so the cap can only err narrow. The reason string goes into the
    evidence block: a reader must be able to tell a capped run from an
    operator's explicit choice, and which term bound it.
    """
    if override is not None:
        return max(0, override), "--workers"
    raw = (env if env is not None else os.environ).get(WORKERS_ENV, "").strip()
    if raw:
        try:
            return max(0, int(raw)), f"${WORKERS_ENV}"
        except ValueError:
            # A typo must not silently re-widen the run to `-n auto`; fall
            # through to the cap and say so in the reason.
            pass
    if targets <= SERIAL_TARGETS:
        return 0, f"default: <= {SERIAL_TARGETS} targets run in-process"
    cpus = cpu_count if cpu_count is not None else (os.cpu_count() or 1)
    workers = min(MAX_DEFAULT_WORKERS, cpus, targets)
    terms = f"{MAX_DEFAULT_WORKERS}, {cpus} cpus, {targets} targets"
    binds = ""
    if memory_mb is not None:
        by_memory = max(0, (memory_mb - CONTROLLER_MB) // PER_WORKER_MB)
        terms += (
            f", {by_memory} by memory: ({memory_mb} - {CONTROLLER_MB}) MiB"
            f" / {PER_WORKER_MB} MiB a worker"
        )
        if by_memory < workers:
            workers, binds = by_memory, "; memory binds"
    reason = f"default cap: min({terms}){binds}"
    if raw:
        reason += f"; ignored non-integer ${WORKERS_ENV}={raw!r}"
    return workers, reason


def pytest_command(targets: Iterable[str], python: str, workers: int | None = None) -> list[str]:
    """The pytest argv, with the TUI suite's colour-capable terminal.

    `env -u NO_COLOR TERM=xterm-256color` is the documented spelling (AGENTS.md
    "TUI tests need a colour-capable terminal"): Textual pilot tests fail under
    NO_COLOR for a reason CI never sees. `workers` (see `resolve_workers`)
    becomes an explicit `-n`, which beats addopts' `-n auto`; None leaves
    addopts in charge (the listing-only path prints that form).
    """
    width = [] if workers is None else ["-n", str(workers)]
    return [
        "env",
        "-u",
        "NO_COLOR",
        "TERM=xterm-256color",
        python,
        "-m",
        "pytest",
        "-q",
        *width,
        *targets,
    ]


def bounded_command(
    command: Sequence[str],
    python: str,
    timeout: int,
    memory_mb: int | None = None,
    heavy: Sequence[str] = (),
    restore: Sequence[str] = (),
) -> list[str]:
    """Wrap in run_bounded.py so a hung run is group-reaped (command-status:
    we need pytest's status, and cleanup-required refuses on Darwin).
    `memory_mb` (see `resolve_memory_budget`) becomes `--memory-mb`; None
    leaves run_bounded on its inherited budget. `heavy` (a HeavyPlan's
    prefix) goes OUTSIDE run_bounded: the slot is held for the whole run, the
    scope contains run_bounded too, and heavy run reads the scope's MemoryMax
    from the `--memory-mb` after run_bounded.py ONLY when run_bounded is the
    program it runs (heavy_scope gives a wrapper such as `env` no headroom).
    So `restore` (`launch_argv`'s `env VAR=value` hop) goes INSIDE, after
    run_bounded's `--`: it is the payload's environment, not run_bounded's."""
    wrapper = str(Path(__file__).resolve().parent / "run_bounded.py")
    budget = [] if memory_mb is None else ["--memory-mb", str(memory_mb)]
    return [
        *heavy,
        python,
        wrapper,
        "--contract=command-status",
        *budget,
        "--timeout",
        str(timeout),
        "--",
        *restore,
        *command,
    ]


# --- the node's heavy-job slot: `lop services heavy run` ---------------------
#
# WHY (release owner's decision A, after #5019): #5019 sized the run to a
# memory budget and made run_bounded's SAMPLED guard enforce it, but `make
# test-affected` typed in a shell still ran beside every other heavy job on
# the node and under no kernel ceiling: a sampler can be outrun between two
# reads, and nothing queued it. `lop services heavy run` does both: it takes
# the machine-wide heavy-job slot (queueing, and saying so, while another
# holder runs) and runs its payload in a transient `lop-heavy-*` systemd scope
# whose MemoryMax it reads from run_bounded's own `--memory-mb` in the argv
# (local_operator/heavy_scope.py `resolve_limits`). So the run becomes
#
#     lop services heavy run -- run_bounded --memory-mb <budget> -- pytest
#
# with the slot held for the whole run, the kernel ceiling equal to #5019's
# budget (which also sized `-n`), and run_bounded's group reaping and sampled
# guard still inside. Every case that cannot be wrapped still runs, and both
# the plan and the evidence say why ("not under heavy run: <reason>; sampled
# guard only"); the pytest process itself reports the cgroup it ran in (see
# scripts/pytest_plugins/affected_progress.py), so the evidence names the
# scope and memory.max the run actually had, not what was intended.
#
# WHICH `lop`: the first `lop` on PATH that is NOT inside this checkout, never
# the worktree's `.venv/bin/lop`. The lease is machine-wide: it only queues
# this run behind the other holders (every session's bash tool, every other
# `heavy run`) if it is taken by the same lease code they use, the installed
# runtime's. A PR worktree's own `local_operator` is the code UNDER TEST and
# may be mid-change to heavy_lease itself; it is pytest's subject, not the
# node's scheduler. `LOP_AFFECTED_LOP` names a specific binary instead (a
# test's fake, or an operator's other install).
#
# NESTING:
# * Already inside a `lop-heavy-*` scope (`lop services heavy run -- make
#   test-affected`): not wrapped again. The outer run holds the slot and its
#   MemoryMax binds everything below it; heavy_scope would refuse to nest a
#   scope there anyway (`nested-in-heavy-scope`), so a second `heavy run`
#   adds nothing. The budget below is already sized from that scope's
#   memory.max (`detected_budget`), so the guard never exceeds it.
# * The caller holds the slot (the bash tool takes it for heavy commands and
#   exports LOCAL_OPERATOR_HEAVY_LEASE=<slot>:<fd>): wrapped, and the lock fd
#   is passed down (`pass_fds`; Popen closes every other fd), so heavy run
#   verifies the inherited lease, shares that slot without queueing, and
#   still makes the scope. If the marker names an fd that is NOT open here (a
#   runner between dropped it), heavy run could not verify it and would queue
#   behind this run's own caller until its queue limit: that run is not
#   wrapped, and says so.

#: Override for the `lop` used to take the slot (path to an executable).
HEAVY_LOP_ENV = "LOP_AFFECTED_LOP"
#: local_operator.heavy_lease.HEAVY_LEASE_INHERITED_ENV (stdlib-only here).
HEAVY_LEASE_ENV = "LOCAL_OPERATOR_HEAVY_LEASE"
#: local_operator.heavy_scope.SCOPE_ENV: `off` makes heavy run skip the scope.
HEAVY_SCOPE_ENV = "LOCAL_OPERATOR_HEAVY_SCOPE"
#: local_operator.heavy_scope.UNIT_PREFIX.
HEAVY_UNIT_PREFIX = "lop-heavy-"
#: `heavy run`'s exit status when its queue limit ran out: the payload never ran.
EXIT_HEAVY_QUEUE_TIMEOUT = 75
#: Bound on the `lop services heavy run --help` capability probe. Measured
#: 0.3 s on node-2 (v0.118.39); 30 s only absorbs a loaded host.
HEAVY_PROBE_TIMEOUT = 30.0
#: The fallback's fixed tail: what still guards the run.
SAMPLED_ONLY = "sampled guard only"


@dataclass(frozen=True)
class HeavyPlan:
    """How this run relates to the node's heavy-job slot.

    `prefix` is the argv put before run_bounded (empty: not wrapped);
    `pass_fds` the inherited lease fd heavy run must see; `line` what the
    plan and the evidence print; `outer_scope` the `lop-heavy-*` scope this
    process already runs in, when it does.
    """

    line: str
    prefix: tuple[str, ...] = ()
    pass_fds: tuple[int, ...] = ()
    outer_scope: str = ""

    @property
    def wrapped(self) -> bool:
        return bool(self.prefix)


def heavy_scope_of(cgroup: str) -> str | None:
    """The `lop-heavy-*.scope` component of a cgroup v2 path, or None."""
    for part in cgroup.split("/"):
        if part.startswith(HEAVY_UNIT_PREFIX) and part.endswith(".scope"):
            return part
    return None


def own_cgroup(proc_root: Path | None = None) -> str:
    """This process's cgroup v2 path ('' when there is none to read)."""
    proc_root = PROC_ROOT if proc_root is None else proc_root
    try:
        lines = (proc_root / "self" / "cgroup").read_text().splitlines()
    except OSError:
        return ""
    return next((line[3:].strip() for line in lines if line.startswith("0::")), "")


def find_lop(env: Mapping[str, str], root: Path) -> tuple[str | None, str]:
    """The `lop` to take the slot with, or (None, why not). See WHICH `lop`."""
    override = env.get(HEAVY_LOP_ENV, "").strip()
    if override:
        if os.path.isfile(override) and os.access(override, os.X_OK):
            return override, ""
        return None, f"${HEAVY_LOP_ENV}={_tilde(override)} is not an executable file"
    own = os.path.realpath(root)
    skipped: list[str] = []
    for directory in env.get("PATH", "").split(os.pathsep):
        # Absolute entries only: a relative one (`.venv/bin`, or the empty
        # entry meaning ".") names a different directory for this check
        # (resolved against our cwd) than for the launch (cwd=root), so it
        # could pass as "outside the checkout" here and then run the
        # checkout's own `lop` there, or not exist there at all.
        if not os.path.isabs(directory):
            continue
        candidate = os.path.join(directory, "lop")
        if not (os.path.isfile(candidate) and os.access(candidate, os.X_OK)):
            continue
        real = os.path.realpath(candidate)
        if real == own or real.startswith(own + os.sep):
            skipped.append(candidate)
            continue
        return candidate, ""
    why = "no `lop` CLI on PATH"
    if skipped:
        why += f" outside this checkout (skipped its own {', '.join(map(_tilde, skipped))})"
    return None, why


#: Interpreter-injection variables `lop` must not inherit. WHY: with the
#: caller's PYTHONPATH=<worktree> (the documented way to point the primary
#: .venv at a PR worktree), the installed `lop` would import the WORKTREE's
#: local_operator, and the code under test would schedule the node after all
#: (see WHICH `lop`). PYTHONHOME / PYTHONPLATLIBDIR re-point the stdlib,
#: PYTHONUSERBASE the user site. The payload still gets every one of them:
#: `launch_argv` hands them back through `env VAR=value` after run_bounded's
#: `--`, so run_bounded stays the program heavy run's scope runs (and keeps
#: its headroom). run_bounded needs none of them: it puts its own checkout
#: first on sys.path and is otherwise stdlib-only.
LOP_SCRUBBED_ENV = ("PYTHONPATH", "PYTHONHOME", "PYTHONPLATLIBDIR", "PYTHONUSERBASE")

#: The product's notification kill switch (`local_operator.tui.notify.ENV_DISABLE`
#: / `ENV_DISABLE_VALUE`), spelled as a literal because this script stays
#: stdlib-only (see `memory_budget_refusal`); a unit test pins the pair. WHY:
#: `lop` is a local-operator process launched with an environment built here,
#: and a test runner must never put a mock session's reply on the operator's
#: lock screen. Relying on the caller's ambient environment to carry it is
#: luck, not a property (tests/unit/test_notification_isolation.py).
NO_NOTIFICATIONS_ENV = "LOCAL_OPERATOR_NO_NOTIFICATIONS"
NO_NOTIFICATIONS_VALUE = "1"


def lop_env(env: Mapping[str, str]) -> dict[str, str]:
    """What the installed `lop` runs with: the `heavy run` launch AND its
    `--help` probe. `env` without LOP_SCRUBBED_ENV, with notifications off.

    The gate is forced, not defaulted: a caller's empty value would read as
    "notifications on". The payload inherits it through heavy run, which is
    harmless — tests/conftest.py arms the same switch in every pytest session.
    """
    built = {k: v for k, v in env.items() if k not in LOP_SCRUBBED_ENV}
    built[NO_NOTIFICATIONS_ENV] = NO_NOTIFICATIONS_VALUE
    return built


class Launch(NamedTuple):
    """One launch's pieces: `bounded_command(..., heavy=prefix, restore=restore)`
    run with `env`."""

    #: Before run_bounded: heavy run's argv (empty when not wrapped).
    prefix: list[str]
    #: After run_bounded's `--`, before the payload: `env VAR=value` handing
    #: the payload what `lop` must not inherit (empty when nothing to restore).
    restore: list[str]
    #: The Popen environment.
    env: dict[str, str]


def launch_argv(plan: HeavyPlan, env: Mapping[str, str]) -> Launch:
    """The prefix, the payload's restore hop and the Popen env for one launch.

    Unwrapped: no prefix, nothing to restore, `env` as is. Wrapped: `lop`
    gets `lop_env(env)`, and the payload gets the scrubbed variables back by
    `env VAR=value` after run_bounded's `--` (never before run_bounded: the
    scope would then run `env`, a wrapper heavy_scope gives no headroom), so
    pytest still imports the plugin and the checkout it tests. Computed per
    launch, from the final env (record_env prepends the plugin dir).
    """
    if not plan.wrapped:
        return Launch([], [], dict(env))
    restored = [f"{name}={env[name]}" for name in LOP_SCRUBBED_ENV if name in env]
    via_env = [shutil.which("env", path=env.get("PATH")) or "/usr/bin/env", *restored]
    return Launch(list(plan.prefix), via_env if restored else [], lop_env(env))


def heavy_cli_works(lop: str, env: Mapping[str, str]) -> str:
    """'' when `lop services heavy run` exists in that install, else why not.

    An older install, or a broken one, would otherwise fail the whole run
    with its own usage error (exit 2) instead of falling back.
    """
    try:
        done = subprocess.run(
            [lop, "services", "heavy", "run", "--help"],
            env=dict(env),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=HEAVY_PROBE_TIMEOUT,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return f"`{_tilde(lop)} services heavy run --help` failed ({exc.__class__.__name__})"
    if done.returncode != 0:
        return f"`{_tilde(lop)} services heavy run --help` exited {done.returncode}"
    return ""


def inherited_lease_fd(
    env: Mapping[str, str], proc_root: Path | None = None
) -> tuple[int | None, int | None, str]:
    """(slot, fd, problem) for the caller's LOCAL_OPERATOR_HEAVY_LEASE marker.

    (None, None, '') when there is no well-formed marker: heavy run treats a
    malformed one as absent too, and queues normally. A well-formed marker
    whose fd is not open here, or (where /proc shows it) is not that slot's
    lock file, comes back with `problem` set: see NESTING.
    """
    found = re.fullmatch(r"\s*(\d+):(\d+)\s*", env.get(HEAVY_LEASE_ENV, ""))
    if found is None:
        return None, None, ""
    slot, fd = int(found.group(1)), int(found.group(2))
    try:
        os.fstat(fd)
    except OSError:
        return slot, None, f"${HEAVY_LEASE_ENV} names fd {fd}, which is not open in this process"
    proc_root = PROC_ROOT if proc_root is None else proc_root
    try:
        target = os.readlink(proc_root / "self" / "fd" / str(fd))
    except OSError:
        # No /proc (macOS): heavy run verifies the fd itself.
        return slot, fd, ""
    if os.path.basename(target) != f"slot-{slot}.lock":
        return (
            slot,
            None,
            f"${HEAVY_LEASE_ENV} names fd {fd}, which is {target}, not slot-{slot}.lock",
        )
    return slot, fd, ""


def plan_heavy_run(
    env: Mapping[str, str],
    root: Path,
    *,
    opt_out: bool,
    probe: Callable[[str, Mapping[str, str]], str] | None = None,
) -> HeavyPlan:
    """Decide whether this run goes through `lop services heavy run`, and say why.

    `probe` defaults to `heavy_cli_works`, looked up at call time (a seam).
    """

    def fallback(why: str) -> HeavyPlan:
        return HeavyPlan(line=f"not under heavy run: {why}; {SAMPLED_ONLY}")

    if opt_out:
        return fallback("opted out (--no-heavy-run / make test-affected HEAVY=0)")
    if os.name == "nt":
        return fallback("no heavy-job lease on Windows")
    outer = heavy_scope_of(own_cgroup())
    if outer is not None:
        return HeavyPlan(
            line=(
                f"already inside `{outer}`: an outer `lop services heavy run` holds the "
                "slot and its MemoryMax bounds this run; not wrapping again"
            ),
            outer_scope=outer,
        )
    lop, why = find_lop(env, root)
    if lop is None:
        return fallback(why)
    broken = (probe or heavy_cli_works)(lop, lop_env(env))
    if broken:
        return fallback(broken)
    slot, fd, problem = inherited_lease_fd(env)
    if problem:
        return fallback(
            f"{problem}; heavy run could not verify it and would queue behind this run's "
            "own caller"
        )
    via = f"under `lop services heavy run` ({_tilde(lop)})"
    if fd is not None:
        line = (
            f"{via}, sharing heavy-job slot {slot} the caller already holds "
            f"(${HEAVY_LEASE_ENV}); not queueing"
        )
    else:
        line = f"{via}: takes the node's heavy-job slot, queueing behind any holder"
    if env.get(HEAVY_SCOPE_ENV, "").strip().lower() == "off":
        line += f"; {HEAVY_SCOPE_ENV}=off, so heavy run makes no scope"
    return HeavyPlan(
        line=line,
        prefix=(lop, "services", "heavy", "run", "--"),
        pass_fds=(fd,) if fd is not None else (),
    )


#: The line scripts/pytest_plugins/affected_progress.py prints at session start
#: (its CGROUP_LINE). Read from THIS run's own captured output, not from the
#: record: two runs of one head and selection share a record file, and a
#: second run queued behind the first truncates it when it starts.
_CGROUP_LINE = re.compile(
    r"^test-affected: pytest pid (?P<pid>\d+) cgroup (?P<cgroup>/\S*) "
    r"memory\.max (?P<memory_max>\S+)$",
    re.MULTILINE,
)


def parse_cgroup_lines(output: str) -> list[dict[str, str]]:
    """Every pytest session's own cgroup report in `output`, in order."""
    return [found.groupdict() for found in _CGROUP_LINE.finditer(output)]


def _memory_max_text(raw: str) -> str:
    return f"{raw} ({int(raw) // (1024 * 1024)} MiB)" if raw.isdigit() else raw


def containment_line(
    plan: HeavyPlan, cgroups: Sequence[Mapping[str, str]], env: Mapping[str, str], rc: int
) -> str:
    """Where pytest actually ran, as the pytest process recorded it."""
    if not cgroups:
        if plan.wrapped and rc == EXIT_HEAVY_QUEUE_TIMEOUT:
            return (
                f"pytest cgroup: none, heavy run gave up queueing for the slot (exit "
                f"{EXIT_HEAVY_QUEUE_TIMEOUT}) and nothing ran; `lop services heavy status` "
                "names the holder"
            )
        unseen = "pytest cgroup: not recorded (no cgroup v2 here, or pytest never started)"
        # Wrapped, yet no process reported a scope (Darwin, no cgroup v2, or
        # killed before its session started): nothing shows a kernel ceiling
        # held this run, so the evidence must not read as if one did.
        return f"{unseen}; no scope evidence; {SAMPLED_ONLY}" if plan.wrapped else unseen
    views = list({(v["cgroup"], v["memory_max"]): v for v in cgroups}.values())
    shown = "; ".join(
        f"`{v['cgroup']}` memory.max {_memory_max_text(v['memory_max'])}" for v in views
    )
    count = f" ({len(cgroups)} sessions)" if len(cgroups) > 1 else ""
    scopes = {heavy_scope_of(v["cgroup"]) for v in views}
    if None not in scopes:
        return f"pytest cgroup{count}: {shown}, inside a heavy run scope"
    if plan.wrapped:
        why = (
            f"{HEAVY_SCOPE_ENV}=off"
            if env.get(HEAVY_SCOPE_ENV, "").strip().lower() == "off"
            else "heavy run found no usable systemd user scope (its reason is in the output)"
        )
        return f"pytest cgroup{count}: {shown}; not under a heavy run scope: {why}; {SAMPLED_ONLY}"
    return f"pytest cgroup{count}: {shown}"


# --- how the heavy-run scope ended -------------------------------------------
#
# WHY: a scope that hits its MemoryMax is killed whole by the kernel (pytest,
# run_bounded and the plugin alike), so the run's own output ends with no
# summary and the evidence used to read only "FAIL (rc=143) — no pytest
# summary parsed". The verdict is in heavy run's RELEASE row on the lease audit
# trail (`<config>/run/heavy-jobs/heavy-lease.jsonl`): `result` (systemd's,
# e.g. `oom-kill`), `oom_kills` from the scope's final memory.events, and
# `memory_max_mb`. That row is the robust source: heavy run writes it AFTER the
# scope is provably gone, from facts read outside the scope, before it exits,
# so it is on disk when our wait() returns. Reading memory.events from inside
# cannot work (the reader dies with the scope), and from outside it races
# the scope's removal. The row is matched by heavy run's own pid (our direct
# child: the lease records os.getpid()) and a timestamp after the launch, never
# by "the last row", which another holder may have written. A run sharing the
# caller's slot (an inherited lease) writes NO release row: then the outcome
# is unknown, and a kill status says so instead of guessing.

#: local_operator.heavy_audit.AUDIT_FILENAME, under heavy_lease.lease_dir().
HEAVY_AUDIT_FILE = Path("run") / "heavy-jobs" / "heavy-lease.jsonl"
#: The tail read for the release row: rows are ~400 bytes and ours was
#: appended moments ago, so 256 KiB is hundreds of rows of slack.
HEAVY_AUDIT_TAIL_BYTES = 256 * 1024
#: Exit statuses that mean "killed" rather than "pytest decided" (SIGKILL 9,
#: SIGTERM 15, as a shell status or Popen's negative; numeric: no SIGKILL
#: attribute on Windows).
_KILLED_RC = {128 + 9, 128 + 15, -9, -15}


def heavy_audit_path(env: Mapping[str, str]) -> Path:
    """The lease audit trail the `lop` we launched writes (its config dir)."""
    config = env.get("LOCAL_OPERATOR_CONFIG_DIR") or ""
    home = env.get("HOME") or os.path.expanduser("~")
    return (Path(config) if config else Path(home) / ".local-operator") / HEAVY_AUDIT_FILE


def heavy_release_row(path: Path, pid: int, since: float) -> dict[str, object] | None:
    """heavy run's release row for `pid`, written at or after `since`, or None."""
    rows: list[dict[str, object]] = []
    # The live file, then the newest rotated one (a rotation can fall between
    # the launch and the release).
    for candidate in (path, path.with_name(path.name + ".1")):
        try:
            with candidate.open("rb") as fh:
                fh.seek(max(0, fh.seek(0, os.SEEK_END) - HEAVY_AUDIT_TAIL_BYTES))
                text = fh.read().decode("utf-8", errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue  # the first, partial line of the tail; a torn write
            if isinstance(row, dict):
                rows.append(row)
    for row in rows:
        ts = row.get("ts")
        if (
            row.get("event") == "release"
            and row.get("pid") == pid
            and isinstance(ts, (int, float))
            and ts >= since
        ):
            return row
    return None


def heavy_outcome_lines(
    plan: HeavyPlan, env: Mapping[str, str], launches: Sequence[tuple[int, float, int]]
) -> list[str]:
    """What heavy run recorded about each wrapped launch that went wrong.

    `launches` is (heavy run pid, launch wall time, exit status) per launch.
    Only failures speak: a kernel OOM kill of the scope always, and a kill
    status with no release row to explain it.
    """
    if not plan.wrapped:
        return []
    trail = heavy_audit_path(env)
    lines: list[str] = []
    for pid, since, rc in launches:
        row = heavy_release_row(trail, pid, since)
        if row is None:
            if rc in _KILLED_RC:
                lines.append(
                    f"heavy-run scope outcome unknown: no release row for heavy run pid {pid} "
                    f"in {_tilde(trail)} (a run sharing the caller's slot writes none); "
                    f"exit {rc} may be a kill at the scope's MemoryMax"
                )
            continue
        oom_kills = row.get("oom_kills")
        if row.get("result") == "oom-kill" or (isinstance(oom_kills, int) and oom_kills > 0):
            unit = row.get("unit") or f"of heavy run pid {pid}"
            limit = row.get("memory_max_mb")
            at = f"its memory limit of {limit} MiB" if limit else "its memory limit"
            lines.append(
                f"the heavy-run scope {unit} was killed at {at} (kernel oom-kill); "
                "raise MEMORY_MB or narrow the selection"
            )
    return lines


def parse_counts(output: str) -> dict[str, int]:
    """pytest's final summary counts (`3 passed, 1 failed in 2.1s`)."""
    counts: dict[str, int] = {}
    for line in reversed(output.splitlines()):
        found = _SUMMARY.findall(line)
        if found and (" in " in line or "passed" in line or "failed" in line):
            for number, word in found:
                key = "error" if word == "errors" else word
                counts[key] = counts.get(key, 0) + int(number)
            break
    return counts


@dataclass
class ChunkedResult:
    """Aggregate of `--chunk`: one serial pytest invocation per target."""

    rc: int
    counts: dict[str, int]
    invocations: int
    failed: list[str]


def run_chunked(
    targets: Sequence[str],
    run_one: Callable[[str], tuple[int, str]],
) -> ChunkedResult:
    """Run each target alone, serially, and sum the pytest summaries.

    `--chunk` exists for the host where even a capped pool trips the memory
    guard: one process group at a time, each short-lived, so peak RSS is one
    test file's, not the selection's. `run_one(target)` returns (rc, output);
    injected so tests never fan out real subprocesses.

    Exit status: pytest's 5 ("no tests collected") is normal for a lone target
    whose tests are all deselected (`-m "not e2e"`), which a combined run would
    never report, so it only surfaces when EVERY chunk collected nothing.
    Otherwise the first real non-zero status wins and every failing target is
    named, so one red file cannot hide behind the others.
    """
    counts: dict[str, int] = {}
    codes: list[int] = []
    failed: list[str] = []
    for target in targets:
        rc, output = run_one(target)
        codes.append(rc)
        if rc not in (0, 5):
            failed.append(target)
        for key, number in parse_counts(output).items():
            counts[key] = counts.get(key, 0) + number
    real = [rc for rc in codes if rc not in (0, 5)]
    if real:
        rc = real[0]
    elif codes and all(rc == 5 for rc in codes):
        rc = 5
    else:
        rc = 0
    return ChunkedResult(rc=rc, counts=counts, invocations=len(codes), failed=failed)


# --- the per-test record and --resume ---------------------------------------
#
# WHY: #5008's run died at ~81% of 239 targets with no per-test record, so the
# next attempt had to start from zero inside the same scope that had just
# killed it. Every --run/--evidence now writes an append-only JSONL record (one
# line per finished test, see scripts/pytest_plugins/affected_progress.py for
# why not JUnit XML), keyed by branch, HEAD and a hash of the selection, under
# the checkout's own git dir (per worktree, never in the tree, so it cannot
# dirty the head it is keyed by).
#
# RESUME IS AN EXPLICIT OPT-IN (`--resume`, `make test-affected RESUME=1`),
# and even then only a record with the same head SHA and selection hash is
# reused. Not the default because the key cannot see everything a re-run may be
# FOR: a rebuilt venv, a changed environment variable, a suspected flake. A
# silent union would turn a re-run meant to re-check those into a verdict
# assembled from the old results. A tree with uncommitted changes never
# resumes: `+worktree` names no content. Resume is BY UNION: ids recorded done
# are deselected, the rest runs, and the evidence states earlier + this
# attempt against the collected total. A test whose worker crashed is not done.

RECORD_ENV = "LOP_AFFECTED_RECORD"
DONE_ENV = "LOP_AFFECTED_DONE"
PLUGIN_DIR = Path(__file__).resolve().parent / "pytest_plugins"
PLUGIN = "affected_progress"
RESUME_HINT = "--resume (make test-affected RESUME=1)"
_FAILING = ("failed", "error")


def selection_hash(targets: Iterable[str]) -> str:
    """16 hex chars over the sorted selection: order-free, content-exact."""
    return hashlib.sha256("\n".join(sorted(targets)).encode()).hexdigest()[:16]


def record_dir(root: Path) -> Path:
    """`<git dir>/lop-affected/<branch>`: per worktree, outside the tree.

    Read from the filesystem, not `git rev-parse`: `.git` is a directory in a
    primary checkout and a `gitdir: <path>` file in a linked worktree, and
    HEAD names the branch. No subprocess here keeps the record's location
    independent of anything a run (or a test's Popen fake) does to spawning.
    Outside a git checkout it falls back to the ignored `.pytest_cache`.
    """
    dot_git = root / ".git"
    git_dir: Path | None = None
    if dot_git.is_dir():
        git_dir = dot_git
    elif dot_git.is_file():
        text = dot_git.read_text(encoding="utf-8", errors="replace").strip()
        if text.startswith("gitdir:"):
            pointed = Path(text[len("gitdir:") :].strip())
            git_dir = pointed if pointed.is_absolute() else (root / pointed)
    branch = "detached"
    if git_dir is not None:
        try:
            ref = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
        except OSError:
            ref = ""
        if ref.startswith("ref: refs/heads/"):
            branch = ref[len("ref: refs/heads/") :]
    base = git_dir if git_dir is not None else root / ".pytest_cache"
    return base / "lop-affected" / re.sub(r"[^A-Za-z0-9._-]+", "-", branch)


def record_path(root: Path, head: str, targets: Sequence[str]) -> Path:
    sha, plus, rest = head.partition("+")
    return record_dir(root) / f"{sha[:12]}{plus}{rest}-{selection_hash(targets)}.jsonl"


@dataclass
class Record:
    """What an on-disk record proves, across every attempt in it."""

    attempts: int = 0
    collected: set[str] = field(default_factory=set)
    done: dict[str, str] = field(default_factory=dict)
    crashed: set[str] = field(default_factory=set)
    #: Ids that crashed and were later re-run to an outcome (id -> outcome).
    #: Kept apart from `crashed` (which is "not done"): the re-run decides the
    #: verdict, but the evidence still owes the reader the crash.
    recovered: dict[str, str] = field(default_factory=dict)
    internalerror: bool = False
    #: (collected, done) of the LAST attempt alone.
    last: tuple[int, int] = (0, 0)
    #: Non-empty: why this record must not be reused.
    stale: str = ""

    @property
    def remainder(self) -> set[str]:
        return self.collected - set(self.done)

    @property
    def complete(self) -> bool:
        return bool(self.collected) and not self.remainder

    def counts(self) -> dict[str, int]:
        tally: dict[str, int] = {}
        for outcome in self.done.values():
            tally[outcome] = tally.get(outcome, 0) + 1
        return tally


def read_record(path: Path, head: str, selection: str) -> Record | None:
    """Parse `path`, or None when it does not exist.

    Every attempt line must carry this head and selection hash; any other is
    `stale` (the key is in the file name, but a renamed or hand-copied file
    must still not lend its results to another tree). A torn last line (the
    write a kill interrupted) is skipped.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    record = Record()
    last_collected = last_done = 0
    for line in text.splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        kind = entry.get("kind") if isinstance(entry, dict) else None
        if kind == "attempt":
            record.attempts += 1
            last_collected = last_done = 0
            if entry.get("head") != head or entry.get("selection") != selection:
                record.stale = (
                    f"recorded for head {_short(str(entry.get('head')))} selection "
                    f"{entry.get('selection')}, not {_short(head)} {selection}"
                )
        elif kind == "collected":
            ids = [i for i in entry.get("ids", ()) if isinstance(i, str)]
            record.collected.update(ids)
            last_collected += len(ids)
        elif kind == "done" and isinstance(entry.get("nodeid"), str):
            outcome = str(entry.get("outcome", "passed"))
            record.done[entry["nodeid"]] = outcome
            if entry["nodeid"] in record.crashed:
                record.crashed.discard(entry["nodeid"])
                record.recovered[entry["nodeid"]] = outcome
            last_done += 1
        elif kind == "crashed" and isinstance(entry.get("nodeid"), str):
            record.crashed.add(entry["nodeid"])
            record.recovered.pop(entry["nodeid"], None)
        elif kind == "internalerror":
            record.internalerror = True
    if record.attempts == 0:
        record.stale = "no attempt header"
    record.last = (last_collected, last_done)
    return record


def claim_record(path: Path) -> tuple[int | None, str]:
    """(lock fd, '') once this run owns `path`; (None, why not) when another does.

    WHY: two runs of one head and selection share one record file, and the
    plugin appends to it through an O_APPEND handle opened at its start. A
    second run (e.g. queued behind the first for the heavy slot) used to
    truncate the file in `start_attempt` while the first was still writing:
    the first lost its `collected` line, and both runs' totals then mixed the
    other's `done` lines (#5024's probe: "721 of 0 collected" and "751 of
    2315"). The second run is refused instead, before anything is touched:
    it would only repeat the same selection. Refused, never waited for: a
    waiter might itself hold the heavy slot the holder is queueing for.

    An flock on `<record>.lock`, held (by fd) until main() returns; the
    kernel drops it if this process dies, so a killed run never wedges the
    next. The holder's pid is written into the lock file only to name it. No
    fcntl (Windows): (-1, ''), no claim, as before.
    """
    try:
        import fcntl
    except ImportError:
        return -1, ""
    lock = path.with_suffix(".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        try:
            holder = os.read(fd, 32).decode("ascii", errors="replace").strip() or "?"
        finally:
            os.close(fd)
        return None, (
            f"another run of this head and selection (pid {holder}) is recording to "
            f"{_tilde(path)}; starting now would truncate its record under it. Let it "
            f"finish (`lop services heavy status` names a queued or running holder), then "
            f"run again or use {RESUME_HINT}"
        )
    os.ftruncate(fd, 0)
    os.write(fd, f"{os.getpid()}\n".encode())
    return fd, ""


def start_attempt(path: Path, head: str, selection: str, targets: int, resume: bool) -> None:
    """Write the attempt header: truncating for a fresh run, appending on resume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {
        "kind": "attempt",
        "head": head,
        "selection": selection,
        "targets": targets,
        "resume": resume,
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    # A kill can leave the last line torn (no newline); appending straight
    # after it would fuse this header into that unparsable line.
    torn = False
    if resume and path.exists() and path.stat().st_size:
        with path.open("rb") as tail:
            tail.seek(-1, os.SEEK_END)
            torn = tail.read(1) != b"\n"
    with path.open("a" if resume else "w", encoding="utf-8") as fh:
        fh.write(("\n" if torn else "") + json.dumps(header, sort_keys=True) + "\n")


def record_env(env: dict[str, str], path: Path, done_file: Path | None) -> None:
    """Load the progress plugin into the child (and its xdist workers) via the
    environment, so the pasteable pytest argv in the evidence is unchanged."""
    env[RECORD_ENV] = str(path)
    plugins = [p for p in env.get("PYTEST_PLUGINS", "").split(",") if p.strip()]
    env["PYTEST_PLUGINS"] = ",".join([*plugins, PLUGIN] if PLUGIN not in plugins else plugins)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(PLUGIN_DIR), *(p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p)]
    )
    if done_file is None:
        env.pop(DONE_ENV, None)
    else:
        env[DONE_ENV] = str(done_file)


#: How many earlier-attempt failures a resumed FAIL names before "+N more".
FAILED_SHOWN = 20


def _tally(outcomes: Iterable[str]) -> str:
    counts: dict[str, int] = {}
    for outcome in outcomes:
        counts[outcome] = counts.get(outcome, 0) + 1
    if len(counts) == 1:
        return next(iter(counts))
    return ", ".join(f"{n} {k}" for k, n in sorted(counts.items()))


def record_lines(record: Record, earlier: Record | None) -> list[str]:
    """The evidence's honest totals: earlier attempts + this one vs collected.

    `record.last` must be THIS attempt's own (collected, done); a resume that
    launched nothing passes a view with (0, 0), never the earlier record's.
    """
    total, done = len(record.collected), len(record.done)
    prior = len(earlier.done) if earlier is not None else 0
    # No collection on record: the total is unknown, never "of 0" (which
    # reads as "nothing was selected" next to hundreds of finished tests).
    of_total = (
        f"{done} of {total} collected"
        if record.collected
        else f"{done} done; collected total unknown (run ended before collection was recorded)"
    )
    lines = [
        f"- completed: {of_total}"
        # `this attempt` is what this attempt itself recorded, not done - prior:
        # if a done id were re-run, the two would disagree and the line shows it.
        + (f" ({prior} from earlier attempts + {record.last[1]} this attempt)" if earlier else "")
    ]
    if earlier is not None and earlier.collected:
        # The union identity the resume rests on: what the earlier attempts
        # collected must be what they finished plus what this one collected.
        expected = len(earlier.collected) - prior
        if record.last[0] != expected or total != len(earlier.collected):
            lines.append(
                f"- WARNING: this attempt collected {record.last[0]}, expected the "
                f"remainder {expected}; collected total moved to {total}"
            )
    if record.remainder:
        lines.append(
            f"- **INCOMPLETE**: {len(record.remainder)} not run; resume with {RESUME_HINT}"
        )
    if not record.collected:
        lines.append("- **INCOMPLETE**: the record has no collection (the run ended first)")
    if earlier is not None:
        # Done ids are deselected on resume, so an earlier failure is never
        # re-run here: this attempt's pytest output cannot show it. Name it.
        failing = sorted(i for i, o in earlier.done.items() if o in _FAILING)
        if failing:
            shown = ", ".join(f"`{i}`" for i in failing[:FAILED_SHOWN])
            more = len(failing) - FAILED_SHOWN
            lines.append(
                f"- failed in earlier attempts (not re-run): {shown}"
                + (f" +{more} more" if more > 0 else "")
            )
    if record.crashed:
        lines.append(f"- worker crashes (not done, re-run on resume): {len(record.crashed)}")
    if record.recovered:
        # The re-run's outcome is the verdict (a pass may PASS), but a crash
        # is a fact about this head a reader may need (a flaky OOM, a leak).
        lines.append(
            f"- crashed in an earlier attempt: {len(record.recovered)} "
            f"(re-run: {_tally(record.recovered.values())})"
        )
    if record.internalerror:
        lines.append("- pytest INTERNALERROR recorded")
    return lines


def union_rc(rc: int, record: Record) -> int:
    """This attempt's status, made to answer for the union it reports: an
    earlier attempt's failure or a remainder still unrun is not a pass."""
    if rc not in (0, 5):
        return rc
    if any(outcome in _FAILING for outcome in record.done.values()):
        return 1
    return 0 if record.complete else 1


def evidence_markdown(
    *,
    base: str,
    head: str,
    selection: Selection,
    command: Sequence[str],
    rc: int,
    counts: Mapping[str, int],
    wall: float,
    workers: tuple[int, str] | None = None,
    chunked: ChunkedResult | None = None,
    interpreter: Interpreter | None = None,
    tmp: ChildTmp | None = None,
    memory: MemoryBudget | None = None,
    record: tuple[Path, list[str]] | None = None,
    heavy: Sequence[str] = (),
) -> str:
    verdict = "PASS" if rc == 0 else f"FAIL (rc={rc})"
    tally = ", ".join(f"{n} {k}" for k, n in sorted(counts.items())) or "no pytest summary parsed"
    files = sum(1 for t in selection.targets if t.split("::", 1)[0].endswith(".py"))
    dirs = len(selection.targets) - files
    guards = sum(1 for t in selection.targets if t in GUARD_TESTS)
    named = ", ".join(f"`{p}`" for p in selection.unplaced)
    unplaced = f" ({len(selection.unplaced)} unplaced: {named})" if selection.unplaced else ""
    lines = [
        "## Targeted test evidence",
        "",
        # Explicit paths have no diff range, but the selection still depends
        # on the tree it was computed in: name the commit (QA Q3 on #3592).
        (
            f"- range: explicit paths at `{_short(head)}`"
            if base == EXPLICIT
            else f"- range: `{_short(base)}..{_short(head)}`"
        ),
        f"- changed paths: {len(selection.paths)}" + unplaced,
        f"- selected: {files} test files + {dirs} directories "
        f"(guards included: {guards}/{len(GUARD_TESTS)}; "
        f"tree-scan guards: {len(selection.tree_scans)})",
        f"- result: **{verdict}** — {tally}",
        f"- wall time: {wall:.1f} s",
    ]
    if workers is not None:
        lines.append(f"- workers: `-n {workers[0]}` ({workers[1]})")
    if memory is not None:
        lines.append(f"- memory budget: {memory.describe()}")
        if memory.warning():
            lines.append(f"- WARNING: {memory.warning()}")
    # The heavy-slot plan, then where pytest actually ran (see
    # `plan_heavy_run` / `containment_line`).
    lines.extend(f"- {line}" for line in heavy)
    if record is not None:
        lines.append(f"- record: `{_tilde(record[0])}`")
        lines.extend(record[1])
    if interpreter is not None:
        lines.append(f"- interpreter: {interpreter.describe()}")
    if tmp is not None:
        lines.append(f"- TMPDIR: {tmp.describe()}")
    if chunked is not None:
        # Chunked counts are a SUM of separate sessions, not one pytest run:
        # the block must say so, or a reader compares it with a combined run.
        lines.append(
            f"- mode: **chunked** — {chunked.invocations} serial pytest invocations, "
            "one per target, counts summed; the command below ran once per target"
        )
        if chunked.failed:
            lines.append("- failing targets: " + ", ".join(f"`{t}`" for t in chunked.failed))
    lines += ["", "```sh", " ".join(_display(command)), "```"]
    lines.extend(f"\n> warning: {w}" for w in selection.warnings)
    if selection.wide:
        lines.append(f"\n> {wide_directive(selection.wide)}")
    return "\n".join(lines) + "\n"


def _short(rev: str) -> str:
    """A 12-char SHA, keeping a `+worktree` (uncommitted changes) suffix."""
    sha, plus, rest = rev.partition("+")
    return (sha[:12] if re.fullmatch(r"[0-9a-f]{13,}", sha) else sha) + plus + rest


def _display(command: Sequence[str]) -> list[str]:
    # A leading `~/` stays unquoted so the pasted command still expands it.
    return [
        "~/" + shlex.quote(token[2:]) if token.startswith("~/") else shlex.quote(token)
        for token in command
    ]


def _shown_python(python: str, root: Path) -> str:
    """The interpreter as the evidence prints it: root-relative when inside
    the checkout (`.venv/bin/python`, as the Makefile used to spell it), else
    home-relative, never an absolute home path."""
    try:
        return str(Path(os.path.abspath(python)).relative_to(root))
    except ValueError:
        return _tilde(python)


def _git_out(root: Path, *args: str) -> str:
    rc, out, _ = ci_scope._git(list(args), cwd=root)
    return out.strip() if rc == 0 else ""


def _head_identity(root: Path) -> str:
    """HEAD's SHA, `+worktree` when the tree has uncommitted changes."""
    head = _git_out(root, "rev-parse", "HEAD") or "HEAD"
    if _git_out(root, "status", "--porcelain"):
        head += "+worktree"
    return head


def _tilde(path: str | Path) -> str:
    """`path` with the home prefix spelled `~`: the evidence block is pasted
    into PRs, which must not carry an absolute home path."""
    text = str(path)
    home = os.path.expanduser("~")
    if home not in ("", "/", "~") and (text == home or text.startswith(home + os.sep)):
        return "~" + text[len(home) :]
    return text


# --- the child's temp dir ---------------------------------------------------
#
# WHY: a confined or write-confined shell sets TMPDIR=<session root>/tmp
# (local_operator/tools/builtin.py, the `temp_owner` injection), and pytest
# builds `tmp_path` under it as `<TMPDIR>/pytest-of-<user>/pytest-<N>/<test>0/`.
# A test that binds an AF_UNIX socket there then needs ~145 bytes against the
# kernel's `sun_path` limit (~103 usable on macOS, 107 on Linux; see
# tests/conftest.py's broker sweep), so every socket test fails for a reason CI
# never sees. The child therefore gets a fresh, private, SHORT directory:
# `/tmp/lt-XXXXXXXX` is 16 bytes, and mkdtemp creates it 0700 so another user
# on a shared host cannot read or pre-plant files in it. Deliberately NOT
# `tempfile.gettempdir()` (that is the long inherited value) and NOT resolved
# (macOS's /tmp -> /private/tmp would add 8 bytes for nothing).

SHORT_TMP_PARENT = "/tmp"
SHORT_TMP_PREFIX = "lt-"
_TMP_VARS = ("TMPDIR", "TMP", "TEMP")


@dataclass
class ChildTmp:
    """The temp dir the child pytest runs with, and what became of it."""

    path: str
    private: bool
    warning: str = ""
    outcome: str = "in use"

    def describe(self) -> str:
        size = len(os.fsencode(self.path))
        if self.private:
            return f"private `{self.path}` ({size} bytes, mode 0700), {self.outcome}"
        return f"inherited `{_tilde(self.path)}` ({size} bytes) — {self.warning}"


def make_child_tmp(env: dict[str, str]) -> ChildTmp:
    """Point `env`'s TMPDIR/TMP/TEMP at a fresh private dir under /tmp.

    When /tmp is not writable (a write-confined sandbox refuses it), `env` is
    left alone and the returned warning names the byte length of the path the
    child WILL use, so a later "AF_UNIX path too long" has its cause on screen.
    """
    try:
        path = tempfile.mkdtemp(prefix=SHORT_TMP_PREFIX, dir=SHORT_TMP_PARENT)
    except OSError as exc:
        inherited = env.get("TMPDIR") or tempfile.gettempdir()
        size = len(os.fsencode(inherited))
        warning = (
            f"cannot create a private temp dir under {SHORT_TMP_PARENT} "
            f"({exc.strerror or exc}); the child keeps TMPDIR={_tilde(inherited)} "
            f"({size} bytes), so tmp_path AF_UNIX socket tests may exceed the "
            "~103-byte sun_path limit"
        )
        return ChildTmp(path=inherited, private=False, warning=warning, outcome="not ours")
    for name in _TMP_VARS:
        env[name] = path
    return ChildTmp(path=path, private=True)


def remove_child_tmp(tmp: ChildTmp) -> None:
    """Remove a private dir (never an inherited one) and record the outcome."""
    if not tmp.private:
        return
    if not os.path.lexists(tmp.path):
        tmp.outcome = "already gone"
        return
    try:
        rmtree_owner_writable(tmp.path)
    except OSError as exc:
        tmp.outcome = f"NOT removed ({exc.strerror or exc})"
    else:
        tmp.outcome = "removed"


# WHY a retrying rmtree: tests may leave read-only directories behind (the
# always-run guard tests/unit/team_bridge/test_responder_jail.py leaves a 0500
# one), and a plain `shutil.rmtree` then fails with EACCES on the first entry
# inside it and leaked the whole private dir on every Linux run. This mirrors
# `_pytest.pathlib.rm_rf`: on a PermissionError add the owner's rwx bits and
# retry, once per (operation, path). Two constraints keep it safe:
#   * only directories INSIDE the dir we created are ever chmodded, and each
#     is lstat'd first, so a symlink (to anywhere) is never chmodded or
#     followed; `shutil.rmtree` itself unlinks symlinks without following.
#   * a second failure on the same path re-raises: no unbounded retry loop.


def rmtree_owner_writable(top: str) -> None:
    """`shutil.rmtree(top)`, restoring owner write bits inside `top` as needed."""
    top_abs = os.path.abspath(top)
    retried: set[tuple[str, str]] = set()

    def inside(path: str) -> bool:
        candidate = os.path.abspath(path)
        return candidate == top_abs or candidate.startswith(top_abs + os.sep)

    def make_owner_rwx(path: str) -> bool:
        if not inside(path):
            return False
        try:
            mode = os.lstat(path).st_mode
        except OSError:
            return False
        if not stat.S_ISDIR(mode):
            return False
        os.chmod(path, stat.S_IMODE(mode) | stat.S_IRWXU)
        return True

    def on_error(func: Callable[..., object], path: str, exc: BaseException) -> None:
        if isinstance(exc, FileNotFoundError):
            return
        key = (getattr(func, "__name__", repr(func)), os.path.abspath(path))
        if not isinstance(exc, PermissionError) or key in retried:
            raise exc
        retried.add(key)
        if func in (os.unlink, os.remove, os.rmdir):
            # Removing an entry needs write+search on the directory holding it.
            if not make_owner_rwx(os.path.dirname(path)):
                raise exc
            func(path)
        else:
            # Opening or listing `path` itself was refused (a 0000 or 0300
            # dir): make it readable and remove it here, so the parent's
            # rmdir that follows finds it gone.
            if not make_owner_rwx(path):
                raise exc
            remove(path)

    def remove(path: str) -> None:
        if sys.version_info >= (3, 12):
            shutil.rmtree(path, onexc=on_error)
        else:  # the Makefile may launch this with an older python3
            shutil.rmtree(path, onerror=lambda f, p, info: on_error(f, p, info[1]))

    remove(top)


# --- the child's interpreter ------------------------------------------------
#
# WHY: AGENTS.md: "Every feature worktree owns its own venv". An editable
# install resolves `local_operator` through a finder holding ONE hard-coded
# source root, so another checkout's venv runs pytest against this tree while
# every real child process (spawned with `-P`, no PYTHONPATH) imports the OTHER
# tree — measured: 3 failures in test_ambient_env_isolation from exactly that.
# Injecting PYTHONPATH would only hide it from the parent and defeat
# tests/tree_identity.py. So there is no fallback chain: `--python`, then
# `$TEST_PYTHON`, then `<root>/.venv`, and an interpreter that is missing, too
# old, lacks pytest/xdist, or imports `local_operator` from anywhere but
# `<root>` is refused with exit 2 and the commands that build the right one.
# Green evidence for code that never ran is worse than no evidence.

TEST_PYTHON_ENV = "TEST_PYTHON"
_VENV_PYTHON = ("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")
#: Imported by the probe: the run needs both (`-n` is always passed).
_REQUIRED_MODULES = ("pytest", "xdist")


@dataclass
class Interpreter:
    path: str
    source: str
    #: False only for the default `<root>/.venv` when it does not exist yet: a
    #: listing still shows the command, a run refuses.
    present: bool = True
    imported_from: str = ""
    version: str = ""

    def describe(self) -> str:
        line = f"`{_tilde(self.path)}` ({self.source})"
        if self.version:
            line += f", Python {self.version}"
        if self.imported_from:
            line += f"; `local_operator` from `{_tilde(self.imported_from)}`"
        return line


def _venv_python(checkout: Path) -> Path:
    return checkout.joinpath(".venv", *_VENV_PYTHON)


def _executable(name: str) -> str | None:
    """`name` as a runnable interpreter path (PATH lookup for a bare name)."""
    return shutil.which(name)


def resolve_interpreter(
    root: Path, explicit: str | None, env: Mapping[str, str]
) -> Interpreter | str:
    """The pytest interpreter, or an error message for a named one that is
    not executable (never a silent fall-through to a different one)."""
    if explicit:
        found = _executable(explicit)
        if found is None:
            return f"--python {explicit!r} is not an executable interpreter"
        return Interpreter(os.path.abspath(found), "--python")
    named = env.get(TEST_PYTHON_ENV, "").strip()
    if named:
        found = _executable(named)
        if found is None:
            return f"${TEST_PYTHON_ENV}={named!r} is not an executable interpreter"
        return Interpreter(os.path.abspath(found), f"${TEST_PYTHON_ENV}")
    own = _venv_python(root)
    return Interpreter(str(own), "this checkout's .venv", present=os.access(own, os.X_OK))


_REQUIRES_PYTHON = re.compile(r'^\s*requires-python\s*=\s*["\']\s*>=\s*(\d+)\.(\d+)', re.MULTILINE)


def required_python(root: Path) -> tuple[int, int] | None:
    """pyproject's `requires-python = ">=X.Y"` floor. A regex, not tomllib:
    this script must still run (and print its refusal) on a python3 < 3.11."""
    try:
        text = (root / "pyproject.toml").read_text(encoding="utf-8")
    except OSError:
        return None
    found = _REQUIRES_PYTHON.search(text)
    return (int(found.group(1)), int(found.group(2))) if found else None


#: Measured 2026-12-09 on Linux: one `uv venv` + `uv pip install -e ".[all,dev]"`
#: into a fresh copy of the tree, warm uv cache: 6.7 s wall, 233 MB (tmpfs, so
#: copied, not hard-linked from the cache).
SETUP_COST = "about 7 s and 230 MB on a warm uv cache"


def setup_command(root: Path) -> str:
    """One line, pasteable from anywhere, that builds `<root>`'s own venv."""
    floor = required_python(root)
    version = f"{floor[0]}.{floor[1]}" if floor else "3"
    return (
        f"cd {_display([_tilde(root)])[0]} && uv venv --python {version} .venv && "
        'uv pip install -e ".[all,dev]" --python .venv/bin/python'
    )


#: Version first and WITHOUT `-P`: `-P` is 3.11+, and an older python3 must be
#: refused for its version, not for an "unknown option".
_VERSION_PROBE = "import sys; print('%d.%d.%d' % tuple(sys.version_info[:3]))"
#: The identity half is tests/tree_identity.py's probe (`-P`, find_spec, no
#: application code), run with the child's own environment.
_IDENTITY_PROBE = (
    "import importlib.util as u\n"
    "s = u.find_spec('local_operator')\n"
    "print('origin=' + (s.origin if s and s.origin else ''))\n"
    f"for m in {_REQUIRED_MODULES!r}:\n"
    "    try:\n"
    "        __import__(m)\n"
    "    except Exception as e:\n"
    "        print('missing=%s (%s)' % (m, type(e).__name__))\n"
)


def _probe(argv: Sequence[str], root: Path, env: Mapping[str, str]) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            list(argv),
            cwd=root,
            env=dict(env),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return 1, "", str(exc)
    return proc.returncode, proc.stdout, proc.stderr


def check_interpreter(chosen: Interpreter, root: Path, env: Mapping[str, str]) -> list[str]:
    """Why `chosen` cannot run this checkout's tests (empty: it can). Fills in
    its version and import origin for the evidence."""
    if not chosen.present:
        return [f"{_tilde(chosen.path)} does not exist"]
    python = chosen.path
    rc, out, err = _probe([python, "-c", _VERSION_PROBE], root, env)
    found = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", out.strip())
    if rc != 0 or not found:
        return [f"could not report its version ({(err.strip().splitlines() or ['no output'])[-1]})"]
    chosen.version = out.strip()
    floor = required_python(root)
    if floor and (int(found.group(1)), int(found.group(2))) < floor:
        return [f"is Python {chosen.version}; pyproject.toml requires >={floor[0]}.{floor[1]}"]
    rc, out, err = _probe([python, "-P", "-c", _IDENTITY_PROBE], root, env)
    if rc != 0:
        return [f"probe failed ({(err.strip().splitlines() or ['no output'])[-1]})"]
    problems: list[str] = []
    origin = ""
    for line in out.splitlines():
        if line.startswith("origin="):
            origin = line[len("origin=") :]
        elif line.startswith("missing="):
            problems.append(f"cannot import {line[len('missing=') :]}")
    wanted = (root / "local_operator").resolve()
    seen = Path(origin).resolve().parent if origin else None
    if seen != wanted:
        where = _tilde(origin) if origin else "nowhere (not installed)"
        problems.insert(0, f"imports `local_operator` from {where}, not from {_tilde(wanted)}")
    chosen.imported_from = origin
    return problems


# --- stopping the child -----------------------------------------------------
#
# WHY: a signal that reaches only this script (`kill -INT <pid>`, a closing
# terminal) used to unwind straight into the TMPDIR removal while run_bounded
# and pytest kept running in the dir being deleted. Now any exception or
# signal first forwards a signal to the child's process group, waits a bounded
# time, SIGKILLs the group, and only then lets the cleanup run.

_CAN_SIGNAL_GROUPS = hasattr(os, "killpg")

#: The wait between the forwarded signal and SIGKILL. Derived, not guessed:
#: run_bounded answers a forwarded signal by forwarding it to pytest's group,
#: then SIGTERM, `--grace` (its DEFAULT_GRACE_SECONDS, 10 s) and SIGKILL, all
#: within `grace + 2 * _CLEANUP_PROOF_SECONDS` (3.0 s) = 16 s. Killing
#: run_bounded sooner would orphan pytest's group, which only it can reap.
CHILD_STOP_SECONDS = 20.0

#: The same wait when the child is `lop services heavy run`: it forwards the
#: signal to its scope (run_bounded and pytest inside), waits its
#: SIGNAL_GRACE_S (10 s), SIGKILLs the scope, waits up to KILL_WAIT_S (10 s)
#: for the cgroup to go and RESULT_SETTLE_S (3 s) for systemd, then releases
#: the slot: 23 s (local_operator/heavy_scope.py). Killing it at 20 s could
#: cut that short; 30 s leaves it room to finish and free the slot itself.
HEAVY_CHILD_STOP_SECONDS = 30.0

#: Signals that unwind a run (SIGINT already raises KeyboardInterrupt).
_UNWIND_SIGNALS = tuple(
    getattr(signal, name) for name in ("SIGTERM", "SIGHUP") if hasattr(signal, name)
)


class _Signalled(BaseException):
    """Raised by our handler so `finally` blocks run on SIGTERM/SIGHUP (the
    default disposition would kill this process and skip them)."""

    def __init__(self, signum: int) -> None:
        super().__init__(signum)
        self.signum = signum


def _raise_signalled(signum: int, _frame: object) -> None:
    raise _Signalled(signum)


def _raise_on_signals() -> dict[int, object]:
    if threading.current_thread() is not threading.main_thread():
        return {}
    return {sig: signal.signal(sig, _raise_signalled) for sig in _UNWIND_SIGNALS}


def _restore_signals(previous: Mapping[int, object]) -> None:
    for sig, handler in previous.items():
        signal.signal(sig, handler)  # type: ignore[arg-type]


def _stop_signal(exc: BaseException) -> int:
    if isinstance(exc, _Signalled):
        return exc.signum
    if isinstance(exc, KeyboardInterrupt):
        return signal.SIGINT
    return signal.SIGTERM


def stop_child(proc: subprocess.Popen[str], signum: int, grace: float = CHILD_STOP_SECONDS) -> str:
    """Signal `proc`'s group, wait up to `grace`, then SIGKILL the group.

    Only while `proc` is unreaped: until we reap the leader its pid (= the
    group id) cannot be reused, so the group signalled is still ours. Repeat
    signals are ignored for this bounded window — a second Ctrl-C must not
    unwind into the cleanup with the child still running."""
    if proc.poll() is not None:
        return "already exited"
    ignored: dict[int, object] = {}
    if threading.current_thread() is threading.main_thread():
        ignored = {
            sig: signal.signal(sig, signal.SIG_IGN) for sig in (signal.SIGINT, *_UNWIND_SIGNALS)
        }
    try:
        send = (lambda sig: os.killpg(proc.pid, sig)) if _CAN_SIGNAL_GROUPS else proc.send_signal
        try:
            send(signum)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=grace)
            return f"stopped on signal {signum}"
        except subprocess.TimeoutExpired:
            try:
                send(signal.SIGKILL if _CAN_SIGNAL_GROUPS else signal.SIGTERM)
            except ProcessLookupError:
                pass
            proc.wait()
            return f"killed after {grace:g}s"
    finally:
        _restore_signals(ignored)


def _nonnegative_int(text: str) -> int:
    """argparse type for MiB: a negative ceiling has no meaning, and run_bounded
    refuses one, so it is an argument error here rather than a planned run."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid int value: {text!r}") from None
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {value}")
    return value


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("paths", nargs="*", help="explicit repo-relative paths (skips git)")
    parser.add_argument(
        "--since", default="origin/main", help="base rev; its merge base with HEAD is used"
    )
    parser.add_argument(
        "--root", default=None, help="repository root (default: this script's repo)"
    )
    parser.add_argument(
        "--guards",
        action="store_true",
        help="print GUARD_TESTS one per line (with --run: run only them)",
    )
    parser.add_argument(
        "--no-guards", action="store_true", help="omit the guard list from the selection"
    )
    parser.add_argument(
        "--run", action="store_true", help="run the selection through run_bounded.py"
    )
    parser.add_argument(
        "--evidence", action="store_true", help="run, then print the PR evidence block"
    )
    parser.add_argument(
        "--python",
        default=None,
        help=(
            f"interpreter for pytest (default: ${TEST_PYTHON_ENV}, else <root>/.venv; "
            "it must import this checkout's local_operator)"
        ),
    )
    parser.add_argument(
        "--timeout", type=int, default=DEFAULT_TIMEOUT, help="run_bounded bound, seconds"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        metavar="N",
        help=(
            f"xdist workers for --run/--evidence (0 = in-process); default "
            f"${WORKERS_ENV}, else min({MAX_DEFAULT_WORKERS}, cpus, targets, "
            f"(memory budget - {CONTROLLER_MB}) / {PER_WORKER_MB} MiB), "
            f"0 at <= {SERIAL_TARGETS} targets"
        ),
    )
    parser.add_argument(
        "--memory-mb",
        type=_nonnegative_int,
        default=None,
        metavar="MIB",
        help=(
            "run_bounded guard ceiling for --run/--evidence (0 = guard off); refused, "
            "as run_bounded refuses it, when it disables or widens a positive "
            f"${RESOLVED_MEMORY_MB_ENV}; default: that inherited budget (only "
            f"tightened to the cgroup's), else {CGROUP_SHARE:.0%}% of the cgroup "
            f"memory.max, else {AVAILABLE_SHARE:.0%}% of MemAvailable, else "
            f"{FALLBACK_BUDGET_MB}. Also sizes the default width"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="with --run/--evidence: print the budget, width, record and command; run nothing",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "continue an interrupted --run/--evidence: reuse the per-test record for "
            "this exact head and selection, run only what it has not finished"
        ),
    )
    parser.add_argument(
        "--chunk",
        action="store_true",
        help="run one pytest per target, serially, and sum the counts (lowest memory)",
    )
    parser.add_argument(
        "--no-heavy-run",
        action="store_true",
        help=(
            "with --run/--evidence: do not run under `lop services heavy run` (no "
            "heavy-job slot, no scope MemoryMax; run_bounded's sampled guard only). "
            "Default: wrapped whenever a `lop` with that command is on PATH "
            f"(or ${HEAVY_LOP_ENV})"
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    # Owns what the run holds until it returns, on every path (the record
    # claim, see `claim_record`): main() is also called in-process by tests.
    with contextlib.ExitStack() as held:
        return _main(argv, held)


def _main(argv: Sequence[str] | None, held: contextlib.ExitStack) -> int:
    args = _parse_args(argv)
    root = Path(args.root).resolve() if args.root else ci_scope.default_root(Path(__file__))

    if args.guards and not (args.run or args.evidence):
        print("\n".join(GUARD_TESTS))
        return 0

    if args.guards:
        # `--guards --run`: the guard list alone, as ci.yml's `guards` job runs
        # it (`make check-changed` uses this spelling for that job).
        paths = []
        base = head = "guards"
    elif args.paths:
        paths = [ci_scope._norm(p) for p in args.paths]
        base = EXPLICIT
        head = _head_identity(root)
    else:
        resolved = ci_scope.resolve_base(args.since, cwd=root)
        if resolved is None:
            print(
                f"affected_tests: cannot resolve base {args.since!r}; pass paths explicitly",
                file=sys.stderr,
            )
            return 2
        collected = ci_scope.collect_paths(resolved, local=True, cwd=root)
        if collected is None:
            print("affected_tests: git diff failed; pass paths explicitly", file=sys.stderr)
            return 2
        paths, base = collected, resolved
        head = _head_identity(root)

    selection = select(root, paths, include_guards=not args.no_guards)
    stream = sys.stderr if args.evidence else sys.stdout
    print(
        f"changed paths: {len(paths)}; selected targets: {len(selection.targets)} "
        f"(tree-scan guards: {len(selection.tree_scans)})",
        file=stream,
    )
    for target in selection.targets:
        print(f"  {target}  # {selection.reasons[target]}", file=stream)
    for rel in selection.unplaced:
        print(
            f"unplaced: {rel} (no name/import match and no mirroring tests/unit directory)",
            file=stream,
        )
    for warning in selection.warnings:
        print(f"WARNING: {warning}", file=stream)
    if selection.wide:
        print(wide_directive(selection.wide), file=stream)

    env = {k: v for k, v in os.environ.items() if not k.startswith("CMUX_")}
    chosen = resolve_interpreter(root, args.python, env)
    if isinstance(chosen, str):
        print(f"affected_tests: {chosen}", file=sys.stderr)
        return 2
    python = chosen.path
    shown_python = _shown_python(python, root)

    if not (args.run or args.evidence):
        command = pytest_command(selection.targets, shown_python)
        print("command: " + " ".join(_display(command)), file=stream)
        return 0
    if not selection.targets:
        print("nothing selected; nothing to run", file=stream)
        return 0

    problems = check_interpreter(chosen, root, env)
    if problems:
        print(
            f"affected_tests: refusing: {_tilde(python)} ({chosen.source}): "
            + "; ".join(problems)
            + ".\nEvery worktree runs its tests in its own venv (AGENTS.md). Build it with "
            + f"({SETUP_COST}):\n  "
            + setup_command(root)
            + f"\nor point ${TEST_PYTHON_ENV} / --python at an interpreter installed from it.",
            file=sys.stderr,
        )
        return 2
    print(f"interpreter: {chosen.describe()}", file=stream)

    try:
        memory = resolve_memory_budget(args.memory_mb, env)
    except ValueError as exc:
        # Before the record is touched and before any plan is printed: a
        # budget run_bounded refuses has no width, record or command to show.
        print(f"affected_tests: refusing: {exc}", file=sys.stderr)
        return 2
    print(f"memory budget: {memory.describe()}", file=stream)
    if memory.warning():
        print(f"WARNING: {memory.warning()}", file=sys.stderr)
    # A chunk is one target, so the default resolves to `-n0` per chunk; an
    # explicit --workers / env value still applies to each chunk as given.
    workers = resolve_workers(
        1 if args.chunk else len(selection.targets),
        override=args.workers,
        env=env,
        memory_mb=memory.sizing_mb,
    )
    print(f"workers: -n {workers[0]} ({workers[1]})", file=stream)
    heavy = plan_heavy_run(env, root, opt_out=args.no_heavy_run)
    print(heavy.line, file=stream)
    # Under heavy run the budget is ALWAYS passed explicitly, so the scope's
    # MemoryMax is this run's budget (the one that sized -n) rather than
    # whatever heavy_scope would derive on its own; an inherited budget kept
    # as-is is the same number, which run_bounded accepts. 0 (guard off by
    # choice) stays 0: heavy_scope then sets no MemoryMax either.
    guard_flag = memory.ceiling_mb if heavy.wrapped else memory.flag

    record_head = head if base not in ("guards",) else _head_identity(root)
    selection_key = selection_hash(selection.targets)
    path = record_path(root, record_head, selection.targets)
    if not args.dry_run:
        # Before the resume read, so no other run is mid-write when it reads.
        claim, refused = claim_record(path)
        if claim is None:
            print(f"affected_tests: refusing: {refused}", file=sys.stderr)
            return 2
        if claim >= 0:
            held.callback(os.close, claim)
    earlier: Record | None = None
    if args.resume:
        found = read_record(path, record_head, selection_key)
        if "+" in record_head:
            print(
                "resume: refused, the tree has uncommitted changes (a record cannot "
                "prove the same content); running everything",
                file=stream,
            )
        elif found is None:
            print("resume: no record for this head and selection; running everything", file=stream)
        elif found.stale:
            print(
                f"resume: stale record not reused ({found.stale}); running everything", file=stream
            )
        else:
            earlier = found
            then = "nothing left to run" if found.complete else "running the remainder"
            print(
                f"resume: {len(found.done)} done of {len(found.collected)} collected in "
                f"{found.attempts} earlier attempt(s); {then}",
                file=stream,
            )
    print(
        f"record: {_tilde(path)} (after an interrupted run, re-run with {RESUME_HINT})",
        file=stream,
    )
    if args.dry_run:
        # Everything above is what a real run resolves and prints; stop before
        # the record is touched or anything is launched.
        planned = bounded_command(
            pytest_command(selection.targets, shown_python, workers[0]),
            shown_python,
            args.timeout,
            guard_flag,
            *launch_argv(heavy, env)[:2],
        )
        shown = [_tilde(token) for token in planned]
        print("dry run, not launched: " + " ".join(_display(shown)), file=stream)
        return 0

    #: Where each pytest session ran, as it printed it (see `containment_line`).
    seen_cgroups: list[dict[str, str]] = []
    #: (heavy run pid, launch wall time, exit status) per launch, to find
    #: heavy run's release row afterwards (see `heavy_outcome_lines`).
    launches: list[tuple[int, float, int]] = []

    def run(targets: Sequence[str]) -> tuple[int, str]:
        prefix, restore, launch_env = launch_argv(heavy, env)
        # Whole seconds down: the audit row's ts is rounded to milliseconds.
        launched_at = float(int(time.time()))
        proc = subprocess.Popen(
            bounded_command(
                pytest_command(targets, python, workers[0]),
                python,
                args.timeout,
                guard_flag,
                prefix,
                restore,
            ),
            cwd=root,
            env=launch_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            # Its own group, so a stop can signal run_bounded's group as a
            # whole and a terminal Ctrl-C reaches it once, through us.
            start_new_session=_CAN_SIGNAL_GROUPS,
            # The caller's heavy-lease fd, so heavy run shares that slot
            # instead of queueing behind our own caller (see NESTING).
            pass_fds=heavy.pass_fds,
        )
        captured: list[str] = []
        assert proc.stdout is not None
        out = proc.stdout

        def pump() -> None:
            for line in out:
                captured.append(line)
                stream.write(line)

        # Read on a thread so the main thread can be interrupted in wait()
        # and still keep the pipe drained while the child shuts down.
        reader = threading.Thread(target=pump, name="affected-tests-output", daemon=True)
        reader.start()
        try:
            rc = proc.wait()
        except BaseException as exc:
            stop_child(
                proc,
                _stop_signal(exc),
                HEAVY_CHILD_STOP_SECONDS if heavy.wrapped else CHILD_STOP_SECONDS,
            )
            reader.join(timeout=5)
            raise
        reader.join()
        output = "".join(captured)
        seen_cgroups.extend(parse_cgroup_lines(output))
        launches.append((proc.pid, launched_at, rc))
        return rc, output

    if earlier is not None and earlier.complete:
        # Everything collected is already done: there is nothing to launch,
        # and the verdict is the record's alone.
        print("resume: nothing launched; verdict from the record", file=stream)
        command = pytest_command(selection.targets, shown_python, workers[0])
        rc = union_rc(0, earlier)
        # This attempt ran nothing: its own view is (0, 0). Passing `earlier`
        # as both sides would count its totals twice and trip the union check.
        summary = record_lines(replace(earlier, last=(0, 0)), earlier)
        for line in summary:
            print(f"record {line[2:]}", file=stream)
        if args.evidence:
            print(
                evidence_markdown(
                    base=base,
                    head=head,
                    selection=selection,
                    command=command,
                    rc=rc,
                    counts=earlier.counts(),
                    wall=0.0,
                    workers=workers,
                    interpreter=chosen,
                    memory=memory,
                    record=(path, summary),
                    heavy=[heavy.line, "pytest cgroup: nothing launched"],
                )
            )
        return rc

    done_file: Path | None = None
    if earlier is not None and earlier.done:
        done_file = path.with_suffix(".done")
        done_file.write_text("".join(f"{nodeid}\n" for nodeid in sorted(earlier.done)))
    start_attempt(path, record_head, selection_key, len(selection.targets), earlier is not None)
    record_env(env, path, done_file)

    tmp = make_child_tmp(env)
    if tmp.warning:
        print(f"WARNING: {tmp.warning}", file=sys.stderr)
    started = time.monotonic()
    chunked: ChunkedResult | None = None
    previous = _raise_on_signals()
    try:
        if args.chunk:
            chunked = run_chunked(selection.targets, lambda target: run([target]))
            rc, counts = chunked.rc, chunked.counts
            command = pytest_command(["<target>"], shown_python, workers[0])
        else:
            rc, output = run(selection.targets)
            counts = parse_counts(output)
            command = pytest_command(selection.targets, shown_python, workers[0])
    finally:
        _restore_signals(previous)
        # Also on a failure, Ctrl-C or SIGTERM/SIGHUP — and only AFTER
        # `run` has stopped the child (above): a leaked /tmp/lt-* dir per run
        # adds up on a host ~25 sessions share, and removing it under a live
        # pytest breaks that run's teardown.
        remove_child_tmp(tmp)
    wall = time.monotonic() - started
    print(f"TMPDIR: {tmp.describe()}", file=stream)
    final = read_record(path, record_head, selection_key) or Record()
    if earlier is not None:
        # A resumed verdict answers for the union, not this attempt alone.
        rc, counts = union_rc(rc, final), final.counts()
    summary = record_lines(final, earlier)
    for line in summary:
        print(f"record {line[2:]}", file=stream)
    contained = containment_line(heavy, seen_cgroups, env, rc)
    print(contained, file=stream)
    outcome = heavy_outcome_lines(heavy, env, launches)
    for line in outcome:
        print(line, file=sys.stderr)
    if args.evidence:
        print(
            evidence_markdown(
                base=base,
                head=head,
                selection=selection,
                command=command,
                rc=rc,
                counts=counts,
                wall=wall,
                workers=workers,
                chunked=chunked,
                interpreter=chosen,
                tmp=tmp,
                memory=memory,
                record=(path, summary),
                heavy=[heavy.line, contained, *outcome],
            )
        )
    return rc


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except _Signalled as stopped:
        # The child is stopped and the TMPDIR removed by now; exit the way a
        # signalled process reports it, without a traceback.
        raise SystemExit(128 + stopped.signum) from None
    except KeyboardInterrupt:
        raise SystemExit(128 + signal.SIGINT) from None
