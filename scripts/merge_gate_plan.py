#!/usr/bin/env python3
"""Risk-tiered PR Merge Gate planner for `.github/workflows/full-suite.yml`.

WHY THIS EXISTS (GH #4074)
--------------------------
Running all 6 unit shards + 2 e2e shards (~207-233 runner-min) on every PR
merge gate burned ~9,900 weekday runner-min/day even for 1-line test fixes and
localized product edits, while the ultra-narrow `fixture_lane.py` fired on <2%
of PRs and still spawned 5 idle VMs plus the full e2e matrix.

This planner classifies every pull request diff into one of five explicit risk
tiers, emits dynamic shard arrays (`shards_json`, `e2e_shards_json`) so ZERO
idle VMs are ever booted, and writes LPT-balanced per-shard target lists to a
JSON plan artifact:

* **Tier 0 (`skip`)**: inert changes (`docs/**`, `mobile/web/**`, `extension/**`)
  or verified 1-line `release_bump` PRs -> 0 unit VMs, 0 e2e VMs.
* **Tier 1 (`tests-only`)**: changes confined to `tests/**`, inert docs, or
  non-infra `scripts/**` (no root/shared `conftest.py`) -> changed unit tests
  + direct importers + tests that scan the tree on 1 dynamic shard; targeted e2e
  only if `tests/e2e/**` or e2e-imported scripts changed.
* **Tier 2 (`scoped-prod`)**: standard non-hub `local_operator/**` / `i18n/**`
  PRs whose depth-1 + mirror selection fits within <=250 files and <=25% of
  unit suite weight -> 1-2 dynamic unit shards + 1 fast Linux e2e smoke shard
  ONLY when `tui/`, `session/`, `harness/`, `mcp/`, or `server/` is touched
  (`server/` also unions the desktop HTTP/ask e2e smoke files).
* **Tier 3A (`hub-subsystem`)**: high-churn hub files (`session/session.py`,
  `harness/types.py`, `harness/loop.py`, `tui/app.py`, `tui/local_operator.tcss`,
  `cli.py`, `session_factory.py`) or non-infra PRs with >25% fan-out -> owning
  subsystem unit tests + direct importers + curated Cross-Subsystem Core Smoke
  Pack on 2-4 dynamic shards + 1 fast Linux e2e smoke shard.
* **Tier 3B (`full`)**: hard denylist (`.github/**`, root/shared `conftest.py`,
  shard/watchdog plugins, CI scoping scripts, non-version `pyproject.toml`,
  `uv.lock`, core config/paths/types, unplaced product files, or PR label
  `run-full-suite`) OR any non-PR event OR any error -> full 6-shard unit suite
  + full 2-shard e2e suite.

BACKSTOP & TRUST
----------------
Any indirect cross-package regression that escapes Tier 2 / Tier 3A is caught
automatically by the 6-hourly rolling `main` batch (`41 */6 * * *`) and daily
nightly full matrix (`17 7 * * *`) with `red_range` reporting. The workflow
extracts this script and its stdlib siblings from the TESTED BASE (`HEAD^1`),
so a PR cannot weaken its own tier assignment. Any unexpected error fails SAFE
to Tier 3B (`full`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

if __package__:
    from . import affected_tests, ci_scope, pyright_scope, shard_tests
else:  # pragma: no cover - invoked directly by workflow steps
    import affected_tests
    import ci_scope
    import pyright_scope
    import shard_tests

GIT_TIMEOUT_S = 60
OPT_IN_FULL_LABEL = "run-full-suite"

#: Hard denylist paths that ALWAYS escalate to Tier 3B (full 6-shard + full e2e).
HARD_DENYLIST_PATHS: frozenset[str] = frozenset(
    {
        "conftest.py",
        "tests/conftest.py",
        "tests/unit/conftest.py",
        "tests/e2e/conftest.py",
        "tests/ci_order_owned_first.py",
        "tests/ci_test_cache.py",
        "tests/tree_identity.py",
        "scripts/ci_scope.py",
        "scripts/affected_tests.py",
        "scripts/test_cache.py",
        "scripts/shard_tests.py",
        "scripts/fast_gate_check.py",
        "scripts/merge_gate_plan.py",
        "scripts/pyright_scope.py",
        "scripts/run_bounded.py",
        "scripts/gate_merge_base.py",
        "uv.lock",
        "local_operator/__init__.py",
        "local_operator/paths.py",
        "local_operator/config.py",
        "local_operator/types.py",
    }
)

HARD_DENYLIST_PREFIXES: tuple[str, ...] = (
    ".github/",
    "tests/shard_",
)

#: High-churn business-logic hub files -> Tier 3A (owning subsystem + smoke pack).
HUB_FILES: frozenset[str] = frozenset(
    {
        "local_operator/session/session.py",
        "local_operator/harness/types.py",
        "local_operator/harness/loop.py",
        "local_operator/tui/app.py",
        "local_operator/tui/local_operator.tcss",
        "local_operator/cli.py",
        "local_operator/session_factory.py",
    }
)

#: The desktop HTTP server package: its routes (/answers, settings intents,
#: prompts, feed) are driven by the real-HTTP tests/e2e/test_desktop*.py suite,
#: not just by unit tests. PR #6089 touched only local_operator/server/ and
#: tests/unit/, planned Tier 2 with e2e=skip, and broke main's tui-e2e.
DESKTOP_SERVER_PREFIX = "local_operator/server/"

#: Product subtrees whose edits arm the 1-shard Linux e2e smoke check in Tier 2.
E2E_PROD_PREFIXES: tuple[str, ...] = (
    "local_operator/tui/",
    "local_operator/session/",
    "local_operator/harness/",
    "local_operator/mcp/",
    DESKTOP_SERVER_PREFIX,
)

#: Single product files outside those subtrees that arm the same e2e smoke. The
#: import-system finder is the whole lost-install path in one module: a PR touching
#: only it still needs the runtime-refresh e2e that proves a session outlives its
#: install.
E2E_PROD_FILES: frozenset[str] = frozenset({"local_operator/loaded_tree.py"})

E2E_TOUCHING_PREFIXES: tuple[str, ...] = (*E2E_PROD_PREFIXES, "tests/e2e/")

#: Above this many targeted e2e files, split across the full 2-shard e2e matrix.
MAX_SMOKE_E2E_FILES = 30

#: Scripts imported by tests/e2e/ (e.g. test_fork_e2e, test_mcp_failure_reaches_the_viewer_e2e).
E2E_IMPORTED_SCRIPTS: frozenset[str] = frozenset(
    {
        "scripts/probe_isolation.py",
        "scripts/visual_capture.py",
        "scripts/run_bounded.py",
    }
)

#: Whole-tree test readers that must accompany any Tier 1/2/3A selection when
#: files under ``tests/unit/`` changed.
GLOBAL_TEST_READERS: tuple[str, ...] = (
    "tests/unit/tools/test_ask_tool.py::test_no_test_still_pins_the_retired_refusal_sentence",
    "tests/unit/test_notification_isolation.py"
    "::test_no_test_nests_a_fixture_scoped_patch_under_the_opt_in",
)

#: Whole-tree static invariant readers covering long-lived Python trees
#: (``local_operator/**/*.py``, ``tests/unit/**/*.py``, ``tests/fd_readiness.py``).
#: Runs the whole file (3 tests: outside-allowlist scan, allowlisted-file
#: ``_SELECT_FD_LIMIT``/count guard, and spelling check) so edits to both
#: ordinary files (witness: PR #4887, job 146069920711) and allowlisted files
#: (including ``tests/fd_readiness.py``) are guarded without duplicating weight.
GLOBAL_LONG_LIVED_PY_READERS: tuple[str, ...] = ("tests/unit/test_no_select_select.py",)

#: The no-op consumer audit reads these sources with ``Path.read_text()``;
#: the import graph cannot see that dependency. Select the whole audit file.
STATIC_SOURCE_READERS: dict[str, str] = {
    "local_operator/session/runtime/serving.py": "tests/unit/tui/test_noop_consumers.py",
    "local_operator/tui/app.py": "tests/unit/tui/test_noop_consumers.py",
}

#: Files owning the six SERIAL_CONTROLS in full-suite.yml.
SERIAL_CONTROL_FILES: frozenset[str] = frozenset(
    {
        "tests/unit/test_session_factory.py",
        "tests/unit/network/test_membership_convergence.py",
    }
)

#: Curated Cross-Subsystem Core Smoke Pack for Tier 3A (~19 fast, high-signal files
#: spanning CLI, config, paths, session, harness, TUI, server, MCP, network, tools,
#: providers, skills, asks). Every entry is verified to exist by unit tests.
CORE_SMOKE_PACK: tuple[str, ...] = (
    "tests/unit/test_config.py",
    "tests/unit/test_paths.py",
    "tests/unit/test_cli_sessions_resume.py",
    "tests/unit/test_cli_stop.py",
    "tests/unit/session/test_session.py",
    "tests/unit/session/test_approval_policy.py",
    "tests/unit/harness/test_loop.py",
    "tests/unit/harness/test_types.py",
    "tests/unit/harness/test_approval.py",
    "tests/unit/tui/test_boot_wait.py",
    "tests/unit/tui/test_assistant_boundary.py",
    "tests/unit/server/test_server_app.py",
    "tests/unit/server/test_app_state_restore.py",
    "tests/unit/mcp/test_manager.py",
    "tests/unit/network/test_addresses.py",
    "tests/unit/tools/test_registry.py",
    "tests/unit/providers/test_controller.py",
    "tests/unit/skills/test_api.py",
    "tests/unit/asks/test_queue.py",
)

#: Curated fast Linux e2e smoke pack (~190 s serial total in tests/durations-e2e.json),
#: covering TUI boot, interactive turn, viewer attach, fork, MCP OAuth/failure,
#: session survival journal, ask tool, config propagation, and desktop API.
CORE_E2E_SMOKE: tuple[str, ...] = (
    "tests/e2e/test_tui_e2e.py",
    "tests/e2e/test_tui_boot_e2e.py",
    "tests/e2e/test_viewer_attach_e2e.py",
    "tests/e2e/test_fork_e2e.py",
    "tests/e2e/test_mcp_failure_reaches_the_viewer_e2e.py",
    "tests/e2e/test_mcp_oauth_rotation_e2e.py",
    "tests/e2e/test_session_survival_journal_e2e.py",
    "tests/e2e/test_ask_tool_e2e.py",
    "tests/e2e/test_config_propagation.py",
    "tests/e2e/test_desktop_api.py",
    "tests/e2e/test_viewer_cold_semantics_e2e.py",
    # The dearest entry (~100 s), and the only proof that a session outlives its own
    # install. A PR ran it only by editing this file, so a change to the runtime itself
    # could not be stopped by the 2026-12-21 failure: a removed install ending turns
    # with a raw import error.
    "tests/e2e/test_runtime_refresh_e2e.py",
)

#: Desktop HTTP/ask e2e files unioned into the Tier 2/3A Linux smoke target set
#: whenever `local_operator/server/` changes. CORE_E2E_SMOKE's lone desktop file
#: (`test_desktop_api.py`) never posts to `/answers`, so arming only CORE_E2E_SMOKE
#: would still miss an `/answers` contract break (#6089). ~60 s serial on top of
#: CORE_E2E_SMOKE; union is 16 files (< MAX_SMOKE_E2E_FILES), so 1 Linux shard.
DESKTOP_SERVER_E2E_SMOKE: tuple[str, ...] = (
    "tests/e2e/test_desktop_api.py",
    "tests/e2e/test_desktop_ask_control_only.py",
    "tests/e2e/test_desktop_ask_images.py",
    "tests/e2e/test_desktop_controls.py",
    "tests/e2e/test_desktop_sessions.py",
)

#: Tier 2 ceilings: above these, promote to Tier 3A (bounded subsystem + smoke).
TIER2_MAX_FILES = 250
TIER2_MAX_WEIGHT_FRACTION = 0.25
#: Single-shard weight threshold (serial test-seconds; ~25 test-min = ~4.2m wall on 6 workers).
ONE_SHARD_MAX_SECONDS = 1500.0
#: Cap for huge TUI subsystem in Tier 3A so shards stay well inside timeout.
TUI_HUB_MAX_FILES = 80
TUI_HUB_MAX_SECONDS = 2200.0
#: Cap for extra cross-subsystem direct importers of an individually high-fan-out
#: non-hub module inside Tier 3A (preserving owning-subsystem + mirror tests +
#: CORE_SMOKE_PACK while preventing 400-600 file fan-out explosions on 2 shards).
TIER3A_FANOUT_MAX_FILES = 80
TIER3A_FANOUT_MAX_SECONDS = 1200.0
#: Maximum unit shards emitted by Tier 3A when multi-subsystem selections exceed
#: ``2 * ONE_SHARD_MAX_SECONDS``.
TIER3A_MAX_SHARDS = 6


@dataclass(frozen=True)
class GatePlan:
    """Resolved merge-gate execution plan for one run."""

    tier: str  # "0" | "1" | "2" | "3a" | "3b" | "full"
    lane: str  # "skip" | "tiered" | "full"
    reason: str
    run_unit: bool
    shards: tuple[int, ...]
    unit_shards: tuple[tuple[str, ...], ...]
    e2e_mode: str  # "skip" | "smoke" | "full"
    run_e2e: bool
    e2e_shards: tuple[int, ...]
    e2e_targets: tuple[str, ...]
    run_serial_controls: bool
    projected_unit_seconds: float = 0.0

    def to_plan_json(self) -> dict[str, object]:
        return {
            "tier": self.tier,
            "lane": self.lane,
            "reason": self.reason,
            "run_unit": self.run_unit,
            "shards": list(self.shards),
            "unit_shards": [list(s) for s in self.unit_shards],
            "e2e_mode": self.e2e_mode,
            "run_e2e": self.run_e2e,
            "e2e_shards": list(self.e2e_shards),
            "e2e_targets": list(self.e2e_targets),
            "run_serial_controls": self.run_serial_controls,
            "projected_unit_seconds": round(self.projected_unit_seconds, 1),
        }


def _full_plan(tier: str, reason: str) -> GatePlan:
    return GatePlan(
        tier=tier,
        lane="full",
        reason=reason,
        run_unit=True,
        shards=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),
        unit_shards=(),
        e2e_mode="full",
        run_e2e=True,
        e2e_shards=(0, 1, 2, 3),
        e2e_targets=(),
        run_serial_controls=True,
    )


def _skip_plan(reason: str) -> GatePlan:
    # Emit a non-empty placeholder matrix `[0]` alongside `run_unit=False` /
    # `run_e2e=False` so `fromJSON(...)` never sees an empty JSON array even if
    # GitHub validates matrix schema eagerly; the job `if:` skips it with 0 VMs.
    return GatePlan(
        tier="0",
        lane="skip",
        reason=reason,
        run_unit=False,
        shards=(0,),
        unit_shards=(),
        e2e_mode="skip",
        run_e2e=False,
        e2e_shards=(0,),
        e2e_targets=(),
        run_serial_controls=False,
    )


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["GIT_NO_LAZY_FETCH"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    return subprocess.run(
        ["git", "-c", "core.quotePath=false", *args],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=GIT_TIMEOUT_S,
        check=False,
    )


def _changed_paths(root: Path, base: str, head: str) -> list[str] | None:
    """Both sides of renames, POSIX-normalized; None on git failure."""
    verify = _git(root, "rev-parse", "--verify", "--quiet", f"{base}^{{commit}}")
    if verify.returncode != 0:
        return None
    proc = _git(root, "diff", "--name-status", "-z", "-M", base, head)
    if proc.returncode != 0:
        return None
    parts = [p for p in proc.stdout.split("\0") if p]
    paths: list[str] = []
    i = 0
    while i < len(parts):
        status = parts[i]
        if status[:1] in ("R", "C") and i + 2 < len(parts):
            paths.append(ci_scope._norm(parts[i + 1]))
            paths.append(ci_scope._norm(parts[i + 2]))
            i += 3
        elif i + 1 < len(parts):
            paths.append(ci_scope._norm(parts[i + 1]))
            i += 2
        else:
            break
    return sorted(set(p for p in paths if p))


_PYPROJECT_UNSAFE_DIFF_PREFIXES: tuple[str, ...] = (
    "new file mode",
    "deleted file mode",
    "rename from",
    "rename to",
    "copy from",
    "copy to",
    "old mode",
    "new mode",
    "Binary files ",
)
_QUOTED_VERSION_LINE_RE = re.compile(r"""^version[ \t]*=[ \t]*(?:"[^"\r\n]+"|'[^'\r\n]+')[ \t]*$""")


def _pyproject_diff(root: Path, base: str, head: str) -> str | None:
    proc = _git(root, "diff", base, head, "--", "pyproject.toml")
    return proc.stdout if proc.returncode == 0 else None


def _is_version_only_pyproject_diff(diff: str | None) -> bool:
    """True iff ``diff`` is a plain 1-line quoted ``version = ...`` edit in ``pyproject.toml``.

    Used solely when ``--allow-version-only-pyproject`` is passed for post-merge
    cumulative release-bump deltas on ``main`` (where an intermediate
    ``chore(release)`` commit bumped ``version``). Parses unified-diff headers
    and the single hunk body in one pass and fails strictly closed on:
    missing/empty diffs, creation/deletion/rename/copy/mode changes, non-100644
    index modes (e.g. symlink ``120000``), binary or multi-file diffs, missing
    or multiple ``@@`` hunks, ``+++``/``---`` lines inside a hunk body,
    non-adjacent or multi-line edits, or non-literal ``version =`` values.
    """
    if not diff:
        return False
    lines = diff.splitlines()
    saw_file_header = False
    hunk_count = 0
    in_hunk = False
    # Track exact changed lines inside the single hunk: tuples of (line_idx, sign, body).
    changes: list[tuple[int, str, str]] = []
    body_idx = 0
    for ln in lines:
        if not in_hunk:
            if ln.startswith("diff --git "):
                if saw_file_header or ln != "diff --git a/pyproject.toml b/pyproject.toml":
                    return False
                saw_file_header = True
                continue
            if ln.startswith(_PYPROJECT_UNSAFE_DIFF_PREFIXES) or ln in (
                "--- /dev/null",
                "+++ /dev/null",
            ):
                return False
            if ln.startswith("index "):
                parts = ln.split()
                if len(parts) < 2 or len(parts) > 3:
                    return False
                if len(parts) == 3 and parts[2] != "100644":
                    return False
                continue
            if ln.startswith("--- "):
                if ln != "--- a/pyproject.toml":
                    return False
                continue
            if ln.startswith("+++ "):
                if ln != "+++ b/pyproject.toml":
                    return False
                continue
            if ln.startswith("@@ "):
                hunk_count += 1
                if hunk_count != 1:
                    return False
                in_hunk = True
                continue
            # Reject any unrecognized pre-hunk header (e.g. GIT binary patch, mode/rename/copy).
            return False

        # Inside the single hunk body: never ignore `+++`/`---` lines or allow a
        # second hunk or second file diff.
        if ln.startswith(("diff --git ", "@@ ")):
            return False
        if ln.startswith("\\ "):
            # `\ No newline at end of file` metadata does not break adjacency.
            continue
        if ln.startswith("-"):
            changes.append((body_idx, "-", ln[1:]))
            body_idx += 1
        elif ln.startswith("+"):
            changes.append((body_idx, "+", ln[1:]))
            body_idx += 1
        elif ln.startswith(" "):
            body_idx += 1
        else:
            return False

    if hunk_count != 1 or len(changes) != 2:
        return False
    (idx_rm, sign_rm, removed_line), (idx_add, sign_add, added_line) = changes
    if sign_rm != "-" or sign_add != "+" or idx_add != idx_rm + 1:
        return False
    return bool(
        _QUOTED_VERSION_LINE_RE.match(removed_line) and _QUOTED_VERSION_LINE_RE.match(added_line)
    )


def _is_hard_denylisted(path: str, *, release_bump: bool) -> bool:
    if path == "pyproject.toml" and not release_bump:
        return True
    if path in HARD_DENYLIST_PATHS:
        return True
    return any(path.startswith(prefix) for prefix in HARD_DENYLIST_PREFIXES)


def _is_unit_test_file(rel: str) -> bool:
    name = rel.rsplit("/", 1)[-1]
    return (
        rel.startswith("tests/unit/")
        and name.endswith(".py")
        and (name.startswith("test_") or name.endswith("_test.py"))
    )


def _is_e2e_test_file(rel: str) -> bool:
    name = rel.rsplit("/", 1)[-1]
    return (
        rel.startswith("tests/e2e/")
        and name.endswith(".py")
        and (name.startswith("test_") or name.endswith("_test.py"))
    )


def _module_of(rel: str) -> str | None:
    if not rel.endswith(".py"):
        return None
    return ci_scope._module_name(rel)


def _fast_imported_modules(text: str, *, rel: str | None = None) -> set[str]:
    """AST-backed extraction of direct imported modules (shared with pyright_scope)."""
    return pyright_scope.direct_imported_modules(text, rel=rel)


def _all_unit_tests(root: Path) -> list[str]:
    base = root / "tests" / "unit"
    if not base.is_dir():
        return []
    return sorted(
        p.relative_to(root).as_posix()
        for p in base.rglob("*.py")
        if _is_unit_test_file(p.relative_to(root).as_posix())
    )


def _find_direct_importers_by_module(
    root: Path, unit_tests: Sequence[str], target_modules: set[str]
) -> dict[str, set[str]]:
    """Map each module in ``target_modules`` to unit test files directly importing it."""
    by_mod: dict[str, set[str]] = {m: set() for m in target_modules}
    if not target_modules:
        return by_mod
    # Sound stem+parent prefilter so files mentioning none of the target module
    # pairs skip AST parsing completely (<0.5 s across 2.7k unit test files).
    filters, init_pkg_prefixes = pyright_scope._build_prefilter(target_modules)
    for rel in unit_tests:
        try:
            text = (root / rel).read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if not pyright_scope._may_import_target(rel, text, filters, init_pkg_prefixes):
            continue
        matched = _fast_imported_modules(text, rel=rel) & target_modules
        for mod in matched:
            by_mod[mod].add(rel)
    return by_mod


def _find_direct_importers(
    root: Path, unit_tests: Sequence[str], target_modules: set[str]
) -> set[str]:
    """Return unit test files directly importing any module in ``target_modules``."""
    hits: set[str] = set()
    for tests in _find_direct_importers_by_module(root, unit_tests, target_modules).values():
        hits.update(tests)
    return hits


def _mirror_unit_tests(root: Path, unit_tests: Sequence[str], rel: str) -> set[str]:
    """Tests named after ``rel`` in its mirroring ``tests/unit/<pkg>`` subtree."""
    raw_parts = rel.split("/")[:-1]
    pkg_candidates: list[tuple[str, ...]] = []
    if raw_parts and raw_parts[0] in ("local_operator", "tests"):
        stripped = raw_parts[1:]
        if stripped and stripped[0] == "unit":
            stripped = stripped[1:]
        pkg_candidates.append(tuple(stripped))
    elif raw_parts and raw_parts[0] == "scripts":
        # Script tests live either under `tests/unit/scripts/test_<stem>*.py`
        # (e.g. `tests/unit/scripts/test_merge_gate_plan.py`) or at root
        # `tests/unit/test_<stem>*.py` (e.g. `tests/unit/test_slim_wheel.py`).
        pkg_candidates.append(tuple(raw_parts))
        pkg_candidates.append(tuple(raw_parts[1:]))
    else:
        pkg_candidates.append(tuple(raw_parts))

    stem = rel.rsplit("/", 1)[-1]
    if stem.endswith(".py"):
        stem = stem[:-3]
    primary_pkg = pkg_candidates[0]
    if stem == "__init__" and primary_pkg:
        stem = primary_pkg[-1]

    hits: set[str] = set()
    for test in unit_tests:
        tdir = tuple(test.split("/")[2:-1])
        tname = test.rsplit("/", 1)[-1]
        for pkg in pkg_candidates:
            in_scope = (not tdir) if not pkg else (tdir[: len(pkg)] == pkg)
            if in_scope and (tname == f"test_{stem}.py" or tname.startswith(f"test_{stem}_")):
                hits.add(test)
                break
            if pkg and (
                tname == f"test_{pkg[-1]}_{stem}.py" or tname.startswith(f"test_{pkg[-1]}_{stem}_")
            ):
                hits.add(test)
                break
    return hits


def _nearest_mirror_tests(root: Path, unit_tests: Sequence[str], rel: str) -> list[str]:
    """All unit tests in the deepest existing ``tests/unit/<pkg>`` directory."""
    parts = rel.split("/")[:-1]
    if parts and parts[0] in ("local_operator", "tests"):
        parts = parts[1:]
        if parts and parts[0] == "unit":
            parts = parts[1:]
    while parts:
        prefix = "tests/unit/" + "/".join(parts) + "/"
        matched = [t for t in unit_tests if t.startswith(prefix)]
        if matched:
            return matched
        parts = parts[:-1]
    return []


def _existing(root: Path, paths: Sequence[str]) -> list[str]:
    result: list[str] = []
    for item in paths:
        file_part = item.split("::", 1)[0]
        if (root / file_part).is_file():
            result.append(item)
    return result


def _balance_targets(
    targets: Sequence[str],
    weights: dict[str, float],
    fallback: float,
    num_shards: int,
) -> tuple[tuple[tuple[str, ...], ...], float]:
    """Deterministic LPT split of ``targets`` across ``num_shards``."""
    unique = sorted(set(targets))
    if not unique or num_shards <= 0:
        return (), 0.0
    total_sec = sum(weights.get(t.split("::", 1)[0], fallback) for t in unique)
    actual_shards = min(num_shards, len(unique))
    buckets: list[list[str]] = [[] for _ in range(actual_shards)]
    loads = [0.0 for _ in range(actual_shards)]
    for item in sorted(unique, key=lambda t: (-weights.get(t.split("::", 1)[0], fallback), t)):
        idx = min(range(actual_shards), key=lambda i: (loads[i], i))
        buckets[idx].append(item)
        loads[idx] += weights.get(item.split("::", 1)[0], fallback)
    return tuple(tuple(sorted(b)) for b in buckets), total_sec


def _add_global_readers(root: Path, changed: Sequence[str], selected: set[str]) -> None:
    """Attach every test that reads ``changed`` without importing or naming it.

    Tests that scan or count the tree are DETECTED (``affected_tests``): the import
    and mirror rules never reach them, and the lists below missed two that left
    ``main`` red after green gates (#5676, #5680). Added after the Tier 2 ceilings,
    so they never move a PR to a wider tier. The lists cover readers with no scan.
    """
    selected.update(affected_tests.tree_scan_tests(root, changed))
    readers: list[str] = []
    if any(p.startswith("tests/unit/") for p in changed):
        readers.extend(GLOBAL_TEST_READERS)
    if any(
        p.endswith(".py")
        and (p.startswith(("local_operator/", "tests/unit/")) or p == "tests/fd_readiness.py")
        for p in changed
    ):
        readers.extend(GLOBAL_LONG_LIVED_PY_READERS)
    readers.extend(STATIC_SOURCE_READERS[p] for p in changed if p in STATIC_SOURCE_READERS)
    for node in _existing(root, readers):
        if node.split("::", 1)[0] not in selected:
            selected.add(node)


def _needs_serial_controls(targets: Sequence[str]) -> bool:
    return any(t.split("::", 1)[0] in SERIAL_CONTROL_FILES for t in targets)


def _plan_e2e_for_tiered(
    root: Path,
    changed: Sequence[str],
    *,
    include_core_smoke: bool,
) -> tuple[str, bool, tuple[int, ...], tuple[str, ...]]:
    """Compute ``(e2e_mode, run_e2e, e2e_shards, e2e_targets)`` for Tier 2/3A.

    Always unions surviving changed/added ``tests/e2e/**/test_*.py`` files into
    ``e2e_targets`` (alongside ``CORE_E2E_SMOKE`` when ``include_core_smoke`` is
    True and ``DESKTOP_SERVER_E2E_SMOKE`` when ``local_operator/server/`` changed),
    and escalates to ``e2e_mode="full"`` whenever any non-test helper or fixture
    under ``tests/e2e/`` or any script in ``E2E_IMPORTED_SCRIPTS`` changed.
    """
    e2e_changed: list[str] = []
    e2e_helper_changed = False
    touches_server = False
    for rel in changed:
        if rel.startswith(DESKTOP_SERVER_PREFIX):
            touches_server = True
        if _is_e2e_test_file(rel):
            if (root / rel).is_file():
                e2e_changed.append(rel)
        elif rel.startswith("tests/e2e/") or rel in E2E_IMPORTED_SCRIPTS:
            e2e_helper_changed = True

    if e2e_helper_changed:
        return "full", True, (0, 1, 2, 3), ()

    targets: set[str] = set(e2e_changed)
    if include_core_smoke:
        core = _existing(root, CORE_E2E_SMOKE)
        if not core and not targets:
            return "full", True, (0, 1, 2, 3), ()
        targets.update(core)
    if touches_server:
        targets.update(_existing(root, DESKTOP_SERVER_E2E_SMOKE))

    if not targets:
        return "skip", False, (0,), ()

    ordered = tuple(sorted(targets))
    if len(ordered) > MAX_SMOKE_E2E_FILES:
        return "full", True, (0, 1, 2, 3), ()
    return "smoke", True, (0,), ordered


def _plan_tier1_tests_only(
    root: Path,
    changed: Sequence[str],
    unit_tests: Sequence[str],
    weights: dict[str, float],
    fallback: float,
) -> GatePlan:
    selected: set[str] = set()
    helper_modules: set[str] = set()
    exec_modules_by_rel: dict[str, str] = {}
    exec_needs_placement: list[str] = []
    e2e_changed: list[str] = []
    e2e_helper_changed = False
    inert_cats = {ci_scope.CAT_DOCS, ci_scope.CAT_WEB, ci_scope.CAT_EXTENSION}

    for rel in changed:
        cat = ci_scope.category_of(rel)
        if cat in inert_cats:
            continue
        if _is_unit_test_file(rel):
            if (root / rel).is_file():
                selected.add(rel)
            else:
                mod = _module_of(rel)
                if mod:
                    helper_modules.add(mod)
        elif rel.startswith("tests/unit/") and rel.endswith(".py"):
            # Subdir conftest.py or test helper -> run all unit tests in that subdir.
            subdir = rel.rsplit("/", 1)[0] + "/"
            selected.update(t for t in unit_tests if t.startswith(subdir))
            mod = _module_of(rel)
            if mod:
                helper_modules.add(mod)
        elif rel.startswith("tests/unit/"):
            subdir = rel.rsplit("/", 1)[0] + "/"
            subdir_tests = (
                [] if subdir == "tests/unit/" else [t for t in unit_tests if t.startswith(subdir)]
            )
            if subdir_tests:
                selected.update(subdir_tests)
            else:
                exec_needs_placement.append(rel)
        elif _is_e2e_test_file(rel):
            if (root / rel).is_file():
                e2e_changed.append(rel)
        elif rel.startswith("tests/e2e/"):
            e2e_helper_changed = True
        elif cat in (ci_scope.CAT_SCRIPTS, ci_scope.CAT_AUX_PYTHON) or rel.startswith("tests/"):
            if rel in E2E_IMPORTED_SCRIPTS:
                e2e_helper_changed = True
            mod = _module_of(rel)
            if mod:
                exec_modules_by_rel[rel] = mod
            mirror = _mirror_unit_tests(root, unit_tests, rel) if rel.endswith(".py") else set()
            if mirror:
                selected.update(mirror)
            elif rel not in E2E_IMPORTED_SCRIPTS:
                exec_needs_placement.append(rel)

    all_lookup_modules = helper_modules | set(exec_modules_by_rel.values())
    importers_by_mod = (
        _find_direct_importers_by_module(root, unit_tests, all_lookup_modules)
        if all_lookup_modules
        else {}
    )
    for mod_hits in importers_by_mod.values():
        selected.update(mod_hits)

    # Never silently downgrade executable `scripts/**` or `CAT_AUX_PYTHON`
    # (`benchmarks/**`, `examples/**`) edits with zero matching tests to Tier 0 SKIP.
    unmapped_exec = [
        rel
        for rel in exec_needs_placement
        if not (exec_modules_by_rel.get(rel) and importers_by_mod.get(exec_modules_by_rel[rel]))
    ]
    if unmapped_exec:
        return _full_plan(
            "3b",
            f"Tier 3B: unmapped script/aux file(s) with no matching unit tests: "
            f"{', '.join(unmapped_exec[:3])}",
        )

    # Add global test-tree / static-invariant readers for touched trees.
    _add_global_readers(root, changed, selected)

    # E2E plan for Tier 1.
    if e2e_helper_changed or len(set(e2e_changed)) > MAX_SMOKE_E2E_FILES:
        e2e_mode = "full"
        run_e2e = True
        e2e_shards: tuple[int, ...] = (0, 1, 2, 3)
        e2e_targets: tuple[str, ...] = ()
    elif e2e_changed:
        e2e_mode = "smoke"
        run_e2e = True
        e2e_shards = (0,)
        e2e_targets = tuple(sorted(set(e2e_changed)))
    else:
        e2e_mode = "skip"
        run_e2e = False
        e2e_shards = (0,)
        e2e_targets = ()

    if not selected:
        if not run_e2e:
            return _skip_plan(
                f"Tier 1 tests/scripts-only diff ({len(changed)} path(s)) "
                "with zero surviving unit/e2e targets"
            )
        return GatePlan(
            tier="1",
            lane="tiered",
            reason=(
                f"Tier 1 e2e-only diff ({len(changed)} path(s)): "
                f"{len(e2e_targets) or 'full'} e2e target(s)"
            ),
            run_unit=False,
            shards=(0,),
            unit_shards=(),
            e2e_mode=e2e_mode,
            run_e2e=True,
            e2e_shards=e2e_shards,
            e2e_targets=e2e_targets,
            run_serial_controls=False,
        )

    total_est = sum(weights.get(t.split("::", 1)[0], fallback) for t in selected)
    n_shards = 1 if total_est <= ONE_SHARD_MAX_SECONDS else 2
    buckets, total_sec = _balance_targets(sorted(selected), weights, fallback, n_shards)
    return GatePlan(
        tier="1",
        lane="tiered",
        reason=(
            f"Tier 1 tests/scripts-only ({len(changed)} path(s)): "
            f"{len(selected)} unit target(s) (~{total_sec / 60:.1f} test-min) "
            f"on {len(buckets)} shard(s), e2e={e2e_mode}"
        ),
        run_unit=True,
        shards=tuple(range(len(buckets))),
        unit_shards=buckets,
        e2e_mode=e2e_mode,
        run_e2e=run_e2e,
        e2e_shards=e2e_shards,
        e2e_targets=e2e_targets,
        run_serial_controls=_needs_serial_controls(sorted(selected)),
        projected_unit_seconds=total_sec,
    )


def _select_bounded(
    candidates: Sequence[str] | set[str],
    weights: dict[str, float],
    fallback: float,
    *,
    max_files: int,
    max_seconds: float,
) -> list[str]:
    """Deterministically pick the fastest candidates within file and weight caps."""
    ranked = sorted(
        set(candidates),
        key=lambda t: (weights.get(t.split("::", 1)[0], fallback), t),
    )
    picked: list[str] = []
    budget = 0.0
    for target in ranked:
        w = weights.get(target.split("::", 1)[0], fallback)
        if len(picked) >= max_files or (picked and budget + w > max_seconds):
            break
        picked.append(target)
        budget += w
    return picked


def _plan_tier3a_hub(
    root: Path,
    changed: Sequence[str],
    unit_tests: Sequence[str],
    weights: dict[str, float],
    fallback: float,
    *,
    why_prefix: str,
    precomputed_importers: dict[str, set[str]] | None = None,
) -> GatePlan:
    selected: set[str] = set(_existing(root, CORE_SMOKE_PACK))
    non_hub_modules: set[str] = set()
    # Maps each non-hub module whose owning subsystem directory was already
    # selected (or TUI-bounded) above to its ``tests/unit/<subsys>/`` prefix so
    # high-fan-out capping spends its budget purely on cross-subsystem importers
    # and never undoes the TUI cap.
    mod_subsys_prefix: dict[str, str] = {}

    for rel in changed:
        if _is_unit_test_file(rel):
            if (root / rel).is_file():
                selected.add(rel)
            else:
                mod = _module_of(rel)
                if mod:
                    non_hub_modules.add(mod)
            continue
        if rel.startswith("tests/unit/") and rel.endswith(".py"):
            # Mirror Tier 2: subdir conftest.py or helper pulls in all unit tests
            # in that subdir plus any cross-subdir direct importers.
            subdir = rel.rsplit("/", 1)[0] + "/"
            selected.update(t for t in unit_tests if t.startswith(subdir))
            mod = _module_of(rel)
            if mod:
                non_hub_modules.add(mod)
                mod_subsys_prefix[mod] = subdir
            continue
        if rel.startswith("tests/unit/"):
            subdir = rel.rsplit("/", 1)[0] + "/"
            if subdir != "tests/unit/":
                selected.update(t for t in unit_tests if t.startswith(subdir))
            continue
        cat = ci_scope.category_of(rel)
        if cat in {ci_scope.CAT_DOCS, ci_scope.CAT_WEB, ci_scope.CAT_EXTENSION}:
            continue
        if cat == ci_scope.CAT_I18N:
            selected.update(t for t in unit_tests if t.startswith("tests/unit/i18n/"))
            continue
        if rel.startswith("tests/e2e/"):
            continue
        if rel in ("local_operator/tui/app.py", "local_operator/tui/local_operator.tcss"):
            # `tests/unit/tui/**` holds >300 files (~306 test-min). Select fast
            # direct importers + core TUI tests bounded to fit cleanly in Tier 3A.
            tui_tests = [t for t in unit_tests if t.startswith("tests/unit/tui/")]
            importers = _find_direct_importers(root, tui_tests, {"local_operator.tui.app"})
            selected.update(
                _select_bounded(
                    importers or tui_tests,
                    weights,
                    fallback,
                    max_files=TUI_HUB_MAX_FILES,
                    max_seconds=TUI_HUB_MAX_SECONDS,
                )
            )
        elif rel == "local_operator/cli.py":
            selected.update(t for t in unit_tests if t.startswith("tests/unit/test_cli"))
        elif rel == "local_operator/session_factory.py":
            selected.update(
                t for t in unit_tests if t.startswith("tests/unit/test_session_factory")
            )
        elif rel.startswith("local_operator/"):
            subsys_parts = rel.split("/")[1:-1]
            subsys_prefix: str | None = None
            if subsys_parts:
                subsys_prefix = f"tests/unit/{subsys_parts[0]}/"
                subsys_tests = [t for t in unit_tests if t.startswith(subsys_prefix)]
                if subsys_parts[0] == "tui" and len(subsys_tests) > TUI_HUB_MAX_FILES:
                    # Keep bounded when a non-app TUI file is in Tier 3A; reuse
                    # precomputed direct importers to avoid rescanning tests/unit/tui/.
                    mod = _module_of(rel)
                    if mod is None:
                        direct: set[str] = set()
                    elif precomputed_importers is not None and mod in precomputed_importers:
                        direct = precomputed_importers[mod] & set(subsys_tests)
                    else:
                        direct = _find_direct_importers(root, subsys_tests, {mod})
                    selected.update(
                        _select_bounded(
                            direct or subsys_tests,
                            weights,
                            fallback,
                            max_files=TUI_HUB_MAX_FILES,
                            max_seconds=TUI_HUB_MAX_SECONDS,
                        )
                    )
                else:
                    selected.update(subsys_tests)
            if rel not in HUB_FILES:
                if rel.endswith(".py"):
                    selected.update(_mirror_unit_tests(root, unit_tests, rel))
                mod = _module_of(rel)
                if mod:
                    non_hub_modules.add(mod)
                    if subsys_prefix is not None:
                        mod_subsys_prefix[mod] = subsys_prefix
        elif rel.endswith(".py"):
            selected.update(_mirror_unit_tests(root, unit_tests, rel))
            mod = _module_of(rel)
            if mod:
                non_hub_modules.add(mod)

    if non_hub_modules:
        importers_map: dict[str, set[str]] = {}
        if precomputed_importers is not None:
            for mod in non_hub_modules & set(precomputed_importers):
                importers_map[mod] = precomputed_importers[mod]
            missing = non_hub_modules - set(precomputed_importers)
            if missing:
                importers_map.update(_find_direct_importers_by_module(root, unit_tests, missing))
        else:
            importers_map = _find_direct_importers_by_module(root, unit_tests, non_hub_modules)

        total_suite_weight = sum(weights.get(t, fallback) for t in unit_tests) or 1.0
        for mod in sorted(non_hub_modules):
            imps = importers_map.get(mod, set())
            imps_weight = sum(weights.get(t, fallback) for t in imps)
            # Only bound `local_operator.` modules that individually exceed Tier 2
            # fan-out ceilings (e.g. `local_operator.tui`,
            # `local_operator.session.transcript`). `tests/**` modules stay
            # unbounded to match `_plan_tier1_tests_only` (avoiding Tier 1 ->
            # Tier 3A drops on `tests/__init__.py`, `tests/unit/session/__init__.py`,
            # `tests/unit/tui/__init__.py`, or deleted test helpers). Normal Tier 2
            # modules keep 100% of their direct importers, and bounding depends
            # strictly on `mod` itself (not other files in `changed`) to preserve
            # set monotonicity `selected(A) <= selected(A | B)`.
            if mod.startswith("local_operator.") and (
                len(imps) > TIER2_MAX_FILES
                or (imps_weight / total_suite_weight) > TIER2_MAX_WEIGHT_FRACTION
            ):
                owned_prefix = mod_subsys_prefix.get(mod)
                extra = (
                    {t for t in imps if not t.startswith(owned_prefix)}
                    if owned_prefix is not None
                    else imps
                )
                selected.update(
                    _select_bounded(
                        extra,
                        weights,
                        fallback,
                        max_files=TIER3A_FANOUT_MAX_FILES,
                        max_seconds=TIER3A_FANOUT_MAX_SECONDS,
                    )
                )
            else:
                selected.update(imps)

    _add_global_readers(root, changed, selected)

    selected_weight = sum(weights.get(t.split("::", 1)[0], fallback) for t in selected)
    n_shards = max(
        2,
        min(TIER3A_MAX_SHARDS, math.ceil(selected_weight / ONE_SHARD_MAX_SECONDS)),
    )
    buckets, total_sec = _balance_targets(sorted(selected), weights, fallback, n_shards)
    e2e_mode, run_e2e, e2e_shards, e2e_targets = _plan_e2e_for_tiered(
        root, changed, include_core_smoke=True
    )
    e2e_note = (
        f"{len(e2e_targets)} Linux e2e smoke file(s)" if e2e_mode == "smoke" else "full Linux e2e"
    )
    return GatePlan(
        tier="3a",
        lane="tiered",
        reason=(
            f"Tier 3A {why_prefix}: {len(selected)} unit file(s) "
            f"(~{total_sec / 60:.1f} test-min) on {len(buckets)} shard(s) + {e2e_note}"
        ),
        run_unit=True,
        shards=tuple(range(len(buckets))),
        unit_shards=buckets,
        e2e_mode=e2e_mode,
        run_e2e=run_e2e,
        e2e_shards=e2e_shards,
        e2e_targets=e2e_targets,
        run_serial_controls=_needs_serial_controls(sorted(selected)),
        projected_unit_seconds=total_sec,
    )


def plan(
    root: Path,
    *,
    event: str,
    base: str,
    head: str = "HEAD",
    labels: Sequence[str] = (),
    changed_paths: Sequence[str] | None = None,
    pyproject_diff: str | None = None,
    allow_version_only_pyproject: bool = False,
) -> GatePlan:
    """Compute the risk-tiered merge-gate plan. Any error fails safe to Tier 3B."""
    try:
        if event != "pull_request":
            return _full_plan("full", f"event {event or '?'} always runs the full suite")

        label_set = {str(lbl).strip() for lbl in labels if str(lbl).strip()}
        if OPT_IN_FULL_LABEL in label_set:
            return _full_plan("3b", f"Tier 3B: PR carries `{OPT_IN_FULL_LABEL}` label")

        changed = (
            sorted({ci_scope._norm(p) for p in changed_paths if p})
            if changed_paths is not None
            else _changed_paths(root, base, head)
        )
        if not changed:
            return _full_plan("3b", "Tier 3B: diff unavailable or empty (fail-safe full suite)")

        if pyproject_diff is None and "pyproject.toml" in changed and changed_paths is None:
            pyproject_diff = _pyproject_diff(root, base, head)

        # Post-merge cumulative release-bump deltas on `main` may span an earlier
        # in-flight `chore(release)` version bump commit whose only pyproject.toml
        # edit is the 1-line `version = "..."` increment. Never enabled on PRs.
        # Fail strictly closed to Tier 3B when rejected so solo `pyproject.toml`
        # deltas cannot fall through to `ci_scope.is_release_bump()`'s broader regex.
        if allow_version_only_pyproject and "pyproject.toml" in changed:
            if _is_version_only_pyproject_diff(pyproject_diff):
                remaining = [p for p in changed if p != "pyproject.toml"]
                if not remaining:
                    return _skip_plan("Tier 0: verified version-only release bump")
                changed = remaining
                pyproject_diff = None
            else:
                return _full_plan("3b", "Tier 3B: hard-denylisted path(s): pyproject.toml")

        flags = ci_scope.classify(changed, pyproject_diff)
        release_bump = bool(flags.get("release_bump", False))

        # Tier 0: inert docs/web/extension or verified 1-line release bump.
        if release_bump or not flags.get("unit", True):
            why = (
                "Tier 0: verified version-only release bump"
                if release_bump
                else f"Tier 0: inert diff ({len(changed)} path(s), unit=false)"
            )
            return _skip_plan(why)

        # Tier 3B: hard denylist (infra, conftest, CI scripts, deps, core config/types).
        denied = [p for p in changed if _is_hard_denylisted(p, release_bump=release_bump)]
        if denied:
            sample = ", ".join(denied[:3]) + (
                f" (+{len(denied) - 3} more)" if len(denied) > 3 else ""
            )
            return _full_plan("3b", f"Tier 3B: hard-denylisted path(s): {sample}")

        unit_tests = _all_unit_tests(root)
        weights, fallback = shard_tests.load_weights(root / "tests" / "durations.json")

        # Tier 1: tests-only / inert / non-infra scripts-only (no product code or i18n).
        tier1_cats = {
            ci_scope.CAT_TESTS,
            ci_scope.CAT_DOCS,
            ci_scope.CAT_SCRIPTS,
            ci_scope.CAT_WEB,
            ci_scope.CAT_EXTENSION,
            ci_scope.CAT_AUX_PYTHON,
        }
        if all(ci_scope.category_of(p) in tier1_cats for p in changed):
            return _plan_tier1_tests_only(root, changed, unit_tests, weights, fallback)

        # Resolve placement for all non-hub paths BEFORE deciding Tier 3A vs Tier 2.
        # This enforces strict tier monotonicity: touching a HUB_FILE (Tier 3A) must
        # never downgrade an unplaced product, script, aux, or fixture file (e.g.
        # `local_operator/prompts_md/system.md`) that fails safe to Tier 3B (full).
        hub_hits = [p for p in changed if p in HUB_FILES]
        hub_set = set(hub_hits)

        selected: set[str] = set()
        prod_modules_by_rel: dict[str, str] = {}
        needs_placement: list[str] = []

        for rel in changed:
            if rel in hub_set:
                continue
            if _is_unit_test_file(rel):
                if (root / rel).is_file():
                    selected.add(rel)
                else:
                    mod = _module_of(rel)
                    if mod:
                        prod_modules_by_rel[rel] = mod
                continue
            if rel.startswith("tests/unit/") and rel.endswith(".py"):
                subdir = rel.rsplit("/", 1)[0] + "/"
                selected.update(t for t in unit_tests if t.startswith(subdir))
                mod = _module_of(rel)
                if mod:
                    prod_modules_by_rel[rel] = mod
                continue
            if rel.startswith("tests/unit/"):
                subdir = rel.rsplit("/", 1)[0] + "/"
                subdir_tests = (
                    []
                    if subdir == "tests/unit/"
                    else [t for t in unit_tests if t.startswith(subdir)]
                )
                if subdir_tests:
                    selected.update(subdir_tests)
                else:
                    needs_placement.append(rel)
                continue
            cat = ci_scope.category_of(rel)
            if cat in {
                ci_scope.CAT_DOCS,
                ci_scope.CAT_WEB,
                ci_scope.CAT_EXTENSION,
            }:
                continue
            if cat == ci_scope.CAT_I18N:
                i18n_tests = [t for t in unit_tests if t.startswith("tests/unit/i18n/")]
                if i18n_tests:
                    selected.update(i18n_tests)
                else:
                    needs_placement.append(rel)
                continue
            if rel.startswith("tests/e2e/"):
                continue

            mod = _module_of(rel)
            if mod:
                prod_modules_by_rel[rel] = mod
            mirror_hits = (
                _mirror_unit_tests(root, unit_tests, rel) if rel.endswith(".py") else set()
            )
            if mirror_hits:
                selected.update(mirror_hits)
            elif rel not in E2E_IMPORTED_SCRIPTS:
                needs_placement.append(rel)

        # Single-pass direct-importer scan for all changed non-hub prod/script/aux/helper modules.
        importers_by_mod = (
            _find_direct_importers_by_module(root, unit_tests, set(prod_modules_by_rel.values()))
            if prod_modules_by_rel
            else {}
        )
        for mod_hits in importers_by_mod.values():
            selected.update(mod_hits)

        unplaced_prod: list[str] = []
        for rel in needs_placement:
            mod = prod_modules_by_rel.get(rel)
            if mod and importers_by_mod.get(mod):
                continue
            if rel.startswith("local_operator/"):
                nearest = _nearest_mirror_tests(root, unit_tests, rel)
                if nearest:
                    selected.update(nearest)
                else:
                    unplaced_prod.append(rel)
            else:
                # Unmapped executable scripts/aux/test-data/i18n files fail safe to Tier 3B.
                unplaced_prod.append(rel)

        if unplaced_prod:
            return _full_plan(
                "3b",
                f"Tier 3B: unplaced product/script file(s) with no matching unit tests: "
                f"{', '.join(unplaced_prod[:3])}",
            )

        # Tier 3A: high-churn hub files (only after all non-hub files are verified placed).
        if hub_hits:
            return _plan_tier3a_hub(
                root,
                changed,
                unit_tests,
                weights,
                fallback,
                why_prefix=f"hub file(s) ({', '.join(hub_hits[:3])})",
                precomputed_importers=importers_by_mod,
            )

        total_suite_weight = sum(weights.get(t, fallback) for t in unit_tests) or 1.0
        selected_weight = sum(weights.get(t.split("::", 1)[0], fallback) for t in selected)

        # If Tier 2 fan-out exceeds 250 files or 25% of suite weight, bound it via Tier 3A.
        if (
            len(selected) > TIER2_MAX_FILES
            or (selected_weight / total_suite_weight) > TIER2_MAX_WEIGHT_FRACTION
        ):
            return _plan_tier3a_hub(
                root,
                changed,
                unit_tests,
                weights,
                fallback,
                why_prefix=(
                    f"high fan-out ({len(selected)} files, "
                    f"{100 * selected_weight / total_suite_weight:.0f}% weight)"
                ),
                precomputed_importers=importers_by_mod,
            )

        if not selected:
            return _full_plan("3b", "Tier 3B: zero unit tests selected for non-inert product diff")

        _add_global_readers(root, changed, selected)

        selected_weight = sum(weights.get(t.split("::", 1)[0], fallback) for t in selected)
        n_shards = 1 if selected_weight <= ONE_SHARD_MAX_SECONDS else 2
        buckets, total_sec = _balance_targets(sorted(selected), weights, fallback, n_shards)

        touches_prod_e2e = any(
            p.startswith(E2E_PROD_PREFIXES) or p in E2E_PROD_FILES for p in changed
        )
        e2e_mode, run_e2e, e2e_shards, e2e_targets = _plan_e2e_for_tiered(
            root, changed, include_core_smoke=touches_prod_e2e
        )

        return GatePlan(
            tier="2",
            lane="tiered",
            reason=(
                f"Tier 2 scoped product PR ({len(changed)} path(s)): "
                f"{len(selected)} unit file(s) (~{total_sec / 60:.1f} test-min) "
                f"on {len(buckets)} shard(s), e2e={e2e_mode}"
            ),
            run_unit=True,
            shards=tuple(range(len(buckets))),
            unit_shards=buckets,
            e2e_mode=e2e_mode,
            run_e2e=run_e2e,
            e2e_shards=e2e_shards,
            e2e_targets=e2e_targets,
            run_serial_controls=_needs_serial_controls(sorted(selected)),
            projected_unit_seconds=total_sec,
        )
    except Exception as exc:  # noqa: BLE001 -- fail-safe to full suite on any planner defect
        return _full_plan("3b", f"Tier 3B: planner error ({exc.__class__.__name__}: {exc})")


def _sanitize(value: str) -> str:
    return value.replace("\r", " ").replace("\n", " ")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Risk-tiered PR merge-gate planner")
    ap.add_argument("--event", default=os.environ.get("GITHUB_EVENT_NAME", ""))
    ap.add_argument("--base", required=True)
    ap.add_argument("--head", default="HEAD")
    ap.add_argument("--root", default=".")
    ap.add_argument("--labels-json", default="[]")
    ap.add_argument("--planner-blob", default="")
    ap.add_argument(
        "--allow-version-only-pyproject",
        action="store_true",
        help=(
            "Ignore pyproject.toml when its verified diff between --base and --head "
            "is a plain 1-line quoted version bump (for post-merge release-bump deltas only)"
        ),
    )
    ap.add_argument("--plan-out", help="Write the full JSON shard plan to this path")
    ap.add_argument("--github-output")
    ap.add_argument("--summary")
    ns = ap.parse_args(argv)

    try:
        parsed_labels = json.loads(ns.labels_json or "[]")
        labels = [str(x) for x in parsed_labels] if isinstance(parsed_labels, list) else []
    except ValueError:
        labels = []

    result = plan(
        Path(ns.root).resolve(),
        event=ns.event,
        base=ns.base,
        head=ns.head,
        labels=labels,
        allow_version_only_pyproject=bool(ns.allow_version_only_pyproject),
    )

    if ns.plan_out:
        out_file = Path(ns.plan_out)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(result.to_plan_json(), indent=2) + "\n", encoding="utf-8")

    outputs = [
        f"tier={result.tier}",
        f"lane={result.lane}",
        f"reason={_sanitize(result.reason)}",
        f"run_unit={'true' if result.run_unit else 'false'}",
        f"shards_json={json.dumps(list(result.shards))}",
        f"shard_count={len(result.shards) if result.run_unit else 0}",
        f"e2e_mode={result.e2e_mode}",
        f"run_e2e={'true' if result.run_e2e else 'false'}",
        f"e2e_shards_json={json.dumps(list(result.e2e_shards))}",
        f"run_serial_controls={'true' if result.run_serial_controls else 'false'}",
        f"planner_base={_sanitize(ns.base)}",
        f"planner_blob={_sanitize(ns.planner_blob)}",
    ]

    if ns.github_output:
        with open(ns.github_output, "a", encoding="utf-8") as fh:
            fh.write("\n".join(outputs) + "\n")

    if ns.summary:
        e2e_list = list(result.e2e_shards) if result.run_e2e else []
        with open(ns.summary, "a", encoding="utf-8") as fh:
            fh.write(
                f"### Merge gate plan: Tier {result.tier.upper()} ({result.lane})\n\n"
                f"{result.reason}\n\n"
                f"- unit shards: `{list(result.shards) if result.run_unit else []}`\n"
                f"- e2e mode: `{result.e2e_mode}` (`{e2e_list}`)\n"
                f"- planner base `{ns.base}` blob `{ns.planner_blob}`\n"
            )

    print("\n".join(outputs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
