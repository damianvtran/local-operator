"""Fail closed when another producer starts inventing a directory for omission.

The fourth handoff regression was not a resolver bug: eager HOME defaults erased
intent before that resolver ran. Empty string is the existing spawn omission
sentinel. New fallback sites require classification here instead of silently
creating a fifth producer with the same bug. This ratchet does not rewrite real
explicit directory choices or ban unrelated home-relative metadata discovery.
"""

from __future__ import annotations

import ast
import importlib
import re
from pathlib import Path

import pytest

# Function identities, not line numbers: source formatting cannot waive the
# guard. Reasons make every retained default reviewable in the producer census.
SAFE_DEFAULTS = {
    # PR 5076 moved the resolver's body (and this fallback) out of
    # ``classify_bash`` into ``_classify_bash_text`` so a final raise-only
    # pass can wrap it; the same line, re-keyed to its new function.
    ("guardrails/classify.py", "_classify_bash_text"): (
        "HOME is a protected-path expansion root for static classification, not a spawn cwd"
    ),
    # Guardrail provenance (PR 3565): pure path resolution for a ranking or
    # evidence check. None spawns, writes session metadata or moves a cwd.
    ("guardrails/check.py", "build_delete_case"): (
        "HOME expands ~ in delete targets for the judge brief; static resolution only"
    ),
    # Ask-escalation (PR 3966): HOME only expands ~ in ask text and delete
    # targets while matching them; ``ctx.cwd`` is passed through undefaulted,
    # so an omitted cwd stays omitted. A match only raises risk, never spawns.
    ("guardrails/check.py", "escalate_asked_targets"): (
        "HOME expands ~ while matching asks against delete targets; static resolution "
        "only, cwd passed through as-is, never a spawn cwd"
    ),
    # Cleanup consent (PR 4493): HOME only expands ~ while matching an ask's
    # exact paths against a delete target; ``ctx.cwd`` passes through as-is.
    ("guardrails/check.py", "apply_cleanup_consent"): (
        "HOME expands ~ while matching an approved ask's exact paths against delete "
        "targets; static resolution only, cwd passed through as-is, never a spawn cwd"
    ),
    ("guardrails/check.py", "evidence_write_verdict"): (
        "resolves a write/edit path exactly as the file tools do (base or process cwd) "
        "to refuse evidence writes; never a spawn cwd"
    ),
    # Cleanup follow-on (PR 3992): HOME only rewrites a leading ~ before regexes are built.
    ("guardrails/check.py", "credential_path_masks"): (
        "HOME expands ~ in credential path values to build redaction masks; never a spawn cwd"
    ),
    ("guardrails/provenance.py", "plan_creations"): (
        "HOME is a protected-path root for deciding what may be recorded as created"
    ),
    ("guardrails/evidence.py", "_b1"): (
        "HOME expands ~ while re-resolving a cited call's creation targets"
    ),
    ("guardrails/evidence.py", "_vouches_for_clone"): (
        "HOME expands ~ while re-resolving a cited call's git clone destination"
    ),
    ("guardrails/evidence.py", "_made_link"): (
        "HOME expands ~ while re-resolving a cited call's ln link path"
    ),
    ("guardrails/evidence.py", "_names_full_path"): (
        "HOME spells the ~-form of a target to compare against call text"
    ),
    # The killed call's spawn env may lack HOME, and the resolver still needs a
    # root for ~. The follow-up git runs by --git-dir with no cwd argument.
    ("guardrails/interrupted_worktree_add.py", "settle_after_kill"): (
        "HOME expands ~ while re-resolving the killed call's own git worktree add "
        "targets; static resolution only, never a spawn cwd or session metadata"
    ),
    ("harness/loop.py", "_guardrail_outcome"): (
        "execution-time cwd for inspecting an already-planned call; "
        "does not write startup/session metadata or erase spawn omission"
    ),
    ("hook_forwarding.py", "load_hook_commands"): "hook config discovery, not session startup",
    ("exec_session.py", "session_cwd"): "publishes the already-constructed Session's cwd",
    ("variables.py", "__init__"): "variable expansion context, not a spawn producer",
    ("cli.py", "viewer_factory"): "intentional CLI shell directory, including explicit HOME",
    ("supplements/candidates.py", "prefilter"): "home-relative candidate discovery",
    ("supplements/denylist.py", "is_sensitive"): "sensitive-path classification only",
    ("tools/builtin.py", "_sessions_move_destination_label"): "approval path rendering only",
    ("server/routes/desktop_settings_intents.py", "resolve"): (
        "anchors an explicitly REQUESTED relative cwd-intent target for validation; "
        "only runs when the user named a target, so it never supplies a cwd for omission"
    ),
    ("library/service.py", "list_assets"): "library index metadata roots",
    ("library/service.py", "get_asset"): "library index metadata roots",
    ("library/index.py", "build_catalog"): "library index metadata roots",
    ("library/indexer.py", "__init__"): "library index metadata roots",
    ("mobile/daemon.py", "api_resume_session"): "after canonical handoff resolution",
    ("code_requests/detect.py", "load_mcp_servers"): "MCP config discovery only",
    ("skills/api.py", "ecosystem_skill_roots"): "skill discovery roots only",
    ("session/frontend_state.py", "refresh_from_session"): "already-running state publication",
    ("session/runtime/launch.py", "_spawn_runtime"): "after canonical handoff resolution",
    ("session/runtime/process.py", "amain"): "final runtime cwd consumer, not a producer",
    # The divergence guard's home is a COMPARISON base, never a directory it hands
    # to a spawn: ``__init__`` resolves it once so an asserting path (always
    # resolved) and ``$HOME`` (not necessarily canonical) are compared in one
    # form, and ``_derive_skip_roots`` expands the home-relative package caches
    # the guard's source sweep must not read. Neither writes startup/session
    # metadata, and neither can erase a spawn omission — it holds no cwd.
    ("divergence.py", "__init__"): (
        "home resolved once as a path-comparison base, not a spawn cwd"
    ),
    ("divergence.py", "_derive_skip_roots"): "home-relative skip roots for the guard's sweep only",
}
DEFAULT = re.compile(
    r"\bor\s+(?:str\(Path\.home\(\)\)|Path\.home\(\)|"
    r"(?:os\.path\.)?expanduser\([\"']~[\"']\)|os\.getcwd\(\))"
)


def _default_sites(package: Path) -> set[tuple[str, str]]:
    hits: set[tuple[str, str]] = set()
    for path in package.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        matches = list(DEFAULT.finditer(source))
        if not matches:
            continue
        functions = [
            node
            for node in ast.walk(ast.parse(source))
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        for match in matches:
            line = source.count("\n", 0, match.start()) + 1
            parents = [
                node
                for node in functions
                if node.lineno <= line <= (node.end_lineno or node.lineno)
            ]
            owner = (
                min(parents, key=lambda node: (node.end_lineno or node.lineno) - node.lineno).name
                if parents
                else "<module>"
            )
            hits.add((path.relative_to(package).as_posix(), owner))
    return hits


def test_eager_directory_defaults_are_all_explicitly_classified() -> None:
    package = Path(__file__).resolve().parents[4] / "local_operator"
    hits = _default_sites(package)
    assert hits == SAFE_DEFAULTS.keys(), (
        "An unclassified cwd/home fallback can erase omission before spawn "
        "and cancel a recorded move. "
        f"New: {hits - SAFE_DEFAULTS.keys()}; removed: {SAFE_DEFAULTS.keys() - hits}"
    )


@pytest.mark.parametrize("engine", ["aida", "librarian"])
def test_orphan_wake_metadata_keeps_an_unspecified_directory(tmp_path: Path, engine: str) -> None:
    from local_operator.wakes import store

    module = importlib.import_module(f"local_operator.{engine}.proactive")
    sid = "cwdorphan001"
    store.write_entry(
        tmp_path,
        sid,
        cwd="",
        schedules=[
            {"id": module.CADENCE_ID, "kind": "scheduled", "message": "engine", "next_due_at": 1},
            {"id": "user-row", "kind": "scheduled", "message": "user", "next_due_at": 1},
        ],
    )
    assert module.reap_orphan_rows(tmp_path) == (sid,)
    kept = store.read_entry(tmp_path, sid)
    assert kept is not None and kept["cwd"] == ""
    assert [row["id"] for row in kept["schedules"]] == ["user-row"]


def test_wake_and_monitor_metadata_do_not_invent_a_storage_directory(tmp_path: Path) -> None:
    from local_operator.wakes.arm import _resolved_cwd

    assert _resolved_cwd(tmp_path / "session", {}) == ""
    # A durable directory actually recorded by a caller is still a choice;
    # never reinterpret a deliberate HOME as omission.
    assert _resolved_cwd(tmp_path / "session", {"cwd": str(Path.home())}) == str(Path.home())


def test_the_census_rejects_a_new_producer_not_just_the_known_relay(tmp_path: Path) -> None:
    (tmp_path / "new_producer.py").write_text(
        "def wake(cwd):\n    return cwd or str(Path.home())\n", encoding="utf-8"
    )
    hits = _default_sites(tmp_path)
    assert hits == {("new_producer.py", "wake")}
    assert hits - SAFE_DEFAULTS.keys(), "a fifth eager default must not disappear from the census"
