"""Guards for the release workflow's publish gates.

``publish.yml`` is the only workflow that can push to PyPI or attach an asset to a
GitHub Release, and until this module existed **no test read it at all** — the three
workflow parsers in ``tests/`` all load ``ci.yml`` specifically, and the only two
occurrences of the string ``publish.yml`` under ``tests/`` were prose in files that do
not read it (``tests/unit/mobile/test_web_bundle_guard.py`` and
``tests/unit/operator/test_operator_authority.py``). So both failure directions of the
manual trigger added in #1588 were silent:

- drop ``github.event_name == 'release'`` from a publisher's ``if:`` and a
  ``workflow_dispatch`` rehearsal — which exists to be run *before* a release, and
  which satisfies every other condition on that job by design — publishes for real;
- mistype the event (``workflow_dispatch``, or a stray quote) and a real release
  publishes nothing, or attaches no asset, with no signal until PyPI shows the gap.

Both are the v0.62.39 class of defect: a release path whose first honest run is the
release itself. ``ci.yml`` already gets this treatment in
``tests/unit/test_ci_hygiene.py``; this is the same shape for the one workflow that
writes outside the repository.

The invariant: **any job that can publish to PyPI or attach a Release asset must
require ``github.event_name == 'release'``** — not merely the job it depends on,
because a dispatched run satisfies every ``needs``-based condition by construction.

WHERE THE GUARD STOPS, said out loud because that sentence is broader than the check:
a job is publish-capable here only when a step's ``uses:`` names one of
:data:`PUBLISHING_ACTIONS`. A publisher expressed another way — ``run: twine upload``,
``gh release upload``, ``uv publish`` — is outside it, and supporting one means adding
its ref to that tuple. Every publisher this workflow has today goes through one of the
two, and ``test_the_workflow_has_publish_capable_jobs_to_guard`` fails if that stops
being true, so the boundary cannot go silently stale — but it is an enumeration, not
a proof over every way a job could publish.

Each assertion below is mutation-tested against the defect it claims to catch, so a
checker that silently stopped discriminating cannot pass this module.
"""

from __future__ import annotations

import copy
import re
import runpy
from pathlib import Path
from typing import Any

import pytest
import yaml

# Release/dispatch must inspect the same event target the build consumes, not
# mutable main or a classifier-selected PR subset.
RELEASE_TARGET_REF = "${{ github.event.release.tag_name || github.sha }}"
IMMUTABLE_SOURCE_REF = "${{ github.sha }}"
INVARIANT_JOB = "release-invariants"


def _release_invariant_problems(doc: dict[Any, Any]) -> list[str]:
    jobs = doc["jobs"]
    gate = jobs.get(INVARIANT_JOB, {})
    problems = []
    if not gate or "if" in gate or gate.get("needs") or gate.get("continue-on-error"):
        problems.append("invariant job can be skipped")
    steps = gate.get("steps", [])
    if any("if" in step or step.get("continue-on-error") for step in steps):
        problems.append("invariant step can be skipped")
    checkout = [step for step in steps if str(step.get("uses", "")).startswith("actions/checkout@")]
    if not checkout or checkout[0].get("with", {}).get("ref") != RELEASE_TARGET_REF:
        problems.append("invariant checkout is not the event target")
    node = [step for step in steps if str(step.get("uses", "")).startswith("actions/setup-node@")]
    if not node or str(node[0].get("with", {}).get("node-version")) != "24":
        problems.append("invariant Node is not 24")
    python = [
        step for step in steps if str(step.get("uses", "")).startswith("actions/setup-python@")
    ]
    if not python or str(python[0].get("with", {}).get("python-version")) != "3.12":
        problems.append("invariant Python is not 3.12")
    run = "\n".join(step.get("run", "") for step in steps)
    commands = [
        "python scripts/i18n/generate.py --check",
        "python scripts/i18n/check.py --audit-base HEAD^",
    ]
    if not all(command in run.splitlines() for command in commands):
        problems.append("invariant commands missing")
    elif run.index(commands[0]) > run.index(commands[1]):
        problems.append("invariant commands reordered")
    if 'test "$(git rev-parse HEAD)" = "$GITHUB_SHA"' not in run:
        problems.append("event SHA is not verified")
    for name in ("release-build", "extension-release"):
        needs = jobs[name].get("needs", [])
        if isinstance(needs, str):
            needs = [needs]
        if INVARIANT_JOB not in needs:
            problems.append(f"{name} bypasses invariant dependency")

    def ancestors(name: str, visited: set[str]) -> set[str]:
        if name in visited:
            return set()
        visited.add(name)
        needs = jobs[name].get("needs", [])
        if isinstance(needs, str):
            needs = [needs]
        return set(needs).union(*(ancestors(parent, visited) for parent in needs))

    for name in _publishing_jobs(doc):
        if INVARIANT_JOB not in ancestors(name, set()):
            problems.append(f"{name} publisher bypasses invariants")
    for name in ("release-build", "extension-release", "keyagent-macos"):
        condition = str(jobs[name].get("if", ""))
        if "always(" in condition or "cancelled(" in condition:
            problems.append(f"{name} overrides dependency success")
        for step in jobs[name]["steps"]:
            if str(step.get("uses", "")).startswith("actions/checkout@"):
                if step.get("with", {}).get("ref") != IMMUTABLE_SOURCE_REF:
                    problems.append(f"{name} checkout is not immutable event SHA")
        checkout_index = next(
            i
            for i, step in enumerate(jobs[name]["steps"])
            if str(step.get("uses", "")).startswith("actions/checkout@")
        )
        identity = jobs[name]["steps"][checkout_index + 1]
        if (
            identity.get("run", "").strip() != 'test "$(git rev-parse HEAD)" = "$GITHUB_SHA"'
            or "if" in identity
            or identity.get("continue-on-error")
        ):
            problems.append(f"{name} source identity is not checked before consumption")
    return problems


def _tag_retarget_model(doc: dict[Any, Any], event: str, tag_moved: bool) -> dict[str, Any]:
    """Nonwriting model of actual checkout expressions/needs, not Actions execution."""
    jobs = doc["jobs"]
    event_sha, moved_sha = "a" * 40, "b" * 40

    def resolve(ref: str, tag_sha: str) -> str:
        if ref == IMMUTABLE_SOURCE_REF:
            return event_sha
        if ref == RELEASE_TARGET_REF:
            return tag_sha if event == "release" else event_sha
        raise AssertionError(f"unsupported source-ref expression: {ref}")

    def checkout(name: str) -> str:
        return next(
            step["with"]["ref"]
            for step in jobs[name]["steps"]
            if str(step.get("uses", "")).startswith("actions/checkout@")
        )

    def gate_dependency(name: str, visited: set[str]) -> bool:
        if name == INVARIANT_JOB:
            return True
        if name in visited:
            return False
        visited.add(name)
        needs = jobs[name].get("needs", [])
        if isinstance(needs, str):
            needs = [needs]
        return any(gate_dependency(parent, visited) for parent in needs)

    validated = resolve(checkout(INVARIANT_JOB), event_sha)
    assert validated == event_sha
    later_tag = moved_sha if tag_moved else event_sha
    # Extension is release-only; its dispatch ref is still checked as a source
    # configuration control, not a claim that the dispatch actually runs it.
    rows = {}
    for name in ("release-build", "extension-release", "keyagent-macos"):
        steps = jobs[name]["steps"]
        index = next(
            i
            for i, step in enumerate(steps)
            if str(step.get("uses", "")).startswith("actions/checkout@")
        )
        next_step = steps[index + 1]
        identity_assert = (
            next_step.get("run", "").strip() == 'test "$(git rev-parse HEAD)" = "$GITHUB_SHA"'
            and "if" not in next_step
            and not next_step.get("continue-on-error")
        )
        source = resolve(checkout(name), later_tag)
        dependency = gate_dependency(name, set())
        rows[name] = {
            "guard_dependency": dependency,
            "validated_commit": validated,
            "source_commit": source,
            "identity_assert": identity_assert,
            "build_reachable": dependency and (not identity_assert or source == event_sha),
        }
    return rows


def test_release_tag_retarget_cannot_change_validated_source() -> None:
    for event, moved in (("release", True), ("release", False), ("workflow_dispatch", True)):
        rows = _tag_retarget_model(_workflow(), event, moved)
        assert all(row["guard_dependency"] for row in rows.values())
        assert all(row["source_commit"] == row["validated_commit"] for row in rows.values())
        assert all(row["build_reachable"] for row in rows.values())


def test_each_mutable_source_ref_is_rejected_after_guard_success() -> None:
    for name in ("release-build", "extension-release", "keyagent-macos"):
        doc = copy.deepcopy(_workflow())
        step = next(
            step
            for step in doc["jobs"][name]["steps"]
            if str(step.get("uses", "")).startswith("actions/checkout@")
        )
        step["with"]["ref"] = RELEASE_TARGET_REF
        row = _tag_retarget_model(doc, "release", True)[name]
        assert row["guard_dependency"]
        assert row["source_commit"] != row["validated_commit"]
        assert not row["build_reachable"]
        assert f"{name} checkout is not immutable event SHA" in _release_invariant_problems(doc)


def test_old_unchecked_tag_retarget_cannot_return_silently() -> None:
    for name in ("release-build", "extension-release", "keyagent-macos"):
        doc = copy.deepcopy(_workflow())
        steps = doc["jobs"][name]["steps"]
        index = next(
            i
            for i, step in enumerate(steps)
            if str(step.get("uses", "")).startswith("actions/checkout@")
        )
        steps[index]["with"]["ref"] = RELEASE_TARGET_REF
        del steps[index + 1]
        row = _tag_retarget_model(doc, "release", True)[name]
        assert row["build_reachable"] and row["source_commit"] != row["validated_commit"]
        assert _release_invariant_problems(doc)


def test_source_identity_assertion_cannot_be_skipped() -> None:
    for name in ("release-build", "extension-release", "keyagent-macos"):
        doc = copy.deepcopy(_workflow())
        steps = doc["jobs"][name]["steps"]
        index = next(
            i
            for i, step in enumerate(steps)
            if str(step.get("uses", "")).startswith("actions/checkout@")
        )
        steps[index + 1]["if"] = "${{ false }}"
        assert (
            f"{name} source identity is not checked before consumption"
            in _release_invariant_problems(doc)
        )


def test_extension_change_detection_uses_verified_commit() -> None:
    step = next(
        step
        for step in _workflow()["jobs"]["extension-release"]["steps"]
        if step.get("id") == "ext-changed"
    )
    assert '"${GITHUB_SHA}^"' in step["run"]
    assert 'git diff --quiet "$PREV_TAG" "$GITHUB_SHA" -- extension/' in step["run"]
    assert 'git diff --quiet "$PREV_TAG" "$CURRENT_TAG"' not in step["run"]


def test_release_invariants_guard_both_event_paths() -> None:
    doc = _workflow()
    assert {"release", "workflow_dispatch"} <= set(_triggers(doc))
    assert _release_invariant_problems(doc) == []


def test_release_invariants_cannot_be_conditionally_skipped() -> None:
    doc = copy.deepcopy(_workflow())
    for condition in ("needs.changes.outputs.i18n == 'true'", "${{ false }}", False):
        doc["jobs"][INVARIANT_JOB]["if"] = condition
        assert "invariant job can be skipped" in _release_invariant_problems(doc)


def test_release_invariant_steps_cannot_be_skipped() -> None:
    doc = copy.deepcopy(_workflow())
    doc["jobs"][INVARIANT_JOB]["steps"][-1]["if"] = "${{ false }}"
    assert "invariant step can be skipped" in _release_invariant_problems(doc)


def test_release_invariant_commands_cannot_be_dropped_or_reordered() -> None:
    for mutation in ("drop", "reorder"):
        doc = copy.deepcopy(_workflow())
        step = doc["jobs"][INVARIANT_JOB]["steps"][-1]
        generation = "python scripts/i18n/generate.py --check"
        parity = "python scripts/i18n/check.py --audit-base HEAD^"
        if mutation == "drop":
            step["run"] = step["run"].replace(parity, "echo parity skipped")
            expected = "invariant commands missing"
        else:
            step["run"] = step["run"].replace(generation, "SWAP").replace(parity, generation)
            step["run"] = step["run"].replace("SWAP", parity)
            expected = "invariant commands reordered"
        assert expected in _release_invariant_problems(doc)


def test_release_build_and_extension_cannot_bypass_guard() -> None:
    for name in ("release-build", "extension-release"):
        doc = copy.deepcopy(_workflow())
        doc["jobs"][name]["needs"] = []
        assert f"{name} bypasses invariant dependency" in _release_invariant_problems(doc)


def test_pypi_cannot_drop_transitive_invariant_dependency() -> None:
    doc = copy.deepcopy(_workflow())
    doc["jobs"]["pypi-publish"]["needs"] = []
    assert "pypi-publish publisher bypasses invariants" in _release_invariant_problems(doc)


def test_release_guard_cannot_depend_on_pr_classifier() -> None:
    doc = copy.deepcopy(_workflow())
    doc["jobs"]["changes"] = {"runs-on": "ubuntu-latest", "steps": []}
    doc["jobs"][INVARIANT_JOB]["needs"] = ["changes"]
    assert "invariant job can be skipped" in _release_invariant_problems(doc)


def test_release_build_cannot_ignore_guard_failure() -> None:
    doc = copy.deepcopy(_workflow())
    doc["jobs"]["release-build"]["if"] = "${{ always() }}"
    assert "release-build overrides dependency success" in _release_invariant_problems(doc)


def test_release_invariant_cannot_check_mutable_main() -> None:
    doc = copy.deepcopy(_workflow())
    step = doc["jobs"][INVARIANT_JOB]["steps"][0]
    step["with"]["ref"] = "main"
    assert "invariant checkout is not the event target" in _release_invariant_problems(doc)


REPO = Path(__file__).resolve().parents[2]
PUBLISH_YML = REPO / ".github" / "workflows" / "publish.yml"

#: The action refs that write outside the repository. A step using one of these is
#: what makes a job publish-capable; the assertion below fails loudly if neither is
#: found, so renaming an action breaks this module rather than emptying it.
PUBLISHING_ACTIONS = (
    "pypa/gh-action-pypi-publish",
    "softprops/action-gh-release",
)

#: The event gate, as it must appear in a publisher's ``if:``. Compared after
#: whitespace normalisation so a reflowed expression is still recognised.
RELEASE_EVENT_GATE = "github.event_name == 'release'"


def _workflow() -> dict[Any, Any]:
    """``publish.yml`` as parsed YAML.

    PyYAML resolves the bare ``on:`` key to the boolean ``True`` (YAML 1.1), so the
    trigger block is read through the same normalisation in one place rather than
    re-derived per test.
    """
    return yaml.safe_load(PUBLISH_YML.read_text())


def _triggers(doc: dict[Any, Any]) -> dict[str, Any]:
    """The ``on:`` block, keyed by event name whatever PyYAML did to the key."""
    block = doc.get("on", doc.get(True))
    assert isinstance(block, dict), "publish.yml has no trigger block"
    return {str(k): v for k, v in block.items()}


def _normalised(text: Any) -> str:
    return " ".join(str(text or "").split())


def _publishing_jobs(doc: dict[Any, Any]) -> dict[str, str]:
    """Map job name -> the publishing action that job invokes.

    A job is publish-capable when any of its steps uses one of
    :data:`PUBLISHING_ACTIONS`. Returns ``{}`` only for a workflow that genuinely
    has none, which the caller must treat as a failure of this module's premise
    rather than as a pass.
    """
    found: dict[str, str] = {}
    for name, job in doc["jobs"].items():
        for step in job.get("steps") or []:
            uses = _normalised(step.get("uses"))
            for action in PUBLISHING_ACTIONS:
                if uses.startswith(action):
                    found[name] = action
    return found


def _ungated_publishers(doc: dict[Any, Any]) -> list[str]:
    """Publish-capable jobs whose own ``if:`` does not require the release event."""
    return sorted(
        name
        for name in _publishing_jobs(doc)
        if RELEASE_EVENT_GATE not in _normalised(doc["jobs"][name].get("if"))
    )


def test_the_workflow_has_publish_capable_jobs_to_guard() -> None:
    """The premise: a gate test over an empty set passes for the wrong reason."""
    publishers = _publishing_jobs(_workflow())
    assert publishers, (
        "no job in publish.yml invokes a publishing action — either the release path "
        "moved out of this file, or an action ref was renamed and this module stopped "
        f"looking at anything. Looked for: {PUBLISHING_ACTIONS}"
    )
    assert "pypi-publish" in publishers, (
        "the PyPI publisher is gone or renamed; the gate assertions below would no "
        "longer cover the upload that v0.62.39 never made"
    )


def test_every_publish_capable_job_requires_the_release_event() -> None:
    """A dispatched run must reach no publisher.

    The gate must be on the JOB, not inferred from what it ``needs``: a dispatched
    run satisfies every ``needs``-based condition by construction — that is the whole
    point of the manual trigger — so the event check is the only thing standing
    between a rehearsal and a real upload.
    """
    ungated = _ungated_publishers(_workflow())
    assert not ungated, (
        f"{ungated} can publish without requiring the release event; a "
        "workflow_dispatch run would reach it. Add "
        f"`if: ${{{{ {RELEASE_EVENT_GATE} && … }}}}` to the job."
    )


def test_a_manual_dispatch_reaches_the_signing_job_but_no_publisher() -> None:
    """Both halves of the trigger's contract, from the parsed workflow.

    A dispatch that cannot reach ``keyagent-macos`` is useless — that job is the only
    place the signed bundle is ever built, so a release-gated one reproduces the
    defect the trigger exists to end.
    """
    doc = _workflow()
    assert "workflow_dispatch" in _triggers(doc), (
        "publish.yml does not expose workflow_dispatch, so the signing job can only "
        "be tested by cutting a release"
    )
    assert "keyagent-macos" in doc["jobs"], "the signing job is gone or renamed"
    keyagent_if = _normalised(doc["jobs"]["keyagent-macos"].get("if"))
    assert "github.event_name" not in keyagent_if, (
        "keyagent-macos is gated on the event, so a manual dispatch can no longer "
        "build and sign the bundle — the dispatch exists to prove that path before a tag"
    )
    assert not _ungated_publishers(doc)


def test_the_pypi_publisher_still_depends_on_the_signed_macos_wheel() -> None:
    """The other half of the release contract, pinned for the same reason.

    ``pypi-publish`` needing ``keyagent-macos`` is what stops a release shipping a
    pure wheel when the signing job fails: ``supported()`` is True on macOS, so the
    key agent's presence tier is what the macOS wheel carries, and publishing without
    it is the silent downgrade the design forbids. Dropping that edge is silent too —
    the publish succeeds, minus the feature.
    """
    doc = _workflow()
    needs = doc["jobs"]["pypi-publish"].get("needs") or []
    if isinstance(needs, str):
        needs = [needs]
    assert "keyagent-macos" in needs, (
        "pypi-publish no longer needs keyagent-macos, so a release whose signing job "
        "failed would publish the pure wheel alone"
    )


# The Radient Inc. organization identity and its key-agent profile. The team id did
# not change when the individual account became an organization, so a run fed the
# retired individual p12 + profile (still stored, as the rollback path) would pass
# every structural check in the job; only these bindings and the post-sign Authority
# assertion distinguish the two identities.
KEYAGENT_SECRETS = {
    "MACOS_DEVID_APP_P12_BASE64",
    "MACOS_DEVID_APP_P12_PASSWORD",
    "MACOS_KEYAGENT_PROFILE_BASE64",
}
RETIRED_KEYAGENT_SECRETS = {
    "MACOS_SIGNING_P12_BASE64",
    "MACOS_SIGNING_P12_PASSWORD",
    "MACOS_SIGNING_PROFILE_BASE64",
}
KEYAGENT_AUTHORITY = "Developer ID Application: Radient Inc. (SHA2U6KT7V)"
KEYAGENT_TEAM = "SHA2U6KT7V"
_KEYAGENT_SIGN_STEP = "Assemble and sign lop-keyagent.app"
_KEYAGENT_WHEEL_STEP = "Build the macOS wheel"
# What the assertion step has to DO, not only declare. Pinning `env` alone let a
# `run: true` (or a comparison weakened to `in`) keep the test green while nothing
# was asserted. Each fragment is one load-bearing part of the step: reading the
# finished signature, comparing the whole chain and the team against the pinned
# values, and failing the job on a mismatch rather than printing it.
_KEYAGENT_ASSERTION_FRAGMENTS = (
    "set -euo pipefail",
    'codesign -dv --verbose=4 "$RUNNER_TEMP/lop-keyagent.app"',
    'os.environ["EXPECTED_AUTHORITY"]',
    "if authorities != wanted:\n    raise SystemExit(",
    'if teams != [os.environ["EXPECTED_TEAM"]]:\n    raise SystemExit(',
)


def _keyagent_identity_problems(doc: dict[Any, Any]) -> list[str]:
    job = doc["jobs"]["keyagent-macos"]
    steps = job["steps"]
    # The whole job serialized, so a secret read through `with:` or inline in a
    # `run:` script counts the same as one bound in `env:`. YAML comments are gone
    # after parsing, so the workflow's prose about the retired names is not a hit.
    job_text = yaml.safe_dump(job, width=10**6)
    problems = [
        f"{name} is not bound"
        for name in sorted(KEYAGENT_SECRETS)
        if f"secrets.{name} " not in job_text.replace("}}", " }}")
    ]
    problems += [
        f"{name} (retired) is still read"
        for name in sorted(RETIRED_KEYAGENT_SECRETS)
        if f"secrets.{name}" in job_text
    ]
    assertions = [
        i
        for i, s in enumerate(steps)
        if (s.get("env") or {}).get("EXPECTED_AUTHORITY") and s.get("name") != _LAUNCHER_ASSERT_STEP
    ]
    if len(assertions) != 1:
        return [*problems, "no post-sign assertion of the organization Authority"]
    index = assertions[0]
    step = steps[index]
    if step["env"]["EXPECTED_AUTHORITY"] != KEYAGENT_AUTHORITY:
        problems.append("no post-sign assertion of the organization Authority")
    if str(step["env"].get("EXPECTED_TEAM")) != KEYAGENT_TEAM:
        problems.append(f"the assertion does not pin EXPECTED_TEAM to {KEYAGENT_TEAM}")
    run = str(step.get("run", ""))
    problems += [
        f"the assertion step does not run {fragment!r}"
        for fragment in _KEYAGENT_ASSERTION_FRAGMENTS
        if fragment not in run
    ]
    # An assertion after the wheel build has already let the wrong identity into
    # the uploaded artefact; one before the signing step reads nothing.
    names = [s.get("name") for s in steps]
    for needed in (_KEYAGENT_SIGN_STEP, _KEYAGENT_WHEEL_STEP):
        if needed not in names:
            problems.append(f"no step named {needed!r}")
    if _KEYAGENT_SIGN_STEP in names and not names.index(_KEYAGENT_SIGN_STEP) < index:
        problems.append("the assertion runs before the key agent is signed")
    if _KEYAGENT_WHEEL_STEP in names and not index < names.index(_KEYAGENT_WHEEL_STEP):
        problems.append("the assertion runs after the macOS wheel is built")
    return problems


def _keyagent_assertion_step(doc: dict[Any, Any]) -> dict[Any, Any]:
    (step,) = [
        s
        for s in doc["jobs"]["keyagent-macos"]["steps"]
        if (s.get("env") or {}).get("EXPECTED_AUTHORITY") and s.get("name") != _LAUNCHER_ASSERT_STEP
    ]
    return step


# ---------------------------------------------------------------------------
# The LaunchAgent launcher: signed by the organization in the same job, and
# shipped inside the macOS wheel. Background Task Management names every Local
# Operator login item after it, so a launcher signed by anyone else — or not
# shipped — puts "python3" (or a personal developer name) back in Login Items.
# ---------------------------------------------------------------------------

_LAUNCHER_SIGN_STEP = "Assemble and sign the LaunchAgent launcher"
_LAUNCHER_ASSERT_STEP = "Assert the launcher signing identity"


def test_the_launcher_is_signed_by_the_organization_and_shipped_in_the_wheel() -> None:
    steps = _workflow()["jobs"]["keyagent-macos"]["steps"]
    names = [s.get("name") for s in steps]
    sign = steps[names.index(_LAUNCHER_SIGN_STEP)]
    check = steps[names.index(_LAUNCHER_ASSERT_STEP)]
    wheel = steps[names.index(_KEYAGENT_WHEEL_STEP)]
    # Same throwaway-keychain identity as the key agent, addressed by hash.
    assert "packaging/macos/assemble_launcher_bundle.sh" in sign["run"]
    assert '--identity "$IDENTITY_SHA"' in sign["run"]
    assert check["env"]["EXPECTED_AUTHORITY"] == KEYAGENT_AUTHORITY
    assert str(check["env"]["EXPECTED_TEAM"]) == KEYAGENT_TEAM
    assert check["env"]["EXPECTED_IDENTIFIER"] == "com.local-operator.launcher"
    assert 'codesign -dv --verbose=4 "$RUNNER_TEMP/Local Operator.lopruntime"' in check["run"]
    assert 'if values("Authority") != wanted:' in check["run"]
    # Order: signed, then asserted, then packed — an assertion after the wheel has
    # already let the wrong identity into the uploaded artefact.
    assert (
        names.index(_KEYAGENT_SIGN_STEP)
        < names.index(_LAUNCHER_SIGN_STEP)
        < names.index(_LAUNCHER_ASSERT_STEP)
        < names.index(_KEYAGENT_WHEEL_STEP)
    )
    assert '--launcher "$RUNNER_TEMP/Local Operator.lopruntime"' in wheel["run"]
    assert "Local Operator.lopruntime/Contents/MacOS/Local Operator" in wheel["run"]


def test_the_key_agent_is_signed_with_the_organization_identity() -> None:
    """The signing job reads the organization secrets and asserts who signed."""
    assert _keyagent_identity_problems(_workflow()) == []


def test_the_identity_checker_catches_a_reverted_secret_and_a_dropped_assertion() -> None:
    doc = _workflow()
    reverted = copy.deepcopy(doc)
    for step in reverted["jobs"]["keyagent-macos"]["steps"]:
        for key, value in (step.get("env") or {}).items():
            step["env"][key] = str(value).replace(
                "MACOS_KEYAGENT_PROFILE_BASE64", "MACOS_SIGNING_PROFILE_BASE64"
            )
    assert "MACOS_SIGNING_PROFILE_BASE64 (retired) is still read" in (
        _keyagent_identity_problems(reverted)
    )
    dropped = copy.deepcopy(doc)
    dropped["jobs"]["keyagent-macos"]["steps"] = [
        s
        for s in dropped["jobs"]["keyagent-macos"]["steps"]
        if not (s.get("env") or {}).get("EXPECTED_AUTHORITY")
    ]
    assert "no post-sign assertion of the organization Authority" in (
        _keyagent_identity_problems(dropped)
    )


def _neuter_the_assertion(doc: dict[Any, Any]) -> str:
    _keyagent_assertion_step(doc)["run"] = "true\n"
    return "the assertion step does not run 'codesign -dv"


def _read_a_retired_secret_inline(doc: dict[Any, Any]) -> str:
    step = _keyagent_assertion_step(doc)
    step["run"] = 'echo "${{ secrets.MACOS_SIGNING_P12_BASE64 }}" >/dev/null\n' + step["run"]
    return "MACOS_SIGNING_P12_BASE64 (retired) is still read"


def _move_the_assertion_after_the_wheel(doc: dict[Any, Any]) -> str:
    steps = doc["jobs"]["keyagent-macos"]["steps"]
    step = _keyagent_assertion_step(doc)
    steps.remove(step)
    names = [s.get("name") for s in steps]
    steps.insert(names.index(_KEYAGENT_WHEEL_STEP) + 1, step)
    return "the assertion runs after the macOS wheel is built"


def _change_the_expected_team(doc: dict[Any, Any]) -> str:
    _keyagent_assertion_step(doc)["env"]["EXPECTED_TEAM"] = "ABCDE12345"
    return f"the assertion does not pin EXPECTED_TEAM to {KEYAGENT_TEAM}"


def _weaken_the_comparison(doc: dict[Any, Any]) -> str:
    step = _keyagent_assertion_step(doc)
    step["run"] = step["run"].replace(
        "if authorities != wanted:", "if wanted[0] not in authorities:"
    )
    return "the assertion step does not run 'if authorities != wanted:"


@pytest.mark.parametrize(
    "mutate",
    [
        _neuter_the_assertion,
        _read_a_retired_secret_inline,
        _move_the_assertion_after_the_wheel,
        _change_the_expected_team,
        _weaken_the_comparison,
    ],
)
def test_the_identity_checker_catches_a_hollowed_assertion(mutate: Any) -> None:
    """Negative control: each regression QA measured returning ``[]`` is now caught."""
    doc = _workflow()
    expected = mutate(doc)
    problems = _keyagent_identity_problems(doc)
    assert any(problem.startswith(expected) for problem in problems), problems


# --- the checker itself, against the two defects it exists to catch -------------
# Without these, a checker that returned `[]` for every input would pass every
# assertion above — the failure mode this whole module is a response to.


def _with_gate_removed(gate: str = RELEASE_EVENT_GATE) -> dict[Any, Any]:
    """A copy of the workflow with ``gate`` stripped out of every ``if:``."""
    doc = copy.deepcopy(_workflow())
    for job in doc["jobs"].values():
        if isinstance(job.get("if"), str):
            job["if"] = job["if"].replace(gate, "").replace(" &&  && ", " && ")
    return doc


def test_the_gate_check_catches_a_dropped_gate() -> None:
    """Defect 1: the literal is deleted, and a dispatch can publish."""
    mutated = _with_gate_removed()
    assert _ungated_publishers(mutated), (
        "removing the release-event gate from every job did not make any job look "
        "ungated — this module cannot catch the defect it exists for"
    )
    assert set(_ungated_publishers(mutated)) == set(_publishing_jobs(mutated))


def test_the_gate_check_catches_a_mistyped_event() -> None:
    """Defect 2: the gate is present but names the wrong event.

    ``workflow_dispatch`` here is the plausible mis-edit, and it fails in the
    direction nobody watches: the rehearsal still works, so the mistake is only
    visible when a real release PUBLISHES NOTHING.
    """
    doc = copy.deepcopy(_workflow())
    for job in doc["jobs"].values():
        if isinstance(job.get("if"), str):
            job["if"] = job["if"].replace(
                RELEASE_EVENT_GATE, "github.event_name == 'workflow_dispatch'"
            )
    assert set(_ungated_publishers(doc)) == set(_publishing_jobs(doc))


def test_the_gate_check_would_catch_a_second_publisher_job() -> None:
    """A new publisher added without the gate must be caught too.

    The defect this guards is additive: someone adds a job that uploads an asset and
    does not carry the gate over, which today would publish from a rehearsal.
    """
    doc = copy.deepcopy(_workflow())
    doc["jobs"]["brand-new-publisher"] = {
        "runs-on": "ubuntu-latest",
        "steps": [{"uses": "softprops/action-gh-release@v3"}],
    }
    assert "brand-new-publisher" in _ungated_publishers(doc)


# --- PyPI's 10 GB project cap: slim wheels, no sdist on PyPI ---------------------
# v0.90.18/19 were refused with `400 Project size too large`. The fix is two edits to
# this workflow that are each one silent deletion away from reopening the cap: the
# slimming step and the wheels-only assertion before the upload.


def _step_index(steps: list[dict[Any, Any]], needle: str) -> int:
    """Index of the first step whose ``run:`` or ``uses:`` contains ``needle``."""
    for index, step in enumerate(steps):
        if needle in str(step.get("run", "")) or needle in str(step.get("uses", "")):
            return index
    raise AssertionError(f"no step contains {needle!r}")


def test_release_build_slims_the_wheel_and_splits_the_sdist_before_upload() -> None:
    steps = _workflow()["jobs"]["release-build"]["steps"]
    slim = _step_index(steps, "scripts/slim_wheel.py")
    assert "mv dist/*.tar.gz sdist/" in steps[slim]["run"]
    assert "check_dist_size.py --wheels-only dist/" in steps[slim]["run"]
    assert slim < _step_index(steps, "actions/upload-artifact")


#: The publisher's shell guard (no checkout there, so no check_dist_size.py) and the
#: upstream ``--wheels-only`` runs on the two artifacts the publisher downloads.
_PUBLISHER_GUARD = "! -name '*.whl'"
_UPSTREAM_GUARDS = {
    "release-build": "check_dist_size.py --wheels-only dist/",
    "keyagent-macos": 'check_dist_size.py --wheels-only "$RUNNER_TEMP/macos-dist"',
}


def _assert_wheels_only_guards(doc: dict[Any, Any]) -> None:
    jobs = doc["jobs"]
    steps = jobs["pypi-publish"]["steps"]
    guard = _step_index(steps, _PUBLISHER_GUARD)
    assert "-eq 2" in steps[guard]["run"], "the exactly-two-wheels count is gone"
    assert guard < _step_index(steps, "pypa/gh-action-pypi-publish")
    assert "if" not in steps[guard] and not steps[guard].get("continue-on-error")
    for job, needle in _UPSTREAM_GUARDS.items():
        upstream = jobs[job]["steps"]
        index = _step_index(upstream, needle)
        assert index < _step_index(upstream, "actions/upload-artifact")


def test_both_upload_artifacts_and_the_publisher_are_wheels_only_guarded() -> None:
    _assert_wheels_only_guards(_workflow())


@pytest.mark.parametrize(
    ("job", "needle"), [("pypi-publish", _PUBLISHER_GUARD), *_UPSTREAM_GUARDS.items()]
)
def test_deleting_any_wheels_only_guard_fails_the_check(job: str, needle: str) -> None:
    """Negative control: each guard is load-bearing for the assertion above."""
    doc = _workflow()
    for step in doc["jobs"][job]["steps"]:
        if needle in str(step.get("run", "")):
            step["run"] = str(step["run"]).replace(needle, "")
    with pytest.raises(AssertionError):
        _assert_wheels_only_guards(doc)


def test_the_pypi_publisher_runs_no_repository_code() -> None:
    """The job holding ``id-token: write`` downloads and uploads, nothing else.

    PyPA advises against a checkout in the trusted-publishing job
    (pypa/gh-action-pypi-publish#237); the budget/wheels-only checks run upstream.
    """
    steps = _workflow()["jobs"]["pypi-publish"]["steps"]
    assert not [s for s in steps if str(s.get("uses", "")).startswith("actions/checkout@")]
    assert "scripts/" not in " ".join(str(s.get("run", "")) for s in steps)


def test_the_sdist_is_attached_to_the_github_release() -> None:
    doc = _workflow()
    assert _publishing_jobs(doc).get("sdist-release") == "softprops/action-gh-release"
    job = doc["jobs"]["sdist-release"]
    assert job["permissions"] == {"contents": "write"}
    assert "release-sdist" in str(job["steps"])


@pytest.mark.parametrize("workflow", ["release-gate.yml", "publish.yml"])
def test_release_audit_gate_validates_the_event_parent(workflow: str) -> None:
    """Both paths must carry the real parent into the append-only audit gate;
    fixing only the rehearsal leaves publication broken after tagging."""
    doc = yaml.safe_load((Path(__file__).parents[2] / ".github/workflows" / workflow).read_text())

    def problems(candidate: dict[Any, Any]) -> list[str]:
        steps = candidate["jobs"][INVARIANT_JOB]["steps"]
        checkout = next(s for s in steps if str(s.get("uses", "")).startswith("actions/checkout@"))
        run = "\n".join(s.get("run", "") for s in steps)
        result = []
        if checkout.get("with", {}).get("fetch-depth") != 2:
            result.append("parent unavailable")
        if "python scripts/i18n/check.py --audit-base HEAD^" not in run.splitlines():
            result.append("parent not validated")
        if "--audit-structural-only" in run:
            result.append("validation bypassed")
        return result

    assert problems(doc) == []
    for mutation, expected in [("depth", "parent unavailable"), ("base", "parent not validated")]:
        altered = copy.deepcopy(doc)
        steps = altered["jobs"][INVARIANT_JOB]["steps"]
        if mutation == "depth":
            next(s for s in steps if str(s.get("uses", "")).startswith("actions/checkout@"))[
                "with"
            ].pop("fetch-depth")
        else:
            for step in steps:
                if "run" in step:
                    step["run"] = step["run"].replace(" --audit-base HEAD^", "")
        assert expected in problems(altered)


# --- PR-side wheels are built in the release shape -------------------------------------
# ci.yml's packaging-smoke-build and release-gate.yml's release-artifact enforce the
# 25.7 MiB PR budget. They must build the phone bundle BEFORE `python -m build`, as
# publish.yml does, or the wheel they measure lacks dist/ and keeps the ~1.0 MB of web
# build inputs slim_wheel.py drops only when dist/ is present (scripts/slim_wheel.py).

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"


def _bundle_order_problems(steps: list[dict[str, Any]]) -> list[str]:
    def first(predicate: Any) -> int | None:
        return next((n for n, step in enumerate(steps) if predicate(step)), None)

    def runs(text: str) -> Any:
        return lambda step: text in str(step.get("run", ""))

    bundle = first(
        lambda step: "pnpm build" in str(step.get("run", ""))
        and "pnpm install --frozen-lockfile" in str(step.get("run", ""))
        and (
            step.get("working-directory") == "local_operator/mobile/web"
            or "cd local_operator/mobile/web" in str(step.get("run", ""))
        )
    )
    build = first(runs("python -m build"))
    slim = first(runs("scripts/slim_wheel.py"))
    size = first(runs("scripts/check_dist_size.py --budget-mib 25.7"))
    problems = []
    if bundle is None:
        problems.append("no mobile web bundle build")
    if build is None or slim is None or size is None:
        problems.append("build/slim/size step missing")
    if bundle is not None and build is not None and bundle > build:
        problems.append("bundle built after python -m build")
    if not any(
        "local_operator/mobile/web/dist/index.html" in str(step.get("run", "")) for step in steps
    ):
        problems.append("no bundle-in-wheel assert")
    if any("if" in step for step in steps[: (build or 0) + 1]):
        problems.append("a build step is conditional")
    return problems


@pytest.mark.parametrize(
    ("workflow", "job"),
    [("ci.yml", "packaging-smoke-build"), ("release-gate.yml", "release-artifact-build")],
)
def test_pr_side_wheels_build_the_phone_bundle_before_the_wheel(workflow: str, job: str) -> None:
    doc = yaml.safe_load((WORKFLOWS / workflow).read_text())
    assert _bundle_order_problems(doc["jobs"][job]["steps"]) == []


def test_size_budgets_and_workflow_pr_lines_share_one_overhead_derivation() -> None:
    """BUDGET, KEYAGENT_OVERHEAD and every workflow --budget-mib move together.

    v0.133.0 failed keyagent-macos after tagging because BUDGET/overhead and the PR
    line were derived from a stale 0.07 MiB helper overhead. Pin the exact MiB
    identity ``25.7 + 0.35 + 0.05 == 26.1`` and the byte identity so editing one
    without the others fails here on the PR.
    """
    size = runpy.run_path(str(WORKFLOWS.parents[1] / "scripts" / "check_dist_size.py"))
    budget, overhead, mib = size["BUDGET"], size["KEYAGENT_OVERHEAD"], size["MIB"]
    for workflow, job in (
        ("ci.yml", "packaging-smoke-build"),
        ("release-gate.yml", "release-artifact-build"),
    ):
        text = (WORKFLOWS / workflow).read_text()
        found = re.findall(r"check_dist_size\.py --budget-mib ([0-9.]+)", text)
        assert found and set(found) == {"25.7"}, found
        doc = yaml.safe_load(text)
        job_runs = "\n".join(str(s.get("run", "")) for s in doc["jobs"][job]["steps"])
        assert re.findall(r"check_dist_size\.py --budget-mib ([0-9.]+)", job_runs) == ["25.7"]
        for value in found:
            # MiB identity within 1e-5; budget never sits below the sum of floored
            # byte terms (three int() truncations drop strictly < 3 B in total).
            assert abs(float(value) + 0.35 + 0.05 - budget / mib) < 1e-5
            assert int(round(float(value) * mib + overhead + 0.05 * mib)) == budget
            assert 0 <= budget - (int(float(value) * mib) + overhead + int(0.05 * mib)) < 3


def test_the_bundle_order_checker_catches_a_missing_or_late_bundle() -> None:
    doc = yaml.safe_load((WORKFLOWS / "ci.yml").read_text())
    steps = doc["jobs"]["packaging-smoke-build"]["steps"]
    bundle = next(n for n, step in enumerate(steps) if "pnpm build" in str(step.get("run", "")))
    without = steps[:bundle] + steps[bundle + 1 :]
    assert "no mobile web bundle build" in _bundle_order_problems(without)
    late = without + [steps[bundle]]
    assert "bundle built after python -m build" in _bundle_order_problems(late)


@pytest.mark.parametrize(
    ("workflow", "job", "flag"),
    [
        # The release path FAILS under 21 days of PyPI cap runway (where bytes are
        # spent); PR CI only warns, so a low runway never blocks an unrelated PR.
        ("release-gate.yml", "release-artifact-build", "--runway "),
        ("publish.yml", "release-build", "--runway\n"),
        ("ci.yml", "packaging-smoke-build", "--runway-warn-only "),
    ],
)
def test_the_cap_runway_is_checked_on_the_release_path_and_warned_on_prs(
    workflow: str, job: str, flag: str
) -> None:
    steps = yaml.safe_load((WORKFLOWS / workflow).read_text())["jobs"][job]["steps"]
    lines = [
        line.strip() + "\n"
        for step in steps
        for line in str(step.get("run", "")).splitlines()
        if "scripts/check_dist_size.py" in line
    ]
    assert lines and any(flag in line for line in lines), lines
    if flag != "--runway-warn-only ":
        assert not any("--runway-warn-only" in line for line in lines)
