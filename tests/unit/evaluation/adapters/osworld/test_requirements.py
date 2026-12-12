"""Requirement derivation: the executable spec of DESIGN.md's §3.2 table.

Each test asserts the EXACT requirement set a task produces, because the whole
point is that requirements are derived from the task, never hardcoded. The
table is: always-on AWS creds + account infra + client password + file base
URL; then conditional on the task's own fields.
"""

from __future__ import annotations

import pytest
from lop_osworld_v2_adapter import requirements, taskfile

from tests.unit.evaluation.adapters.osworld import fixtures

_ALWAYS = {
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_REGION",
    "AWS_SUBNET_ID",
    "AWS_SECURITY_GROUP_ID",
    "AWS_SCHEDULER_ROLE_ARN",
    "OSWORLD_CLIENT_PASSWORD",
    "OSWORLD_FILE_BASE_URL",
    "HF_TOKEN",  # optional at episode time: the corpus is pre-materialised
    "AWS_INSTANCE_TYPE",  # optional: escape hatch from the burstable default
    "AWS_ROOT_VOLUME_SIZE",  # optional: escape hatch from recorder disk exhaustion
    "OSWORLD_RUN_ID",
    "OSWORLD_INSTANCE_HOURS",
    "OSWORLD_FLEET_LEDGER",
    "OSWORLD_GP3_TRIAL_MIBPS",
    "OSWORLD_ENABLE_PROXY",  # optional: explicit upstream system proxy policy
    "OSWORLD_INPUTS_ROOT",  # optional: the durable root the assets live in
    "OSWORLD_TTL_SECONDS",  # optional: lease-length override
    "OSWORLD_ACTION_SETTLE_POLICY",  # optional: explicit throughput/paper pacing policy
    "EVALUATOR_TOOL_PATH",  # optional: declared host dirs for evaluator tools
}

_JUDGE = {
    "OSWORLD_EVAL_MODEL_API_KEY",
    "OSWORLD_EVAL_MODEL_PROVIDER",
    "OSWORLD_EVAL_MODEL_NAME",
}


def _names(source: str) -> set[str]:
    descriptor = taskfile.load_static(source.encode(), module_name="tasks/t.py")
    return {req.name for req in requirements.derive_requirements(descriptor)}


def _by_name(source: str) -> dict[str, tuple[str, bool]]:
    descriptor = taskfile.load_static(source.encode(), module_name="tasks/t.py")
    return {
        req.name: (req.kind, req.required) for req in requirements.derive_requirements(descriptor)
    }


def test_plain_task_has_only_the_always_on_set() -> None:
    assert _names(fixtures.PLAIN) == _ALWAYS


def test_proxy_task_requires_the_pool_config_upstream_actually_reads() -> None:
    """A proxy task must demand PROXY_CONFIG_FILE, and demand it as REQUIRED.

    This is the only proxy input upstream consumes: it loads the pool from that
    path at import of ``desktop_env.controllers.setup``. An absent pool is not a
    degraded run, it is a guaranteed crash at ``reset_start`` with the VM
    already paid for, so 'required' is the honest strength.
    """
    fields = _by_name(fixtures.PROXY)
    assert fields["PROXY_CONFIG_FILE"] == ("infra", True)


def test_proxy_task_no_longer_demands_the_credentials_nothing_consumes() -> None:
    """OSWORLD_PROXY_CREDENTIALS is gone; OSWORLD_PROXY_ENDPOINT is optional.

    Both were declared when no working proxy path existed. Nothing reads
    CREDENTIALS at any call site, and ENDPOINT only reaches an env allowlist
    upstream never consults -- upstream takes its endpoints from the pool file.
    Demanding a secret the apparatus cannot use trains an operator to fabricate
    one, and a fabricated credential that appears to work is worse than a
    missing one. ENDPOINT stays declared-but-optional so an existing invocation
    that still passes it is accepted unchanged.
    """
    fields = _by_name(fixtures.PROXY)
    assert "OSWORLD_PROXY_CREDENTIALS" not in fields
    assert fields["OSWORLD_PROXY_ENDPOINT"] == ("infra", False)


def test_gitlab_task_adds_gitlab_requirements() -> None:
    names = _names(fixtures.GITLAB)
    assert {"GITLAB_PRIVATE_TOKEN", "GITLAB_URL"} <= names


def test_website_task_adds_website_host_suffix() -> None:
    assert "WEBSITE_HOST_SUFFIX" in _names(fixtures.WEBSITE)


def test_googledrive_task_adds_google_credentials() -> None:
    assert "GOOGLE_ACCOUNT_CREDENTIALS" in _names(fixtures.GOOGLEDRIVE)


def test_llm_simulator_adds_api_key() -> None:
    assert "OSWORLD_USER_SIM_API_KEY" in _names(fixtures.LLM_SIMULATOR)


def test_scripted_simulator_needs_no_api_key() -> None:
    assert "OSWORLD_USER_SIM_API_KEY" not in _names(fixtures.SCRIPTED_SIMULATOR)


def test_clock_task_adds_optional_task_date() -> None:
    by_name = _by_name(fixtures.CLOCK)
    assert "OSWORLD_TASK_DATE" in by_name
    assert by_name["OSWORLD_TASK_DATE"] == ("infra", False)  # optional


def test_aws_credentials_are_secrets_not_infra() -> None:
    by_name = _by_name(fixtures.PLAIN)
    assert by_name["AWS_ACCESS_KEY_ID"] == ("secret", True)
    assert by_name["AWS_SECRET_ACCESS_KEY"] == ("secret", True)
    # AWS_SCHEDULER_ROLE_ARN is REQUIRED: without it OSWorld's TTL degrades to
    # a logged warning, removing the last defence against an orphaned instance.
    assert by_name["AWS_SCHEDULER_ROLE_ARN"] == ("infra", True)


def test_inputs_root_and_ttl_are_optional_infra() -> None:
    by_name = _by_name(fixtures.PLAIN)
    assert by_name["OSWORLD_INPUTS_ROOT"] == ("infra", False)
    assert by_name["OSWORLD_TTL_SECONDS"] == ("infra", False)


def test_instance_type_override_is_optional_infra() -> None:
    # Optional, so preflight never demands it: omitting the knob must leave a
    # default run exactly as it was. Declared at all so the host knows the
    # name is accepted rather than silently dropping an unknown infra value.
    by_name = _by_name(fixtures.PLAIN)
    assert by_name["AWS_INSTANCE_TYPE"] == ("infra", False)


def test_root_volume_size_override_is_optional_infra() -> None:
    # Optional, so preflight never demands it: omitting the knob must leave a
    # default run exactly as it was. Declared at all because the runner's
    # disclosure gate reads this declaration to tell an adapter build that
    # understands the value from one that would silently drop it.
    by_name = _by_name(fixtures.PLAIN)
    assert by_name["AWS_ROOT_VOLUME_SIZE"] == ("infra", False)


def test_judged_task_requires_the_judge_key_and_settings() -> None:
    """A task whose evaluator calls the LLM judge is REFUSED at preflight
    without the key: OSWorld's ``llm_metrics`` returns 0.0 on any exception,
    so running it without a key seals a silent zero."""

    by_name = _by_name(fixtures.JUDGED)
    assert by_name["OSWORLD_EVAL_MODEL_API_KEY"] == ("secret", True)
    assert by_name["OSWORLD_EVAL_MODEL_PROVIDER"] == ("infra", True)
    assert by_name["OSWORLD_EVAL_MODEL_NAME"] == ("infra", True)
    assert _names(fixtures.JUDGED) == _ALWAYS | _JUDGE


def test_judged_via_llm_metrics_import_is_also_detected() -> None:
    assert _JUDGE <= _names(fixtures.JUDGED_VIA_METRICS)


def test_judged_via_metrics_reexport_is_detected() -> None:
    """MAJOR-2: task_007 reaches the judge as ``metrics.compare_text_with_llm``
    with no judge-module substring in its source. Detection is by symbol."""

    assert _JUDGE <= _names(fixtures.JUDGED_VIA_REEXPORT)
    assert _JUDGE <= _names(fixtures.JUDGED_VIA_BARE_NAME)
    assert _JUDGE <= _names(fixtures.JUDGED_VIA_PDF)


def test_a_non_judge_metric_from_the_same_package_is_not_judged() -> None:
    assert not (_JUDGE & _names(fixtures.METRICS_NOT_JUDGED))


def test_judge_detection_over_the_pinned_corpus_matches_the_call_surface() -> None:
    """Every task in the real corpus that references a judge entry point is
    detected, and none that does not. The truth set is a plain text scan for
    the judge's call surface, independent of the AST walk under test."""

    import glob
    import os
    import pwd
    import re
    from pathlib import Path

    real_home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    root = Path(os.environ.get("OSWORLD_INPUTS_ROOT", real_home / "worktrees" / "osworld"))
    tasks = sorted(glob.glob(str(root / "gated" / "tasks" / "task_*.py")))
    if len(tasks) != 108:  # pragma: no cover - inputs root absent on CI
        pytest.skip("pinned OSWorld corpus not present")
    # Truth is derived from UPSTREAM, not from the detector's own symbol
    # list: every public function defined in the two judge modules, plus any
    # metric elsewhere whose body calls one of them (compare_pdf_answers),
    # plus the two module names. A symbol both the detector and this test
    # forgot cannot hide.
    evaluators = root / "prepared" / "desktop_env" / "evaluators"
    judge_defs: set[str] = set()
    for module in ("model_client.py", "metrics/llm_metrics.py"):
        judge_defs |= set(re.findall(r"^def (\w+)\(", (evaluators / module).read_text(), re.M))
    # The judge's CALL SURFACE is its public names plus the one private
    # metric the package re-exports (``_compare_answers_with_llm``,
    # metrics/__init__.py:198). Other private helpers (``_to_int``,
    # ``_pick``) are generic names tasks legitimately define for themselves.
    judge_defs = {
        d for d in judge_defs if not d.startswith("_") or d == "_compare_answers_with_llm"
    } - {"main"}
    # Metrics elsewhere that wrap a judge function (metrics/pdf.py's
    # compare_pdf_answers -> _compare_answers_with_llm).
    wrappers: set[str] = set()
    for path in (evaluators / "metrics").glob("*.py"):
        if path.name == "llm_metrics.py":
            continue
        text = path.read_text()
        for match in re.finditer(r"^def (\w+)\((?:.|\n)*?(?=^def |\Z)", text, re.M):
            if any(re.search(rf"\b{d}\(", match.group(0)) for d in judge_defs):
                wrappers.add(match.group(1))
    assert "compare_pdf_answers" in wrappers
    names = sorted(judge_defs | wrappers | {"llm_metrics", "model_client"})
    truth_re = re.compile(r"\b(" + "|".join(names) + r")\b")
    detected: set[str] = set()
    truth: set[str] = set()
    for path in tasks:
        source = Path(path).read_bytes()
        descriptor = taskfile.load_static(source, module_name=path)
        stem = Path(path).stem
        if requirements.is_judged(descriptor):
            detected.add(stem)
        if truth_re.search(source.decode()):
            truth.add(stem)
    assert detected == truth
    assert len(detected) == 19
    assert "task_007" in detected


def test_plain_task_does_not_require_the_judge() -> None:
    assert not (_JUDGE & _names(fixtures.PLAIN))
    descriptor = taskfile.load_static(fixtures.PLAIN.encode(), module_name="tasks/t.py")
    assert requirements.is_judged(descriptor) is False


def test_hf_token_is_optional_at_episode_time() -> None:
    by_name = _by_name(fixtures.PLAIN)
    assert by_name["HF_TOKEN"] == ("secret", False)


def test_derivation_is_deterministic() -> None:
    descriptor = taskfile.load_static(fixtures.GITLAB.encode(), module_name="tasks/t.py")
    a = requirements.derive_requirements(descriptor)
    b = requirements.derive_requirements(descriptor)
    assert [r.name for r in a] == [r.name for r in b]
