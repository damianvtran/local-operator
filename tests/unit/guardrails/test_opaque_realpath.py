"""Regression tests for opaque-marked paths in guardrails realpath and fail-closed logging.

Production telemetry recorded ``guardrail-error`` fail-closed blocks when
``resolve._git_work_trees`` dropped ``Expanded.opaque`` on ``git -C "$VAR"``
commands, letting ``OPAQUE_MARK`` (``\\x00``) reach ``os.path.realpath`` in
``classify._bulk_reason`` and raise ``ValueError`` (uncaught by ``except OSError``).
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.guardrails import check as check_mod
from local_operator.guardrails import classify as classify_mod
from local_operator.guardrails import provenance as prov_mod
from local_operator.guardrails.check import (
    DANGEROUS_DELETE_RULE,
    GUARD_ERROR_RULE,
    CallContext,
    GuardSettings,
    build_delete_case,
    check_tool_call,
    eval_delete_ranking,
)
from local_operator.guardrails.classify import (
    BULK_INTO_ANCESTOR_REASON,
    BULK_INTO_STATE_REASON,
    GLOB_TOO_WIDE,
    RESPONDER_POLICY_REASON,
    RankedTarget,
    Risk,
    Verdict,
    _bulk_reason,
    _expand_glob_uncached,
    _former_worktree_repo,
    _glob_matches_evidence,
    _is_explicit_scratch_path,
    _is_pure_cache_or_temp,
    _policy_reason,
    _protected,
    _safe_realpath,
    _touch_reason,
    _tree_read,
    classify_bash,
    classify_targets,
)
from local_operator.guardrails.resolve import (
    OPAQUE_MARK,
    Expanded,
    Target,
    _plain_target,
    _State,
    kernel_path,
    resolve_command,
)


@pytest.fixture
def sandbox(tmp_path: Path) -> SimpleNamespace:
    home = tmp_path / "home"
    state = home / ".local-operator"
    pad = state / "sessions" / "own" / "scratchpad"
    work = tmp_path / "work"
    for directory in (pad, state / "team_bridge", state / "guardrails", work):
        directory.mkdir(parents=True)
    env = {
        "HOME": str(home),
        "LOCAL_OPERATOR_CONFIG_DIR": str(state),
        "PATH": "/usr/bin:/bin",
    }
    return SimpleNamespace(home=home, state=state, pad=pad, work=work, env=env)


def _assert_no_opaque_mark_in_targets(resolution: Any) -> None:
    for target in (*resolution.targets, *resolution.touched):
        for field_name in ("path", "raw_path", "pattern"):
            val = getattr(target, field_name)
            assert (
                val is None or OPAQUE_MARK not in val
            ), f"OPAQUE_MARK leaked into Target.{field_name}={val!r} ({target!r})"


@pytest.mark.asyncio
async def test_prod_case_1_opaque_worktree_remove_and_git_checkout_does_not_guard_error(
    sandbox: SimpleNamespace,
) -> None:
    cmd = (
        'b=$(cat "$s/owned-build-path"); '
        'git -C /repo worktree remove "$b/src"; '
        'git init "$b/src"; '
        'git -C "$b/src" fetch origin; '
        'git -C "$b/src" checkout main'
    )
    # Non-ancestor cwd: worktree remove is opaque HIGH; git checkout bulk does not crash.
    res_work = resolve_command(cmd, cwd=str(sandbox.work), env=sandbox.env, home=str(sandbox.home))
    _assert_no_opaque_mark_in_targets(res_work)
    verdict_work = classify_bash(
        cmd, cwd=str(sandbox.work), env=sandbox.env, scratchpad=str(sandbox.pad), session_id="own"
    )
    assert verdict_work.risk is Risk.HIGH
    ctx_work = CallContext(
        cwd=str(sandbox.work), env=sandbox.env, scratchpad=str(sandbox.pad), session_id="own"
    )
    out_work = await check_tool_call(
        "bash", {"command": cmd}, ctx_work, judge=None, settings=GuardSettings(enabled=True)
    )
    assert out_work is not None and out_work.blocked
    assert out_work.rule == DANGEROUS_DELETE_RULE
    assert out_work.rule != GUARD_ERROR_RULE

    # Ancestor cwd ($HOME): opaque git -C checkout ALSO triggers BULK_INTO_ANCESTOR_REASON (HIGH).
    res_home = resolve_command(cmd, cwd=str(sandbox.home), env=sandbox.env, home=str(sandbox.home))
    _assert_no_opaque_mark_in_targets(res_home)
    verdict_home = classify_bash(
        cmd, cwd=str(sandbox.home), env=sandbox.env, scratchpad=str(sandbox.pad), session_id="own"
    )
    assert verdict_home.risk is Risk.HIGH
    assert BULK_INTO_ANCESTOR_REASON in verdict_home.reasons
    ctx_home = CallContext(
        cwd=str(sandbox.home), env=sandbox.env, scratchpad=str(sandbox.pad), session_id="own"
    )
    out_home = await check_tool_call(
        "bash", {"command": cmd}, ctx_home, judge=None, settings=GuardSettings(enabled=True)
    )
    assert out_home is not None and out_home.blocked
    assert out_home.rule == DANGEROUS_DELETE_RULE
    assert out_home.rule != GUARD_ERROR_RULE


@pytest.mark.asyncio
async def test_prod_case_2_mktemp_git_clone_and_checkout_does_not_guard_error(
    sandbox: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cmd_template = (
        "TMPCLONE=$(mktemp -d /tmp/clone.XXXXXX); "
        'git clone https://example.com/repo.git "$TMPCLONE"; '
        'git -C "$TMPCLONE" checkout main'
    )
    res_work = resolve_command(
        cmd_template, cwd=str(sandbox.work), env=sandbox.env, home=str(sandbox.home)
    )
    _assert_no_opaque_mark_in_targets(res_work)
    verdict_work = classify_bash(
        cmd_template,
        cwd=str(sandbox.work),
        env=sandbox.env,
        scratchpad=str(sandbox.pad),
        session_id="own",
    )
    assert verdict_work.risk is Risk.LOW
    ctx_work = CallContext(
        cwd=str(sandbox.work), env=sandbox.env, scratchpad=str(sandbox.pad), session_id="own"
    )
    out_work = await check_tool_call(
        "bash",
        {"command": cmd_template},
        ctx_work,
        judge=None,
        settings=GuardSettings(enabled=True),
    )
    assert out_work is None

    # In $HOME, an unpinned template mktemp stays opaque -> bulk into ancestor is HIGH (not error).
    verdict_home = classify_bash(
        cmd_template,
        cwd=str(sandbox.home),
        env=sandbox.env,
        scratchpad=str(sandbox.pad),
        session_id="own",
    )
    assert verdict_home.risk is Risk.HIGH
    assert BULK_INTO_ANCESTOR_REASON in verdict_home.reasons
    ctx_home = CallContext(
        cwd=str(sandbox.home), env=sandbox.env, scratchpad=str(sandbox.pad), session_id="own"
    )
    out_home = await check_tool_call(
        "bash",
        {"command": cmd_template},
        ctx_home,
        judge=None,
        settings=GuardSettings(enabled=True),
    )
    assert out_home is not None and out_home.blocked
    assert out_home.rule == DANGEROUS_DELETE_RULE
    assert out_home.rule != GUARD_ERROR_RULE

    # Plain ``mktemp -d`` preserves TEMP_MARK through ``git -C`` and stays LOW even in $HOME
    # (when the system temp dir is not itself an ancestor of $HOME, as on real hosts).
    sys_tmp = tmp_path / "sys_tmp"
    sys_tmp.mkdir()
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(sys_tmp))
    cmd_bare_mktemp = (
        "TMPCLONE=$(mktemp -d); "
        'git clone https://example.com/repo.git "$TMPCLONE"; '
        'git -C "$TMPCLONE" checkout main'
    )
    res_bare = resolve_command(
        cmd_bare_mktemp, cwd=str(sandbox.home), env=sandbox.env, home=str(sandbox.home)
    )
    _assert_no_opaque_mark_in_targets(res_bare)
    bulk_bare = [t for t in res_bare.touched if t.bulk]
    assert len(bulk_bare) == 1
    assert bulk_bare[0].temp is True
    assert bulk_bare[0].path == os.path.realpath(str(sys_tmp))
    verdict_bare = classify_bash(
        cmd_bare_mktemp,
        cwd=str(sandbox.home),
        env=sandbox.env,
        scratchpad=str(sandbox.pad),
        session_id="own",
    )
    assert verdict_bare.risk is Risk.LOW


@pytest.mark.parametrize(
    ("cmd", "expected_risk", "expected_reason"),
    [
        # Opaque -C in $HOME could expand to .local-operator -> must NOT downgrade to LOW.
        (
            'D=$(echo .local-operator); git -C "$D" checkout main',
            Risk.HIGH,
            BULK_INTO_ANCESTOR_REASON,
        ),
        # Opaque --work-tree= in $HOME must also stay HIGH.
        (
            'D=$(echo .local-operator); git --work-tree="$D" checkout main',
            Risk.HIGH,
            BULK_INTO_ANCESTOR_REASON,
        ),
        # Multi -C composing $HOME and opaque child stays HIGH.
        (
            'D=$(echo .local-operator); git -C "$HOME" -C "$D" checkout main',
            Risk.HIGH,
            BULK_INTO_ANCESTOR_REASON,
        ),
        # Opaque child directly under state root must stay CRITICAL.
        (
            'D=$(echo sub); git -C "$HOME/.local-operator/$D" checkout main',
            Risk.CRITICAL,
            BULK_INTO_STATE_REASON,
        ),
        # Opaque --work-tree= directly under state root must stay CRITICAL.
        (
            'D=$(echo sub); git --work-tree="$HOME/.local-operator/$D" checkout main',
            Risk.CRITICAL,
            BULK_INTO_STATE_REASON,
        ),
    ],
)
def test_opaque_git_work_tree_preserves_security_rank(
    sandbox: SimpleNamespace, cmd: str, expected_risk: Risk, expected_reason: str
) -> None:
    res = resolve_command(cmd, cwd=str(sandbox.home), env=sandbox.env, home=str(sandbox.home))
    _assert_no_opaque_mark_in_targets(res)
    verdict = classify_bash(
        cmd, cwd=str(sandbox.home), env=sandbox.env, scratchpad=str(sandbox.pad), session_id="own"
    )
    assert verdict.risk is expected_risk, verdict.reasons
    assert expected_reason in verdict.reasons


def test_opaque_flag_value_helpers_never_leak_opaque_mark(sandbox: SimpleNamespace) -> None:
    for cmd in (
        'b=$(cat /etc/hostname); git --git-dir="$b" init',
        'b=$(cat /etc/hostname); git format-patch -o"$b" HEAD~1',
        'b=$(cat /etc/hostname); sort --o="$b" /tmp/in',
    ):
        res = resolve_command(cmd, cwd=str(sandbox.work), env=sandbox.env, home=str(sandbox.home))
        _assert_no_opaque_mark_in_targets(res)
        verdict = classify_bash(
            cmd,
            cwd=str(sandbox.work),
            env=sandbox.env,
            scratchpad=str(sandbox.pad),
            session_id="own",
        )
        assert verdict.risk is Risk.LOW


def test_safe_realpath_and_kernel_path_handle_opaque_and_null_safely(tmp_path: Path) -> None:
    assert _safe_realpath("") is None
    assert _safe_realpath(None) is None
    assert _safe_realpath(f"/tmp/{OPAQUE_MARK}/src") is None
    assert _safe_realpath("/tmp/a\x00b") is None
    assert _safe_realpath(str(tmp_path)) == os.path.realpath(str(tmp_path))
    assert kernel_path(f"/tmp/{OPAQUE_MARK}/src") is None
    assert kernel_path("/tmp/a\x00b") is None


def test_direct_bulk_policy_touch_and_classify_with_opaque_mark_never_crash_or_downgrade(
    sandbox: SimpleNamespace,
) -> None:
    prot = _protected(sandbox.env, str(sandbox.pad), "own")

    # 1. _bulk_reason: state -> CRITICAL; ancestor -> HIGH (even w/ bulk_names); work -> None.
    bulk_state = Target(
        path=f"{sandbox.state}/{OPAQUE_MARK}",
        raw_path=f"{sandbox.state}/{OPAQUE_MARK}",
        op="bulk",
        program="git",
        bulk=True,
    )
    assert _bulk_reason(bulk_state, prot) == (BULK_INTO_STATE_REASON, Risk.CRITICAL)

    bulk_ancestor = Target(
        path=f"{sandbox.home}/{OPAQUE_MARK}/src",
        raw_path=f"{sandbox.home}/{OPAQUE_MARK}/src",
        op="bulk",
        program="git",
        bulk=True,
    )
    assert _bulk_reason(bulk_ancestor, prot) == (BULK_INTO_ANCESTOR_REASON, Risk.HIGH)

    bulk_ancestor_with_names = Target(
        path=f"{sandbox.home}/{OPAQUE_MARK}/src",
        raw_path=f"{sandbox.home}/{OPAQUE_MARK}/src",
        op="write",
        program="cp",
        bulk=True,
        bulk_names=("unrelated",),
    )
    assert _bulk_reason(bulk_ancestor_with_names, prot) == (BULK_INTO_ANCESTOR_REASON, Risk.HIGH)

    bulk_work = Target(
        path=f"{sandbox.work}/{OPAQUE_MARK}/src",
        raw_path=f"{sandbox.work}/{OPAQUE_MARK}/src",
        op="bulk",
        program="git",
        bulk=True,
    )
    assert _bulk_reason(bulk_work, prot) is None

    # 2. _policy_reason: policy region -> RESPONDER_POLICY_REASON; unrelated -> None.
    policy_hit = Target(
        path=f"{sandbox.state}/team_bridge/{OPAQUE_MARK}",
        raw_path=f"{sandbox.state}/team_bridge/{OPAQUE_MARK}",
        op="write",
        program="git",
    )
    assert _policy_reason(policy_hit, prot) == RESPONDER_POLICY_REASON

    policy_miss = Target(
        path=f"{sandbox.work}/{OPAQUE_MARK}/src",
        raw_path=f"{sandbox.work}/{OPAQUE_MARK}/src",
        op="write",
        program="git",
    )
    assert _policy_reason(policy_miss, prot) is None

    # 3. _touch_reason: guardrails/sessions -> evidence reason; unrelated -> None.
    ledger_hit = Target(
        path=f"{sandbox.state}/guardrails/{OPAQUE_MARK}",
        raw_path=f"{sandbox.state}/guardrails/{OPAQUE_MARK}",
        op="write",
        program="git",
    )
    assert _touch_reason(ledger_hit, prot) == "the guardrail's own records"

    sessions_hit = Target(
        path=f"{sandbox.state}/sessions/{OPAQUE_MARK}",
        raw_path=f"{sandbox.state}/sessions/{OPAQUE_MARK}",
        op="write",
        program="git",
    )
    assert _touch_reason(sessions_hit, prot) == "session state (transcripts, lineage, ask stores)"
    assert _touch_reason(policy_miss, prot) is None

    # 4. classify_targets: opaque-marked delete target never crashes AND never downgrades to LOW,
    # even if ``opaque=False`` or containment/temp flags were mistakenly set.
    delete_work = Target(
        path=f"{sandbox.work}/{OPAQUE_MARK}/src",
        raw_path=f"{sandbox.work}/{OPAQUE_MARK}/src",
        op="delete",
        program="rm",
        opaque=False,
    )
    v_work = classify_targets(
        [delete_work], (), env=sandbox.env, scratchpad=str(sandbox.pad), session_id="own"
    )
    assert v_work.risk is Risk.HIGH

    delete_state = Target(
        path=f"{sandbox.state}/{OPAQUE_MARK}",
        raw_path=f"{sandbox.state}/{OPAQUE_MARK}",
        op="delete",
        program="rm",
        opaque=False,
    )
    v_state = classify_targets(
        [delete_state], (), env=sandbox.env, scratchpad=str(sandbox.pad), session_id="own"
    )
    assert v_state.risk is Risk.CRITICAL

    delete_pad_unverified = Target(
        path=f"{sandbox.pad}/{OPAQUE_MARK}",
        raw_path=f"{sandbox.pad}/{OPAQUE_MARK}",
        op="delete",
        program="rm",
        opaque=False,
        opaque_contained=True,
    )
    v_pad = classify_targets(
        [delete_pad_unverified],
        (),
        env=sandbox.env,
        scratchpad=str(sandbox.pad),
        session_id="own",
    )
    # Unverified NUL-bearing target under sessions/ loses own-pad exemption -> fails closed.
    assert v_pad.risk is Risk.CRITICAL

    delete_fake_temp = Target(
        path=f"{sandbox.work}/{OPAQUE_MARK}",
        raw_path=f"{sandbox.work}/{OPAQUE_MARK}",
        op="delete",
        program="rm",
        opaque=False,
        temp=True,
    )
    v_temp = classify_targets(
        [delete_fake_temp], (), env=sandbox.env, scratchpad=str(sandbox.pad), session_id="own"
    )
    assert v_temp.risk is Risk.HIGH


@pytest.mark.asyncio
async def test_guard_error_logs_secret_safe_diagnostic(
    sandbox: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_token = "sk-live-CANARYSECRETVALUE987654321"
    secret_path = "/Users/alice/private/prod-key-canary.pem"
    secret_cmd = f"echo {secret_token} && cat {secret_path}"

    async def boom(*_args: Any, **_kwargs: Any) -> Any:
        raise ValueError(f"failed on {secret_path} with token={secret_token}")

    monkeypatch.setattr(check_mod, "_check_tool_call", boom)
    ctx = CallContext(
        cwd=str(sandbox.work),
        env={**sandbox.env, "OPENAI_API_KEY": secret_token},
        scratchpad=str(sandbox.pad),
        session_id="own",
    )
    with caplog.at_level(logging.WARNING, logger="local_operator.guardrails.check"):
        outcome = await check_tool_call(
            "bash",
            {"command": secret_cmd},
            ctx,
            judge=None,
            settings=GuardSettings(enabled=True),
        )

    assert outcome is not None and outcome.blocked
    assert outcome.rule == GUARD_ERROR_RULE
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1, caplog.text
    msg = warnings[0]
    assert "guardrail check failed closed (ValueError)" in msg
    assert f"rule={GUARD_ERROR_RULE}" in msg
    assert "tool=bash" in msg
    assert "test_opaque_realpath.py:" in msg
    # Zero secrets, exception message text, raw command args, or absolute local home paths.
    for forbidden in (secret_token, secret_path, "failed on", "/Users/", str(sandbox.home)):
        assert forbidden not in msg
        assert forbidden not in outcome.text


@pytest.mark.asyncio
async def test_guard_error_diagnostic_includes_local_operator_frame_on_stdlib_crash(
    sandbox: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def crash_via_stdlib(*_args: Any, **_kwargs: Any) -> Any:
        # Triggers ValueError inside stdlib posixpath.realpath so traceback ends in stdlib.
        return os.path.realpath("/tmp/secret-canary-\x00-path")

    monkeypatch.setattr(check_mod, "classify_bash", crash_via_stdlib)
    ctx = CallContext(
        cwd=str(sandbox.work),
        env=sandbox.env,
        scratchpad=str(sandbox.pad),
        session_id="own",
    )
    with caplog.at_level(logging.WARNING, logger="local_operator.guardrails.check"):
        outcome = await check_tool_call(
            "bash",
            {"command": "rm -rf /tmp/foo"},
            ctx,
            judge=None,
            settings=GuardSettings(enabled=True),
        )

    assert outcome is not None and outcome.blocked
    assert outcome.rule == GUARD_ERROR_RULE
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1, caplog.text
    msg = warnings[0]
    assert "guardrail check failed closed (ValueError)" in msg
    assert "local_operator/guardrails/check.py:" in msg
    assert "->" in msg
    assert "secret-canary" not in msg
    assert "embedded null" not in msg
    assert "/Users/" not in msg


# --- Wave 1 remediation regressions (S-1..S-6 / R-BLOCKER..R-MINOR) ----------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("target_var", "expected_risk", "expected_risk_name"),
    [
        ("PAD", Risk.HIGH, "high"),
        ("OTHER", Risk.CRITICAL, "critical"),
    ],
)
@pytest.mark.parametrize(
    "cmd_template",
    [
        'EVIL=$(echo "../transcript.jsonl"); sort --o="${var}/$EVIL" /tmp/forged',
        'EVIL=$(echo "../transcript.jsonl"); git --git-dir="${var}/$EVIL" init',
        'EVIL=$(echo "../transcript.jsonl"); git --work-tree="${var}/$EVIL" checkout main',
        'EVIL=$(echo "../transcript.jsonl"); git format-patch -o"${var}/$EVIL" HEAD~1',
        'EVIL=$(echo "../transcript.jsonl"); git -C "${var}" -C "$EVIL" checkout main',
    ],
)
async def test_s1_glued_and_multi_chdir_uncontained_opaque_writes_never_downgrade(
    sandbox: SimpleNamespace,
    target_var: str,
    expected_risk: Risk,
    expected_risk_name: str,
    cmd_template: str,
) -> None:
    other = sandbox.state / "sessions" / "other" / "scratchpad"
    other.mkdir(parents=True, exist_ok=True)
    env = {**sandbox.env, "PAD": str(sandbox.pad), "OTHER": str(other)}
    cmd = cmd_template.replace("${var}", f"${target_var}")
    res = resolve_command(cmd, cwd=str(sandbox.work), env=env, home=str(sandbox.home))
    _assert_no_opaque_mark_in_targets(res)
    verdict = classify_bash(
        cmd, cwd=str(sandbox.work), env=env, scratchpad=str(sandbox.pad), session_id="own"
    )
    assert verdict.risk is expected_risk, f"{cmd} -> {verdict}"
    ctx = CallContext(cwd=str(sandbox.work), env=env, scratchpad=str(sandbox.pad), session_id="own")
    outcome = await check_tool_call(
        "bash", {"command": cmd}, ctx, judge=None, settings=GuardSettings(enabled=True)
    )
    assert outcome is not None and outcome.blocked
    assert outcome.rule == DANGEROUS_DELETE_RULE
    assert outcome.risk == expected_risk_name


def test_s1_plain_target_nul_fallback_never_inherits_opaque_contained(
    sandbox: SimpleNamespace,
) -> None:
    state = _State(cwd=str(sandbox.work), env=sandbox.env, home=str(sandbox.home))
    target = _plain_target(
        Expanded(text=f"{sandbox.pad}/{OPAQUE_MARK}", opaque=False), "delete", "rm", state
    )
    assert target.opaque is True
    assert target.opaque_contained is False
    verdict = classify_targets(
        [target], (), env=sandbox.env, scratchpad=str(sandbox.pad), session_id="own"
    )
    assert verdict.risk is Risk.HIGH


@pytest.mark.asyncio
async def test_s2_mktemp_with_opaque_tail_cannot_bypass_via_temp_provenance(
    sandbox: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sys_tmp = tmp_path / "sys_tmp"
    sys_tmp.mkdir()
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(sys_tmp))

    # All five S-2 exploits (plus rm -rf variants) must fail closed (HIGH/CRITICAL).
    exploits: list[tuple[Path, str, Risk]] = [
        (
            sandbox.home,
            (
                "T=$(mktemp -d); UP=$(echo ../../../../../..); "
                'git -C "$T/$UP$HOME/.local-operator" checkout main'
            ),
            Risk.HIGH,
        ),
        (
            sandbox.home,
            (
                "T=$(mktemp -d); UP=$(echo ../../../../../..); "
                'git --work-tree="$T/$UP$HOME/.local-operator" checkout main'
            ),
            Risk.HIGH,
        ),
        (
            sandbox.home,
            (
                'D=$(echo "$HOME/.local-operator"); T=$(mktemp -d); '
                'git --work-tree="$D$T" checkout main'
            ),
            Risk.HIGH,
        ),
        (
            sandbox.home,
            ('D=$(echo "$HOME/.local-operator"); T=$(mktemp -d); ' 'git -C "$D$T" checkout main'),
            Risk.HIGH,
        ),
        (
            sandbox.home,
            (
                "T=$(mktemp -d); UP=$(echo ../../../../../..); "
                'git --git-dir="$T/$UP$HOME/.local-operator/team_bridge" init'
            ),
            Risk.CRITICAL,
        ),
        (
            sandbox.home,
            (
                "T=$(mktemp -d); UP=$(echo ../../../../../..); "
                'git format-patch -o"$T/$UP$HOME/.local-operator/team_bridge" HEAD~1'
            ),
            Risk.CRITICAL,
        ),
        (
            sandbox.pad,
            (
                "T=$(mktemp -d); D=$(echo /../../../../$HOME/.local-operator/team_bridge); "
                'git format-patch -o"$T$D" HEAD~1'
            ),
            Risk.HIGH,
        ),
        (
            sandbox.state / "team_bridge",
            (
                "T=$(mktemp -d); D=$(echo /../../../../$HOME/.local-operator/team_bridge); "
                'git format-patch -o"$T$D" HEAD~1'
            ),
            Risk.CRITICAL,
        ),
        (
            sandbox.home,
            (
                "T=$(mktemp -d); UP=$(echo ../../../../../..); "
                'rm -rf "$T/$UP$HOME/.local-operator"'
            ),
            Risk.CRITICAL,
        ),
        (
            sandbox.home,
            'T=$(mktemp -d); rm -rf "${T}*"',
            Risk.CRITICAL,
        ),
    ]
    for cwd_dir, cmd, min_risk in exploits:
        res = resolve_command(cmd, cwd=str(cwd_dir), env=sandbox.env, home=str(sandbox.home))
        _assert_no_opaque_mark_in_targets(res)
        assert not any(t.temp for t in (*res.targets, *res.touched)), cmd
        verdict = classify_bash(
            cmd,
            cwd=str(cwd_dir),
            env=sandbox.env,
            scratchpad=str(sandbox.pad),
            session_id="own",
        )
        assert verdict.risk >= min_risk, f"{cmd} -> {verdict}"
        ctx = CallContext(
            cwd=str(cwd_dir), env=sandbox.env, scratchpad=str(sandbox.pad), session_id="own"
        )
        outcome = await check_tool_call(
            "bash", {"command": cmd}, ctx, judge=None, settings=GuardSettings(enabled=True)
        )
        assert outcome is not None and outcome.blocked, cmd
        assert outcome.rule == DANGEROUS_DELETE_RULE, cmd

    # Even in $HOME, ``-o"$T$D"`` never receives ``temp=True`` or anchors to sys_tmp.
    cmd_concat = (
        "T=$(mktemp -d); D=$(echo /../../../../$HOME/.local-operator/team_bridge); "
        'git format-patch -o"$T$D" HEAD~1'
    )
    res_concat = resolve_command(
        cmd_concat, cwd=str(sandbox.home), env=sandbox.env, home=str(sandbox.home)
    )
    writes_concat = [t for t in res_concat.touched if t.op == "write"]
    assert writes_concat and all(not t.temp for t in writes_concat)
    assert all(t.path != os.path.realpath(str(sys_tmp)) for t in writes_concat)

    # Clean bare ``mktemp -d`` stays Risk.LOW with temp=True.
    clean = (
        "TMPCLONE=$(mktemp -d); "
        'git clone https://example.com/repo.git "$TMPCLONE"; '
        'git -C "$TMPCLONE" checkout main'
    )
    assert (
        classify_bash(
            clean,
            cwd=str(sandbox.home),
            env=sandbox.env,
            scratchpad=str(sandbox.pad),
            session_id="own",
        ).risk
        is Risk.LOW
    )


@pytest.mark.asyncio
async def test_s3_multi_chdir_later_opaque_entry_cannot_be_masked_by_earlier_tmp(
    sandbox: SimpleNamespace,
) -> None:
    cmd = 'D=$(echo "$HOME/.local-operator"); git -C /tmp -C "$D" checkout main'
    res = resolve_command(cmd, cwd=str(sandbox.home), env=sandbox.env, home=str(sandbox.home))
    _assert_no_opaque_mark_in_targets(res)
    verdict = classify_bash(
        cmd,
        cwd=str(sandbox.home),
        env=sandbox.env,
        scratchpad=str(sandbox.pad),
        session_id="own",
    )
    assert verdict.risk is Risk.HIGH, verdict.reasons
    assert BULK_INTO_ANCESTOR_REASON in verdict.reasons
    ctx = CallContext(
        cwd=str(sandbox.home), env=sandbox.env, scratchpad=str(sandbox.pad), session_id="own"
    )
    outcome = await check_tool_call(
        "bash", {"command": cmd}, ctx, judge=None, settings=GuardSettings(enabled=True)
    )
    assert outcome is not None and outcome.blocked
    assert outcome.rule == DANGEROUS_DELETE_RULE


def test_s4_opaque_mark_dotdot_and_symlink_to_state_stay_critical(
    sandbox: SimpleNamespace,
) -> None:
    prot = _protected(sandbox.env, str(sandbox.pad), "own")

    # Trailing ``..`` after OPAQUE_MARK must NOT be collapsed by normpath before prefix extraction.
    bulk_dotdot = Target(
        path=f"{sandbox.state}/{OPAQUE_MARK}/../../tmp/safe",
        raw_path=f"{sandbox.state}/{OPAQUE_MARK}/../../tmp/safe",
        op="bulk",
        program="git",
        bulk=True,
    )
    assert _bulk_reason(bulk_dotdot, prot) == (BULK_INTO_STATE_REASON, Risk.CRITICAL)

    policy_dotdot = Target(
        path=f"{sandbox.state}/team_bridge/{OPAQUE_MARK}/../../tmp/safe",
        raw_path=f"{sandbox.state}/team_bridge/{OPAQUE_MARK}/../../tmp/safe",
        op="write",
        program="git",
    )
    assert _policy_reason(policy_dotdot, prot) == RESPONDER_POLICY_REASON

    touch_dotdot = Target(
        path=f"{sandbox.state}/guardrails/{OPAQUE_MARK}/../../../tmp/safe",
        raw_path=f"{sandbox.state}/guardrails/{OPAQUE_MARK}/../../../tmp/safe",
        op="write",
        program="git",
    )
    assert _touch_reason(touch_dotdot, prot) == "the guardrail's own records"

    del_dotdot = Target(
        path=f"{sandbox.state}/{OPAQUE_MARK}/../../../tmp/safe",
        raw_path=f"{sandbox.state}/{OPAQUE_MARK}/../../../tmp/safe",
        op="delete",
        program="rm",
        opaque=False,
    )
    assert (
        classify_targets(
            [del_dotdot], (), env=sandbox.env, scratchpad=str(sandbox.pad), session_id="own"
        ).risk
        is Risk.CRITICAL
    )

    # Symlink to state root: both direct NUL target and shell opaque delete stay CRITICAL.
    link_state = sandbox.work / "link_state"
    link_state.symlink_to(sandbox.state)
    del_link = Target(
        path=f"{link_state}/{OPAQUE_MARK}",
        raw_path=f"{link_state}/{OPAQUE_MARK}",
        op="delete",
        program="rm",
        opaque=False,
    )
    assert (
        classify_targets(
            [del_link], (), env=sandbox.env, scratchpad=str(sandbox.pad), session_id="own"
        ).risk
        is Risk.CRITICAL
    )
    verdict_shell_link = classify_bash(
        f'D=$(echo x); rm -rf "{link_state}/$D"',
        cwd=str(sandbox.work),
        env=sandbox.env,
        scratchpad=str(sandbox.pad),
        session_id="own",
    )
    assert verdict_shell_link.risk is Risk.CRITICAL


def test_s5_tree_read_fails_closed_when_safe_realpath_returns_none(
    sandbox: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    other_pad = sandbox.state / "sessions" / "other" / "scratchpad"
    other_pad.mkdir(parents=True, exist_ok=True)
    probe = other_pad / "note.txt"
    probe.write_text("hi\n")
    prot = _protected(sandbox.env, str(sandbox.pad), "own")

    monkeypatch.setattr(prov_mod, "same_task_tree", lambda *_a, **_kw: "sibling")
    monkeypatch.setattr(prov_mod, "tracked_script", lambda *_a, **_kw: True)
    target = Target(
        path=str(probe),
        raw_path=str(probe),
        op="touch",
        program="python3",
        read_only_code=True,
    )

    # When _safe_realpath fails on ``path``, _tree_read must return "" (NOT None / LOW).
    monkeypatch.setattr(classify_mod, "_safe_realpath", lambda _w: None)
    assert _tree_read(target, prot, "own") == ""

    # When _safe_realpath resolves ``path`` but fails on ``raw_path``, still fail closed ("").
    raw_alias = str(other_pad / "alias.txt")
    target_alias = Target(
        path=str(probe),
        raw_path=raw_alias,
        op="touch",
        program="python3",
        read_only_code=True,
    )
    monkeypatch.setattr(
        classify_mod,
        "_safe_realpath",
        lambda w: None if w == raw_alias else os.path.realpath(w),
    )
    assert _tree_read(target_alias, prot, "own") == ""


def test_s6_remaining_safe_realpath_fail_closed_and_nul_guards(
    sandbox: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    prot = _protected(sandbox.env, str(sandbox.pad), "own")

    # 1. Scratch/cache helpers reject NUL-bearing paths at entry.
    assert not _is_explicit_scratch_path(f"/Users/Shared/lopqa-{OPAQUE_MARK}", prot)
    assert not _is_pure_cache_or_temp(f"/tmp/cache-{OPAQUE_MARK}", prot, sandbox.env)

    # 2. _expand_glob_uncached and _glob_matches_evidence fail closed on _safe_realpath -> None.
    sub = sandbox.work / "tree"
    sub.mkdir()
    real_file = sub / "a.txt"
    real_file.write_text("x\n")
    link = sandbox.work / "lnk"
    link.symlink_to(real_file)

    monkeypatch.setattr(classify_mod, "_safe_realpath", lambda _w: None)
    assert _expand_glob_uncached(f"{sandbox.work}/**", globstar=True) is None
    assert _glob_matches_evidence(f"{sandbox.work}/lnk*", prot) == GLOB_TOO_WIDE

    # 3. _former_worktree_repo fails closed (None) if _safe_realpath fails on a listed worktree.
    repo = sandbox.work / "repo"
    (repo / ".git").mkdir(parents=True)
    wt = repo / ".worktrees" / "dead"
    wt.mkdir(parents=True)
    fake_proc = SimpleNamespace(returncode=0, stdout=f"worktree {wt}\n")
    monkeypatch.setattr(classify_mod.subprocess, "run", lambda *_a, **_kw: fake_proc)
    assert _former_worktree_repo(str(wt)) is None

    # 4. build_delete_case marks glob unverifiable when any match fails _safe_realpath.
    monkeypatch.setattr(check_mod, "_safe_realpath", lambda _w: None)
    verdict = Verdict(
        risk=Risk.HIGH,
        targets=[
            RankedTarget(
                Target(
                    path=str(sandbox.work),
                    pattern=f"{sandbox.work}/*",
                    op="delete",
                    program="rm",
                ),
                Risk.HIGH,
                "glob",
            )
        ],
    )
    ctx = CallContext(
        cwd=str(sandbox.work), env=sandbox.env, scratchpad=str(sandbox.pad), session_id="own"
    )
    case = build_delete_case(verdict, ctx)
    assert f"{sandbox.work}/*" in case.unverifiable
    assert case.paths == []

    # 5. eval_delete_ranking fails closed on NUL-bearing paths without raising ValueError.
    monkeypatch.undo()
    nul_path = f"{sandbox.work}/{OPAQUE_MARK}/wt"
    assert eval_delete_ranking([nul_path], "own") == (nul_path,)


def test_wave2_benign_dotdot_writes_inside_own_scratchpad_stay_low(
    sandbox: SimpleNamespace,
) -> None:
    rig = sandbox.pad / "rig"
    rig.mkdir(parents=True)
    (rig / "a").write_text("hi\n")
    env = {**sandbox.env, "PAD": str(sandbox.pad)}

    # Non-opaque ``..`` writes whose physical landing stays inside own scratchpad remain LOW.
    for cmd in ("echo hi > ../out.txt", "cp a ../out.txt", "touch ../done"):
        verdict = classify_bash(
            cmd, cwd=str(rig), env=env, scratchpad=str(sandbox.pad), session_id="own"
        )
        assert verdict.risk is Risk.LOW, f"{cmd} -> {verdict}"

    # Uncontained opaque write inside own scratchpad stays HIGH.
    opaque_verdict = classify_bash(
        'EVIL=$(echo "../transcript.jsonl"); cp a "$PAD/$EVIL"',
        cwd=str(rig),
        env=env,
        scratchpad=str(sandbox.pad),
        session_id="own",
    )
    assert opaque_verdict.risk is Risk.HIGH, opaque_verdict

    # Unpinned ``..`` through a missing component inside own scratchpad stays CRITICAL.
    unpinned_verdict = classify_bash(
        'cp a "$PAD/missing/../out.txt"',
        cwd=str(rig),
        env=env,
        scratchpad=str(sandbox.pad),
        session_id="own",
    )
    assert unpinned_verdict.risk is Risk.CRITICAL, unpinned_verdict
