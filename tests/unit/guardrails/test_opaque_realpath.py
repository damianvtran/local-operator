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
from local_operator.guardrails.check import (
    DANGEROUS_DELETE_RULE,
    GUARD_ERROR_RULE,
    CallContext,
    GuardSettings,
    check_tool_call,
)
from local_operator.guardrails.classify import (
    BULK_INTO_ANCESTOR_REASON,
    BULK_INTO_STATE_REASON,
    RESPONDER_POLICY_REASON,
    Risk,
    _bulk_reason,
    _policy_reason,
    _protected,
    _safe_realpath,
    _touch_reason,
    classify_bash,
    classify_targets,
)
from local_operator.guardrails.resolve import (
    OPAQUE_MARK,
    Target,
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
