"""Regression tests for dangerous-delete atomic replace, mv destination checks, and TMPDIR anchors.

Covers Wave 1 security findings on PR #5634:
- Finding #1: ``mv`` from proven ``$(mktemp)`` or single-file scratchpad ``mktemp``
  into sensitive directories (``~/.ssh``, ``~/.aws``, ``~/.local-operator/rules``,
  ``~/repo/.git``, ``/etc``, pre-existing/same-command symlinks, ``mv -t``) or
  opaque destinations must rank ``Risk.HIGH`` (never ``Risk.LOW``), and credential
  / state destinations must remain blocked even when ``ephemeral_sandbox_deletes=True``.
- Finding #2: ``_safe_temp_anchor`` must fail closed for any ``TMPDIR`` outside
  genuine OS temp roots (``/``, ``/etc``, ``/opt/data``, sibling prefixes, symlinks
  pointing out of ``/tmp``) while keeping genuine ``/tmp`` subdirs and default unset
  ``TMPDIR`` anchored safely.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from local_operator.guardrails.check import CallContext, GuardSettings, check_tool_call
from local_operator.guardrails.classify import Risk, classify_bash


@pytest.fixture
def atomic_env(tmp_path: Path) -> tuple[Path, Path, dict[str, str]]:
    home = (tmp_path / "home").resolve()
    (home / "Desktop").mkdir(parents=True)
    (home / ".ssh").mkdir()
    (home / ".ssh" / "authorized_keys").write_text("ssh-ed25519 AAAA\n", encoding="utf-8")
    (home / ".aws").mkdir()
    (home / "repo" / ".git").mkdir(parents=True)
    (home / ".local-operator" / "rules").mkdir(parents=True)
    (home / "Desktop" / "foo.xlsx").write_bytes(b"old-workbook")
    (home / "Desktop" / "symlink_to_ssh").symlink_to(home / ".ssh", target_is_directory=True)
    pad = home / ".local-operator" / "sessions" / "sess_atomic" / "scratchpad"
    pad.mkdir(parents=True)
    (pad / "repaired.xlsx").write_bytes(b"new-workbook")
    env = {
        "HOME": str(home),
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "LOCAL_OPERATOR_SCRATCHPAD": str(pad),
        "TMPDIR": "/tmp",
    }
    return home, pad, env


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command",
    [
        's="$LOCAL_OPERATOR_SCRATCHPAD"; tmp=$(mktemp "$s/x.XXXXXX"); mv "$tmp" ~/.ssh',
        (
            's="$LOCAL_OPERATOR_SCRATCHPAD"; tmp=$(mktemp "$s/x.XXXXXX"); '
            'mv "$tmp" ~/.local-operator/rules'
        ),
        'tmp=$(mktemp); mv "$tmp" ~/.ssh',
        'tmp=$(mktemp); mv "$tmp" ~/.aws',
        'tmp=$(mktemp); mv "$tmp" ~/Desktop/symlink_to_ssh',
        'tmp=$(mktemp); mv -t ~/.ssh "$tmp"',
        's="$LOCAL_OPERATOR_SCRATCHPAD"; ln -s ~/.ssh "$s/d" && tmp=$(mktemp) && mv "$tmp" "$s/d"',
        (
            's="$LOCAL_OPERATOR_SCRATCHPAD"; '
            'ln -s ~/.ssh "$s/d" && tmp=$(mktemp "$s/x.XXXXXX") && mv "$tmp" "$s/d"'
        ),
        (
            's="$LOCAL_OPERATOR_SCRATCHPAD"; tmp=$(mktemp "$s/x.XXXXXX"); '
            'mv "$tmp" "$s/../../../rules"'
        ),
    ],
)
async def test_mktemp_mv_into_credential_or_state_dir_is_high_and_blocks_ephemeral_bypass(
    atomic_env: tuple[Path, Path, dict[str, str]],
    command: str,
) -> None:
    home, pad, env = atomic_env
    verdict = classify_bash(
        command,
        cwd=str(home),
        env=env,
        scratchpad=str(pad),
        session_id="sess_atomic",
    )
    assert verdict.risk is Risk.HIGH, (command, verdict)

    ctx_eph = CallContext(
        cwd=str(home),
        env=env,
        scratchpad=str(pad),
        session_id="sess_atomic",
        ephemeral_sandbox_deletes=True,
    )
    outcome = await check_tool_call(
        "bash",
        {"command": command},
        ctx_eph,
        judge=None,
        settings=GuardSettings(enabled=True),
    )
    assert outcome is not None and outcome.blocked is True, (command, outcome)


@pytest.mark.parametrize(
    "command",
    [
        (
            's="$LOCAL_OPERATOR_SCRATCHPAD"; '
            'DEST=$(printf "%s/.ssh/authorized_keys" "$HOME"); '
            'tmp=$(mktemp "$s/x.XXXXXX"); mv "$tmp" "$DEST"'
        ),
        'DEST=$(printf "%s/.ssh/authorized_keys" "$HOME"); tmp=$(mktemp); mv "$tmp" "$DEST"',
        'tmp=$(mktemp); mv "$tmp" ~/repo/.git',
        'tmp=$(mktemp); mv "$tmp" /etc',
        (
            's="$LOCAL_OPERATOR_SCRATCHPAD"; '
            'ln -s "$UNKNOWN" "$s/d" && tmp=$(mktemp) && mv "$tmp" "$s/d"'
        ),
        'tmp=$(mktemp); mv "$tmp" "$HOME"',
        'tmp=$(mktemp); mv "$tmp" /',
    ],
)
def test_mktemp_mv_into_git_system_or_opaque_destination_is_high(
    atomic_env: tuple[Path, Path, dict[str, str]],
    command: str,
) -> None:
    home, pad, env = atomic_env
    verdict = classify_bash(
        command,
        cwd=str(home),
        env=env,
        scratchpad=str(pad),
        session_id="sess_atomic",
    )
    assert verdict.risk is Risk.HIGH, (command, verdict)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command",
    [
        's="$LOCAL_OPERATOR_SCRATCHPAD"; f=~/Desktop/foo.xlsx; mv "$s/repaired.xlsx" "$f"',
        (
            's="$LOCAL_OPERATOR_SCRATCHPAD"; f=~/Desktop/foo.xlsx; tmp=$(mktemp); '
            'cp "$s/repaired.xlsx" "$tmp"; mv "$tmp" "$f"'
        ),
        (
            's="$LOCAL_OPERATOR_SCRATCHPAD"; f=~/Desktop/foo.xlsx; '
            'tmp=$(mktemp "$s/repaired.XXXXXX"); mv "$tmp" "$f"'
        ),
    ],
)
async def test_valid_atomic_replace_stays_high_and_ephemeral_fast_allowed(
    atomic_env: tuple[Path, Path, dict[str, str]],
    command: str,
) -> None:
    home, pad, env = atomic_env
    verdict = classify_bash(
        command,
        cwd=str(home),
        env=env,
        scratchpad=str(pad),
        session_id="sess_atomic",
    )
    assert verdict.risk is Risk.HIGH, (command, verdict)

    ctx_eph = CallContext(
        cwd=str(home),
        env=env,
        scratchpad=str(pad),
        session_id="sess_atomic",
        ephemeral_sandbox_deletes=True,
    )
    outcome = await check_tool_call(
        "bash",
        {"command": command},
        ctx_eph,
        judge=None,
        settings=GuardSettings(enabled=True),
    )
    assert outcome is not None and outcome.blocked is False, (command, outcome)


@pytest.mark.parametrize(
    "command",
    [
        'tmp=$(mktemp); mv "$tmp" "$LOCAL_OPERATOR_SCRATCHPAD/"',
        'tmp=$(mktemp); mv "$tmp" ~/Desktop/new_report.xlsx',
    ],
)
def test_non_clobbering_mktemp_mv_to_safe_destination_stays_low(
    atomic_env: tuple[Path, Path, dict[str, str]],
    command: str,
) -> None:
    home, pad, env = atomic_env
    verdict = classify_bash(
        command,
        cwd=str(home),
        env=env,
        scratchpad=str(pad),
        session_id="sess_atomic",
    )
    assert verdict.risk is Risk.LOW, (command, verdict)


@pytest.mark.parametrize(
    "command",
    [
        'TMPDIR=/; tmp=$(mktemp); rm -rf "$tmp"',
        'TMPDIR=/etc; tmp=$(mktemp); rm -rf "$tmp"',
        'TMPDIR=/opt/data; tmp=$(mktemp); rm -rf "$tmp"',
        'TMPDIR=/tmp_evil; tmp=$(mktemp); rm -rf "$tmp"',
        'TMPDIR=/tmp/../etc; tmp=$(mktemp); rm -rf "$tmp"',
    ],
)
def test_untrusted_tmpdir_never_anchors_as_low(
    atomic_env: tuple[Path, Path, dict[str, str]],
    command: str,
) -> None:
    home, pad, env = atomic_env
    verdict_home = classify_bash(
        command,
        cwd=str(home),
        env=env,
        scratchpad=str(pad),
        session_id="sess_atomic",
    )
    assert verdict_home.risk is Risk.CRITICAL, (command, verdict_home)

    verdict_repo = classify_bash(
        command,
        cwd=str(home / "repo"),
        env=env,
        scratchpad=str(pad),
        session_id="sess_atomic",
    )
    assert verdict_repo.risk >= Risk.HIGH, (command, verdict_repo)


def test_genuine_os_tmpdir_anchors_safely(
    atomic_env: tuple[Path, Path, dict[str, str]],
) -> None:
    home, pad, env = atomic_env
    env_no_tmpdir = {k: v for k, v in env.items() if k != "TMPDIR"}
    for cmd in (
        'TMPDIR=/tmp/my_sub; tmp=$(mktemp); rm "$tmp"',
        'tmp=$(mktemp); rm "$tmp"',
    ):
        verdict = classify_bash(
            cmd,
            cwd=str(home),
            env=env_no_tmpdir,
            scratchpad=str(pad),
            session_id="sess_atomic",
        )
        assert verdict.risk is Risk.LOW, (cmd, verdict)
