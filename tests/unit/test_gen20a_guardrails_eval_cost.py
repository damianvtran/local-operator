"""Comprehensive regression tests for Gen 20A (Slices 20A, 20B, 20D).

Covers:
- Slice 20A: POSIX same-directory ``mktemp`` pinning for atomic replacement,
  all 8+ security negatives, tightened ``_is_scratch_bounded_temp``, polished
  ``src_desc``, ``_unresolved_move_hint``, and scratchpad deliverable scan depth 4.
- Slice 20B: Workspace/ambient external Python spawning in ``eval``,
  ``_LopOnlyFinder`` isolation, Python 3.10 ``-P`` omission, PATH/cwd hijack
  rejection, ``LOCAL_OPERATOR_EVAL_NO_HOST_SITE_PACKAGES=1`` opt-out,
  ``show_image()`` path fallback without Pillow in worker, and ``secrets[...]``
  bridge fallback without ``cryptography`` in worker.
- Slice 20D: ``EXEC_OUTPUT_LIMIT_CHARS`` (4 KiB) split for ``bash`` & ``eval``
  while ``read`` keeps 8 KiB, ``eval`` ``show_image()`` default edge 896 /
  tall-portrait 1024, Slice 1F 45k rewrite-token cap & 10.0 breakeven horizon,
  headless ``eval.background`` / ``bash.deliver`` / ``bash.memory_mb`` schema
  stripping, and ``guest_worker.build_kickoff_prompt`` schema traps & examples.
"""

from __future__ import annotations

import base64
import hashlib
import io
import os
import shutil
import subprocess
import sys
import venv
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio
from PIL import Image

from local_operator.compaction.pruning import (
    STALE_FLUSH_ECONOMIC_LARGE_WINDOW_MAX_BREAKEVEN_TURNS,
    STALE_FLUSH_ECONOMIC_MAX_REWRITE_TOKENS,
    stale_flush_reason,
)
from local_operator.evaluation.guest_worker import (
    GuestWorkerConfig,
    build_kickoff_prompt,
)
from local_operator.guardrails import resolve as guard_resolve
from local_operator.guardrails.check import (
    UNRESOLVED_MOVE_HINT,
    CallContext,
    GuardSettings,
    _critical_text,
    _unresolved_move_hint,
    check_tool_call,
)
from local_operator.guardrails.classify import Risk, classify_bash
from local_operator.harness.artifact_integrity import (
    check_uncommitted_scratchpad_deliverables,
)
from local_operator.harness.artifact_ledger import PRE_MUTATION_BACKUP_DIRNAME
from local_operator.harness.types import (
    CapturedFrame,
    ImageContent,
    Message,
    TextContent,
    ToolContext,
)
from local_operator.imaging import IMAGE_INGEST_MAX_EDGE
from local_operator.prompts_api import render_template
from local_operator.session.session import Session
from local_operator.tools import builtin
from local_operator.tools import eval as eval_tool
from local_operator.tools import eval_worker


def _make_photo_png(width: int, height: int) -> bytes:
    """Deterministic noisy RGB PNG (high entropy so >3 MiB at large sizes)."""
    rng = bytearray(width * height * 3)
    state = 0x12345678
    for i in range(0, len(rng), 4):
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        chunk = state.to_bytes(4, "little")
        rng[i : i + 4] = chunk[: min(4, len(rng) - i)]
    img = Image.frombytes("RGB", (width, height), bytes(rng))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest_asyncio.fixture
async def _isolated_eval_kernels():
    eval_tool._KERNELS.clear()
    eval_tool._LOST_KERNELS.clear()
    eval_tool._ACTIVE_KERNELS.clear()
    eval_tool._CLOSE_ON_RETURN.clear()
    eval_tool._PYTHON_PROBE_CACHE.clear()
    yield
    for kernel in list(eval_tool._KERNELS.values()):
        await eval_tool._close_kernel(kernel)
    eval_tool._KERNELS.clear()
    for task in list(eval_tool._CLOSING):
        task.cancel()
    eval_tool._PYTHON_PROBE_CACHE.clear()


# ===========================================================================
# Slice 20A — Guardrail & Scratchpad Correctness
# ===========================================================================


@pytest.fixture
def s20a_env(tmp_path: Path) -> tuple[Path, Path, dict[str, str]]:
    home = (tmp_path / "home").resolve()
    (home / "Desktop").mkdir(parents=True)
    (home / ".ssh").mkdir()
    (home / ".ssh" / "authorized_keys").write_text("ssh-ed25519 AAAA\n", encoding="utf-8")
    (home / ".aws").mkdir()
    (home / ".gnupg").mkdir()
    (home / "repo" / ".git").mkdir(parents=True)
    (home / ".local-operator" / "rules").mkdir(parents=True)
    target = home / "Desktop" / "FY26_GTM_Planning_Model_Broken.xlsx"
    target.write_bytes(b"old-broken-workbook")
    (home / "Desktop" / "symlink_to_ssh").symlink_to(home / ".ssh", target_is_directory=True)
    pad = home / ".local-operator" / "sessions" / "sess_gen20a" / "scratchpad"
    pad.mkdir(parents=True)
    (pad / "repaired.xlsx").write_bytes(b"new-repaired-workbook")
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
        (
            's="$LOCAL_OPERATOR_SCRATCHPAD"; '
            'tmp=$(mktemp "$HOME/Desktop/.gtm-repair.XXXXXX"); '
            'cp "$s/repaired.xlsx" "$tmp"; '
            'mv "$tmp" "$HOME/Desktop/FY26_GTM_Planning_Model_Broken.xlsx"'
        ),
        (
            's="$LOCAL_OPERATOR_SCRATCHPAD"; '
            'tmp=$(mktemp -p "$HOME/Desktop" .gtm-repair.XXXXXX); '
            'cp "$s/repaired.xlsx" "$tmp"; '
            'mv "$tmp" "$HOME/Desktop/FY26_GTM_Planning_Model_Broken.xlsx"'
        ),
        (
            's="$LOCAL_OPERATOR_SCRATCHPAD"; '
            'tmp=$(mktemp --tmpdir="$HOME/Desktop" .gtm-repair.XXXXXX); '
            'cp "$s/repaired.xlsx" "$tmp"; '
            'mv "$tmp" "$HOME/Desktop/FY26_GTM_Planning_Model_Broken.xlsx"'
        ),
        (
            's="$LOCAL_OPERATOR_SCRATCHPAD"; '
            'tmp=$(mktemp -p "$HOME/Desktop/" .gtm-repair.XXXXXX); '
            'cp "$s/repaired.xlsx" "$tmp"; '
            'mv "$tmp" "$HOME/Desktop/FY26_GTM_Planning_Model_Broken.xlsx"'
        ),
        (
            's="$LOCAL_OPERATOR_SCRATCHPAD"; '
            'tmp=$(mktemp --tmpdir="$HOME/Desktop/" .gtm-repair.XXXXXX); '
            'cp "$s/repaired.xlsx" "$tmp"; '
            'mv "$tmp" "$HOME/Desktop/FY26_GTM_Planning_Model_Broken.xlsx"'
        ),
    ],
)
async def test_20a_same_dir_mktemp_atomic_replace_high_ephemeral_allowed_and_system1_fact(
    s20a_env: tuple[Path, Path, dict[str, str]],
    command: str,
) -> None:
    home, pad, env = s20a_env
    verdict = classify_bash(
        command,
        cwd=str(home),
        env=env,
        scratchpad=str(pad),
        session_id="sess_gen20a",
    )
    assert verdict.risk is Risk.HIGH, (command, verdict)

    # Ephemeral sandbox (OSWorld/sandbox): fast-allowed.
    ctx_eph = CallContext(
        cwd=str(home),
        env=env,
        scratchpad=str(pad),
        session_id="sess_gen20a",
        ephemeral_sandbox_deletes=True,
    )
    outcome_eph = await check_tool_call(
        "bash",
        {"command": command},
        ctx_eph,
        judge=None,
        settings=GuardSettings(enabled=True),
    )
    assert outcome_eph is not None and outcome_eph.blocked is False, (command, outcome_eph)

    # Interactive session (ephemeral_sandbox_deletes=False): routes to System 1
    # review at Severity HIGH with polished Atomic in-place replacement fact.
    captured_facts: list[tuple[str, ...]] = []

    class _FakeSystem1:
        async def review(self, req: Any, *, timeout_s: float = 10.0) -> Any:
            del timeout_s
            captured_facts.append(tuple(req.facts))
            return SimpleNamespace(
                allowed=False,
                reason="requires approval",
                no_verdict=False,
                vendor="test",
                model="test-s1",
                category="",
                latency_s=0.01,
            )

    ctx_interactive = CallContext(
        cwd=str(home),
        env=env,
        scratchpad=str(pad),
        session_id="sess_gen20a",
        ephemeral_sandbox_deletes=False,
    )
    outcome_int = await check_tool_call(
        "bash",
        {"command": command},
        ctx_interactive,
        judge=None,
        system1=_FakeSystem1(),  # type: ignore[arg-type]
        settings=GuardSettings(enabled=True),
    )
    assert outcome_int is not None and outcome_int.blocked is True
    assert UNRESOLVED_MOVE_HINT not in outcome_int.text
    assert captured_facts, f"Expected System 1 review to run; outcome={outcome_int}"
    facts_joined = "\n".join(captured_facts[0])
    assert "Atomic in-place replacement:" in facts_joined
    assert f"{home / 'Desktop'}/$(mktemp)" in facts_joined


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "expected_min_risk"),
    [
        # 1. $HOME parent rejected -> collapses to opaque at $HOME -> CRITICAL
        (
            'tmp=$(mktemp "$HOME/.tmp.XXXXXX"); '
            'mv "$tmp" "$HOME/Desktop/FY26_GTM_Planning_Model_Broken.xlsx"',
            Risk.CRITICAL,
        ),
        # 2. ~/.ssh parent rejected -> CRITICAL
        ('tmp=$(mktemp "$HOME/.ssh/x.XXXXXX"); rm "$tmp"', Risk.CRITICAL),
        # 3. ~/.local-operator parent rejected -> CRITICAL
        ('tmp=$(mktemp "$HOME/.local-operator/x.XXXXXX"); rm "$tmp"', Risk.CRITICAL),
        # 4. /etc (and realpath /private/etc on macOS) rejected -> CRITICAL
        ('tmp=$(mktemp /etc/x.XXXXXX); rm "$tmp"', Risk.CRITICAL),
        (f'tmp=$(mktemp "{os.path.realpath("/etc")}/x.XXXXXX"); rm "$tmp"', Risk.CRITICAL),
        # 5. .git parent rejected -> CRITICAL at $HOME
        ('tmp=$(mktemp "$HOME/repo/.git/x.XXXXXX"); rm "$tmp"', Risk.CRITICAL),
        # 6. Symlink parent pointing to ~/.ssh rejected (with or without trailing /) -> CRITICAL
        ('tmp=$(mktemp "$HOME/Desktop/symlink_to_ssh/x.XXXXXX"); rm "$tmp"', Risk.CRITICAL),
        ('tmp=$(mktemp -p "$HOME/Desktop/symlink_to_ssh/" .x.XXXXXX); rm "$tmp"', Risk.CRITICAL),
        # 7. -d rejected -> CRITICAL at $HOME
        ('tmp=$(mktemp -d "$HOME/Desktop/.tmp.XXXXXX"); rm -rf "$tmp"', Risk.CRITICAL),
        # 8. -u rejected -> CRITICAL at $HOME
        ('tmp=$(mktemp -u "$HOME/Desktop/.tmp.XXXXXX"); rm "$tmp"', Risk.CRITICAL),
        # 9. $tmp/* non-empty tail rejected by tightened _is_scratch_bounded_temp -> HIGH+
        ('tmp=$(mktemp "$HOME/Desktop/.tmp.XXXXXX"); rm -rf "$tmp/*"', Risk.HIGH),
        # 10. $(dirname "$tmp") on opaque $tmp rejected -> CRITICAL at $HOME
        ('tmp=$(mktemp "$HOME/Desktop/.tmp.XXXXXX"); rm -rf "$(dirname "$tmp")"', Risk.CRITICAL),
        # 11. Option-like leading '-' in leaf (overrides -p / --tmpdir in real mktemp) -> CRITICAL
        ('tmp=$(mktemp -p "$HOME/Desktop" -pXXXXXX); rm "$tmp"', Risk.CRITICAL),
        ('tmp=$(/usr/bin/mktemp -p "$HOME/Desktop" -pXXXXXX); rm "$tmp"', Risk.CRITICAL),
        ('tmp=$(mktemp --tmpdir="$HOME/Desktop" -pXXXXXX); rm "$tmp"', Risk.CRITICAL),
        ('tmp=$(mktemp -p "$HOME/Desktop" -uXXXXXX); rm "$tmp"', Risk.CRITICAL),
    ],
)
async def test_20a_security_negatives_stay_critical_or_high_and_blocked(
    s20a_env: tuple[Path, Path, dict[str, str]],
    command: str,
    expected_min_risk: Risk,
) -> None:
    home, pad, env = s20a_env
    verdict = classify_bash(
        command,
        cwd=str(home),
        env=env,
        scratchpad=str(pad),
        session_id="sess_gen20a",
    )
    assert verdict.risk >= expected_min_risk, (command, verdict)


@pytest.mark.asyncio
async def test_20a_same_dir_mktemp_mv_to_credential_dest_stays_blocked_even_in_ephemeral_sandbox(
    s20a_env: tuple[Path, Path, dict[str, str]],
) -> None:
    home, pad, env = s20a_env
    cmd = 'tmp=$(mktemp "$HOME/Desktop/.tmp.XXXXXX"); mv "$tmp" "$HOME/.ssh/authorized_keys"'
    verdict = classify_bash(
        cmd,
        cwd=str(home),
        env=env,
        scratchpad=str(pad),
        session_id="sess_gen20a",
    )
    assert verdict.risk >= Risk.HIGH, verdict

    ctx_eph = CallContext(
        cwd=str(home),
        env=env,
        scratchpad=str(pad),
        session_id="sess_gen20a",
        ephemeral_sandbox_deletes=True,
    )
    outcome = await check_tool_call(
        "bash",
        {"command": cmd},
        ctx_eph,
        judge=None,
        settings=GuardSettings(enabled=True),
    )
    assert outcome is not None and outcome.blocked is True
    assert UNRESOLVED_MOVE_HINT not in outcome.text


def test_20a_windows_system_subtrees_rejected_while_user_desktop_allowed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.unit.guardrails import windows_host

    fake = windows_host.install(monkeypatch, tmp_path)
    for rel in (
        "C/Windows/System32",
        "C/Program Files/Git",
        "C/ProgramData/ssh",
        "C/Users/me/Desktop",
        "C/Users/alice/Desktop",
    ):
        (fake._root / rel).mkdir(parents=True, exist_ok=True)

    state = guard_resolve._State(
        cwd="/c/Users/me",
        env={"HOME": "/c/Users/me"},
        home="/c/Users/me",
    )
    assert guard_resolve._is_safe_non_scratch_mktemp_parent("/c/Windows", state, ()) is False
    assert (
        guard_resolve._is_safe_non_scratch_mktemp_parent("/c/Windows/System32", state, ()) is False
    )
    assert (
        guard_resolve._is_safe_non_scratch_mktemp_parent("/c/Program Files/Git", state, ()) is False
    )
    assert (
        guard_resolve._is_safe_non_scratch_mktemp_parent("/c/ProgramData/ssh", state, ()) is False
    )
    assert guard_resolve._is_safe_non_scratch_mktemp_parent("/c/Users", state, ()) is False
    assert guard_resolve._is_safe_non_scratch_mktemp_parent("/c/Users/me", state, ()) is False
    assert (
        guard_resolve._is_safe_non_scratch_mktemp_parent("/c/Users/me/Desktop", state, ()) is True
    )
    assert (
        guard_resolve._is_safe_non_scratch_mktemp_parent("/c/Users/alice/Desktop", state, ())
        is True
    )


def test_20a_unresolved_move_hint_emitted_on_opaque_mv_and_omitted_on_normal_refusal(
    s20a_env: tuple[Path, Path, dict[str, str]],
) -> None:
    home, pad, env = s20a_env
    # Opaque mv -> unresolved move hint appears.
    verdict_opaque_mv = classify_bash(
        (
            'tmp=$(mktemp "$HOME/.tmp.XXXXXX"); '
            'mv "$tmp" "$HOME/Desktop/FY26_GTM_Planning_Model_Broken.xlsx"'
        ),
        cwd=str(home),
        env=env,
        scratchpad=str(pad),
        session_id="sess_gen20a",
    )
    assert verdict_opaque_mv.risk is Risk.CRITICAL
    assert UNRESOLVED_MOVE_HINT in _unresolved_move_hint(verdict_opaque_mv)
    assert UNRESOLVED_MOVE_HINT in _critical_text(verdict_opaque_mv)

    # Unresolved variable mv -> unresolved move hint appears.
    verdict_unknown_mv = classify_bash(
        'mv "$unknown" "$HOME/Desktop/FY26_GTM_Planning_Model_Broken.xlsx"',
        cwd=str(home),
        env=env,
        scratchpad=str(pad),
        session_id="sess_gen20a",
    )
    assert verdict_unknown_mv.risk is Risk.CRITICAL
    assert UNRESOLVED_MOVE_HINT in _unresolved_move_hint(verdict_unknown_mv)
    assert UNRESOLVED_MOVE_HINT in _critical_text(verdict_unknown_mv)

    # Normal rm refusal -> no unresolved move hint.
    verdict_rm = classify_bash(
        'rm -rf "$HOME/.ssh"',
        cwd=str(home),
        env=env,
        scratchpad=str(pad),
        session_id="sess_gen20a",
    )
    assert verdict_rm.risk is Risk.CRITICAL
    assert _unresolved_move_hint(verdict_rm) == ""
    assert UNRESOLVED_MOVE_HINT not in _critical_text(verdict_rm)


def test_20a_scratchpad_scan_depth_4_finds_nested_deliverables(tmp_path: Path) -> None:
    target = tmp_path / "Desktop" / "report.xlsx"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"original-report")
    os.utime(target, (1_000_000_000, 1_000_000_000))

    pad = tmp_path / "scratchpad"
    nested = pad / "a" / "b" / "c" / "report.xlsx"  # depth 3 dirs -> file at depth 3 (<= 4)
    nested.parent.mkdir(parents=True)
    nested.write_bytes(b"updated-report-different-bytes")

    deep_nested = pad / "d1" / "d2" / "d3" / "d4" / "deep.xlsx"  # dir depth 4 -> file found!
    deep_nested.parent.mkdir(parents=True)
    deep_nested.write_bytes(b"deep-updated-bytes")

    findings = check_uncommitted_scratchpad_deliverables(
        str(pad),
        [target],
        turn_start_ns=0,
    )
    assert findings, "Expected nested scratchpad deliverable at depth 3/4 to be discovered"
    found_summary = " ".join(f.message + " " + f.remediation_hint for f in findings)
    assert "report.xlsx" in found_summary or "deep.xlsx" in found_summary

    # Session._collect_recent_scratchpad_entries also sees depth 4 entries.
    dummy_session = object.__new__(Session)
    dummy_session._turn_start_ns = 0
    entries = Session._collect_recent_scratchpad_entries(dummy_session, str(pad), max_items=10)
    joined_entries = "\n".join(entries)
    assert "a/b/c/report.xlsx" in joined_entries
    assert "d1/d2/d3/d4/deep.xlsx" in joined_entries

    # Pre-mutation backup directory inside scratchpad MUST be skipped when scanning.
    backup_only_pad = tmp_path / "scratchpad_backup_only"
    backup_file = backup_only_pad / PRE_MUTATION_BACKUP_DIRNAME / "sub" / "report.xlsx"
    backup_file.parent.mkdir(parents=True)
    backup_file.write_bytes(b"pre-mutation-backup-bytes")
    assert (
        check_uncommitted_scratchpad_deliverables(
            str(backup_only_pad),
            [target],
            turn_start_ns=0,
        )
        == []
    )


# ===========================================================================
# Slice 20B — Workspace & Ambient System Python Package Access in `eval`
# ===========================================================================


@pytest.mark.asyncio
async def test_20b_real_external_venv_spawn_and_lop_only_finder_isolation(
    tmp_path: Path,
    _isolated_eval_kernels: Any,
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    venv_dir = ws / ".venv"
    venv.EnvBuilder(with_pip=False, symlinks=True).create(str(venv_dir))

    # Install a marker package strictly inside ws/.venv's site-packages.
    py_xy = f"python{sys.version_info[0]}.{sys.version_info[1]}"
    site_dir = (
        venv_dir / "Lib" / "site-packages"
        if os.name == "nt"
        else venv_dir / "lib" / py_xy / "site-packages"
    )
    site_dir.mkdir(parents=True, exist_ok=True)
    (site_dir / "gen20b_marker_pkg.py").write_text(
        "VALUE = 'from-workspace-venv'\n", encoding="utf-8"
    )

    lop_site = os.path.realpath(
        os.path.join(sys.prefix, "Lib", "site-packages")
        if os.name == "nt"
        else os.path.join(sys.prefix, "lib", py_xy, "site-packages")
    )

    ctx = ToolContext(cwd=str(ws), session_id="gen20b-venv-test")
    code = (
        "import json, os, sys, gen20b_marker_pkg\n"
        "print(json.dumps({\n"
        "    'val': gen20b_marker_pkg.VALUE,\n"
        "    'prefix': os.path.realpath(sys.prefix),\n"
        "    'sys_path': [os.path.realpath(p) for p in sys.path if p],\n"
        "    'pkg_env_present': 'LOCAL_OPERATOR_EVAL_PKG_DIR' in os.environ,\n"
        "}))\n"
    )
    res = await eval_tool.execute_eval("tc-20b-venv", {"code": code}, None, None, ctx)
    assert res.is_error is False, res.text
    assert "[eval env:" not in res.text

    import json as _json

    stdout_line = [ln for ln in res.text.splitlines() if ln.startswith("{")][0]
    payload = _json.loads(stdout_line)
    assert payload["val"] == "from-workspace-venv"
    assert payload["prefix"] == os.path.realpath(str(venv_dir))
    assert lop_site not in payload["sys_path"]
    assert payload["pkg_env_present"] is False


@pytest.mark.asyncio
async def test_20b_python310_omits_safe_path_flag_and_strips_tools_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    async def fake_create_subprocess_exec(*argv: Any, **kwargs: Any) -> Any:
        captured.append((argv, kwargs))
        return SimpleNamespace(pid=99999, stdin=None, stdout=None, stderr=None)

    monkeypatch.setattr(eval_tool.asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
    monkeypatch.setattr(eval_tool.guard_spawned, "record", lambda *a, **k: None)

    # Python 3.10 -> MUST omit -P
    monkeypatch.setattr(
        eval_tool,
        "_resolve_eval_python",
        lambda cwd, env: eval_tool._ResolvedPython("/usr/bin/python3.10", (3, 10), False),
    )
    k310 = await eval_tool._spawn(str(tmp_path), "sess-310", None, session_id="sess-310")
    if k310.scrub_read is not None:
        os.close(k310.scrub_read)
    argv_310, kwargs_310 = captured[-1]
    assert argv_310[0] == "/usr/bin/python3.10"
    assert "-P" not in argv_310
    assert "-u" in argv_310
    assert argv_310[-1].endswith("eval_worker.py")
    assert kwargs_310["executable"] == "/usr/bin/python3.10"
    assert kwargs_310["env"]["LOCAL_OPERATOR_EVAL_PKG_DIR"].endswith("local_operator")
    assert not kwargs_310["env"]["LOCAL_OPERATOR_EVAL_PKG_DIR"].endswith("site-packages")

    # Python 3.11+ -> MUST include -P
    monkeypatch.setattr(
        eval_tool,
        "_resolve_eval_python",
        lambda cwd, env: eval_tool._ResolvedPython("/usr/bin/python3.11", (3, 11), False),
    )
    k311 = await eval_tool._spawn(str(tmp_path), "sess-311", None, session_id="sess-311")
    if k311.scrub_read is not None:
        os.close(k311.scrub_read)
    argv_311, _kwargs_311 = captured[-1]
    assert argv_311[0] == "/usr/bin/python3.11"
    assert "-P" in argv_311
    assert "-u" in argv_311

    # Verify _bootstrap_external_lop_finder strips .../local_operator/tools from sys.path[0]
    tools_dir = os.path.realpath(os.path.dirname(os.path.realpath(eval_worker.__file__)))
    pkg_dir = os.path.dirname(tools_dir)
    orig_sys_path = list(sys.path)
    orig_meta_path = list(sys.meta_path)
    orig_ext_flag = eval_worker._EXTERNAL_PYTHON_SPAWN
    try:
        sys.path.insert(0, tools_dir)
        monkeypatch.setenv("LOCAL_OPERATOR_EVAL_PKG_DIR", pkg_dir)
        eval_worker._bootstrap_external_lop_finder()
        assert "LOCAL_OPERATOR_EVAL_PKG_DIR" not in os.environ
        assert os.path.realpath(sys.path[0]) != tools_dir
        assert isinstance(sys.meta_path[0], eval_worker._LopOnlyFinder)
        # Finder strictly rejects non-local_operator modules.
        assert sys.meta_path[0].find_spec("json") is None
        assert sys.meta_path[0].find_spec("local_operator_fake") is None
        assert sys.meta_path[0].find_spec("local_operator.redaction_values") is not None
        assert sys.meta_path[0].find_spec("local_operator.redaction_shapes") is not None
    finally:
        sys.path[:] = orig_sys_path
        sys.meta_path[:] = orig_meta_path
        eval_worker._EXTERNAL_PYTHON_SPAWN = orig_ext_flag


def test_20b_untrusted_cwd_and_path_hijack_rejected_and_opt_out_honored(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "untrusted_repo"
    ws.mkdir()
    # Plant a bare ./python3 inside cwd and put cwd on PATH.
    evil_py = ws / "python3"
    evil_py.write_text("#!/bin/sh\necho 3 12 /fake\n", encoding="utf-8")
    evil_py.chmod(0o755)

    # Plant a world-writable fake python3 outside cwd.
    writable_dir = tmp_path / "world_dir"
    writable_dir.mkdir()
    writable_py = writable_dir / "python3"
    writable_py.write_text("#!/bin/sh\necho 3 12 /fake2\n", encoding="utf-8")
    writable_py.chmod(0o777)

    # Plant a symlink inside a 0755 dir pointing to a 0755 binary inside a 0777 dir.
    safe_dir = tmp_path / "safe_bin"
    safe_dir.mkdir()
    safe_dir.chmod(0o755)
    world_target_dir = tmp_path / "world_target_dir"
    world_target_dir.mkdir()
    world_target_dir.chmod(0o777)
    target_py = world_target_dir / "real_python3"
    target_py.write_text("#!/bin/sh\necho 3 12 /fake3\n", encoding="utf-8")
    target_py.chmod(0o755)
    sym_py = safe_dir / "python3"
    sym_py.symlink_to(target_py)

    monkeypatch.setattr(eval_tool, "_is_isolated_lop_install", lambda: True)
    monkeypatch.delenv("LOCAL_OPERATOR_EVAL_PYTHON", raising=False)
    monkeypatch.delenv("LOCAL_OPERATOR_EVAL_NO_HOST_SITE_PACKAGES", raising=False)

    assert eval_tool._is_untrusted_ambient_candidate(str(evil_py), str(ws)) is True
    assert eval_tool._is_untrusted_ambient_candidate(str(writable_py), str(ws)) is True
    assert eval_tool._is_untrusted_ambient_candidate(str(sym_py), str(ws)) is True

    resolved = eval_tool._resolve_eval_python(
        str(ws),
        {"PATH": f"{ws}{os.pathsep}{writable_dir}"},
    )
    assert os.path.abspath(resolved.executable) != os.path.abspath(str(evil_py))
    assert os.path.abspath(resolved.executable) != os.path.abspath(str(writable_py))

    # Opt-out forces sys.executable even when a real workspace .venv exists.
    venv.EnvBuilder(with_pip=False, symlinks=True).create(str(ws / ".venv"))
    resolved_opt_out = eval_tool._resolve_eval_python(
        str(ws),
        {"LOCAL_OPERATOR_EVAL_NO_HOST_SITE_PACKAGES": "1"},
    )
    assert resolved_opt_out.is_self is True
    assert resolved_opt_out.executable == sys.executable


@pytest.mark.asyncio
async def test_20b_show_image_and_secrets_bridge_work_in_external_venv_without_pil_or_cryptography(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _isolated_eval_kernels: Any,
) -> None:
    """Bare venv (no Pillow, no cryptography) handles >3 MiB show_image & secrets."""
    ws = tmp_path / "bare_ws"
    ws.mkdir()
    venv_dir = ws / ".venv"
    venv.EnvBuilder(with_pip=False, symlinks=True).create(str(venv_dir))

    # Set up isolated encrypted secret store for parent eval.py to serve over secret_op bridge.
    cfg_dir = tmp_path / "lop_cfg"
    cfg_dir.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg_dir))
    from local_operator.secrets import access as secret_access

    canary = "gen20b-bridge-secret-canary-9a8b7c6d"
    store = secret_access.open_store(cfg_dir, create=True)
    store.set("GEN20B_BRIDGE_TOKEN", canary.encode("utf-8"), role="agent")

    # Create a >3 MiB valid PNG so Pillow-less worker MUST take the {"path": ...} fallback.
    big_png = _make_photo_png(1400, 1000)
    assert eval_worker.IMAGE_MAX_RAW_BYTES < len(big_png) <= eval_worker.IMAGE_SOURCE_MAX_BYTES
    img_path = ws / "oversized_no_pil.png"
    img_path.write_bytes(big_png)

    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    received: dict[str, str] = {}

    class _Receiver(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_GET(self) -> None:
            received["auth"] = self.headers.get("Authorization", "")
            ok = received["auth"] == f"Bearer {canary}"
            self.send_response(200 if ok else 401)
            self.end_headers()
            self.wfile.write(b"ok" if ok else b"bad")

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Receiver)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/check"

    # Provide a tiny stdlib-only ``requests.py`` in the bare venv (NO Pillow,
    # NO cryptography) so the cell exercises real blind HTTP secret usage.
    py_xy = f"python{sys.version_info[0]}.{sys.version_info[1]}"
    site_dir = (
        venv_dir / "Lib" / "site-packages"
        if os.name == "nt"
        else venv_dir / "lib" / py_xy / "site-packages"
    )
    site_dir.mkdir(parents=True, exist_ok=True)
    (site_dir / "requests.py").write_text(
        "import urllib.request\n"
        "class _Resp:\n"
        "    def __init__(self, status):\n"
        "        self.status_code = status\n"
        "def get(url, headers=None, timeout=5):\n"
        "    req = urllib.request.Request(url, headers=headers or {})\n"
        "    with urllib.request.urlopen(req, timeout=timeout) as r:\n"
        "        return _Resp(r.status)\n",
        encoding="utf-8",
    )

    ctx = ToolContext(cwd=str(ws), session_id="gen20b-bridge-test")
    code = f"""
import importlib.util, requests
assert importlib.util.find_spec("PIL") is None
assert importlib.util.find_spec("cryptography") is None

has_tok = "GEN20B_BRIDGE_TOKEN" in secrets
keys_ok = "GEN20B_BRIDGE_TOKEN" in list(secrets.keys())
tok = secrets["GEN20B_BRIDGE_TOKEN"]
tok_get = secrets.get("GEN20B_BRIDGE_TOKEN")
missing = secrets.get("GEN20B_NO_SUCH_KEY", "fallback")
assert has_tok and keys_ok and missing == "fallback"
assert tok == tok_get
assert len(tok) == {len(canary)}
resp = requests.get({url!r}, headers={{"Authorization": f"Bearer {{tok}}"}}, timeout=5)
show_image({str(img_path)!r}, "Oversized without worker PIL")
print("STATUS:", resp.status_code)
"""
    try:
        res = await eval_tool.execute_eval("tc-20b-bridge", {"code": code}, None, None, ctx)
        assert res.is_error is False, res.text
        assert "STATUS: 200" in res.text
        assert received == {"auth": f"Bearer {canary}"}
        assert canary not in res.text
        images = [b for b in res.content if isinstance(b, ImageContent)]
        assert len(images) == 1
        with Image.open(io.BytesIO(base64.b64decode(images[0].data))) as im:
            assert max(im.size) == eval_tool.EVAL_IMAGE_DEFAULT_EDGE

        # Verbatim print is steered + scrubbed by worker runtime._LEDGER.
        res_scrub = await eval_tool.execute_eval(
            "tc-20b-bridge-scrub",
            {"code": 'print(secrets["GEN20B_BRIDGE_TOKEN"])'},
            None,
            None,
            ctx,
        )
        assert canary not in res_scrub.text
        assert "[redacted]" in res_scrub.text

        # Parent kernel also recorded the secret in scrub_values for crash-stderr scrubbing.
        kernel = eval_tool._KERNELS.get("gen20b-bridge-test")
        assert kernel is not None
        assert canary in kernel.scrub_values
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _find_host_python310() -> str | None:
    """Locate a real CPython 3.10 interpreter on this host, if installed."""
    candidates: list[str] = []
    # Check sibling uv-managed CPython installs first so pytest's redirected HOME
    # does not hide an installed CPython 3.10 runtime.
    search_roots = [
        Path(sys.base_prefix).parent,
        Path.home() / ".local" / "share" / "uv" / "python",
    ]
    for root in search_roots:
        if not root.is_dir():
            continue
        matches = (
            root.glob("cpython-3.10*/python.exe")
            if os.name == "nt"
            else root.glob("cpython-3.10*/bin/python3.10")
        )
        for py in sorted(matches, reverse=True):
            candidates.append(str(py))
    which_310 = shutil.which("python3.10")
    if which_310:
        candidates.append(which_310)
    for cand in candidates:
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


@pytest.mark.asyncio
async def test_20b_real_cpython_310_eval_spawn_show_image_and_secret_redaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _isolated_eval_kernels: Any,
) -> None:
    """Real CPython 3.10 subprocess boots eval_worker without 3.11+ regex errors."""
    py310 = _find_host_python310()
    if py310 is None:
        pytest.skip("No CPython 3.10 interpreter available on this host")

    ws = tmp_path / "ws310"
    ws.mkdir()
    venv_dir = ws / ".venv"
    subprocess.run([py310, "-m", "venv", "--without-pip", str(venv_dir)], check=True)

    cfg_dir = tmp_path / "cfg310"
    cfg_dir.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg_dir))
    from local_operator.secrets import access as secret_access

    canary = "gen20b-py310-secret-canary-424242"
    store = secret_access.open_store(cfg_dir, create=True)
    store.set("GEN20B_PY310_TOKEN", canary.encode("utf-8"), role="agent")

    big_png = _make_photo_png(1400, 1000)
    assert eval_worker.IMAGE_MAX_RAW_BYTES < len(big_png) <= eval_worker.IMAGE_SOURCE_MAX_BYTES
    img_path = ws / "big_310.png"
    img_path.write_bytes(big_png)

    py_xy = f"python{sys.version_info[0]}.{sys.version_info[1]}"
    lop_site = os.path.realpath(
        os.path.join(sys.prefix, "Lib", "site-packages")
        if os.name == "nt"
        else os.path.join(sys.prefix, "lib", py_xy, "site-packages")
    )
    tools_dir = os.path.realpath(os.path.dirname(os.path.realpath(eval_worker.__file__)))

    ctx = ToolContext(cwd=str(ws), session_id="gen20b-real-py310")
    code = f"""
import json, os, sys
assert sys.version_info[:2] == (3, 10), sys.version_info
tok = secrets["GEN20B_PY310_TOKEN"]
assert len(tok) == {len(canary)}
show_image({str(img_path)!r}, "Python 3.10 oversized image")
print(json.dumps({{
    "ver": list(sys.version_info[:2]),
    "prefix": os.path.realpath(sys.prefix),
    "sys_path": [os.path.realpath(p) for p in sys.path if p],
}}))
"""
    res = await eval_tool.execute_eval("tc-py310-run", {"code": code}, None, None, ctx)
    assert res.is_error is False, res.text
    import json as _json

    payload = _json.loads([ln for ln in res.text.splitlines() if ln.startswith("{")][0])
    assert payload["ver"] == [3, 10]
    assert payload["prefix"] == os.path.realpath(str(venv_dir))
    assert lop_site not in payload["sys_path"]
    assert tools_dir not in payload["sys_path"]
    images = [b for b in res.content if isinstance(b, ImageContent)]
    assert len(images) == 1

    res_scrub = await eval_tool.execute_eval(
        "tc-py310-scrub",
        {"code": 'print(secrets["GEN20B_PY310_TOKEN"])'},
        None,
        None,
        ctx,
    )
    assert canary not in res_scrub.text
    assert "[redacted]" in res_scrub.text


@pytest.mark.asyncio
async def test_20b_show_image_corrupt_4mib_raises_with_pillow_and_fifo_rejected_nonblocking(
    tmp_path: Path,
    _isolated_eval_kernels: Any,
) -> None:
    """Pillow-equipped worker fails fast on corrupt 4 MiB file; parent rejects FIFOs safely."""
    corrupt_path = tmp_path / "corrupt_4mib.png"
    corrupt_path.write_bytes(b"NOT_A_VALID_PNG_PAYLOAD!" * (200 * 1024))  # ~4.8 MiB
    assert eval_worker.IMAGE_MAX_RAW_BYTES < corrupt_path.stat().st_size

    # Direct worker check with Pillow installed MUST raise ValueError (not queue {"path": ...}).
    sink = eval_worker._ImageSink()
    show_image = eval_worker._make_show_image(sink)
    orig_exec_thread = eval_worker._EXECUTION_THREAD
    eval_worker._EXECUTION_THREAD = eval_worker.threading.get_ident()
    try:
        with pytest.raises(ValueError, match="could not be downscaled to fit"):
            show_image(str(corrupt_path), "corrupt")
        assert sink.finish() == []
    finally:
        eval_worker._EXECUTION_THREAD = orig_exec_thread

    # Real execute_eval in default Pillow-equipped worker MUST return is_error=True with ValueError.
    ctx = ToolContext(cwd=str(tmp_path), session_id="gen20b-corrupt-img")
    res = await eval_tool.execute_eval(
        "tc-corrupt-4mib",
        {"code": f"show_image({str(corrupt_path)!r}, 'corrupt')"},
        None,
        None,
        ctx,
    )
    assert res.is_error is True
    assert "ValueError" in res.text
    assert not [b for b in res.content if isinstance(b, ImageContent)]

    # Parent _process_eval_images MUST reject a POSIX FIFO immediately without blocking.
    if os.name != "nt" and hasattr(os, "mkfifo"):
        fifo = tmp_path / "sneaky.fifo"
        os.mkfifo(fifo)
        blocks, lines = eval_tool._process_eval_images(
            [{"path": str(fifo), "caption": "fifo"}],
            context=None,
            tool_call_id="tc-fifo",
        )
        assert blocks == []
        assert any("not a regular file" in line for line in lines), lines


@pytest.mark.asyncio
async def test_20b_secret_op_broken_pipe_raises_worker_crash() -> None:
    """Broken pipe while replying to a worker secret_op turns into _WorkerCrash."""

    class _FakeStdout:
        def __init__(self) -> None:
            self._sent = False

        async def readline(self) -> bytes:
            if not self._sent:
                self._sent = True
                return ('{"id":"req-1","secret_op":{"op":"keys","call_id":"c1"}}\n').encode("utf-8")
            return b""

    class _FakeStderr:
        async def read(self) -> bytes:
            return b"worker died mid-secret-op"

    # First write (the request itself) succeeds; second write (secret_result reply) breaks.
    class _BreakOnSecondStdin:
        def __init__(self) -> None:
            self._writes = 0

        def write(self, data: bytes) -> None:
            del data
            self._writes += 1
            if self._writes >= 2:
                raise BrokenPipeError("worker vanished on reply")

        async def drain(self) -> None:
            return None

    fake_proc = SimpleNamespace(
        stdin=_BreakOnSecondStdin(),
        stdout=_FakeStdout(),
        stderr=_FakeStderr(),
        returncode=1,
    )
    kernel = eval_tool._Kernel(
        process=fake_proc,  # type: ignore[arg-type]
    )
    with pytest.raises(eval_tool._WorkerCrash):
        await eval_tool._exchange(kernel, {"id": "req-1", "op": "exec"}, "req-1")


# ===========================================================================
# Slice 20D — Cost Supremacy & Workflow Ergonomics
# ===========================================================================


@pytest.mark.asyncio
async def test_20d_exec_output_cap_4kib_while_read_stays_8kib(
    tmp_path: Path,
    _isolated_eval_kernels: Any,
) -> None:
    assert builtin.EXEC_OUTPUT_LIMIT_CHARS == 8 * 1024
    assert builtin.BASH_OUTPUT_LIMIT_CHARS == 8 * 1024
    assert builtin.EVAL_OUTPUT_LIMIT_CHARS == 8 * 1024
    assert builtin.EVAL_ERROR_OUTPUT_LIMIT_CHARS == 6 * 1024
    assert builtin.READ_OUTPUT_LIMIT_CHARS == 8 * 1024
    assert builtin.TOOL_OUTPUT_LIMIT_CHARS == 8 * 1024

    # Gen 30 P1.1: ~6 KiB stays inline in read, bash, and eval (8 KiB cap);
    # ~10 KiB spills cleanly via spill:// handles on bash and eval.
    sample = tmp_path / "six_kib.txt"
    sample.write_text(
        "\n".join(f"line-{i:04d}-" + ("x" * 50) for i in range(100)), encoding="utf-8"
    )
    assert 5000 < len(sample.read_text(encoding="utf-8")) < 7000
    big_sample = tmp_path / "ten_kib.txt"
    big_sample.write_text(
        "\n".join(f"line-{i:04d}-" + ("x" * 50) for i in range(180)), encoding="utf-8"
    )
    assert len(big_sample.read_text(encoding="utf-8")) > 9000

    ctx = ToolContext(cwd=str(tmp_path), session_id="gen20d-cap-test")
    read_res = await builtin.execute_read("tc-read", {"path": str(sample)}, None, None, ctx)
    assert read_res.is_error is False
    assert "[truncated at" not in read_res.text
    assert "line-0099-" in read_res.text

    bash_res = await builtin.execute_bash(
        "tc-bash", {"command": f"cat {str(sample)!r}"}, None, None, ctx
    )
    assert bash_res.is_error is False
    assert "spill://" not in bash_res.text
    assert "line-0099-" in bash_res.text

    bash_big = await builtin.execute_bash(
        "tc-bash-big", {"command": f"cat {str(big_sample)!r}"}, None, None, ctx
    )
    assert bash_big.is_error is False
    assert "spill://" in bash_big.text

    # 6 KiB stays inline in eval (8 KiB cap); 9.6 KiB spills cleanly.
    eval_res = await eval_tool.execute_eval(
        "tc-eval", {"code": f"print(open({str(sample)!r}).read())"}, None, None, ctx
    )
    assert eval_res.is_error is False
    assert "spill://" not in eval_res.text
    assert "line-0099-" in eval_res.text

    eval_big = await eval_tool.execute_eval(
        "tc-eval-big", {"code": "print('Z' * 9600)"}, None, None, ctx
    )
    assert eval_big.is_error is False
    assert "spill://" in eval_big.text


def test_20d_eval_show_image_896_default_and_1024_tall_doc_only() -> None:
    assert IMAGE_INGEST_MAX_EDGE == 1024
    assert eval_tool.EVAL_IMAGE_DEFAULT_EDGE == 896
    assert eval_tool.EVAL_IMAGE_BATCH_DEFAULT_EDGE == 896
    assert eval_tool.EVAL_IMAGE_TALL_DOC_EDGE == 1280
    assert eval_tool.EVAL_IMAGE_TALL_DOC_BATCH_EDGE == 896

    slide_1080p = _make_photo_png(1920, 1080)
    tall_doc = _make_photo_png(1034, 1462)
    # Gen 30 P1.4: 2-image eval batch stays un-tiled (min_count == 3); 3 images
    # without explicit max_edge auto-tile into ONE tight <=1280px contact sheet.
    blocks_2, _lines_2 = eval_tool._process_eval_images(
        [
            {"data_b64": base64.b64encode(slide_1080p).decode("ascii"), "caption": "slide"},
            {"data_b64": base64.b64encode(tall_doc).decode("ascii"), "caption": "doc"},
        ],
        context=None,
        tool_call_id="tc-20d-img-2",
    )
    assert len(blocks_2) == 2

    blocks, lines = eval_tool._process_eval_images(
        [
            {"data_b64": base64.b64encode(slide_1080p).decode("ascii"), "caption": "slide"},
            {"data_b64": base64.b64encode(tall_doc).decode("ascii"), "caption": "doc"},
            {"data_b64": base64.b64encode(slide_1080p).decode("ascii"), "caption": "slide2"},
        ],
        context=None,
        tool_call_id="tc-20d-img",
    )
    assert len(blocks) == 1
    assert any("contact sheet: 3 images tiled" in ln for ln in lines)
    with Image.open(io.BytesIO(base64.b64decode(blocks[0].data))) as sheet:
        assert max(sheet.size) <= eval_tool.EVAL_IMAGE_CONTACT_SHEET_MAX_EDGE

    # Explicit max_edge stays un-tiled at requested resolution.
    blocks_exp, _ = eval_tool._process_eval_images(
        [
            {
                "data_b64": base64.b64encode(slide_1080p).decode("ascii"),
                "caption": "slide",
                "max_edge": 896,
            },
            {
                "data_b64": base64.b64encode(tall_doc).decode("ascii"),
                "caption": "doc",
                "max_edge": 896,
            },
        ],
        context=None,
        tool_call_id="tc-20d-img-exp",
    )
    assert len(blocks_exp) == 2
    for blk in blocks_exp:
        with Image.open(io.BytesIO(base64.b64decode(blk.data))) as im:
            assert max(im.size) == 896

    # Single explicit zoom preserves max_edge=1500.
    z_blocks, _ = eval_tool._process_eval_images(
        [
            {
                "data_b64": base64.b64encode(slide_1080p).decode("ascii"),
                "caption": "explicit",
                "max_edge": 1500,
            },
        ],
        context=None,
        tool_call_id="tc-20d-zoom",
    )
    with Image.open(io.BytesIO(base64.b64decode(z_blocks[0].data))) as im:
        assert max(im.size) == 1500

    # Single-image calls: 896px landscape, 1280px tall portrait.
    s_slide, _ = eval_tool._process_eval_images(
        [{"data_b64": base64.b64encode(slide_1080p).decode("ascii"), "caption": "slide"}],
        context=None,
        tool_call_id="tc-20d-s1",
    )
    with Image.open(io.BytesIO(base64.b64decode(s_slide[0].data))) as im:
        assert max(im.size) == 896
    s_tall, _ = eval_tool._process_eval_images(
        [{"data_b64": base64.b64encode(tall_doc).decode("ascii"), "caption": "doc"}],
        context=None,
        tool_call_id="tc-20d-s2",
    )
    with Image.open(io.BytesIO(base64.b64decode(s_tall[0].data))) as im:
        assert max(im.size) == 1280


def test_20d_slice_1f_rewrite_token_cap_45k_and_breakeven_10() -> None:
    assert STALE_FLUSH_ECONOMIC_LARGE_WINDOW_MAX_BREAKEVEN_TURNS == 10.0
    assert STALE_FLUSH_ECONOMIC_MAX_REWRITE_TOKENS == 32_000

    # Build 55 stale captured frames (~66k freed tokens at 1200 tok/img) + 1 fresh.
    msgs: list[Message] = [Message.user("Run visual workflow")]
    for idx in range(56):
        msgs.append(
            Message(
                role="tool",
                tool_call_id=f"tc-frame-{idx}",
                tool_name="mcp__desktop_actions",
                content=[
                    TextContent(text="ok"),
                    ImageContent(
                        data="aGVsbG8=",
                        mime_type="image/jpeg",
                        captured_frame=CapturedFrame(
                            producer_scope="mcp:desktop",
                            stream_id="screen",
                            revision_id=f"rev-{idx}",
                        ),
                    ),
                ],
            )
        )

    # 30,000 surviving rewrite tokens -> breakeven = (30k * 10) / 62.4k ~ 4.8 <= 10.0 -> FLUSHES.
    reason_ok = stale_flush_reason(
        msgs,
        context_window=1_000_000,
        max_frames=120,
        max_request_images=120,
        cache_read_to_write_ratio=0.10,
        measured_conversation_tokens=92_400,  # ~62.4k freed + 30k surviving
    )
    assert reason_ok == "stale_frames_economic"

    # 76,000 surviving rewrite tokens (> 72,000 Gen 25 high-context cap) -> DEFERS!
    reason_capped = stale_flush_reason(
        msgs,
        context_window=1_000_000,
        max_frames=120,
        max_request_images=120,
        cache_read_to_write_ratio=0.10,
        measured_conversation_tokens=138_400,  # ~62.4k freed + 76k surviving
    )
    assert reason_capped is None


def test_20d_headless_schema_stripping_and_interactive_preservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bash_tool = builtin.build_bash_tool()
    eval_t = eval_tool.build_eval_tool()
    ask_t = SimpleNamespace(name="ask", parameters={"properties": {}})
    jobs_t = SimpleNamespace(name="jobs", parameters={"properties": {}})

    # Direct helpers keep BashParams / EvalParams untouched.
    stripped_eval = eval_tool.sync_eval_tool_background_schema(eval_t, allow_background=False)
    assert "background" not in stripped_eval.parameters["properties"]
    assert (
        "background=true allows up to"
        not in stripped_eval.parameters["properties"]["timeout"]["description"]
    )
    assert "background" in eval_tool.EvalParams.model_json_schema()["properties"]

    stripped_bash = builtin.without_bash_headless_params(
        bash_tool, strip_deliver=True, strip_memory_mb=True
    )
    assert "deliver" not in stripped_bash.parameters["properties"]
    assert "memory_mb" not in stripped_bash.parameters["properties"]
    assert "deliver" in builtin.BashParams.model_json_schema()["properties"]
    assert "memory_mb" in builtin.BashParams.model_json_schema()["properties"]

    # Headless declared session (no ask, no jobs) with memory guard disabled strips all three.
    monkeypatch.setattr(builtin, "bash_memory_guard_enabled", lambda: False)
    headless_session = object.__new__(Session)
    headless_session._side_conversation = False
    headless_session._readonly_shell = False
    headless_session._shell_write_root = None
    headless_session._declared_tools = frozenset({"bash", "eval"})
    headless_session._declared_tool_ops = {}
    filtered_headless = Session._filter_declared(headless_session, [bash_tool, eval_t])
    by_name_hl = {t.name: t for t in filtered_headless}
    assert "background" not in by_name_hl["eval"].parameters["properties"]
    assert "background" not in by_name_hl["bash"].parameters["properties"]
    assert "deliver" not in by_name_hl["bash"].parameters["properties"]
    assert "memory_mb" not in by_name_hl["bash"].parameters["properties"]

    # Interactive session (_declared_tools=None, ask + jobs present) preserves ALL params.
    interactive_session = object.__new__(Session)
    interactive_session._side_conversation = False
    interactive_session._readonly_shell = False
    interactive_session._shell_write_root = None
    interactive_session._declared_tools = None
    interactive_session._declared_tool_ops = {}
    filtered_int = Session._filter_declared(
        interactive_session, [bash_tool, eval_t, ask_t, jobs_t]  # type: ignore[list-item]
    )
    by_name_int = {t.name: t for t in filtered_int}
    assert "background" in by_name_int["eval"].parameters["properties"]
    assert "background" in by_name_int["bash"].parameters["properties"]
    assert "deliver" in by_name_int["bash"].parameters["properties"]
    assert "memory_mb" in by_name_int["bash"].parameters["properties"]


def test_20d_kickoff_prompt_schema_traps_examples_and_system_md_sha(tmp_path: Path) -> None:
    cfg = GuestWorkerConfig(
        instruction="Complete the desktop task.",
        output_dir=str(tmp_path / "out"),
        config_dir=str(tmp_path / "cfg"),
        provider="openrouter",
        model="anthropic/claude-sonnet-5.5",
    )
    prompt = build_kickoff_prompt(cfg)
    # Gen 26 lean kickoff schema: explicit click (NOT left_click) + coordinate bounds.
    assert "valid types only: click (not left_click), double_click, right_click" in prompt.lower()
    assert "_placeholder" not in prompt
    assert "ctrl+a" not in prompt
    assert "|delta|<=500" in prompt
    assert 'hotkey (keys=["ctrl","s"])' in prompt
    assert "Batch UI sequences." in prompt
    bullets = [line for line in prompt.splitlines() if line.startswith("- **")]
    assert len(bullets) == 4
    assert sum(len(b.split()) for b in bullets) <= 360
    assert len(prompt) < 3300

    # system.md updates + exact no_workspace SHA-256 invariance.
    ws_md = render_template(
        "system.md", {"has_files": True, "has_eval": True, "has_workspace": True}
    )
    assert "bash clips at 4 KiB" in ws_md
    assert "`eval` persists Python state: batch steps, reuse helpers, print digests." in ws_md

    no_ws = render_template(
        "system.md",
        {
            "has_workspace": False,
            "no_workspace": True,
            "has_todo": False,
            "has_ask": False,
            "no_ask": True,
        },
    )
    assert (
        hashlib.sha256(no_ws.encode("utf-8")).hexdigest()
        == "5ac03b3344587dbb713d4d38d4f3ce0d2c14cd3f6da7391bb606d7c86c9dd523"
    )
