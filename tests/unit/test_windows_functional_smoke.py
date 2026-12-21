"""Concise native Windows (and cross-platform) functional smoke suite.

Exercises real end-to-end tool, CLI, scratchpad, guardrail, harness-import,
secret-store, and runtime-control paths with zero mocks on OS boundaries.

MUST stay 100% self-contained (stdlib + ``pytest`` + ``local_operator.*`` only;
ZERO imports from ``tests/`` or repo fixtures) so ``release-gate.yml`` can copy
this single file out of the repository and run it directly against the built
release wheel on ``windows-latest``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from local_operator import disk_pressure, scratchpad
from local_operator.guardrails import classify, evidence, provenance
from local_operator.harness.types import ToolContext
from local_operator.secrets.keys import load_master_key
from local_operator.secrets.store import SecretStore
from local_operator.session import scratchpad_audit
from local_operator.session.runtime import control, registry
from local_operator.session.runtime.types import SessionRecord
from local_operator.tools import builtin, shell_env
from local_operator.tools.eval import build_eval_tool, close_session_kernel
from local_operator.tools.harness_import_tool import (
    _PREVIEWS,
    JOBS,
    execute_harness_import,
)

_HARNESS_IMPORT_ENV_OVERRIDES = (
    "CLAUDE_CONFIG_DIR",
    "CODEX_HOME",
    "PI_CODING_AGENT_DIR",
    "PI_CONFIG_DIR",
    "OMP_PROFILE",
    "PI_PROFILE",
)


def _find_sibling_launcher() -> Path | None:
    """Locate a ``lop`` / ``lop.exe`` console script installed beside ``sys.executable``."""
    name = "lop.exe" if sys.platform == "win32" else "lop"
    exe_dir = Path(sys.executable).resolve().parent
    for candidate in (exe_dir / name, exe_dir / "Scripts" / name):
        if candidate.is_file():
            return candidate
    return None


@pytest.fixture
def isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Path, Path]]:
    """Isolate HOME, USERPROFILE, and LOCAL_OPERATOR_CONFIG_DIR with zero repo conftest."""
    home = tmp_path / "home"
    cfg = tmp_path / "cfg"
    home.mkdir()
    cfg.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg))
    for var in _HARNESS_IMPORT_ENV_OVERRIDES:
        monkeypatch.delenv(var, raising=False)
    shell_env.reset_policy_cache()
    try:
        yield home, cfg
    finally:
        shell_env.reset_policy_cache()


def test_creation_ledger_native_file_identity(isolated_home: tuple[Path, Path]) -> None:
    """A real Windows volume serial or file ID need not fit a SQLite INTEGER."""
    home, cfg = isolated_home
    target = home / "created-by-test.txt"
    target.write_text("x", encoding="utf-8")
    path = str(target.resolve())
    session = "aaaaaaaaaaaa"
    assert provenance.write_records(
        [(path, "file")], owners=[session], creator=session, command="test", state_root=cfg
    ) == [path]
    st = target.stat()
    record = provenance.owned_record(path, session, state_root=cfg)
    assert record is not None
    assert (record.dev, record.ino, record.stamp) == (
        st.st_dev,
        st.st_ino,
        provenance.creation_stamp(st),
    )
    assert provenance.exact_record(path, session, state_root=cfg) == record
    assert provenance.owned_record(path, "bbbbbbbbbbbb", state_root=cfg) is None


def test_cli_launcher_smoke(isolated_home: tuple[Path, Path]) -> None:
    home, cfg = isolated_home
    env = {
        **os.environ,
        "HOME": str(home),
        "USERPROFILE": str(home),
        "LOCAL_OPERATOR_CONFIG_DIR": str(cfg),
    }

    version_proc = subprocess.run(
        [sys.executable, "-m", "local_operator", "--version"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert version_proc.returncode == 0, version_proc.stderr
    assert re.search(r"\d+\.\d+", version_proc.stdout), version_proc.stdout

    config_proc = subprocess.run(
        [sys.executable, "-m", "local_operator", "config", "list"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert config_proc.returncode == 0, config_proc.stderr
    assert "bash.shell" in config_proc.stdout

    launcher = _find_sibling_launcher()
    if launcher is not None:
        launcher_proc = subprocess.run(
            [str(launcher), "--version"],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert launcher_proc.returncode == 0, launcher_proc.stderr
        assert launcher_proc.stdout.strip() == version_proc.stdout.strip()


@pytest.mark.asyncio
async def test_guarded_bash_tool_functional_smoke(
    isolated_home: tuple[Path, Path], tmp_path: Path
) -> None:
    _home, cfg = isolated_home
    work = tmp_path / "work"
    work.mkdir()
    pad = cfg / "sessions" / "win-smoke-bash" / "scratchpad"
    ctx = ToolContext(cwd=str(work), session_id="win-smoke-bash", scratchpad_dir=str(pad))
    bash_tool = builtin.build_bash_tool(ctx)

    # Exact customer regression: plain echo through the real guarded bash tool.
    echo_res = await bash_tool.execute("smoke-echo", {"command": "echo hello"}, None, None, ctx)
    assert echo_res.is_error is False, echo_res.text
    assert "exit code: 0" in echo_res.text
    assert "hello" in echo_res.text

    # Variable expansion preserved intact.
    var_res = await bash_tool.execute(
        "smoke-var", {"command": "X=hello; printf '%s' \"$X\""}, None, None, ctx
    )
    assert var_res.is_error is False, var_res.text
    assert "hello" in var_res.text

    # Shell script containing "$@" invoked with positional arguments.
    args_cmd = (
        "cat <<'EOF' > args_probe.sh\n"
        'printf "[%s]\\n" "$@"\n'
        "EOF\n"
        "bash args_probe.sh alpha beta"
    )
    args_res = await bash_tool.execute("smoke-args", {"command": args_cmd}, None, None, ctx)
    assert args_res.is_error is False, args_res.text
    assert "[alpha]" in args_res.text
    assert "[beta]" in args_res.text

    # Backticks and $(...) command substitution both survive intact.
    sub_res = await bash_tool.execute(
        "smoke-sub",
        {"command": 'printf "%s|%s\\n" "`echo tick`" "$(echo world)"'},
        None,
        None,
        ctx,
    )
    assert sub_res.is_error is False, sub_res.text
    assert "tick|world" in sub_res.text

    # $LOCAL_OPERATOR_SCRATCHPAD exists and is writable inside the shell.
    pad_cmd = (
        'test -d "$LOCAL_OPERATOR_SCRATCHPAD" '
        '&& printf "pad-ok" > "$LOCAL_OPERATOR_SCRATCHPAD/smoke.txt" '
        '&& cat "$LOCAL_OPERATOR_SCRATCHPAD/smoke.txt"'
    )
    pad_res = await bash_tool.execute("smoke-pad", {"command": pad_cmd}, None, None, ctx)
    assert pad_res.is_error is False, pad_res.text
    assert "pad-ok" in pad_res.text
    assert (pad / "smoke.txt").read_text(encoding="utf-8") == "pad-ok"

    # When a sibling launcher sits beside sys.executable (or lop is on PATH),
    # `lop --version` resolves cleanly inside bash.
    sibling_name = "lop.exe" if sys.platform == "win32" else "lop"
    if (Path(sys.executable).parent / sibling_name).is_file() or shutil.which("lop") is not None:
        lop_res = await bash_tool.execute(
            "smoke-lop", {"command": "lop --version"}, None, None, ctx
        )
        assert lop_res.is_error is False, lop_res.text
        assert "exit code: 0" in lop_res.text
        assert re.search(r"\d+\.\d+", lop_res.text), lop_res.text

    # Negative case: invalid bash.shell refuses cleanly with an actionable error (no traceback).
    missing_shell = tmp_path / "missing-dir" / "no-such-bash.exe"
    yaml_quoted = str(missing_shell).replace("'", "''")
    (cfg / "config.yml").write_text(
        f"values:\n  bash:\n    shell: '{yaml_quoted}'\n", encoding="utf-8"
    )
    bad_res = await bash_tool.execute("smoke-bad-shell", {"command": "echo nope"}, None, None, ctx)
    assert bad_res.is_error is True, bad_res.text
    assert "Traceback" not in bad_res.text
    assert "failed unexpectedly" not in bad_res.text
    assert missing_shell.name in bad_res.text
    assert str(missing_shell) in bad_res.text or repr(str(missing_shell)) in bad_res.text


@pytest.mark.asyncio
async def test_eval_and_scratchpad_disk_checks_functional_smoke(
    isolated_home: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _home, cfg = isolated_home
    work = tmp_path / "eval-work"
    work.mkdir()
    session_id = "win-smoke-eval"
    pad = cfg / "sessions" / session_id / "scratchpad"
    ctx = ToolContext(cwd=str(work), session_id=session_id, scratchpad_dir=str(pad))
    eval_tool = build_eval_tool()

    code = (
        "import os, pathlib\n"
        'p = pathlib.Path(os.environ["LOCAL_OPERATOR_SCRATCHPAD"]) / "from_eval.txt"\n'
        'p.write_bytes(b"e" * 256)\n'
        'f"eval-ok:{p.stat().st_size}"\n'
    )
    try:
        res = await eval_tool.execute("smoke-eval", {"code": code}, None, None, ctx)
    finally:
        await close_session_kernel(session_id)

    assert res.is_error is False, res.text
    assert "eval-ok:256" in res.text
    eval_file = pad / "from_eval.txt"
    assert eval_file.read_bytes() == b"e" * 256

    # Real host os.stat_result checks (no st_blocks on native Windows).
    held, over, truncated = scratchpad.scratchpad_footprint(pad, budget=100_000)
    assert held >= 256
    assert over is False
    assert truncated is False

    # Create, overwrite, and over-budget refusal scaled to host block allocation.
    budget = held + 1024
    monkeypatch.setattr(scratchpad, "scratchpad_budget_bytes", lambda: budget)
    scratchpad.check_scratchpad_write(pad / "new.txt", pad, "scratchpad://new.txt", size=128)
    scratchpad.check_scratchpad_write(eval_file, pad, "scratchpad://from_eval.txt", size=256)
    with pytest.raises(scratchpad.ScratchpadContentError):
        scratchpad.check_scratchpad_write(
            pad / "too_big.txt", pad, "scratchpad://too_big.txt", size=budget + 1024
        )

    walk = disk_pressure.walk_allocated(str(pad), max_entries=1000)
    assert walk.error == ""
    assert walk.truncated is False
    assert walk.allocated_bytes >= 256
    assert walk.entries >= 1

    audit_report = scratchpad_audit.audit_scratchpads(cfg / "sessions")
    assert audit_report.total_bytes >= 256
    assert any(entry.session == session_id for entry in audit_report.pads)


@pytest.mark.asyncio
async def test_guarded_file_tools_and_guardrail_checkpoints_smoke(
    isolated_home: tuple[Path, Path], tmp_path: Path
) -> None:
    _home, cfg = isolated_home
    work = tmp_path / "files-work"
    work.mkdir()
    session_id = "win-smoke-files"
    pad = cfg / "sessions" / session_id / "scratchpad"
    ctx = ToolContext(cwd=str(work), session_id=session_id, scratchpad_dir=str(pad))

    write_tool = builtin.build_write_tool()
    read_tool = builtin.build_read_tool()
    edit_tool = builtin.build_edit_tool()
    glob_tool = builtin.build_glob_tool()
    grep_tool = builtin.build_grep_tool()

    target = work / "sample.txt"
    w_res = await write_tool.execute(
        "smoke-write", {"path": str(target), "content": "alpha\nbeta\ngamma\n"}, None, None, ctx
    )
    assert w_res.is_error is False, w_res.text

    r_res = await read_tool.execute("smoke-read-1", {"path": str(target)}, None, None, ctx)
    assert r_res.is_error is False, r_res.text
    assert "beta" in r_res.text

    e_res = await edit_tool.execute(
        "smoke-edit",
        {"path": str(target), "old_text": "beta", "new_text": "BETA_UPDATED"},
        None,
        None,
        ctx,
    )
    assert e_res.is_error is False, e_res.text

    r_res2 = await read_tool.execute("smoke-read-2", {"path": str(target)}, None, None, ctx)
    assert r_res2.is_error is False, r_res2.text
    assert "BETA_UPDATED" in r_res2.text

    glob_res = await glob_tool.execute(
        "smoke-glob", {"pattern": "*.txt", "path": str(work)}, None, None, ctx
    )
    assert glob_res.is_error is False, glob_res.text
    assert "sample.txt" in glob_res.text

    grep_res = await grep_tool.execute(
        "smoke-grep", {"pattern": "BETA_UPDATED", "path": str(work)}, None, None, ctx
    )
    assert grep_res.is_error is False, grep_res.text
    assert "BETA_UPDATED" in grep_res.text

    # Guardrail checkpoints on real OS primitives (no O_NOFOLLOW/AttributeError crashes).
    sess_dir = cfg / "sessions" / session_id
    sess_dir.mkdir(parents=True, exist_ok=True)
    (sess_dir / "origin.json").write_text('{"origin":"operator"}\n', encoding="utf-8")
    assert provenance.read_origin(cfg, session_id) == {"origin": "operator"}

    st = work.stat()
    stamp = (st.st_dev, st.st_ino, st.st_mode, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    untracked = classify._next_env_untracked_on_disk(str(work), (stamp, stamp), {b"next-env.d.ts"})
    if sys.platform == "win32":
        assert untracked is False
    else:
        assert isinstance(untracked, bool)

    ev_set = evidence.gather(
        [str(target)],
        session_id=session_id,
        env=os.environ,
        stop=(str(cfg),),
        state_root=cfg,
    )
    assert isinstance(ev_set, evidence.EvidenceSet)


@pytest.mark.asyncio
async def test_harness_import_preview_exposes_token_smoke(
    isolated_home: tuple[Path, Path],
) -> None:
    home, _cfg = isolated_home
    sessions_dir = home / ".omp" / "agent" / "sessions" / "--win-smoke--"
    sessions_dir.mkdir(parents=True)
    records = [
        {
            "type": "title",
            "title": "Windows smoke omp session",
            "source": "auto",
            "v": 1,
            "pad": 0,
            "updatedAt": "2026-01-03T00:00:00.000Z",
        },
        {
            "type": "session",
            "version": 3,
            "id": "omp-win-smoke",
            "timestamp": "2026-01-03T00:00:01.000Z",
            "cwd": str(home),
        },
        {
            "type": "message",
            "id": "u1",
            "parentId": None,
            "timestamp": "2026-01-03T00:00:02.000Z",
            "message": {
                "role": "user",
                "timestamp": "2026-01-03T00:00:02.000Z",
                "content": [{"type": "text", "text": "hello from smoke"}],
            },
        },
        {
            "type": "message",
            "id": "a1",
            "parentId": "u1",
            "timestamp": "2026-01-03T00:00:03.000Z",
            "message": {
                "role": "assistant",
                "timestamp": "2026-01-03T00:00:03.000Z",
                "content": [{"type": "text", "text": "reply from smoke"}],
            },
        },
    ]
    (sessions_dir / "omp-win-smoke.jsonl").write_text(
        "\n".join(json.dumps(row) for row in records) + "\n", encoding="utf-8"
    )

    ctx = ToolContext(cwd=str(home), session_id="win-smoke-import")
    JOBS.jobs.clear()
    _PREVIEWS.clear()
    try:
        src_res = await execute_harness_import("call-src", {"op": "sources"}, None, None, ctx)
        assert src_res.is_error is False, src_res.text
        assert "omp" in src_res.text

        prev_res = await execute_harness_import(
            "call-prev",
            {"op": "preview", "session_ids": {"omp": ["omp-win-smoke"]}},
            None,
            None,
            ctx,
        )
        assert prev_res.is_error is False, prev_res.text
        assert "Preview handle: prev-" in prev_res.text
        assert re.search(r"(?m)^Preview handle: prev-[0-9a-f]{16}$", prev_res.text), prev_res.text
    finally:
        JOBS.jobs.clear()
        _PREVIEWS.clear()


def test_secrets_store_and_runtime_control_smoke(
    isolated_home: tuple[Path, Path], tmp_path: Path
) -> None:
    _home, cfg = isolated_home

    # Real encrypted secret store round-trip in isolated LOCAL_OPERATOR_CONFIG_DIR.
    master_key = load_master_key(cfg, create=True)
    store = SecretStore(master_key, base=cfg)
    store.initialize()
    store.set("WIN_SMOKE_SECRET", b"smoke-value-123", description="Windows functional smoke")

    meta = store.describe("WIN_SMOKE_SECRET")
    assert meta.name == "WIN_SMOKE_SECRET"
    assert meta.description == "Windows functional smoke"
    assert [row.name for row in store.list()] == ["WIN_SMOKE_SECRET"]
    assert store.get("WIN_SMOKE_SECRET") == b"smoke-value-123"

    target = store.prepare_delete("WIN_SMOKE_SECRET")
    store.delete("WIN_SMOKE_SECRET", expected=target)
    assert store.list() == []

    # Real runtime control same-account ownership check on current PID
    # (exercises Windows SID token check / POSIX getuid without fcntl/getuid crashes).
    record = SessionRecord(
        pid=os.getpid(),
        kind="exec",
        session_id="win-smoke-ctrl",
        conversation_name="win-smoke",
        cwd=str(tmp_path),
        model_label="smoke/model",
        control_port=0,
        control_key="smoke-control-key",
    )
    record_path = registry.publish(record, root=cfg)
    try:
        if os.name == "nt":
            # Elevated GitHub Actions Windows runners create Administrators-owned
            # files; verify that shared owner is refused, then set owner to the
            # token's own user SID and verify acceptance.
            from local_operator.operator import trust

            identity = subprocess.check_output(["whoami", "/user", "/fo", "csv", "/nh"])
            sid = identity.rsplit(b",", 1)[1].strip().strip(b'"').decode("ascii")
            assert control._windows_user_sid() == sid
            security = trust._windows_security(record_path)
            assert security is not None
            if security.owner != sid:
                assert control._same_uid(record) is False
                subprocess.run(["icacls", str(record_path), "/setowner", f"*{sid}"], check=True)
        assert control._same_uid(record) is True
    finally:
        registry.unpublish(os.getpid(), root=cfg)


def test_guard_path_walk_smoke(isolated_home: tuple[Path, Path]) -> None:
    """Run the synchronous guard in a disposable process: a regression must not hang pytest."""
    home, _cfg = isolated_home
    # No SMB server or share name: the bare double separators are themselves
    # fixed points on Windows. Exercise the caller too, observing the actual
    # missing sessions operand, not just the cached protected-root spellings.
    probe = r"""
import os
from pathlib import Path
from local_operator.guardrails import classify, provenance

home = Path.home()
case = classify._on_disk_case
for anchor in ("//", os.sep * 2):
    assert case(anchor) is None
    assert isinstance(classify._case_insensitive(anchor), bool)
if os.name == "nt":
    assert provenance._cwd_entries(fresh=True) is None
    assert "unavailable" in provenance._cwd_inventory_error
    mixed = home / "MixedCase"
    mixed.mkdir()
    if (home / "mixedcase").is_dir():
        cased = case(str(home / "mixedcase" / "missing"))
        assert cased and Path(cased).parts[-2:] == ("MixedCase", "missing"), cased

seen = []
def observe(path):
    seen.append(path)
    return case(path)

classify._on_disk_case = observe
verdict = classify.classify_bash(
    "echo hi > sessions/missing/notes.txt", cwd=str(home), env=os.environ, scratchpad=None
)
assert any(path.endswith("notes.txt") for path in seen), seen
assert not (home / "sessions" / "missing" / "notes.txt").exists()
assert classify.classify_bash(
    "echo ok", cwd=str(home), env=os.environ, scratchpad=None
).risk == classify.Risk.LOW
"""
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, timeout=30, check=False
    )
    assert result.returncode == 0, result.stderr
