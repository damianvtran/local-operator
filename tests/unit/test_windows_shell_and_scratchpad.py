"""Windows compatibility tests for scratchpad/stat, guardrails, and WSL bash.

Exercises every fix both through real OS paths (including native Windows when
running under ``xplat-probe-windows``) and cross-platform doubles on POSIX:

1. ``stat_allocated_bytes`` and all four ``st_blocks`` callers (``scratchpad``,
   ``disk_pressure``, ``session.scratchpad_audit``).
2. ``guardrails.classify._next_env_untracked_on_disk`` when ``O_NOFOLLOW`` /
   ``O_DIRECTORY`` are absent.
3. Legacy WSL ``bash.exe`` detection, ``resolve_bash_shell`` ordering, and
   ``execute_bash`` stdin transport (``bash -s``).
4. WSL ``lop`` POSIX wrapper shimming (LF bytes, single-quote escaping, lstat
   directory guard) and ``WSLENV`` propagation honoring ``shell_env.exclude``.
"""

from __future__ import annotations

import ast
import asyncio
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator import disk_pressure, procstate, scratchpad
from local_operator.agent_shell import AGENT_SHELL_ENV, MAY_DELEGATE_ENV
from local_operator.guardrails import classify
from local_operator.harness.jobs import AsyncJobManager
from local_operator.harness.types import AbortSignal, ToolContext
from local_operator.paths import CONFIG_DIR_ENV
from local_operator.secrets.access import SESSION_ID_ENV
from local_operator.session import scratchpad_audit
from local_operator.tools import builtin, shell_env
from local_operator.variables import VariableStore

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _stat_without_blocks(real_stat: os.stat_result) -> SimpleNamespace:
    """Windows-like stat_result view that has no ``st_blocks`` attribute."""
    return SimpleNamespace(
        st_mode=real_stat.st_mode,
        st_ino=real_stat.st_ino,
        st_dev=real_stat.st_dev,
        st_nlink=real_stat.st_nlink,
        st_uid=real_stat.st_uid,
        st_gid=real_stat.st_gid,
        st_size=real_stat.st_size,
        st_atime=real_stat.st_atime,
        st_mtime=real_stat.st_mtime,
        st_ctime=real_stat.st_ctime,
        st_atime_ns=real_stat.st_atime_ns,
        st_mtime_ns=real_stat.st_mtime_ns,
        st_ctime_ns=real_stat.st_ctime_ns,
    )


class _NoBlocksEntry:
    """``os.DirEntry`` proxy whose ``.stat()`` omits ``st_blocks``."""

    def __init__(self, inner: os.DirEntry[str]) -> None:
        self._inner = inner

    @property
    def name(self) -> str:
        return self._inner.name

    @property
    def path(self) -> str:
        return self._inner.path

    def is_dir(self, *, follow_symlinks: bool = True) -> bool:
        return self._inner.is_dir(follow_symlinks=follow_symlinks)

    def is_file(self, *, follow_symlinks: bool = True) -> bool:
        return self._inner.is_file(follow_symlinks=follow_symlinks)

    def is_symlink(self) -> bool:
        return self._inner.is_symlink()

    def is_junction(self) -> bool:
        return self._inner.is_junction()

    def inode(self) -> int:
        return self._inner.inode()

    def stat(self, *, follow_symlinks: bool = True) -> Any:
        return _stat_without_blocks(self._inner.stat(follow_symlinks=follow_symlinks))


_REAL_SCANDIR = os.scandir


class _NoBlocksScandir:
    """Full ``os.ScandirIterator`` proxy stripping ``st_blocks`` from entries."""

    def __init__(self, path: os.PathLike[str] | str) -> None:
        self._scan = _REAL_SCANDIR(path)

    def __enter__(self) -> _NoBlocksScandir:
        self._scan.__enter__()
        return self

    def __iter__(self) -> _NoBlocksScandir:
        return self

    def __next__(self) -> _NoBlocksEntry:
        return _NoBlocksEntry(next(self._scan))

    def close(self) -> None:
        self._scan.close()

    def __exit__(self, *args: object) -> None:
        self._scan.__exit__(*args)


def _find_host_bash() -> str | None:
    """Locate a real non-WSL bash binary on the current CI/dev host."""
    if sys.platform != "win32":
        return shutil.which("bash") or ("/bin/bash" if os.path.isfile("/bin/bash") else None)
    found = shutil.which("bash")
    if found and not builtin._is_legacy_wsl_bash(found):
        return found
    return builtin._windows_bash_on_disk()


# ---------------------------------------------------------------------------
# 1. stat_allocated_bytes and all four st_blocks callers
# ---------------------------------------------------------------------------


def test_stat_allocated_bytes_handles_posix_sparse_and_windows_stat(tmp_path: Path) -> None:
    # POSIX non-sparse: st_blocks * 512.
    posix_regular = SimpleNamespace(st_blocks=8, st_mode=stat.S_IFREG | 0o644, st_size=12)
    assert scratchpad.stat_allocated_bytes(posix_regular) == 4096  # type: ignore[arg-type]

    # CRITICAL: POSIX sparse file with st_blocks == 0 MUST report 0, not st_size.
    posix_sparse = SimpleNamespace(st_blocks=0, st_mode=stat.S_IFREG | 0o644, st_size=1048576)
    assert scratchpad.stat_allocated_bytes(posix_sparse) == 0  # type: ignore[arg-type]

    # Windows-shaped stat (no st_blocks attribute): regular file -> st_size, dir -> 0.
    win_regular = SimpleNamespace(st_mode=stat.S_IFREG | 0o644, st_size=1234)
    assert scratchpad.stat_allocated_bytes(win_regular) == 1234  # type: ignore[arg-type]

    win_dir = SimpleNamespace(st_mode=stat.S_IFDIR | 0o755, st_size=4096)
    assert scratchpad.stat_allocated_bytes(win_dir) == 0  # type: ignore[arg-type]

    # Real host os.stat_result on file and directory (native Windows has no st_blocks).
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"hello world")
    file_bytes = scratchpad.stat_allocated_bytes(sample.stat())
    assert file_bytes >= len(b"hello world")
    dir_bytes = scratchpad.stat_allocated_bytes(tmp_path.stat())
    if not hasattr(tmp_path.stat(), "st_blocks"):
        assert dir_bytes == 0
    else:
        assert dir_bytes >= 0


def test_scratchpad_footprint_and_write_check_work_without_st_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg"))
    pad = tmp_path / "cfg" / "sessions" / "s1" / "scratchpad"
    nested = pad / "sub"
    nested.mkdir(parents=True)
    first = pad / "first.txt"
    first.write_bytes(b"a" * 300)
    second = nested / "second.txt"
    second.write_bytes(b"b" * 200)
    existing_dir = pad / "folder"
    existing_dir.mkdir()

    monkeypatch.setattr(scratchpad.os, "scandir", _NoBlocksScandir)
    real_path_stat = Path.stat

    def _no_blocks_path_stat(self: Path, *, follow_symlinks: bool = True) -> Any:
        return _stat_without_blocks(real_path_stat(self, follow_symlinks=follow_symlinks))

    monkeypatch.setattr(Path, "stat", _no_blocks_path_stat)

    held, over, truncated = scratchpad.scratchpad_footprint(pad, budget=10_000)
    assert held == 500
    assert over is False
    assert truncated is False

    # Overwriting an existing file excludes its previous bytes from `held` and
    # still computes `replaced_allocated` without crashing on missing st_blocks.
    monkeypatch.setattr(scratchpad, "scratchpad_budget_bytes", lambda: 1_000)
    warning = scratchpad.check_scratchpad_write(first, pad, "scratchpad://first.txt", size=650)
    assert warning is not None
    assert "85% full" in warning

    # A path backed by a directory at `replaced` contributes 0 bytes.
    assert (
        scratchpad.check_scratchpad_write(existing_dir, pad, "scratchpad://folder", size=100)
        is None
    )

    # Exceeding the budget raises ScratchpadContentError instead of AttributeError.
    with pytest.raises(scratchpad.ScratchpadContentError):
        scratchpad.check_scratchpad_write(pad / "new.txt", pad, "scratchpad://new.txt", size=600)


def test_disk_pressure_walk_tree_works_without_st_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tree = tmp_path / "worktree"
    (tree / "sub").mkdir(parents=True)
    (tree / "root.txt").write_bytes(b"x" * 250)
    (tree / "sub" / "leaf.txt").write_bytes(b"y" * 150)

    monkeypatch.setattr(disk_pressure.os, "scandir", _NoBlocksScandir)
    walk = disk_pressure.walk_allocated(str(tree), max_entries=1000)
    assert walk.error == ""
    assert walk.truncated is False
    # Two files (250 + 150) + one directory (0 bytes without st_blocks).
    assert walk.allocated_bytes == 400
    assert walk.entries == 3


def test_scratchpad_audit_works_without_st_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pad = tmp_path / "sessions" / "sess1" / "scratchpad"
    (pad / "nested").mkdir(parents=True)
    (pad / "one.txt").write_bytes(b"1" * 120)
    (pad / "nested" / "two.txt").write_bytes(b"2" * 80)

    # Exercise `_Walk.count` directly with Windows-like stat + hardlink dedupe.
    walk = scratchpad_audit._Walk()
    hardlink = SimpleNamespace(
        st_mode=stat.S_IFREG | 0o644, st_size=512, st_nlink=2, st_dev=1, st_ino=99
    )
    assert walk.count(hardlink) == 512  # type: ignore[arg-type]
    assert walk.count(hardlink) == 0  # type: ignore[arg-type]

    monkeypatch.setattr(scratchpad_audit.os, "scandir", _NoBlocksScandir)
    report = scratchpad_audit._audit_pad(
        pad, session="sess1", origin="operator", user_visible=True, cap=10_000
    )
    assert report.bytes == 200
    assert report.truncated is False


def test_no_raw_st_blocks_access_remains_outside_helper() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    package_root = repo_root / "local_operator"
    offenders: list[str] = []
    for path in sorted(package_root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "st_blocks":
                offenders.append(f"{path.relative_to(repo_root)}:{node.lineno}")
    assert offenders == [], f"bare .st_blocks attribute accesses remain: {offenders}"


# ---------------------------------------------------------------------------
# 2. guardrails/classify.py without O_NOFOLLOW / O_DIRECTORY
# ---------------------------------------------------------------------------


def test_classify_next_env_helpers_fail_closed_without_posix_open_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    flags = {"O_NOFOLLOW", "O_DIRECTORY", "O_NONBLOCK"}
    portable_os = SimpleNamespace(**{k: v for k, v in vars(os).items() if k not in flags})
    monkeypatch.setattr(classify, "os", portable_os)

    assert classify._next_env_witness(str(tmp_path)) is None

    st = tmp_path.stat()
    stamp = (st.st_dev, st.st_ino, st.st_mode, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    assert (
        classify._next_env_untracked_on_disk(str(tmp_path), (stamp, stamp), {b"next-env.d.ts"})
        is False
    )


def test_classify_next_env_native_windows_never_raises(tmp_path: Path) -> None:
    """Native check (no monkeypatching of ``classify.os``)."""
    st = tmp_path.stat()
    stamp = (st.st_dev, st.st_ino, st.st_mode, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    result = classify._next_env_untracked_on_disk(str(tmp_path), (stamp, stamp), {b"next-env.d.ts"})
    if sys.platform == "win32":
        assert result is False
    else:
        assert isinstance(result, bool)


@pytest.mark.skipif(
    not (hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_DIRECTORY")),
    reason="dir_fd opens are POSIX-only; Windows takes the early return instead",
)
def test_classify_next_env_witness_tolerates_missing_o_nonblock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#5782: O_NONBLOCK is getattr-guarded like every other flag in the function.

    On Windows O_NOFOLLOW/O_DIRECTORY are absent so the early return hides the
    bare flag today; a host that has those two without O_NONBLOCK must still
    read the bounded declaration instead of raising AttributeError at os.open.
    """
    (tmp_path / "next-env.d.ts").write_bytes(classify._NEXT_ENV_LF)
    portable_os = SimpleNamespace(**{k: v for k, v in vars(os).items() if k != "O_NONBLOCK"})
    monkeypatch.setattr(classify, "os", portable_os)

    witness = classify._next_env_witness(str(tmp_path))

    assert witness is not None


def test_cleanup_noreplace_rename_skips_cdll_none_on_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#5783 sweep: cleanup's no-replace rename never calls CDLL(None) on Windows."""
    import ctypes

    from local_operator.session import cleanup

    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("ctypes.CDLL must not be called on win32")

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "CDLL", refuse)

    assert cleanup._noreplace_rename_call() is None


def test_cleanup_noreplace_rename_treats_cdll_type_error_as_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ctypes

    from local_operator.session import cleanup

    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise TypeError("argument of type 'NoneType' is not iterable")

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(ctypes, "CDLL", refuse)

    assert cleanup._noreplace_rename_call() is None


# ---------------------------------------------------------------------------
# 3. Legacy WSL bash detection, shell resolution, and stdin transport
# ---------------------------------------------------------------------------


def test_is_legacy_wsl_bash_matches_windows_launchers_only_on_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Always False on POSIX regardless of path spelling.
    monkeypatch.setattr(procstate, "_PLATFORM", "darwin")
    assert builtin._is_legacy_wsl_bash(r"C:\Windows\System32\bash.exe") is False

    monkeypatch.setattr(procstate, "_PLATFORM", "win32")
    monkeypatch.delenv("SYSTEMROOT", raising=False)
    monkeypatch.setenv("SystemRoot", r"D:\WinNT")
    monkeypatch.delenv("windir", raising=False)
    monkeypatch.setenv("WINDIR", r"E:\WindowsAlt")

    positive = [
        r"C:\Windows\System32\bash.exe",
        r"c:\windows\system32\BASH.EXE",
        "C:/Windows/System32/bash.exe",
        r"C:\Windows\SysWOW64\bash.exe",
        r"C:\Windows\Sysnative\bash.exe",
        r"C:\Windows\System32\..\System32\bash.exe",
        r"\\?\C:\Windows\System32\bash.exe",
        r"D:\WinNT\System32\bash.exe",
        r"E:\WindowsAlt\SysWOW64\bash.exe",
        r"C:\Users\alice\AppData\Local\Microsoft\WindowsApps\bash.exe",
        "C:/Users/alice/AppData/Local/Microsoft/WindowsApps/bash.exe",
    ]
    for candidate in positive:
        assert builtin._is_legacy_wsl_bash(candidate) is True, candidate

    negative = [
        "",
        "   ",
        r"C:\Program Files\Git\bin\bash.exe",
        r"C:\msys64\usr\bin\bash.exe",
        r"C:\Windows\System32\cmd.exe",
        "/usr/bin/bash",
    ]
    for candidate in negative:
        assert builtin._is_legacy_wsl_bash(candidate) is False, candidate

    # Bare command name resolves via shutil.which.
    monkeypatch.setattr(
        builtin.shutil,
        "which",
        lambda name, *args, **kwargs: r"C:\Windows\System32\bash.exe",
    )
    assert builtin._is_legacy_wsl_bash("bash") is True
    assert builtin._is_legacy_wsl_bash("bash.exe") is True

    monkeypatch.setattr(
        builtin.shutil,
        "which",
        lambda name, *args, **kwargs: r"C:\Program Files\Git\bin\bash.exe",
    )
    assert builtin._is_legacy_wsl_bash("bash") is False

    monkeypatch.setattr(builtin.shutil, "which", lambda name, *args, **kwargs: None)
    assert builtin._is_legacy_wsl_bash("bash") is False


def test_resolve_bash_shell_windows_precedence_and_wsl_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(procstate, "_PLATFORM", "win32")
    monkeypatch.setenv("SystemRoot", r"C:\Windows")
    monkeypatch.delenv("ProgramFiles", raising=False)
    monkeypatch.delenv("ProgramFiles(x86)", raising=False)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)

    wsl_bash = r"C:\Windows\System32\bash.exe"
    custom_path_bash = r"C:\msys64\usr\bin\bash.exe"

    # Explicit config ALWAYS wins, even when pointing at legacy WSL bash.exe.
    assert builtin.resolve_bash_shell(wsl_bash) == wsl_bash
    assert builtin.resolve_bash_shell(f"  {custom_path_bash}  ") == custom_path_bash

    # 1. Non-WSL bash first on PATH -> returned immediately.
    monkeypatch.setattr(builtin.shutil, "which", lambda name, *a, **kw: custom_path_bash)
    assert builtin.resolve_bash_shell(None) == custom_path_bash

    # 2. WSL bash first on PATH, non-WSL bash later on PATH -> skips WSL.
    monkeypatch.setenv("PATH", r"C:\Windows\System32;C:\msys64\usr\bin")

    def _which_later_path(name: str, *args: object, path: str | None = None, **kwargs: object):
        if path is None:
            return wsl_bash
        if path == r"C:\Windows\System32":
            return wsl_bash
        if path == r"C:\msys64\usr\bin":
            return custom_path_bash
        return None

    monkeypatch.setattr(builtin.shutil, "which", _which_later_path)
    assert builtin.resolve_bash_shell(None) == custom_path_bash

    # 3. WSL bash first on PATH, no other bash on PATH, Git for Windows on disk -> Git Bash wins.
    pf = tmp_path / "ProgramFiles"
    git_bash = pf / "Git" / "bin" / "bash.exe"
    git_bash.parent.mkdir(parents=True)
    git_bash.write_text("", encoding="utf-8")
    monkeypatch.setenv("ProgramFiles", str(pf))
    monkeypatch.setenv("PATH", r"C:\Windows\System32;C:\Program Files\Git\cmd")
    monkeypatch.setattr(
        builtin.shutil,
        "which",
        lambda name, *a, path=None, **kw: (
            wsl_bash if path in (None, r"C:\Windows\System32") else None
        ),
    )
    assert builtin.resolve_bash_shell(None) == str(git_bash)

    # 4. WSL-only host (no Git for Windows, no other bash on PATH) -> falls back to WSL bash.exe.
    monkeypatch.delenv("ProgramFiles", raising=False)
    assert builtin.resolve_bash_shell(None) == wsl_bash

    # 5. No bash anywhere -> POSIX sentinel (refused by execute_bash with WINDOWS_NO_BASH_MESSAGE).
    monkeypatch.setattr(builtin.shutil, "which", lambda name, *a, **kw: None)
    assert builtin.resolve_bash_shell(None) == builtin.BASH_SHELL_FALLBACK

    # Single-entry Windows PATH values (backslash or drive prefix) stay intact
    # even on POSIX hosts instead of splitting at `:`.
    assert builtin._split_windows_path(r"C:\Windows\System32") == [r"C:\Windows\System32"]
    assert builtin._split_windows_path("C:/Windows/System32") == ["C:/Windows/System32"]
    assert builtin._split_windows_path(r'"C:\Program Files\Git\bin";C:\msys64\usr\bin') == [
        r"C:\Program Files\Git\bin",
        r"C:\msys64\usr\bin",
    ]


@pytest.mark.asyncio
async def test_execute_bash_uses_stdin_transport_for_wsl_bash_and_leaves_non_wsl_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_dir = tmp_path / "cfg"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg_dir))
    shell_env.reset_policy_cache()
    monkeypatch.setattr(procstate, "_PLATFORM", "win32")

    real_bash = _find_host_bash()
    assert real_bash is not None, "test host needs a real bash interpreter"

    wsl_path = r"C:\Windows\System32\bash.exe"
    monkeypatch.setattr(builtin, "_configured_bash_shell", lambda: wsl_path)
    monkeypatch.setattr(builtin, "detached_popen_kwargs", lambda: {})

    captured: list[dict[str, Any]] = []
    real_exec = asyncio.create_subprocess_exec

    async def _intercept_exec(*argv: str, **kwargs: Any) -> asyncio.subprocess.Process:
        captured.append({"argv": list(argv), "kwargs": dict(kwargs)})
        # Redirect the synthetic Windows System32\bash.exe to the host's real bash
        # while forwarding `-s`, stdin PIPE, stdout/stderr, cwd, and env verbatim.
        redirected = (real_bash, *argv[1:]) if argv and argv[0] == wsl_path else argv
        return await real_exec(*redirected, **kwargs)

    monkeypatch.setattr(builtin.asyncio, "create_subprocess_exec", _intercept_exec)

    bash_tool = builtin.build_bash_tool()
    ctx = ToolContext(cwd=str(tmp_path), session_id="wsl-stdin-test")
    command = (
        "NAME=world; set -- alpha beta; "
        'printf "%s|%s|%s|%s\\n" "$NAME" "$*" "$(echo sub)" "`echo tick`"'
    )
    result = await bash_tool.execute("t1", {"command": command}, None, None, ctx)
    assert result.is_error is False
    assert "exit code: 0" in result.text
    assert "world|alpha beta|sub|tick" in result.text
    assert len(captured) == 1
    assert captured[0]["argv"] == [wsl_path, "-s"]
    assert captured[0]["kwargs"].get("stdin") == asyncio.subprocess.PIPE

    # Early-exiting command must not fail with BrokenPipeError or leak stdin_task.
    large_early_exit = "exit 0\n" + ("# padding line to fill pipe buffer\n" * 4000)
    early = await bash_tool.execute("t2", {"command": large_early_exit}, None, None, ctx)
    assert early.is_error is False
    assert "exit code: 0" in early.text

    # Non-WSL bash gets a constant `-c`, the script in the environment, and NO stdin=PIPE.
    captured.clear()
    monkeypatch.setattr(builtin, "_configured_bash_shell", lambda: real_bash)
    non_wsl = await bash_tool.execute("t3", {"command": "printf ok"}, None, None, ctx)
    assert non_wsl.is_error is False
    assert "ok" in non_wsl.text
    assert len(captured) == 1
    argv, script_env = builtin.bash_launch(real_bash, "printf ok")
    assert script_env[builtin.BASH_SCRIPT_ENV] == "printf ok"
    assert captured[0]["argv"] == argv
    assert captured[0]["kwargs"]["env"].items() >= script_env.items()
    assert "stdin" not in captured[0]["kwargs"]


@pytest.mark.asyncio
async def test_execute_bash_wsl_stdin_cleanup_on_abort_timeout_and_background(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_dir = tmp_path / "cfg"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg_dir))
    shell_env.reset_policy_cache()
    monkeypatch.setattr(procstate, "_PLATFORM", "win32")

    real_bash = _find_host_bash()
    assert real_bash is not None

    wsl_path = r"C:\Windows\System32\bash.exe"
    monkeypatch.setattr(builtin, "_configured_bash_shell", lambda: wsl_path)
    monkeypatch.setattr(builtin, "detached_popen_kwargs", lambda: {})

    real_exec = asyncio.create_subprocess_exec

    async def _intercept_exec(*argv: str, **kwargs: Any) -> asyncio.subprocess.Process:
        redirected = (real_bash, *argv[1:]) if argv and argv[0] == wsl_path else argv
        return await real_exec(*redirected, **kwargs)

    monkeypatch.setattr(builtin.asyncio, "create_subprocess_exec", _intercept_exec)

    # Background job path with WSL stdin transport runs and completes cleanly.
    done_event = asyncio.Event()
    delivered: list[str] = []

    def _on_complete(_jid: str, text: str, _job: object) -> None:
        delivered.append(text)
        done_event.set()

    jobs = AsyncJobManager(on_job_complete=_on_complete)
    bash_tool = builtin.build_bash_tool()
    ctx = ToolContext(cwd=str(tmp_path), session_id="wsl-bg-test", jobs=jobs)
    try:
        bg_result = await bash_tool.execute(
            "t-bg",
            {"command": 'VAL=detached; printf "%s\\n" "$VAL"', "background": True},
            None,
            None,
            ctx,
        )
        assert bg_result.is_error is False
        assert bg_result.details is not None
        job_id = str(bg_result.details["job_id"])
        await asyncio.wait_for(done_event.wait(), timeout=15.0)
        settled = jobs.get(job_id)
        assert settled is not None
        assert any("detached" in t for t in delivered)

        # Abort mid-run tears down stdin_task cleanly.
        signal = AbortSignal()

        async def _abort_soon() -> None:
            await asyncio.sleep(0.15)
            signal.abort("user cancelled")

        aborter = asyncio.create_task(_abort_soon())
        try:
            abort_result = await bash_tool.execute(
                "t-abort",
                {"command": "sleep 10"},
                signal,
                None,
                ctx,
            )
        finally:
            await aborter
        assert abort_result.is_error is True
        assert "aborted" in abort_result.text

        # Timeout tears down stdin_task cleanly.
        timeout_result = await bash_tool.execute(
            "t-timeout",
            {"command": "sleep 10", "timeout": 1},
            None,
            None,
            ctx,
        )
        assert "TIMEOUT" in timeout_result.text
    finally:
        await jobs.dispose()

    # No lingering `_feed_stdin` tasks remain on the loop.
    pending_stdin = [
        task
        for task in asyncio.all_tasks()
        if not task.done() and "_feed_stdin" in repr(task.get_coro())
    ]
    assert pending_stdin == []


# ---------------------------------------------------------------------------
# 4. WSL lop POSIX shim and WSLENV propagation
# ---------------------------------------------------------------------------


def test_wsl_lop_shim_stages_lf_wrapper_with_escaping_and_guards_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Target path containing BOTH a space and a single quote.
    win_bin = tmp_path / "O'Brien Tools" / "bin"
    win_bin.mkdir(parents=True)
    lop_exe = win_bin / "lop.exe"
    lop_exe.write_bytes(b'#!/bin/sh\necho fallback "$@"\n')
    lop_exe.chmod(0o755)

    scratch = tmp_path / "scratch"
    scratch.mkdir()

    monkeypatch.setattr(builtin.shutil, "which", lambda name, *a, **kw: str(lop_exe))
    injected = builtin.own_launcher_path_injection(
        scratch, parent_path=str(win_bin), wsl_shell=True
    )
    assert "PATH" in injected
    shim_dir = Path(injected["PATH"].split(os.pathsep)[0])
    assert shim_dir == scratch / "bin"

    wrapper = shim_dir / "lop"
    raw = wrapper.read_bytes()
    assert b"\r\n" not in raw, "WSL shim must use strict LF line endings"
    text = raw.decode("utf-8")
    assert text.startswith("#!/bin/sh\n")
    assert "wslpath -u '" in text
    assert "O'\\''Brien Tools" in text
    assert 'exec "$(dirname "$0")/lop.exe" "$@"' in text

    # Idempotent: calling again with unchanged target does not rewrite the file.
    before_stat = wrapper.stat()
    injected_again = builtin.own_launcher_path_injection(
        scratch, parent_path=str(win_bin), wsl_shell=True
    )
    assert injected_again["PATH"].split(os.pathsep)[0] == str(shim_dir)
    assert wrapper.stat().st_ino == before_stat.st_ino

    # Updating the target path atomically updates the wrapper bytes.
    alt_bin = tmp_path / "alt"
    alt_bin.mkdir()
    alt_exe = alt_bin / "lop.exe"
    alt_exe.write_bytes(b"#!/bin/sh\necho alt\n")
    alt_exe.chmod(0o755)
    monkeypatch.setattr(builtin.shutil, "which", lambda name, *a, **kw: str(alt_exe))
    builtin.own_launcher_path_injection(scratch, parent_path=str(alt_bin), wsl_shell=True)
    assert str(alt_exe) in wrapper.read_text(encoding="utf-8")

    # On POSIX, actually execute the generated `/bin/sh` wrapper both WITH a fake
    # `wslpath` and WITHOUT `wslpath` (fallback branch).
    if sys.platform != "win32":
        probe_target = tmp_path / "O'Brien Target" / "lop.exe"
        probe_target.parent.mkdir(parents=True)
        probe_target.write_text('#!/bin/sh\nprintf "ARGS:%s|%s\\n" "$1" "$2"\n', encoding="utf-8")
        probe_target.chmod(0o755)
        monkeypatch.setattr(builtin.shutil, "which", lambda name, *a, **kw: str(probe_target))
        builtin.own_launcher_path_injection(
            scratch, parent_path=str(probe_target.parent), wsl_shell=True
        )

        # (a) With fake `wslpath -u` echoing its argument back verbatim.
        fake_wsl = tmp_path / "fake-wsl"
        fake_wsl.mkdir()
        wslpath_bin = fake_wsl / "wslpath"
        wslpath_bin.write_text('#!/bin/sh\nprintf "%s\\n" "$2"\n', encoding="utf-8")
        wslpath_bin.chmod(0o755)
        env_with_wslpath = {
            **os.environ,
            "PATH": os.pathsep.join([str(fake_wsl), "/bin", "/usr/bin"]),
        }
        out_wslpath = subprocess.run(
            [str(wrapper), "secret get", "MY KEY"],
            env=env_with_wslpath,
            capture_output=True,
            text=True,
            check=True,
        )
        assert out_wslpath.stdout.strip() == "ARGS:secret get|MY KEY"

        # (b) Empty-output `wslpath` falls back to `$(dirname "$0")/lop.exe`
        # instead of attempting `exec "" "$@"`.
        empty_wsl = tmp_path / "empty-wsl"
        empty_wsl.mkdir()
        empty_wslpath = empty_wsl / "wslpath"
        empty_wslpath.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        empty_wslpath.chmod(0o755)
        fallback_bin = shim_dir / "lop.exe"
        fallback_bin.unlink()
        fallback_bin.write_text('#!/bin/sh\nprintf "FALLBACK:%s\\n" "$1"\n', encoding="utf-8")
        fallback_bin.chmod(0o755)
        env_empty_wslpath = {
            **os.environ,
            "PATH": os.pathsep.join([str(empty_wsl), "/bin", "/usr/bin"]),
        }
        out_empty = subprocess.run(
            [str(wrapper), "empty target"],
            env=env_empty_wslpath,
            capture_output=True,
            text=True,
            check=True,
        )
        assert out_empty.stdout.strip() == "FALLBACK:empty target"

        # (c) Without `wslpath`, falls back to `$(dirname "$0")/lop.exe`.
        env_no_wslpath = {**os.environ, "PATH": "/bin:/usr/bin"}
        out_fallback = subprocess.run(
            [str(wrapper), "hello world"],
            env=env_no_wslpath,
            capture_output=True,
            text=True,
            check=True,
        )
        assert out_fallback.stdout.strip() == "FALLBACK:hello world"

    # `.cmd` / `.bat` shims cannot be exec'd directly by WSL binfmt_misc and must
    # delegate through `cmd.exe /c` with the original Windows path (and fallback).
    cmd_scratch = tmp_path / "cmd-scratch"
    cmd_scratch.mkdir()
    cmd_dir = tmp_path / "O'Brien Cmd"
    cmd_dir.mkdir()
    lop_cmd = cmd_dir / "lop.cmd"
    lop_cmd.write_text("@echo off\r\n", encoding="utf-8")
    monkeypatch.setattr(builtin.shutil, "which", lambda name, *a, **kw: str(lop_cmd))
    builtin.own_launcher_path_injection(cmd_scratch, parent_path=str(cmd_dir), wsl_shell=True)
    cmd_wrapper = cmd_scratch / "bin" / "lop"
    cmd_raw = cmd_wrapper.read_bytes()
    assert b"\r\n" not in cmd_raw
    cmd_text = cmd_raw.decode("utf-8")
    assert "exec cmd.exe /c '" in cmd_text
    assert "O'\\''Brien Cmd" in cmd_text
    assert 'exec "$target" "$@"' not in cmd_text
    assert "wslpath -w" in cmd_text
    if sys.platform != "win32":
        fake_cmd_dir = tmp_path / "fake-cmd"
        fake_cmd_dir.mkdir()
        fake_cmd = fake_cmd_dir / "cmd.exe"
        fake_cmd.write_text(
            '#!/bin/sh\nprintf "CMD:%s|%s|%s\\n" "$1" "$2" "$3"\n',
            encoding="utf-8",
        )
        fake_cmd.chmod(0o755)
        # Primary branch when `wslpath -u` succeeds -> original Windows path passed to cmd.exe /c.
        out_cmd_primary = subprocess.run(
            [str(cmd_wrapper), "--version"],
            env={
                **os.environ,
                "PATH": os.pathsep.join([str(fake_cmd_dir), str(fake_wsl), "/bin", "/usr/bin"]),
            },
            capture_output=True,
            text=True,
            check=True,
        )
        assert out_cmd_primary.stdout.strip() == f"CMD:/c|{lop_cmd}|--version"
        # Empty-output `wslpath` falls back to staged sibling via cmd.exe /c.
        out_cmd_fallback = subprocess.run(
            [str(cmd_wrapper), "--version"],
            env={
                **os.environ,
                "PATH": os.pathsep.join([str(fake_cmd_dir), str(empty_wsl), "/bin", "/usr/bin"]),
            },
            capture_output=True,
            text=True,
            check=True,
        )
        cmd_bin = cmd_scratch / "bin"
        assert out_cmd_fallback.stdout.strip() == f"CMD:/c|{cmd_bin / 'lop.cmd'}|--version"


def test_wsl_lop_shim_skips_when_already_reachable_or_blocked_by_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    # 1. Non-Windows extension already on PATH -> already reachable in WSL.
    posix_lop = tmp_path / "posix" / "lop"
    posix_lop.parent.mkdir()
    posix_lop.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setattr(builtin.shutil, "which", lambda name, *a, **kw: str(posix_lop))
    assert (
        builtin.own_launcher_path_injection(
            scratch, parent_path=str(posix_lop.parent), wsl_shell=True
        )
        == {}
    )

    # 2. Sibling regular file named `lop` next to `lop.exe` -> already reachable.
    both_dir = tmp_path / "both"
    both_dir.mkdir()
    both_exe = both_dir / "lop.exe"
    both_exe.write_bytes(b"exe")
    (both_dir / "lop").write_bytes(b"#!/bin/sh\n")
    monkeypatch.setattr(builtin.shutil, "which", lambda name, *a, **kw: str(both_exe))
    assert (
        builtin.own_launcher_path_injection(scratch, parent_path=str(both_dir), wsl_shell=True)
        == {}
    )

    # 3. Fallback to sys.executable's sibling `lop.exe` when not on PATH.
    venv_scripts = tmp_path / "venv" / "Scripts"
    venv_scripts.mkdir(parents=True)
    venv_lop = venv_scripts / "lop.exe"
    venv_lop.write_bytes(b"venv-lop")
    monkeypatch.setattr(sys, "executable", str(venv_scripts / "python.exe"))
    monkeypatch.setattr(builtin.shutil, "which", lambda name, *a, **kw: None)
    injected = builtin.own_launcher_path_injection(scratch, parent_path="", wsl_shell=True)
    assert injected == {"PATH": str(scratch / "bin")}
    assert str(venv_lop) in (scratch / "bin" / "lop").read_text(encoding="utf-8")

    # 4. Real directory at `<scratchpad>/bin/lop` is never replaced or removed.
    blocked_scratch = tmp_path / "blocked"
    blocker = blocked_scratch / "bin" / "lop"
    blocker.mkdir(parents=True)
    (blocker / "keep.txt").write_text("do not delete", encoding="utf-8")
    assert (
        builtin.own_launcher_path_injection(blocked_scratch, parent_path="", wsl_shell=True) == {}
    )
    assert blocker.is_dir() and not blocker.is_symlink()
    assert (blocker / "keep.txt").read_text(encoding="utf-8") == "do not delete"


def test_wsl_env_injection_merges_and_filters_to_present_keys() -> None:
    env = {
        CONFIG_DIR_ENV: r"C:\Users\alice\.local-operator",
        scratchpad.SCRATCHPAD_PATH_ENV: r"C:\Users\alice\.local-operator\sessions\s1\scratchpad",
        SESSION_ID_ENV: "s1",
        AGENT_SHELL_ENV: "1",
        MAY_DELEGATE_ENV: "1",
        "API_TOKEN": "tok-123",
        "WSLENV": f"GOPATH/p:{SESSION_ID_ENV}/u",
    }
    res = builtin._wsl_env_injection(env, extra_keys=("API_TOKEN", "ABSENT_SECRET"))
    assert res == {
        "WSLENV": (
            f"GOPATH/p:{SESSION_ID_ENV}/u:"
            f"{CONFIG_DIR_ENV}/p:{scratchpad.SCRATCHPAD_PATH_ENV}/p:"
            f"{AGENT_SHELL_ENV}:{MAY_DELEGATE_ENV}:API_TOKEN"
        )
    }

    # Nothing present -> empty dict.
    assert builtin._wsl_env_injection({}) == {}

    # Already covered -> empty dict (no duplicate entries).
    already = {CONFIG_DIR_ENV: r"C:\cfg", "WSLENV": f"{CONFIG_DIR_ENV}/p"}
    assert builtin._wsl_env_injection(already) == {}


@pytest.mark.asyncio
async def test_execute_bash_wsl_env_and_shim_respect_shell_env_exclusions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_dir = tmp_path / "cfg"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg_dir))
    monkeypatch.setattr(procstate, "_PLATFORM", "win32")

    venv_scripts = tmp_path / "venv" / "Scripts"
    venv_scripts.mkdir(parents=True)
    (venv_scripts / "lop.exe").write_bytes(b"exe")
    monkeypatch.setattr(sys, "executable", str(venv_scripts / "python.exe"))

    real_bash = _find_host_bash()
    assert real_bash is not None

    wsl_path = r"C:\Windows\System32\bash.exe"
    monkeypatch.setattr(builtin, "_configured_bash_shell", lambda: wsl_path)
    monkeypatch.setattr(builtin, "detached_popen_kwargs", lambda: {})
    monkeypatch.setattr(
        builtin.shutil,
        "which",
        lambda name, *a, **kw: wsl_path if name == "bash" else None,
    )

    real_exec = asyncio.create_subprocess_exec
    seen_envs: list[dict[str, str]] = []

    async def _capture_exec(*argv: str, **kwargs: Any) -> asyncio.subprocess.Process:
        seen_envs.append(dict(kwargs.get("env") or {}))
        redirected = (real_bash, *argv[1:]) if argv and argv[0] == wsl_path else argv
        return await real_exec(*redirected, **kwargs)

    monkeypatch.setattr(builtin.asyncio, "create_subprocess_exec", _capture_exec)

    # Normal inherit policy: WSLENV includes path vars, session vars, and present credentials,
    # and PATH includes `<scratchpad>/bin` with the LF `lop` wrapper.
    shell_env.reset_policy_cache()
    monkeypatch.setattr(
        shell_env,
        "load_policy",
        lambda: shell_env.ShellEnvironmentPolicy(
            mode=shell_env.MODE_INHERIT,
            inherit=(),
            exclude=frozenset({"DROPPED_CRED"}),
        ),
    )

    async def _fake_github_env(_ctx: object, _notes: list[str]) -> dict[str, str]:
        return {"GH_TOKEN": "ghs_borrowed_test_token"}

    monkeypatch.setattr(builtin, "_github_git_injections", _fake_github_env)
    bash_tool = builtin.build_bash_tool()
    store = VariableStore(cwd=str(tmp_path))
    store.store_credential("KEPT_CRED", "v1")
    store.store_credential("DROPPED_CRED", "v2")
    pad_root = cfg_dir / "sessions" / "wsl-env-test" / "scratchpad"
    ctx = ToolContext(
        cwd=str(tmp_path),
        session_id="wsl-env-test",
        scratchpad_dir=str(pad_root),
        variables=store,
    )
    res = await bash_tool.execute("t-env-1", {"command": "printf ok"}, None, None, ctx)
    assert res.is_error is False
    env1 = seen_envs[-1]
    wslenv_parts = env1["WSLENV"].split(":")
    assert f"{CONFIG_DIR_ENV}/p" in wslenv_parts
    assert f"{scratchpad.SCRATCHPAD_PATH_ENV}/p" in wslenv_parts
    assert SESSION_ID_ENV in wslenv_parts
    assert AGENT_SHELL_ENV in wslenv_parts
    assert "KEPT_CRED" in wslenv_parts
    assert "GH_TOKEN" in wslenv_parts
    assert "DROPPED_CRED" not in wslenv_parts
    pad_bin = str(cfg_dir / "sessions" / "wsl-env-test" / "scratchpad" / "bin")
    assert env1["PATH"].split(os.pathsep)[0] == pad_bin
    assert (Path(pad_bin) / "lop").is_file()
    assert b"\r\n" not in (Path(pad_bin) / "lop").read_bytes()

    # Policy excluding WSLENV and PATH: neither is injected back after policy filtering.
    monkeypatch.setattr(
        shell_env,
        "load_policy",
        lambda: shell_env.ShellEnvironmentPolicy(
            mode=shell_env.MODE_INHERIT,
            inherit=(),
            exclude=frozenset({"WSLENV", "PATH"}),
        ),
    )
    res2 = await bash_tool.execute("t-env-2", {"command": "printf ok"}, None, None, ctx)
    assert res2.is_error is False
    env2 = seen_envs[-1]
    assert "WSLENV" not in env2
    assert "PATH" not in env2

    # Fail-closed ordering preserved: malformed config.yml still resolves strict
    # allowlist policy BEFORE `_configured_bash_shell` touches ConfigManager.
    bad_cfg = tmp_path / "bad-cfg"
    bad_cfg.mkdir()
    (bad_cfg / "config.yml").write_text(":::malformed: [yaml\n", encoding="utf-8")
    monkeypatch.undo()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(bad_cfg))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-leak")
    shell_env.reset_policy_cache()
    monkeypatch.setattr(procstate, "_PLATFORM", "win32")
    monkeypatch.setattr(builtin, "detached_popen_kwargs", lambda: {})
    monkeypatch.setattr(
        builtin.shutil,
        "which",
        lambda name, *a, **kw: wsl_path if name == "bash" else None,
    )
    monkeypatch.delenv("ProgramFiles", raising=False)
    monkeypatch.delenv("ProgramFiles(x86)", raising=False)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.setattr(builtin.asyncio, "create_subprocess_exec", _capture_exec)
    bad_ctx = ToolContext(cwd=str(tmp_path), session_id="wsl-bad-cfg")
    res3 = await bash_tool.execute("t-env-3", {"command": "printf ok"}, None, None, bad_ctx)
    assert res3.is_error is False
    env3 = seen_envs[-1]
    assert "OPENAI_API_KEY" not in env3
    assert "OPENAI_API_KEY" not in env3.get("WSLENV", "")


def test_config_list_survives_cp1252_stdout_and_preserves_utf8_borders(tmp_path: Path) -> None:
    """``lop config list`` degrades box-drawing and non-cp1252 glyphs cleanly on cp1252."""
    home = tmp_path / "home"
    cfg = tmp_path / "cfg"
    home.mkdir()
    cfg.mkdir()
    # Include an unrecognised setting with non-cp1252 glyphs to prove both
    # border fallback and arbitrary value/description encoding safety.
    (cfg / "config.yml").write_text(
        'values:\n  custom_glyph_note: "arrow → snowman ☃"\n',
        encoding="utf-8",
    )
    base_env = {
        **os.environ,
        "HOME": str(home),
        "USERPROFILE": str(home),
        "LOCAL_OPERATOR_CONFIG_DIR": str(cfg),
    }
    base_env.pop("PYTHONUTF8", None)

    cp1252_proc = subprocess.run(
        [sys.executable, "-m", "local_operator", "config", "list"],
        env={**base_env, "PYTHONIOENCODING": "cp1252"},
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert cp1252_proc.returncode == 0, cp1252_proc.stderr.decode("cp1252", errors="replace")
    cp1252_out = cp1252_proc.stdout.decode("cp1252")
    assert "+- " in cp1252_out
    assert "| bash.shell:" in cp1252_out
    assert "| custom_glyph_note:" in cp1252_out
    assert "+---" in cp1252_out
    assert "╭" not in cp1252_out
    assert "╰" not in cp1252_out

    utf8_proc = subprocess.run(
        [sys.executable, "-m", "local_operator", "config", "list"],
        env={**base_env, "PYTHONIOENCODING": "utf-8"},
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert utf8_proc.returncode == 0, utf8_proc.stderr.decode("utf-8", errors="replace")
    utf8_out = utf8_proc.stdout.decode("utf-8")
    assert "╭─ " in utf8_out
    assert "│ bash.shell:" in utf8_out
    assert "╰───" in utf8_out


def test_chatgpt_adapter_without_posix_open_flags_absent_and_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ChatGPTAdapter never raises AttributeError when O_DIRECTORY/O_NOFOLLOW are absent."""
    from local_operator.harness_import.sources import chatgpt

    cfg_absent = tmp_path / "cfg-absent"
    cfg_absent.mkdir()

    cfg_present = tmp_path / "cfg-present"
    present = chatgpt.ChatGPTAdapter(cfg_present)
    present.root.mkdir(parents=True)
    (present.root / "conversations.json").write_text("[]", encoding="utf-8")

    with monkeypatch.context() as patch:
        patch.delattr(os, "O_DIRECTORY", raising=False)
        patch.delattr(os, "O_NOFOLLOW", raising=False)

        # Missing inbox: probe()/detect()/scan() cleanly report absence with no warnings.
        absent = chatgpt.ChatGPTAdapter(cfg_absent)
        assert absent.probe().detected is False
        absent_scan = absent.scan(snapshot_ids=set())
        assert absent_scan.info.detected is False
        assert absent_scan.sessions == []
        assert absent_scan.warnings == []
        assert absent_scan.info.availability == "full"
        assert absent.detect().detected is False

        # Present inbox: fails closed cleanly with archive_unreadable (no AttributeError).
        present_scan = present.scan(snapshot_ids=set())
        assert present_scan.info.detected is True
        assert present_scan.sessions == []
        assert present_scan.info.availability == "unsupported"
        assert [w.code for w in present_scan.warnings] == ["archive_unreadable"]
        present_detect = present.detect()
        assert present_detect.detected is True
        assert present_detect.session_count == 0
        assert present_detect.availability == "unsupported"
        # Matching opencode/grokbot: probe() propagates OSError rather than claiming absence.
        with pytest.raises(OSError):
            present.probe()
