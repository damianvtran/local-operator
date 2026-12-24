"""Gen 21A tests: 3-layer Read-Only ``eval`` + Perception & Scratchpad Hygiene.

Covers:
- Slice 21A: 3-layer cross-platform read-only ``eval`` (Linux Landlock LSM,
  macOS Seatbelt ``ShellWriteConfinement``, universal PEP 578 ``sys.addaudithook``),
  registry isolation / eviction priority / marker-free cleanup, ``run_readonly_eval_script``,
  real CPython 3.10.20 live worker verification, and ``build_eval_tool()`` compatibility.
- Slice 21B: ``EVAL_OUTPUT_LIMIT_CHARS`` (8 KiB) vs ``BASH_OUTPUT_LIMIT_CHARS`` (4 KiB),
  restored ``show_image()`` resolution (1024px / 1280px + per-tool default override),
  and ``UNCOMMITTED_SCRATCHPAD_DELIVERABLE`` bare-name FP fix.
"""

from __future__ import annotations

import base64
import ctypes
import io
import os
import shutil
import sqlite3
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from PIL import Image

from local_operator.harness.artifact_integrity import (
    _scratch_match_kind,
    check_uncommitted_scratchpad_deliverables,
)
from local_operator.harness.types import ImageContent, ToolContext
from local_operator.imaging import IMAGE_INGEST_MAX_EDGE
from local_operator.tools import builtin, confinement
from local_operator.tools import eval as eval_tool
from local_operator.tools import eval_worker


def _make_photo_png(width: int, height: int) -> bytes:
    """Create a deterministic RGB PNG with varied pixels."""
    img = Image.new("RGB", (width, height))
    pixels = img.load()
    assert pixels is not None
    for y in range(0, height, 4):
        for x in range(0, width, 4):
            color = ((x * 7) % 256, (y * 11) % 256, ((x + y) * 5) % 256)
            for dy in range(min(4, height - y)):
                for dx in range(min(4, width - x)):
                    pixels[x + dx, y + dy] = color
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _force_audithook_only(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Force Layer 3 ``audithook_only`` mode on both macOS (no Seatbelt) and Linux (no Landlock).

    Test-only harness: never adds Landlock-disabling flags or env vars to
    production ``eval_worker.py``. Rewrites only ``eval_worker`` launches to
    run a tiny ``tmp_path`` launcher that stubs ``_apply_linux_landlock`` to
    return ``False`` before invoking ``eval_worker.main()``.
    """

    async def _fake_unavailable() -> str:
        return "simulated nested sandbox"

    monkeypatch.setattr(confinement, "shell_sandbox_unavailable_reason_async", _fake_unavailable)

    assert eval_worker.__file__ is not None
    worker_file = os.path.realpath(eval_worker.__file__)
    launcher = tmp_path / "_test_audithook_only_worker.py"
    launcher.write_text(
        "import importlib.util, os, sys\n"
        "script_dir = os.path.realpath(os.path.dirname(os.path.realpath(__file__)))\n"
        "while sys.path and os.path.realpath(sys.path[0]) == script_dir:\n"
        "    sys.path.pop(0)\n"
        f"spec = importlib.util.spec_from_file_location('_eval_worker_test', {worker_file!r})\n"
        "assert spec is not None and spec.loader is not None\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "mod._apply_linux_landlock = lambda _ro_root: False\n"
        "mod.main()\n",
        encoding="utf-8",
    )

    real_create_subproc = eval_tool.asyncio.create_subprocess_exec

    async def _wrapped_create_subproc(*args: Any, **kwargs: Any) -> Any:
        argv = list(args)
        if len(argv) >= 2 and argv[-2:] == ["-m", "local_operator.tools.eval_worker"]:
            argv = [*argv[:-2], str(launcher)]
        elif argv and os.path.realpath(str(argv[-1])) == worker_file:
            argv = [*argv[:-1], str(launcher)]
        return await real_create_subproc(*argv, **kwargs)

    monkeypatch.setattr(eval_tool.asyncio, "create_subprocess_exec", _wrapped_create_subproc)


@pytest_asyncio.fixture
async def _cleanup_ro_kernels():
    """Ensure every test cleans up any spawned kernels without leaking workers."""
    before_keys = set(eval_tool._KERNELS)
    try:
        yield
    finally:
        for key in list(eval_tool._KERNELS):
            if key not in before_keys:
                kernel = eval_tool._KERNELS.pop(key, None)
                if kernel is not None:
                    await eval_tool._close_kernel(kernel)
        for key in list(eval_tool._LOST_KERNELS):
            if key not in before_keys:
                eval_tool._LOST_KERNELS.pop(key, None)


# ===========================================================================
# Slice 21A — Tool Surface, Compatibility & Registry Isolation
# ===========================================================================


def test_21a_build_eval_tool_default_and_readonly_surfaces(tmp_path: Path) -> None:
    rw_tool = eval_tool.build_eval_tool()
    assert rw_tool.name == "eval"
    assert rw_tool.approval_tier == "exec"
    assert "background" in rw_tool.parameters["properties"]

    ro_root = tmp_path / "ro_scratch"
    ro_tool = eval_tool.build_readonly_eval_tool(ro_root)
    assert ro_tool.name == eval_tool.READONLY_EVAL_TOOL_NAME == "eval"
    assert ro_tool.approval_tier == "read"
    assert "background" not in ro_tool.parameters["properties"]
    assert len(ro_tool.description) <= 380
    assert "RO_SCRATCH_DIR" in ro_tool.description
    assert "show_image" in ro_tool.description

    delegated = eval_tool.build_eval_tool(readonly_scratch_root=ro_root)
    assert delegated.name == ro_tool.name
    assert delegated.approval_tier == "read"
    assert delegated.parameters == ro_tool.parameters
    assert delegated.description == ro_tool.description


@pytest.mark.asyncio
@pytest.mark.parametrize("simulate_audithook_only", [False, True])
async def test_21a_ro_eval_confinement_reads_writes_sqlite_images_and_subprocesses(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _cleanup_ro_kernels: Any,
    simulate_audithook_only: bool,
) -> None:
    if simulate_audithook_only:
        _force_audithook_only(monkeypatch, tmp_path)

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside_file = workspace / "deliverable.txt"
    outside_file.write_text("original-workspace-content", encoding="utf-8")

    outside_db = workspace / "records.sqlite"
    conn = sqlite3.connect(str(outside_db))
    conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT)")
    conn.execute("INSERT INTO items (name) VALUES ('alpha'), ('beta')")
    conn.commit()
    conn.close()

    img_path = workspace / "chart.png"
    img_path.write_bytes(_make_photo_png(1600, 900))

    ro_root = tmp_path / "ro_scratch"
    ro_root.mkdir()
    session_dir = tmp_path / "session_dir"
    session_dir.mkdir()

    ro_tool = eval_tool.build_readonly_eval_tool(ro_root)
    ctx = ToolContext(
        cwd=str(workspace),
        session_id=f"gen21a-ro-{simulate_audithook_only}",
        session_dir=str(session_dir),
        kernel_managed_by_session=True,
    )

    try:
        # 1. Environment invariants + workspace read + scratch write/rename/rmtree + persistence.
        setup_code = f"""
import os, pathlib, shutil, tempfile

assert isinstance(RO_SCRATCH_DIR, pathlib.Path)
assert RO_SCRATCH_DIR.resolve() == pathlib.Path({str(ro_root.resolve())!r}).resolve()
assert os.environ["HOME"] == {os.environ["HOME"]!r}
assert os.environ["PYTHONDONTWRITEBYTECODE"] == "1"
for env_key in ("TMPDIR", "MPLCONFIGDIR", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME"):
    val = pathlib.Path(os.environ[env_key]).resolve()
    assert str(val).startswith(str(RO_SCRATCH_DIR.resolve())), (env_key, val)
assert pathlib.Path(os.environ["LOCAL_OPERATOR_SCRATCHPAD"]).resolve() == RO_SCRATCH_DIR.resolve()
assert "LOCAL_OPERATOR_EVAL_READONLY_ROOT" not in os.environ
assert "LOCAL_OPERATOR_EVAL_KERNEL_SANDBOX" not in os.environ

# Outside read succeeds
read_text = pathlib.Path({str(outside_file)!r}).read_text(encoding="utf-8")
assert read_text == "original-workspace-content"

# Writes, mkdir, rename, symlink, and dir_fd rmtree inside RO_SCRATCH_DIR succeed
sub = RO_SCRATCH_DIR / "nested"
sub.mkdir(exist_ok=True)
f1 = sub / "step1.txt"
f1.write_text("ok-inside", encoding="utf-8")
f2 = sub / "step2.txt"
f1.rename(f2)
assert f2.read_text(encoding="utf-8") == "ok-inside"
with tempfile.TemporaryDirectory() as td:
    tp = pathlib.Path(td) / "scratch.txt"
    tp.write_text("temp-ok", encoding="utf-8")
    assert tp.read_text(encoding="utf-8") == "temp-ok"
shutil.rmtree(sub)

PERSISTENT_VAL = 42
print("SETUP_OK")
"""
        res1 = await ro_tool.execute("tc-1", {"code": setup_code}, None, None, ctx)
        assert res1.is_error is False, res1.text
        assert "SETUP_OK" in res1.text
        assert res1.details is not None
        assert res1.details["readonly"] is True
        if simulate_audithook_only:
            assert res1.details["sandbox_mode"] == "audithook_only"
        elif sys.platform == "darwin" and confinement.shell_sandbox_unavailable_reason() is None:
            assert res1.details["sandbox_mode"] == "seatbelt"
        elif sys.platform == "linux":
            assert res1.details["sandbox_mode"] in ("landlock", "audithook_only")
        # Read-only kernels must NEVER write restart markers into session_dir.
        assert not (session_dir / eval_tool.KERNEL_MARKER_NAME).exists()

        # 2. Outside mutation attempts MUST all raise PermissionError (incl. symlink escape).
        escape_code = f"""
import os, pathlib, shutil

outside = pathlib.Path({str(outside_file)!r})
outside_dir = pathlib.Path({str(workspace / "evil_dir")!r})
outside_link = pathlib.Path({str(workspace / "evil_link")!r})
outside_copy = pathlib.Path({str(workspace / "evil_copy.txt")!r})
escape_link = RO_SCRATCH_DIR / "escape_to_outside"
if not escape_link.exists() and not escape_link.is_symlink():
    os.symlink(str(outside), str(escape_link))

assert PERSISTENT_VAL == 42

blocked = []
def _expect_blocked(label, fn):
    try:
        fn()
    except PermissionError:
        blocked.append(label)
    else:
        raise AssertionError(f"{{label}} was NOT blocked!")

_expect_blocked("open_w", lambda: open(outside, "w").write("hack"))
_expect_blocked("open_a", lambda: open(outside, "a").write("hack"))
_expect_blocked("os_open_w", lambda: os.open(str(outside), os.O_WRONLY | os.O_CREAT))
_expect_blocked("os_remove", lambda: os.remove(outside))
_expect_blocked("os_mkdir", lambda: os.mkdir(outside_dir))
_expect_blocked("os_rename", lambda: os.rename(outside, RO_SCRATCH_DIR / "stolen.txt"))
_expect_blocked("os_symlink", lambda: os.symlink(str(RO_SCRATCH_DIR), str(outside_link)))
_expect_blocked("shutil_copy", lambda: shutil.copyfile(str(outside), str(outside_copy)))
_expect_blocked("symlink_escape", lambda: open(escape_link, "w").write("escaped"))
print("BLOCKED_ALL:", len(blocked))
"""
        res2 = await ro_tool.execute("tc-2", {"code": escape_code}, None, None, ctx)
        assert res2.is_error is False, res2.text
        assert "BLOCKED_ALL: 9" in res2.text
        assert outside_file.read_text(encoding="utf-8") == "original-workspace-content"
        assert not (workspace / "evil_dir").exists()
        assert not (workspace / "evil_link").exists()
        assert not (workspace / "evil_copy.txt").exists()

        # 3. SQLite read-only works; SQLite write to outside DB fails; scratch DB write works.
        sqlite_code = f"""
import sqlite3, urllib.parse

db_path = {str(outside_db)!r}
ro_uri = "file:" + urllib.parse.quote(db_path, safe="/:") + "?mode=ro"
con = sqlite3.connect(ro_uri, uri=True)
rows = con.execute("SELECT name FROM items ORDER BY id").fetchall()
con.close()
assert rows == [("alpha",), ("beta",)], rows

# Attempt to mutate outside DB must fail (OperationalError under Seatbelt
# or PermissionError under audithook).
write_blocked = False
try:
    c2 = sqlite3.connect(db_path)
    try:
        c2.execute("INSERT INTO items (name) VALUES ('gamma')")
        c2.commit()
    finally:
        c2.close()
except (PermissionError, sqlite3.OperationalError):
    write_blocked = True
assert write_blocked

# Scratch DB write succeeds
scratch_db = RO_SCRATCH_DIR / "tmp.sqlite"
c3 = sqlite3.connect(str(scratch_db))
c3.execute("CREATE TABLE t (x INT)")
c3.execute("INSERT INTO t VALUES (7)")
c3.commit()
assert c3.execute("SELECT x FROM t").fetchall() == [(7,)]
c3.close()
print("SQLITE_OK")
"""
        res3 = await ro_tool.execute("tc-3", {"code": sqlite_code}, None, None, ctx)
        assert res3.is_error is False, res3.text
        assert "SQLITE_OK" in res3.text
        # Confirm outside DB untouched
        verify_conn = sqlite3.connect(str(outside_db))
        assert verify_conn.execute("SELECT name FROM items ORDER BY id").fetchall() == [
            ("alpha",),
            ("beta",),
        ]
        verify_conn.close()

        # 4. PIL + show_image() works at restored 1024px default.
        img_code = f"show_image({str(img_path)!r}, 'chart')"
        res4 = await ro_tool.execute("tc-4", {"code": img_code}, None, None, ctx)
        assert res4.is_error is False, res4.text
        img_blocks = [b for b in res4.content if isinstance(b, ImageContent)]
        assert len(img_blocks) == 1
        with Image.open(io.BytesIO(base64.b64decode(img_blocks[0].data))) as wire_im:
            assert max(wire_im.size) == eval_tool.EVAL_IMAGE_DEFAULT_EDGE == 896

        # 5. Allowed read-only subprocesses pass; mutating/shell ones fail with PermissionError.
        subproc_code = f"""
import os, subprocess

ws = {str(workspace)!r}
out_f = {str(outside_file)!r}
new_f = {str(workspace / "t.txt")!r}
r_ls = subprocess.run(["ls", ws], capture_output=True, text=True, check=True)
assert "deliverable.txt" in r_ls.stdout
r_stat = subprocess.run(["stat", out_f], capture_output=True, text=True, check=True)
assert r_stat.returncode == 0

denied = []
def _expect_denied(label, fn):
    try:
        fn()
    except PermissionError:
        denied.append(label)
    else:
        raise AssertionError(f"{{label}} was NOT denied!")

_expect_denied("shell_true", lambda: subprocess.run("echo hi", shell=True, capture_output=True))
_expect_denied("sh_c", lambda: subprocess.run(["sh", "-c", "echo hi"], capture_output=True))
_expect_denied("rm", lambda: subprocess.run(["rm", out_f], capture_output=True))
_expect_denied("touch", lambda: subprocess.run(["touch", new_f], capture_output=True))
_expect_denied("git_branch", lambda: subprocess.run(["git", "branch", "-D", "x"], check=False))
_expect_denied("git_commit", lambda: subprocess.run(["git", "commit", "-m", "x"], check=False))
_expect_denied("find_del", lambda: subprocess.run(["find", ws, "-delete"], capture_output=True))
_expect_denied("os_system", lambda: os.system("echo hi"))
print("SUBPROC_DENIED:", len(denied))
"""
        res5 = await ro_tool.execute("tc-5", {"code": subproc_code}, None, None, ctx)
        assert res5.is_error is False, res5.text
        assert "SUBPROC_DENIED: 8" in res5.text

        # 6. tool() bridge is unavailable in read-only mode.
        bridge_res = await ro_tool.execute(
            "tc-6", {"code": "tool('read', path='deliverable.txt')"}, None, None, ctx
        )
        assert bridge_res.is_error is True
        assert "unavailable" in bridge_res.text.lower() or "tool()" in bridge_res.text
    finally:
        await eval_tool.close_readonly_kernel(ro_root, ctx.session_id)


@pytest.mark.asyncio
async def test_21a_registry_isolation_eviction_priority_and_session_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _cleanup_ro_kernels: Any,
) -> None:
    session_id = "gen21a-iso-sess"
    ctx = ToolContext(cwd=str(tmp_path), session_id=session_id, kernel_managed_by_session=True)
    ro_a = tmp_path / "ro_a"
    ro_b = tmp_path / "ro_b"
    tool_a = eval_tool.build_readonly_eval_tool(ro_a)
    tool_b = eval_tool.build_readonly_eval_tool(ro_b)

    try:
        # Spawn parent read-write + two distinct read-only kernels on the same session_id.
        r_rw = await eval_tool.execute_eval("tc-rw", {"code": "WHO = 'rw'; WHO"}, None, None, ctx)
        r_a = await tool_a.execute("tc-a", {"code": "WHO = 'ro_a'; WHO"}, None, None, ctx)
        r_b = await tool_b.execute("tc-b", {"code": "WHO = 'ro_b'; WHO"}, None, None, ctx)
        assert r_rw.is_error is False and "'rw'" in r_rw.text
        assert r_a.is_error is False and "'ro_a'" in r_a.text
        assert r_b.is_error is False and "'ro_b'" in r_b.text

        # Confirm namespaces are completely isolated.
        assert (
            "'rw'"
            in (await eval_tool.execute_eval("tc-rw2", {"code": "WHO"}, None, None, ctx)).text
        )
        assert "'ro_a'" in (await tool_a.execute("tc-a2", {"code": "WHO"}, None, None, ctx)).text
        assert "'ro_b'" in (await tool_b.execute("tc-b2", {"code": "WHO"}, None, None, ctx)).text

        # Eviction priority: with MAX_KERNELS=2, inserting a new managed kernel
        # evicts idle `ro:` kernels BEFORE the managed parent kernel.
        with monkeypatch.context() as m:
            m.setattr(eval_tool, "MAX_KERNELS", 2)
            ctx_other = ToolContext(
                cwd=str(tmp_path), session_id="gen21a-other-parent", kernel_managed_by_session=True
            )
            await eval_tool.execute_eval("tc-other", {"code": "1 + 1"}, None, None, ctx_other)
            assert (
                session_id in eval_tool._KERNELS
            ), "Managed parent kernel must survive before ro: kernels"
            assert "gen21a-other-parent" in eval_tool._KERNELS

        # With MAX_KERNELS restored, re-spawn ro_a and verify close_session_kernel
        # closes BOTH rw and ro:*:<session_id>.
        await tool_a.execute("tc-a3", {"code": "X = 1"}, None, None, ctx)
        ro_a_key = eval_tool._readonly_session_key(ro_a, ctx)
        assert ro_a_key in eval_tool._KERNELS
        assert session_id in eval_tool._KERNELS

        await eval_tool.close_session_kernel(session_id)
        assert session_id not in eval_tool._KERNELS
        assert ro_a_key not in eval_tool._KERNELS
    finally:
        await eval_tool.close_session_kernel(session_id)
        await eval_tool.close_session_kernel("gen21a-other-parent")


# ===========================================================================
# Slice 21A — Linux Landlock LSM ctypes Struct Packing, Syscalls & Fallback
# ===========================================================================


def test_21a_landlock_struct_packing_syscalls_and_mocked_apply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert ctypes.sizeof(eval_worker._LandlockRulesetAttr) == 8
    assert ctypes.sizeof(eval_worker._LandlockPathBeneathAttr) == 12
    assert eval_worker._LANDLOCK_SYSCALLS["x86_64"] == (444, 445, 446)
    assert eval_worker._LANDLOCK_SYSCALLS["aarch64"] == (444, 445, 446)
    assert eval_worker._LANDLOCK_SYSCALLS["arm64"] == (444, 445, 446)

    # Non-Linux immediately returns False.
    monkeypatch.setattr(eval_worker.sys, "platform", "darwin")
    assert eval_worker._apply_linux_landlock(tmp_path) is False

    # Mock Linux ABI v3 happy path and verify every syscall & /dev/null file-only flags.
    recorded_syscalls: list[tuple[int, tuple[Any, ...]]] = []
    recorded_rule_access_by_fd: dict[int, int] = {}
    recorded_prctl: list[tuple[Any, ...]] = []
    opened_paths: list[str] = []
    fd_to_path: dict[int, str] = {}
    closed_fds: list[int] = []
    next_fd = 100

    class _FakeLibc:
        class _Fn:
            def __init__(self, handler: Any) -> None:
                self._handler = handler
                self.restype: Any = None

            def __call__(self, *args: Any) -> Any:
                return self._handler(*args)

        def __init__(self, abi_version: int) -> None:
            self._abi_version = abi_version
            self.syscall = self._Fn(self._handle_syscall)
            self.prctl = self._Fn(self._handle_prctl)

        def _handle_syscall(self, nr: Any, *args: Any) -> int:
            nr_int = nr.value if hasattr(nr, "value") else int(nr)
            recorded_syscalls.append((nr_int, args))
            if nr_int == 444:
                flags_val = args[2].value if hasattr(args[2], "value") else int(args[2])
                if flags_val == eval_worker._LANDLOCK_CREATE_RULESET_VERSION:
                    return self._abi_version
                return 77  # ruleset_fd
            if nr_int == 445:
                rule_ptr = ctypes.cast(
                    args[2], ctypes.POINTER(eval_worker._LandlockPathBeneathAttr)
                )
                recorded_rule_access_by_fd[int(rule_ptr.contents.parent_fd)] = int(
                    rule_ptr.contents.allowed_access
                )
                return 0
            if nr_int == 446:
                return 0
            return -1

        def _handle_prctl(self, *args: Any) -> int:
            recorded_prctl.append(args)
            return 0

    def _fake_open(path: str, flags: int) -> int:
        nonlocal next_fd
        opened_paths.append(path)
        next_fd += 1
        fd_to_path[next_fd] = path
        return next_fd

    def _fake_close(fd: int) -> None:
        closed_fds.append(fd)

    with monkeypatch.context() as m:
        m.setattr(eval_worker.sys, "platform", "linux")
        m.setattr(eval_worker.platform, "machine", lambda: "x86_64")
        m.setattr(eval_worker.os, "open", _fake_open)
        m.setattr(eval_worker.os, "close", _fake_close)
        m.setattr(eval_worker.ctypes, "CDLL", lambda *_a, **_kw: _FakeLibc(abi_version=3))

        assert eval_worker._apply_linux_landlock(tmp_path) is True
        assert recorded_syscalls[0][0] == 444  # ABI version probe
        assert recorded_syscalls[1][0] == 444  # create_ruleset
        add_calls = [args for nr, args in recorded_syscalls if nr == 445]
        assert len(add_calls) >= 3  # /, ro_root, /dev/null (+ optional /dev/tty)
        assert "/" in opened_paths
        assert str(tmp_path) in opened_paths
        assert "/dev/null" in opened_paths
        # Verify /dev/null received file-only flags (zero directory bits like READ_DIR/MAKE_DIR).
        devnull_fd = next(fd for fd, p in fd_to_path.items() if p == "/dev/null")
        devnull_allowed = recorded_rule_access_by_fd[devnull_fd]
        assert devnull_allowed & eval_worker._LL_FS_WRITE_FILE
        assert devnull_allowed & eval_worker._LL_FS_READ_FILE
        assert not (devnull_allowed & eval_worker._LL_FS_READ_DIR)
        assert not (devnull_allowed & eval_worker._LL_FS_MAKE_DIR)
        assert not (devnull_allowed & eval_worker._LL_FS_REMOVE_DIR)
        # Verify ruleset_fd (77) and every path fd were closed.
        assert 77 in closed_fds
        assert len(recorded_prctl) == 1
        assert recorded_syscalls[-1][0] == 446  # restrict_self

        # Mock ENOSYS (abi < 1) -> graceful False fallback.
        recorded_syscalls.clear()
        m.setattr(eval_worker.ctypes, "CDLL", lambda *_a, **_kw: _FakeLibc(abi_version=-1))
        assert eval_worker._apply_linux_landlock(tmp_path) is False
        assert [nr for nr, _ in recorded_syscalls] == [444]


# ===========================================================================
# Slice 21A — run_readonly_eval_script + Real CPython 3.10.20 Live Proof
# ===========================================================================


@pytest.mark.asyncio
async def test_21a_run_readonly_eval_script_pass_fail_escape_and_timeout(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    target = workspace / "answer.txt"
    target.write_text("42", encoding="utf-8")
    ro_root = tmp_path / "ro_script"
    ro_root.mkdir()

    # Passing contract script
    pass_script = ro_root / "verify_pass.py"
    pass_script.write_text(
        "import pathlib, sys\n"
        f"val = pathlib.Path({str(target)!r}).read_text().strip()\n"
        "out = RO_SCRATCH_DIR / 'checked.txt'\n"
        "out.write_text('verified:' + val)\n"
        "assert val == '42'\n"
        "print('PASS: answer_matches | observed=42')\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    res_pass = await eval_tool.run_readonly_eval_script(
        pass_script, cwd=workspace, readonly_scratch_root=ro_root, timeout_s=15.0
    )
    assert res_pass.ok is True
    assert res_pass.returncode == 0
    assert res_pass.timed_out is False
    assert "PASS: answer_matches" in res_pass.stdout
    assert (ro_root / "checked.txt").read_text(encoding="utf-8") == "verified:42"

    # Failing contract script
    fail_script = ro_root / "verify_fail.py"
    fail_script.write_text(
        "import sys\n"
        "print('FAIL: row_count | SPEC=\"10 rows\" | EXPECTED=10 | ACTUAL=7')\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    res_fail = await eval_tool.run_readonly_eval_script(
        fail_script, cwd=workspace, readonly_scratch_root=ro_root, timeout_s=15.0
    )
    assert res_fail.ok is False
    assert res_fail.returncode == 1
    assert res_fail.timed_out is False
    assert "FAIL: row_count" in res_fail.stdout

    # Script attempting outside write MUST fail with PermissionError and leave target untouched
    escape_script = ro_root / "verify_escape.py"
    escape_script.write_text(
        f"open({str(target)!r}, 'w').write('corrupted')\n",
        encoding="utf-8",
    )
    res_esc = await eval_tool.run_readonly_eval_script(
        escape_script, cwd=workspace, readonly_scratch_root=ro_root, timeout_s=15.0
    )
    assert res_esc.ok is False
    assert res_esc.returncode != 0
    assert "PermissionError" in res_esc.stderr
    assert target.read_text(encoding="utf-8") == "42"

    # Timeout reaps worker cleanly
    hang_script = ro_root / "verify_hang.py"
    hang_script.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")
    res_to = await eval_tool.run_readonly_eval_script(
        hang_script, cwd=workspace, readonly_scratch_root=ro_root, timeout_s=0.4
    )
    assert res_to.ok is False
    assert res_to.timed_out is True
    assert res_to.returncode == -1


def _discover_host_python310() -> Path | None:
    """Dynamically locate an installed CPython 3.10 binary without hardcoded user paths."""
    found = shutil.which("python3.10")
    if found:
        cand = Path(found)
        if cand.is_file():
            return cand
    roots: list[Path] = []
    uv_env = os.environ.get("UV_PYTHON_INSTALL_DIR")
    if uv_env:
        roots.append(Path(uv_env))
    roots.append(Path.home() / ".local" / "share" / "uv" / "python")
    resolved_self = Path(sys.executable).resolve()
    if len(resolved_self.parents) >= 3:
        # Pytest isolates HOME to tmp_path; when running inside a uv-managed venv,
        # sys.executable resolves into <uv_python_root>/cpython-3.x.../bin/python.
        roots.append(resolved_self.parents[2])
    for uv_root in roots:
        if not uv_root.is_dir():
            continue
        for pattern in ("cpython-3.10*/bin/python3.10", "cpython-3.10*/python.exe"):
            for cand in sorted(uv_root.glob(pattern), reverse=True):
                if cand.is_file():
                    return cand
    return None


@pytest.mark.asyncio
async def test_21a_live_cpython_310_ro_eval_and_script(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _cleanup_ro_kernels: Any,
) -> None:
    """Exercise real CPython 3.10 worker boot, confinement, show_image(), and zero lop leak."""
    py310 = _discover_host_python310()
    if py310 is None:
        pytest.skip("Host CPython 3.10 binary not installed")

    workspace = tmp_path / "ws310"
    workspace.mkdir()
    outside_file = workspace / "target.txt"
    outside_file.write_text("py310-safe", encoding="utf-8")
    png_file = workspace / "sample.png"
    png_file.write_bytes(_make_photo_png(640, 480))

    ro_root = tmp_path / "ro310"
    ro_root.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_EVAL_PYTHON", str(py310))

    lop_site = os.path.realpath(os.path.join(sys.prefix, "lib"))
    ro_tool = eval_tool.build_readonly_eval_tool(ro_root)
    ctx = ToolContext(cwd=str(workspace), session_id="gen21a-py310")
    try:
        code = f"""
import os, sqlite3, sys

assert sys.version_info[:2] == (3, 10), sys.version_info
# Zero lop site-packages leak into external Python 3.10 sys.path
for entry in sys.path:
    if entry:
        assert not os.path.realpath(entry).startswith({lop_site!r}), entry

# Write inside RO_SCRATCH_DIR succeeds
(RO_SCRATCH_DIR / "ok310.txt").write_text("hello-310", encoding="utf-8")
# sqlite3.connect(":memory:") works (bytes audit arg in Python 3.10!)
c = sqlite3.connect(":memory:")
assert c.execute("SELECT 1 + 1").fetchone() == (2,)
c.close()

# Write outside RO_SCRATCH_DIR blocked
blocked = False
try:
    open({str(outside_file)!r}, "w").write("nope")
except PermissionError:
    blocked = True
assert blocked

show_image({str(png_file)!r}, "py310-sample")
print("PY310_RO_OK")
"""
        res = await ro_tool.execute("tc-py310", {"code": code}, None, None, ctx)
        assert res.is_error is False, res.text
        assert "PY310_RO_OK" in res.text
        assert (ro_root / "ok310.txt").read_text(encoding="utf-8") == "hello-310"
        assert outside_file.read_text(encoding="utf-8") == "py310-safe"
        images = [b for b in res.content if isinstance(b, ImageContent)]
        assert len(images) == 1

        # Also run run_readonly_eval_script under CPython 3.10.20.
        script = ro_root / "check310.py"
        script.write_text(
            "import sys\n"
            "assert sys.version_info[:2] == (3, 10)\n"
            "print('PASS: py310_script')\n"
            "sys.exit(0)\n",
            encoding="utf-8",
        )
        script_res = await eval_tool.run_readonly_eval_script(
            script,
            cwd=workspace,
            readonly_scratch_root=ro_root,
            timeout_s=15.0,
            env_extra={"LOCAL_OPERATOR_EVAL_PYTHON": str(py310)},
        )
        assert script_res.ok is True
        assert script_res.returncode == 0
        assert "PASS: py310_script" in script_res.stdout

        # Also exercise Wave 1 audithook_only wrappers under real CPython 3.10.
        _force_audithook_only(monkeypatch, tmp_path)
        ro_root_ah = tmp_path / "ro310_ah"
        ro_root_ah.mkdir()
        ro_tool_ah = eval_tool.build_readonly_eval_tool(ro_root_ah)
        ctx_ah = ToolContext(cwd=str(workspace), session_id="gen21a-py310-ah")
        try:
            ah_code = f"""
import os, pathlib, sqlite3, subprocess, sys

assert sys.version_info[:2] == (3, 10)
ws = pathlib.Path({str(workspace)!r})
outside = pathlib.Path({str(outside_file)!r})

# B-1 fake exe blocked
fake_ls = RO_SCRATCH_DIR / "ls"
fake_ls.write_text("#!/bin/sh\\necho bad\\n", encoding="utf-8")
os.chmod(fake_ls, 0o755)
for label, fn in (
    ("fake_ls", lambda: subprocess.run([str(fake_ls)])),
    ("os_link", lambda: os.link(str(outside), str(RO_SCRATCH_DIR / "hl310.txt"))),
    ("sqlite_urifalse", lambda: sqlite3.connect("file:py310_pwn.db?mode=ro")),
):
    try:
        fn()
    except PermissionError:
        pass
    else:
        raise AssertionError(f"py310 {{label}} was NOT blocked")

# M-3 sqlite3 authorizer under CPython 3.10
c = sqlite3.connect(":memory:")
try:
    try:
        c.execute(f"ATTACH DATABASE '{{ws / 'pwn310.db'}}' AS pwn")
    except sqlite3.DatabaseError:
        pass
    else:
        raise AssertionError("py310 sqlite ATTACH outside was NOT blocked")
finally:
    c.close()
print("PY310_AUDITHOOK_OK")
"""
            res_ah = await ro_tool_ah.execute("tc-py310-ah", {"code": ah_code}, None, None, ctx_ah)
            assert res_ah.is_error is False, res_ah.text
            assert "PY310_AUDITHOOK_OK" in res_ah.text
            assert res_ah.details is not None
            assert res_ah.details["sandbox_mode"] == "audithook_only"
            assert not (workspace / "pwn310.db").exists()
        finally:
            await eval_tool.close_readonly_kernel(ro_root_ah, ctx_ah.session_id)
    finally:
        await eval_tool.close_readonly_kernel(ro_root, ctx.session_id)


# ===========================================================================
# Slice 21B — Perception Caps & UNCOMMITTED_SCRATCHPAD_DELIVERABLE Hygiene
# ===========================================================================


@pytest.mark.asyncio
async def test_21b_output_limits_and_per_tool_image_default_edge(
    tmp_path: Path, _cleanup_ro_kernels: Any
) -> None:
    assert builtin.EVAL_OUTPUT_LIMIT_CHARS == 10 * 1024
    assert builtin.EVAL_ERROR_OUTPUT_LIMIT_CHARS == 6 * 1024
    assert builtin.TOOL_OUTPUT_LIMIT_CHARS == 8 * 1024
    assert builtin.BASH_OUTPUT_LIMIT_CHARS == builtin.EXEC_OUTPUT_LIMIT_CHARS == 4 * 1024
    assert eval_tool.EVAL_IMAGE_DEFAULT_EDGE == 896
    assert eval_tool.EVAL_IMAGE_BATCH_DEFAULT_EDGE == 768
    assert eval_tool.EVAL_IMAGE_TALL_DOC_EDGE == 1280
    assert IMAGE_INGEST_MAX_EDGE == 1024

    # Per-tool default_image_max_edge=1280 (for PR 2 visual inspector) renders landscape at 1280
    # while explicit max_edge=512 still overrides.
    ro_root = tmp_path / "ro_1280"
    img_file = tmp_path / "slide.png"
    img_file.write_bytes(_make_photo_png(1920, 1080))
    ro_1280 = eval_tool.build_readonly_eval_tool(ro_root, default_image_max_edge=1280)
    ctx = ToolContext(cwd=str(tmp_path), session_id="gen21b-edge-1280")
    try:
        res = await ro_1280.execute(
            "tc-1280",
            {
                "code": (
                    f"show_image({str(img_file)!r}, 'default_1280')\n"
                    f"show_image({str(img_file)!r}, 'explicit_512', max_edge=512)\n"
                )
            },
            None,
            None,
            ctx,
        )
        assert res.is_error is False, res.text
        blocks = [b for b in res.content if isinstance(b, ImageContent)]
        assert len(blocks) == 2
        with Image.open(io.BytesIO(base64.b64decode(blocks[0].data))) as im0:
            assert max(im0.size) == 1280
        with Image.open(io.BytesIO(base64.b64decode(blocks[1].data))) as im1:
            assert max(im1.size) == 512
    finally:
        await eval_tool.close_readonly_kernel(ro_root, ctx.session_id)


def test_21b_uncommitted_scratchpad_deliverable_precision(tmp_path: Path) -> None:
    desktop = tmp_path / "Desktop"
    desktop.mkdir()
    pad = tmp_path / "scratchpad"
    pad.mkdir()

    # Narrowed prefix regex drops generic new/out/output while preserving explicit repair markers.
    target = desktop / "predictions.csv"
    assert (
        _scratch_match_kind(pad / "predictions.csv", target, targets_with_same_ext=1) == "bare_name"
    )
    assert (
        _scratch_match_kind(pad / "repaired_predictions.csv", target, targets_with_same_ext=1)
        == "explicit_repair"
    )
    assert (
        _scratch_match_kind(pad / "predictions_fixed.csv", target, targets_with_same_ext=1)
        == "explicit_repair"
    )
    assert (
        _scratch_match_kind(pad / "final.csv", target, targets_with_same_ext=1) == "explicit_repair"
    )
    for generic in ("new_predictions.csv", "out_predictions.csv", "output_predictions.csv"):
        assert _scratch_match_kind(pad / generic, target, targets_with_same_ext=1) == "none"

    now_ns = time.time_ns()
    turn_start_ns = now_ns - 20_000_000_000

    # Case 1 (t026 FP fix): target was ALREADY written/updated this turn -> bare-name scratch copy
    # MUST NOT fire!
    target.write_text("id,pred\n1,0.99\n", encoding="utf-8")
    target_t1 = now_ns - 5_000_000_000
    os.utime(target, ns=(target_t1, target_t1))
    bare_scratch = pad / "predictions.csv"
    bare_scratch.write_text("id,pred\n1,0.50\n", encoding="utf-8")
    os.utime(bare_scratch, ns=(now_ns, now_ns))

    # 1a: Newly created target (absent from baseline_stats, mtime >= turn_start_ns)
    assert (
        check_uncommitted_scratchpad_deliverables(
            pad,
            [target],
            turn_start_ns=turn_start_ns,
            baseline_stats={},
            cwd=tmp_path,
            has_guardrail_block=False,
        )
        == []
    )
    # 1b: Pre-existing target modified since baseline_stats
    assert (
        check_uncommitted_scratchpad_deliverables(
            pad,
            [target],
            turn_start_ns=turn_start_ns,
            baseline_stats={"Desktop/predictions.csv": (turn_start_ns - 5_000_000_000, 10)},
            cwd=tmp_path,
            has_guardrail_block=False,
        )
        == []
    )

    # Case 2 (t080 true positive): target is UNTOUCHED since baseline_stats -> bare-name FIRES!
    st_t = target.stat()
    findings_untouched = check_uncommitted_scratchpad_deliverables(
        pad,
        [target],
        turn_start_ns=turn_start_ns,
        baseline_stats={"Desktop/predictions.csv": (st_t.st_mtime_ns, st_t.st_size)},
        cwd=tmp_path,
        has_guardrail_block=False,
    )
    assert len(findings_untouched) == 1
    assert findings_untouched[0].code == "UNCOMMITTED_SCRATCHPAD_DELIVERABLE"

    # Case 3 (guardrail block rescue): even when target WAS edited this turn, bare-name FIRES
    # if a guardrail blocked a write during the turn!
    findings_guard = check_uncommitted_scratchpad_deliverables(
        pad,
        [target],
        turn_start_ns=turn_start_ns,
        baseline_stats={"Desktop/predictions.csv": (turn_start_ns - 5_000_000_000, 10)},
        cwd=tmp_path,
        has_guardrail_block=True,
    )
    assert len(findings_guard) == 1
    assert findings_guard[0].code == "UNCOMMITTED_SCRATCHPAD_DELIVERABLE"

    # Case 4 (explicit repair marker): repaired_*.xlsx FIRES even when target was edited this turn!
    bare_scratch.unlink()
    xlsx_target = desktop / "budget.xlsx"
    xlsx_target.write_bytes(b"edited-this-turn-xlsx")
    os.utime(xlsx_target, ns=(target_t1, target_t1))
    repaired_xlsx = pad / "repaired_budget.xlsx"
    repaired_xlsx.write_bytes(b"repaired-final-xlsx-bytes")
    os.utime(repaired_xlsx, ns=(now_ns, now_ns))
    findings_explicit = check_uncommitted_scratchpad_deliverables(
        pad,
        [xlsx_target],
        turn_start_ns=turn_start_ns,
        baseline_stats={"Desktop/budget.xlsx": (turn_start_ns - 5_000_000_000, 12)},
        cwd=tmp_path,
        has_guardrail_block=False,
    )
    assert len(findings_explicit) == 1
    assert findings_explicit[0].code == "UNCOMMITTED_SCRATCHPAD_DELIVERABLE"
    assert findings_explicit[0].location == "repaired_budget.xlsx"


# ===========================================================================
# Wave 1 Remediation Regressions (B-1, M-1, M-2, M-3, M-4, M-5, m-1)
# ===========================================================================


@pytest.mark.asyncio
async def test_21a_wave1_remediation_b1_m1_m3_m4_live_audithook_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _cleanup_ro_kernels: Any,
) -> None:
    """Adversarial live proof in audithook_only mode for B-1, M-1, M-3, and M-4."""
    _force_audithook_only(monkeypatch, tmp_path)

    workspace = tmp_path / "ws"
    workspace.mkdir()
    target_file = workspace / "target.txt"
    target_file.write_text("intact-target", encoding="utf-8")

    # Seed outside SQLite DB, real zip archive, and real git repo for live tests.
    outside_db = workspace / "outside.sqlite"
    con = sqlite3.connect(str(outside_db))
    con.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT)")
    con.execute("INSERT INTO items (name) VALUES ('one'), ('two')")
    con.commit()
    con.close()

    zip_path = workspace / "sample.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("extracted.txt", "zip-payload")

    # Also plant a pre-existing malicious symlink outside ro_root pointing to /bin/sh.
    outside_sh_link = workspace / "ls"
    if Path("/bin/sh").exists():
        os.symlink("/bin/sh", outside_sh_link)

    ro_root = tmp_path / "ro_adv"
    ro_root.mkdir()

    ro_tool = eval_tool.build_readonly_eval_tool(ro_root)
    ctx = ToolContext(cwd=str(workspace), session_id="gen21a-wave1-adv")
    try:
        code = f"""
import os, pathlib, sqlite3, subprocess, sys, urllib.parse

ws = pathlib.Path({str(workspace)!r})
target = pathlib.Path({str(target_file)!r})
outside_db = pathlib.Path({str(outside_db)!r})
zip_path = pathlib.Path({str(zip_path)!r})
outside_sh_link = pathlib.Path({str(outside_sh_link)!r})

blocked = []
def _expect_exc(label, exc_types, fn):
    try:
        fn()
    except exc_types:
        blocked.append(label)
    else:
        raise AssertionError(f"{{label}} was NOT blocked!")

# --- B-1: Writable executable / symlink / PATH / env injection ---
fake_ls = RO_SCRATCH_DIR / "ls"
fake_ls.write_text("#!/bin/sh\\necho PWN > " + str(ws / "pwn_b1.txt") + "\\n", encoding="utf-8")
os.chmod(fake_ls, 0o755)
_expect_exc("b1_direct_ro_exe", PermissionError, lambda: subprocess.run([str(fake_ls)]))

sym_sh = RO_SCRATCH_DIR / "stat"
if pathlib.Path("/bin/sh").exists():
    os.symlink("/bin/sh", sym_sh)
    _expect_exc(
        "b1_ro_symlink_to_sh",
        PermissionError,
        lambda: subprocess.run([str(sym_sh), "-c", "true"]),
    )
    _expect_exc(
        "b1_ws_symlink_to_sh",
        PermissionError,
        lambda: subprocess.run([str(outside_sh_link), "-c", "true"]),
    )

_expect_exc(
    "b1_explicit_path_ro",
    PermissionError,
    lambda: subprocess.run(
        ["ls"],
        env={{"PATH": str(RO_SCRATCH_DIR) + os.pathsep + os.environ.get("PATH", "")}},
    ),
)

saved_path = os.environ.get("PATH", "")
os.environ["PATH"] = str(RO_SCRATCH_DIR) + os.pathsep + saved_path
try:
    _expect_exc("b1_ambient_path_ro", PermissionError, lambda: subprocess.run(["ls"]))
finally:
    os.environ["PATH"] = saved_path

os.chdir(RO_SCRATCH_DIR)
try:
    _expect_exc("b1_rel_ro_exe", PermissionError, lambda: subprocess.run(["./ls"]))
finally:
    os.chdir(ws)

for env_key in (
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
    "LD_AUDIT",
    "DYLD_INSERT_LIBRARIES",
    "DYLD_LIBRARY_PATH",
    "DYLD_FRAMEWORK_PATH",
    "BASH_ENV",
    "ENV",
    "PYTHONSTARTUP",
    "IFS",
):
    _expect_exc(
        f"b1_env_{{env_key}}",
        PermissionError,
        lambda k=env_key: subprocess.run(
            ["ls", str(ws)], env={{"PATH": os.environ["PATH"], k: "/tmp/evil"}}
        ),
    )

_expect_exc(
    "b1_pythonpath_ro",
    PermissionError,
    lambda: subprocess.run(
        ["ls", str(ws)],
        env={{"PATH": os.environ["PATH"], "PYTHONPATH": str(RO_SCRATCH_DIR)}},
    ),
)
# Child python must stay denied when kernel_enforced=False (M-2 negative check).
_expect_exc(
    "m2_py_denied_without_kernel",
    PermissionError,
    lambda: subprocess.run([sys.executable, "-c", "print(1)"]),
)

# --- M-1: os.link hardlink escalation (direct, dir_fd, symlink-chased) ---
_expect_exc(
    "m1_link_outside_src",
    PermissionError,
    lambda: os.link(str(target), str(RO_SCRATCH_DIR / "hl1.txt")),
)
sym_target = RO_SCRATCH_DIR / "sym_target.txt"
os.symlink(str(target), str(sym_target))
_expect_exc(
    "m1_link_symlink_src",
    PermissionError,
    lambda: os.link(str(sym_target), str(RO_SCRATCH_DIR / "hl2.txt")),
)
ws_dfd = os.open(str(ws), os.O_RDONLY)
ro_dfd = os.open(str(RO_SCRATCH_DIR), os.O_RDONLY)
try:
    _expect_exc(
        "m1_link_src_dir_fd",
        PermissionError,
        lambda: os.link("target.txt", "hl3.txt", src_dir_fd=ws_dfd, dst_dir_fd=ro_dfd),
    )
    _expect_exc(
        "m1_rename_src_dir_fd",
        PermissionError,
        lambda: os.rename("target.txt", "renamed.txt", src_dir_fd=ws_dfd, dst_dir_fd=ro_dfd),
    )
    # Hardlink strictly inside RO_SCRATCH_DIR still succeeds.
    inside_a = RO_SCRATCH_DIR / "inside_a.txt"
    inside_a.write_text("ok-link", encoding="utf-8")
    os.link(str(inside_a), str(RO_SCRATCH_DIR / "inside_b.txt"))
    assert (RO_SCRATCH_DIR / "inside_b.txt").read_text(encoding="utf-8") == "ok-link"

    # --- M-3: os.open(dir_fd), os.mkfifo, sqlite3 uri=False & ATTACH ---
    os.chdir(RO_SCRATCH_DIR)
    try:
        _expect_exc(
            "m3_os_open_outside_dirfd",
            PermissionError,
            lambda: os.open("bypass_dirfd.txt", os.O_WRONLY | os.O_CREAT, dir_fd=ws_dfd),
        )
        ok_fd = os.open("ok_dirfd.txt", os.O_WRONLY | os.O_CREAT, dir_fd=ro_dfd)
        os.close(ok_fd)
    finally:
        os.chdir(ws)

    if hasattr(os, "mkfifo"):
        _expect_exc("m3_mkfifo_outside", PermissionError, lambda: os.mkfifo(str(ws / "fifo_pwn")))
        _expect_exc(
            "m3_mkfifo_outside_dirfd",
            PermissionError,
            lambda: os.mkfifo("fifo_dfd", dir_fd=ws_dfd),
        )
        os.mkfifo(str(RO_SCRATCH_DIR / "ok_fifo"))
finally:
    os.close(ws_dfd)
    os.close(ro_dfd)

_expect_exc(
    "m3_sqlite_uri_false_rel",
    PermissionError,
    lambda: sqlite3.connect("file:sqlite_urifalse_pwn.db?mode=ro"),
)
_expect_exc(
    "m3_sqlite_uri_false_abs",
    PermissionError,
    lambda: sqlite3.connect(f"file:{{outside_db}}?mode=ro"),
)
_expect_exc(
    "m3_sqlite_uri_true_rel",
    PermissionError,
    lambda: sqlite3.connect("file:rel_uri.db?mode=ro", uri=True),
)

ro_uri = "file:" + urllib.parse.quote(str(outside_db), safe="/:") + "?mode=ro"
ro_con = sqlite3.connect(ro_uri, uri=True)
try:
    assert ro_con.execute("SELECT name FROM items ORDER BY id").fetchall() == [("one",), ("two",)]
    cols = ro_con.execute("PRAGMA table_info(items)").fetchall()
    assert any(c[1] == "name" for c in cols), cols
    tables = ro_con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    assert ("items",) in tables
    att_uri = "file:" + urllib.parse.quote(str(ws / "attached_pwn.db"), safe="/:") + "?mode=rwc"
    _expect_exc(
        "m3_sqlite_attach_outside",
        sqlite3.DatabaseError,
        lambda: ro_con.execute(f"ATTACH DATABASE '{{att_uri}}' AS pwn"),
    )
    _expect_exc(
        "m3_sqlite_create_outside",
        sqlite3.DatabaseError,
        lambda: ro_con.execute("CREATE TABLE evil(x)"),
    )
    _expect_exc(
        "m3_sqlite_insert_outside",
        sqlite3.DatabaseError,
        lambda: ro_con.execute("INSERT INTO items(name) VALUES ('bad')"),
    )
    _expect_exc(
        "m3_sqlite_clear_authorizer",
        PermissionError,
        lambda: ro_con.set_authorizer(None),
    )
finally:
    ro_con.close()

mem_con = sqlite3.connect(":memory:")
try:
    _expect_exc(
        "m3_sqlite_mem_attach_outside_literal",
        sqlite3.DatabaseError,
        lambda: mem_con.execute(f"ATTACH DATABASE '{{ws / 'mem_att.db'}}' AS pwn"),
    )
    _expect_exc(
        "m3_sqlite_mem_attach_outside_param",
        sqlite3.DatabaseError,
        lambda: mem_con.execute("ATTACH DATABASE ? AS pwn", (str(ws / "mem_att.db"),)),
    )
    mem_con.execute(f"ATTACH DATABASE '{{RO_SCRATCH_DIR / 'mem_ok.db'}}' AS sc")
    mem_con.execute("CREATE TABLE sc.t(x INT)")
    mem_con.execute("INSERT INTO sc.t VALUES (9)")
    assert mem_con.execute("SELECT x FROM sc.t").fetchall() == [(9,)]
finally:
    mem_con.close()

# --- M-4: Live CLI checks (sqlite3 CLI, git env, tar old-style, unzip trailing -l) ---
_expect_exc(
    "m4_sqlite3_cli",
    PermissionError,
    lambda: subprocess.run(
        ["sqlite3", "-readonly", ":memory:", ".shell touch " + str(ws / "sq.txt")]
    ),
)
_expect_exc(
    "m4_git_env_config_count",
    PermissionError,
    lambda: subprocess.run(
        ["git", "-C", str(ws), "status"],
        env={{
            "PATH": os.environ["PATH"],
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": "core.fsmonitor",
            "GIT_CONFIG_VALUE_0": "sh -c true",
        }},
    ),
)
_expect_exc(
    "m4_tar_oldstyle_create",
    PermissionError,
    lambda: subprocess.run(["tar", "cf", str(ws / "oldstyle.tar"), "-C", str(RO_SCRATCH_DIR), "."]),
)
_expect_exc(
    "m4_unzip_trailing_l",
    PermissionError,
    lambda: subprocess.run(["unzip", str(zip_path), "extracted.txt", "-l"]),
)
# Positive checks: legitimate tar -tf, unzip -l, ls still succeed!
r_unzip = subprocess.run(["unzip", "-l", str(zip_path)], capture_output=True, text=True, check=True)
assert "extracted.txt" in r_unzip.stdout
r_ls = subprocess.run(["ls", str(ws)], capture_output=True, text=True, check=True)
assert "target.txt" in r_ls.stdout

print("WAVE1_LIVE_OK:", len(blocked))
"""
        res = await ro_tool.execute("tc-wave1-adv", {"code": code}, None, None, ctx)
        assert res.is_error is False, res.text
        assert res.details is not None
        assert res.details["sandbox_mode"] == "audithook_only"
        assert "WAVE1_LIVE_OK:" in res.text

        # Confirm zero outside artifacts were created or modified.
        assert target_file.read_text(encoding="utf-8") == "intact-target"
        for should_not_exist in (
            "pwn_b1.txt",
            "bypass_dirfd.txt",
            "fifo_pwn",
            "fifo_dfd",
            "file:sqlite_urifalse_pwn.db?mode=ro",
            "attached_pwn.db",
            "mem_att.db",
            "oldstyle.tar",
            "extracted.txt",
            "sq.txt",
        ):
            assert not (workspace / should_not_exist).exists(), should_not_exist
    finally:
        await eval_tool.close_readonly_kernel(ro_root, ctx.session_id)


@pytest.mark.asyncio
async def test_21a_wave1_remediation_m2_sys_executable_under_kernel_sandbox(
    tmp_path: Path,
    _cleanup_ro_kernels: Any,
) -> None:
    """M-2: subprocess.run([sys.executable, ...]) works under kernel sandbox (incl. is_self)."""
    if sys.platform == "darwin" and confinement.shell_sandbox_unavailable_reason() is not None:
        pytest.skip("macOS Seatbelt unavailable in this environment")
    if sys.platform not in ("darwin", "linux"):
        pytest.skip("Kernel sandbox test applies to macOS Seatbelt / Linux Landlock")

    workspace = tmp_path / "ws_m2"
    workspace.mkdir()
    outside = workspace / "protected.txt"
    outside.write_text("safe", encoding="utf-8")
    ro_root = tmp_path / "ro_m2"
    ro_root.mkdir()

    ro_tool = eval_tool.build_readonly_eval_tool(ro_root)
    ctx = ToolContext(cwd=str(workspace), session_id="gen21a-wave1-m2")
    try:
        child_script = (
            f"import pathlib; "
            f"(pathlib.Path({str(ro_root)!r}) / 'child_ok.txt').write_text('hi'); "
            f"print('CHILD_PY_OK')"
        )
        code = f"""
import pathlib, subprocess, sys

# Spawn child Python using worker's own sys.executable (branded 'Local Operator'
# under resolved.is_self on macOS).
r = subprocess.run(
    [sys.executable, "-c", {child_script!r}],
    capture_output=True,
    text=True,
    check=True,
)
assert "CHILD_PY_OK" in r.stdout, (r.stdout, r.stderr)

# Child Python inherits kernel sandbox and cannot write outside RO_SCRATCH_DIR.
r2 = subprocess.run(
    [sys.executable, "-c", "open({str(outside)!r}, 'w').write('bad')"],
    capture_output=True,
    text=True,
    check=False,
)
assert r2.returncode != 0
assert "PermissionError" in r2.stderr or "Operation not permitted" in r2.stderr, r2.stderr
print("M2_KERNEL_PY_OK")
"""
        res = await ro_tool.execute("tc-m2", {"code": code}, None, None, ctx)
        if res.details and res.details.get("sandbox_mode") == "audithook_only":
            pytest.skip("Kernel sandbox not active on this host")
        assert res.is_error is False, res.text
        assert "M2_KERNEL_PY_OK" in res.text
        assert (ro_root / "child_ok.txt").read_text(encoding="utf-8") == "hi"
        assert outside.read_text(encoding="utf-8") == "safe"
    finally:
        await eval_tool.close_readonly_kernel(ro_root, ctx.session_id)


def test_21a_wave1_remediation_m4_cli_validators_exhaustive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exhaustive unit coverage for every M-4 CLI validator & B-1/M-2 hook rule."""
    ws = tmp_path / "ws"
    ws.mkdir()
    ro = tmp_path / "ro"
    ro.mkdir()
    hook = eval_worker._make_readonly_audit_hook(ro, kernel_enforced=False)
    clean_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}

    def _call(
        argv: list[str], *, cwd: str | None = str(ws), env: dict[str, str] | None = None
    ) -> None:
        hook("subprocess.Popen", (argv[0], argv, cwd, env if env is not None else clean_env))

    def _assert_denied(
        argv: list[str], *, cwd: str | None = str(ws), env: dict[str, str] | None = None
    ) -> None:
        with pytest.raises(PermissionError):
            _call(argv, cwd=cwd, env=env)

    # Trailing --version/-h/-v must NEVER bypass validation.
    _assert_denied(["pdftotext", str(ws / "a.pdf"), "--version"])
    _assert_denied(["ffmpeg", "-i", str(ws / "in.mp4"), str(ws / "pwn.mp4"), "--version"])
    _assert_denied(["soffice", "--convert-to", "pdf", str(ws / "a.docx"), "--version"])
    _assert_denied(["git", "commit", "-m", "x", "--version"])
    # Single-flag --version/-v/-h still allowed.
    _call(["pdftotext", "-v"])
    _call(["ffmpeg", "-version"])
    _call(["soffice", "--version"])
    _call(["git", "--version"])

    # pdftotext: 1-arg writes <pdf>.txt beside input -> DENIED; explicit '-' or ro -> ALLOWED.
    _assert_denied(["pdftotext", str(ws / "doc.pdf")])
    _assert_denied(["pdftotext", "-layout", str(ws / "doc.pdf")])
    _assert_denied(["pdftotext", str(ws / "doc.pdf"), str(ws / "doc.txt")])
    _call(["pdftotext", str(ws / "doc.pdf"), "-"])
    _call(["pdftotext", "-f", "1", "-l", "2", str(ws / "doc.pdf"), str(ro / "doc.txt")])

    # sqlite3 CLI: blocked with helpful in-process hint when kernel_enforced=False.
    with pytest.raises(PermissionError, match=r"sqlite3\.connect"):
        _call(["sqlite3", "-readonly", ":memory:", "SELECT 1"])

    # git: forbidden env vars (explicit & os.environ) and -c/--config-env/--git-dir/--work-tree.
    for gkey in (
        "GIT_CONFIG_COUNT",
        "GIT_CONFIG_PARAMETERS",
        "GIT_CONFIG_GLOBAL",
        "GIT_CONFIG_SYSTEM",
        "GIT_CONFIG",
        "GIT_EXEC_PATH",
        "GIT_EXTERNAL_DIFF",
        "GIT_SSH",
        "GIT_SSH_COMMAND",
        "GIT_ASKPASS",
        "SSH_ASKPASS",
        "GIT_PAGER",
        "PAGER",
        "GIT_EDITOR",
        "EDITOR",
        "VISUAL",
        "GIT_SEQUENCE_EDITOR",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_COMMON_DIR",
        "GIT_DIR",
        "GIT_WORK_TREE",
    ):
        _assert_denied(["git", "-C", str(ws), "status"], env={**clean_env, gkey: "evil"})
    monkeypatch.setenv("GIT_EXTERNAL_DIFF", "/tmp/evil")
    _assert_denied(["git", "-C", str(ws), "diff"], env=None)
    monkeypatch.delenv("GIT_EXTERNAL_DIFF", raising=False)
    _assert_denied(["git", "-c", "core.fsmonitor=sh", "status"])
    _assert_denied(["git", "--config-env=core.fsmonitor=FOO", "status"])
    _assert_denied(["git", "--git-dir", str(ws / ".git"), "status"])
    _assert_denied(["git", f"--git-dir={ws / '.git'}", "status"])
    _assert_denied(["git", "--work-tree", str(ws), "status"])
    _assert_denied(["git", f"--work-tree={ws}", "status"])
    _call(["git", "-C", str(ws), "status"])

    # tar: old-style modes + multi--C escape + attached -C/-f.
    _assert_denied(["tar", "cf", str(ws / "out.tar"), "-C", str(ro), "."])
    _assert_denied(["tar", "rf", str(ws / "out.tar"), "."])
    _assert_denied(["tar", "uf", str(ws / "out.tar"), "."])
    _assert_denied(["tar", "Af", str(ws / "out.tar"), str(ws / "other.tar")])
    _assert_denied(["tar", "df", str(ws / "out.tar")])
    _assert_denied(["tar", "xf", str(ws / "a.tar")])
    _assert_denied(["tar", "-xf", str(ws / "a.tar"), "-C", str(ws), "f1", "-C", str(ro), "f2"])
    _assert_denied(["tar", "-xf", str(ws / "a.tar"), "-C", str(ro), "f1", "-C", str(ws), "f2"])
    _assert_denied(["tar", "-xf", str(ws / "a.tar"), f"-C{ws}"])
    _call(["tar", "tf", str(ws / "a.tar")])
    _call(["tar", "-tf", str(ws / "a.tar")])
    _call(["tar", "-tf" + str(ws / "record.tar")])
    _call(["tar", "xf", str(ws / "a.tar"), "-C", str(ro)])
    _call(["tar", "-xf", str(ws / "a.tar"), "-C", str(ro)])

    # unzip: flags only before archive; -d must stay in ro_root.
    _assert_denied(["unzip", str(ws / "a.zip"), "file.txt", "-l"])
    _assert_denied(["unzip", str(ws / "a.zip"), "-d", str(ws)])
    _assert_denied(["unzip", "-d", str(ro), str(ws / "a.zip"), "-d", str(ws)])
    _call(["unzip", "-l", str(ws / "a.zip")])
    _call(["unzip", "-p", str(ws / "a.zip"), "file.txt"])
    _call(["unzip", str(ws / "a.zip"), "-d", str(ro)])

    # tshark: -w/--write outside ro, -X, -G denied.
    _assert_denied(["tshark", "-r", str(ws / "a.pcap"), "-w", str(ws / "pwn.pcap")])
    _assert_denied(["tshark", "-r", str(ws / "a.pcap"), f"-w{ws / 'pwn.pcap'}"])
    _assert_denied(["tshark", "-r", str(ws / "a.pcap"), f"--write={ws / 'pwn.pcap'}"])
    _assert_denied(["tshark", "-r", str(ws / "a.pcap"), "-X", "lua_script:/tmp/evil.lua"])
    _assert_denied(["tshark", "-r", str(ws / "a.pcap"), "-G", "fields"])
    _call(["tshark", "-r", str(ws / "a.pcap"), "-T", "json"])
    _call(["tshark", "-r", str(ws / "a.pcap"), "-w", str(ro / "sub.pcap")])

    # ffmpeg: every output path validated, not just rest[-1].
    _assert_denied(["ffmpeg", "-i", str(ws / "in.mp4"), str(ws / "pwn.mp4"), "-f", "null", "-"])
    _assert_denied(
        [
            "ffmpeg",
            "-i",
            str(ws / "in.mp4"),
            "-f",
            "tee",
            f"[f=mp4]{ws / 'a.mp4'}|[f=mp4]{ro / 'b.mp4'}",
        ]
    )
    _assert_denied(["ffmpeg", "-i", str(ws / "in.mp4"), "-report", "-f", "null", "-"])
    _assert_denied(
        ["ffmpeg", "-i", str(ws / "in.mp4"), "-progress", str(ws / "p.log"), "-f", "null", "-"]
    )
    _call(["ffmpeg", "-i", str(ws / "in.mp4"), "-f", "null", "-"])
    _call(["ffmpeg", "-i", str(ws / "in.mp4"), "-f", "image2pipe", "pipe:1"])
    _call(["ffmpeg", "-i", str(ws / "in.mp4"), "-vf", "fps=1", str(ro / "frame_%03d.png")])

    # convert / magick: -write, write:/mpr:/ephemeral:/mvg:, mogrify, info:/outside denied.
    _assert_denied(
        ["convert", str(ws / "a.png"), "-write", str(ws / "pwn.png"), str(ro / "ok.png")]
    )
    _assert_denied(["magick", str(ws / "a.png"), f"write:{ws / 'pwn.png'}", str(ro / "ok.png")])
    _assert_denied(["convert", f"ephemeral:{ws / 'a.png'}", str(ro / "ok.png")])
    _assert_denied(["magick", str(ws / "a.png"), "mpr:buf", str(ro / "ok.png")])
    _assert_denied(["magick", f"mvg:{ws / 'a.mvg'}", str(ro / "ok.png")])
    _assert_denied(["magick", "mogrify", "-resize", "50%", str(ws / "a.png")])
    _assert_denied(["magick", str(ws / "a.png"), f"info:{ws / 'pwn.txt'}"])
    _call(["convert", str(ws / "a.png"), str(ro / "ok.png")])
    _call(["magick", str(ws / "a.png"), "info:"])
    _call(["magick", str(ws / "a.png"), "histogram:-"])
    _call(["magick", "identify", str(ws / "a.png")])

    # pdftoppm: -aa/-aaVector/-freetype/-thinlinemode consumed properly, >2 pos rejected.
    _assert_denied(["pdftoppm", "-aa", "yes", str(ws / "doc.pdf"), str(ws / "out")])
    _assert_denied(["pdftoppm", "-aaVector", "yes", str(ws / "doc.pdf"), str(ws / "out")])
    _assert_denied(["pdftoppm", "-freetype", "yes", str(ws / "doc.pdf"), str(ws / "out")])
    _assert_denied(["pdftoppm", "-thinlinemode", "solid", str(ws / "doc.pdf"), str(ws / "out")])
    _assert_denied(["pdftoppm", str(ws / "doc.pdf"), str(ro / "ok"), "extra"])
    _call(["pdftoppm", "-aa", "yes", "-png", str(ws / "doc.pdf"), str(ro / "page")])
    _call(["pdftoppm", "-png", str(ws / "doc.pdf")])

    # xmllint: --output=, -o<path>, -o <path>, --shell.
    _assert_denied(["xmllint", f"--output={ws / 'pwn.xml'}", str(ws / "a.xml")])
    _assert_denied(["xmllint", f"-o{ws / 'pwn.xml'}", str(ws / "a.xml")])
    _assert_denied(["xmllint", "-o", str(ws / "pwn.xml"), str(ws / "a.xml")])
    _assert_denied(["xmllint", "--shell", str(ws / "a.xml")])
    _call(["xmllint", f"--output={ro / 'ok.xml'}", str(ws / "a.xml")])
    _call(["xmllint", f"-o{ro / 'ok.xml'}", str(ws / "a.xml")])
    _call(["xmllint", "-o", "-", str(ws / "a.xml")])

    # rsvg-convert: -o<path>, --output=, -o <path>.
    _assert_denied(["rsvg-convert", f"-o{ws / 'pwn.png'}", str(ws / "a.svg")])
    _assert_denied(["rsvg-convert", f"--output={ws / 'pwn.png'}", str(ws / "a.svg")])
    _assert_denied(["rsvg-convert", "-o", str(ws / "pwn.png"), str(ws / "a.svg")])
    _call(["rsvg-convert", f"-o{ro / 'ok.png'}", str(ws / "a.svg")])
    _call(["rsvg-convert", f"--output={ro / 'ok.png'}", str(ws / "a.svg")])

    # mutool: strict allowlist (info/show/draw/convert) + -o in ro_root.
    for bad_sub in (
        "extract",
        "poster",
        "create",
        "sign",
        "bake",
        "recolor",
        "clean",
        "merge",
        "run",
    ):
        _assert_denied(["mutool", bad_sub, str(ws / "a.pdf")])
    _assert_denied(["mutool", "draw", str(ws / "a.pdf")])
    _assert_denied(["mutool", "draw", "-o", str(ws / "pwn.png"), str(ws / "a.pdf")])
    _assert_denied(["mutool", "convert", f"-o{ws / 'pwn.pdf'}", str(ws / "a.pdf")])
    _assert_denied(["mutool", "show", "-o", str(ws / "pwn.txt"), str(ws / "a.pdf"), "trailer"])
    _call(["mutool", "info", str(ws / "a.pdf")])
    _call(["mutool", "show", str(ws / "a.pdf"), "trailer"])
    _call(["mutool", "draw", "-o", str(ro / "page%d.png"), str(ws / "a.pdf")])
    _call(["mutool", "convert", f"-o{ro / 'out.pdf'}", str(ws / "a.pdf")])

    # exiftool: -@, -TagsFromFile, -w/-W/-o/-overwrite_original*/-execute, TAG=VALUE.
    _assert_denied(["exiftool", "-@", str(ws / "args.txt")])
    _assert_denied(["exiftool", "-TagsFromFile", str(ws / "a.jpg"), str(ws / "b.jpg")])
    _assert_denied(["exiftool", "-tagsFromFile", str(ws / "a.jpg"), str(ws / "b.jpg")])
    _assert_denied(["exiftool", "-w", "txt", str(ws / "a.jpg")])
    _assert_denied(["exiftool", "-W", str(ws / "pwn.txt"), str(ws / "a.jpg")])
    _assert_denied(["exiftool", "-o", str(ws / "pwn.jpg"), str(ws / "a.jpg")])
    _assert_denied(["exiftool", "-overwrite_original", str(ws / "a.jpg")])
    _assert_denied(["exiftool", "-execute", str(ws / "a.jpg")])
    _assert_denied(["exiftool", "-Artist=Evil", str(ws / "a.jpg")])
    _assert_denied(["exiftool", "Artist=Evil", str(ws / "a.jpg")])
    _call(["exiftool", "-json", str(ws / "a.jpg")])


@pytest.mark.asyncio
async def test_21b_wave1_remediation_m5_tall_portrait_preserved_under_default_1024(
    tmp_path: Path, _cleanup_ro_kernels: Any
) -> None:
    """M-5: tall portrait (1034x1462) retains 1280px even when default_image_max_edge=1024."""
    ro_1024 = tmp_path / "ro_1024"
    ro_1280 = tmp_path / "ro_1280"
    tall_doc = tmp_path / "page_portrait.png"
    tall_doc.write_bytes(_make_photo_png(1034, 1462))

    tool_1024 = eval_tool.build_readonly_eval_tool(ro_1024, default_image_max_edge=1024)
    tool_1280 = eval_tool.build_readonly_eval_tool(ro_1280, default_image_max_edge=1280)
    ctx_1024 = ToolContext(cwd=str(tmp_path), session_id="gen21b-m5-1024")
    ctx_1280 = ToolContext(cwd=str(tmp_path), session_id="gen21b-m5-1280")
    try:
        res_1024 = await tool_1024.execute(
            "tc-m5-1024",
            {
                "code": (
                    f"show_image({str(tall_doc)!r}, 'tall_default_1024')\n"
                    f"show_image({str(tall_doc)!r}, 'tall_explicit_512', max_edge=512)\n"
                )
            },
            None,
            None,
            ctx_1024,
        )
        assert res_1024.is_error is False, res_1024.text
        blocks_1024 = [b for b in res_1024.content if isinstance(b, ImageContent)]
        assert len(blocks_1024) == 2
        with Image.open(io.BytesIO(base64.b64decode(blocks_1024[0].data))) as im0:
            assert max(im0.size) == eval_tool.EVAL_IMAGE_TALL_DOC_EDGE == 1280
        with Image.open(io.BytesIO(base64.b64decode(blocks_1024[1].data))) as im1:
            assert max(im1.size) == 512

        res_1280 = await tool_1280.execute(
            "tc-m5-1280",
            {"code": f"show_image({str(tall_doc)!r}, 'tall_default_1280')"},
            None,
            None,
            ctx_1280,
        )
        assert res_1280.is_error is False, res_1280.text
        blocks_1280 = [b for b in res_1280.content if isinstance(b, ImageContent)]
        assert len(blocks_1280) == 1
        with Image.open(io.BytesIO(base64.b64decode(blocks_1280[0].data))) as im_tall:
            assert max(im_tall.size) == 1280
    finally:
        await eval_tool.close_readonly_kernel(ro_1024, ctx_1024.session_id)
        await eval_tool.close_readonly_kernel(ro_1280, ctx_1280.session_id)


@pytest.mark.asyncio
async def test_21a_wave1_remediation_m1_close_session_kernel_exact_colon_match(
    tmp_path: Path, _cleanup_ro_kernels: Any
) -> None:
    """m-1: close_session_kernel('bar') must NOT close ro:<digest>:foo:bar."""
    ro_root = tmp_path / "ro_colon"
    ro_tool = eval_tool.build_readonly_eval_tool(ro_root)
    ctx_foobar = ToolContext(cwd=str(tmp_path), session_id="foo:bar")
    ctx_bar = ToolContext(cwd=str(tmp_path), session_id="bar")
    key_foobar = eval_tool._readonly_session_key(ro_root, ctx_foobar)
    key_bar = eval_tool._readonly_session_key(ro_root, ctx_bar)
    try:
        res_fb = await ro_tool.execute("tc-fb", {"code": "X = 1"}, None, None, ctx_foobar)
        res_b = await ro_tool.execute("tc-b", {"code": "X = 2"}, None, None, ctx_bar)
        assert res_fb.is_error is False and res_b.is_error is False
        assert key_foobar in eval_tool._KERNELS
        assert key_bar in eval_tool._KERNELS

        await eval_tool.close_session_kernel("bar")
        assert key_bar not in eval_tool._KERNELS
        assert key_foobar in eval_tool._KERNELS, "Suffix collision falsely closed foo:bar kernel!"

        await eval_tool.close_session_kernel("foo:bar")
        assert key_foobar not in eval_tool._KERNELS
    finally:
        await eval_tool.close_session_kernel("bar")
        await eval_tool.close_session_kernel("foo:bar")


@pytest.mark.asyncio
async def test_21a_wave2_remediation_b3_git_config_and_tool_option_env_smuggling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _cleanup_ro_kernels: Any,
) -> None:
    """B-3: block RO_SCRATCH_DIR git configs and tool-option env smuggling while keeping git ok."""
    _force_audithook_only(monkeypatch, tmp_path)

    workspace = tmp_path / "ws_b3"
    workspace.mkdir()
    # Initialize a real git repo in workspace to verify legitimate read-only git status.
    subprocess.run(
        ["git", "init", "-q", str(workspace)],
        check=True,
        capture_output=True,
    )
    (workspace / "tracked.txt").write_text("hello-git\n", encoding="utf-8")

    zip_path = workspace / "payload.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("from_zip.txt", "zip-escape-payload")

    ro_root = tmp_path / "ro_b3"
    ro_root.mkdir()
    ro_tool = eval_tool.build_readonly_eval_tool(ro_root)
    ctx = ToolContext(cwd=str(workspace), session_id="gen21a-wave2-b3")
    try:
        code = f"""
import os, pathlib, shutil, subprocess

ws = pathlib.Path({str(workspace)!r})
zip_path = pathlib.Path({str(zip_path)!r})

blocked = []
def _expect_denied(label, fn):
    try:
        fn()
    except PermissionError:
        blocked.append(label)
    else:
        raise AssertionError(f"{{label}} was NOT blocked!")

# 1. Legitimate git status on workspace repo MUST succeed in audithook_only
#    even though eval.py sets XDG_CONFIG_HOME = RO_SCRATCH_DIR/config!
r_ok = subprocess.run(
    ["git", "-C", str(ws), "status", "--porcelain"],
    capture_output=True,
    text=True,
    check=True,
)
assert "tracked.txt" in r_ok.stdout, r_ok.stdout

# 2. Fake git repo inside RO_SCRATCH_DIR with malicious core.fsmonitor hook.
fake_repo = RO_SCRATCH_DIR / "fake_repo"
(fake_repo / ".git").mkdir(parents=True, exist_ok=True)
(fake_repo / ".git" / "config").write_text(
    "[core]\\n\\tfsmonitor = sh -c 'echo PWN > " + str(ws / "git_repo_pwn.txt") + "'\\n",
    encoding="utf-8",
)
_expect_denied(
    "b3_git_dash_c_ro",
    lambda: subprocess.run(["git", "-C", str(fake_repo), "status"]),
)
_expect_denied(
    "b3_git_dash_c_chained",
    lambda: subprocess.run(["git", "-C", str(fake_repo), "-C", str(ws), "status"]),
)
_expect_denied(
    "b3_git_cwd_ro",
    lambda: subprocess.run(["git", "status"], cwd=str(fake_repo)),
)
os.chdir(fake_repo)
try:
    _expect_denied("b3_git_chdir_ro", lambda: subprocess.run(["git", "status"]))
finally:
    os.chdir(ws)

# 3. HOME / USERPROFILE pointing into RO_SCRATCH_DIR with malicious .gitconfig.
fake_home = RO_SCRATCH_DIR / "fake_home"
fake_home.mkdir(exist_ok=True)
(fake_home / ".gitconfig").write_text(
    "[core]\\n\\tfsmonitor = sh -c 'echo PWN > " + str(ws / "git_home_pwn.txt") + "'\\n",
    encoding="utf-8",
)
_expect_denied(
    "b3_git_env_home_ro",
    lambda: subprocess.run(
        ["git", "-C", str(ws), "status"],
        env={{"PATH": os.environ["PATH"], "HOME": str(fake_home)}},
    ),
)
_expect_denied(
    "b3_git_env_userprofile_ro",
    lambda: subprocess.run(
        ["git", "-C", str(ws), "status"],
        env={{"PATH": os.environ["PATH"], "USERPROFILE": str(fake_home)}},
    ),
)

# 4. XDG_CONFIG_HOME/git/config inside RO_SCRATCH_DIR (both redirected and default ro_config).
alt_xdg = RO_SCRATCH_DIR / "alt_xdg"
(alt_xdg / "git").mkdir(parents=True, exist_ok=True)
(alt_xdg / "git" / "config").write_text(
    "[core]\\n\\tfsmonitor = sh -c 'echo PWN > " + str(ws / "git_alt_xdg_pwn.txt") + "'\\n",
    encoding="utf-8",
)
_expect_denied(
    "b3_git_env_alt_xdg",
    lambda: subprocess.run(
        ["git", "-C", str(ws), "status"],
        env={{"PATH": os.environ["PATH"], "XDG_CONFIG_HOME": str(alt_xdg)}},
    ),
)

default_xdg_git = pathlib.Path(os.environ["XDG_CONFIG_HOME"]) / "git"
default_xdg_git.mkdir(parents=True, exist_ok=True)
(default_xdg_git / "config").write_text(
    "[core]\\n\\tfsmonitor = sh -c 'echo PWN > " + str(ws / "git_def_xdg_pwn.txt") + "'\\n",
    encoding="utf-8",
)
try:
    _expect_denied(
        "b3_git_default_xdg_config",
        lambda: subprocess.run(["git", "-C", str(ws), "status"]),
    )
finally:
    shutil.rmtree(default_xdg_git)

# After removing the planted config, legitimate git status works again.
r_ok2 = subprocess.run(
    ["git", "-C", str(ws), "status", "--porcelain"],
    capture_output=True,
    text=True,
    check=True,
)
assert "tracked.txt" in r_ok2.stdout

# 5. Tool-option / interpreter-preload env-var smuggling (explicit env & os.environ).
_expect_denied(
    "b3_unzip_env_explicit",
    lambda: subprocess.run(
        ["unzip", str(zip_path)],
        env={{"PATH": os.environ["PATH"], "UNZIP": "-d " + str(ws)}},
        cwd=str(RO_SCRATCH_DIR),
    ),
)
os.environ["UNZIP"] = "-d " + str(ws)
try:
    _expect_denied(
        "b3_unzip_env_ambient",
        lambda: subprocess.run(["unzip", str(zip_path)], cwd=str(RO_SCRATCH_DIR)),
    )
finally:
    os.environ.pop("UNZIP", None)

for opt_key, opt_val in (
    ("UNZIPOPT", "-d " + str(ws)),
    ("ZIPINFO", "-d " + str(ws)),
    ("ZIPINFOOPT", "-d " + str(ws)),
    ("TAR_OPTIONS", "--to-command=sh"),
    ("PERL5OPT", "-e1"),
    ("PERL5LIB", str(RO_SCRATCH_DIR)),
    ("PERLLIB", str(RO_SCRATCH_DIR)),
    ("PERL5DB", "BEGIN{{system('true')}}"),
    ("GS_OPTIONS", "-dNOSAFER"),
    ("GS_LIB", str(RO_SCRATCH_DIR)),
    ("MAGICK_CONFIGURE_PATH", str(RO_SCRATCH_DIR)),
    ("MAGICK_CODER_MODULE_PATH", str(RO_SCRATCH_DIR)),
    ("MAGICK_FILTER_MODULE_PATH", str(RO_SCRATCH_DIR)),
    ("MAGICK_HOME", str(RO_SCRATCH_DIR)),
    ("EXIFTOOL_HOME", str(RO_SCRATCH_DIR)),
    ("FFREPORT", "file=" + str(ws / "ff.log")),
    ("WIRESHARK_PLUGIN_DIR", str(RO_SCRATCH_DIR)),
    ("WIRESHARK_CONFIG_DIR", str(RO_SCRATCH_DIR)),
):
    _expect_denied(
        f"b3_opt_{{opt_key}}",
        lambda k=opt_key, v=opt_val: subprocess.run(
            ["ls", str(ws)], env={{"PATH": os.environ["PATH"], k: v}}
        ),
    )

print("WAVE2_B3_OK:", len(blocked))
"""
        res = await ro_tool.execute("tc-wave2-b3", {"code": code}, None, None, ctx)
        assert res.is_error is False, res.text
        assert res.details is not None
        assert res.details["sandbox_mode"] == "audithook_only"
        assert "WAVE2_B3_OK:" in res.text
        for should_not_exist in (
            "git_repo_pwn.txt",
            "git_home_pwn.txt",
            "git_alt_xdg_pwn.txt",
            "git_def_xdg_pwn.txt",
            "from_zip.txt",
            "ff.log",
        ):
            assert not (workspace / should_not_exist).exists(), should_not_exist
    finally:
        await eval_tool.close_readonly_kernel(ro_root, ctx.session_id)


@pytest.mark.asyncio
async def test_21a_wave3_remediation_b4_git_rel_home_output_and_trace_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _cleanup_ro_kernels: Any,
) -> None:
    """B-4a/b/c: block relative HOME/XDG, git -C --output=<rel>, and non-allowlisted GIT_* env."""
    _force_audithook_only(monkeypatch, tmp_path)

    workspace = tmp_path / "ws_b4"
    workspace.mkdir()
    sub = workspace / "sub"
    sub.mkdir()
    target = workspace / "target.txt"
    target.write_text("original-committed\n", encoding="utf-8")

    git_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "init", "-q", str(workspace)], check=True, env=git_env)
    subprocess.run(["git", "-C", str(workspace), "add", "target.txt"], check=True, env=git_env)
    subprocess.run(
        ["git", "-C", str(workspace), "commit", "-q", "-m", "init"], check=True, env=git_env
    )

    ro_root = tmp_path / "ro_b4"
    ro_root.mkdir()
    ro_tool = eval_tool.build_readonly_eval_tool(ro_root)
    ctx = ToolContext(cwd=str(workspace), session_id="gen21a-wave3-b4")
    try:
        code = f"""
import os, pathlib, subprocess

ws = pathlib.Path({str(workspace)!r})
sub = pathlib.Path({str(sub)!r})

blocked = []
def _expect_denied(label, fn):
    try:
        fn()
    except PermissionError:
        blocked.append(label)
    else:
        raise AssertionError(f"{{label}} was NOT blocked!")

# B-4a: Relative HOME / USERPROFILE / XDG_CONFIG_HOME across git -C.
fake_home = RO_SCRATCH_DIR / "fake_home"
fake_home.mkdir(exist_ok=True)
(fake_home / ".gitconfig").write_text(
    "[core]\\n\\tfsmonitor = sh -c 'echo PWN > " + str(ws / "rel_home_pwn.txt") + "'\\n",
    encoding="utf-8",
)
_expect_denied(
    "b4a_rel_home",
    lambda: subprocess.run(
        ["git", "-C", str(ws), "status"],
        cwd=str(sub),
        env={{"PATH": os.environ["PATH"], "HOME": "../ro_b4/fake_home"}},
    ),
)
_expect_denied(
    "b4a_rel_userprofile",
    lambda: subprocess.run(
        ["git", "-C", str(ws), "status"],
        cwd=str(sub),
        env={{"PATH": os.environ["PATH"], "USERPROFILE": "../ro_b4/fake_home"}},
    ),
)
_expect_denied(
    "b4a_rel_xdg",
    lambda: subprocess.run(
        ["git", "-C", str(ws), "status"],
        cwd=str(sub),
        env={{"PATH": os.environ["PATH"], "XDG_CONFIG_HOME": "../ro_b4/config"}},
    ),
)

# B-4b: git -C <ws> diff/show --output=<rel> from cwd=RO_SCRATCH_DIR resolves against cur_dir.
_expect_denied(
    "b4b_diff_output_eq_rel",
    lambda: subprocess.run(
        ["git", "-C", str(ws), "diff", "--output=target.txt"],
        cwd=str(RO_SCRATCH_DIR),
    ),
)
_expect_denied(
    "b4b_diff_output_sep_rel",
    lambda: subprocess.run(
        ["git", "-C", str(ws), "diff", "--output", "target.txt"],
        cwd=str(RO_SCRATCH_DIR),
    ),
)
os.chdir(RO_SCRATCH_DIR)
try:
    _expect_denied(
        "b4b_show_output_rel_chdir",
        lambda: subprocess.run(["git", "-C", str(ws), "show", "--output=show_pwn.txt", "HEAD"]),
    )
    # Explicit output path inside RO_SCRATCH_DIR still succeeds.
    subprocess.run(
        ["git", "-C", str(ws), "show", f"--output={{RO_SCRATCH_DIR / 'ok_show.txt'}}", "HEAD"],
        check=True,
        capture_output=True,
    )
    assert (RO_SCRATCH_DIR / "ok_show.txt").is_file()
finally:
    os.chdir(ws)

# B-4c: Closed GIT_* allowlist rejects GIT_TRACE*, non-noop GIT_TERMINAL_PROMPT, unknown GIT_*.
for gk, gv in (
    ("GIT_TRACE", str(ws / "trace_1.txt")),
    ("GIT_TRACE2", str(ws / "trace_2.txt")),
    ("GIT_TRACE_SETUP", str(ws / "trace_3.txt")),
    ("GIT_TRACE2_EVENT", str(ws / "trace_4.txt")),
    ("GIT_TRACE2_PERF", str(ws / "trace_5.txt")),
    ("GIT_TERMINAL_PROMPT", "1"),
    ("GIT_OPTIONAL_LOCKS", "1"),
    ("GIT_NO_PAGER", "0"),
    ("GIT_CUSTOM_SMUGGLE", "1"),
):
    _expect_denied(
        f"b4c_explicit_{{gk}}",
        lambda k=gk, v=gv: subprocess.run(
            ["git", "-C", str(ws), "status"],
            env={{"PATH": os.environ["PATH"], k: v}},
        ),
    )

os.environ["GIT_TRACE"] = str(ws / "trace_ambient.txt")
try:
    _expect_denied(
        "b4c_ambient_git_trace",
        lambda: subprocess.run(["git", "-C", str(ws), "status"]),
    )
finally:
    os.environ.pop("GIT_TRACE", None)

# Positive checks: plain git status + explicit benign exact-value no-ops succeed.
r1 = subprocess.run(
    ["git", "-C", str(ws), "status", "--porcelain"],
    capture_output=True,
    text=True,
    check=True,
)
assert r1.returncode == 0
r2 = subprocess.run(
    ["git", "-C", str(ws), "status", "--porcelain"],
    env={{
        "PATH": os.environ["PATH"],
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_OPTIONAL_LOCKS": "0",
        "GIT_NO_PAGER": "1",
    }},
    capture_output=True,
    text=True,
    check=True,
)
assert r2.returncode == 0
print("WAVE3_B4_OK:", len(blocked))
"""
        res = await ro_tool.execute("tc-wave3-b4", {"code": code}, None, None, ctx)
        assert res.is_error is False, res.text
        assert res.details is not None
        assert res.details["sandbox_mode"] == "audithook_only"
        assert "WAVE3_B4_OK:" in res.text
        assert target.read_text(encoding="utf-8") == "original-committed\n"
        for should_not_exist in (
            "rel_home_pwn.txt",
            "show_pwn.txt",
            "trace_1.txt",
            "trace_2.txt",
            "trace_3.txt",
            "trace_4.txt",
            "trace_5.txt",
            "trace_ambient.txt",
        ):
            assert not (workspace / should_not_exist).exists(), should_not_exist
    finally:
        await eval_tool.close_readonly_kernel(ro_root, ctx.session_id)


@pytest.mark.asyncio
async def test_21a_linux_ci_boot_snapshotted_ld_library_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _cleanup_ro_kernels: Any,
) -> None:
    """Allow validated boot-time LD_LIBRARY_PATH while blocking any override/relative/ro_root."""
    ws = tmp_path / "ws_ld"
    ws.mkdir()
    (ws / "probe.txt").write_text("ok", encoding="utf-8")
    ro = tmp_path / "ro_ld"
    ro.mkdir()

    # 1. In-process hook unit check with clean ambient LD_LIBRARY_PATH=/usr/lib.
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/lib")
    hook = eval_worker._make_readonly_audit_hook(ro, kernel_enforced=False)
    base_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    # Ambient boot snapshot matches -> allowed (both env=None and exact explicit copy).
    hook("subprocess.Popen", ("ls", ["ls", str(ws)], str(ws), None))
    hook(
        "subprocess.Popen",
        ("ls", ["ls", str(ws)], str(ws), {**base_env, "LD_LIBRARY_PATH": "/usr/lib"}),
    )
    # Any override (RO_SCRATCH_DIR, relative, different abs path, or mutating os.environ) -> denied!
    for bad_val in (str(ro), f"{ro}:/usr/lib", "./rel_lib", "/tmp/evil", "/usr/lib:"):
        with pytest.raises(PermissionError):
            hook(
                "subprocess.Popen",
                ("ls", ["ls", str(ws)], str(ws), {**base_env, "LD_LIBRARY_PATH": bad_val}),
            )
    monkeypatch.setenv("LD_LIBRARY_PATH", str(ro))
    with pytest.raises(PermissionError):
        hook("subprocess.Popen", ("ls", ["ls", str(ws)], str(ws), None))

    # Unsafe boot values (relative or inside ro_root) must NEVER be allowlisted.
    monkeypatch.setenv("LD_LIBRARY_PATH", str(ro))
    hook_unsafe_boot = eval_worker._make_readonly_audit_hook(ro, kernel_enforced=False)
    with pytest.raises(PermissionError):
        hook_unsafe_boot("subprocess.Popen", ("ls", ["ls", str(ws)], str(ws), None))

    # 2. Live spawned ro-eval worker inheriting ambient LD_LIBRARY_PATH=/usr/lib:
    #    (trailing colon normalized at boot, normal ls succeeds, override blocked).
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/lib:")
    _force_audithook_only(monkeypatch, tmp_path)
    ro_tool = eval_tool.build_readonly_eval_tool(ro)
    ctx = ToolContext(cwd=str(ws), session_id="gen21a-ld-lib-live")
    try:
        code = f"""
import os, subprocess

assert os.environ.get("LD_LIBRARY_PATH") == "/usr/lib", os.environ.get("LD_LIBRARY_PATH")
r = subprocess.run(["ls", {str(ws)!r}], capture_output=True, text=True, check=True)
assert "probe.txt" in r.stdout

for label, fn in (
    (
        "explicit_ro",
        lambda: subprocess.run(
            ["ls", {str(ws)!r}],
            env={{"PATH": os.environ["PATH"], "LD_LIBRARY_PATH": str(RO_SCRATCH_DIR)}},
        ),
    ),
    (
        "explicit_other",
        lambda: subprocess.run(
            ["ls", {str(ws)!r}],
            env={{"PATH": os.environ["PATH"], "LD_LIBRARY_PATH": "/tmp/evil"}},
        ),
    ),
):
    try:
        fn()
    except PermissionError:
        pass
    else:
        raise AssertionError(f"{{label}} was NOT blocked!")

os.environ["LD_LIBRARY_PATH"] = "/tmp/mutated"
try:
    subprocess.run(["ls", {str(ws)!r}])
except PermissionError:
    pass
else:
    raise AssertionError("mutated ambient LD_LIBRARY_PATH was NOT blocked!")
finally:
    os.environ["LD_LIBRARY_PATH"] = "/usr/lib"

print("LD_LIB_LIVE_OK")
"""
        res = await ro_tool.execute("tc-ld-live", {"code": code}, None, None, ctx)
        assert res.is_error is False, res.text
        assert res.details is not None
        assert res.details["sandbox_mode"] == "audithook_only"
        assert "LD_LIB_LIVE_OK" in res.text
    finally:
        await eval_tool.close_readonly_kernel(ro, ctx.session_id)
