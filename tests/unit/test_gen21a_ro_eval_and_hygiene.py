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
import sqlite3
import sys
import time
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

        async def _fake_unavailable() -> str:
            return "simulated nested sandbox"

        monkeypatch.setattr(
            confinement, "shell_sandbox_unavailable_reason_async", _fake_unavailable
        )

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
            assert max(wire_im.size) == eval_tool.EVAL_IMAGE_DEFAULT_EDGE == 1024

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


@pytest.mark.asyncio
async def test_21a_live_cpython_310_ro_eval_and_script(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _cleanup_ro_kernels: Any,
) -> None:
    """Exercise real CPython 3.10.20 worker boot, confinement, show_image(), and zero lop leak."""
    py310 = Path(
        "/Users/damian/.local/share/uv/python/cpython-3.10.20-macos-aarch64-none/bin/python3.10"
    )
    if not py310.is_file():
        pytest.skip("Host CPython 3.10.20 binary not installed")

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
    finally:
        await eval_tool.close_readonly_kernel(ro_root, ctx.session_id)


# ===========================================================================
# Slice 21B — Perception Caps & UNCOMMITTED_SCRATCHPAD_DELIVERABLE Hygiene
# ===========================================================================


@pytest.mark.asyncio
async def test_21b_output_limits_and_per_tool_image_default_edge(
    tmp_path: Path, _cleanup_ro_kernels: Any
) -> None:
    assert builtin.EVAL_OUTPUT_LIMIT_CHARS == 8 * 1024
    assert builtin.TOOL_OUTPUT_LIMIT_CHARS == 8 * 1024
    assert builtin.BASH_OUTPUT_LIMIT_CHARS == builtin.EXEC_OUTPUT_LIMIT_CHARS == 4 * 1024
    assert eval_tool.EVAL_IMAGE_DEFAULT_EDGE == 1024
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
