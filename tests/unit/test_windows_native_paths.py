"""Everyday paths that raised or silently did nothing on a real Windows machine.

Every test here runs the real call on whichever platform it is on; none pretends to be
another one. Linux and macOS show the behaviour is unchanged, and the native Windows
job (``xplat-probe-windows``) is where the Windows half is proved. The scan in
``test_windows_posix_calls.py`` finds the NAMES Windows lacks; this checks that what
replaced them works.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from local_operator import procstate

WINDOWS = procstate.is_windows()

#: A child that starts a grandchild, prints its pid and then hangs.
_TREE = (
    "import subprocess, sys, time;"
    "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)']);"
    "print(c.pid, flush=True); time.sleep(120)"
)


def _gone(pid: int) -> bool:
    deadline = time.monotonic() + 20
    while procstate.pid_alive(pid):
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)
    return True


def test_a_private_write_lands_whole_and_replaces(tmp_path: Path) -> None:
    from local_operator.atomic_files import atomic_write_bytes

    target = tmp_path / "private.json"
    for data in (b"first", b"second"):
        atomic_write_bytes(target, data, mode=0o600)
        assert target.read_bytes() == data
    assert os.listdir(tmp_path) == ["private.json"]
    if not WINDOWS:
        assert target.stat().st_mode & 0o777 == 0o600


def test_a_read_only_mode_does_not_block_the_next_write(tmp_path: Path) -> None:
    """Python 3.13 gave Windows an ``fchmod`` that sets read-only, which it must not use."""
    from local_operator.atomic_files import atomic_write_bytes

    target = tmp_path / "sealed"
    atomic_write_bytes(target, b"1", mode=0o400)
    atomic_write_bytes(target, b"2", mode=0o400)
    assert target.read_bytes() == b"2"


def test_the_first_message_can_record_where_a_session_came_from(tmp_path: Path) -> None:
    from local_operator import resume

    session = tmp_path / "sessions" / "0123456789ab"
    session.mkdir(parents=True)
    resume.mark_session_origin(session, "user")
    assert resume.session_origin(session) == "user"


@pytest.mark.parametrize("which", ["store", "outbox"])
def test_a_hub_lock_excludes_a_second_holder_and_is_released(
    which: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.hub_sync import outbox, store

    module = outbox if which == "outbox" else store
    monkeypatch.setattr(module, "LOCK_WAIT_S", 0.2)
    lock = (
        outbox.Outbox(tmp_path)._locked
        if which == "outbox"
        else store.StatusStore(tmp_path)._locked
    )
    with lock() as first:
        assert first
        with lock() as second:
            assert not second
    with lock() as again:
        assert again


def test_a_blocking_lock_waits_for_its_holder(tmp_path: Path) -> None:
    import threading

    from local_operator.wakes import lock

    path = tmp_path / "queue.lock"
    held = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    waiting = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    order: list[str] = []

    def wait() -> None:
        lock._lock(waiting)
        order.append("waiter")
        lock._unlock(waiting)

    lock._lock(held)
    thread = threading.Thread(target=wait)
    thread.start()
    try:
        time.sleep(0.3)
        order.append("holder")
    finally:
        lock._unlock(held)
        thread.join(timeout=20)
        os.close(held)
        os.close(waiting)
    assert order == ["holder", "waiter"]


def test_free_space_is_a_number_here(tmp_path: Path) -> None:
    from local_operator.session.runtime import park_pressure

    free = park_pressure._free_bytes(str(tmp_path))
    assert free is not None and free > 0


def test_ecosystem_instructions_are_read_byte_for_byte(tmp_path: Path) -> None:
    from local_operator import ecosystem_instructions

    path = tmp_path / "AGENTS.md"
    path.write_bytes(b"one\r\ntwo\x1athree\n")
    # Text mode would drop the \r and stop at Ctrl-Z on Windows.
    assert ecosystem_instructions._read_bounded(path) == ("one\r\ntwo\x1athree\n", False)


@pytest.mark.parametrize("home", [False, True], ids=["absolute", "from-home"])
@pytest.mark.parametrize("separator", [os.pathsep, ":"], ids=["platform", "documented"])
def test_a_path_list_setting_takes_every_documented_form(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, separator: str, home: bool
) -> None:
    """``C:\\...`` was cut in two, and the fix for that lost ``~/one.md:~/two.md``."""
    from local_operator import ecosystem_instructions
    from local_operator.guard import ask_diagnosis
    from local_operator.skills import api

    files = [tmp_path / "one.md", tmp_path / "two.md"]
    roots = [tmp_path / "a", tmp_path / "b"]
    for path in files:
        path.write_text("x", encoding="utf-8")
    for path in roots:
        path.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))

    def spelled(paths: list[Path]) -> str:
        return separator.join(f"~/{path.name}" if home else str(path) for path in paths)

    monkeypatch.setenv(ecosystem_instructions.ECOSYSTEM_INSTRUCTIONS_ENV, spelled(files))
    monkeypatch.setenv(api._EXTRA_ROOTS_ENV, spelled(roots))
    assert ecosystem_instructions.ecosystem_instruction_files() == files
    assert ask_diagnosis._ecosystem_instruction_targets(tmp_path) == files
    assert api._ecosystem_roots(tmp_path) == roots
    assert ask_diagnosis._installed_skill_roots(tmp_path, tmp_path)[-2:] == roots


@pytest.mark.parametrize(
    ("text", "parts"),
    [
        ("/a:/b", ["/a", "/b"]),
        (r"C:\a;D:\b", [r"C:\a", r"D:\b"]),
        (r"C:\a:D:\b", [r"C:\a", r"D:\b"]),
        ("C:/a:/b:D:/c", ["C:/a", "/b", "D:/c"]),
        ("C:\\", ["C:\\"]),
        (r"\\?\C:\a;\\host\share:c", [r"\\?\C:\a", r"\\host\share", "c"]),
        (" ;;: ", []),
    ],
)
def test_only_a_drive_letter_keeps_its_colon_on_windows(
    monkeypatch: pytest.MonkeyPatch, text: str, parts: list[str]
) -> None:
    from local_operator import path_lists

    monkeypatch.setattr(procstate, "is_windows", lambda: True)
    assert path_lists.split_path_list(text) == [Path(part) for part in parts]


def test_writers_racing_for_one_file_all_land(tmp_path: Path) -> None:
    import threading

    from local_operator.atomic_files import atomic_write_bytes

    target, failures = tmp_path / "shared.json", []
    start = threading.Barrier(2)

    def write(data: bytes) -> None:
        start.wait()
        for _ in range(25):
            try:
                atomic_write_bytes(target, data, mode=0o600)
            except OSError as exc:
                failures.append(exc)
            time.sleep(0.005)

    threads = [threading.Thread(target=write, args=(name * 4096,)) for name in (b"a", b"b")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not failures
    assert target.read_bytes() in (b"a" * 4096, b"b" * 4096)
    assert os.listdir(tmp_path) == ["shared.json"]


def test_a_network_command_that_times_out_takes_its_children_with_it() -> None:
    from local_operator.tui import network_cli

    child = subprocess.Popen(
        [sys.executable, "-c", _TREE], stdout=subprocess.PIPE, text=True, start_new_session=True
    )
    assert child.stdout is not None
    grandchild = int(child.stdout.readline())
    network_cli._reap_group(child)
    child.communicate(timeout=20)
    assert _gone(grandchild)


def test_a_parked_monitor_probe_is_stopped_with_its_children() -> None:
    from local_operator.wakes import supervisor

    async def run() -> int:
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            _TREE,
            stdout=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        assert proc.stdout is not None
        grandchild = int(await proc.stdout.readline())
        await supervisor._reap_probe(proc)
        assert proc.returncode is not None
        return grandchild

    assert _gone(asyncio.run(run()))


def test_a_renamed_file_is_synced_or_the_platform_has_no_way_to(tmp_path: Path) -> None:
    from local_operator.network import store

    store.sync_renamed_entry(tmp_path)  # opening a directory is EACCES on Windows
    if not WINDOWS:
        with pytest.raises(OSError):
            store.sync_renamed_entry(tmp_path / "missing")


def test_a_finished_write_is_not_reported_as_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows syncs no folder and no read-only file; each raised or gave up in silence."""
    from local_operator.guard import session_scope
    from local_operator.session import compression

    session = tmp_path / "sessions" / ("a" * 12)
    session.mkdir(parents=True)
    session_scope._atomic_write_binding(tmp_path, session.name, {"scope": "x"})
    synced: list[int] = []
    monkeypatch.setattr(compression, "_fsync_fd", lambda fd: synced.append(os.fsync(fd) or 1))
    path = session / "archive"
    path.write_bytes(b"x")
    compression._fsync_file(path)
    assert synced == [1]


@pytest.mark.skipif(not WINDOWS, reason="elsewhere directory descriptors do this")
def test_a_skill_is_read_without_following_a_link_or_being_swapped(tmp_path: Path) -> None:
    """Editing a skill crashed here; what makes it work must not weaken the check."""
    from local_operator.hub_sync import skill_adoption

    junction = getattr(__import__("_winapi"), "CreateJunction")
    outside, skill = tmp_path / "outside", tmp_path / "skill"
    outside.mkdir()
    (outside / "secret.txt").write_bytes(b"not ours")
    (skill / "scripts").mkdir(parents=True)
    (skill / "SKILL.md").write_bytes(b"a\r\n")
    (skill / "scripts" / "run.py").write_bytes(b"b")
    entries = {entry.path: entry.data for entry in skill_adoption.read_tree(skill).entries}
    assert entries == {"SKILL.md": b"a\r\n", "scripts/run.py": b"b"}
    with skill_adoption._open_folder(skill), pytest.raises(PermissionError):
        skill.rename(tmp_path / "moved")
    junction(str(outside), str(skill / "scripts" / "linked"))
    with pytest.raises(skill_adoption.AdoptionError):
        skill_adoption.read_tree(skill)
    junction(str(outside), str(tmp_path / "root"))
    with pytest.raises(skill_adoption.AdoptionError):
        skill_adoption.read_tree(tmp_path / "root")


def test_what_windows_cannot_do_is_refused_in_words(tmp_path: Path) -> None:
    from local_operator.network import mailqueue

    assert mailqueue.queue_supported() is not WINDOWS


@pytest.mark.skipif(not WINDOWS, reason="reads a real Windows access list")
def test_an_open_access_list_is_refused_and_an_inherited_private_one_is_not() -> None:
    """The mode bits say 0o666 for both files, so only the access list can tell."""
    import tempfile

    from local_operator.operator.trust import private_path_refusal

    # The profile's own temp directory: private to this account by inheritance, which
    # is what a real config directory is.
    with tempfile.TemporaryDirectory() as name:
        path = Path(name) / "index.sqlite"
        path.write_bytes(b"x")
        assert private_path_refusal("index", path) is None
        subprocess.run(
            ["icacls", str(path), "/grant", "*S-1-1-0:(R)"], check=True, capture_output=True
        )
        assert private_path_refusal("index", path)


@pytest.mark.skipif(not WINDOWS, reason="directory sharing handles are Windows-only")
def test_a_held_folder_cannot_be_swapped_or_attribute_written(tmp_path: Path) -> None:
    """Without write sharing, Windows refuses both a swap and FILE_WRITE_ATTRIBUTES."""
    import ctypes

    from local_operator.network import _windows_files

    folder, moved = tmp_path / "held", tmp_path / "moved"
    folder.mkdir()
    kernel = getattr(ctypes, "WinDLL")("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = [
        ctypes.c_wchar_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    kernel.CreateFileW.restype = ctypes.c_void_p
    with _windows_files.held_directory(folder):
        with pytest.raises(PermissionError):
            kernel.CreateFileW(
                str(folder),
                0x100,  # FILE_WRITE_ATTRIBUTES
                0x7,  # FILE_SHARE_READ | WRITE | DELETE
                None,
                3,  # OPEN_EXISTING
                0x02000000 | 0x00200000,  # BACKUP_SEMANTICS | OPEN_REPARSE_POINT
                None,
            )
        with pytest.raises(PermissionError):
            os.replace(folder, moved)
    os.replace(folder, moved)  # released: the same call now works
