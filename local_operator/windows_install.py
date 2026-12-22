"""Replace a uv-tool install on Windows while it is running, with a way back.

Windows will not delete a file that is running, and ``lop update`` always is: its own
interpreter lives in the environment uv has to replace. Measured on windows-latest with
uv 0.14: ``uv tool install --force`` deletes most of that environment, stops at
``Scripts`` with "Access is denied", and leaves a ``lop`` that cannot start.

A running file can still be RENAMED within its volume. So the new version is first
installed into ``swap/<id>/new`` and checked there, while lop keeps working. Then the
old one is renamed out of uv's way into ``swap/<id>/old`` and uv installs again in place,
because an environment is full of its own path. The renaming takes a moment; that second
install took 13 to 37 s on GitHub's Windows runners, and lop cannot start until it ends.

BEING KILLED MUST NEVER COST ANYONE THEIR LOP. Two rules give that:

* ``lop.exe`` is missing for exactly as long as the environment is not whole. It is the
  first thing moved out and the last thing put in, whichever way the swap ends.
* Whenever it is missing, ``lop.cmd`` stands beside it. Typing ``lop`` finds that
  instead, and it uses the Python of the finished copy in ``swap/<id>/new`` to settle
  the swap (:func:`recover`) and then runs the command that was typed.

What has moved is read from the folders, never remembered, so settling can itself be
killed and started again. Git Bash does not look for ``.cmd`` files, so a shell script
named plainly ``lop`` stands there too; npm leaves the same pair for the same reason.

POSIX never comes here: it installs beside the running build and moves a pointer
(:func:`local_operator.update.install_into_generation`).
"""

from __future__ import annotations

import contextlib
import errno
import gc
import importlib
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import tomllib
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from local_operator import install_transaction
from local_operator.atomic_files import atomic_write_bytes, is_link, replace_file
from local_operator.install_transaction import InstallTransactionError
from local_operator.wakes.lock import _try_lock

logger = logging.getLogger(__name__)

#: Under the stable root, so on the profile's volume and with short paths: a deep
#: package file already sits near Windows' 260-character limit where it is.
WORK_DIRNAME = "swap"
_JOURNAL = "swap.json"
#: The journal as undoing needs it, written while there was still room on the disk.
_UNDO_JOURNAL = "undo.json"
#: Says a ``lop.cmd`` is ours. ``scripts/install.ps1`` looks for it too.
STUB_MARK = "lop-update-recovery"
#: How long settling waits for a scanner or a closing process to let go of a file.
_PATIENCE_S = 15.0
#: The same for a uv that a killed update left running; it installs from a warm cache.
_UV_PATIENCE_S = 300.0
#: An installer that failed with less room than this left had too little: lop needs more.
_ROOM_BYTES = 200 * 1024 * 1024


#: Runs the installer with an environment, bounded and reaped, and returns its exit code.
Installer = Callable[[list[str], dict[str, str]], int]
#: ``environment -> why it cannot be used, or ""``.
Check = Callable[[Path], str]


def manual_command(version: str) -> str:
    """What to run by hand, from a shell, with every lop process closed."""
    pin = f"=={version}" if version else ""
    return f"uv tool install --force --refresh-package local-operator local-operator{pin}"


def release_launcher() -> None:
    """Stop this process from keeping ``lop.exe`` open; called first by ``cli.main``.

    ``lop.exe`` starts Python with itself as ``sys.path[0]``, for the one ``__main__``
    already running. ``importlib.metadata`` looks for packages there too, and then holds
    the file open for as long as the process lives. An open file cannot be renamed, so
    any running lop would stop every update.
    """
    kept = [entry for entry in sys.path if not entry.lower().endswith(".exe")]
    if kept == sys.path:
        return
    sys.path[:] = kept
    # An import may have opened it already. This forgets the reader, but its cache refers
    # to itself, so only the collector closes the file, and an idle lop may not run it.
    importlib.invalidate_caches()
    gc.collect()


def _advice(version: str, exc: BaseException | None = None) -> str:
    if _disk_full(exc):  # uv would delete the working lop before it ran out again
        return "Free some disk space, then type lop update again."
    return (
        "Close every lop window and background service, then run:\n"
        f"  {manual_command(version)}\n"
        'If that says "Access is denied", something is still open: close it and run the '
        "same command again."
    )


def _disk_full(exc: BaseException | None) -> bool:
    return isinstance(exc, OSError) and exc.errno == errno.ENOSPC


def replace_running_install(
    root: Path,
    *,
    version: str,
    stable_root: Path,
    attempts: Sequence[list[str]],
    install: Installer,
    check: Check,
    admit: Callable[[], None],
) -> None:
    """Install ``version`` over the environment at ``root`` or leave it as it was.

    An empty ``version`` means whatever the commands themselves resolve.

    ``attempts`` are installer commands, tried in order until one gives an environment
    that ``check`` accepts. ``admit`` raises if a session is busy; it is asked right
    before the swap, because preparing takes long enough for one to start. The caller
    holds the install lock throughout.
    """
    work = stable_root / WORK_DIRNAME
    settle_earlier(work, root, version)
    attempt = work / uuid.uuid4().hex[:6]
    try:
        launchers = _launchers(root)
        attempt.mkdir(parents=True)
        for place in (root, launchers[0].parent):
            if attempt.stat().st_dev != place.stat().st_dev:
                raise InstallTransactionError(f"{place} is on another drive than {stable_root}")
            os.path.relpath(attempt, place)  # ValueError where no path leads across
        argv = _rehearse(attempt / "new", attempts, install, check)
        admit()
        swap = _Swap(
            attempt=str(attempt),
            root=str(root),
            launchers=str(launchers[0].parent),
            names=[launcher.name for launcher in launchers],
            version=version,
        )
    except BaseException as exc:
        shutil.rmtree(attempt, ignore_errors=True)  # nothing of the old version is in it
        if not isinstance(exc, (OSError, ValueError, InstallTransactionError)):
            raise
        raise InstallTransactionError(
            f"could not prepare the new version, so nothing was changed: {exc}\n"
            f"{_advice(version, exc)}"
        ) from exc
    logger.warning(
        "Replacing the running install. If this is interrupted, type lop and it repairs itself."
    )
    with _uninterrupted():
        try:
            swap.begin()
            swap.take_out_old()
            directories = _uv_directories(root.parent, attempt / "bin")
            problem = _run(install, argv, directories) or check(root)
            if problem:
                raise InstallTransactionError(problem)
            swap.accept_new()
        except BaseException as exc:
            swap.settle()
            _discard(attempt)
            if not isinstance(exc, (OSError, ValueError, InstallTransactionError)):
                raise
            raise InstallTransactionError(
                f"could not replace the running install, so the previous version was put back: "
                f"{exc}\n{_advice(version, exc)}"
            ) from exc
    # ``old`` stays until the next update: this process still imports from it.
    _discard(attempt / "new")


@contextmanager
def _uninterrupted() -> Iterator[None]:
    """Keep Ctrl-C from landing between two moves.

    The console sends it to uv as well, which then fails and is undone like any other
    failure, so it still cancels the update. A function and not ``SIG_IGN``, which a
    child would inherit on POSIX. Only the main thread receives it or may ask.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    names = [name for name in ("SIGINT", "SIGBREAK") if hasattr(signal, name)]
    before = {name: signal.signal(getattr(signal, name), lambda *_: None) for name in names}
    try:
        yield
    finally:
        for name, handler in before.items():
            signal.signal(getattr(signal, name), handler)


@dataclass
class _Swap:
    """One swap, as its journal describes it. Every step can be repeated after a kill."""

    attempt: str
    root: str
    launchers: str
    names: list[str]
    version: str
    #: Whose files are at ``root``: "old" (perhaps not all of them), "new" (perhaps not
    #: all of them), or "done": the new version, whole and checked.
    holds: str = "old"

    @classmethod
    def load(cls, attempt: Path) -> _Swap | None:
        """The swap in ``attempt``, or ``None`` if its journal is gone or damaged."""
        try:
            return cls(**json.loads((attempt / _JOURNAL).read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError) as exc:
            logger.debug("no usable journal in %s: %s", attempt, exc)
            return None

    def _save(self, holds: str, name: str = _JOURNAL) -> None:
        data = json.dumps({**asdict(self), "holds": holds}).encode()
        atomic_write_bytes(Path(self.attempt, name), data, fsync=True)
        self.holds = holds  # only now: a full disk may have refused it

    def _stubs(self) -> Iterator[tuple[Path, str]]:
        """``lop.cmd`` and ``lop`` (for Git Bash), and the same for ``local-operator``.

        They say what to run by hand before they start the repair, because nothing after
        that can be relied on to: its Python, its code or its journal may be damaged.
        """
        folder = Path(self.launchers)
        python = Path(self.attempt, "new/tools/local-operator/Scripts/python.exe")
        in_cmd, in_shell = _from_beside(folder, python)
        code_in_cmd, code_in_shell = _from_beside(folder, Path(self.attempt, "code"))
        notice = "An update of lop has not finished. Please wait. If lop does not start, run:"
        by_hand = manual_command(self.version)
        for launcher in self.names:
            name = launcher.removesuffix(".exe")
            # The .exe first: it is back, or was never gone, if a stub outlives a swap.
            yield folder / f"{name}.cmd", (
                f"@rem {STUB_MARK}\r\n"
                f'@if exist "%~dp0{launcher}" "%~dp0{launcher}" %* & exit /b\r\n'
                f"@echo {notice} 1>&2\r\n"
                f"@echo   {by_hand} 1>&2\r\n"
                f'@if not exist "{in_cmd}" exit /b 1\r\n'
                # ``(goto)`` ends the batch file, not the line. This file is deleted on the
                # way, and cmd would come back for it: "The batch file cannot be found."
                f'@(goto) 2>nul & "{in_cmd}" "{code_in_cmd}" "%~dp0." {name} '
                f'"{self.version}" %*\r\n'
            )
            yield folder / name, (
                f"#!/bin/sh\n# {STUB_MARK}\n"
                'here=$(cd "$(dirname "$0")" && pwd)\n'
                f'[ -e "$here/{launcher}" ] && exec "$here/{launcher}" "$@"\n'
                f'echo "{notice}" >&2\n'
                f'echo "  {by_hand}" >&2\n'
                f'[ -e "{in_shell}" ] || exit 1\n'
                f'exec "{in_shell}" "{code_in_shell}" "$here" {name} "{self.version}" "$@"\n'
            )

    def begin(self) -> None:
        """Write the journal and the stand-ins, while lop is still whole."""
        for path, _text in self._stubs():
            if path.exists() and not _is_stub(path):
                raise InstallTransactionError(f"{path} is in the way; move or rename it")
        _copy_code(Path(self.attempt, "code"))
        self._save("old", _UNDO_JOURNAL)
        self._save("old")
        for path, text in self._stubs():
            atomic_write_bytes(path, text.encode("utf-8"), mode=0o755, fsync=True)

    def take_out_old(self) -> None:
        old, root = Path(self.attempt, "old"), Path(self.root)
        for name in self.names:
            launcher = Path(self.launchers, name)
            _insist(lambda: _move(launcher, old / "bin" / launcher.name))
        _insist(lambda: _move(root, old / "env"))
        # Without this, a module this process first needs from here on would come from
        # the new version and meet the old version's modules already in memory.
        _import_from(root, old / "env")
        self._save("new")

    def accept_new(self) -> None:
        """The new version is whole and checked: from here on the swap only goes forward."""
        _point_receipt(Path(self.root), Path(self.launchers))
        self._save("done")
        self.settle()

    def settle(self) -> None:
        """Finish or undo whatever is left, from any state a kill can leave behind."""
        folder = Path(self.launchers)
        try:
            if self.holds == "done":
                _insist(lambda: _move(Path(self.attempt, "bin"), folder))
            elif not all((folder / name).exists() for name in self.names):
                with self._uv_idle():
                    self._undo()
            # Otherwise every launcher is there, so the environment is whole: nothing had
            # moved yet, everything is back, or uv was run by hand since.
        except OSError as exc:
            remedy = "Close every other lop window and background service"
            if _disk_full(exc):
                remedy = "Free some disk space"
            raise InstallTransactionError(
                f"the update stopped partway and could not be settled: {exc}\nNothing is lost. "
                f"{remedy}, then type lop again."
            ) from exc
        for path, _text in self._stubs():
            if path.exists() and _is_stub(path):
                with contextlib.suppress(OSError):  # harmless beside its .exe
                    path.unlink()
        Path(self.attempt, _JOURNAL).unlink(missing_ok=True)

    def _undo(self) -> None:
        old, root = Path(self.attempt, "old"), Path(self.root)
        if self.holds == "new":
            # Out of the way first: mixed with the old files it would be neither version.
            _insist(lambda: _move(root, Path(self.attempt, "failed")))
            # Renamed and not written: a full disk may be why the update failed.
            _insist(lambda: replace_file(*self._undo_journal()))
            self.holds = "old"
        _insist(lambda: _move(old / "env", root))
        _import_from(old / "env", root)
        _insist(lambda: _move(old / "bin", Path(self.launchers)))

    def _undo_journal(self) -> tuple[Path, Path]:
        return Path(self.attempt, _UNDO_JOURNAL), Path(self.attempt, _JOURNAL)

    @contextmanager
    def _uv_idle(self) -> Iterator[None]:
        """Hold uv's own lock on its tools folder.

        Killing an update does not stop the uv it had started, and what that still
        writes must not land among the files being put back.
        """
        fd = os.open(Path(self.root).parent / ".lock", os.O_RDWR | os.O_CREAT)
        try:
            deadline = time.monotonic() + _UV_PATIENCE_S
            while not _try_lock(fd):
                if time.monotonic() >= deadline:
                    raise OSError("uv is still running")
                time.sleep(0.2)
            yield
        finally:
            os.close(fd)


#: Everything settling a swap imports, all of it standard library otherwise.
_RECOVERY_CODE = (
    "atomic_files.py",
    "install_transaction.py",
    "operator/keychain.py",
    "operator/macos/keyagent.py",
    "operator/trust.py",
    "operator/verify.py",
    "paths.py",
    "procstate.py",
    "wakes/lock.py",
    "windows_install.py",
)
_RECOVERY_MAIN = """\
import sys
from pathlib import Path

from local_operator.windows_install import recover

raise SystemExit(recover(Path(__file__).resolve().parents[1], sys.argv[1:]))
"""


def _copy_code(folder: Path) -> None:
    """Put this version's recovery code in ``folder``, to be run as ``python folder``.

    The version being installed cannot be relied on for it: it may be an older one that
    has none, or a newer one that no longer reads this journal.
    """
    package = Path(__file__).resolve().parent
    for name in _RECOVERY_CODE:
        target = folder / "local_operator" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        # Empty on purpose: the package's own would import much more than is copied.
        (target.parent / "__init__.py").touch()
        atomic_write_bytes(target, (package / name).read_bytes(), fsync=True)
    atomic_write_bytes(folder / "__main__.py", _RECOVERY_MAIN.encode(), fsync=True)


def _from_beside(folder: Path, target: Path) -> tuple[str, str]:
    """``target`` as a script in ``folder`` can spell it, in ``cmd`` and in ``sh``.

    ``cmd`` reads a file in the console's code page, so a user name like "José" must not
    be spelled out. The way from one folder to the other rarely holds it.
    """
    path, windows, shell = os.path.relpath(target, folder), "%~dp0", "$here/"
    if not path.isascii() and target.is_relative_to(Path.home()):
        path = str(target.relative_to(Path.home()))
        windows, shell = "%USERPROFILE%\\", "$USERPROFILE/"
    return (
        windows + path.replace("/", "\\").replace("%", "%%"),
        shell + path.replace("\\", "/"),
    )


def settle_earlier(work: Path, root: Path, version: str = "") -> None:
    """Settle an interrupted swap, then delete what finished ones left behind.

    Without a usable journal the launchers decide: while they are all there the
    environment at ``root`` is whole, so nothing in the attempt is needed any more.

    A copy some process still runs is kept: a TUI that updated itself imports from its
    old files until it closes. Its ``python.exe`` cannot be deleted while it runs, so
    :func:`_discard` tries that first.
    """
    for attempt in list(work.iterdir()) if work.is_dir() else ():
        swap = _Swap.load(attempt)
        if swap is not None:
            swap.settle()
        elif not _has_launchers(root):
            raise _unsettleable(attempt, version)
        _discard(attempt)


def _discard(folder: Path) -> None:
    """Delete ``folder`` unless a process still runs from an environment in it."""
    try:
        for python in folder.rglob("Scripts/python.exe"):
            python.unlink()
    except OSError:
        return
    shutil.rmtree(folder, ignore_errors=True)


def _unsettleable(attempt: Path, version: str) -> InstallTransactionError:
    return InstallTransactionError(
        f"an update stopped partway and its record in {attempt} is missing or damaged.\n"
        f"{_advice(version)}"
    )


def _is_stub(path: Path) -> bool:
    return STUB_MARK in path.read_text(encoding="utf-8", errors="replace")


def _insist(step: Callable[[], None]) -> None:
    """Repeat ``step`` while something holds a file. Giving up leaves a settleable state."""
    deadline = time.monotonic() + _PATIENCE_S
    while True:
        try:
            return step()
        except OSError:
            if time.monotonic() >= deadline:
                raise
        time.sleep(0.5)


def _move(source: Path, target: Path) -> None:
    """Move a file or folder into ``target``, joining what an earlier try already moved.

    A folder goes in one rename unless a file in it is running or open. Then its entries
    go one by one, so only the few folders with loaded libraries are taken apart.
    """
    if not os.path.lexists(source):
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    if is_link(source) or not source.is_dir():
        replace_file(source, target)
        return
    if not os.path.lexists(target):
        try:
            os.rename(source, target)
            return
        except OSError:
            pass
    target.mkdir(exist_ok=True)
    for name in os.listdir(source):
        _move(source / name, target / name)
    with contextlib.suppress(OSError):  # an empty folder someone stands in is harmless
        os.rmdir(source)


def _launchers(root: Path) -> list[Path]:
    """The ``lop.exe`` files on PATH, as uv recorded them when it made them."""
    receipt = tomllib.loads((root / "uv-receipt.toml").read_text(encoding="utf-8"))
    found = [Path(entry["install-path"]) for entry in receipt["tool"]["entrypoints"]]
    if not found or len({path.parent for path in found}) != 1:
        raise ValueError("uv's receipt does not name one launcher directory")
    return found


def _has_launchers(root: Path) -> bool:
    try:
        return all(launcher.exists() for launcher in _launchers(root))
    except (OSError, ValueError):
        return False


def _point_receipt(root: Path, folder: Path) -> None:
    """Record in uv's receipt where the launchers are about to be.

    uv puts them in a folder of ours, so that ``lop.exe`` cannot appear on PATH before
    the environment behind it is finished and checked.
    """
    path = root / "uv-receipt.toml"
    names = [launcher.name for launcher in _launchers(root)]

    def replaced(match: re.Match[str]) -> str:
        name = Path(tomllib.loads(f"x = {match[1]}")["x"]).name
        return f"install-path = {json.dumps((folder / name).as_posix(), ensure_ascii=False)}"

    text = re.sub(
        r"""install-path = ("(?:[^"\\\n]|\\.)*"|'[^'\n]*')""", replaced, path.read_text("utf-8")
    )
    atomic_write_bytes(path, text.encode("utf-8"))
    if _launchers(root) != [folder / name for name in names]:
        raise ValueError("uv's receipt could not be updated")


def _uv_directories(tools: Path, launchers: Path) -> dict[str, str]:
    # On PATH, or uv tells the user to add a directory that is about to disappear.
    path = os.pathsep.join((os.environ.get("PATH", ""), str(launchers)))
    return {
        **os.environ,
        "PATH": path,
        "UV_TOOL_DIR": str(tools),
        "UV_TOOL_BIN_DIR": str(launchers),
    }


def _run(install: Installer, argv: list[str], env: dict[str, str]) -> str:
    """Run the installer and return why it failed, or ``""``."""
    code = install(argv, env)
    if code and shutil.disk_usage(Path(env["UV_TOOL_DIR"]).anchor).free < _ROOM_BYTES:
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
    return f"installer exited {code}" if code else ""


def _rehearse(
    where: Path, attempts: Sequence[list[str]], install: Installer, check: Check
) -> list[str]:
    """Install into ``where`` and return the command that produced a working copy."""
    problem = "no installer command"
    for argv in attempts:
        problem = _run(install, argv, _uv_directories(where / "tools", where / "bin"))
        problem = problem or check(where / "tools/local-operator")
        if not problem:
            return argv
        shutil.rmtree(where, ignore_errors=True)
        logger.warning("%s: %s", " ".join(argv), problem)
    raise InstallTransactionError(problem)


def _import_from(before: Path, after: Path) -> None:
    """Point this process's import paths at the same files in their new place."""

    def moved(entry: Any) -> Any:
        try:
            return str(after / Path(entry).relative_to(before))
        except (TypeError, ValueError):
            return entry

    sys.path[:] = [moved(entry) for entry in sys.path]
    for module in list(sys.modules.values()):
        search = getattr(module, "__path__", None)
        if isinstance(search, list):
            search[:] = [moved(entry) for entry in search]
    sys.path_importer_cache.clear()
    importlib.invalidate_caches()


def recover(attempt: Path, arguments: Sequence[str]) -> int:
    """What ``lop.cmd`` runs while ``lop.exe`` is missing: settle the swap, then run lop.

    The Python is the one in ``swap/<id>/new``, which a kill never leaves half-done. The
    code is the copy :func:`_copy_code` made.
    """
    folder, name, *rest = arguments
    version = rest.pop(0) if rest and not rest[0].startswith("-") else ""
    launcher = Path(folder, f"{name}.exe")
    stable_root = attempt.parents[1]
    settling = "settle an interrupted update"

    def settle(timeout: float) -> None:
        with install_transaction.transaction(stable_root, operation=settling, timeout=timeout):
            swap = _Swap.load(attempt)
            if swap is not None:
                print("An update of lop was interrupted. Repairing it...", file=sys.stderr)
                with _uninterrupted():
                    swap.settle()
            elif not launcher.exists():
                raise _unsettleable(attempt, version)

    try:
        try:
            settle(0)
        except install_transaction.LockBusy:
            print("lop is being updated. Waiting for that to finish...", file=sys.stderr)
            settle(install_transaction.INSTALLER_TIMEOUT_S)
    except InstallTransactionError as exc:
        print(exc, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    child = subprocess.Popen([str(launcher), *rest])
    with _uninterrupted():  # Ctrl-C is for the lop just started, not for this
        return child.wait()
