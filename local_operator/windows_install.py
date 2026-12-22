"""Replace a uv-tool install on Windows while it is running, with a way back.

Windows will not delete a file that is running, and ``lop update`` always is: its own
interpreter lives in the environment uv has to replace. Measured on windows-latest with
uv 0.14: ``uv tool install --force`` deletes most of that environment, stops at
``Scripts`` with "Access is denied", and leaves a ``lop`` that cannot start.

A running file can still be RENAMED within its volume. So the new version is first
installed somewhere else, to prove that it downloads, builds and starts. Only then is
every file of the old one renamed out of uv's way and the install repeated in place,
from uv's warm cache, in a few seconds. Any failure renames the old files back.

POSIX never comes here: it installs beside the running build and moves a pointer
(:func:`local_operator.update.install_into_generation`).
"""

from __future__ import annotations

import importlib
import logging
import os
import shutil
import sys
import tomllib
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from local_operator.atomic_files import replace_file
from local_operator.install_transaction import InstallTransactionError

logger = logging.getLogger(__name__)

#: Under the stable root, so on the profile's volume and with short paths: a deep
#: package file already sits near Windows' 260-character limit where it is.
WORK_DIRNAME = "swap"

#: ``(argv, env) -> exit code``: runs the installer, bounded and reaped.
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
    sys.path[:] = [entry for entry in sys.path if not entry.lower().endswith(".exe")]
    importlib.invalidate_caches()  # drops a handle that an import already took


def _advice(version: str) -> str:
    return (
        "Close every lop window and background service, then run:\n"
        f"  {manual_command(version)}\n"
        'If that says "Access is denied", something is still open: close it and run the '
        "same command again."
    )


def replace_running_install(
    root: Path,
    *,
    version: str,
    stable_root: Path,
    attempts: Sequence[list[str]],
    install: Installer,
    check: Check,
) -> None:
    """Install ``version`` over the environment at ``root`` or leave it as it was.

    An empty ``version`` means whatever the commands themselves resolve.

    ``attempts`` are installer commands, tried in order until one gives an environment
    that ``check`` accepts. The caller holds the install lock.
    """
    work = stable_root / WORK_DIRNAME
    _discard_earlier(work)
    attempt = work / uuid.uuid4().hex[:6]
    try:
        launchers = _launchers(root)
        attempt.mkdir(parents=True)
        if attempt.stat().st_dev != root.stat().st_dev:
            raise InstallTransactionError(
                f"the install at {root} is on another drive than {stable_root}"
            )
        argv = _rehearse(attempt / "new", attempts, install, check)
    except (OSError, ValueError, InstallTransactionError) as exc:
        shutil.rmtree(attempt, ignore_errors=True)
        raise InstallTransactionError(
            f"could not prepare the new version, so nothing was changed: {exc}\n"
            f"{_advice(version)}"
        ) from exc
    logger.warning(
        "Replacing the running install. If this is interrupted, close lop and run: %s",
        manual_command(version),
    )
    try:
        with _set_aside(root, launchers, attempt / "old"):
            code = install(argv, _uv_directories(root.parent, launchers[0].parent))
            problem = f"installer exited {code}" if code else check(root)
            if problem:
                raise InstallTransactionError(problem)
    except _NotRestored:
        raise
    except (OSError, InstallTransactionError) as exc:
        shutil.rmtree(attempt, ignore_errors=True)
        raise InstallTransactionError(
            f"could not replace the running install, so the previous version was put back: "
            f"{exc}\n{_advice(version)}"
        ) from exc
    # The old files stay until the next update: this process still imports from them.


def _discard_earlier(work: Path) -> None:
    """Delete what earlier updates set aside, except a copy some process still runs.

    A TUI that updated itself keeps importing from its old files until it closes. Its
    ``python.exe`` cannot be deleted while it runs, so that is tried first and settles it.
    """
    for attempt in work.iterdir() if work.is_dir() else ():
        try:
            (attempt / "old/env/Scripts/python.exe").unlink(missing_ok=True)
        except OSError:
            continue
        shutil.rmtree(attempt, ignore_errors=True)


def _launchers(root: Path) -> list[Path]:
    """The ``lop.exe`` files on PATH, as uv recorded them when it made them."""
    receipt = tomllib.loads((root / "uv-receipt.toml").read_text(encoding="utf-8"))
    found = [Path(entry["install-path"]) for entry in receipt["tool"]["entrypoints"]]
    if not found or len({path.parent for path in found}) != 1:
        raise ValueError("uv's receipt does not name one launcher directory")
    return found


def _uv_directories(tools: Path, launchers: Path) -> dict[str, str]:
    # On PATH, or uv tells the user to add a directory that is about to disappear.
    path = os.pathsep.join((str(launchers), os.environ.get("PATH", "")))
    return {
        **os.environ,
        "PATH": path,
        "UV_TOOL_DIR": str(tools),
        "UV_TOOL_BIN_DIR": str(launchers),
    }


def _rehearse(
    where: Path, attempts: Sequence[list[str]], install: Installer, check: Check
) -> list[str]:
    """Install into ``where`` and return the command that produced a working copy."""
    problem = "no installer command"
    for argv in attempts:
        code = install(argv, _uv_directories(where / "tools", where / "bin"))
        problem = f"installer exited {code}" if code else check(where / "tools/local-operator")
        shutil.rmtree(where, ignore_errors=True)
        if not problem:
            return argv
        logger.warning("%s: %s", " ".join(argv), problem)
    raise InstallTransactionError(problem)


class _NotRestored(InstallTransactionError):
    """The old files could not all be put back; the message says where they are."""


@contextmanager
def _set_aside(root: Path, launchers: list[Path], old: Path) -> Iterator[None]:
    """Move every file of the install into ``old``, and back if the block fails.

    File by file, because Windows refuses to rename a DIRECTORY that holds a running
    file. This process keeps importing from the moved files: without that, a module it
    first needs after the swap would come from the new version and meet the old
    version's modules already in memory.
    """
    moved: list[tuple[Path, Path]] = []
    environment, commands = old / "env", old / "bin"
    cleared = False

    def move(source: Path, target: Path) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        replace_file(source, target)
        moved.append((source, target))

    try:
        for folder, _folders, names in os.walk(root):
            for name in names:
                source = Path(folder, name)
                move(source, environment / source.relative_to(root))
        for launcher in launchers:
            if launcher.exists():
                move(launcher, commands / launcher.name)
        cleared = True
        _import_from(root, environment)
        _remove_empty(root)
        yield
    except BaseException:
        if cleared:
            # Everything of ours is out, so what is there now is the failed install's.
            # Left in place it would mix two versions' files.
            shutil.rmtree(root, ignore_errors=True)
        try:
            _put_back(moved, old)
        finally:
            _import_from(environment, root)
        raise


def _put_back(moved: list[tuple[Path, Path]], old: Path) -> None:
    failed = 0
    for source, target in reversed(moved):
        try:
            source.parent.mkdir(parents=True, exist_ok=True)
            replace_file(target, source)
        except OSError:
            logger.warning("could not put back %s", source, exc_info=True)
            failed += 1
    if failed:
        raise _NotRestored(
            f"the update failed and {failed} file(s) of the previous version could not be put "
            f"back (they are in {old}). {_advice('')}"
        )


def _remove_empty(root: Path) -> None:
    """Drop the emptied folders, so uv starts clean. One in use is left for uv."""
    for folder, _folders, _names in os.walk(root, topdown=False):
        try:
            os.rmdir(folder)
        except OSError:
            continue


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
