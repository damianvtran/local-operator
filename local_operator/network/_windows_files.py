"""Native no-follow I/O for mesh pulls; Windows has no directory fds or openat.

Trust only the configured root's resolved ancestry, as in sync.WriteScope. Keep
all directory handles open without SHARE_DELETE through the child open, and
inspect the actual object before handing that same handle to the binary CRT.
"""

from __future__ import annotations

import ctypes
import errno
import hashlib
import os
import re
import secrets
from contextlib import ExitStack, contextmanager
from functools import cache
from pathlib import Path
from typing import Any, Iterator

_READ = 0x80000000  # GENERIC_READ
_WRITE = 0x40000000  # GENERIC_WRITE
_DELETE = 0x00010000
_SHARE_READ = 1
_SHARE_WRITE = 2
_DELETE_ON_CLOSE = 0x04000000
_CREATE_NEW = 1
_OPEN_EXISTING = 3
_OPEN_ALWAYS = 4
_NOFOLLOW = 0x00200000  # FILE_FLAG_OPEN_REPARSE_POINT
_BACKUP = 0x02000000  # FILE_FLAG_BACKUP_SEMANTICS permits directory handles
_DIRECTORY = 0x10
_REPARSE = 0x400
_DISK = 1
_DEVICE = re.compile(r"CON(?:IN\$|OUT\$)?|CLOCK\$|PRN|AUX|NUL|(?:COM|LPT)[0-9¹²³]", re.IGNORECASE)


def valid_component(name: str) -> bool:
    """Check *before* joining: a drive, stream or device isn't an ordinary leaf.

    Windows also strips trailing spaces/dots and recognises DOS devices with
    extensions. ntpath.isreserved isn't available on all supported Pythons.
    """
    return (
        bool(name)
        and not name.endswith((".", " "))
        and not any(ord(c) < 32 or c in '\\/:*?"<>|' for c in name)
        and not _DEVICE.fullmatch(name.partition(".")[0].rstrip(" "))
    )


@cache
def _kernel() -> Any:
    # Delay all Windows-only imports/bindings so the validation and pinned-walk
    # contract can also be exercised on non-Windows CI.
    kernel = getattr(ctypes, "WinDLL")("kernel32", use_last_error=True)
    ptr, dword = ctypes.c_void_p, ctypes.c_uint32
    kernel.CreateFileW.argtypes = [ctypes.c_wchar_p, dword, dword, ptr, dword, dword, ptr]
    kernel.CreateFileW.restype = ptr
    kernel.GetFileInformationByHandle.argtypes = [ptr, ptr]
    kernel.GetFileType.argtypes = [ptr]
    kernel.SetFileInformationByHandle.argtypes = [ptr, dword, ptr, dword]
    kernel.CloseHandle.argtypes = [ptr]
    return kernel


def _error() -> OSError:
    return getattr(ctypes, "WinError")(getattr(ctypes, "get_last_error")())


def _open(
    path: Path,
    *,
    directory: bool = False,
    writable: bool = False,
    mode: int = _OPEN_EXISTING,
    share_write: bool = False,
    temporary: bool = False,
) -> int:
    kernel = _kernel()
    handle = kernel.CreateFileW(
        str(path),
        _READ | (_WRITE | _DELETE if writable else 0),
        0 if writable else _SHARE_READ | (_SHARE_WRITE if share_write else 0),
        None,
        mode,
        _NOFOLLOW | (_BACKUP if directory else 0) | (_DELETE_ON_CLOSE if temporary else 0),
        None,
    )
    if handle == ctypes.c_void_p(-1).value:
        raise _error()
    try:
        # BY_HANDLE_FILE_INFORMATION is thirteen DWORDs. Only a directory can
        # be a parent; a part must not be another name for an unrelated file.
        info = (ctypes.c_uint32 * 13)()
        if not kernel.GetFileInformationByHandle(handle, ctypes.byref(info)):
            raise _error()
        if (
            kernel.GetFileType(handle) != _DISK
            or info[0] & _REPARSE
            or bool(info[0] & _DIRECTORY) != directory
            or (writable and info[10] != 1)
        ):
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES))
        return handle
    except BaseException:
        kernel.CloseHandle(handle)
        raise


@contextmanager
def pinned(
    anchor: Path, directory: Path, *, create: bool = False, rename_target: bool = False
) -> Iterator[None]:
    """No recursive mkdir: each newly created parent must itself pass the walk."""
    parts = directory.relative_to(anchor).parts
    if not all(map(valid_component, parts)):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES))
    with ExitStack() as stack:
        close = _kernel().CloseHandle
        path = anchor
        handle = _open(path, directory=True)
        for name in parts:
            stack.callback(close, handle)
            path /= name
            try:
                handle = _open(path, directory=True)
            except FileNotFoundError:
                if not create:
                    raise
                try:
                    path.mkdir()
                except FileExistsError:
                    pass  # A concurrent pull may have made it; check the handle either way.
                handle = _open(path, directory=True)
        if rename_target:
            # IopOpenLinkOrRenameTarget opens the final directory for FILE_ADD_FILE.
            # Before sharing writes, keep it nonempty: NTFS cannot turn a directory
            # with a child into a junction. The exclusive child lives through the
            # rename, even for a brand-new store. Overlap the two no-delete pins so
            # the directory never becomes replaceable; ancestors stay read-only.
            try:
                guard = path / f".pull-{secrets.token_hex(16)}.tmp"
                stack.callback(close, _open(guard, writable=True, mode=_CREATE_NEW, temporary=True))
                shared = _open(path, directory=True, share_write=True)
            finally:
                close(handle)
            handle = shared
        stack.callback(close, handle)
        yield


def open_regular(
    anchor: Path, path: Path, *, part: bool = False, create: bool = False, journal: bool = False
) -> int:
    if create and not part:
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES))
    with pinned(anchor, path.parent, create=create):
        return _leaf_fd(
            path,
            writable=part,
            mode=_OPEN_ALWAYS if create else _OPEN_EXISTING,
            share_write=journal,
        )


def _leaf_fd(
    path: Path, *, writable: bool = False, mode: int = _OPEN_EXISTING, share_write: bool = False
) -> int:
    """Caller holds the parent chain until the CRT owns the checked handle."""
    import msvcrt

    if not valid_component(path.name):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES))
    handle = _open(path, writable=writable, mode=mode, share_write=share_write)
    try:
        flags = getattr(os, "O_BINARY", 0) | (os.O_RDWR if writable else os.O_RDONLY)
        return getattr(msvcrt, "open_osfhandle")(handle, flags)
    except BaseException:
        _kernel().CloseHandle(handle)  # The CRT takes ownership only on success.
        raise


@contextmanager
def held_directory(path: Path) -> Iterator[None]:
    """Hold ``path``, a real folder and no link, so another program can't swap it.

    A read-access handle without write sharing is enough: Windows refuses another
    program's rename or delete of the folder, and refuses even FILE_WRITE_ATTRIBUTES.
    What a caller opens inside by path is then inside.
    """
    if not valid_component(path.name):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES))
    handle = _open(path, directory=True)
    try:
        yield
    finally:
        _kernel().CloseHandle(handle)


def open_file_in_held(path: Path) -> int:
    """A read-only descriptor for a regular file, no link, in a held folder."""
    return _leaf_fd(path)


def _set_info(fd: int, kind: int, info: Any) -> None:
    import msvcrt

    handle = getattr(msvcrt, "get_osfhandle")(fd)
    if not _kernel().SetFileInformationByHandle(
        handle, kind, ctypes.byref(info), ctypes.sizeof(info)
    ):
        raise _error()


def discard(fd: int) -> None:
    # FileDispositionInfo: remove the checked file on close, not a replacement
    # someone could install between closing the CRT descriptor and unlinking.
    _set_info(fd, 4, ctypes.c_ubyte(1))


def _publish(fd: int, target: Path) -> None:
    # FILE_RENAME_INFO has an ABI-aligned HANDLE and a variable WCHAR tail.
    # The target directory is pinned; never follow or replace an existing leaf.
    encoded = str(target).encode("utf-16-le")

    class RenameInfo(ctypes.Structure):
        _fields_ = [
            ("replace", ctypes.c_uint32),
            ("root", ctypes.c_void_p),
            ("length", ctypes.c_uint32),
            ("name", ctypes.c_ubyte * (len(encoded) + 2)),
        ]

    info = RenameInfo()
    info.length = len(encoded)
    info.name[: len(encoded)] = encoded
    _set_info(fd, 3, info)  # FileRenameInfo


def _verified_leaf(path: Path, sha256: str, *, cache_hit: bool = False) -> bool:
    """A digest-shaped filename alone isn't evidence of a cache hit."""
    try:
        fd = _leaf_fd(path)
    except FileNotFoundError:
        return False
    with os.fdopen(fd, "rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != sha256:
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        if cache_hit:
            from local_operator.remote_files.cache import touch

            touch(path)  # Both the leaf and its parents are still pinned.
    return True


def cache_hit(anchor: Path, path: Path, sha256: str) -> bool:
    try:
        with pinned(anchor, path.parent):
            return _verified_leaf(path, sha256, cache_hit=True)
    except FileNotFoundError:
        return False


def sweep(anchor: Path, directory: Path, cutoff: float) -> None:
    with pinned(anchor, directory):
        with os.scandir(directory) as entries:
            for entry in entries:
                if not re.fullmatch(r"[0-9a-f]{64}\.part", entry.name):
                    continue
                try:
                    fd = _leaf_fd(directory / entry.name, writable=True)
                    try:
                        if os.fstat(fd).st_mtime < cutoff:
                            discard(fd)
                    finally:
                        os.close(fd)
                except OSError:
                    continue  # In use, already removed or unsafe: leave it alone.


def publish(fd: int, anchor: Path, target: Path, sha256: str, sidecar: bytes) -> None:
    """Adopt the exclusively held, already verified part without reopening it.

    AttachmentStore.adopt_file reopens and renames a pathname, which would lose
    the guarantee that the object verified by _transfer is the one we publish.
    On Windows retain the exclusive handle until publication or discard.
    """
    with pinned(anchor, target.parent, create=True, rename_target=True):
        exists = _verified_leaf(target, sha256)
        if not exists:
            _publish(fd, target)
        meta = target.with_suffix(".json")
        try:
            metadata = _leaf_fd(meta, writable=True, mode=_CREATE_NEW)
        except FileExistsError:
            os.close(_leaf_fd(meta))  # Only a plain file is a valid existing sidecar.
        else:
            with os.fdopen(metadata, "wb") as output:
                try:
                    output.write(sidecar)
                    output.flush()
                except OSError:
                    discard(metadata)
                    raise
        if exists:
            discard(fd)
