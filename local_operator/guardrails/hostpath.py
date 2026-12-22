"""One path spelling for Guard, whatever the host filesystem calls its files.

WHY. Every rule in this package reasons about paths as text: absolute means
"starts with ``/``", components are split on ``/``, containment is a ``/``
prefix. On Windows none of that held. ``C:\\Users\\me\\.local-operator`` read
as a RELATIVE name, nothing was ever inside a backslash root, and deleting the
state root, ``config.yml`` or ``$HOME`` ranked LOW (measured on a real Windows
runner, run 50899537921). Patching each of the several hundred sites would
leave the next one to fail OPEN again, so the spelling changes instead, once,
at the boundary.

THE SPELLING. ``lop`` runs commands through Git for Windows' bash
(``tools.builtin.resolve_bash_shell``), whose own absolute spelling of
``C:\\Users\\me`` is ``/c/Users/me``. Inside this package a Windows path is
always written that way:

=============================  ==========================
host, shell or tool spelling   spelling inside Guard
=============================  ==========================
``C:\\Users\\me``, ``c:/Users/me``   ``/c/Users/me``
``/C/Users/me``, ``/mnt/c/Users/me``  ``/c/Users/me``
``\\\\?\\C:\\Users\\me``             ``/c/Users/me``
``\\\\server\\share\\x``             ``/unc/server/share/x``
=============================  ==========================

THE BOUNDARY.

* :func:`internal` turns any host spelling into Guard's; :func:`native` turns
  it back for the few APIs that take a path and are not ``os`` (``open``,
  ``subprocess``, SQLite rows, ``pathlib``). Both are idempotent.
* :data:`os` is what the guard modules import INSTEAD of the standard ``os``.
  On Windows it is a facade whose path functions take either spelling and
  return Guard's, and whose filesystem calls reach the real file. So a call
  site written for POSIX is correct on Windows without knowing about it.

NETWORK SHARES. Rating a command must not contact a host the command names: the
lookup can stall for 20 s, and Windows offers the user's credentials to the
server that answers. So the facade never opens a share unless this session
already lives on it (:meth:`WindowsPaths.foreign`). Everything else on a share
is text: ``exists`` says no, ``realpath`` resolves ``..`` alone, and a call that
must open something raises :class:`OffHost`.

INVARIANT: on macOS and Linux :data:`os` IS the standard module and the
converters return their argument, so nothing here can change a verdict there.
``tests/unit/guardrails/test_windows_guard_paths.py`` pins that, the table
above, and that no guard module goes around this boundary.
"""

from __future__ import annotations

import errno
import functools
import glob as _glob
import os as _host_os
import posixpath
import re
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

#: A drive anchor: ``C:\\``, ``C:/`` or a bare ``C:``.
_DRIVE_RE = re.compile(r"([A-Za-z]):(?=/|$)")
#: ``C:name``: relative to a per-drive working directory this process cannot see.
_DRIVE_RELATIVE_RE = re.compile(r"([A-Za-z]):(?![\\/]|$)")
#: The mount spellings of a drive: MSYS ``/c``, Cygwin ``/cygdrive/c`` (also
#: under ``/proc``) and WSL ``/mnt/c`` (the last-resort shell).
_MOUNT_RE = re.compile(r"/(?:(?:proc/)?cygdrive/|mnt/)?([A-Za-z])(?=/|$)")
#: Win32 file (``\\?\``) and device (``\\.\``) namespace prefixes.
_NAMESPACE_RE = re.compile(r"//[?.]/+(UNC/+)?", re.IGNORECASE)
#: The NT object prefix a raw reparse point holds. Only with backslashes: the
#: same characters with slashes are the shell glob ``/??/``.
_NT_PREFIX = "\\??\\"
_UNC_RE = re.compile(r"//([^/]+)(?:/+([^/]+))?")
#: Share names that ARE a local drive (``\\localhost\C$``).
_ADMIN_SHARE_RE = re.compile(r"([A-Za-z])\$")
#: Where Guard writes a network share. Not a drive letter, so it cannot
#: collide with one, and a single leading slash, so the ``//`` collapsing the
#: resolver does everywhere cannot turn a share into a local path.
UNC_ROOT = "/unc"
_UNC_INTERNAL_RE = re.compile(r"/unc/([^/]+)(?:/([^/]+))?", re.IGNORECASE)
_ANCHOR_RE = re.compile(r"/(?:[a-z]|unc(?:/[^/]+(?:/[^/]+)?)?)/?", re.IGNORECASE)
#: Characters that mean a word is more than one path (shell or script text).
#: Its backslashes may be escapes, so they are not rewritten.
_NOT_ONE_PATH_RE = re.compile(r"['\"`\n\r;|&<>]")
#: A drive or share path inside other text (source code, a quoted command).
#: Doubled backslashes are string-literal escapes for one separator.
_EMBEDDED_RE = re.compile(
    r"(?:(?<![A-Za-z0-9])[A-Za-z]:(?=[\\/])|~(?=\\)|\\\\(?=[^\\\s'\"]))[^\s'\"`;|&<>(){}]*"
)
#: ``scheme://``. Two letters or more: ``C://x`` is a drive.
_URL_RE = re.compile(r"\b([A-Za-z][\w+.-]+):/{2,}")
_GLUED_DRIVE_RE = re.compile(r"([A-Za-z0-9])([A-Za-z]:[\\/])")
#: How ``cmd`` and PowerShell, which bash can start, write the home directory.
_NATIVE_HOME_RE = re.compile(r"%USERPROFILE%|\$\{?env:(?:USERPROFILE|HOME)\}?", re.IGNORECASE)
#: Past MAX_PATH the Win32 calls need the ``\\?\`` form unless the machine
#: opted in to long paths. A guard that cannot stat a deep path must not
#: conclude the path is absent.
_LONG_PATH = 240


class OffHost(PermissionError):
    """A path on a network share Guard does not open; ``filename`` is its text."""


class Anchored(NamedTuple):
    """A word's text after its leading path anchor was rewritten."""

    text: str
    #: How far every character after the anchor moved.
    shift: int


class WindowsPaths:
    """Spelling rules for one Windows host. ``raw`` is an ``os``-shaped module
    that takes native paths: the real one, or a stand-in a test provides."""

    def __init__(self, raw: Any = _host_os) -> None:
        self.raw = raw
        self._settled: set[str] = set()

    # -- network shares -----------------------------------------------------
    @staticmethod
    def _share_of(text: str) -> str | None:
        """The share an internal path is on, or None for a path on a drive."""
        share = _UNC_INTERNAL_RE.match(text)
        return None if share is None else share.group(0).casefold()

    def settle(self, path: str) -> None:
        """Record that this session works in ``path``, so its share may be opened."""
        if (share := self._share_of(self.internal(path))) is not None:
            self._settled.add(share)

    def foreign(self, path: str) -> bool:
        """Is ``path`` on a share this session does not already live on?"""
        share = self._share_of(self.internal(path))
        if share is None or share in self._settled:
            return False
        env = self.raw.environ
        lived = [env.get(n) for n in ("USERPROFILE", "HOME", "LOCAL_OPERATOR_CONFIG_DIR")]
        lived.append(self.raw.getcwd())
        return share not in {self._share_of(self.internal(p)) for p in lived if p}

    # -- facts about the host ----------------------------------------------
    def _drive(self) -> str:
        """The drive a rooted path without one (``\\Users\\me``) lands on."""
        return self.raw.environ.get("SystemDrive", "C:")[:1].lower() or "c"

    def _is_this_host(self, server: str) -> bool:
        name = server.casefold()
        if re.fullmatch(r"127(?:\.\d{1,3}){3}", name):
            return True  # all of 127/8 is this machine
        return name in {"localhost", "::1", "0--1.ipv6-literal.net", "."} or (
            name == self.raw.environ.get("COMPUTERNAME", "").casefold() != ""
        )

    @functools.cached_property
    def _shell_root(self) -> str:
        """The directory Git for Windows' bash shows as ``/``."""
        import shutil

        found = shutil.which("bash") or ""
        folded = found.replace("/", "\\").casefold()
        for tail in ("\\usr\\bin\\bash.exe", "\\bin\\bash.exe"):
            if folded.endswith(tail) and "\\system32\\" not in folded:
                return found[: -len(tail)].replace("/", "\\")
        return self.raw.environ.get("ProgramFiles", "C:\\Program Files") + "\\Git"

    @functools.cached_property
    def _temp(self) -> str:
        """Where bash's ``/tmp`` really is (Git for Windows mounts the user's)."""
        import tempfile

        return tempfile.gettempdir()

    # -- spellings -----------------------------------------------------------
    def internal(self, path: str) -> str:
        """``path`` in Guard's spelling; relative paths only change separator."""
        if not path:
            return path
        if path.startswith(_NT_PREFIX):
            path = "\\\\?\\" + path[len(_NT_PREFIX) :]
        rooted = path[0] == "\\" and path[1:2] not in ("\\", "/")
        text = path.replace("\\", "/")
        if rooted:
            return f"/{self._drive()}{text}"
        space = _NAMESPACE_RE.match(text)
        if space is not None:
            rest = text[space.end() :]
            text = f"//{rest}" if space.group(1) else rest
            if _DRIVE_RE.match(text) is None and not space.group(1):
                # ``\\?\Volume{…}``, ``\\.\PhysicalDrive0``: no path a rule
                # here can compare. Kept under the share root, never relative.
                return f"{UNC_ROOT}/?/{rest}"
        drive = _DRIVE_RE.match(text) or _DRIVE_RELATIVE_RE.match(text)
        if drive is not None:
            rest = text[drive.end() :]
            return f"/{drive.group(1).lower()}" + (
                f"/{rest.lstrip('/')}" if rest and rest[0] == "/" else rest and f"/{rest}"
            )
        if text.startswith("//") and not text.startswith("///"):
            return self._share(text)
        mount = _MOUNT_RE.match(text)
        if mount is not None:
            return f"/{mount.group(1).lower()}{text[mount.end() :]}"
        return text

    def _share(self, text: str) -> str:
        unc = _UNC_RE.match(text)
        if unc is None:
            return "/"
        server, share = unc.group(1), unc.group(2) or ""
        rest = text[unc.end() :]
        if len(server) == 1 and server.isalpha():
            # ``//c/Users``: a doubled slash in front of a drive far more often
            # than a one-letter server, and the drive is the reading to protect.
            return f"/{server.lower()}{text[3:]}"
        admin = _ADMIN_SHARE_RE.fullmatch(share)
        if admin is not None and self._is_this_host(server):
            return f"/{admin.group(1).lower()}{rest}"
        return f"{UNC_ROOT}/{server.lower()}" + (f"/{share.lower()}{rest}" if share else rest)

    def native(self, path: str) -> str:
        """``path`` as Windows spells it, for an API that is not :data:`os`."""
        text = self.internal(path)
        if not text.startswith("/"):
            return text.replace("/", "\\")
        share = _UNC_INTERNAL_RE.match(text)
        if share is not None:
            if share.group(1) == "?":
                return "\\\\?\\" + text[share.end(1) + 1 :].replace("/", "\\")
            return "\\\\" + text[len(UNC_ROOT) + 1 :].replace("/", "\\")
        drive = _MOUNT_RE.match(text)
        if drive is not None:
            rest = text[drive.end() :].replace("/", "\\")
            return f"{drive.group(1).upper()}:{rest or chr(92)}"
        if text == "/tmp" or text.startswith("/tmp/"):
            return self._temp + text[len("/tmp") :].replace("/", "\\")
        return self._shell_root + text.replace("/", "\\")

    def anchor(self, text: str) -> Anchored | None:
        """``text``, an expanded shell WORD, with a leading host anchor rewritten.

        A word is not always a path: ``s:/a:/b:`` is a sed script and
        ``C:/tool -x "a\\"b"`` a nested command. Only an unmistakable anchor is
        rewritten, and the backslashes after it only when nothing in the word
        could make them escapes; the word is spelled in full where it is USED
        as a path (:func:`internal`).
        """
        slashes = text.replace("\\", "/", 4)
        if _DRIVE_RE.match(slashes) and len(text) > 2:
            if ":" in text[2:]:
                return None
            cut = 2
        elif _NAMESPACE_RE.match(slashes) or (
            text.startswith("\\\\") and re.match(r"\\\\[\w.$-]+[\\/]+[\w.$-]", text)
        ):
            space = _NAMESPACE_RE.match(slashes)
            cut = space.end() if space is not None else 2
            if space is not None and _DRIVE_RE.match(text[cut:].replace("\\", "/")):
                cut += 2
        elif text[:1] == "/" and (mount := _MOUNT_RE.match(text)) is not None:
            if mount.group(0) == f"/{mount.group(1).lower()}":
                return None
            cut = mount.end()
        else:
            return None
        if _NOT_ONE_PATH_RE.search(text) is None:
            new = self.internal(text)
        else:
            stub = self.internal(text[:cut] + "/x")
            new = stub[: -len("/x")] + "/" + text[cut:].lstrip("\\/")
        return Anchored(new, len(new) - len(text))

    def mentions(self, text: str) -> str:
        """``text`` with every drive or share path inside it in Guard's spelling."""

        def one(match: re.Match[str]) -> str:
            found = match.group(0)
            lead = "\\\\" if found.startswith("\\\\") else ""
            body = re.sub(r"\\+", "/", found[len(lead) :])
            return self.internal(lead + body)

        return _EMBEDDED_RE.sub(one, _NATIVE_HOME_RE.sub("~", text))

    # -- filesystem ------------------------------------------------------------
    def _landing(self, text: str) -> str:
        """``text`` with each ``..`` applied as the shell's programs apply it.

        Win32 drops ``x/..`` as text, before it looks anything up. MSYS follows
        ``x`` first, as POSIX does, and fails when ``x`` is missing. Guard asks
        what the COMMAND will reach, so it needs the second answer.
        """
        parts = text.split("/")
        if ".." not in parts:
            return text
        if not text.startswith("/"):
            parts = self.internal(self.raw.getcwd()).split("/") + parts
        here = ""
        for part in parts:
            if part in ("", "."):
                continue
            if part != "..":
                here += f"/{part}"
                continue
            if self.foreign(here):
                here = posixpath.dirname(here).rstrip("/")
                continue
            found = self.native(here or f"/{self._drive()}")
            if not self.raw.path.isdir(found):
                raise FileNotFoundError(errno.ENOENT, "a component before '..' is missing", text)
            real = self.internal(self.raw.path.realpath(found)).rstrip("/")
            here = posixpath.dirname(real).rstrip("/")
        return here or "/"

    def fs(self, path: Any) -> Any:
        """``path`` for a Win32 call: native, and past MAX_PATH extended."""
        if isinstance(path, (int, bytes)) or path is None:
            return path
        landed = self._landing(self.internal(self.raw.fspath(path)))
        if self.foreign(landed):
            raise OffHost(errno.EACCES, "Guard does not open this network share", landed)
        text = self.native(landed)
        if len(text) < _LONG_PATH or text.startswith("\\\\?\\"):
            return text
        if ".." in text.split("\\") or not re.match(r"[A-Z]:\\|\\\\", text):
            return text  # ``\\?\`` paths are taken literally, ``..`` included
        return "\\\\?\\UNC" + text[1:] if text.startswith("\\\\") else "\\\\?\\" + text


class _Entry:
    """An ``os.DirEntry`` in Guard's spelling, answering as a POSIX one would."""

    __slots__ = ("_entry", "_host", "name", "path")

    def __init__(self, entry: Any, parent: str, host: WindowsPaths) -> None:
        self._entry = entry
        self._host = host
        self.name: str = entry.name
        self.path = posixpath.join(parent, entry.name)

    def __fspath__(self) -> str:
        return self.path

    def _junction(self) -> bool:
        probe = getattr(self._entry, "is_junction", None)
        return probe is not None and probe()

    def is_symlink(self) -> bool:
        # See ``_WindowsPathModule.islink``: a walk must not cross a junction.
        return self._entry.is_symlink() or self._junction()

    def is_dir(self, *, follow_symlinks: bool = True) -> bool:
        if not follow_symlinks and self._junction():
            return False
        return self._entry.is_dir(follow_symlinks=follow_symlinks)

    def is_file(self, *, follow_symlinks: bool = True) -> bool:
        return self._entry.is_file(follow_symlinks=follow_symlinks)

    def stat(self, *, follow_symlinks: bool = True) -> Any:
        # Windows fills a listing's own stat with st_dev = st_ino = 0, so every
        # "same filesystem" and "same file" comparison made with it would lie.
        return self._host.raw.stat(self._host.fs(self.path), follow_symlinks=follow_symlinks)

    def inode(self) -> int:
        return self.stat(follow_symlinks=False).st_ino


class _Scan:
    """``os.scandir``'s iterator and context manager over :class:`_Entry`."""

    def __init__(self, scan: Any, parent: str, host: WindowsPaths) -> None:
        self._scan = scan
        self._parent = parent
        self._host = host

    def __iter__(self) -> Iterator[_Entry]:
        return (_Entry(entry, self._parent, self._host) for entry in self._scan)

    def __next__(self) -> _Entry:
        return _Entry(next(self._scan), self._parent, self._host)

    def __enter__(self) -> _Scan:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._scan.close()


class _WindowsPathModule:
    """``os.path`` in Guard's spelling: POSIX text rules, Windows files."""

    sep = "/"
    altsep = None

    def __init__(self, host: WindowsPaths) -> None:
        self._host = host
        self._raw = host.raw.path

    def _text(self, path: Any) -> str:
        return self._host.internal(self._host.raw.fspath(path))

    # -- text ------------------------------------------------------------------
    def join(self, path: Any, *parts: Any) -> str:
        return posixpath.join(self._text(path), *(self._text(p) for p in parts))

    def normpath(self, path: Any) -> str:
        return posixpath.normpath(self._text(path))

    def split(self, path: Any) -> tuple[str, str]:
        return posixpath.split(self._text(path))

    def dirname(self, path: Any) -> str:
        return posixpath.dirname(self._text(path))

    def basename(self, path: Any) -> str:
        return posixpath.basename(self._text(path))

    def splitext(self, path: Any) -> tuple[str, str]:
        return posixpath.splitext(self._text(path))

    def splitdrive(self, path: Any) -> tuple[str, str]:
        return "", self._text(path)

    def normcase(self, path: Any) -> str:
        return self._text(path).casefold()

    def isabs(self, path: Any) -> bool:
        return self._text(path).startswith("/")

    def commonpath(self, paths: Any) -> str:
        return posixpath.commonpath([self._text(p) for p in paths])

    def commonprefix(self, paths: Any) -> str:
        return posixpath.commonprefix([self._text(p) for p in paths])

    def abspath(self, path: Any) -> str:
        text = self._text(path)
        if not text.startswith("/"):
            text = posixpath.join(self._host.internal(self._host.raw.getcwd()), text)
        return posixpath.normpath(text)

    def relpath(self, path: Any, start: Any = ".") -> str:
        return posixpath.relpath(self.abspath(path), self.abspath(start))

    def expanduser(self, path: Any) -> str:
        text = self._text(path)
        if not text.startswith("~"):
            return text
        head, sep, tail = text.partition("/")
        expanded = self._raw.expanduser(head)
        return text if expanded == head else self._host.internal(expanded) + sep + tail

    def expandvars(self, path: Any) -> str:
        return self._host.internal(self._raw.expandvars(self._host.raw.fspath(path)))

    # -- files -------------------------------------------------------------------
    def realpath(self, path: Any, *, strict: bool = False) -> str:
        text = self._text(path)
        if not text.strip("/"):
            # The virtual root above every drive; not the shell's install root.
            return "/" if text else self._host.internal(self._raw.realpath("", strict=strict))
        try:
            native = self._host.fs(text)
        except OffHost as exc:
            if strict:
                raise
            return exc.filename
        except FileNotFoundError:
            if strict:
                raise
            native = self._host.native(text)
        real = self._host.internal(self._raw.realpath(native, strict=strict))
        # A mapped drive or an existing link led there, so it is open already.
        self._host.settle(real)
        return real

    def _probe(self, name: str, path: Any) -> bool:
        if not isinstance(path, (int, bytes)) and self._text(path) in ("/", UNC_ROOT):
            return name not in ("isfile", "islink", "isjunction")
        try:
            return getattr(self._raw, name)(self._host.fs(path))
        except (FileNotFoundError, OffHost):
            return False

    def exists(self, path: Any) -> bool:
        return self._probe("exists", path)

    def lexists(self, path: Any) -> bool:
        return self._probe("lexists", path)

    def isdir(self, path: Any) -> bool:
        return self._probe("isdir", path)

    def isfile(self, path: Any) -> bool:
        return self._probe("isfile", path)

    def islink(self, path: Any) -> bool:
        # A junction redirects a directory exactly as a symlink does, needs no
        # privilege to create, and ``ntpath.islink`` answers False for one.
        return self._probe("islink", path) or self.isjunction(path)

    def isjunction(self, path: Any) -> bool:
        probe = getattr(self._raw, "isjunction", None)
        return probe is not None and self._probe("isjunction", path)

    def ismount(self, path: Any) -> bool:
        return self._probe("ismount", path)

    def getsize(self, path: Any) -> int:
        return self._raw.getsize(self._host.fs(path))

    def getmtime(self, path: Any) -> float:
        return self._raw.getmtime(self._host.fs(path))

    def samefile(self, one: Any, two: Any) -> bool:
        return self._raw.samefile(self._host.fs(one), self._host.fs(two))

    def samestat(self, one: Any, two: Any) -> bool:
        return self._raw.samestat(one, two)


class WindowsOS:
    """The ``os`` guard modules see on Windows."""

    #: Everything a guard module may take from the real module unchanged,
    #: because it neither takes nor returns a path. A name that is in neither
    #: this list nor a method below raises: a new path-taking call must be
    #: translated here, not silently handed a spelling Windows misreads.
    _PLAIN = frozenset(
        {
            *("DirEntry", "PathLike", "close", "environ", "error", "fchmod", "fdopen", "fspath"),
            *("fstat", "getenv", "getpid", "getuid", "kill", "killpg", "name", "pathconf"),
            *("pathsep", "read", "stat_result", "supports_dir_fd", "supports_effective_ids"),
            *("write", "F_OK", "R_OK", "W_OK", "X_OK"),
        }
    )
    sep = "/"
    altsep = None
    #: What the host itself puts between components, for text only it wrote.
    host_sep = "\\"

    def __init__(self, host: WindowsPaths) -> None:
        self._host = host
        self._raw = host.raw
        self.path = _WindowsPathModule(host)

    def __getattr__(self, name: str) -> Any:
        if name in self._PLAIN or name.startswith("O_"):
            return getattr(self._raw, name)  # absent on Windows: AttributeError, as before
        raise AttributeError(f"module 'os' has no attribute {name!r} translated for Guard")

    def getcwd(self) -> str:
        return self._host.internal(self._raw.getcwd())

    def _virtual_root(self, path: Any) -> Any:
        """``/`` itself: any drive's root answers "what kind of thing is this"."""
        if isinstance(path, (int, bytes)) or self._host.internal(self._raw.fspath(path)) != "/":
            return self._host.fs(path)
        return f"{self._host._drive().upper()}:\\"

    def stat(self, path: Any, **kw: Any) -> Any:
        return self._raw.stat(self._virtual_root(path), **kw)

    def lstat(self, path: Any, **kw: Any) -> Any:
        return self._raw.lstat(self._virtual_root(path), **kw)

    def open(self, path: Any, flags: int, mode: int = 0o777, **kw: Any) -> int:
        return self._raw.open(self._host.fs(path), flags, mode, **kw)

    def access(self, path: Any, mode: int, **kw: Any) -> bool:
        return self._raw.access(self._host.fs(path), mode, **kw)

    def listdir(self, path: Any = ".") -> list[str]:
        return self._raw.listdir(self._host.fs(path))

    def scandir(self, path: Any = ".") -> _Scan:
        parent = "" if isinstance(path, int) else self._host.internal(self._raw.fspath(path))
        return _Scan(self._raw.scandir(self._host.fs(path)), parent, self._host)

    def walk(self, top: Any, *args: Any, **kw: Any) -> Iterator[tuple[str, list[str], list[str]]]:
        for root, dirs, files in self._raw.walk(self._host.fs(top), *args, **kw):
            yield self._host.internal(root), dirs, files

    def readlink(self, path: Any, **kw: Any) -> str:
        return self._host.internal(self._raw.readlink(self._host.fs(path), **kw))

    def makedirs(self, path: Any, mode: int = 0o777, exist_ok: bool = False) -> None:
        self._raw.makedirs(self._host.fs(path), mode, exist_ok=exist_ok)

    def mkdir(self, path: Any, mode: int = 0o777, **kw: Any) -> None:
        self._raw.mkdir(self._host.fs(path), mode, **kw)

    def unlink(self, path: Any, **kw: Any) -> None:
        self._raw.unlink(self._host.fs(path), **kw)

    def remove(self, path: Any, **kw: Any) -> None:
        self._raw.remove(self._host.fs(path), **kw)

    def rmdir(self, path: Any, **kw: Any) -> None:
        self._raw.rmdir(self._host.fs(path), **kw)

    def replace(self, src: Any, dst: Any, **kw: Any) -> None:
        self._raw.replace(self._host.fs(src), self._host.fs(dst), **kw)

    def chmod(self, path: Any, mode: int, **kw: Any) -> None:
        self._raw.chmod(self._host.fs(path), mode, **kw)


#: The Windows spelling rules in force, or ``None`` where paths are POSIX.
_HOST: WindowsPaths | None = WindowsPaths() if sys.platform == "win32" else None

if TYPE_CHECKING:
    import os
else:
    os = WindowsOS(_HOST) if _HOST is not None else _host_os


def internal(path: str) -> str:
    """``path`` in Guard's spelling. The argument itself on a POSIX host."""
    return path if _HOST is None else _HOST.internal(path)


def native(path: str) -> str:
    """``path`` as the host spells it. The argument itself on a POSIX host."""
    return path if _HOST is None else _HOST.native(path)


def settled(path: str) -> str:
    """:func:`internal` for a directory this session already works in.

    Only for what the harness or the user's settings chose. A path the command
    names must not come through here: it would allow opening that share.
    """
    if _HOST is None:
        return path
    _HOST.settle(path)
    return _HOST.internal(path)


def foreign(path: str) -> bool:
    """Is ``path`` on a network share Guard will not open to look?"""
    return _HOST is not None and _HOST.foreign(path)


def reach(path: str) -> str:
    """:func:`native` for a call that will OPEN ``path``: ``open``, ``git -C``."""
    if foreign(path):
        raise OffHost(errno.EACCES, "Guard does not open this network share", internal(path))
    return native(path)


def active() -> bool:
    """Is this a host whose own path spelling differs from Guard's?"""
    return _HOST is not None


def host_file(path: str | _host_os.PathLike[str]) -> Path:
    """``path`` as a :class:`~pathlib.Path` the host's own calls accept."""
    return Path(native(_host_os.fspath(path)))


def on_share(path: str) -> bool:
    """Is ``path`` on a network share, this session's own included?"""
    return _HOST is not None and _HOST._share_of(_HOST.internal(path)) is not None


#: One of Guard's own paths inside a message. ``cmd /c rd`` and ``s/a/b/`` are not.
_SHOWN_RE = re.compile(
    r"(?<![\w.:/\\~$%*?\[\]-])/(?:unc/[^/\s'\"`;,()]+(?=/)|[a-z](?=/))[^\s'\"`;|&<>(),]*"
)


def shown(text: str) -> str:
    """``text`` for a person or the model: every path as Windows spells it.

    Applied where a message leaves Guard, so no rule has to remember it.
    """
    if _HOST is None:
        return text
    return _SHOWN_RE.sub(lambda match: native(match.group(0)), text)


def prose(text: str) -> str:
    """Text a person wrote, with each native path in it in Guard's spelling."""
    return text if _HOST is None else _HOST.mentions(text)


def like(answer: str, asked: str) -> str:
    """``answer`` in the spelling ``asked`` used.

    For the few path helpers that are also called from outside Guard: a caller
    that passes ``C:\\repo\\x`` gets ``C:\\repo`` back, not a spelling its own
    ``os.path`` would misread.
    """
    return answer if internal(asked) == asked else native(answer)


#: Why a ``C:name`` operand is never LOW (:func:`ambiguous_drive`).
AMBIGUOUS_DRIVE_NOTE = (
    "a drive letter with no separator after it (C:name) names no directory that can be "
    "resolved; quote a backslash path or write C:/name"
)


def ambiguous_drive(text: str) -> bool:
    """``C:name``, a path relative to a drive's own current directory.

    MSYS programs read it as a file NAMED ``C:name``, and native programs as a
    path under a directory only they know, so Guard cannot say what it is.
    ``rm -rf C:\\Users\\me`` with the quotes forgotten arrives in this shape.
    """
    return _HOST is not None and _DRIVE_RELATIVE_RE.match(text) is not None


def anchor(text: str) -> Anchored | None:
    """See :meth:`WindowsPaths.anchor`; ``None`` when nothing is rewritten."""
    return None if _HOST is None else _HOST.anchor(text)


def mention_texts(text: str) -> tuple[str, ...]:
    """The readings of ``text`` a scan for path MENTIONS must cover.

    Source code and quoted commands hold native paths with single, doubled or
    mixed separators, and a drive anchor there can be something else (the sed
    script ``s:/a:/b:``). A mention only ever ADDS a path to rank, so every
    reading is scanned instead of guessing which one applies.
    """
    if _HOST is None:
        return (text,)
    # ``https://host/a`` is no path, but ``//host/a`` inside it is a share.
    text = _URL_RE.sub(r"\1:///", text)
    anchored = _HOST.mentions(text)
    # ``-oC:/x`` and ``of=C:/x``: an option's value starts without a boundary.
    glued = _GLUED_DRIVE_RE.sub(r"\1 \2", text)
    readings = (text, anchored, _HOST.mentions(glued))
    slashed = (re.sub(r"\\+", "/", reading) for reading in readings[1:])
    return tuple(dict.fromkeys((*readings, *slashed)))


def received(command: str) -> str:
    """The text bash really runs when it is started with ``-c command``.

    Windows passes a program one command LINE, and Git for Windows' runtime
    splits it by its own rules, in which ``\\\\`` stands for one backslash. A run
    of them right before a ``"`` survives, because Python doubles that one. So
    ``echo "a\\\\\\$(rm -rf x)"`` is inert as written and deletes ``x`` as run.
    """
    if _HOST is None:
        return command
    return re.sub(r'(\\+)(?=[^"\\])', lambda m: "\\" * ((len(m[1]) + 1) // 2), command)


def is_root(path: str) -> bool:
    """Is ``path`` the root of a filesystem: ``/``, a drive or a whole share?"""
    if path == "/":
        return True
    return _HOST is not None and _ANCHOR_RE.fullmatch(path) is not None


def is_unmapped(path: str) -> bool:
    """An absolute path on no drive or share Guard knows.

    Bash shows its own install directory as ``/`` (``/opt/x`` is
    ``C:\\Program Files\\Git\\opt\\x``), while a native program reads the same
    text from the root of the current drive. ``/tmp`` and ``/dev`` are the
    shell's own and mean one thing.
    """
    if _HOST is None or not path.startswith("/") or is_root(path):
        return False
    if path.startswith(f"{UNC_ROOT}/?/"):
        return True
    return re.match(r"/(?:[a-z]|unc|tmp|dev)/", path + "/", re.IGNORECASE) is None


def temp_roots() -> tuple[str, ...]:
    """The host's temporary directory, when it is one POSIX rules do not know.

    Windows keeps it INSIDE the home directory, which the ``$TMPDIR`` rule of
    ``classify`` reads as a relocated home and so never treats as temporary.
    """
    if _HOST is None:
        return ()
    return tuple(dict.fromkeys((internal(_HOST._temp), os.path.realpath(_HOST._temp))))


def system_roots() -> tuple[str, ...]:
    """The host's own directories, beyond the POSIX ones ``classify`` lists."""
    if _HOST is None:
        return ()
    env = _HOST.raw.environ
    named = {
        "SystemRoot": "C:\\Windows",
        "ProgramFiles": "C:\\Program Files",
        "ProgramFiles(x86)": "C:\\Program Files (x86)",
        "ProgramData": "C:\\ProgramData",
    }
    return tuple(
        dict.fromkeys(
            [internal(env.get(name) or default) for name, default in named.items()]
            + [f"/{_HOST._drive()}/Users"]
        )
    )


def program_name(word: str) -> str:
    """The command a program word runs: ``C:/Git/usr/bin/RM.exe`` is ``rm``."""
    name = os.path.basename(word)
    if _HOST is None:
        return name
    folded = name.casefold()
    return folded[: -len(".exe")] if folded.endswith(".exe") else folded


def environment(env: Mapping[str, str]) -> Mapping[str, str]:
    """``env`` as bash would hand it to a command, path values in Guard's spelling.

    Bash fills in ``HOME`` when Windows did not set it, so a missing one must
    not make ``rm -rf "$HOME/x"`` read as ``rm -rf /x``.
    """
    if _HOST is None or isinstance(env, _GuardEnvironment):
        return env
    out = _GuardEnvironment()
    for name, value in env.items():
        if name.upper() == "PATH":
            # Not one path. ``resolve`` splits it with the host separator.
            out[name] = value
            continue
        found = _HOST.anchor(value)
        out[name] = value if found is None else found.text
        if name.upper() in ("HOME", "USERPROFILE", "LOCAL_OPERATOR_CONFIG_DIR"):
            settled(value)
    if not out.get("HOME"):
        out["HOME"] = internal(env.get("USERPROFILE") or _HOST.raw.path.expanduser("~"))
    return out


class _GuardEnvironment(dict[str, str]):
    """Marks a mapping :func:`environment` already converted."""


def glob(pattern: str, *, recursive: bool = False) -> list[str]:
    """``glob.glob`` for a pattern in either spelling, matches in Guard's."""
    if foreign(pattern):
        return []
    return [internal(match) for match in _glob.glob(native(pattern), recursive=recursive)]


def spellings(path: str) -> set[str]:
    """Every way text outside Guard may write ``path``: a mask, or a quote of
    it in a command's output, must match the one the author used."""
    if _HOST is None:
        return {path}
    host = native(path)
    return {internal(path), host, host.replace("\\", "/")}
