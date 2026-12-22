"""Core unified read-only local verifier inspector tool (``inspect_target``).

Promoted into the core harness so every surface (TUI, Desktop, Mobile,
``lop exec``, SDK, and evaluation workers) shares one strictly read-only
inspection tool supporting four mutually exclusive modes:

1. ``command`` (+ optional ``timeout_s`` 1-30): read-only shell inspection with
   lexical write-pattern refusal (:func:`obvious_write`), allowlisted
   credential-free environment, process-group timeout cleanup, head+tail
   ``20_000``-char truncation, and secret scrubbing.
2. ``image_path`` (+ optional ``crop`` ``[x1, y1, x2, y2]``): direct read-only
   inspection of a local raster image file, cropped at native resolution before
   bounding to crisp model-safe dimensions (``<= 1280`` px).
3. ``render_preview`` (+ optional ``pages`` ``"all"`` or 1-24 ints, optional
   ``crop`` on a single page/frame or contact sheet): strictly read-only
   isolated visual rendering of ``.pdf``, ``.pptx``, ``.docx``, ``.xlsx``,
   ``.od*``, ``.svg``, raster, or video (``.mp4``, ``.mkv``, ``.mov``,
   ``.webm``, ``.avi``, ``.m4v``) deliverables via
   :mod:`local_operator.harness.verifier_preview` (individual full-res images
   for ``<= 4`` pages; labeled 2x3 contact-sheet grids for ``5..24`` pages and
   6-frame timestamped video previews + ``ffprobe`` stream metadata) without
   ever mutating the workspace.
4. ``browser_inspect`` (``"list"`` or tab index / title/URL substring): strictly
   read-only loopback-only CDP inspection of an open local browser tab
   (read-only DOM text/forms/tables + bounded screenshot, password fields
   redacted, never arbitrary JS or state mutation).
"""

from __future__ import annotations

import ast
import asyncio
import builtins
import os
import re
import shutil
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from local_operator.harness.types import (
    AgentTool,
    ImageContent,
    TextContent,
    ToolResult,
)
from local_operator.harness.verifier import (
    NOT_DISPATCHED_DETAIL,
    PREVIEW_UNAVAILABLE_DETAIL,
)
from local_operator.procstate import (
    detached_popen_kwargs,
    is_windows,
    terminate_process_tree,
)
from local_operator.redaction_shapes import scrub_secrets

if TYPE_CHECKING:
    from local_operator.harness.verifier_evidence import VerifierEvidence

#: How much of one command's stdout/stderr reaches the verifier's context.
#: Truncation preserves BOTH the leading head (14,000 chars) and trailing tail
#: (6,000 chars) so summary rows and assertion failures at the end never vanish.
INSPECT_OUTPUT_CHARS = 20_000
INSPECT_OUTPUT_HEAD_CHARS = 14_000
INSPECT_OUTPUT_TAIL_CHARS = 6_000

#: Bounds for the verifier's read-only local ``inspect_target`` host tool.
#: Kept as plain constants here so importing ``obvious_write`` /
#: ``INSPECT_OUTPUT_CHARS`` from the evaluation runner core never pulls in
#: application-layer imaging or shell-env modules (see ``test_isolation.py``).
VERIFIER_INSPECT_DEFAULT_TIMEOUT_S = 15
VERIFIER_INSPECT_MAX_TIMEOUT_S = 30
VERIFIER_INSPECT_MAX_COMMAND_CHARS = 8192
VERIFIER_INSPECT_MAX_IMAGE_BYTES = 50 * 1024 * 1024

#: Safe non-credential shell environment variables inherited by read-only
#: verifier inspection subprocesses (strictly excluding provider API keys).
VERIFIER_SHELL_SAFE_INHERIT_VARS: tuple[str, ...] = (
    "DISPLAY",
    "XAUTHORITY",
    "XDG_RUNTIME_DIR",
    "DBUS_SESSION_BUS_ADDRESS",
    "WAYLAND_DISPLAY",
    "XDG_SESSION_TYPE",
    "LANG",
    "LC_ALL",
    "TZ",
    "TERM",
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
)
#: Additional Windows runtime variables inherited by read-only shell commands.
_WINDOWS_SHELL_SAFE_INHERIT_VARS: tuple[str, ...] = (
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "TEMP",
    "TMP",
    "USERPROFILE",
)
#: Standard Git for Windows install paths checked when ``bash`` is not on PATH.
_WINDOWS_GIT_BASH_RELPATHS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("ProgramFiles", ("Git", "bin", "bash.exe")),
    ("ProgramFiles(x86)", ("Git", "bin", "bash.exe")),
    ("LOCALAPPDATA", ("Programs", "Git", "bin", "bash.exe")),
)

# ---------------------------------------------------------------------------
# Gen 11 Critic v4 two-layer read-only command sandbox:
#   Layer 1 (POSIX shell): quote- & heredoc-aware extraction, redirect check,
#   command-substitution check, wrapper peeling, and command-position-only
#   mutating binary/subcommand matching (so strings like ``yyyy-mm-dd``,
#   ``for ln in``, ``>=``, ``->``, and quoted heredoc Python never false-trip).
#   Layer 2 (Python AST): fail-closed ``ast.parse()`` inspection for ``python``
#   / ``python3`` ``-c``, heredocs, and here-strings.
# ---------------------------------------------------------------------------

_MAX_SHELL_INSPECT_DEPTH = 4
_HEREDOC_SENTINEL_TAG = "__LOP_HEREDOC_"
_HEREDOC_PLACEHOLDER_RE = re.compile(r"^__LOP_HEREDOC_(\d+)__$")
_SHELL_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_PYTHON_BIN_RE = re.compile(r"^(?:python(?:\d+(?:\.\d+)*)?|pypy3?)$")
_SHELL_INTERPRETER_BINS: frozenset[str] = frozenset({"sh", "bash", "dash", "zsh", "ash", "ksh"})
_BENIGN_REDIRECT_TARGETS: frozenset[str] = frozenset({"/dev/null", "/dev/stderr", "/dev/stdout"})

#: Shell binaries refused ONLY when appearing in command position.
_MUTATING_SHELL_BINS: frozenset[str] = frozenset(
    {
        "rm",
        "rmdir",
        "mv",
        "cp",
        "dd",
        "ln",
        "touch",
        "truncate",
        "install",
        "patch",
        "tee",
        "chmod",
        "chown",
        "chgrp",
        "shred",
        "unlink",
        "rsync",
        "mkdir",
        "mktemp",
        "mkfifo",
        "mknod",
        "kill",
        "pkill",
        "killall",
        "reboot",
        "shutdown",
        "poweroff",
        "halt",
        "xdotool",
        "ydotool",
        "wmctrl",
        "xclip",
        "xsel",
        "wl-copy",
        "pbcopy",
        "crontab",
        "at",
        "systemctl",
        "service",
        "useradd",
        "userdel",
        "usermod",
        "passwd",
        "mount",
        "umount",
        "fdisk",
        "mkfs",
        "wipefs",
        "parted",
        "zip",
        "sudoedit",
        "osascript",
    }
)

_SHELL_KEYWORDS: frozenset[str] = frozenset(
    {"if", "then", "elif", "else", "do", "while", "until", "!", "{", "time", "coproc"}
)
_COMMAND_SEPARATORS: frozenset[str] = frozenset({"\n", ";", "&&", "||", "|", "|&", "&", "(", ")"})

_MUTATING_APT_SUBCMDS: frozenset[str] = frozenset(
    {
        "install",
        "remove",
        "purge",
        "upgrade",
        "dist-upgrade",
        "full-upgrade",
        "autoremove",
        "update",
        "reinstall",
    }
)
_MUTATING_DPKG_FLAGS: frozenset[str] = frozenset(
    {
        "-i",
        "--install",
        "-r",
        "--remove",
        "-P",
        "--purge",
        "--configure",
        "--unpack",
        "--set-selections",
    }
)
_MUTATING_PIP_SUBCMDS: frozenset[str] = frozenset({"install", "uninstall", "download", "wheel"})
_MUTATING_NPM_SUBCMDS: frozenset[str] = frozenset(
    {"install", "i", "uninstall", "remove", "add", "ci", "update", "upgrade", "link", "publish"}
)
_MUTATING_SNAP_SUBCMDS: frozenset[str] = frozenset({"install", "remove", "refresh", "revert"})
_MUTATING_GIT_SUBCMDS: frozenset[str] = frozenset(
    {
        "commit",
        "checkout",
        "switch",
        "reset",
        "revert",
        "apply",
        "am",
        "push",
        "pull",
        "fetch",
        "merge",
        "rebase",
        "cherry-pick",
        "rm",
        "mv",
        "clean",
        "add",
        "init",
        "clone",
        "restore",
        "gc",
        "prune",
        "filter-branch",
    }
)
_GIT_VALUE_GLOBAL_FLAGS: frozenset[str] = frozenset(
    {"-C", "--git-dir", "--work-tree", "--namespace", "--super-prefix"}
)
_GIT_SAFE_CONFIG_KEYS: frozenset[str] = frozenset(
    {"color.ui", "core.quotepath", "diff.algorithm", "log.date"}
)
_AWK_WRITE_RE = re.compile(r"""(?:\bsystem\s*\(|\b(?:print|printf)\b[^;\n{}]*(?:>>?|\|)\s*['"(])""")

# --- Python AST policy tables ----------------------------------------------

#: Top-level modules always denied in read-only Python scripts.
#: Note: ``subprocess`` is NOT blindly denied here because Gen 12 allows
#: direct, strictly read-only ``subprocess.run`` / ``subprocess.check_output``
#: calls against :data:`_PY_SAFE_SUBPROCESS_BINS`; wildcard imports, ``Popen``/
#: ``call``/``check_call``/``getoutput``, and indirect module references remain
#: denied via :data:`_PY_DENIED_STAR_IMPORT_MODULES`,
#: :data:`_PY_RESTRICTED_DIRECT_ATTR_MODULES`, and :data:`_PY_SUBPROCESS_ALLOWED_IMPORTS`.
_PY_DENIED_MODULES: frozenset[str] = frozenset(
    {
        "_posixsubprocess",
        "ctypes",
        "_ctypes",
        "pty",
        "multiprocessing",
        "importlib",
        "_imp",
        "_frozen_importlib",
        "_frozen_importlib_external",
        "inspect",
        "builtins",
        "webbrowser",
        "runpy",
        "pip",
        "ensurepip",
        "venv",
        "code",
        "pdb",
        "gc",
        "ftplib",
        "smtplib",
        "telnetlib",
        "_winapi",
        "_osx_support",
        "resource",
        "signal",
        "socketserver",
        "xmlrpc",
    }
)
#: Modules whose star-imports (``from X import *``) are denied to stay fail-closed.
_PY_DENIED_STAR_IMPORT_MODULES: frozenset[str] = _PY_DENIED_MODULES | frozenset(
    {
        "subprocess",
        "os",
        "posix",
        "nt",
        "shutil",
        "tempfile",
        "io",
        "_io",
        "codecs",
        "socket",
        "sqlite3",
        "sys",
        "operator",
        "logging",
        "gzip",
        "bz2",
        "lzma",
        "tarfile",
        "zipfile",
        "pathlib",
    }
)
#: Modules that must never be passed as bare objects or re-exported via another module
#: (e.g. ``pathlib.os``, ``[os][0].remove(...)``, ``[sys][0].modules``, ``[subprocess][0]``).
_PY_RESTRICTED_DIRECT_ATTR_MODULES: frozenset[str] = frozenset(
    {"os", "posix", "nt", "shutil", "tempfile", "sys", "operator", "subprocess"}
)
#: Module attributes that expose privileged/sandboxed modules on another module (``pathlib.os``).
_PY_REEXPORT_DENIED_ATTRS: frozenset[str] = frozenset(
    {
        "os",
        "posix",
        "nt",
        "shutil",
        "tempfile",
        "sys",
        "subprocess",
        "ctypes",
        "builtins",
        "importlib",
        "_io",
        "io",
        "socket",
    }
)
#: Sensitive attributes on ``sys`` that expose module tables or execution frames.
_PY_SYS_DENIED_ATTRS: frozenset[str] = frozenset(
    {"modules", "_getframe", "addaudithook", "settrace", "setprofile", "meta_path", "path_hooks"}
)
#: Logging handler classes that create/write files or send network traffic.
_PY_LOGGING_MUTATORS: frozenset[str] = frozenset(
    {
        "FileHandler",
        "RotatingFileHandler",
        "TimedRotatingFileHandler",
        "WatchedFileHandler",
        "HTTPHandler",
        "SMTPHandler",
        "SocketHandler",
        "DatagramHandler",
        "SysLogHandler",
        "NTEventLogHandler",
    }
)
#: Dynamic execution / reflection builtins denied anywhere in Python AST.
_PY_DENIED_BUILTINS: frozenset[str] = frozenset(
    {
        "exec",
        "eval",
        "compile",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "breakpoint",
        "open_code",
    }
)
#: Dunder / reflection attributes denied on any object to block sandbox escapes.
_PY_DENIED_DUNDER_ATTRS: frozenset[str] = frozenset(
    {
        "__import__",
        "__builtins__",
        "__subclasses__",
        "__globals__",
        "__loader__",
        "__spec__",
        "__getattribute__",
        "__setattr__",
        "__delattr__",
        "_getframe",
        "attrgetter",
        "methodcaller",
    }
)
#: File/archive opener symbols allowed ONLY as direct validated ``ast.Call.func`` targets.
_PY_OPENER_SYMBOLS: frozenset[str] = frozenset(
    {
        "builtins.open",
        "io.open",
        "_io.open",
        "io.FileIO",
        "_io.FileIO",
        "codecs.open",
        "gzip.open",
        "gzip.GzipFile",
        "bz2.open",
        "bz2.BZ2File",
        "lzma.open",
        "lzma.LZMAFile",
        "zipfile.ZipFile",
        "tarfile.open",
        "tarfile.TarFile",
        "tarfile.TarFile.open",
        "shelve.open",
        "dbm.open",
    }
)
_PY_OPENER_ATTR_CLASSES: frozenset[str] = frozenset(
    {"FileIO", "GzipFile", "BZ2File", "LZMAFile", "ZipFile", "TarFile"}
)
#: Mutating functions on ``os`` / ``posix`` / ``nt``.
_PY_OS_MUTATORS: frozenset[str] = frozenset(
    {
        "remove",
        "unlink",
        "rename",
        "renames",
        "replace",
        "mkdir",
        "makedirs",
        "rmdir",
        "removedirs",
        "chmod",
        "lchmod",
        "fchmod",
        "chown",
        "lchown",
        "fchown",
        "symlink",
        "link",
        "truncate",
        "ftruncate",
        "utime",
        "system",
        "popen",
        "kill",
        "killpg",
        "putenv",
        "unsetenv",
        "mkfifo",
        "mknod",
        "open",
        "write",
        "pwrite",
        "writev",
        "sendfile",
        "copy_file_range",
        "fork",
        "forkpty",
        "posix_spawn",
        "posix_spawnp",
        "startfile",
        "chroot",
        "setuid",
        "setgid",
    }
)
_PY_OS_MUTATOR_PREFIXES: tuple[str, ...] = ("exec", "spawn")
_PY_SHUTIL_MUTATORS: frozenset[str] = frozenset(
    {
        "rmtree",
        "move",
        "copy",
        "copy2",
        "copyfile",
        "copyfileobj",
        "copymode",
        "copystat",
        "copytree",
        "chown",
        "make_archive",
        "unpack_archive",
    }
)
_PY_TEMPFILE_MUTATORS: frozenset[str] = frozenset(
    {
        "NamedTemporaryFile",
        "TemporaryFile",
        "SpooledTemporaryFile",
        "TemporaryDirectory",
        "mkstemp",
        "mkdtemp",
        "mktemp",
    }
)
#: Filesystem / document / DB mutating method names denied unconditionally.
#: Deliberately EXCLUDES ``replace`` (so ``str.replace()`` works cleanly;
#: ``os.replace`` and ``Path.replace`` are enforced separately), ``rename``
#: (pandas ``df.rename(columns=...)`` allowed; ``os.rename``/``Path.rename``
#: denied), and ``extract``/``extractall`` (pandas ``.str.extract(...)`` allowed;
#: archive extraction denied).
_PY_MUTATING_METHODS: frozenset[str] = (
    frozenset(
        {
            "write_text",
            "write_bytes",
            "save",
            "savefig",
            "to_csv",
            "to_excel",
            "to_json",
            "to_parquet",
            "to_sql",
            "to_feather",
            "to_pickle",
            "to_hdf",
            "to_stata",
            "unlink",
            "rmdir",
            "mkdir",
            "makedirs",
            "removedirs",
            "renames",
            "touch",
            "chmod",
            "lchmod",
            "fchmod",
            "chown",
            "lchown",
            "fchown",
            "symlink_to",
            "hardlink_to",
            "commit",
            "backup",
            "truncate",
            "ftruncate",
            "dump",
            "write_videofile",
            "write_audiofile",
            "imsave",
            "imwrite",
            "rmtree",
            "copytree",
            "copyfile",
            "copyfileobj",
            "copymode",
            "copystat",
            "make_archive",
            "unpack_archive",
            "popen",
            "killpg",
            "fork",
            "forkpty",
            "posix_spawn",
            "posix_spawnp",
            "startfile",
            "putenv",
            "unsetenv",
            "mkfifo",
            "mknod",
            "chroot",
            "setuid",
            "setgid",
            "NamedTemporaryFile",
            "TemporaryFile",
            "SpooledTemporaryFile",
            "TemporaryDirectory",
            "mkstemp",
            "mkdtemp",
            "mktemp",
        }
    )
    | _PY_LOGGING_MUTATORS
)
_PY_WRITE_STREAM_METHODS: frozenset[str] = frozenset({"write", "writelines"})
_PY_HTTP_MUTATING_METHODS: frozenset[str] = frozenset({"post", "put", "delete", "patch"})
_PY_SOCKET_MUTATING_METHODS: frozenset[str] = frozenset(
    {"send", "sendall", "sendto", "sendmsg", "sendfile"}
)
#: Combined deny list for safe constant-string public-attribute ``getattr(obj, attr)``.
#: Blocks re-exported restricted modules, OS/shutil/tempfile/logging/stream/HTTP/DB
#: mutators, reflection builtins, and subprocess executors so ``getattr`` can only
#: inspect benign public data attributes (e.g. ``getattr(cell, "value", None)``).
_PY_GETATTR_DENIED_ATTRS: frozenset[str] = (
    _PY_REEXPORT_DENIED_ATTRS
    | _PY_OS_MUTATORS
    | _PY_SHUTIL_MUTATORS
    | _PY_TEMPFILE_MUTATORS
    | _PY_MUTATING_METHODS
    | _PY_LOGGING_MUTATORS
    | _PY_SYS_DENIED_ATTRS
    | _PY_OPENER_ATTR_CLASSES
    | _PY_DENIED_BUILTINS
    | _PY_DENIED_DUNDER_ATTRS
    | _PY_WRITE_STREAM_METHODS
    | _PY_HTTP_MUTATING_METHODS
    | _PY_SOCKET_MUTATING_METHODS
    | frozenset(
        {
            "open",
            "system",
            "popen",
            "run",
            "Popen",
            "call",
            "check_call",
            "check_output",
            "getoutput",
            "getstatusoutput",
            "execute",
            "executescript",
            "executemany",
            "commit",
            "replace",
            "rename",
            "extract",
            "extractall",
            "write",
            "writelines",
            "truncate",
            "post",
            "put",
            "patch",
            "delete",
            "request",
            "Request",
            "build_opener",
            "install_opener",
            "URLopener",
            "FancyURLopener",
            "HTTPConnection",
            "HTTPSConnection",
            "Connection",
            "Client",
            "AsyncClient",
            "Session",
            "dictConfig",
            "fileConfig",
            "DbfilenameShelf",
            "urlopen",
            "urlretrieve",
            "connect",
            "basicConfig",
            "environ",
        }
    )
)
#: Root modules forbidden as the target object of ``getattr(mod, ...)``.
_PY_GETATTR_RESTRICTED_MODULES: frozenset[str] = (
    _PY_RESTRICTED_DIRECT_ATTR_MODULES
    | _PY_DENIED_MODULES
    | frozenset(
        {
            "subprocess",
            "urllib",
            "http",
            "requests",
            "httpx",
            "aiohttp",
            "logging",
            "sqlite3",
            "io",
            "_io",
            "pathlib",
            "zipfile",
            "tarfile",
            "shelve",
            "dbm",
        }
    )
)
#: Sensitive root modules whose imported bindings must never be silently shadowed
#: or overwritten by conflicting imports/assignments in another scope.
_PY_SENSITIVE_BINDING_MODULES: frozenset[str] = (
    _PY_RESTRICTED_DIRECT_ATTR_MODULES
    | _PY_DENIED_MODULES
    | _PY_DENIED_STAR_IMPORT_MODULES
    | _PY_GETATTR_RESTRICTED_MODULES
    | frozenset({"re", "regex", "platform"})
)
#: Builtin identifier set excluded from constant-string / immutable-tuple variable
#: resolution so a nested decoy assignment can never mask a builtin/dunder global.
_PY_BUILTIN_IDENTIFIERS: frozenset[str] = frozenset(dir(builtins))
#: Strict allowlist of ``subprocess`` attributes/imports permitted in read-only scripts.
#: Explicitly excludes ``Popen``, ``call``, ``check_call``, ``getoutput``,
#: ``getstatusoutput``, and re-exported stdlib internals.
_PY_SUBPROCESS_ALLOWED_CALLS: frozenset[str] = frozenset({"run", "check_output"})
_PY_SUBPROCESS_ALLOWED_CONSTS: frozenset[str] = frozenset({"PIPE", "DEVNULL", "STDOUT"})
_PY_SUBPROCESS_ALLOWED_IMPORTS: frozenset[str] = (
    _PY_SUBPROCESS_ALLOWED_CALLS
    | _PY_SUBPROCESS_ALLOWED_CONSTS
    | frozenset({"CalledProcessError", "TimeoutExpired", "SubprocessError", "CompletedProcess"})
)
#: Keyword arguments allowed on validated ``subprocess.run`` / ``check_output`` calls.
#: Excludes ``executable`` (binary swap), ``preexec_fn`` (arbitrary code), and
#: ``env`` (``PATH``/``LD_PRELOAD`` hijack).
_PY_SUBPROCESS_ALLOWED_KWARGS: frozenset[str] = frozenset(
    {
        "args",
        "capture_output",
        "text",
        "universal_newlines",
        "encoding",
        "errors",
        "timeout",
        "check",
        "cwd",
        "stdin",
        "stdout",
        "stderr",
        "shell",
        "input",
    }
)
#: Read-only inspection binaries allowlisted inside validated ``subprocess.run``
#: / ``subprocess.check_output`` argument lists (each subject to strict per-binary
#: flag/shape allowlists in :func:`_check_safe_subprocess_bin_args`).
#: ``wvText`` is intentionally excluded because stock ``wvText`` writes to ``$2``
#: and treats ``"-"`` as literal ``./-`` (use ``antiword`` or ``catdoc`` instead).
_PY_SAFE_SUBPROCESS_BINS: frozenset[str] = frozenset(
    {
        "pdftotext",
        "pdfinfo",
        "pdffonts",
        "antiword",
        "catdoc",
        "xls2csv",
        "ffprobe",
        "mediainfo",
        "exiftool",
        "file",
        "strings",
        "stat",
        "wc",
        "ls",
        "find",
        "git",
        "unzip",
        "tar",
        "dpkg-query",
        "fc-list",
        "tesseract",
    }
)
#: Standard system binary directories accepted when an absolute path is used for
#: an allowlisted subprocess binary (blocks ``/tmp/evil/ls`` binary spoofing).
_PY_SAFE_BIN_PREFIXES: tuple[str, ...] = (
    "/usr/bin/",
    "/bin/",
    "/usr/local/bin/",
    "/opt/homebrew/bin/",
    "/usr/sbin/",
    "/sbin/",
)
_PY_PATH_CTORS: frozenset[str] = frozenset(
    {"Path", "PosixPath", "WindowsPath", "PurePath", "PurePosixPath", "PureWindowsPath"}
)
#: Modules/classes whose ``.open(path, mode='r', ...)`` takes path as arg 0 and mode as arg 1.
_PY_PATH_FIRST_OPEN_MODULES: frozenset[str] = frozenset(
    {
        "io",
        "_io",
        "codecs",
        "gzip",
        "bz2",
        "lzma",
        "tarfile",
        "Image",
        "PIL",
        "PIL.Image",
        "pdfplumber",
        "fitz",
        "pymupdf",
        "wave",
        "aifc",
        "soundfile",
        "h5py",
    }
)
#: SQL keywords forbidden anywhere in SQLite queries (case-insensitive word match).
_SQL_WRITE_KEYWORD_RE = re.compile(
    r"\b(?:INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|"
    r"VACUUM|REINDEX|TRIGGER|SAVEPOINT|RELEASE|ROLLBACK|BEGIN|COMMIT|"
    r"UPSERT|MERGE|GRANT|REVOKE|TRUNCATE)\b",
    re.IGNORECASE,
)
_SQL_DANGEROUS_PRAGMA_RE = re.compile(
    r"\bPRAGMA\b[^;]*(?:=|\b(?:writable_schema|incremental_vacuum|optimize|"
    r"shrink_memory|wal_checkpoint)\b)",
    re.IGNORECASE,
)
_SQL_READONLY_START_RE = re.compile(
    r"^\s*(?:(?:--[^\n]*\n|/\*[\s\S]*?\*/)\s*)*(?:SELECT|WITH|EXPLAIN|PRAGMA|VALUES)\b",
    re.IGNORECASE,
)
_SQL_PRAGMA_START_RE = re.compile(
    r"^\s*(?:(?:--[^\n]*\n|/\*[\s\S]*?\*/)\s*)*PRAGMA\b",
    re.IGNORECASE,
)
_SQL_SAFE_PRAGMA_FSTRING_PREFIX_RE = re.compile(
    r"^\s*(?:(?:--[^\n]*\n|/\*[\s\S]*?\*/)\s*)*"
    r"PRAGMA\s+(?:table_info|table_xinfo|index_list|index_info|foreign_key_list)"
    r"\s*\(\s*['\"]?$",
    re.IGNORECASE,
)
_SQL_SAFE_PRAGMA_FSTRING_SUFFIX_RE = re.compile(r"^['\"]?\s*\)\s*$")
_SQL_DOT_MUTATOR_RE = re.compile(
    r"^\s*\.(?:save|backup|restore|import|output|once|open|shell|system|clone)\b",
    re.IGNORECASE | re.MULTILINE,
)


@dataclass(frozen=True)
class _ExtractedHeredoc:
    index: int
    delimiter: str
    strip_tabs: bool
    quoted: bool
    body: str


@dataclass(frozen=True)
class _ShellTok:
    value: str
    is_op: bool = False
    was_quoted: bool = False
    adjacent_prev: bool = False
    has_shell_var_expansion: bool = False


def _is_shell_var_start(ch: str) -> bool:
    """Return True if ``$<ch>`` triggers POSIX/bash parameter expansion."""
    return ch.isalpha() or ch.isdigit() or ch in "_{@*#?-$!"


def _has_unescaped_cmd_sub(text: str) -> bool:
    """Return True if ``text`` contains unescaped ``$(`` or backticks.

    Used for *unquoted* heredocs where bash expands ``$(...)`` and backticks
    even inside single or double quotes (only backslash escapes them).
    """
    idx = 0
    length = len(text)
    while idx < length:
        ch = text[idx]
        if ch == "\\":
            idx += 2
            continue
        if ch == "`":
            return True
        if ch == "$" and idx + 1 < length and text[idx + 1] == "(":
            return True
        idx += 1
    return False


def _has_unescaped_shell_expansion(text: str) -> bool:
    """Return True if ``text`` contains unescaped ``$VAR``/``${...}``/``$(``/backticks."""
    idx = 0
    length = len(text)
    while idx < length:
        ch = text[idx]
        if ch == "\\":
            idx += 2
            continue
        if ch == "`":
            return True
        if (
            ch == "$"
            and idx + 1 < length
            and (text[idx + 1] == "(" or _is_shell_var_start(text[idx + 1]))
        ):
            return True
        idx += 1
    return False


def _extract_heredocs(command: str) -> tuple[str, list[_ExtractedHeredoc], str | None]:
    """Extract POSIX heredocs (``<<EOF``, ``<<'EOF'``, ``<<-EOF``, ``<<\\EOF``) before shell scan.

    Replaces each ``<<[-]DELIM`` header with ``<< __LOP_HEREDOC_N__`` so the
    shell tokenizer preserves exact command-segment ownership without seeing
    heredoc body characters (like Python ``>=``, ``->``, or ``<tag>``) as shell
    redirections.
    """
    lines = command.splitlines(keepends=True)
    out_lines: list[str] = []
    heredocs: list[_ExtractedHeredoc] = []
    in_single = False
    in_double = False
    line_idx = 0
    total_lines = len(lines)

    while line_idx < total_lines:
        line = lines[line_idx]
        line_idx += 1
        out_chars: list[str] = []
        pending: list[tuple[int, str, bool, bool]] = []
        i = 0
        n = len(line)
        prev_space_or_op = True

        while i < n:
            ch = line[i]
            if in_single:
                out_chars.append(ch)
                if ch == "'":
                    in_single = False
                prev_space_or_op = False
                i += 1
                continue
            if in_double:
                out_chars.append(ch)
                if ch == "\\" and i + 1 < n:
                    out_chars.append(line[i + 1])
                    i += 2
                    continue
                if ch == '"':
                    in_double = False
                prev_space_or_op = False
                i += 1
                continue

            if ch == "\\" and i + 1 < n:
                out_chars.append(ch)
                out_chars.append(line[i + 1])
                prev_space_or_op = False
                i += 2
                continue
            if ch == "'":
                in_single = True
                out_chars.append(ch)
                prev_space_or_op = False
                i += 1
                continue
            if ch == '"':
                in_double = True
                out_chars.append(ch)
                prev_space_or_op = False
                i += 1
                continue
            if ch == "#" and prev_space_or_op:
                out_chars.append(line[i:])
                break
            # Match << or <<- (never <<< here-string).
            if ch == "<" and i + 1 < n and line[i + 1] == "<":
                if i + 2 < n and line[i + 2] == "<":
                    out_chars.append("<<<")
                    prev_space_or_op = True
                    i += 3
                    continue
                j = i + 2
                strip_tabs = False
                if j < n and line[j] == "-":
                    strip_tabs = True
                    j += 1
                while j < n and line[j] in " \t":
                    j += 1
                delim_chars: list[str] = []
                quoted = False
                while j < n and line[j] not in " \t\r\n;|&<>()#":
                    c = line[j]
                    if c == "'":
                        quoted = True
                        j += 1
                        while j < n and line[j] != "'":
                            delim_chars.append(line[j])
                            j += 1
                        if j >= n:
                            return "", [], "unterminated quote in heredoc delimiter"
                        j += 1
                    elif c == '"':
                        quoted = True
                        j += 1
                        while j < n and line[j] != '"':
                            if line[j] == "\\" and j + 1 < n:
                                delim_chars.append(line[j + 1])
                                j += 2
                            else:
                                delim_chars.append(line[j])
                                j += 1
                        if j >= n:
                            return "", [], "unterminated quote in heredoc delimiter"
                        j += 1
                    elif c == "\\" and j + 1 < n:
                        quoted = True
                        delim_chars.append(line[j + 1])
                        j += 2
                    else:
                        delim_chars.append(c)
                        j += 1
                delim = "".join(delim_chars)
                if not delim:
                    return "", [], "malformed heredoc delimiter"
                hd_index = len(heredocs) + len(pending)
                pending.append((hd_index, delim, strip_tabs, quoted))
                out_chars.append(f" << {_HEREDOC_SENTINEL_TAG}{hd_index}__ ")
                prev_space_or_op = True
                i = j
                continue

            out_chars.append(ch)
            prev_space_or_op = ch in " \t\r\n;|&<>(){"
            i += 1

        out_lines.append("".join(out_chars))

        if pending:
            for hd_index, delim, strip_tabs, quoted in pending:
                body_lines: list[str] = []
                closed = False
                while line_idx < total_lines:
                    raw_body_line = lines[line_idx]
                    line_idx += 1
                    stripped_nl = raw_body_line.rstrip("\r\n")
                    cmp_line = stripped_nl.lstrip("\t") if strip_tabs else stripped_nl
                    if cmp_line == delim:
                        closed = True
                        break
                    body_lines.append(raw_body_line.lstrip("\t") if strip_tabs else raw_body_line)
                if not closed:
                    return "", [], f"unterminated heredoc delimiter {delim!r}"
                heredocs.append(
                    _ExtractedHeredoc(
                        index=hd_index,
                        delimiter=delim,
                        strip_tabs=strip_tabs,
                        quoted=quoted,
                        body="".join(body_lines),
                    )
                )

    return "".join(out_lines), heredocs, None


def _extract_balanced_parens(text: str, open_idx: int) -> tuple[str | None, int]:
    """Extract balanced ``(...)`` content starting at ``open_idx`` (respecting shell quotes)."""
    assert text[open_idx] == "("
    depth = 1
    i = open_idx + 1
    n = len(text)
    in_single = False
    in_double = False
    while i < n:
        ch = text[i]
        if in_single:
            if ch == "'":
                in_single = False
            i += 1
            continue
        if in_double:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_double = False
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "'":
            in_single = True
            i += 1
            continue
        if ch == '"':
            in_double = True
            i += 1
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return text[open_idx + 1 : i], i + 1
        i += 1
    return None, n


def _scan_shell_substitutions(shell_text: str, *, depth: int) -> str | None:
    """Recursively inspect ``$(...)``, backticks, and process substitutions outside ''."""
    i = 0
    n = len(shell_text)
    in_single = False
    in_double = False
    prev_space_or_op = True

    while i < n:
        ch = shell_text[i]
        if in_single:
            if ch == "'":
                in_single = False
            prev_space_or_op = False
            i += 1
            continue
        if in_double:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_double = False
                i += 1
                continue
            if ch == "`":
                j = i + 1
                inner_chars: list[str] = []
                while j < n and shell_text[j] != "`":
                    if (
                        shell_text[j] == "\\"
                        and j + 1 < n
                        and shell_text[j + 1] in ("$", "`", "\\", '"')
                    ):
                        inner_chars.append(shell_text[j + 1])
                        j += 2
                    else:
                        inner_chars.append(shell_text[j])
                        j += 1
                if j >= n:
                    return "unterminated backtick command substitution"
                reason = _inspect_command_write_reason_impl("".join(inner_chars), depth + 1)
                if reason is not None:
                    return reason
                i = j + 1
                continue
            if ch == "$" and i + 1 < n and shell_text[i + 1] == "(":
                outer_inner, end_idx = _extract_balanced_parens(shell_text, i + 1)
                if outer_inner is None:
                    return "unterminated command substitution"
                if outer_inner.startswith("("):
                    arith_inner, arith_end = _extract_balanced_parens(outer_inner, 0)
                    if arith_inner is not None and arith_end == len(outer_inner):
                        if _has_unescaped_cmd_sub(arith_inner):
                            return "command substitution inside arithmetic expansion"
                        i = end_idx
                        continue
                reason = _inspect_command_write_reason_impl(outer_inner, depth + 1)
                if reason is not None:
                    return reason
                i = end_idx
                continue
            i += 1
            continue

        if ch == "\\" and i + 1 < n:
            prev_space_or_op = False
            i += 2
            continue
        if ch == "#" and prev_space_or_op:
            while i < n and shell_text[i] != "\n":
                i += 1
            prev_space_or_op = True
            continue
        if ch == "'":
            in_single = True
            prev_space_or_op = False
            i += 1
            continue
        if ch == '"':
            in_double = True
            prev_space_or_op = False
            i += 1
            continue
        if ch == "`":
            j = i + 1
            inner_chars = []
            while j < n and shell_text[j] != "`":
                if shell_text[j] == "\\" and j + 1 < n and shell_text[j + 1] in ("$", "`", "\\"):
                    inner_chars.append(shell_text[j + 1])
                    j += 2
                else:
                    inner_chars.append(shell_text[j])
                    j += 1
            if j >= n:
                return "unterminated backtick command substitution"
            reason = _inspect_command_write_reason_impl("".join(inner_chars), depth + 1)
            if reason is not None:
                return reason
            prev_space_or_op = False
            i = j + 1
            continue
        if ch == "$" and i + 1 < n and shell_text[i + 1] == "(":
            outer_inner, end_idx = _extract_balanced_parens(shell_text, i + 1)
            if outer_inner is None:
                return "unterminated command substitution"
            if outer_inner.startswith("("):
                arith_inner, arith_end = _extract_balanced_parens(outer_inner, 0)
                if arith_inner is not None and arith_end == len(outer_inner):
                    if _has_unescaped_cmd_sub(arith_inner):
                        return "command substitution inside arithmetic expansion"
                    prev_space_or_op = False
                    i = end_idx
                    continue
            reason = _inspect_command_write_reason_impl(outer_inner, depth + 1)
            if reason is not None:
                return reason
            prev_space_or_op = False
            i = end_idx
            continue
        if ch == ">" and i + 1 < n and shell_text[i + 1] == "(":
            return "process substitution output redirection ('>(...)')"
        if ch == "<" and i + 1 < n and shell_text[i + 1] == "(":
            return "process substitution ('<(...)') is disallowed"

        prev_space_or_op = ch in " \t\r\n;|&<>(){"
        i += 1

    if in_single or in_double:
        return "unterminated shell quote"
    return None


def _tokenize_shell_for_audit(shell_text: str) -> tuple[list[_ShellTok], str | None]:
    """Quote-aware POSIX tokenizer preserving redirects, command separators, and quoting."""
    tokens: list[_ShellTok] = []
    i = 0
    n = len(shell_text)
    prev_was_space = True
    three_ops = ("<<<", "&>>")
    two_ops = ("&&", "||", "|&", ">>", ">|", "&>", ">&", "<>", "<<", "<&")
    one_ops = frozenset({";", "&", "|", ">", "<", "(", ")"})

    while i < n:
        ch = shell_text[i]
        if ch in " \t\r":
            prev_was_space = True
            i += 1
            continue
        if ch == "\n":
            tokens.append(_ShellTok("\n", is_op=True, adjacent_prev=False))
            prev_was_space = True
            i += 1
            continue
        if ch == "#" and (prev_was_space or (tokens and tokens[-1].is_op)):
            while i < n and shell_text[i] != "\n":
                i += 1
            prev_was_space = True
            continue
        if i + 2 < n and shell_text[i : i + 3] in three_ops:
            tokens.append(
                _ShellTok(shell_text[i : i + 3], is_op=True, adjacent_prev=not prev_was_space)
            )
            i += 3
            prev_was_space = False
            continue
        if i + 1 < n and shell_text[i : i + 2] in two_ops:
            tokens.append(
                _ShellTok(shell_text[i : i + 2], is_op=True, adjacent_prev=not prev_was_space)
            )
            i += 2
            prev_was_space = False
            continue
        if ch in one_ops:
            tokens.append(_ShellTok(ch, is_op=True, adjacent_prev=not prev_was_space))
            i += 1
            prev_was_space = False
            continue

        adjacent_prev = not prev_was_space
        buf: list[str] = []
        was_quoted = False
        has_var_exp = False
        while i < n:
            c = shell_text[i]
            if c in " \t\r\n" or c in one_ops:
                break
            if c == "$" and i + 1 < n and shell_text[i + 1] == "'":
                # ANSI-C quoting: $'...'
                was_quoted = True
                i += 2
                while i < n and shell_text[i] != "'":
                    if shell_text[i] == "\\" and i + 1 < n:
                        esc = shell_text[i + 1]
                        esc_map = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", "'": "'", '"': '"'}
                        buf.append(esc_map.get(esc, "\\" + esc))
                        i += 2
                    else:
                        buf.append(shell_text[i])
                        i += 1
                if i >= n:
                    return [], "unterminated ANSI-C single quote"
                i += 1
            elif c == "'":
                was_quoted = True
                i += 1
                start = i
                while i < n and shell_text[i] != "'":
                    i += 1
                if i >= n:
                    return [], "unterminated single quote"
                buf.append(shell_text[start:i])
                i += 1
            elif c == '"':
                was_quoted = True
                i += 1
                while i < n and shell_text[i] != '"':
                    if shell_text[i] == "\\" and i + 1 < n:
                        nxt = shell_text[i + 1]
                        if nxt in ('"', "\\", "$", "`"):
                            buf.append(nxt)
                        elif nxt == "\n":
                            pass
                        else:
                            buf.append("\\" + nxt)
                        i += 2
                    else:
                        if (
                            shell_text[i] == "$"
                            and i + 1 < n
                            and _is_shell_var_start(shell_text[i + 1])
                        ):
                            has_var_exp = True
                        buf.append(shell_text[i])
                        i += 1
                if i >= n:
                    return [], "unterminated double quote"
                i += 1
            elif c == "\\":
                if i + 1 < n:
                    nxt = shell_text[i + 1]
                    if nxt != "\n":
                        buf.append(nxt)
                    i += 2
                else:
                    return [], "trailing backslash escape"
            else:
                if c == "$" and i + 1 < n and _is_shell_var_start(shell_text[i + 1]):
                    has_var_exp = True
                buf.append(c)
                i += 1
        tokens.append(
            _ShellTok(
                "".join(buf),
                is_op=False,
                was_quoted=was_quoted,
                adjacent_prev=adjacent_prev,
                has_shell_var_expansion=has_var_exp,
            )
        )
        prev_was_space = False

    return tokens, None


def _check_sql_text_readonly(sql: str, *, allow_dot_commands: bool = False) -> str | None:
    """Return a refusal reason if SQL text contains write/DDL/PRAGMA-write operations."""
    stripped = sql.strip()
    if not stripped:
        return None
    if allow_dot_commands and _SQL_DOT_MUTATOR_RE.search(stripped):
        return "mutating sqlite3 dot-command"
    write_match = _SQL_WRITE_KEYWORD_RE.search(stripped)
    if write_match is not None:
        return f"mutating SQL keyword {write_match.group(0).upper()!r}"
    if _SQL_DANGEROUS_PRAGMA_RE.search(stripped):
        return "mutating SQL PRAGMA statement"
    return None


def _resolve_constant_string(node: ast.AST, string_vars: dict[str, str]) -> str | None:
    """Resolve simple constant string literals, concatenations, or known literal variables."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        return string_vars.get(node.id)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _resolve_constant_string(node.left, string_vars)
        right = _resolve_constant_string(node.right, string_vars)
        if left is not None and right is not None:
            return left + right
    return None


def _is_safe_readonly_open_mode(mode: str, *, is_tarfile: bool = False) -> bool:
    """Return True iff ``mode`` is a strictly read-only file/archive mode literal."""
    if not mode:
        return False
    if any(ch in mode for ch in ("w", "a", "x", "+", "W", "A", "X")):
        return False
    if is_tarfile:
        return mode == "r" or mode.startswith(("r:", "r|"))
    return "r" in mode and set(mode) <= {"r", "b", "t", "U"}


def _check_readonly_zero_write_bin(
    bin_name: str,
    resolved_args: list[str | None],
    label: str,
    *,
    bool_flags: frozenset[str] = frozenset(),
    val_flags: frozenset[str] = frozenset(),
    dyn_val_flags: frozenset[str] = frozenset(),
    prefix_val_flags: tuple[str, ...] = (),
    short_cluster_chars: frozenset[str] = frozenset(),
    allow_dash_digits: bool = False,
    allow_double_dash: bool = True,
) -> str | None:
    """Validate strictly read-only flag allowlist for binaries with zero write flags."""
    i = 0
    n = len(resolved_args)
    after_sep = False
    seen_positional = False
    while i < n:
        val = resolved_args[i]
        if after_sep:
            i += 1
            continue
        if val is None:
            seen_positional = True
            i += 1
            continue
        if allow_double_dash and val == "--":
            after_sep = True
            i += 1
            continue
        if val.startswith("-"):
            if seen_positional:
                return f"flag {val!r} after path in subprocess {bin_name} in {label}()"
            if val in bool_flags:
                i += 1
                continue
            if val in val_flags or val in dyn_val_flags:
                if i + 1 >= n:
                    return f"missing value for flag {val!r} in subprocess {bin_name} in {label}()"
                opt_val = resolved_args[i + 1]
                if opt_val is None:
                    if val not in dyn_val_flags:
                        return (
                            f"non-constant value for flag {val!r} in subprocess {bin_name} "
                            f"in {label}()"
                        )
                elif not opt_val or opt_val.startswith("-"):
                    return (
                        f"disallowed value {opt_val!r} for flag {val!r} in subprocess "
                        f"{bin_name} in {label}()"
                    )
                i += 2
                continue
            if prefix_val_flags and any(
                val.startswith(prefix) and len(val) > len(prefix) for prefix in prefix_val_flags
            ):
                i += 1
                continue
            if allow_dash_digits and len(val) >= 2 and val[1:].isdigit():
                i += 1
                continue
            if (
                short_cluster_chars
                and not val.startswith("--")
                and len(val) >= 2
                and set(val[1:]) <= short_cluster_chars
            ):
                i += 1
                continue
            return f"disallowed flag {val!r} in subprocess {bin_name} in {label}()"
        seen_positional = True
        i += 1
    return None


def _expr_has_non_dash_prefix(node: ast.AST) -> bool:
    """Return True iff ``node`` provably evaluates to an exact ``str`` not starting with ``'-'``.

    Used by ``unzip`` to allow ``f"./{z}"`` before trailing member names while
    blocking dynamic variables and ``+`` concatenation (where a ``str``
    subclass overriding ``__radd__`` runs before ``str.__add__``) that could
    smuggle Info-ZIP option-negation flags like ``--p`` / ``--l`` / ``---v``.
    CPython ``BUILD_STRING`` on an f-string always produces a plain ``str``
    beginning with the leading literal constant.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return bool(node.value) and not node.value.startswith("-")
    if isinstance(node, ast.JoinedStr) and node.values:
        first = node.values[0]
        return (
            isinstance(first, ast.Constant)
            and isinstance(first.value, str)
            and bool(first.value)
            and not first.value.startswith("-")
        )
    return False


def _check_safe_subprocess_bin_args(
    bin_name: str,
    resolved_args: list[str | None],
    label: str,
    *,
    arg_nodes: Sequence[ast.AST] | None = None,
) -> str | None:
    """Enforce strict per-binary read-only flag & shape allowlists on subprocess bins.

    ``resolved_args`` holds each argument in ``args[1:]`` resolved to a constant
    string or ``None`` when dynamic (e.g. a loop path variable ``str(p)``).
    Every binary uses an explicit read-only option allowlist and option-value
    state machine (no GNU prefix abbreviations, no unvalidated dynamic flags,
    and ``--`` / explicit input flags wherever a binary exposes any write option).
    """
    n = len(resolved_args)

    if bin_name == "pdftotext":
        # Strict 2-phase parser: allowlisted read-only flags BEFORE positionals,
        # then EXACTLY 2 positional args ``[input_pdf, "-"]`` where positional #2
        # is literal ``"-"`` (blocks ``pdftotext in.pdf out.txt -opw -``).
        bool_flags = frozenset(
            {
                "-layout",
                "-raw",
                "-nodiag",
                "-htmlmeta",
                "-tsv",
                "-bbox",
                "-bbox-layout",
                "-nopgbrk",
                "-q",
                "-clip",
                "-cropbox",
            }
        )
        dyn_numeric_flags = frozenset({"-f", "-l", "-r", "-x", "-y", "-W", "-H", "-fixed"})
        const_val_flags = frozenset({"-eol", "-enc"})
        i = 0
        while i < n:
            val = resolved_args[i]
            if val is None:
                break
            if val in bool_flags:
                i += 1
                continue
            if val in dyn_numeric_flags or val in const_val_flags:
                if i + 1 >= n:
                    return f"missing value for {val!r} in subprocess pdftotext in {label}()"
                opt_val = resolved_args[i + 1]
                if opt_val is None:
                    if val not in dyn_numeric_flags:
                        return (
                            f"non-constant value for {val!r} in subprocess pdftotext in {label}()"
                        )
                elif not opt_val or opt_val.startswith("-"):
                    return (
                        f"disallowed value {opt_val!r} for {val!r} in subprocess pdftotext "
                        f"in {label}()"
                    )
                i += 2
                continue
            if val.startswith("-"):
                return f"disallowed flag {val!r} in subprocess pdftotext in {label}()"
            break
        positionals = resolved_args[i:]
        if len(positionals) != 2 or positionals[1] != "-":
            return (
                f"disallowed subprocess pdftotext (require exactly [input_pdf, '-'] after flags) "
                f"in {label}()"
            )
        if positionals[0] is not None and (not positionals[0] or positionals[0].startswith("-")):
            return f"disallowed input path {positionals[0]!r} in subprocess pdftotext in {label}()"
        return None

    if bin_name == "tesseract":
        # Strict state machine: ONLY allowlisted 1-value flags with constant
        # values, NO ``-c`` / ``--user-words`` / configfiles, and EXACTLY 2
        # positional args ``[input_img, "stdout"]`` where positional #2 is
        # literal ``"stdout"`` (blocks flag-shifting via ``args[0]``).
        val_flags = frozenset({"--psm", "--oem", "-l", "--dpi", "--tessdata-dir"})
        positionals = []
        i = 0
        while i < n:
            val = resolved_args[i]
            if val in val_flags:
                if i + 1 >= n:
                    return f"missing value for {val!r} in subprocess tesseract in {label}()"
                opt_val = resolved_args[i + 1]
                if opt_val is None or not opt_val or opt_val.startswith("-") or "=" in opt_val:
                    return f"disallowed value for {val!r} in subprocess tesseract in {label}()"
                i += 2
                continue
            if val is not None and val.startswith("-"):
                return f"disallowed flag {val!r} in subprocess tesseract in {label}()"
            positionals.append(val)
            i += 1
        if len(positionals) != 2 or positionals[1] != "stdout":
            return (
                f"disallowed subprocess tesseract (require exactly [input_img, 'stdout']) "
                f"in {label}()"
            )
        if positionals[0] is not None and not positionals[0]:
            return f"empty input path in subprocess tesseract in {label}()"
        return None

    if bin_name == "unzip":
        # Strict state machine: ONLY allowlisted read-only flags BEFORE the
        # archive path, requiring at least one of ``-l/-p/-Z/-v/-t`` before the
        # archive; forbid ``-x/-d/-o/-u/-f`` or ANY flag after archive path.
        ro_modes = frozenset({"-l", "-p", "-Z", "-v", "-t"})
        ro_mods = frozenset({"-q", "-qq", "-C", "-a", "-aa"})
        ro_short_chars = frozenset({"l", "p", "v", "t", "q", "C", "a"})
        zipinfo_chars = frozenset({"1", "2", "s", "m", "l", "v", "h", "t", "T", "z", "C"})
        has_ro_mode = False
        i = 0
        while i < n:
            val = resolved_args[i]
            if val is None:
                break
            if val.startswith("--") or val == "-":
                return f"disallowed flag {val!r} in subprocess unzip in {label}()"
            if val.startswith("-"):
                if val in ro_modes:
                    has_ro_mode = True
                    i += 1
                    continue
                if val in ro_mods:
                    i += 1
                    continue
                if val.startswith("-Z") and set(val[2:]) <= zipinfo_chars:
                    has_ro_mode = True
                    i += 1
                    continue
                if len(val) >= 2 and set(val[1:]) <= ro_short_chars:
                    if any(ch in val[1:] for ch in ("l", "p", "v", "t")):
                        has_ro_mode = True
                    i += 1
                    continue
                return f"disallowed flag {val!r} in subprocess unzip in {label}()"
            break
        if not has_ro_mode:
            return f"disallowed subprocess unzip without -l/-p/-Z/-v/-t before archive in {label}()"
        if i >= n:
            return f"missing archive path in subprocess unzip in {label}()"
        # ``resolved_args[i]`` is the archive path. Info-ZIP UnZip 6.00 supports
        # option negation (``--l``, ``--p``, ``--t``, ``---v``) and ignores
        # ``--`` as end-of-options, so a bare dynamic archive before trailing
        # args could cancel read-only mode and extract the trailing arg. Allow a
        # dynamic archive before trailing args ONLY in ``-Z*`` ZipInfo mode
        # (first arg, which has no extraction path) or with a provably non-``-``
        # f-string prefix (e.g. ``f"./{z}"``). Sole dynamic archive
        # (``i + 1 == n``) stays safe because no trailing archive exists.
        is_zipinfo_mode = bool(
            resolved_args and resolved_args[0] is not None and resolved_args[0].startswith("-Z")
        )
        if resolved_args[i] is None and i + 1 < n and not is_zipinfo_mode:
            has_safe_prefix = (
                arg_nodes is not None
                and i < len(arg_nodes)
                and _expr_has_non_dash_prefix(arg_nodes[i])
            )
            if not has_safe_prefix:
                return (
                    "disallowed dynamic archive before trailing args in subprocess unzip "
                    f"(use constant path, './' prefix, or zipfile.ZipFile) in {label}()"
                )
        # Trailing member paths MUST be constant non-flag strings.
        for member in resolved_args[i + 1 :]:
            if member is None:
                return f"non-constant member argument in subprocess unzip in {label}()"
            if not member or member.startswith("-"):
                return f"disallowed flag {member!r} after archive in subprocess unzip in {label}()"
        return None

    if bin_name == "tar":
        # Strict allowlist supporting BOTH flagged (``-tf``, ``-xOf``, ``--list``,
        # ``--extract --to-stdout``) AND legacy flagless (``tar tf <archive>``).
        # Every long flag must match an exact allowlisted read-only long flag
        # (blocks ``-I``, ``--use-compress-program``, ``--exclude -O``,
        # ``--index-file``, ``--listed-incremental``, and GNU prefix abbreviations).
        allowed_short = frozenset({"t", "x", "O", "z", "j", "J", "v", "f"})
        allowed_long_bool = frozenset(
            {
                "--list",
                "--extract",
                "--to-stdout",
                "--gzip",
                "--bzip2",
                "--xz",
                "--verbose",
                "--wildcards",
                "--no-anchored",
            }
        )
        has_list = False
        has_extract = False
        has_stdout = False
        need_file_arg = False
        after_sep = False
        seen_member = False
        for i, val in enumerate(resolved_args):
            if need_file_arg:
                if val is not None and (not val or (val.startswith("-") and val != "-")):
                    return f"disallowed archive operand {val!r} in subprocess tar in {label}()"
                need_file_arg = False
                continue
            if after_sep:
                if val is None:
                    return f"non-constant member argument in subprocess tar in {label}()"
                continue
            if val is None:
                return f"non-constant flag/argument in subprocess tar in {label}()"
            if seen_member:
                # Reject any trailing option (including ``-O`` / ``--to-stdout``
                # / ``--``) after a member operand: BSD/POSIX ``tar`` stops
                # parsing flags at the first non-option operand, so a trailing
                # ``-O`` would be treated as a member name while ``-xf``
                # extracts earlier members to disk.
                if val.startswith("-"):
                    return (
                        f"disallowed trailing option {val!r} after member in subprocess tar "
                        f"in {label}()"
                    )
                continue
            if val == "--":
                after_sep = True
                continue
            if i == 0 and not val.startswith("-"):
                # Legacy flagless tar option cluster (e.g. ``tar tf <archive>``).
                if not val or not (set(val) <= allowed_short):
                    return f"disallowed subprocess 'tar {val}' in {label}()"
                if "f" in val and (val.count("f") > 1 or not val.endswith("f")):
                    return f"disallowed subprocess 'tar {val}' in {label}()"
                if "t" in val:
                    has_list = True
                if "x" in val:
                    has_extract = True
                if "O" in val:
                    has_stdout = True
                if "f" in val:
                    need_file_arg = True
                continue
            if val.startswith("--"):
                if val == "--file":
                    need_file_arg = True
                    continue
                if val.startswith("--file="):
                    if len(val) == len("--file="):
                        return f"empty --file= operand in subprocess tar in {label}()"
                    continue
                if val == "--list":
                    has_list = True
                    continue
                if val == "--extract":
                    has_extract = True
                    continue
                if val == "--to-stdout":
                    has_stdout = True
                    continue
                if val in allowed_long_bool:
                    continue
                return f"disallowed subprocess 'tar {val}' in {label}()"
            if val.startswith("-") and len(val) >= 2:
                cluster = val[1:]
                for j, ch in enumerate(cluster):
                    if ch == "f":
                        if j + 1 == len(cluster):
                            need_file_arg = True
                        break
                    if ch == "t":
                        has_list = True
                    elif ch == "x":
                        has_extract = True
                    elif ch == "O":
                        has_stdout = True
                    elif ch in {"z", "j", "J", "v"}:
                        continue
                    else:
                        return f"disallowed subprocess 'tar {val}' in {label}()"
                continue
            if val == "-":
                return f"disallowed subprocess 'tar -' in {label}()"
            # Constant non-flag member name.
            seen_member = True
        if need_file_arg:
            return f"missing archive operand for tar -f/--file in {label}()"
        if has_list and has_extract:
            return f"ambiguous tar mode (-t and -x) in {label}()"
        if has_extract and not has_stdout:
            return f"disallowed subprocess tar extraction without -O/--to-stdout in {label}()"
        if not (has_list or (has_extract and has_stdout)):
            return f"disallowed subprocess tar without -t/--list or -x -O in {label}()"
        return None

    if bin_name == "git":
        # Every git flag/subcommand before ``--`` must be a constant string and
        # pass :func:`_check_git_args`.
        normalized: list[str] = []
        seen_sep = False
        for val in resolved_args:
            if seen_sep:
                normalized.append(val if val is not None else "PATH")
                continue
            if val is None:
                return f"non-constant argument before '--' in subprocess git in {label}()"
            normalized.append(val)
            if val == "--":
                seen_sep = True
        git_err = _check_git_args(normalized)
        if git_err is not None:
            return f"disallowed subprocess {git_err} in {label}()"
        return None

    if bin_name == "find":
        # Require constant non-flag root path(s) at position 0+ (blocks
        # ``find -delete`` and dynamic ``args[0]`` on GNU find), followed ONLY
        # by strict read-only predicates. Dynamic args are permitted ONLY as the
        # pattern value of ``-name``/``-iname``/``-path``/``-ipath``.
        if not resolved_args:
            return f"missing root path in subprocess find in {label}()"
        first = resolved_args[0]
        if first is None:
            return f"non-constant root path in subprocess find in {label}()"
        if not first or first.startswith("-") or first in {"(", ")", "!"}:
            return f"disallowed subprocess 'find {first}' in {label}()"
        i = 1
        while i < n:
            val = resolved_args[i]
            if val is None or val.startswith("-") or val in {"(", ")", "!"}:
                break
            i += 1
        dyn_val_preds = frozenset({"-name", "-iname", "-path", "-ipath"})
        const_val_preds = frozenset({"-maxdepth", "-mindepth", "-type", "-size", "-mtime", "-mmin"})
        zero_arg_preds = frozenset(
            {
                "-empty",
                "-not",
                "-and",
                "-or",
                "-a",
                "-o",
                "(",
                ")",
                "!",
                "-print",
                "-print0",
                "-ls",
            }
        )
        while i < n:
            val = resolved_args[i]
            if val is None:
                return f"non-constant flag/argument in subprocess find in {label}()"
            if val in zero_arg_preds:
                i += 1
                continue
            if val in dyn_val_preds:
                if i + 1 >= n:
                    return f"missing argument for find {val!r} in {label}()"
                i += 2
                continue
            if val in const_val_preds:
                if i + 1 >= n:
                    return f"missing argument for find {val!r} in {label}()"
                arg_v = resolved_args[i + 1]
                if arg_v is None or not arg_v:
                    return f"non-constant value for find {val!r} in {label}()"
                if val in {"-maxdepth", "-mindepth"} and not arg_v.isdigit():
                    return f"disallowed value {arg_v!r} for find {val!r} in {label}()"
                if val == "-type" and not (set(arg_v) <= set("bcdpflsD,")):
                    return f"disallowed value {arg_v!r} for find -type in {label}()"
                if val in {"-size", "-mtime", "-mmin"} and not re.match(
                    r"^[+-]?\d+[bcwkMG]?$", arg_v
                ):
                    return f"disallowed value {arg_v!r} for find {val!r} in {label}()"
                i += 2
                continue
            return f"disallowed subprocess 'find {val}' in {label}()"
        return None

    if bin_name == "exiftool":
        # Strict read-only allowlist (blocks Perl eval ``-if``/``-p``, write
        # flags ``-w``/``-W``/``-o``/``-@``/``-TagsFromFile``/``-Tag=Val``).
        # Dynamic file paths are allowed ONLY after literal ``"--"`` so a
        # dynamic string can never smuggle ``-Artist=PWNED`` or ``-if``.
        bool_flags = frozenset(
            {
                "-json",
                "-j",
                "-s",
                "-s1",
                "-s2",
                "-s3",
                "-S",
                "-a",
                "-G",
                "-G0",
                "-G1",
                "-n",
                "-q",
                "-t",
                "-T",
                "-csv",
                "-fast",
                "-fast2",
                "-b",
                "-u",
                "-struct",
                "-e",
                "-ee",
            }
        )
        after_sep = False
        seen_const_file = False
        i = 0
        while i < n:
            val = resolved_args[i]
            if after_sep:
                if val is not None and "=" in val:
                    return f"disallowed subprocess 'exiftool {val}' in {label}()"
                i += 1
                continue
            if val is None:
                return f"non-constant argument before '--' in subprocess exiftool in {label}()"
            if val == "--":
                after_sep = True
                i += 1
                continue
            if "=" in val:
                return f"disallowed subprocess 'exiftool {val}' in {label}()"
            if val == "-charset":
                if seen_const_file:
                    return f"flag after path in subprocess exiftool in {label}()"
                if i + 1 >= n:
                    return f"missing value for exiftool -charset in {label}()"
                cv = resolved_args[i + 1]
                if cv is None or not cv or cv.startswith(("-", "\u2212")) or "=" in cv:
                    return f"disallowed value for exiftool -charset in {label}()"
                i += 2
                continue
            if val in bool_flags:
                if seen_const_file:
                    return f"flag after path in subprocess exiftool in {label}()"
                i += 1
                continue
            if val.startswith(("-", "\u2212")):
                return f"disallowed subprocess 'exiftool {val}' in {label}()"
            seen_const_file = True
            i += 1
        return None

    if bin_name == "ffprobe":
        # Strict read-only allowlist (blocks ``-report``, ``-o``, unknown flags).
        # Dynamic input paths MUST follow ``-i`` or ``--`` so a dynamic argument
        # can never smuggle ``-report`` (which writes ``ffprobe-*.log`` on parse).
        const_val_flags = frozenset(
            {"-v", "-loglevel", "-show_entries", "-select_streams", "-of", "-print_format"}
        )
        bool_flags = frozenset(
            {
                "-hide_banner",
                "-show_format",
                "-show_streams",
                "-show_frames",
                "-show_packets",
                "-show_chapters",
                "-show_programs",
                "-count_frames",
                "-count_packets",
                "-sexagesimal",
                "-pretty",
                "-unit",
                "-prefix",
                "-byte_binary_prefix",
            }
        )
        after_sep = False
        seen_pos = False
        i = 0
        while i < n:
            val = resolved_args[i]
            if after_sep:
                seen_pos = True
                i += 1
                continue
            if val is None:
                return (
                    f"non-constant positional without '-i' or '--' in subprocess ffprobe "
                    f"in {label}()"
                )
            if val == "--":
                after_sep = True
                i += 1
                continue
            if val == "-i":
                if i + 1 >= n:
                    return f"missing input path for ffprobe -i in {label}()"
                inp = resolved_args[i + 1]
                if inp is not None and not inp:
                    return f"empty input path for ffprobe -i in {label}()"
                i += 2
                continue
            if val in const_val_flags:
                if seen_pos:
                    return f"flag after input path in subprocess ffprobe in {label}()"
                if i + 1 >= n:
                    return f"missing value for ffprobe {val!r} in {label}()"
                fv = resolved_args[i + 1]
                if fv is None or not fv or fv.startswith("-"):
                    return f"disallowed value for ffprobe {val!r} in {label}()"
                i += 2
                continue
            if val in bool_flags:
                if seen_pos:
                    return f"flag after input path in subprocess ffprobe in {label}()"
                i += 1
                continue
            if val.startswith("-"):
                return f"disallowed flag {val!r} in subprocess ffprobe in {label}()"
            seen_pos = True
            i += 1
        return None

    if bin_name == "file":
        # Strict read-only allowlist (blocks ``-C``/``--compile`` writing ``magic.mgc``).
        # Dynamic paths require ``--`` so a dynamic arg can never smuggle ``-C``.
        bool_flags = frozenset(
            {
                "-b",
                "--brief",
                "-i",
                "--mime",
                "--mime-type",
                "--mime-encoding",
                "-L",
                "--dereference",
                "-z",
                "--uncompress",
                "-k",
                "--keep-going",
                "-s",
                "--special-files",
                "-N",
                "--no-pad",
                "-h",
                "--no-dereference",
            }
        )
        after_sep = False
        seen_const_path = False
        for val in resolved_args:
            if after_sep:
                continue
            if val is None:
                return f"non-constant argument before '--' in subprocess file in {label}()"
            if val == "--":
                after_sep = True
                continue
            if val in bool_flags:
                if seen_const_path:
                    return f"flag after path in subprocess file in {label}()"
                continue
            if val.startswith("-"):
                return f"disallowed flag {val!r} in subprocess file in {label}()"
            seen_const_path = True
        return None

    if bin_name == "mediainfo":
        # Strict read-only allowlist (blocks ``--LogFile=...``). Because MediaInfo
        # CLI does not halt option parsing on ``--`` and only writes ``LogFile``
        # when at least one filename enters ``List``, a dynamic positional is
        # allowed ONLY when it is the sole positional (if it starts with ``--LogFile=``
        # then ``List`` stays empty and MediaInfo exits at ``Usage()`` without writing).
        exact_flags_low = frozenset(
            {"-f", "--full", "--output=json", "--output=xml", "--output=text", "--output=csv"}
        )
        i = 0
        while i < n:
            val = resolved_args[i]
            if val is None:
                break
            if val == "--":
                i += 1
                break
            low = val.lower()
            if low in exact_flags_low or (
                low.startswith("--inform=") and len(val) > len("--inform=") and "file://" not in low
            ):
                i += 1
                continue
            if val.startswith("-"):
                return f"disallowed flag {val!r} in subprocess mediainfo in {label}()"
            break
        positionals = resolved_args[i:]
        if not positionals:
            return f"missing input path in subprocess mediainfo in {label}()"
        if any(p is None for p in positionals):
            if len(positionals) != 1:
                return (
                    f"multiple positionals with dynamic path in subprocess mediainfo in {label}()"
                )
        else:
            for p in positionals:
                if p is not None and (not p or p.startswith("-")):
                    return f"disallowed flag {p!r} in subprocess mediainfo in {label}()"
        return None

    if bin_name == "antiword":
        return _check_readonly_zero_write_bin(
            bin_name,
            resolved_args,
            label,
            bool_flags=frozenset({"-t", "-r", "-s", "-f"}),
            val_flags=frozenset({"-w", "-m"}),
            allow_double_dash=False,
        )

    if bin_name == "catdoc":
        return _check_readonly_zero_write_bin(
            bin_name,
            resolved_args,
            label,
            bool_flags=frozenset({"-a", "-b", "-u", "-v", "-w", "-x"}),
            val_flags=frozenset({"-s", "-d", "-m"}),
            allow_double_dash=False,
        )

    if bin_name == "xls2csv":
        return _check_readonly_zero_write_bin(
            bin_name,
            resolved_args,
            label,
            bool_flags=frozenset({"-x", "-v", "-g"}),
            val_flags=frozenset({"-s", "-d", "-c", "-b", "-q", "-f"}),
            allow_double_dash=False,
        )

    if bin_name == "pdfinfo":
        return _check_readonly_zero_write_bin(
            bin_name,
            resolved_args,
            label,
            bool_flags=frozenset(
                {
                    "-box",
                    "-meta",
                    "-custom",
                    "-js",
                    "-struct",
                    "-struct-text",
                    "-isodates",
                    "-rawdates",
                    "-dests",
                    "-url",
                    "-listenc",
                }
            ),
            val_flags=frozenset({"-enc"}),
            dyn_val_flags=frozenset({"-f", "-l"}),
            allow_double_dash=False,
        )

    if bin_name == "pdffonts":
        return _check_readonly_zero_write_bin(
            bin_name,
            resolved_args,
            label,
            bool_flags=frozenset({"-subst"}),
            dyn_val_flags=frozenset({"-f", "-l"}),
            allow_double_dash=False,
        )

    if bin_name == "strings":
        return _check_readonly_zero_write_bin(
            bin_name,
            resolved_args,
            label,
            bool_flags=frozenset(
                {
                    "-a",
                    "--all",
                    "-f",
                    "--print-file-name",
                    "-o",
                    "--radix=o",
                    "--radix=d",
                    "--radix=x",
                    "-w",
                    "--include-all-whitespace",
                }
            ),
            val_flags=frozenset({"-n", "--bytes", "-t", "--radix", "-e", "--encoding"}),
            prefix_val_flags=("--bytes=", "--encoding="),
            allow_dash_digits=True,
        )

    if bin_name == "stat":
        return _check_readonly_zero_write_bin(
            bin_name,
            resolved_args,
            label,
            bool_flags=frozenset(
                {"-L", "--dereference", "-f", "--file-system", "-t", "--terse", "-x", "-r", "-s"}
            ),
            val_flags=frozenset({"-c", "--format", "--printf"}),
            prefix_val_flags=("--format=", "--printf="),
        )

    if bin_name == "wc":
        return _check_readonly_zero_write_bin(
            bin_name,
            resolved_args,
            label,
            bool_flags=frozenset(
                {
                    "-l",
                    "--lines",
                    "-w",
                    "--words",
                    "-c",
                    "--bytes",
                    "-m",
                    "--chars",
                    "-L",
                    "--max-line-length",
                }
            ),
            short_cluster_chars=frozenset("lwcmL"),
        )

    if bin_name == "ls":
        return _check_readonly_zero_write_bin(
            bin_name,
            resolved_args,
            label,
            bool_flags=frozenset(
                {
                    "--all",
                    "--almost-all",
                    "--human-readable",
                    "--recursive",
                    "--reverse",
                    "--directory",
                    "--classify",
                    "--full-time",
                    "--color=never",
                    "--time-style=long-iso",
                    "--time-style=iso",
                    "--time-style=full-iso",
                }
            ),
            short_cluster_chars=frozenset("laAhRrtS1dFmpqLCx"),
        )

    if bin_name == "dpkg-query":
        return _check_readonly_zero_write_bin(
            bin_name,
            resolved_args,
            label,
            bool_flags=frozenset(
                {
                    "-l",
                    "--list",
                    "-s",
                    "--status",
                    "-L",
                    "--listfiles",
                    "-S",
                    "--search",
                    "-W",
                    "--show",
                }
            ),
            val_flags=frozenset({"-f", "--showformat"}),
            prefix_val_flags=("--showformat=",),
        )

    if bin_name == "fc-list":
        return _check_readonly_zero_write_bin(
            bin_name,
            resolved_args,
            label,
            bool_flags=frozenset({"-v", "--verbose", "-b", "--brief", "-q", "--quiet"}),
            val_flags=frozenset({"-f", "--format"}),
            prefix_val_flags=("--format=",),
        )

    return f"disallowed subprocess binary {bin_name!r} in {label}()"


def _is_sensitive_binding(target: str) -> bool:
    """Return True if a module or symbol target is security-sensitive."""
    if target in _PY_OPENER_SYMBOLS or target in {"subprocess.run", "subprocess.check_output"}:
        return True
    return any(part in _PY_SENSITIVE_BINDING_MODULES for part in target.split("."))


def _inspect_python_code(code: str) -> str | None:
    """Fail-closed Python AST auditor for read-only verifier inspection scripts."""
    try:
        tree = ast.parse(code)
    except SyntaxError as err:
        line_no = err.lineno or 1
        return f"invalid Python syntax at line {line_no}: {err.msg}"

    # Monotonic binding sets (never overwritten by decoy nested imports/assigns).
    module_bindings: dict[str, set[str]] = {}
    symbol_bindings: dict[str, set[str]] = {}
    import_bound_names: set[str] = set()
    imported_root_modules: set[str] = set()
    path_vars: set[str] = set()
    zipfile_vars: set[str] = set()
    mem_io_vars: set[str] = set()
    string_vars: dict[str, str] = {}
    seq_vars: dict[str, ast.Tuple] = {}
    mutable_list_vars: set[str] = set()
    poisoned_string_vars: set[str] = set()
    poisoned_seq_vars: set[str] = set()
    assigned_names: set[str] = set()
    assign_counts: dict[str, int] = {}
    direct_call_func_ids: set[int] = set()
    direct_attr_value_ids: set[int] = set()

    def _collect_target_names(target: ast.AST, out: list[str]) -> None:
        if isinstance(target, ast.Name):
            out.append(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                _collect_target_names(elt, out)
        elif isinstance(target, ast.Starred):
            _collect_target_names(target.value, out)

    def _poison_binding(name: str, *, mark_assigned: bool = True) -> None:
        poisoned_string_vars.add(name)
        poisoned_seq_vars.add(name)
        if mark_assigned:
            assigned_names.add(name)

    type_alias_cls = getattr(ast, "TypeAlias", None)
    type_param_classes = tuple(
        cls
        for cls in (
            getattr(ast, "TypeVar", None),
            getattr(ast, "ParamSpec", None),
            getattr(ast, "TypeVarTuple", None),
        )
        if cls is not None
    )

    # Pre-pass: record direct call/attribute positions and track ALL Python
    # binding forms (including match/case patterns, imports, comprehensions,
    # annotations, deletions, and multi-target assignments) fail-closed.
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            direct_call_func_ids.add(id(node.func))
        elif isinstance(node, ast.Attribute):
            direct_attr_value_ids.add(id(node.value))
        elif isinstance(node, ast.Assign):
            is_multi_target = len(node.targets) > 1
            for target in node.targets:
                if isinstance(target, ast.Name):
                    assign_counts[target.id] = assign_counts.get(target.id, 0) + 1
                    assigned_names.add(target.id)
                    if is_multi_target:
                        poisoned_seq_vars.add(target.id)
                else:
                    names: list[str] = []
                    _collect_target_names(target, names)
                    for nm in names:
                        _poison_binding(nm)
        elif isinstance(node, ast.AnnAssign):
            if node.value is not None and isinstance(node.target, ast.Name):
                assign_counts[node.target.id] = assign_counts.get(node.target.id, 0) + 1
                assigned_names.add(node.target.id)
            else:
                names = []
                _collect_target_names(node.target, names)
                for nm in names:
                    _poison_binding(nm)
        elif isinstance(node, ast.AugAssign):
            names = []
            _collect_target_names(node.target, names)
            for nm in names:
                _poison_binding(nm)
        elif isinstance(node, ast.Delete):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    _poison_binding(target.id)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            names = []
            _collect_target_names(node.target, names)
            for nm in names:
                _poison_binding(nm)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    names = []
                    _collect_target_names(item.optional_vars, names)
                    for nm in names:
                        _poison_binding(nm)
        elif isinstance(node, ast.NamedExpr):
            _poison_binding(node.target.id)
        elif isinstance(node, ast.arg):
            _poison_binding(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            _poison_binding(node.name)
        elif isinstance(node, ast.comprehension):
            names = []
            _collect_target_names(node.target, names)
            for nm in names:
                _poison_binding(nm)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            _poison_binding(node.name)
        elif isinstance(node, ast.MatchAs) and node.name is not None:
            _poison_binding(node.name)
        elif isinstance(node, ast.MatchStar) and node.name is not None:
            _poison_binding(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest is not None:
            _poison_binding(node.rest)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname if alias.asname is not None else alias.name.split(".")[0]
                import_bound_names.add(bound)
                _poison_binding(bound, mark_assigned=False)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    bound = alias.asname or alias.name
                    import_bound_names.add(bound)
                    _poison_binding(bound, mark_assigned=False)
        elif type_alias_cls is not None and isinstance(node, type_alias_cls):
            alias_name = getattr(node, "name", None)
            if isinstance(alias_name, ast.Name):
                _poison_binding(alias_name.id)
        elif type_param_classes and isinstance(node, type_param_classes):
            tp_name = getattr(node, "name", None)
            if isinstance(tp_name, str) and tp_name:
                _poison_binding(tp_name)

    for var_name, count in assign_counts.items():
        if count != 1:
            poisoned_string_vars.add(var_name)
            poisoned_seq_vars.add(var_name)

    shadowed_builtins: set[str] = assigned_names | import_bound_names

    def _is_path_expr(expr: ast.AST) -> bool:
        if isinstance(expr, ast.Name):
            return expr.id in path_vars
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Div):
            return _is_path_expr(expr.left)
        if isinstance(expr, ast.Attribute):
            if expr.attr in {"parent", "parents"} and _is_path_expr(expr.value):
                return True
        if isinstance(expr, ast.Call):
            fn = expr.func
            if isinstance(fn, ast.Name):
                targets = symbol_bindings.get(fn.id, {fn.id})
                if fn.id in _PY_PATH_CTORS or any(
                    t.split(".")[-1] in _PY_PATH_CTORS for t in targets
                ):
                    return True
            elif isinstance(fn, ast.Attribute):
                if fn.attr in _PY_PATH_CTORS:
                    return True
                if fn.attr in {
                    "resolve",
                    "expanduser",
                    "absolute",
                    "with_name",
                    "with_suffix",
                    "joinpath",
                } and _is_path_expr(fn.value):
                    return True
        return False

    def _is_zipfile_expr(expr: ast.AST) -> bool:
        if isinstance(expr, ast.Call):
            fn = expr.func
            if isinstance(fn, ast.Name):
                targets = symbol_bindings.get(fn.id, {fn.id})
                return fn.id == "ZipFile" or any(t.endswith(".ZipFile") for t in targets)
            if isinstance(fn, ast.Attribute):
                return fn.attr == "ZipFile"
        return False

    def _is_mem_io_expr(expr: ast.AST) -> bool:
        if isinstance(expr, ast.Call):
            fn = expr.func
            if isinstance(fn, ast.Name):
                if fn.id in assigned_names:
                    return False
                targets = symbol_bindings.get(fn.id, {fn.id})
                return bool(targets) and all(
                    t
                    in {
                        "StringIO",
                        "BytesIO",
                        "io.StringIO",
                        "io.BytesIO",
                        "_io.StringIO",
                        "_io.BytesIO",
                    }
                    for t in targets
                )
            if isinstance(fn, ast.Attribute):
                return fn.attr in {"StringIO", "BytesIO"}
        return False

    def _record_target_binding(
        target: ast.AST,
        value: ast.AST,
        *,
        is_single_target: bool,
    ) -> None:
        if not isinstance(target, ast.Name):
            return
        name = target.id
        if _is_path_expr(value):
            path_vars.add(name)
        if _is_zipfile_expr(value):
            zipfile_vars.add(name)
        if _is_mem_io_expr(value):
            mem_io_vars.add(name)
        if isinstance(value, ast.Name):
            if value.id == "open":
                symbol_bindings.setdefault(name, set()).add("builtins.open")
            if value.id in symbol_bindings:
                symbol_bindings.setdefault(name, set()).update(symbol_bindings[value.id])
            if value.id in module_bindings:
                module_bindings.setdefault(name, set()).update(module_bindings[value.id])
        elif isinstance(value, ast.Attribute) and isinstance(value.value, ast.Name):
            parent_mods = module_bindings.get(value.value.id, set()) | symbol_bindings.get(
                value.value.id, set()
            )
            if not parent_mods:
                parent_mods = {value.value.id}
            for mod in parent_mods:
                symbol_bindings.setdefault(name, set()).add(f"{mod}.{value.attr}")
        if isinstance(value, ast.List):
            mutable_list_vars.add(name)
        # Only track immutable ``ast.Tuple`` literals from single-target unique
        # bindings (never mutable ``ast.List`` variables or builtin/dunder names).
        if (
            is_single_target
            and isinstance(value, ast.Tuple)
            and name not in poisoned_seq_vars
            and not name.startswith("_")
            and name not in _PY_BUILTIN_IDENTIFIERS
        ):
            seq_vars[name] = value
        if (
            name not in poisoned_string_vars
            and not name.startswith("_")
            and name not in _PY_BUILTIN_IDENTIFIERS
        ):
            resolved_str = _resolve_constant_string(value, string_vars)
            if resolved_str is not None:
                string_vars[name] = resolved_str
            else:
                poisoned_string_vars.add(name)
                string_vars.pop(name, None)

    # Pass 1: validate imports and collect monotonic alias / variable bindings.
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if any(part in _PY_DENIED_MODULES for part in parts):
                    return f"disallowed Python import {alias.name!r}"
                if parts[0] == "subprocess" and len(parts) > 1:
                    return f"disallowed Python import {alias.name!r}"
                imported_root_modules.add(parts[0])
                if alias.asname is not None:
                    module_bindings.setdefault(alias.asname, set()).add(alias.name)
                else:
                    # Python binds the top-level package name on ``import os.path`` (binds ``os``).
                    module_bindings.setdefault(parts[0], set()).add(parts[0])
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            parts = mod.split(".") if mod else []
            root_mod = parts[0] if parts else ""
            if any(part in _PY_DENIED_MODULES for part in parts):
                return f"disallowed Python import from {mod!r}"
            if mod == "logging.handlers":
                return "disallowed Python import from 'logging.handlers'"
            if root_mod == "subprocess" and mod != "subprocess":
                return f"disallowed Python import from {mod!r}"
            for alias in node.names:
                if alias.name == "*":
                    if root_mod in _PY_DENIED_STAR_IMPORT_MODULES:
                        return f"disallowed wildcard import from {mod!r}"
                    continue
                bound = alias.asname or alias.name
                full = f"{mod}.{alias.name}" if mod else alias.name
                symbol_bindings.setdefault(bound, set()).add(full)
                # Reject re-exported privileged modules (e.g. ``from pathlib import os``).
                if alias.name in _PY_REEXPORT_DENIED_ATTRS and root_mod != alias.name:
                    return f"disallowed Python import {full!r}"
                if root_mod == "subprocess" and alias.name not in _PY_SUBPROCESS_ALLOWED_IMPORTS:
                    return f"disallowed Python import {full!r}"
                if root_mod in {"os", "posix", "nt"} and (
                    alias.name in _PY_OS_MUTATORS or alias.name.startswith(_PY_OS_MUTATOR_PREFIXES)
                ):
                    return f"disallowed Python import {full!r}"
                if root_mod == "shutil" and alias.name in _PY_SHUTIL_MUTATORS:
                    return f"disallowed Python import {full!r}"
                if root_mod == "tempfile" and alias.name in _PY_TEMPFILE_MUTATORS:
                    return f"disallowed Python import {full!r}"
                if root_mod == "sys" and alias.name in _PY_SYS_DENIED_ATTRS:
                    return f"disallowed Python import {full!r}"
                if root_mod == "operator" and alias.name in {"attrgetter", "methodcaller"}:
                    return f"disallowed Python import {full!r}"
                if root_mod == "logging" and alias.name in _PY_LOGGING_MUTATORS:
                    return f"disallowed Python import {full!r}"
                if root_mod in {"urllib", "urllib.request"} and alias.name == "urlretrieve":
                    return f"disallowed Python import {full!r}"

    # Collect assignments, context-manager bindings, and Path iterators.
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            single = len(node.targets) == 1
            for target in node.targets:
                _record_target_binding(target, node.value, is_single_target=single)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            _record_target_binding(node.target, node.value, is_single_target=True)
        elif isinstance(node, ast.With):
            for item in node.items:
                if item.optional_vars is not None:
                    _record_target_binding(
                        item.optional_vars, item.context_expr, is_single_target=False
                    )
        elif isinstance(node, ast.For):
            if (
                isinstance(node.target, ast.Name)
                and isinstance(node.iter, ast.Call)
                and isinstance(node.iter.func, ast.Attribute)
                and node.iter.func.attr in {"glob", "rglob", "iterdir"}
                and _is_path_expr(node.iter.func.value)
            ):
                path_vars.add(node.target.id)

    # Reject any imported identifier whose bindings conflict across imports/scopes
    # whenever any binding is security-sensitive (blocks decoy nested imports like
    # ``def decoy(): from math import sqrt as run`` / ``import math as sp``).
    for bound_name in import_bound_names:
        all_targets = module_bindings.get(bound_name, set()) | symbol_bindings.get(
            bound_name, set()
        )
        if len(all_targets) > 1 and any(_is_sensitive_binding(t) for t in all_targets):
            return f"disallowed conflicting/shadowed import binding for {bound_name!r}"

    def _resolve_root_modules(expr: ast.AST) -> set[str]:
        if isinstance(expr, ast.Name):
            resolved = module_bindings.get(expr.id, set()) | symbol_bindings.get(expr.id, set())
            if resolved:
                return set(resolved)
            return {expr.id}
        if isinstance(expr, ast.Attribute):
            parents = _resolve_root_modules(expr.value)
            return {f"{p}.{expr.attr}" for p in parents}
        return set()

    def _check_open_call(
        call: ast.Call,
        *,
        mode_pos_idx: int,
        is_tarfile: bool = False,
        label: str = "open",
    ) -> str | None:
        if any(isinstance(arg, ast.Starred) for arg in call.args) or any(
            kw.arg is None for kw in call.keywords
        ):
            return f"dynamic starred arguments to {label}()"
        mode_node: ast.AST | None = None
        for kw in call.keywords:
            if kw.arg == "mode":
                mode_node = kw.value
                break
        if mode_node is None and len(call.args) > mode_pos_idx:
            mode_node = call.args[mode_pos_idx]
        if mode_node is None:
            return None  # default is read-only ('r')
        if not isinstance(mode_node, ast.Constant) or not isinstance(mode_node.value, str):
            return f"non-literal mode argument to {label}()"
        if not _is_safe_readonly_open_mode(mode_node.value, is_tarfile=is_tarfile):
            return f"write/mutating mode {mode_node.value!r} in {label}()"
        return None

    def _check_sql_call(call: ast.Call, method_name: str) -> str | None:
        if any(isinstance(arg, ast.Starred) for arg in call.args) or any(
            kw.arg is None for kw in call.keywords
        ):
            return f"dynamic starred SQL arguments in .{method_name}()"
        sql_node: ast.AST | None = call.args[0] if call.args else None
        if sql_node is None:
            for kw in call.keywords:
                if kw.arg in {"sql", "query", "sql_script"}:
                    sql_node = kw.value
                    break
        if sql_node is None:
            return f"missing SQL argument in .{method_name}()"

        resolved = _resolve_constant_string(sql_node, string_vars)
        if resolved is not None:
            sql_err = _check_sql_text_readonly(resolved)
            if sql_err is not None:
                return f"{sql_err} in .{method_name}()"
            if not _SQL_READONLY_START_RE.match(resolved):
                return f"non-read-only SQL statement in .{method_name}()"
            return None

        if isinstance(sql_node, ast.JoinedStr) and sql_node.values:
            # Never permit dynamic f-strings in multi-statement ``.executescript()``.
            if method_name == "executescript":
                return "dynamic f-string SQL query in .executescript()"
            # Allow read-only single-statement f-strings like ``f"SELECT count(*) FROM {tbl}"``
            # ONLY when the leading literal starts with SELECT/WITH/EXPLAIN/VALUES or an
            # allowlisted read-only ``PRAGMA table_info(...)`` form.
            first_part = sql_node.values[0]
            if not (isinstance(first_part, ast.Constant) and isinstance(first_part.value, str)):
                return f"dynamic SQL verb in .{method_name}()"
            if not _SQL_READONLY_START_RE.match(first_part.value):
                return f"non-read-only SQL f-string in .{method_name}()"
            if _SQL_PRAGMA_START_RE.match(first_part.value):
                last_part = sql_node.values[-1]
                if not (
                    len(sql_node.values) == 3
                    and _SQL_SAFE_PRAGMA_FSTRING_PREFIX_RE.match(first_part.value)
                    and isinstance(sql_node.values[1], ast.FormattedValue)
                    and isinstance(last_part, ast.Constant)
                    and isinstance(last_part.value, str)
                    and _SQL_SAFE_PRAGMA_FSTRING_SUFFIX_RE.match(last_part.value)
                ):
                    return f"dynamic PRAGMA SQL f-string in .{method_name}()"
            literal_combined = "".join(
                part.value
                for part in sql_node.values
                if isinstance(part, ast.Constant) and isinstance(part.value, str)
            )
            if ";" in literal_combined:
                return f"multi-statement SQL f-string in .{method_name}()"
            sql_err = _check_sql_text_readonly(literal_combined)
            if sql_err is not None:
                return f"{sql_err} in .{method_name}()"
            for part in sql_node.values:
                if isinstance(part, ast.FormattedValue):
                    val_str = _resolve_constant_string(part.value, string_vars)
                    if val_str is not None:
                        val_err = _check_sql_text_readonly(val_str)
                        if val_err is not None or ";" in val_str or "=" in val_str:
                            return f"mutating SQL interpolation in .{method_name}()"
            return None

        return f"non-literal SQL query in .{method_name}()"

    def _check_getattr_call(call: ast.Call) -> str | None:
        # Only allow genuine unshadowed builtin ``getattr(obj, const_public_attr[, default])``.
        if "getattr" in shadowed_builtins:
            return "disallowed shadowed builtin 'getattr'"
        if call.keywords:
            return "keyword arguments are not allowed in getattr()"
        if any(isinstance(arg, ast.Starred) for arg in call.args):
            return "starred arguments are not allowed in getattr()"
        if len(call.args) not in (2, 3):
            return "getattr() requires 2 or 3 positional arguments"
        attr_name = _resolve_constant_string(call.args[1], string_vars)
        if attr_name is None:
            return "non-literal attribute name in getattr()"
        if not attr_name or not attr_name.isidentifier() or attr_name.startswith("_"):
            return f"disallowed private/dunder attribute {attr_name!r} in getattr()"
        if attr_name in _PY_GETATTR_DENIED_ATTRS or attr_name.startswith(_PY_OS_MUTATOR_PREFIXES):
            return f"disallowed attribute {attr_name!r} in getattr()"
        for obj_mod in _resolve_root_modules(call.args[0]):
            if any(part in _PY_GETATTR_RESTRICTED_MODULES for part in obj_mod.split(".")):
                return f"disallowed getattr() target {obj_mod!r}"
        return None

    def _is_safe_subprocess_stream(expr: ast.AST) -> bool:
        if isinstance(expr, ast.Constant) and expr.value is None:
            return True
        if isinstance(expr, ast.Name):
            if expr.id in assigned_names:
                return False
            syms = symbol_bindings.get(expr.id, set())
            return bool(syms) and syms <= {
                "subprocess.PIPE",
                "subprocess.DEVNULL",
                "subprocess.STDOUT",
            }
        if isinstance(expr, ast.Attribute):
            if isinstance(expr.value, ast.Name) and expr.value.id in assigned_names:
                return False
            mods = _resolve_root_modules(expr.value)
            return mods == {"subprocess"} and expr.attr in _PY_SUBPROCESS_ALLOWED_CONSTS
        return False

    def _check_subprocess_call(call: ast.Call, label: str) -> str | None:
        if any(isinstance(arg, ast.Starred) for arg in call.args) or any(
            kw.arg is None for kw in call.keywords
        ):
            return f"dynamic starred arguments to {label}()"
        # Forbid extra positional args because CPython forwards ``*popenargs``
        # directly to ``Popen.__init__(args, bufsize, executable, stdin, stdout, ...)``.
        if len(call.args) > 1:
            return f"extra positional Popen arguments to {label}()"

        args_node: ast.AST | None = call.args[0] if call.args else None
        for kw in call.keywords:
            key = kw.arg
            if key == "executable":
                return f"disallowed 'executable' kwarg in {label}()"
            if key == "shell":
                if not (isinstance(kw.value, ast.Constant) and kw.value.value is False):
                    return f"disallowed shell=True or non-literal shell in {label}()"
            elif key in {"stdout", "stderr", "stdin"}:
                if not _is_safe_subprocess_stream(kw.value):
                    return (
                        f"disallowed {key}= target in {label}() "
                        "(only None, subprocess.PIPE, DEVNULL, STDOUT allowed)"
                    )
            elif key == "args":
                if args_node is not None:
                    return f"duplicate args in {label}()"
                args_node = kw.value
            elif key not in _PY_SUBPROCESS_ALLOWED_KWARGS:
                return f"disallowed keyword argument {key!r} in {label}()"

        if args_node is None:
            return f"missing command arguments in {label}()"

        seq_node: ast.List | ast.Tuple | None = None
        if isinstance(args_node, (ast.List, ast.Tuple)):
            seq_node = args_node
        elif isinstance(args_node, ast.Name):
            if args_node.id in seq_vars:
                # ``seq_vars`` contains ONLY immutable ``ast.Tuple`` literals
                # from single-target unique bindings never rebound anywhere.
                seq_node = seq_vars[args_node.id]
            elif args_node.id in mutable_list_vars:
                return (
                    f"disallowed mutable/potentially mutated command list variable "
                    f"{args_node.id!r} in {label}() (pass a literal list or immutable tuple)"
                )
        if seq_node is None:
            return f"non-literal command sequence in {label}() (pass a literal list/tuple)"
        if not seq_node.elts:
            return f"empty command list in {label}()"
        if any(isinstance(elt, ast.Starred) for elt in seq_node.elts):
            return f"starred element in command list in {label}()"

        raw_bin = _resolve_constant_string(seq_node.elts[0], string_vars)
        if not raw_bin:
            return f"non-literal executable in {label}()"
        if "\\" in raw_bin or ".." in raw_bin.split("/"):
            return f"disallowed subprocess binary path {raw_bin!r} in {label}()"
        if "/" in raw_bin:
            bin_dir = os.path.dirname(raw_bin) + "/"
            if bin_dir not in _PY_SAFE_BIN_PREFIXES:
                return f"disallowed subprocess binary path {raw_bin!r} in {label}()"
            bin_name = os.path.basename(raw_bin)
        else:
            bin_name = raw_bin
        if bin_name not in _PY_SAFE_SUBPROCESS_BINS:
            return f"disallowed subprocess binary {raw_bin!r} in {label}()"

        resolved_args = [_resolve_constant_string(elt, string_vars) for elt in seq_node.elts[1:]]
        return _check_safe_subprocess_bin_args(
            bin_name,
            resolved_args,
            label,
            arg_nodes=seq_node.elts[1:],
        )

    # Pass 2: walk every node fail-closed.
    for node in ast.walk(tree):
        # Block subscript mutations on os.environ[...] (reads are still allowed).
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.Delete)):
            targets = node.targets if isinstance(node, (ast.Assign, ast.Delete)) else [node.target]
            for tgt in targets:
                if isinstance(tgt, ast.Subscript):
                    for mod_path in _resolve_root_modules(tgt.value):
                        if mod_path in {"os.environ", "posix.environ", "nt.environ"} or (
                            mod_path.endswith((".os.environ", ".posix.environ", ".nt.environ"))
                        ):
                            return "mutating os.environ"

        # Block disallowed reflection / dynamic execution names and indirect opener/module refs.
        if isinstance(node, ast.Name):
            if node.id in _PY_DENIED_BUILTINS:
                # Permit ``getattr`` ONLY as the direct unshadowed ``ast.Call.func``;
                # indirect refs (``f = getattr``, ``[getattr]``, args) remain denied.
                is_direct_getattr = (
                    node.id == "getattr"
                    and id(node) in direct_call_func_ids
                    and "getattr" not in shadowed_builtins
                )
                if not is_direct_getattr:
                    return f"disallowed Python builtin {node.id!r}"
            if node.id in _PY_DENIED_DUNDER_ATTRS:
                return f"disallowed Python reflection identifier {node.id!r}"
            resolved_syms = symbol_bindings.get(node.id, set())
            if (
                any(sym in {"subprocess.run", "subprocess.check_output"} for sym in resolved_syms)
                and id(node) not in direct_call_func_ids
            ):
                return (
                    f"indirect reference to subprocess call {node.id!r} "
                    "(call directly with a read-only allowlisted command)"
                )
            is_tarfile_cls_attr = (
                resolved_syms == {"tarfile.TarFile"} and id(node) in direct_attr_value_ids
            )
            if (
                (node.id == "open" or any(sym in _PY_OPENER_SYMBOLS for sym in resolved_syms))
                and id(node) not in direct_call_func_ids
                and not is_tarfile_cls_attr
            ):
                return (
                    f"indirect reference to file opener {node.id!r} "
                    "(call directly with a read-only mode)"
                )
            resolved_mods = module_bindings.get(node.id, set())
            if (
                any(
                    mod.split(".")[-1] in _PY_RESTRICTED_DIRECT_ATTR_MODULES
                    for mod in resolved_mods
                )
                and id(node) not in direct_attr_value_ids
            ):
                return f"indirect reference to restricted module {node.id!r}"

        # Block disallowed attributes even when bound without immediate call.
        if isinstance(node, ast.Attribute):
            attr = node.attr
            mod_paths = _resolve_root_modules(node.value)
            mod_tails = {mp.split(".")[-1] for mp in mod_paths}
            val_is_shadowed = isinstance(node.value, ast.Name) and node.value.id in assigned_names
            if attr in _PY_DENIED_DUNDER_ATTRS:
                return f"disallowed Python reflection attribute '.{attr}'"
            if attr in (_PY_DENIED_BUILTINS - {"compile"}):
                return f"disallowed Python execution/reflection attribute '.{attr}'"
            if attr == "compile" and not (
                bool(mod_tails) and mod_tails <= {"re", "regex"} and not val_is_shadowed
            ):
                return "disallowed Python attribute '.compile'"
            if attr == "system" and not (mod_tails == {"platform"} and not val_is_shadowed):
                return f"mutating Python attribute '.{attr}'"
            if attr in _PY_REEXPORT_DENIED_ATTRS:
                for mp in mod_paths:
                    if mp.split(".", 1)[0] in imported_root_modules:
                        return f"disallowed module re-export '{mp}.{attr}'"
            if "subprocess" in mod_tails:
                if attr not in _PY_SUBPROCESS_ALLOWED_IMPORTS:
                    return f"disallowed Python attribute 'subprocess.{attr}'"
                if attr in _PY_SUBPROCESS_ALLOWED_CALLS and id(node) not in direct_call_func_ids:
                    return (
                        f"indirect reference to subprocess call 'subprocess.{attr}' "
                        "(call directly with a read-only allowlisted command)"
                    )
            if attr in _PY_MUTATING_METHODS:
                return f"mutating Python method '.{attr}()'"
            if attr in {"extract", "extractall", "rename"} and id(node) not in direct_call_func_ids:
                return f"mutating Python method '.{attr}()'"
            if "sys" in mod_tails and attr in _PY_SYS_DENIED_ATTRS:
                return f"disallowed Python attribute 'sys.{attr}'"
            for mp in mod_paths:
                tail = mp.split(".")[-1]
                if tail in {"os", "posix", "nt"} and (
                    attr in _PY_OS_MUTATORS or attr.startswith(_PY_OS_MUTATOR_PREFIXES)
                ):
                    return f"mutating Python call '{mp}.{attr}()'"
            if "shutil" in mod_tails and attr in _PY_SHUTIL_MUTATORS:
                return f"mutating Python call 'shutil.{attr}()'"
            if "tempfile" in mod_tails and attr in _PY_TEMPFILE_MUTATORS:
                return f"mutating Python call 'tempfile.{attr}()'"
            if attr in {"update", "pop", "popitem", "clear", "setdefault"} and any(
                mp in {"os.environ", "posix.environ", "nt.environ"}
                or mp.endswith((".os.environ", ".posix.environ", ".nt.environ"))
                for mp in mod_paths
            ):
                return f"mutating Python call 'os.environ.{attr}()'"
            if id(node) not in direct_call_func_ids and (
                any(f"{mp}.{attr}" in _PY_OPENER_SYMBOLS for mp in mod_paths)
                or attr in _PY_OPENER_ATTR_CLASSES
                or (attr == "open" and (_is_path_expr(node.value) or _is_zipfile_expr(node.value)))
            ):
                return (
                    f"indirect reference to file opener '.{attr}' "
                    "(call directly with a read-only mode)"
                )

        if not isinstance(node, ast.Call):
            continue

        fn = node.func
        if isinstance(fn, ast.Name):
            raw_name = fn.id
            resolved_syms = symbol_bindings.get(raw_name, {raw_name})
            if raw_name == "getattr" and resolved_syms == {"getattr"}:
                err = _check_getattr_call(node)
                if err is not None:
                    return err
                continue
            if raw_name in _PY_DENIED_BUILTINS or any(
                sym in _PY_DENIED_BUILTINS for sym in resolved_syms
            ):
                return f"disallowed Python call '{raw_name}()'"
            if any(sym in {"subprocess.run", "subprocess.check_output"} for sym in resolved_syms):
                if raw_name in assigned_names:
                    return f"disallowed shadowed subprocess call '{raw_name}()'"
                err = _check_subprocess_call(node, raw_name)
                if err is not None:
                    return err
                continue
            if raw_name == "open":
                err = _check_open_call(node, mode_pos_idx=1, label=raw_name)
                if err is not None:
                    return err
            for resolved_sym in sorted(resolved_syms):
                if resolved_sym in {
                    "builtins.open",
                    "io.open",
                    "_io.open",
                    "io.FileIO",
                    "_io.FileIO",
                    "codecs.open",
                    "gzip.open",
                    "gzip.GzipFile",
                    "bz2.open",
                    "bz2.BZ2File",
                    "lzma.open",
                    "lzma.LZMAFile",
                    "zipfile.ZipFile",
                }:
                    err = _check_open_call(node, mode_pos_idx=1, label=raw_name)
                    if err is not None:
                        return err
                elif resolved_sym in {"tarfile.open", "tarfile.TarFile"}:
                    err = _check_open_call(node, mode_pos_idx=1, is_tarfile=True, label=raw_name)
                    if err is not None:
                        return err
                elif resolved_sym in {"shelve.open", "dbm.open"}:
                    return f"mutating Python call '{resolved_sym}()'"
                elif resolved_sym == "logging.basicConfig":
                    if node.args or any(
                        kw.arg in {"filename", "handlers"} or kw.arg is None for kw in node.keywords
                    ):
                        return "mutating Python call 'logging.basicConfig(filename=...)'"
                elif resolved_sym == "sqlite3.connect":
                    if (
                        node.args
                        and isinstance(node.args[0], ast.Constant)
                        and isinstance(node.args[0].value, str)
                    ):
                        if re.search(r"[?&]mode=rw", node.args[0].value, re.IGNORECASE):
                            return "read-write sqlite3 URI mode"
                elif resolved_sym.startswith(("os.", "posix.", "nt.")):
                    attr = resolved_sym.split(".", 1)[1]
                    if attr in _PY_OS_MUTATORS or attr.startswith(_PY_OS_MUTATOR_PREFIXES):
                        return f"mutating Python call '{resolved_sym}()'"
                elif resolved_sym.startswith("shutil."):
                    attr = resolved_sym.split(".", 1)[1]
                    if attr in _PY_SHUTIL_MUTATORS:
                        return f"mutating Python call '{resolved_sym}()'"
                elif resolved_sym.startswith("tempfile."):
                    attr = resolved_sym.split(".", 1)[1]
                    if attr in _PY_TEMPFILE_MUTATORS:
                        return f"mutating Python call '{resolved_sym}()'"
                elif resolved_sym in {"urllib.request.urlretrieve"}:
                    return f"mutating Python call '{resolved_sym}()'"
                elif resolved_sym == "urllib.request.urlopen":
                    has_data = len(node.args) >= 2 or any(kw.arg == "data" for kw in node.keywords)
                    if has_data:
                        return "HTTP POST via urllib.request.urlopen(data=...)"
                elif resolved_sym == "urllib.request.Request":
                    has_data = len(node.args) >= 2 or any(kw.arg == "data" for kw in node.keywords)
                    if has_data:
                        return "HTTP write via urllib.request.Request(data=...)"
                    for kw in node.keywords:
                        if kw.arg == "method":
                            if not (
                                isinstance(kw.value, ast.Constant)
                                and isinstance(kw.value.value, str)
                                and kw.value.value.upper() in {"GET", "HEAD", "OPTIONS"}
                            ):
                                return "non-GET HTTP method in urllib.request.Request()"

        elif isinstance(fn, ast.Attribute):
            attr = fn.attr
            recv = fn.value
            mod_paths = _resolve_root_modules(recv)
            mod_tails = {mp.split(".")[-1] for mp in mod_paths}

            if "subprocess" in mod_tails and attr in _PY_SUBPROCESS_ALLOWED_CALLS:
                if isinstance(recv, ast.Name) and recv.id in assigned_names:
                    return f"disallowed shadowed subprocess module {recv.id!r}"
                err = _check_subprocess_call(node, f"subprocess.{attr}")
                if err is not None:
                    return err
                continue

            # ``.replace()``: allow ``str.replace(old, new)`` / ``dt.replace(hour=0)`` /
            # ``df.replace({...})`` while blocking ``os.replace`` and ``Path.replace``.
            if attr == "replace":
                if mod_tails & {"os", "posix", "nt"}:
                    return f"mutating Python call '{next(iter(mod_paths))}.replace()'"
                if _is_path_expr(recv):
                    return "mutating Python call 'Path.replace()'"
                has_target_kw = any(kw.arg == "target" for kw in node.keywords)
                if has_target_kw or (
                    len(node.args) == 1
                    and not node.keywords
                    and not isinstance(node.args[0], ast.Dict)
                ):
                    return "mutating Python call '.replace(target)'"

            # ``.rename()``: allow pandas ``df.rename(columns=...)`` / ``df.rename(index=...)`` /
            # ``df.rename({...})`` while blocking ``os.rename`` and ``Path.rename``.
            elif attr == "rename":
                if (mod_tails & {"os", "posix", "nt"}) or _is_path_expr(recv):
                    return "mutating Python call '.rename()'"
                has_unsafe_kw = any(kw.arg == "target" or kw.arg is None for kw in node.keywords)
                has_starred = any(isinstance(a, ast.Starred) for a in node.args)
                is_pandas_kw = len(node.args) == 0 and any(
                    kw.arg in {"columns", "index", "mapper"} for kw in node.keywords
                )
                is_pandas_dict = len(node.args) == 1 and isinstance(node.args[0], ast.Dict)
                if has_unsafe_kw or has_starred or not (is_pandas_kw or is_pandas_dict):
                    return "mutating Python call '.rename()'"

            # ``.extract()`` / ``.extractall()``: allow pandas ``df['c'].str.extract(...)``
            # while blocking ZipFile/TarFile archive extraction to disk.
            elif attr in {"extract", "extractall"}:
                is_pandas_str_accessor = (
                    isinstance(recv, ast.Attribute)
                    and recv.attr == "str"
                    and not _is_zipfile_expr(recv)
                )
                has_archive_kw = any(
                    kw.arg in {"path", "members", "pwd", "filter", "numeric_owner"}
                    or kw.arg is None
                    for kw in node.keywords
                )
                has_starred = any(isinstance(a, ast.Starred) for a in node.args)
                if not is_pandas_str_accessor or has_archive_kw or has_starred:
                    return f"mutating Python method '.{attr}()'"

            # ``.write()`` / ``.writelines()``: allow sys.stdout/sys.stderr and in-memory
            # StringIO/BytesIO buffers; deny file/archive/XML/PDF handle writes.
            elif attr in _PY_WRITE_STREAM_METHODS:
                is_std_stream = bool(mod_paths) and mod_paths <= {"sys.stdout", "sys.stderr"}
                is_mem_buf = isinstance(recv, ast.Name) and recv.id in mem_io_vars
                if not (is_std_stream or is_mem_buf):
                    return f"mutating Python call '.{attr}()'"

            # File/archive ``.open()`` methods.
            elif attr == "open":
                if mod_paths & {"tarfile", "tarfile.TarFile"}:
                    err = _check_open_call(
                        node, mode_pos_idx=1, is_tarfile=True, label="tarfile.open"
                    )
                    if err is not None:
                        return err
                elif mod_paths & {"shelve", "dbm"}:
                    return f"mutating Python call '{next(iter(mod_paths))}.open()'"
                elif any(
                    mp in _PY_PATH_FIRST_OPEN_MODULES
                    or mp.split(".", 1)[0] in _PY_PATH_FIRST_OPEN_MODULES
                    for mp in mod_paths
                ):
                    err = _check_open_call(
                        node, mode_pos_idx=1, label=f"{next(iter(mod_paths))}.open"
                    )
                    if err is not None:
                        return err
                elif _is_zipfile_expr(recv) or (
                    isinstance(recv, ast.Name) and recv.id in zipfile_vars
                ):
                    err = _check_open_call(node, mode_pos_idx=1, label="ZipFile.open")
                    if err is not None:
                        return err
                elif _is_path_expr(recv):
                    err = _check_open_call(node, mode_pos_idx=0, label="Path.open")
                    if err is not None:
                        return err
                else:
                    # Unknown receiver ``obj.open(...)``: fail-closed on write/non-literal mode.
                    err = _check_open_call(node, mode_pos_idx=0, label="open")
                    if err is not None:
                        return err

            elif attr in {"ZipFile", "FileIO", "GzipFile", "BZ2File", "LZMAFile"}:
                err = _check_open_call(node, mode_pos_idx=1, label=attr)
                if err is not None:
                    return err
            elif attr == "TarFile":
                err = _check_open_call(node, mode_pos_idx=1, is_tarfile=True, label="TarFile")
                if err is not None:
                    return err
            elif attr == "basicConfig" and "logging" in mod_tails:
                if node.args or any(
                    kw.arg in {"filename", "handlers"} or kw.arg is None for kw in node.keywords
                ):
                    return "mutating Python call 'logging.basicConfig(filename=...)'"

            # SQLite / DB execution methods.
            elif attr in {"execute", "executescript", "executemany"}:
                err = _check_sql_call(node, attr)
                if err is not None:
                    return err
            elif attr == "connect" and "sqlite3" in mod_tails:
                if (
                    node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    if re.search(r"[?&]mode=rw", node.args[0].value, re.IGNORECASE):
                        return "read-write sqlite3 URI mode"

            # Network write / HTTP mutator calls.
            elif attr in _PY_HTTP_MUTATING_METHODS:
                return f"mutating HTTP call '.{attr}()'"
            elif attr == "request" and (
                bool(mod_paths & {"requests", "httpx", "http.client"})
                or (
                    node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                )
            ):
                if not node.args:
                    return "dynamic HTTP .request()"
                m_node = node.args[0]
                if not (
                    isinstance(m_node, ast.Constant)
                    and isinstance(m_node.value, str)
                    and m_node.value.upper() in {"GET", "HEAD", "OPTIONS"}
                ):
                    return "non-GET HTTP .request()"
            elif attr in _PY_SOCKET_MUTATING_METHODS:
                return f"mutating socket call '.{attr}()'"
            elif attr == "urlretrieve":
                return "mutating download 'urlretrieve()'"
            elif attr == "urlopen":
                has_data = len(node.args) >= 2 or any(kw.arg == "data" for kw in node.keywords)
                if has_data:
                    return "HTTP POST via urlopen(data=...)"
            elif attr == "Request" and bool(mod_paths & {"urllib.request", "request"}):
                has_data = len(node.args) >= 2 or any(kw.arg == "data" for kw in node.keywords)
                if has_data:
                    return "HTTP write via urllib.request.Request(data=...)"
                for kw in node.keywords:
                    if kw.arg == "method":
                        if not (
                            isinstance(kw.value, ast.Constant)
                            and isinstance(kw.value.value, str)
                            and kw.value.value.upper() in {"GET", "HEAD", "OPTIONS"}
                        ):
                            return "non-GET HTTP method in urllib.request.Request()"

    return None


def _check_pip_args(args: Sequence[str]) -> str | None:
    for arg in args:
        if arg.startswith("-"):
            continue
        low = arg.lower()
        if low in _MUTATING_PIP_SUBCMDS:
            return f"mutating pip subcommand {low!r}"
        if low == "cache" and any(a.lower() in {"purge", "remove"} for a in args):
            return "mutating 'pip cache' subcommand"
        break
    return None


def _check_git_config_kv(kv: str) -> str | None:
    """Allow only explicitly safe display-only ``git -c key=val`` overrides."""
    key_raw, sep, val = kv.partition("=")
    key = key_raw.strip().lower()
    if sep and val.lstrip().startswith("!"):
        return f"disallowed shell-executing 'git -c {key_raw}'"
    if key not in _GIT_SAFE_CONFIG_KEYS:
        return f"disallowed 'git -c' config override ({key_raw!r})"
    return None


def _check_git_args(args: Sequence[str]) -> str | None:
    idx = 0
    n = len(args)
    while idx < n:
        tok = args[idx]
        if tok == "--":
            idx += 1
            break
        if tok == "-c":
            if idx + 1 >= n:
                return "missing argument to 'git -c'"
            cfg_err = _check_git_config_kv(args[idx + 1])
            if cfg_err is not None:
                return cfg_err
            idx += 2
            continue
        if tok.startswith("-c") and len(tok) > 2:
            cfg_err = _check_git_config_kv(tok[2:])
            if cfg_err is not None:
                return cfg_err
            idx += 1
            continue
        if tok == "--config-env" or tok.startswith("--config-env="):
            return "disallowed 'git --config-env' override"
        if tok in _GIT_VALUE_GLOBAL_FLAGS:
            idx += 2
            continue
        if tok.startswith("-"):
            idx += 1
            continue
        break
    if idx >= n:
        return None
    sub = args[idx].lower()
    rest = list(args[idx + 1 :])
    if sub in _MUTATING_GIT_SUBCMDS:
        return f"mutating 'git {sub}'"
    if sub in {"diff", "log", "show"}:
        if any(a == "--output" or a.startswith("--output=") or a == "--ext-diff" for a in rest):
            return f"mutating 'git {sub}' file output or external diff"
    if sub == "format-patch" and "--stdout" not in rest:
        return "mutating 'git format-patch' file output"
    if sub == "stash":
        sub_action = next((a.lower() for a in rest if not a.startswith("-")), "")
        if sub_action not in {"list", "show"}:
            return "mutating 'git stash'"
    elif sub == "branch":
        mut_flags = {"-d", "-D", "-m", "-M", "-c", "-C", "--delete", "--move", "--copy"}
        if any(
            a in mut_flags or a.startswith("--set-upstream") or a == "--unset-upstream"
            for a in rest
        ):
            return "mutating 'git branch'"
        read_flags = {
            "-a",
            "--all",
            "-r",
            "--remotes",
            "-v",
            "-vv",
            "--list",
            "-l",
            "--show-current",
            "--contains",
            "--no-contains",
            "--merged",
            "--no-merged",
        }
        has_read = any(a in read_flags for a in rest)
        positionals = [a for a in rest if not a.startswith("-")]
        if positionals and not has_read:
            return "mutating 'git branch' creation"
    elif sub == "tag":
        if any(
            a in {"-d", "--delete", "-a", "--annotate", "-s", "--sign", "-f", "--force"}
            for a in rest
        ):
            return "mutating 'git tag'"
        read_flags = {"-l", "--list", "-v", "--verify"}
        positionals = [a for a in rest if not a.startswith("-")]
        if positionals and not any(a in read_flags for a in rest):
            return "mutating 'git tag' creation"
    elif sub == "config":
        read_flags = {"--get", "--get-all", "--get-regexp", "--list", "-l", "--show-origin"}
        if not any(a in read_flags for a in rest):
            return "mutating 'git config'"
    elif sub == "worktree":
        sub_action = next((a.lower() for a in rest if not a.startswith("-")), "")
        if sub_action and sub_action != "list":
            return f"mutating 'git worktree {sub_action}'"
    elif sub == "submodule":
        sub_action = next((a.lower() for a in rest if not a.startswith("-")), "")
        if sub_action and sub_action != "status":
            return f"mutating 'git submodule {sub_action}'"
    return None


def _check_segment_command(
    cmd_tokens: list[_ShellTok],
    *,
    seg_heredocs: list[_ExtractedHeredoc],
    seg_herestrings: list[_ShellTok],
    preceded_by_pipe: bool,
    depth: int,
) -> str | None:
    """Inspect a single shell command segment in command position (after peeling wrappers)."""
    idx = 0
    n = len(cmd_tokens)

    # Peel shell control keywords, env assignments, and transparent wrappers.
    while idx < n:
        tok = cmd_tokens[idx]
        if not tok.was_quoted and tok.value in _SHELL_KEYWORDS:
            idx += 1
            continue
        if not tok.was_quoted and _SHELL_ENV_ASSIGN_RE.match(tok.value):
            idx += 1
            continue
        cmd_bin = os.path.basename(tok.value).lower()

        if cmd_bin == "env":
            idx += 1
            while idx < n:
                env_tok = cmd_tokens[idx]
                arg = env_tok.value
                if arg == "--":
                    idx += 1
                    break
                if arg.startswith("--split-string="):
                    if env_tok.has_shell_var_expansion:
                        return "shell variable expansion in 'env --split-string'"
                    inner_err = _inspect_command_write_reason_impl(arg.split("=", 1)[1], depth + 1)
                    if inner_err is not None:
                        return inner_err
                    idx += 1
                    continue
                if arg in {"-S", "--split-string"}:
                    if idx + 1 >= n:
                        return f"missing argument to 'env {arg}'"
                    if cmd_tokens[idx + 1].has_shell_var_expansion:
                        return f"shell variable expansion in 'env {arg}'"
                    inner_err = _inspect_command_write_reason_impl(
                        cmd_tokens[idx + 1].value, depth + 1
                    )
                    if inner_err is not None:
                        return inner_err
                    idx += 2
                    continue
                if arg in {"-u", "--unset", "-C", "--chdir", "-P"}:
                    idx += 2
                    continue
                if arg.startswith("-") and not arg.startswith("--") and len(arg) > 2:
                    # Handle attached ``-S'cmd'`` and bundled flags like ``-iS 'cmd'``.
                    consumed_env_flag = False
                    for j in range(1, len(arg)):
                        ch = arg[j]
                        if ch == "S":
                            tail = arg[j + 1 :]
                            if tail:
                                if env_tok.has_shell_var_expansion:
                                    return "shell variable expansion in 'env -S'"
                                inner_err = _inspect_command_write_reason_impl(tail, depth + 1)
                                if inner_err is not None:
                                    return inner_err
                                idx += 1
                            elif idx + 1 < n:
                                if cmd_tokens[idx + 1].has_shell_var_expansion:
                                    return "shell variable expansion in 'env -S'"
                                inner_err = _inspect_command_write_reason_impl(
                                    cmd_tokens[idx + 1].value, depth + 1
                                )
                                if inner_err is not None:
                                    return inner_err
                                idx += 2
                            else:
                                return "missing argument to 'env -S'"
                            consumed_env_flag = True
                            break
                        if ch in {"u", "C", "P"}:
                            idx += 1 if j + 1 < len(arg) else 2
                            consumed_env_flag = True
                            break
                    if consumed_env_flag:
                        continue
                if arg.startswith("-") or _SHELL_ENV_ASSIGN_RE.match(arg):
                    idx += 1
                    continue
                break
            continue

        if cmd_bin == "timeout":
            idx += 1
            while idx < n:
                arg = cmd_tokens[idx].value
                if arg == "--":
                    idx += 1
                    break
                if arg in {"-k", "--kill-after", "-s", "--signal"}:
                    idx += 2
                    continue
                if arg.startswith("-"):
                    idx += 1
                    continue
                # Skip the duration positional argument.
                idx += 1
                break
            continue

        if cmd_bin == "nice":
            idx += 1
            while idx < n:
                arg = cmd_tokens[idx].value
                if arg in {"-n", "--adjustment"}:
                    idx += 2
                    continue
                if arg.startswith("-") or arg.startswith("+"):
                    idx += 1
                    continue
                break
            continue

        if cmd_bin == "ionice":
            idx += 1
            while idx < n:
                arg = cmd_tokens[idx].value
                if arg in {"-c", "-n", "-p", "-P", "-u"}:
                    idx += 2
                    continue
                if arg.startswith("-"):
                    idx += 1
                    continue
                break
            continue

        if cmd_bin == "sudo":
            idx += 1
            while idx < n:
                arg = cmd_tokens[idx].value
                if arg in {"-e", "--edit"}:
                    return "mutating command 'sudo -e'"
                if arg in {"-u", "--user", "-g", "--group", "-C", "-h", "-p", "-r", "-t", "-U"}:
                    idx += 2
                    continue
                if arg.startswith("-"):
                    idx += 1
                    continue
                break
            continue

        if cmd_bin == "xargs":
            idx += 1
            xargs_val_flags = {
                "-n",
                "-I",
                "-L",
                "-P",
                "-d",
                "-E",
                "-s",
                "-a",
                "--max-args",
                "--max-procs",
                "--replace",
                "--delimiter",
                "--arg-file",
            }
            while idx < n:
                arg = cmd_tokens[idx].value
                if arg == "--":
                    idx += 1
                    break
                if arg in xargs_val_flags:
                    idx += 2
                    continue
                if arg.startswith("-"):
                    idx += 1
                    continue
                break
            continue

        if cmd_bin == "stdbuf":
            idx += 1
            while idx < n:
                arg = cmd_tokens[idx].value
                if arg in {"-i", "-o", "-e"}:
                    idx += 2
                    continue
                if arg.startswith("-"):
                    idx += 1
                    continue
                break
            continue

        if cmd_bin in {"nohup", "setsid", "builtin", "exec"}:
            idx += 1
            continue

        if cmd_bin == "command":
            if idx + 1 < n and cmd_tokens[idx + 1].value in {"-v", "-V"}:
                return None
            idx += 1
            while idx < n and cmd_tokens[idx].value.startswith("-"):
                idx += 1
            continue

        break

    if idx >= n:
        return None

    if cmd_tokens[idx].has_shell_var_expansion:
        return "shell variable expansion in command position"

    cmd_word = cmd_tokens[idx].value
    cmd_bin = os.path.basename(cmd_word).lower()
    arg_toks = cmd_tokens[idx + 1 :]
    args = [tok.value for tok in arg_toks]

    if cmd_bin == "eval":
        return "shell 'eval' builtin"

    if cmd_bin in _MUTATING_SHELL_BINS:
        return f"mutating shell command {cmd_bin!r}"

    # Python interpreter -> fail-closed AST verification.
    if _PYTHON_BIN_RE.match(cmd_bin):
        p_idx = 0
        code_arg: str | None = None
        code_has_var_exp = False
        module_arg: str | None = None
        module_rest: list[str] = []
        script_path: str | None = None
        while p_idx < len(args):
            a = args[p_idx]
            if a == "-":
                script_path = "-"
                break
            if a == "--":
                if p_idx + 1 < len(args):
                    script_path = args[p_idx + 1]
                break
            if a == "--check-hash-based-pycs":
                p_idx += 2
                continue
            if a.startswith("--"):
                p_idx += 1
                continue
            if a.startswith("-") and len(a) >= 2:
                # Walk short flags left-to-right matching CPython option grammar:
                # -W / -X consume attached tail or next arg; -c / -m terminate options.
                consumed_term = False
                advanced = False
                for j in range(1, len(a)):
                    ch = a[j]
                    if ch in {"W", "X"}:
                        p_idx += 1 if j + 1 < len(a) else 2
                        advanced = True
                        break
                    if ch == "c":
                        tail = a[j + 1 :]
                        if tail:
                            code_arg = tail
                            code_has_var_exp = arg_toks[p_idx].has_shell_var_expansion
                        elif p_idx + 1 < len(args):
                            code_arg = args[p_idx + 1]
                            code_has_var_exp = arg_toks[p_idx + 1].has_shell_var_expansion
                        else:
                            return "missing argument to python -c"
                        consumed_term = True
                        break
                    if ch == "m":
                        tail = a[j + 1 :]
                        if tail:
                            module_arg = tail
                            module_rest = args[p_idx + 1 :]
                        elif p_idx + 1 < len(args):
                            module_arg = args[p_idx + 1]
                            module_rest = args[p_idx + 2 :]
                        else:
                            return "missing argument to python -m"
                        consumed_term = True
                        break
                if consumed_term:
                    break
                if not advanced:
                    p_idx += 1
                continue
            script_path = a
            break

        if code_arg is not None:
            if code_has_var_exp:
                return (
                    "shell variable expansion in python -c argument "
                    "(use single quotes or <<'PY' heredoc)"
                )
            return _inspect_python_code(code_arg)
        if module_arg is not None:
            mod_low = module_arg.lower()
            if mod_low in {"pip", "pip3"} or mod_low.startswith("pip."):
                return _check_pip_args(module_rest)
            if mod_low == "json.tool":
                jt_pos: list[str] = []
                jt_i = 0
                while jt_i < len(module_rest):
                    jt_a = module_rest[jt_i]
                    if jt_a == "--":
                        jt_pos.extend(module_rest[jt_i + 1 :])
                        break
                    if jt_a == "--indent":
                        jt_i += 2
                        continue
                    if jt_a.startswith("-"):
                        jt_i += 1
                        continue
                    jt_pos.append(jt_a)
                    jt_i += 1
                if len(jt_pos) > 1:
                    return "mutating python -m json.tool output file"
                return None
            if mod_low in {"zipfile", "tarfile"}:
                has_ro = any(a in {"-l", "--list", "-t", "--test"} for a in module_rest)
                has_rw = any(a in {"-c", "--create", "-e", "--extract"} for a in module_rest)
                if has_rw or not has_ro:
                    return f"mutating python -m {module_arg} operation"
                return None
            if mod_low in {"site", "sysconfig", "platform", "calendar", "dis", "tokenize"}:
                return None
            return f"disallowed python -m module {module_arg!r}"
        if seg_heredocs:
            for hd in seg_heredocs:
                err = _inspect_python_code(hd.body)
                if err is not None:
                    return err
            return None
        if seg_herestrings:
            for hs in seg_herestrings:
                if hs.has_shell_var_expansion:
                    return "shell variable expansion in python here-string"
                err = _inspect_python_code(hs.value)
                if err is not None:
                    return err
            return None
        if preceded_by_pipe and (script_path is None or script_path == "-"):
            return "piping arbitrary code into python stdin"
        return None

    # Nested shell interpreter -> recurse into -c / heredoc / here-string.
    if cmd_bin in _SHELL_INTERPRETER_BINS:
        s_idx = 0
        shell_code_tok: _ShellTok | None = None
        while s_idx < len(args):
            a = args[s_idx]
            if a == "--":
                break
            if a in {"--rcfile", "--init-file"} or a.startswith(("--rcfile=", "--init-file=")):
                return f"disallowed shell startup file option ({a})"
            if a in {"-o", "+o", "-O", "+O"}:
                s_idx += 2
                continue
            if a.startswith("--"):
                s_idx += 1
                continue
            if a.startswith(("-", "+")) and len(a) >= 2:
                has_c = False
                skip_next = False
                for j in range(1, len(a)):
                    ch = a[j]
                    if ch in {"o", "O"}:
                        if j + 1 == len(a):
                            skip_next = True
                        break
                    if a.startswith("-") and ch == "c":
                        has_c = True
                if has_c:
                    if s_idx + 1 >= len(args):
                        return f"missing argument to '{cmd_bin} -c'"
                    shell_code_tok = arg_toks[s_idx + 1]
                    break
                s_idx += 2 if skip_next else 1
                continue
            break
        if shell_code_tok is not None:
            if shell_code_tok.has_shell_var_expansion:
                return f"shell variable expansion in '{cmd_bin} -c' argument (use single quotes)"
            return _inspect_command_write_reason_impl(shell_code_tok.value, depth + 1)
        if seg_heredocs:
            for hd in seg_heredocs:
                err = _inspect_command_write_reason_impl(hd.body, depth + 1)
                if err is not None:
                    return err
            return None
        if seg_herestrings:
            for hs in seg_herestrings:
                if hs.has_shell_var_expansion:
                    return f"shell variable expansion in '{cmd_bin}' here-string"
                err = _inspect_command_write_reason_impl(hs.value, depth + 1)
                if err is not None:
                    return err
            return None
        if preceded_by_pipe:
            return f"piping into shell interpreter {cmd_bin!r}"
        return None

    # sed in-place edits (skipping -e/-f expression/script values).
    if cmd_bin == "sed":
        s_idx = 0
        while s_idx < len(args):
            a = args[s_idx]
            if a == "--":
                break
            if a in {"-e", "-f"}:
                s_idx += 2
                continue
            if a.startswith(("-e", "-f", "--expression=", "--file=")):
                s_idx += 1
                continue
            if a == "-i" or a.startswith(("-i", "--in-place")):
                return "in-place 'sed -i' edit"
            if a.startswith("-") and not a.startswith("--"):
                for ch in a[1:]:
                    if ch in {"e", "f"}:
                        break
                    if ch == "i":
                        return "in-place 'sed -i' edit"
            s_idx += 1
        return None

    # Non-Python inline scripting interpreters (fail-closed on inline code/stdin).
    if cmd_bin == "perl":
        if seg_heredocs or seg_herestrings or preceded_by_pipe:
            return "inline/piped perl code execution"
        for a in args:
            if a == "--":
                break
            if a.startswith("-") and not a.startswith("--"):
                for ch in a[1:]:
                    if ch == "i":
                        return "in-place 'perl -i' edit"
                    if ch in {"e", "E"}:
                        return "inline 'perl -e' code execution"
        return None

    if cmd_bin in {"node", "nodejs"}:
        if seg_heredocs or seg_herestrings or preceded_by_pipe:
            return f"inline/piped {cmd_bin} code execution"
        for a in args:
            if a == "--":
                break
            if a in {"-e", "--eval", "-p", "--print"} or a.startswith(
                ("-e", "-p", "--eval=", "--print=")
            ):
                return f"inline '{cmd_bin} -e' code execution"
        return None

    if cmd_bin == "ruby":
        if seg_heredocs or seg_herestrings or preceded_by_pipe:
            return "inline/piped ruby code execution"
        for a in args:
            if a == "--":
                break
            if a.startswith("-") and not a.startswith("--"):
                for ch in a[1:]:
                    if ch == "i":
                        return "in-place 'ruby -i' edit"
                    if ch == "e":
                        return "inline 'ruby -e' code execution"
        return None

    if cmd_bin == "php":
        if seg_heredocs or seg_herestrings or preceded_by_pipe:
            return "inline/piped php code execution"
        for a in args:
            if a == "--":
                break
            if a in {"-r", "--run", "-B", "-R", "-F", "-E"} or a.startswith(
                ("-r", "--run=", "-B", "-R", "-F", "-E")
            ):
                return "inline 'php -r' code execution"
        return None

    # awk: allow pure reads (``awk '$3 > 5'``), deny ``system(...)`` / file redirection / inplace.
    if cmd_bin in {"awk", "gawk", "mawk", "nawk"}:
        a_idx = 0
        progs: list[str] = []
        while a_idx < len(args):
            a = args[a_idx]
            if a in {"-i", "--include"}:
                if a_idx + 1 < len(args) and "inplace" in args[a_idx + 1]:
                    return "in-place 'gawk -i inplace' edit"
                a_idx += 2
                continue
            if a.startswith("-i") and "inplace" in a[2:]:
                return "in-place 'gawk -i inplace' edit"
            if a.startswith("--include=") and "inplace" in a.split("=", 1)[1]:
                return "in-place 'gawk -i inplace' edit"
            if a in {"-F", "-v", "-f"}:
                a_idx += 2
                continue
            if a in {"-e", "--source"}:
                if a_idx + 1 < len(args):
                    progs.append(args[a_idx + 1])
                a_idx += 2
                continue
            if a.startswith("-e") and len(a) > 2:
                progs.append(a[2:])
                a_idx += 1
                continue
            if a.startswith("--source="):
                progs.append(a.split("=", 1)[1])
                a_idx += 1
                continue
            if a == "--":
                if not progs and a_idx + 1 < len(args):
                    progs.append(args[a_idx + 1])
                break
            if a.startswith("-"):
                a_idx += 1
                continue
            if not progs:
                progs.append(a)
            break
        for prog in progs:
            if _AWK_WRITE_RE.search(prog):
                return "mutating awk program (system() or file output)"
        return None

    # sqlite3 CLI: allow SELECT / read-only PRAGMA, deny SQL write keywords / dot-mutators / pipes.
    if cmd_bin in {"sqlite3", "sqlite"}:
        positionals: list[str] = []
        sq_idx = 0
        while sq_idx < len(args):
            a = args[sq_idx]
            if a == "-init":
                return "disallowed 'sqlite3 -init' script execution"
            if a in {"-cmd", "-separator", "-newline", "-nullvalue"}:
                if a == "-cmd" and sq_idx + 1 < len(args):
                    err = _check_sql_text_readonly(args[sq_idx + 1], allow_dot_commands=True)
                    if err is not None:
                        return err
                sq_idx += 2
                continue
            if a.startswith("-"):
                sq_idx += 1
                continue
            positionals.append(a)
            sq_idx += 1
        # positionals[0] is the DB path; subsequent positionals are SQL queries.
        for sql_arg in positionals[1:]:
            err = _check_sql_text_readonly(sql_arg, allow_dot_commands=True)
            if err is not None:
                return err
        for hd in seg_heredocs:
            err = _check_sql_text_readonly(hd.body, allow_dot_commands=True)
            if err is not None:
                return err
        for hs in seg_herestrings:
            if hs.has_shell_var_expansion:
                return "shell variable expansion in sqlite3 here-string"
            err = _check_sql_text_readonly(hs.value, allow_dot_commands=True)
            if err is not None:
                return err
        if preceded_by_pipe and len(positionals) <= 1 and not seg_heredocs and not seg_herestrings:
            return "piping arbitrary SQL into sqlite3 stdin"
        return None

    if cmd_bin in {"soffice", "libreoffice"}:
        if any(
            a in {"--convert-to", "-convert-to", "--print-to-pdf"}
            or a.startswith(("--convert-to=", "--print-to-pdf="))
            for a in args
        ):
            return "LibreOffice file conversion (use 'render_preview' instead)"
        return None

    if cmd_bin == "git":
        return _check_git_args(args)

    if cmd_bin in {"apt", "apt-get", "aptitude"}:
        for a in args:
            if not a.startswith("-"):
                if a.lower() in _MUTATING_APT_SUBCMDS:
                    return f"mutating '{cmd_bin} {a.lower()}'"
                break
        return None

    if cmd_bin == "dpkg":
        for a in args:
            if a in _MUTATING_DPKG_FLAGS:
                return f"mutating 'dpkg {a}'"
        return None

    if cmd_bin in {"pip", "pip3"}:
        return _check_pip_args(args)

    if cmd_bin in {"npm", "pnpm", "yarn"}:
        for a in args:
            if not a.startswith("-"):
                if a.lower() in _MUTATING_NPM_SUBCMDS:
                    return f"mutating '{cmd_bin} {a.lower()}'"
                break
        return None

    if cmd_bin == "snap":
        for a in args:
            if not a.startswith("-"):
                if a.lower() in _MUTATING_SNAP_SUBCMDS:
                    return f"mutating 'snap {a.lower()}'"
                break
        return None

    if cmd_bin == "gsettings":
        for a in args:
            if not a.startswith("-"):
                if a.lower() in {"set", "reset", "reset-recursively"}:
                    return f"mutating 'gsettings {a.lower()}'"
                break
        return None

    if cmd_bin == "dconf":
        for a in args:
            if not a.startswith("-"):
                if a.lower() in {"write", "reset", "load", "update"}:
                    return f"mutating 'dconf {a.lower()}'"
                break
        return None

    if cmd_bin == "curl":
        curl_file_long = {
            "--output",
            "--remote-name",
            "--remote-name-all",
            "--upload-file",
            "--cookie-jar",
            "--trace",
            "--trace-ascii",
        }
        curl_http_write_long = {
            "--data",
            "--data-raw",
            "--data-binary",
            "--data-urlencode",
            "--data-ascii",
            "--form",
            "--form-string",
            "--json",
        }
        curl_ro_val_short = {"H", "A", "e", "m", "w", "x", "u", "b", "r", "z"}
        c_idx = 0
        while c_idx < len(args):
            a = args[c_idx]
            if a == "--":
                break
            if a.startswith("--"):
                flag_name, has_eq, flag_val = a.partition("=")
                if flag_name in curl_file_long:
                    return f"mutating curl file output ({a})"
                if flag_name == "--dump-header":
                    target = (
                        flag_val if has_eq else (args[c_idx + 1] if c_idx + 1 < len(args) else "")
                    )
                    if target != "-":
                        return f"mutating curl file output ({a})"
                    c_idx += 1 if has_eq else 2
                    continue
                if flag_name in curl_http_write_long:
                    return f"mutating curl HTTP write ({a})"
                if flag_name == "--request":
                    method = (
                        flag_val if has_eq else (args[c_idx + 1] if c_idx + 1 < len(args) else "")
                    )
                    if method.upper() not in {"GET", "HEAD", "OPTIONS"}:
                        return f"mutating curl HTTP method {method!r}"
                    c_idx += 1 if has_eq else 2
                    continue
                c_idx += 1
                continue
            if a.startswith("-") and len(a) >= 2:
                advanced = False
                for j in range(1, len(a)):
                    ch = a[j]
                    if ch in {"o", "O", "T", "c"}:
                        return f"mutating curl file output ({a})"
                    if ch in {"d", "F"}:
                        return f"mutating curl HTTP write ({a})"
                    if ch == "D":
                        target = (
                            a[j + 1 :]
                            if j + 1 < len(a)
                            else (args[c_idx + 1] if c_idx + 1 < len(args) else "")
                        )
                        if target != "-":
                            return f"mutating curl file output ({a})"
                        c_idx += 1 if j + 1 < len(a) else 2
                        advanced = True
                        break
                    if ch == "X":
                        method = (
                            a[j + 1 :]
                            if j + 1 < len(a)
                            else (args[c_idx + 1] if c_idx + 1 < len(args) else "")
                        )
                        if method.upper() not in {"GET", "HEAD", "OPTIONS"}:
                            return f"mutating curl HTTP method {method!r}"
                        c_idx += 1 if j + 1 < len(a) else 2
                        advanced = True
                        break
                    if ch in curl_ro_val_short:
                        c_idx += 1 if j + 1 < len(a) else 2
                        advanced = True
                        break
                if not advanced:
                    c_idx += 1
                continue
            c_idx += 1
        return None

    if cmd_bin == "wget":
        if any(
            a in {"--post-data", "--post-file"}
            or a.startswith(("--post-data=", "--post-file="))
            or (a.startswith("--method=") and a.split("=", 1)[1].upper() not in {"GET", "HEAD"})
            for a in args
        ):
            return "mutating wget HTTP write"
        # ``wget`` writes a file to disk by default unless ``--spider`` or stdout ``-O -``.
        to_stdout = False
        for w_idx, a in enumerate(args):
            if a in {"--spider", "-O-", "-qO-", "--output-document=-"}:
                to_stdout = True
                break
            if (
                a in {"-O", "--output-document"}
                and w_idx + 1 < len(args)
                and args[w_idx + 1] == "-"
            ):
                to_stdout = True
                break
        if not to_stdout:
            return "wget writes downloaded files to disk"
        return None

    if cmd_bin == "find":
        f_idx = 0
        while f_idx < len(args):
            a = args[f_idx]
            if a in {"-delete", "-fprint", "-fprintf", "-fls", "-fprint0"}:
                return f"mutating 'find {a}'"
            if a in {"-exec", "-execdir", "-ok", "-okdir"}:
                end = f_idx + 1
                while end < len(args) and args[end] not in {";", "+"}:
                    end += 1
                sub_toks = [_ShellTok(tok) for tok in args[f_idx + 1 : end]]
                err = _check_segment_command(
                    sub_toks,
                    seg_heredocs=[],
                    seg_herestrings=[],
                    preceded_by_pipe=False,
                    depth=depth + 1,
                )
                if err is not None:
                    return f"mutating 'find {a}': {err}"
                f_idx = end + 1
                continue
            f_idx += 1
        return None

    if cmd_bin == "tar":
        has_stdout = any(a in {"-O", "--to-stdout"} for a in args)
        for a in args:
            if a in {"-c", "--create", "-r", "--append", "-u", "--update"}:
                return f"mutating 'tar {a}'"
            if a in {"-x", "--extract", "--get"} and not has_stdout:
                return f"mutating 'tar {a}'"
            if a.startswith("-") and not a.startswith("--"):
                if any(ch in a[1:] for ch in ("c", "r", "u")):
                    return f"mutating 'tar {a}'"
                if "x" in a[1:] and not (has_stdout or "O" in a[1:]):
                    return f"mutating 'tar {a}'"
        if args and not args[0].startswith("-"):
            # Legacy tar option cluster without leading dash (e.g. ``tar xf a.tar``).
            if any(ch in args[0] for ch in ("c", "r", "u")):
                return f"mutating 'tar {args[0]}'"
            if "x" in args[0] and not (has_stdout or "O" in args[0]):
                return f"mutating 'tar {args[0]}'"
        return None

    if cmd_bin == "unzip":
        if not any(a in {"-l", "-p", "-t", "-Z", "-v", "--help"} for a in args):
            return "mutating 'unzip' extraction"
        return None

    return None


def _inspect_command_write_reason_impl(command: str, depth: int) -> str | None:
    if depth > _MAX_SHELL_INSPECT_DEPTH:
        return "excessive nested shell depth"
    if not command or not command.strip():
        return None

    # Step 1: Extract heredocs so body text (Python >=, ->, <tag>, etc.) never
    # confuses the shell redirect scanner.
    shell_text, heredocs, hd_err = _extract_heredocs(command)
    if hd_err is not None:
        return hd_err

    # Step 2: Reject shell command/variable expansion inside *unquoted* heredocs!
    for hd in heredocs:
        if not hd.quoted:
            if _has_unescaped_cmd_sub(hd.body):
                return (
                    f"command substitution inside unquoted heredoc <<{hd.delimiter} "
                    f"(quote delimiter as <<'{hd.delimiter}' to disable shell expansion)"
                )
            if _has_unescaped_shell_expansion(hd.body):
                return (
                    f"shell variable expansion inside unquoted heredoc <<{hd.delimiter} "
                    f"(quote delimiter as <<'{hd.delimiter}' to disable shell expansion)"
                )

    # Step 3: Recursively inspect $(...), backticks, and process substitutions in shell_text.
    sub_err = _scan_shell_substitutions(shell_text, depth=depth)
    if sub_err is not None:
        return sub_err

    # Step 4: Tokenize shell_text and inspect redirects + command-position segments.
    tokens, tok_err = _tokenize_shell_for_audit(shell_text)
    if tok_err is not None:
        return tok_err

    heredoc_by_id = {hd.index: hd for hd in heredocs}
    seg_tokens: list[_ShellTok] = []
    seg_heredocs: list[_ExtractedHeredoc] = []
    seg_herestrings: list[_ShellTok] = []
    preceded_by_pipe = False

    def _flush_segment() -> str | None:
        if not seg_tokens and not seg_heredocs and not seg_herestrings:
            return None
        return _check_segment_command(
            seg_tokens,
            seg_heredocs=seg_heredocs,
            seg_herestrings=seg_herestrings,
            preceded_by_pipe=preceded_by_pipe,
            depth=depth,
        )

    idx = 0
    n = len(tokens)
    output_redirect_ops = frozenset({">", ">>", ">|", "&>", "&>>", "<>", ">&"})

    while idx < n:
        tok = tokens[idx]
        if tok.is_op and tok.value in _COMMAND_SEPARATORS:
            err = _flush_segment()
            if err is not None:
                return err
            seg_tokens = []
            seg_heredocs = []
            seg_herestrings = []
            preceded_by_pipe = tok.value in {"|", "|&"}
            idx += 1
            continue

        if tok.is_op and tok.value == "<<":
            if idx + 1 < n and not tokens[idx + 1].is_op:
                m = _HEREDOC_PLACEHOLDER_RE.match(tokens[idx + 1].value)
                if m is not None:
                    hd = heredoc_by_id.get(int(m.group(1)))
                    if hd is not None:
                        seg_heredocs.append(hd)
                idx += 2
                continue
            idx += 1
            continue

        if tok.is_op and tok.value == "<<<":
            if idx + 1 < n and not tokens[idx + 1].is_op:
                seg_herestrings.append(tokens[idx + 1])
                idx += 2
                continue
            idx += 1
            continue

        if tok.is_op and tok.value in {"<", "<&"}:
            # Input redirection: skip target token (do not add as command positional).
            idx += 2 if (idx + 1 < n and not tokens[idx + 1].is_op) else 1
            continue

        if tok.is_op and tok.value in output_redirect_ops:
            # Pop an immediately adjacent numeric file-descriptor token (e.g. ``2`` in ``2>&1``).
            if (
                tok.adjacent_prev
                and seg_tokens
                and not seg_tokens[-1].was_quoted
                and seg_tokens[-1].value.isdigit()
            ):
                seg_tokens.pop()
            target_tok = tokens[idx + 1] if (idx + 1 < n and not tokens[idx + 1].is_op) else None
            if target_tok is None:
                return f"shell output redirection ({tok.value!r})"
            target_val = target_tok.value
            # Safe fd duplication/close (``2>&1``, ``>&2``, ``>&-``).
            if tok.value == ">&" and (target_val.isdigit() or target_val == "-"):
                idx += 2
                continue
            # Safe /dev/null / /dev/stderr / /dev/stdout discard redirects (never ``<>``).
            if tok.value != "<>" and target_val in _BENIGN_REDIRECT_TARGETS:
                idx += 2
                continue
            return f"shell output redirection ('{tok.value} {target_val}')"

        seg_tokens.append(tok)
        idx += 1

    return _flush_segment()


def inspect_command_write_reason(command: str) -> str | None:
    """Return a concise refusal reason if ``command`` looks state-changing, else ``None``.

    Enforces a two-layer read-only contract:
    1. Quote- and heredoc-aware POSIX shell inspection (output redirections,
       unquoted heredoc expansions, command substitutions, and mutating commands
       strictly in command position).
    2. Fail-closed Python ``ast.parse()`` inspection for ``python``/``python3``
       ``-c``, heredoc, and here-string scripts.
    """
    return _inspect_command_write_reason_impl(command, 0)


def obvious_write(command: str) -> bool:
    """Return True if ``command`` looks like a state-changing write."""
    return inspect_command_write_reason(command) is not None


def _terminate_process_group(pid: int | None) -> None:
    """Best-effort cross-platform termination of an inspect child's process tree."""
    if pid is None or pid <= 0:
        return
    try:
        terminate_process_tree(pid, force=True)
    except Exception:  # noqa: BLE001 — best-effort cleanup
        pass


def _resolve_inspect_shell() -> str | None:
    """Resolve a POSIX-compatible bash/sh interpreter across POSIX and Windows."""
    if is_windows():
        from local_operator.tools.builtin import (
            _is_legacy_wsl_bash,
            _non_wsl_bash_on_path,
        )

        found = shutil.which("bash")
        if found and _is_legacy_wsl_bash(found):  # it evaluates ``-c`` text twice
            found = _non_wsl_bash_on_path()
        if found:
            return found
        for env_var, parts in _WINDOWS_GIT_BASH_RELPATHS:
            root = os.environ.get(env_var)
            if not root:
                continue
            candidate = os.path.join(root, *parts)
            if os.path.isfile(candidate):
                return candidate
        return None
    return shutil.which("bash") or ("/bin/bash" if os.path.exists("/bin/bash") else "/bin/sh")


def truncate_inspect_output(
    text: str,
    *,
    limit: int = INSPECT_OUTPUT_CHARS,
    head: int = INSPECT_OUTPUT_HEAD_CHARS,
    tail: int = INSPECT_OUTPUT_TAIL_CHARS,
) -> str:
    """Keep head+tail slices when command output exceeds ``limit`` chars."""
    if len(text) <= limit:
        return text
    head_len = max(0, min(head, limit))
    tail_len = max(0, min(tail, limit - head_len))
    omitted = len(text) - head_len - tail_len
    if tail_len <= 0:
        return f"{text[:head_len]}\n[TRUNCATED: {len(text)} chars]"
    return (
        f"{text[:head_len]}\n"
        f"[TRUNCATED: omitted {omitted} of {len(text)} chars; "
        f"showing first {head_len} + last {tail_len}]\n"
        f"{text[-tail_len:]}"
    )


def _load_bounded_image(
    candidate: Path,
    *,
    crop: tuple[float, float, float, float] | None = None,
) -> ImageContent:
    """Synchronously validate, read, optionally crop, and bound a local raster image."""
    from local_operator.harness.verifier_preview import bound_preview_image
    from local_operator.imaging import IMAGE_INGEST_MAX_EDGE, IMAGE_SCREEN_MAX_EDGE

    stat = candidate.stat()
    if not candidate.is_file():
        raise FileNotFoundError(str(candidate))
    if stat.st_size > VERIFIER_INSPECT_MAX_IMAGE_BYTES:
        raise ValueError(
            f"Image file exceeds {VERIFIER_INSPECT_MAX_IMAGE_BYTES} bytes limit: {candidate}"
        )
    raw_bytes = candidate.read_bytes()
    edge = IMAGE_SCREEN_MAX_EDGE if crop is not None else IMAGE_INGEST_MAX_EDGE
    bounded_img, _w, _h = bound_preview_image(raw_bytes, max_edge=edge, crop=crop)
    return bounded_img


def build_local_verifier_inspector(
    *,
    cwd: Path,
    excluded_env_names: frozenset[str] = frozenset(),
    secrets: Sequence[str] = (),
    deadline: float | None = None,
    safe_inherit_vars: Sequence[str] = VERIFIER_SHELL_SAFE_INHERIT_VARS,
    cdp_ports: Sequence[int] | None = None,
    evidence: VerifierEvidence | None = None,
) -> AgentTool:
    """Build the read-only local ``inspect_target`` host tool for ``Session.verify_completion``.

    Passed via ``host_tools=[...]`` so ``counted_host_tools`` enforces
    ``max_commands`` and ``typed_evidence.record_result`` stamps
    ``Evidence ID: inspection-N`` receipts for text, direct image, rendered
    visual preview, and read-only loopback CDP browser inspections.
    """
    from local_operator.harness.verifier_browser import (
        DEFAULT_CDP_DISCOVERY_TIMEOUT_S,
        DEFAULT_CDP_INSPECT_TIMEOUT_S,
        inspect_local_browser,
    )
    from local_operator.harness.verifier_preview import (
        DEFAULT_MAX_PREVIEW_PAGES,
        DEFAULT_PREVIEW_TIMEOUT_S,
        PreviewRenderError,
        PreviewUnavailableError,
        render_deliverable_preview,
        validate_crop_box,
    )
    from local_operator.tools.shell_env import (
        MODE_ALLOWLIST,
        ShellEnvironmentPolicy,
        child_environment,
    )

    inherit_vars = tuple(safe_inherit_vars)
    if is_windows():
        inherit_vars = (*inherit_vars, *_WINDOWS_SHELL_SAFE_INHERIT_VARS)
    shell_policy = ShellEnvironmentPolicy(
        mode=MODE_ALLOWLIST,
        inherit=inherit_vars,
        exclude=excluded_env_names,
    )

    def _not_dispatched(tool_call_id: str, message: str) -> ToolResult:
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="inspect_target",
            content=[TextContent(text=message)],
            is_error=True,
            details={NOT_DISPATCHED_DETAIL: True},
        )

    def _preview_unavailable(tool_call_id: str, message: str) -> ToolResult:
        if evidence is not None:
            evidence.mark_preview_unavailable()
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="inspect_target",
            content=[TextContent(text=message)],
            is_error=True,
            details={NOT_DISPATCHED_DETAIL: True, PREVIEW_UNAVAILABLE_DETAIL: True},
        )

    async def execute(  # type: ignore[no-untyped-def]
        tool_call_id, args, signal=None, on_update=None, context=None
    ):
        del signal, on_update, context
        arguments = dict(args or {})
        unknown = set(arguments) - {
            "command",
            "image_path",
            "render_preview",
            "browser_inspect",
            "timeout_s",
            "pages",
            "crop",
        }
        has_command = arguments.get("command") is not None
        has_image = arguments.get("image_path") is not None
        has_preview = arguments.get("render_preview") is not None
        has_browser = arguments.get("browser_inspect") is not None
        has_timeout = arguments.get("timeout_s") is not None
        has_pages = arguments.get("pages") is not None
        has_crop = arguments.get("crop") is not None
        selected_modes = int(has_command) + int(has_image) + int(has_preview) + int(has_browser)

        if unknown or selected_modes != 1:
            return _not_dispatched(
                tool_call_id,
                (
                    "Invalid arguments: supply exactly one of 'command' (optional integer "
                    f"'timeout_s' 1-{VERIFIER_INSPECT_MAX_TIMEOUT_S}), 'image_path' (optional "
                    "'crop' [x1,y1,x2,y2]), 'render_preview' (optional 'pages' as 'all' or array "
                    f"of 1-{DEFAULT_MAX_PREVIEW_PAGES} positive integers, optional 'crop' on a "
                    "single page), or 'browser_inspect' ('list' or tab index/substring)."
                ),
            )

        if deadline is not None and time.monotonic() >= deadline:
            return _not_dispatched(
                tool_call_id,
                (
                    "No time left for another inspection: return your JSON assessment "
                    "object now from what you have already observed."
                ),
            )

        # Mode 1: Direct local image inspection (with optional native-res crop).
        if has_image:
            if has_timeout or has_pages:
                return _not_dispatched(
                    tool_call_id,
                    "Invalid arguments: 'timeout_s' and 'pages' cannot be used with 'image_path'.",
                )
            raw_path = arguments["image_path"]
            if not isinstance(raw_path, str) or not raw_path.strip():
                return _not_dispatched(tool_call_id, "'image_path' must be a non-empty file path.")
            validated_crop: tuple[float, float, float, float] | None = None
            if has_crop:
                try:
                    validated_crop = validate_crop_box(arguments["crop"])
                except ValueError as error:
                    return _not_dispatched(tool_call_id, f"Invalid arguments: {error}")
            candidate = Path(raw_path.strip()).expanduser()
            if not candidate.is_absolute():
                candidate = cwd / candidate
            try:
                bounded_img = await asyncio.to_thread(
                    _load_bounded_image, candidate, crop=validated_crop
                )
            except Exception as error:  # noqa: BLE001 — non-dispatched file/image error
                return _not_dispatched(
                    tool_call_id,
                    scrub_secrets(
                        f"Unable to inspect image {raw_path!r}: {type(error).__name__}: {error}",
                        secrets,
                    ),
                )
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="inspect_target",
                content=[bounded_img],
                is_error=False,
            )

        # Mode 2: Isolated read-only visual deliverable preview rendering.
        if has_preview:
            if has_timeout:
                return _not_dispatched(
                    tool_call_id,
                    "Invalid arguments: 'timeout_s' cannot be used with 'render_preview'.",
                )
            raw_path = arguments["render_preview"]
            if not isinstance(raw_path, str) or not raw_path.strip():
                return _not_dispatched(
                    tool_call_id, "'render_preview' must be a non-empty file path."
                )
            raw_pages = arguments.get("pages")
            pages_arg: tuple[int, ...] | str | None = None
            if raw_pages is not None:
                if isinstance(raw_pages, str):
                    if raw_pages.strip().lower() != "all":
                        return _not_dispatched(
                            tool_call_id,
                            (
                                "Invalid arguments: 'pages' must be 'all' or a non-empty array of "
                                f"1-{DEFAULT_MAX_PREVIEW_PAGES} positive integers."
                            ),
                        )
                    pages_arg = "all"
                elif (
                    isinstance(raw_pages, list)
                    and 1 <= len(raw_pages) <= DEFAULT_MAX_PREVIEW_PAGES
                    and all(type(item) is int and item >= 1 for item in raw_pages)
                ):
                    pages_arg = tuple(raw_pages)
                else:
                    return _not_dispatched(
                        tool_call_id,
                        (
                            "Invalid arguments: 'pages' must be 'all' or a non-empty array of "
                            f"1-{DEFAULT_MAX_PREVIEW_PAGES} positive integers."
                        ),
                    )

            validated_crop = None
            if has_crop:
                try:
                    validated_crop = validate_crop_box(arguments["crop"])
                except ValueError as error:
                    return _not_dispatched(tool_call_id, f"Invalid arguments: {error}")
                if pages_arg is not None and (pages_arg == "all" or len(pages_arg) != 1):
                    return _not_dispatched(
                        tool_call_id,
                        (
                            "Invalid arguments: 'crop' can only be used with a single page "
                            "(e.g. pages=[1]) or raster image."
                        ),
                    )

            candidate = Path(raw_path.strip()).expanduser()
            if not candidate.is_absolute():
                candidate = cwd / candidate

            effective_preview_timeout = DEFAULT_PREVIEW_TIMEOUT_S
            if deadline is not None:
                effective_preview_timeout = min(
                    effective_preview_timeout, max(1.0, deadline - time.monotonic())
                )

            try:
                preview = await asyncio.to_thread(
                    render_deliverable_preview,
                    candidate,
                    pages=pages_arg,  # type: ignore[arg-type]
                    max_pages=DEFAULT_MAX_PREVIEW_PAGES,
                    crop=validated_crop,
                    timeout_s=effective_preview_timeout,
                )
            except PreviewUnavailableError as error:
                return _preview_unavailable(tool_call_id, scrub_secrets(str(error), secrets))
            except PreviewRenderError as error:
                return ToolResult(
                    tool_call_id=tool_call_id,
                    tool_name="inspect_target",
                    content=[TextContent(text=scrub_secrets(str(error), secrets))],
                    is_error=True,
                )
            if not preview.ok:
                message = scrub_secrets(preview.error or preview.summary, secrets)
                if preview.preview_unavailable:
                    return _preview_unavailable(tool_call_id, message)
                return ToolResult(
                    tool_call_id=tool_call_id,
                    tool_name="inspect_target",
                    content=[TextContent(text=message)],
                    is_error=True,
                    details={NOT_DISPATCHED_DETAIL: True} if preview.not_dispatched else None,
                )
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="inspect_target",
                content=[
                    TextContent(text=scrub_secrets(preview.summary, secrets)),
                    *preview.images,
                ],
                is_error=False,
            )

        # Mode 3: Strictly read-only loopback CDP browser inspection.
        if has_browser:
            if has_timeout or has_pages or has_crop:
                return _not_dispatched(
                    tool_call_id,
                    (
                        "Invalid arguments: 'timeout_s', 'pages', and 'crop' cannot be used "
                        "with 'browser_inspect'."
                    ),
                )
            raw_target = arguments["browser_inspect"]
            if not isinstance(raw_target, str) or not raw_target.strip():
                return _not_dispatched(
                    tool_call_id,
                    "'browser_inspect' must be 'list', a tab index, or a title/URL substring.",
                )
            effective_inspect_timeout = DEFAULT_CDP_INSPECT_TIMEOUT_S
            effective_discovery_timeout = DEFAULT_CDP_DISCOVERY_TIMEOUT_S
            if deadline is not None:
                rem = max(0.5, deadline - time.monotonic())
                effective_inspect_timeout = min(effective_inspect_timeout, rem)
                effective_discovery_timeout = min(effective_discovery_timeout, rem)

            browser_res = await inspect_local_browser(
                raw_target.strip(),
                secrets=secrets,
                ports=cdp_ports,
                discovery_timeout_s=effective_discovery_timeout,
                inspect_timeout_s=effective_inspect_timeout,
            )
            if not browser_res.ok:
                message = scrub_secrets(browser_res.error or browser_res.summary, secrets)
                return ToolResult(
                    tool_call_id=tool_call_id,
                    tool_name="inspect_target",
                    content=[TextContent(text=message)],
                    is_error=True,
                    details={NOT_DISPATCHED_DETAIL: True} if browser_res.not_dispatched else None,
                )
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="inspect_target",
                content=[
                    TextContent(text=scrub_secrets(browser_res.summary, secrets)),
                    *browser_res.images,
                ],
                is_error=False,
            )

        # Mode 4: Read-only shell inspection path.
        if has_pages or has_crop:
            return _not_dispatched(
                tool_call_id,
                "Invalid arguments: 'pages' and 'crop' cannot be used with 'command'.",
            )
        command = arguments.get("command")
        raw_timeout = arguments.get("timeout_s")
        timeout = VERIFIER_INSPECT_DEFAULT_TIMEOUT_S if raw_timeout is None else raw_timeout
        if (
            not isinstance(command, str)
            or not command.strip()
            or type(timeout) is not int
            or not 1 <= timeout <= VERIFIER_INSPECT_MAX_TIMEOUT_S
        ):
            return _not_dispatched(
                tool_call_id,
                (
                    "Invalid arguments: supply a non-empty 'command' and an integer "
                    f"'timeout_s' between 1 and {VERIFIER_INSPECT_MAX_TIMEOUT_S}."
                ),
            )
        if len(command) > VERIFIER_INSPECT_MAX_COMMAND_CHARS:
            return _not_dispatched(tool_call_id, "Refused: command is too long.")
        write_reason = inspect_command_write_reason(command)
        if write_reason is not None:
            return _not_dispatched(
                tool_call_id,
                (
                    f"Refused: that command looks like it writes or changes state "
                    f"({write_reason}). "
                    "Only read the deliverable (or use 'render_preview' to visually render "
                    "documents, slides, spreadsheets, PDFs, SVGs, or videos without mutating "
                    "files). "
                    "Rewrite as a read-only check using standard Python file reads, safe "
                    "getattr(obj, 'attr'), or read-only subprocess.check_output with allowlisted "
                    "readers (pdftotext ... '-', antiword, ffprobe, unzip -l/-p, tar -t/-O)."
                ),
            )

        shell_bin = _resolve_inspect_shell()
        if shell_bin is None:
            return _not_dispatched(
                tool_call_id,
                (
                    "Refused: no bash interpreter found on this Windows host "
                    "(install Git for Windows to enable read-only shell inspection)."
                ),
            )

        effective_timeout = float(timeout)
        if deadline is not None:
            effective_timeout = min(effective_timeout, max(0.5, deadline - time.monotonic()))

        clean_env = child_environment(shell_policy)
        from local_operator.tools.builtin import bash_launch

        # Never too long to start: VERIFIER_INSPECT_MAX_COMMAND_CHARS is far below.
        argv, script_env = bash_launch(shell_bin, command)
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=str(cwd),
            env={**clean_env, **script_env},
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            **detached_popen_kwargs(),
        )
        timed_out = False
        try:
            stdout_raw, stderr_raw = await asyncio.wait_for(
                proc.communicate(), timeout=effective_timeout
            )
        except asyncio.TimeoutError:
            timed_out = True
            _terminate_process_group(proc.pid)
            try:
                stdout_raw, stderr_raw = await asyncio.wait_for(proc.communicate(), timeout=2.0)
            except Exception:  # noqa: BLE001 — best-effort drain after kill
                stdout_raw, stderr_raw = b"", b""
        except BaseException:
            _terminate_process_group(proc.pid)
            try:
                await proc.wait()
            except Exception:  # noqa: BLE001
                pass
            raise

        stdout_text = truncate_inspect_output(
            scrub_secrets(stdout_raw.decode("utf-8", errors="replace"), secrets)
        )
        stderr_text = truncate_inspect_output(
            scrub_secrets(stderr_raw.decode("utf-8", errors="replace"), secrets)
        )
        exit_label = "none" if timed_out or proc.returncode is None else str(proc.returncode)
        text = (
            f"exit_code: {exit_label}\n"
            f"timed_out: {str(timed_out).lower()}\n"
            f"stdout:\n{stdout_text}\n"
            f"stderr:\n{stderr_text}\n"
        )
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="inspect_target",
            content=[TextContent(text=text)],
            is_error=False,
        )

    return AgentTool(
        name="inspect_target",
        label="Inspect target",
        description=(
            "Run a strictly READ-ONLY inspection on the target workspace. On Turn 1, issue "
            "independent checks in parallel (e.g. a compound 'command' cross-check alongside "
            "'render_preview' or 'browser_inspect'). Supply exactly one of:\n"
            "- 'command' (optional 'timeout_s' 1-30): run a compound read-only shell/Python audit "
            "script printing concise JSON/mismatches — prefer quoted heredocs (`python3 - <<'PY'`) "
            "for multi-item cross-checks against primary sources (also cat, python3 -c, pdftotext, "
            "git log/status, sqlite3 SELECT, etc.).\n"
            "- 'image_path' (optional 'crop' [x1,y1,x2,y2]): inspect a local raster image visually "
            "(crops native pixels before downscaling when 'crop' is provided).\n"
            "- 'render_preview' (optional 'pages' as 'all' or 1-24 positive ints; optional 'crop' "
            "on a single page/frame): render a read-only visual preview of a .pdf, .pptx, .docx, "
            ".xlsx, .od*, .svg, raster, or video (.mp4/.mkv/.mov/.webm/.avi/.m4v) deliverable in "
            "an isolated temp dir (<=4 pages return full-res images; 5-24 pages pack into labeled "
            "P1..P24 2x3 contact-sheet grids; videos return a 6-frame T=MM:SS.d 2x3 contact sheet "
            "+ ffprobe stream metadata).\n"
            "- 'browser_inspect' ('list' or tab index/title/URL substring): strictly read-only "
            "loopback CDP inspection of an open local browser tab (DOM text/forms/tables + "
            "screenshot; passwords redacted; fails open without using a command slot if no local "
            "CDP browser is listening).\n"
            "Never modify files or state. Successful calls return Evidence IDs labeled with their "
            'modality (`inspection-N` labeled `(text)` or `(image)`; cite only `"inspection-N"`) '
            "to cite in your JSON assessment."
        ),
        parameters={
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Read-only shell command to run inside the target workspace.",
                },
                "image_path": {
                    "type": "string",
                    "description": (
                        "Local raster image file path to inspect visually (mutually exclusive "
                        "with 'command', 'render_preview', 'browser_inspect', 'timeout_s', and "
                        "'pages'; supports optional 'crop')."
                    ),
                },
                "render_preview": {
                    "type": "string",
                    "description": (
                        "Path to a visual deliverable (.pdf, .pptx, .docx, .xlsx, .od*, .svg, "
                        "raster image, or video .mp4/.mkv/.mov/.webm/.avi/.m4v) to render "
                        "read-only in an isolated temp dir (mutually exclusive with 'command', "
                        "'image_path', 'browser_inspect', and 'timeout_s')."
                    ),
                },
                "browser_inspect": {
                    "type": "string",
                    "description": (
                        "Strictly read-only local loopback CDP browser inspection: 'list' to list "
                        "open tabs, or a 0-based tab index / title or URL substring to capture a "
                        "read-only DOM snapshot + screenshot (mutually exclusive with all other "
                        "parameters)."
                    ),
                },
                "pages": {
                    "anyOf": [
                        {
                            "type": "array",
                            "items": {"type": "integer", "minimum": 1},
                            "minItems": 1,
                            "maxItems": DEFAULT_MAX_PREVIEW_PAGES,
                        },
                        {"type": "string", "enum": ["all"]},
                    ],
                    "description": (
                        "Optional page selection for 'render_preview': 'all' (first "
                        f"{DEFAULT_MAX_PREVIEW_PAGES} pages) or 1-{DEFAULT_MAX_PREVIEW_PAGES} "
                        "1-based page/slide numbers (default [1]; <=4 full-res, 5-24 labeled 2x3 "
                        "contact-sheet grids)."
                    ),
                },
                "crop": {
                    "type": "array",
                    "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "minItems": 4,
                    "maxItems": 4,
                    "description": (
                        "Optional normalized [x1, y1, x2, y2] zoom box (0<=x1<x2<=1, "
                        "0<=y1<y2<=1) for 'image_path' or single-page 'render_preview', cropped "
                        "at native/200 DPI resolution before downscaling."
                    ),
                },
                "timeout_s": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": VERIFIER_INSPECT_MAX_TIMEOUT_S,
                    "description": (
                        "Command timeout in seconds (1-"
                        f"{VERIFIER_INSPECT_MAX_TIMEOUT_S}, default "
                        f"{VERIFIER_INSPECT_DEFAULT_TIMEOUT_S}; only with 'command')."
                    ),
                },
            },
            "additionalProperties": False,
        },
        approval_tier="read",
        execute=execute,
    )
