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
_HEREDOC_PLACEHOLDER_PREFIX = "__LOP_HEREDOC_"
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
    {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--super-prefix", "--config-env"}
)
_AWK_WRITE_RE = re.compile(r"""(?:\bsystem\s*\(|\b(?:print|printf)\b[^;\n{}]*(?:>>?|\|)\s*['"(])""")

# --- Python AST policy tables ----------------------------------------------

#: Top-level modules always denied in read-only Python scripts.
_PY_DENIED_MODULES: frozenset[str] = frozenset(
    {
        "subprocess",
        "ctypes",
        "pty",
        "multiprocessing",
        "importlib",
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
    }
)
#: Modules whose star-imports (``from X import *``) are denied to stay fail-closed.
_PY_DENIED_STAR_IMPORT_MODULES: frozenset[str] = _PY_DENIED_MODULES | frozenset(
    {"os", "posix", "nt", "shutil", "tempfile", "io", "_io", "codecs", "socket", "sqlite3"}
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
#: Dunder attributes denied on any object to block reflection sandbox escapes.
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
    }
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
#: ``os.replace`` and ``Path.replace`` are enforced separately).
_PY_MUTATING_METHODS: frozenset[str] = frozenset(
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
        "touch",
        "rename",
        "chmod",
        "lchmod",
        "chown",
        "symlink_to",
        "hardlink_to",
        "commit",
        "truncate",
        "dump",
        "extract",
        "extractall",
        "write_videofile",
        "write_audiofile",
        "imsave",
        "imwrite",
    }
)
_PY_WRITE_STREAM_METHODS: frozenset[str] = frozenset({"write", "writelines"})
_PY_HTTP_MUTATING_METHODS: frozenset[str] = frozenset({"post", "put", "delete", "patch"})
_PY_SOCKET_MUTATING_METHODS: frozenset[str] = frozenset(
    {"send", "sendall", "sendto", "sendmsg", "sendfile"}
)
_PY_PATH_CTORS: frozenset[str] = frozenset(
    {"Path", "PosixPath", "WindowsPath", "PurePath", "PurePosixPath", "PureWindowsPath"}
)
#: Modules/classes whose ``.open(path, mode='r', ...)`` takes path as arg 0 and mode as arg 1.
_PY_PATH_FIRST_OPEN_MODULES: frozenset[str] = frozenset(
    {"io", "_io", "codecs", "gzip", "bz2", "lzma", "tarfile", "Image", "PIL"}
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
                out_chars.append(f" << {_HEREDOC_PLACEHOLDER_PREFIX}{hd_index}__ ")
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
                if i + 2 < n and shell_text[i + 2] == "(":
                    inner, end_idx = _extract_balanced_parens(shell_text, i + 1)
                    if inner is None:
                        return "unterminated arithmetic expansion"
                    if _has_unescaped_cmd_sub(inner):
                        return "command substitution inside arithmetic expansion"
                    i = end_idx
                    continue
                inner, end_idx = _extract_balanced_parens(shell_text, i + 1)
                if inner is None:
                    return "unterminated command substitution"
                reason = _inspect_command_write_reason_impl(inner, depth + 1)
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
            if i + 2 < n and shell_text[i + 2] == "(":
                inner, end_idx = _extract_balanced_parens(shell_text, i + 1)
                if inner is None:
                    return "unterminated arithmetic expansion"
                if _has_unescaped_cmd_sub(inner):
                    return "command substitution inside arithmetic expansion"
                prev_space_or_op = False
                i = end_idx
                continue
            inner, end_idx = _extract_balanced_parens(shell_text, i + 1)
            if inner is None:
                return "unterminated command substitution"
            reason = _inspect_command_write_reason_impl(inner, depth + 1)
            if reason is not None:
                return reason
            prev_space_or_op = False
            i = end_idx
            continue
        if ch == ">" and i + 1 < n and shell_text[i + 1] == "(":
            return "process substitution output redirection ('>(...)')"
        if ch == "<" and i + 1 < n and shell_text[i + 1] == "(":
            inner, end_idx = _extract_balanced_parens(shell_text, i + 1)
            if inner is None:
                return "unterminated process substitution"
            reason = _inspect_command_write_reason_impl(inner, depth + 1)
            if reason is not None:
                return reason
            prev_space_or_op = False
            i = end_idx
            continue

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
                buf.append(c)
                i += 1
        tokens.append(
            _ShellTok("".join(buf), is_op=False, was_quoted=was_quoted, adjacent_prev=adjacent_prev)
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


def _inspect_python_code(code: str) -> str | None:
    """Fail-closed Python AST auditor for read-only verifier inspection scripts."""
    try:
        tree = ast.parse(code)
    except SyntaxError as err:
        line_no = err.lineno or 1
        return f"invalid Python syntax at line {line_no}: {err.msg}"

    # Pre-scan top-level/nested imports, simple string literals, and path/archive/buffer vars.
    module_aliases: dict[str, str] = {}
    symbol_aliases: dict[str, str] = {}
    path_vars: set[str] = set()
    zipfile_vars: set[str] = set()
    mem_io_vars: set[str] = set()
    string_vars: dict[str, str] = {}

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
                target = symbol_aliases.get(fn.id, fn.id)
                if fn.id in _PY_PATH_CTORS or target.split(".")[-1] in _PY_PATH_CTORS:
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
                target = symbol_aliases.get(fn.id, fn.id)
                return fn.id == "ZipFile" or target.endswith(".ZipFile")
            if isinstance(fn, ast.Attribute):
                return fn.attr == "ZipFile"
        return False

    def _is_mem_io_expr(expr: ast.AST) -> bool:
        if isinstance(expr, ast.Call):
            fn = expr.func
            if isinstance(fn, ast.Name):
                target = symbol_aliases.get(fn.id, fn.id)
                return fn.id in {"StringIO", "BytesIO"} or target in {
                    "io.StringIO",
                    "io.BytesIO",
                    "_io.StringIO",
                    "_io.BytesIO",
                }
            if isinstance(fn, ast.Attribute):
                return fn.attr in {"StringIO", "BytesIO"}
        return False

    def _record_target_binding(target: ast.AST, value: ast.AST) -> None:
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
                symbol_aliases[name] = "builtins.open"
            elif value.id in symbol_aliases:
                symbol_aliases[name] = symbol_aliases[value.id]
            elif value.id in module_aliases:
                module_aliases[name] = module_aliases[value.id]
        elif isinstance(value, ast.Attribute) and isinstance(value.value, ast.Name):
            mod = module_aliases.get(value.value.id, value.value.id)
            symbol_aliases[name] = f"{mod}.{value.attr}"
        resolved_str = _resolve_constant_string(value, string_vars)
        if resolved_str is not None:
            string_vars[name] = resolved_str

    # Pass 1: validate imports and collect alias / variable bindings.
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".", 1)[0]
                if root_mod in _PY_DENIED_MODULES:
                    return f"disallowed Python import {alias.name!r}"
                bound = alias.asname or root_mod
                module_aliases[bound] = alias.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root_mod = mod.split(".", 1)[0]
            if root_mod in _PY_DENIED_MODULES:
                return f"disallowed Python import from {mod!r}"
            for alias in node.names:
                if alias.name == "*":
                    if root_mod in _PY_DENIED_STAR_IMPORT_MODULES:
                        return f"disallowed wildcard import from {mod!r}"
                    continue
                bound = alias.asname or alias.name
                full = f"{mod}.{alias.name}" if mod else alias.name
                symbol_aliases[bound] = full
                # Immediately reject importing os/shutil/tempfile mutator symbols directly.
                if root_mod in {"os", "posix", "nt"} and (
                    alias.name in _PY_OS_MUTATORS or alias.name.startswith(_PY_OS_MUTATOR_PREFIXES)
                ):
                    return f"disallowed Python import {full!r}"
                if root_mod == "shutil" and alias.name in _PY_SHUTIL_MUTATORS:
                    return f"disallowed Python import {full!r}"
                if root_mod == "tempfile" and alias.name in _PY_TEMPFILE_MUTATORS:
                    return f"disallowed Python import {full!r}"
                if root_mod in {"urllib", "urllib.request"} and alias.name == "urlretrieve":
                    return f"disallowed Python import {full!r}"

    # Collect assignments, context-manager bindings, and Path iterators in source order.
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                _record_target_binding(target, node.value)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            _record_target_binding(node.target, node.value)
        elif isinstance(node, ast.With):
            for item in node.items:
                if item.optional_vars is not None:
                    _record_target_binding(item.optional_vars, item.context_expr)
        elif isinstance(node, ast.For):
            if (
                isinstance(node.target, ast.Name)
                and isinstance(node.iter, ast.Call)
                and isinstance(node.iter.func, ast.Attribute)
                and node.iter.func.attr in {"glob", "rglob", "iterdir"}
                and _is_path_expr(node.iter.func.value)
            ):
                path_vars.add(node.target.id)

    def _resolve_root_module(expr: ast.AST) -> str | None:
        if isinstance(expr, ast.Name):
            return module_aliases.get(expr.id, expr.id)
        if isinstance(expr, ast.Attribute):
            parent = _resolve_root_module(expr.value)
            if parent:
                return f"{parent}.{expr.attr}"
        return None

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
            # Allow read-only f-string queries like ``f"SELECT count(*) FROM {tbl}"``
            # ONLY when the leading literal starts with SELECT/WITH/EXPLAIN/PRAGMA
            # and no literal part or resolvable variable introduces write keywords or ';'.
            first_part = sql_node.values[0]
            if not (isinstance(first_part, ast.Constant) and isinstance(first_part.value, str)):
                return f"dynamic SQL verb in .{method_name}()"
            if not _SQL_READONLY_START_RE.match(first_part.value):
                return f"non-read-only SQL f-string in .{method_name}()"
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
                        if val_err is not None or ";" in val_str:
                            return f"mutating SQL interpolation in .{method_name}()"
            return None

        return f"non-literal SQL query in .{method_name}()"

    # Pass 2: walk every node fail-closed.
    for node in ast.walk(tree):
        # Block subscript mutations on os.environ[...] (reads are still allowed).
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.Delete)):
            targets = node.targets if isinstance(node, (ast.Assign, ast.Delete)) else [node.target]
            for tgt in targets:
                if isinstance(tgt, ast.Subscript):
                    mod_path = _resolve_root_module(tgt.value)
                    if mod_path in {"os.environ", "posix.environ", "nt.environ"}:
                        return "mutating os.environ"

        # Block disallowed reflection / dynamic execution names anywhere.
        if isinstance(node, ast.Name):
            if node.id in _PY_DENIED_BUILTINS:
                return f"disallowed Python builtin {node.id!r}"
            if node.id in _PY_DENIED_DUNDER_ATTRS:
                return f"disallowed Python reflection identifier {node.id!r}"

        # Block disallowed attributes even when bound without immediate call.
        if isinstance(node, ast.Attribute):
            attr = node.attr
            if attr in _PY_DENIED_DUNDER_ATTRS:
                return f"disallowed Python reflection attribute '.{attr}'"
            if attr in _PY_MUTATING_METHODS:
                return f"mutating Python method '.{attr}()'"
            mod_path = _resolve_root_module(node.value)
            if mod_path in {"os", "posix", "nt"} and (
                attr in _PY_OS_MUTATORS or attr.startswith(_PY_OS_MUTATOR_PREFIXES)
            ):
                return f"mutating Python call '{mod_path}.{attr}()'"
            if mod_path == "shutil" and attr in _PY_SHUTIL_MUTATORS:
                return f"mutating Python call 'shutil.{attr}()'"
            if mod_path == "tempfile" and attr in _PY_TEMPFILE_MUTATORS:
                return f"mutating Python call 'tempfile.{attr}()'"
            if mod_path in {"os.environ", "posix.environ", "nt.environ"} and attr in {
                "update",
                "pop",
                "popitem",
                "clear",
                "setdefault",
            }:
                return f"mutating Python call 'os.environ.{attr}()'"

        if not isinstance(node, ast.Call):
            continue

        fn = node.func
        if isinstance(fn, ast.Name):
            raw_name = fn.id
            resolved_sym = symbol_aliases.get(raw_name, raw_name)
            if raw_name in _PY_DENIED_BUILTINS or resolved_sym in _PY_DENIED_BUILTINS:
                return f"disallowed Python call '{raw_name}()'"
            if raw_name == "open" or resolved_sym in {
                "builtins.open",
                "io.open",
                "_io.open",
                "io.FileIO",
                "_io.FileIO",
                "codecs.open",
                "gzip.open",
                "bz2.open",
                "lzma.open",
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
            mod_path = _resolve_root_module(recv)

            # ``.replace()``: allow ``str.replace(old, new)`` / ``dt.replace(hour=0)`` /
            # ``df.replace({...})`` while blocking ``os.replace`` and ``Path.replace``.
            if attr == "replace":
                if mod_path in {"os", "posix", "nt"}:
                    return f"mutating Python call '{mod_path}.replace()'"
                if _is_path_expr(recv):
                    return "mutating Python call 'Path.replace()'"
                has_target_kw = any(kw.arg == "target" for kw in node.keywords)
                if has_target_kw or (
                    len(node.args) == 1
                    and not node.keywords
                    and not isinstance(node.args[0], ast.Dict)
                ):
                    return "mutating Python call '.replace(target)'"

            # ``.write()`` / ``.writelines()``: allow sys.stdout/sys.stderr and in-memory
            # StringIO/BytesIO buffers; deny file/archive/XML/PDF handle writes.
            elif attr in _PY_WRITE_STREAM_METHODS:
                is_std_stream = mod_path in {"sys.stdout", "sys.stderr"}
                is_mem_buf = isinstance(recv, ast.Name) and recv.id in mem_io_vars
                if not (is_std_stream or is_mem_buf):
                    return f"mutating Python call '.{attr}()'"

            # File/archive ``.open()`` methods.
            elif attr == "open":
                if mod_path in {"tarfile", "tarfile.TarFile"}:
                    err = _check_open_call(
                        node, mode_pos_idx=1, is_tarfile=True, label=f"{mod_path}.open"
                    )
                    if err is not None:
                        return err
                elif mod_path in {"shelve", "dbm"}:
                    return f"mutating Python call '{mod_path}.open()'"
                elif mod_path in _PY_PATH_FIRST_OPEN_MODULES or (
                    mod_path and mod_path.split(".", 1)[0] in _PY_PATH_FIRST_OPEN_MODULES
                ):
                    err = _check_open_call(node, mode_pos_idx=1, label=f"{mod_path}.open")
                    if err is not None:
                        return err
                elif isinstance(recv, ast.Name) and recv.id in zipfile_vars:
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

            elif attr in {"ZipFile", "FileIO"}:
                err = _check_open_call(node, mode_pos_idx=1, label=attr)
                if err is not None:
                    return err
            elif attr == "TarFile":
                err = _check_open_call(node, mode_pos_idx=1, is_tarfile=True, label="TarFile")
                if err is not None:
                    return err

            # SQLite / DB execution methods.
            elif attr in {"execute", "executescript", "executemany"}:
                err = _check_sql_call(node, attr)
                if err is not None:
                    return err
            elif attr == "connect" and mod_path == "sqlite3":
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
                mod_path in {"requests", "httpx", "http.client"}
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
            elif attr == "Request" and mod_path in {"urllib.request", "request"}:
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


def _check_git_args(args: Sequence[str]) -> str | None:
    idx = 0
    n = len(args)
    while idx < n:
        tok = args[idx]
        if tok == "--":
            idx += 1
            break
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
    seg_herestrings: list[str],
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
                arg = cmd_tokens[idx].value
                if arg == "--":
                    idx += 1
                    break
                if arg in {"-S", "--split-string"}:
                    if idx + 1 < n:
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

    cmd_word = cmd_tokens[idx].value
    cmd_bin = os.path.basename(cmd_word).lower()
    args = [tok.value for tok in cmd_tokens[idx + 1 :]]

    if cmd_bin == "eval":
        return "shell 'eval' builtin"

    if cmd_bin in _MUTATING_SHELL_BINS:
        return f"mutating shell command {cmd_bin!r}"

    # Python interpreter -> fail-closed AST verification.
    if _PYTHON_BIN_RE.match(cmd_bin):
        p_idx = 0
        code_arg: str | None = None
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
            if a == "-c":
                if p_idx + 1 >= len(args):
                    return "missing argument to python -c"
                code_arg = args[p_idx + 1]
                break
            if a.startswith("-") and not a.startswith("--") and len(a) > 2:
                # Handle bundled short flags like ``-uc`` or attached ``-cprint(1)``.
                c_pos = a.find("c", 1)
                if c_pos != -1:
                    tail = a[c_pos + 1 :]
                    if tail:
                        code_arg = tail
                    elif p_idx + 1 < len(args):
                        code_arg = args[p_idx + 1]
                    else:
                        return "missing argument to python -c"
                    break
            if a == "-m":
                if p_idx + 1 < len(args):
                    module_arg = args[p_idx + 1]
                    module_rest = args[p_idx + 2 :]
                break
            if a in {"-W", "-X"}:
                p_idx += 2
                continue
            if a.startswith("-"):
                p_idx += 1
                continue
            script_path = a
            break

        if code_arg is not None:
            return _inspect_python_code(code_arg)
        if module_arg is not None:
            mod_low = module_arg.lower()
            if mod_low == "pip" or mod_low.startswith("pip."):
                return _check_pip_args(module_rest)
            if mod_low in {
                "venv",
                "ensurepip",
                "compileall",
                "py_compile",
                "http.server",
                "webbrowser",
                "pdb",
                "shutil",
            }:
                return f"mutating python -m module {module_arg!r}"
            if mod_low in {"zipfile", "tarfile"} and any(
                a in {"-c", "--create", "-e", "--extract"} for a in module_rest
            ):
                return f"mutating python -m {module_arg} operation"
            return None
        if seg_heredocs:
            for hd in seg_heredocs:
                err = _inspect_python_code(hd.body)
                if err is not None:
                    return err
            return None
        if seg_herestrings:
            for hs in seg_herestrings:
                err = _inspect_python_code(hs)
                if err is not None:
                    return err
            return None
        if preceded_by_pipe and (script_path is None or script_path == "-"):
            return "piping arbitrary code into python stdin"
        return None

    # Nested shell interpreter -> recurse into -c / heredoc / here-string.
    if cmd_bin in _SHELL_INTERPRETER_BINS:
        s_idx = 0
        shell_code: str | None = None
        while s_idx < len(args):
            a = args[s_idx]
            if a == "--":
                break
            if a == "-c" or (a.startswith("-") and not a.startswith("--") and "c" in a[1:]):
                if s_idx + 1 < len(args):
                    shell_code = args[s_idx + 1]
                break
            if a == "-o":
                s_idx += 2
                continue
            if a.startswith("-"):
                s_idx += 1
                continue
            break
        if shell_code is not None:
            return _inspect_command_write_reason_impl(shell_code, depth + 1)
        if seg_heredocs:
            for hd in seg_heredocs:
                err = _inspect_command_write_reason_impl(hd.body, depth + 1)
                if err is not None:
                    return err
            return None
        if seg_herestrings:
            for hs in seg_herestrings:
                err = _inspect_command_write_reason_impl(hs, depth + 1)
                if err is not None:
                    return err
            return None
        if preceded_by_pipe:
            return f"piping into shell interpreter {cmd_bin!r}"
        return None

    # sed / perl in-place edits.
    if cmd_bin == "sed":
        for a in args:
            if a == "--":
                break
            if a == "-i" or a.startswith(("-i", "--in-place")):
                return "in-place 'sed -i' edit"
            if (
                a.startswith("-")
                and not a.startswith("--")
                and "i" in a[1:]
                and a not in {"-e", "-f"}
            ):
                return "in-place 'sed -i' edit"
        return None

    if cmd_bin == "perl":
        for a in args:
            if a == "--":
                break
            if (
                a == "-i"
                or a.startswith("-i")
                or (a.startswith("-") and not a.startswith("--") and "i" in a[1:])
            ):
                return "in-place 'perl -i' edit"
        return None

    # awk: allow pure reads (``awk '$3 > 5'``), deny ``system(...)`` or file redirection.
    if cmd_bin in {"awk", "gawk", "mawk", "nawk"}:
        a_idx = 0
        prog: str | None = None
        while a_idx < len(args):
            a = args[a_idx]
            if a in {"-i", "--include"} and a_idx + 1 < len(args) and "inplace" in args[a_idx + 1]:
                return "in-place 'gawk -i inplace' edit"
            if a in {"-F", "-v", "-f"}:
                a_idx += 2
                continue
            if a == "-e" and a_idx + 1 < len(args):
                prog = args[a_idx + 1]
                break
            if a.startswith("-"):
                a_idx += 1
                continue
            prog = a
            break
        if prog and _AWK_WRITE_RE.search(prog):
            return "mutating awk program (system() or file output)"
        return None

    # sqlite3 CLI: allow SELECT / read-only PRAGMA, deny SQL write keywords / dot-mutators.
    if cmd_bin in {"sqlite3", "sqlite"}:
        positionals: list[str] = []
        sq_idx = 0
        while sq_idx < len(args):
            a = args[sq_idx]
            if a in {"-cmd", "-init", "-separator", "-newline", "-nullvalue"}:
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
            err = _check_sql_text_readonly(hs, allow_dot_commands=True)
            if err is not None:
                return err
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
        c_idx = 0
        while c_idx < len(args):
            a = args[c_idx]
            if a in {
                "-o",
                "--output",
                "-O",
                "--remote-name",
                "--remote-name-all",
                "-T",
                "--upload-file",
            } or a.startswith(("--output=", "--upload-file=")):
                return f"mutating curl file output ({a})"
            if a in {
                "-d",
                "--data",
                "--data-raw",
                "--data-binary",
                "--data-urlencode",
                "-F",
                "--form",
            } or a.startswith(("--data=", "--form=")):
                return f"mutating curl HTTP write ({a})"
            if a in {"-X", "--request"} and c_idx + 1 < len(args):
                if args[c_idx + 1].upper() not in {"GET", "HEAD", "OPTIONS"}:
                    return f"mutating curl HTTP method {args[c_idx + 1]!r}"
                c_idx += 2
                continue
            if a.startswith("-") and not a.startswith("--") and len(a) > 2:
                # Combined short flags such as ``-sSo`` / ``-ofile`` / ``-O``.
                if "o" in a[1:] or "O" in a[1:] or "T" in a[1:]:
                    return f"mutating curl file output ({a})"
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

    # Step 2: Reject shell command substitution inside *unquoted* heredocs!
    for hd in heredocs:
        if not hd.quoted and _has_unescaped_cmd_sub(hd.body):
            return (
                f"command substitution inside unquoted heredoc <<{hd.delimiter} "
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
    seg_herestrings: list[str] = []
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
                seg_herestrings.append(tokens[idx + 1].value)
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
        found = shutil.which("bash")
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
                    "files)."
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
        proc = await asyncio.create_subprocess_exec(
            shell_bin,
            "-c",
            command,
            cwd=str(cwd),
            env=clean_env,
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
            "modality (`inspection-N (text)` / `inspection-N (image)`) to cite in your JSON "
            "assessment."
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
