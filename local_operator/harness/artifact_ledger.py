"""Deterministic, zero-LLM per-turn execution artifact ledger.

Tracks the primary source files read, files created or modified (both via tool
receipts and via a bounded turn-end workspace/git delta), visual deliverables,
git activity, recent state-changing shell/eval commands, and mutation counts.

WHY THIS EXISTS. A completion verifier that sees only raw trailing tool calls or
explicit ``write``/``edit`` paths misses:

* primary source documents read earlier in the turn (``.csv``, ``.xlsx``,
  ``.pdf``, ``.docx``, ``.json``) that deliverables must be cross-checked against;
* deliverables written outside ``write``/``edit`` (via ``bash``, ``eval``, GUI
  applications, or browser downloads);
* git commits, pushed refs, and dirty tracked/untracked files;
* visual deliverables that require visual inspection rather than text-only reads.

Pure stdlib + :mod:`local_operator.redaction_shapes` (which is itself stdlib-only):
zero LLM tokens, negligible per-tool-call overhead, and strictly bounded turn-end
filesystem/git delta scans.
"""

from __future__ import annotations

import os
import re
import subprocess
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from local_operator.redaction_shapes import scrub_secrets

#: Maximum unique source files retained in the manifest.
MAX_SOURCE_FILES_READ = 16
#: Maximum unique mutated files rendered in the manifest.
MAX_MUTATED_FILES = 24
#: Maximum state-changing commands retained (newest kept).
MAX_MUTATING_COMMANDS = 8
#: Maximum characters per rendered mutating-command summary.
MAX_COMMAND_SUMMARY_CHARS = 160
#: Internal cap for stored command text prior to render-time secret scrubbing
#: and truncation to :data:`MAX_COMMAND_SUMMARY_CHARS`, ensuring runtime secrets
#: that straddle character 160 are always scrubbed whole before truncation.
_MAX_STORED_COMMAND_CHARS = 4_096
#: Maximum dirty git files listed under Git activity.
MAX_GIT_DIRTY_FILES = 15
#: Maximum git commits listed since turn start.
MAX_GIT_COMMITS = 10
#: Default manifest character ceiling (~650 tokens).
DEFAULT_MANIFEST_MAX_CHARS = 3_000
#: Default turn-end workspace scan budgets.
DEFAULT_SCAN_BUDGET_MS = 200.0
DEFAULT_SCAN_MAX_DENTRIES = 2_000
DEFAULT_GIT_TIMEOUT_S = 2.0

#: Primary data and source extensions prioritized in ``source_files_read`` so the
#: verifier always retains primary inputs even after many exploratory reads.
PRIMARY_SOURCE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".csv",
        ".tsv",
        ".xlsx",
        ".xls",
        ".docx",
        ".doc",
        ".pdf",
        ".json",
        ".yaml",
        ".yml",
        ".md",
        ".txt",
        ".ics",
        ".xml",
        ".sql",
        ".py",
    }
)

#: Deliverable extensions that can be visually inspected via ``render_preview``
#: or ``image_path``.
VISUAL_DELIVERABLE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".gif",
        ".bmp",
        ".svg",
        ".pdf",
        ".pptx",
        ".ppt",
        ".docx",
        ".doc",
        ".xlsx",
        ".xls",
        ".odp",
        ".odt",
        ".ods",
        ".html",
        ".htm",
    }
)

#: Heavy or non-deliverable directory names skipped during bounded workspace scans.
SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        "node_modules",
        ".venv",
        "__pycache__",
        ".cache",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
    }
)

#: Sensitive basenames and suffixes excluded from manifest path listings so the
#: ledger never directs a verifier toward local credential files.
_SENSITIVE_BASENAMES: frozenset[str] = frozenset(
    {
        ".env",
        "credentials",
        "credentials.env",
        "credentials.json",
        "credentials.yml",
        "credentials.yaml",
        "credentials.ini",
        "auth.json",
        "auth_store.sqlite",
        "auth_store.sqlite-wal",
        "auth_store.sqlite-shm",
        "secrets.db",
        "secrets.db-wal",
        "secrets.db-shm",
        "secrets.enc",
        "secrets.json",
        "secrets.yml",
        "secrets.yaml",
        ".netrc",
        ".npmrc",
        ".pypirc",
        ".htpasswd",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "id_dsa",
        "authorized_keys",
        "shadow",
    }
)
_SENSITIVE_SUFFIXES: frozenset[str] = frozenset(
    {".pem", ".key", ".p12", ".pfx", ".jks", ".keystore", ".kdbx", ".ovpn"}
)
_BENIGN_ENV_SUFFIXES: tuple[str, ...] = (".example", ".sample", ".template", ".dist")
_SERVICE_ACCOUNT_RE = re.compile(r"(?:^|[_.\-])service[_.\-]?account.*\.json$", re.IGNORECASE)

#: Tool categories used to classify reads vs. state-changing mutations.
_READ_SOURCE_TOOLS: frozenset[str] = frozenset({"read", "read_file", "grep", "view_file"})
_EXPLICIT_MUTATION_TOOLS: frozenset[str] = frozenset(
    {
        "write",
        "write_file",
        "edit",
        "edit_file",
        "generate_image",
        "apply_patch",
        "notebook_edit",
        "delete",
        "delete_file",
        "move",
        "move_file",
    }
)
_PURE_READ_TOOLS: frozenset[str] = frozenset(
    {
        "read",
        "read_file",
        "view_file",
        "grep",
        "glob",
        "todo",
        "list",
        "list_dir",
        "ls",
        "find",
        "search",
        "fetch",
        "web_search",
        "web_fetch",
        "web_read",
        "ask",
        "wait",
        "jobs",
        "mcp__catalog_search",
        "mcp__catalog_fetch",
        "mcp__desktop_ui_tree",
        "mcp__desktop_inspect_region",
        "mcp__desktop_screenshot",
        "mcp__desktop_ask_user",
    }
)
_READ_ONLY_BROWSER_ACTIONS: frozenset[str] = frozenset(
    {
        "screenshot",
        "snapshot",
        "get",
        "read",
        "list",
        "tabs",
        "url",
        "title",
        "console",
        "network",
        "inspect",
        "status",
    }
)

#: Shell commands that are strictly read-only when used without redirection or
#: mutating subcommands.
_READ_ONLY_SHELL_BINS: frozenset[str] = frozenset(
    {
        "ls",
        "dir",
        "cat",
        "head",
        "tail",
        "wc",
        "pwd",
        "which",
        "type",
        "whoami",
        "id",
        "uname",
        "date",
        "stat",
        "file",
        "du",
        "df",
        "readlink",
        "realpath",
        "basename",
        "dirname",
        "grep",
        "egrep",
        "fgrep",
        "rg",
        "ag",
        "cut",
        "sort",
        "uniq",
        "tr",
        "diff",
        "cmp",
        "comm",
        "md5sum",
        "sha256sum",
        "shasum",
        "cksum",
        "ps",
        "env",
        "printenv",
        "echo",
        "printf",
        "true",
        "false",
        "test",
        "[",
        "pdftotext",
        "pdfinfo",
        "jq",
        "tree",
        "nl",
        "strings",
        "xxd",
        "hexdump",
        "od",
    }
)
_READ_ONLY_GIT_SUBCOMMANDS: frozenset[str] = frozenset(
    {
        "status",
        "log",
        "diff",
        "show",
        "branch",
        "tag",
        "rev-parse",
        "rev-list",
        "ls-files",
        "ls-tree",
        "describe",
        "blame",
        "shortlog",
        "grep",
        "remote",
    }
)
_SHELL_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
_FIND_MUTATING_FLAGS: frozenset[str] = frozenset({"-delete", "-exec", "-execdir", "-ok", "-okdir"})
_GIT_REMOTE_MUTATING_SUBS: frozenset[str] = frozenset(
    {"add", "remove", "rm", "rename", "set-url", "prune", "set-head", "set-branches", "update"}
)
_AWK_BINS: frozenset[str] = frozenset({"awk", "gawk", "mawk", "nawk"})
_AWK_VALUE_FLAGS: frozenset[str] = frozenset(
    {"-F", "-v", "-W", "-b", "-e", "-f", "-i", "-l", "--field-separator", "--assign", "--source"}
)
_AWK_PRINT_RE = re.compile(r"\b(?:print|printf)\b")
_AWK_SYSTEM_RE = re.compile(r"\bsystem\s*\(")
_BENIGN_REDIRECT_TARGETS: frozenset[str] = frozenset({"/dev/null", "/dev/stdout", "/dev/stderr"})
_SHELL_SEGMENT_OPS: frozenset[str] = frozenset({";", "&", "&&", "|", "||", "|&"})
_SHELL_REDIRECT_OPS: frozenset[str] = frozenset({">", ">>", ">|", "&>", ">&", "<>"})
_GIT_BRANCH_MUTATING_FLAGS: frozenset[str] = frozenset(
    {
        "-d",
        "-D",
        "--delete",
        "-m",
        "-M",
        "--move",
        "-c",
        "-C",
        "--copy",
        "-f",
        "--force",
        "-u",
        "--set-upstream-to",
        "--unset-upstream",
        "--edit-description",
        "--create-reflog",
        "-t",
        "--track",
        "--no-track",
    }
)
_GIT_BRANCH_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "--contains",
        "--no-contains",
        "--merged",
        "--no-merged",
        "--points-at",
        "--sort",
        "--format",
        "--color",
        "--column",
        "--abbrev",
    }
)
_GIT_TAG_MUTATING_FLAGS: frozenset[str] = frozenset(
    {
        "-a",
        "--annotate",
        "-s",
        "--sign",
        "-u",
        "--local-user",
        "-d",
        "--delete",
        "-f",
        "--force",
        "-m",
        "--message",
        "-F",
        "--file",
        "--cleanup",
    }
)
_GIT_TAG_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "--contains",
        "--no-contains",
        "--merged",
        "--no-merged",
        "--points-at",
        "--sort",
        "--format",
        "--color",
        "--column",
        "-n",
    }
)

#: Eval mutation indicators: file writes, saves, subprocess/shell calls, network
#: mutations, or SQL writes.
_EVAL_MUTATING_RE = re.compile(
    r"""
    \bopen\s*\(\s*[^,()]+,\s*(?:mode\s*=\s*)?[rbt]?['"][rbtU]*[wax+]
    | \bmode\s*=\s*['"][rbtU]*[wax+]
    | \.(?:write_text|write_bytes|write|writelines|save|savefig|to_csv|to_excel|to_parquet
           |to_json|to_html|to_markdown|to_pickle|to_sql|unlink|rmdir|touch|mkdir|rename
           |replace|dump|commit|execute|executemany|executescript)\s*\(
    | \b(?:os\.(?:remove|unlink|rename|replace|rmdir|removedirs|makedirs|mkdir|chmod|chown
                  |kill|system|popen)
           |shutil\.(?:rmtree|move|copy\w*)
           |subprocess\.(?:run|Popen|call|check_call|check_output)
           |requests\.(?:post|put|patch|delete)
           |httpx\.(?:post|put|patch|delete))\b
    """,
    re.X,
)

#: Exit status extraction patterns from bash/eval tool result text.
_EXIT_CODE_RE = re.compile(
    r"(?:\bexit[_\s-]?code\s*[:=]\s*(-?\d+)\b|\bexited\s+with\s+(?:status|code)\s+(-?\d+)\b"
    r"|\breturncode\s*[:=]\s*(-?\d+)\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class MutatingCommandEntry:
    """One recorded state-changing shell or eval invocation."""

    tool: str
    summary: str
    exit_status: str


@dataclass(frozen=True)
class _StoredCommandEntry:
    """Internal pre-truncation command record so render-time secrets scrub whole."""

    tool: str
    raw_summary: str
    exit_status: str


@dataclass(frozen=True)
class GitActivitySnapshot:
    """Bounded git repository status captured at turn end."""

    branch: str | None = None
    commits: tuple[str, ...] = ()
    dirty_files: tuple[str, ...] = ()
    pushed_refs: tuple[str, ...] = ()

    @property
    def has_activity(self) -> bool:
        return bool(self.branch or self.commits or self.dirty_files or self.pushed_refs)


@dataclass(frozen=True)
class WorkspaceDelta:
    """Result of :meth:`ExecutionArtifactLedger.snapshot_workspace_delta`."""

    discovered_files: tuple[str, ...] = ()
    git: GitActivitySnapshot | None = None
    visual_deliverables: tuple[str, ...] = ()
    scanned_dentries: int = 0
    truncated: bool = False
    elapsed_ms: float = 0.0


def _collapse_ws(text: str) -> str:
    return " ".join(text.replace("\r", " ").replace("\n", " ").split())


def _truncate_command_summary(text: str, limit: int = MAX_COMMAND_SUMMARY_CHARS) -> str:
    if len(text) <= limit:
        return text
    if limit <= 3:
        return text[:limit]
    cut = limit - 3
    marker = "[redacted]"
    marker_start = text.rfind(marker, 0, cut)
    if marker_start != -1 and marker_start + len(marker) > cut:
        # Avoid slicing a ``[redacted]`` marker in half (e.g. ``[reda...``).
        cut = marker_start
    return text[:cut].rstrip() + "..."


def _is_sensitive_path(raw: str) -> bool:
    """Return True when ``raw`` names a credential, key, or secret store file."""
    cleaned = raw.strip().strip("\"'")
    if not cleaned:
        return True
    posix = cleaned.replace("\\", "/")
    parts = [p for p in posix.split("/") if p and p != "."]
    if not parts:
        return True
    lowered_parts = [p.lower() for p in parts]
    base = lowered_parts[-1]

    if base in _SENSITIVE_BASENAMES:
        return True
    if base.startswith(".env.") and not any(base.endswith(sfx) for sfx in _BENIGN_ENV_SUFFIXES):
        return True
    if any(base.endswith(sfx) for sfx in _SENSITIVE_SUFFIXES):
        return True
    if base.startswith(("id_rsa.", "id_ed25519.", "id_ecdsa.", "id_dsa.")):
        return True
    if _SERVICE_ACCOUNT_RE.search(base):
        return True
    if ".ssh" in lowered_parts or ".gnupg" in lowered_parts:
        return True
    if ".aws" in lowered_parts and base in {"credentials", "config"}:
        return True
    if lowered_parts[:2] == ["etc", "shadow"]:
        return True
    return False


def _is_trash_dir(path: Path) -> bool:
    parts = path.parts
    if len(parts) >= 3 and parts[-3:] == (".local", "share", "Trash"):
        return True
    return False


def _has_skipped_path_segment(raw_path: str) -> bool:
    """Return True if ``raw_path`` lives inside an excluded cache/vendor/trash dir."""
    parts = [p for p in raw_path.replace("\\", "/").split("/") if p and p != "."]
    if any(part in SKIP_DIR_NAMES for part in parts):
        return True
    for idx in range(len(parts) - 2):
        if parts[idx : idx + 3] == [".local", "share", "Trash"]:
            return True
    return False


def _is_visual_path(path_str: str) -> bool:
    return Path(path_str).suffix.lower() in VISUAL_DELIVERABLE_EXTENSIONS


def _is_primary_source_path(path_str: str) -> bool:
    return Path(path_str).suffix.lower() in PRIMARY_SOURCE_EXTENSIONS


def _is_sensitive_candidate(raw_path: str, cwd: Path | None) -> bool:
    """Return True if ``raw_path`` or its symlink/resolved target is sensitive.

    Defends against symlinked workspace paths (e.g. ``notes.txt -> ../.env`` or
    a directory symlink pointing into ``~/.ssh``) leaking into ``source_files_read``,
    ``mutated_files``, or ``git.dirty_files``.
    """
    if _is_sensitive_path(raw_path):
        return True
    cleaned = raw_path.strip().strip("\"'")
    if not cleaned:
        return True
    try:
        expanded = Path(cleaned).expanduser()
    except (OSError, RuntimeError, ValueError):
        return False
    candidate = (
        expanded if expanded.is_absolute() else ((cwd / expanded) if cwd is not None else expanded)
    )
    try:
        if candidate.is_symlink():
            link_target = os.readlink(candidate)
            if _is_sensitive_path(link_target):
                return True
            target_path = Path(link_target)
            joined_target = (
                target_path if target_path.is_absolute() else (candidate.parent / target_path)
            )
            if _is_sensitive_path(os.path.normpath(str(joined_target))):
                return True
    except OSError:
        # Unreadable/broken symlink check failed; fail closed on the link.
        return True
    try:
        real_str = os.path.realpath(str(candidate))
        if real_str and _is_sensitive_path(real_str):
            return True
    except OSError:
        return True
    return False


def _normalize_path_str(raw: str, cwd: Path | None) -> str:
    """Normalize a path string consistently relative to ``cwd`` when under it.

    Resolves directory symlinks (such as macOS ``/var`` -> ``/private/var``) on
    both ``cwd`` and the candidate's parent directory so absolute and relative
    references to the same file deduplicate cleanly without collapsing leaf
    file symlinks.
    """
    collapsed = _collapse_ws(raw)
    if not collapsed:
        return ""
    try:
        expanded = Path(collapsed).expanduser()
    except (OSError, RuntimeError, ValueError):
        return collapsed
    if cwd is not None:
        try:
            resolved_cwd = Path(os.path.realpath(str(cwd)))
            candidate = expanded if expanded.is_absolute() else (resolved_cwd / expanded)
            norm_candidate = Path(os.path.normpath(str(candidate)))
            if norm_candidate.name:
                real_parent = Path(os.path.realpath(str(norm_candidate.parent)))
                resolved_candidate = real_parent / norm_candidate.name
            else:
                resolved_candidate = Path(os.path.realpath(str(norm_candidate)))
            try:
                rel = resolved_candidate.relative_to(resolved_cwd)
                rel_str = rel.as_posix()
                if rel_str and rel_str != ".":
                    return rel_str
            except ValueError:
                return resolved_candidate.as_posix()
        except OSError:
            pass
    return expanded.as_posix()


def _has_command_substitution(command: str) -> bool:
    """Return True if ``command`` has ``$(...)`` or backticks outside single quotes."""
    in_single = False
    in_double = False
    idx = 0
    length = len(command)
    while idx < length:
        ch = command[idx]
        if in_single:
            if ch == "'":
                in_single = False
            idx += 1
            continue
        if ch == "\\":
            idx += 2
            continue
        if ch == "'" and not in_double:
            in_single = True
            idx += 1
            continue
        if ch == '"':
            in_double = not in_double
            idx += 1
            continue
        if ch == "`":
            return True
        if ch == "$" and idx + 1 < length and command[idx + 1] == "(":
            return True
        idx += 1
    return False


@dataclass(frozen=True)
class _ShellToken:
    value: str
    is_op: bool = False
    adjacent_prev: bool = False


def _tokenize_shell(command: str) -> list[_ShellToken]:
    """Quote-aware POSIX shell tokenizer preserving unquoted operators.

    Raises ``ValueError`` on unterminated quotes or trailing escapes.
    """
    tokens: list[_ShellToken] = []
    idx = 0
    length = len(command)
    two_char_ops = ("&&", "||", "|&", ">>", ">&", "&>", ">|", "<<", "<>")
    one_char_ops = frozenset({";", "&", "|", ">", "<"})
    prev_was_space = True

    while idx < length:
        ch = command[idx]
        if ch in " \t\r\n":
            prev_was_space = True
            idx += 1
            continue
        if ch == "#":
            # Unquoted comment runs to end of line.
            while idx < length and command[idx] != "\n":
                idx += 1
            prev_was_space = True
            continue
        # Unquoted operators.
        if idx + 1 < length and command[idx : idx + 2] in two_char_ops:
            tokens.append(
                _ShellToken(command[idx : idx + 2], is_op=True, adjacent_prev=not prev_was_space)
            )
            idx += 2
            prev_was_space = False
            continue
        if ch in one_char_ops:
            tokens.append(_ShellToken(ch, is_op=True, adjacent_prev=not prev_was_space))
            idx += 1
            prev_was_space = False
            continue

        # Word token (may combine unquoted, single-quoted, and double-quoted runs).
        adjacent_prev = not prev_was_space
        buf: list[str] = []
        while idx < length:
            c = command[idx]
            if c in " \t\r\n" or c in one_char_ops:
                break
            if c == "'":
                idx += 1
                start = idx
                while idx < length and command[idx] != "'":
                    idx += 1
                if idx >= length:
                    raise ValueError("unterminated single quote")
                buf.append(command[start:idx])
                idx += 1
            elif c == '"':
                idx += 1
                while idx < length and command[idx] != '"':
                    if command[idx] == "\\" and idx + 1 < length:
                        nxt = command[idx + 1]
                        if nxt in ('"', "\\", "$", "`", "\n"):
                            buf.append(nxt)
                        else:
                            buf.append("\\" + nxt)
                        idx += 2
                    else:
                        buf.append(command[idx])
                        idx += 1
                if idx >= length:
                    raise ValueError("unterminated double quote")
                idx += 1
            elif c == "\\":
                if idx + 1 >= length:
                    raise ValueError("trailing escape")
                buf.append(command[idx + 1])
                idx += 2
            else:
                buf.append(c)
                idx += 1
        tokens.append(_ShellToken("".join(buf), is_op=False, adjacent_prev=adjacent_prev))
        prev_was_space = False
    return tokens


def _split_shell_segments(tokens: Sequence[_ShellToken]) -> list[list[_ShellToken]]:
    """Split tokenized shell input on unquoted ``;``, ``&``, ``&&``, ``|``, ``||``, ``|&``."""
    segments: list[list[_ShellToken]] = []
    current: list[_ShellToken] = []
    for tok in tokens:
        if tok.is_op and tok.value in _SHELL_SEGMENT_OPS:
            if current:
                segments.append(current)
                current = []
        else:
            current.append(tok)
    if current:
        segments.append(current)
    return segments


def _extract_segment_words_and_check_redirects(
    segment: Sequence[_ShellToken],
) -> tuple[list[str], bool]:
    """Return ``(command_words, has_mutating_redirect)`` for one command segment."""
    words: list[str] = []
    idx = 0
    length = len(segment)
    while idx < length:
        tok = segment[idx]
        if tok.is_op and tok.value in _SHELL_REDIRECT_OPS:
            # Drop an immediately preceding bare fd digit (e.g. ``2`` in ``2>/dev/null``).
            if tok.adjacent_prev and words and words[-1].isdigit():
                words.pop()
            if idx + 1 >= length or segment[idx + 1].is_op:
                return words, True
            target = segment[idx + 1].value
            if tok.value == ">&":
                if target not in {"0", "1", "2", "-"} and target not in _BENIGN_REDIRECT_TARGETS:
                    return words, True
            elif target not in _BENIGN_REDIRECT_TARGETS:
                return words, True
            idx += 2
            continue
        if tok.is_op and tok.value in {"<", "<<"}:
            # Input redirection / heredoc is read-only; drop optional fd prefix & target.
            if tok.adjacent_prev and words and words[-1].isdigit():
                words.pop()
            idx += 2 if idx + 1 < length else 1
            continue
        words.append(tok.value)
        idx += 1
    return words, False


def _is_mutating_awk_program(program: str) -> bool:
    """Return True if an ``awk`` program writes files, pipes output, or runs ``system()``."""
    # Replace double-quoted strings with empty quotes and strip ``#`` comments so
    # literal text cannot mask or forge syntax.
    cleaned_chars: list[str] = []
    idx = 0
    length = len(program)
    in_double = False
    while idx < length:
        ch = program[idx]
        if in_double:
            if ch == "\\" and idx + 1 < length:
                idx += 2
                continue
            if ch == '"':
                in_double = False
                cleaned_chars.append('"')
            idx += 1
            continue
        if ch == '"':
            in_double = True
            cleaned_chars.append('"')
            idx += 1
            continue
        if ch == "#":
            while idx < length and program[idx] != "\n":
                idx += 1
            continue
        cleaned_chars.append(ch)
        idx += 1
    cleaned = "".join(cleaned_chars)

    if _AWK_SYSTEM_RE.search(cleaned) is not None:
        return True
    if ">>" in cleaned or "|&" in cleaned:
        return True
    for match in _AWK_PRINT_RE.finditer(cleaned):
        pos = match.end()
        depth = 0
        while pos < len(cleaned):
            ch = cleaned[pos]
            if ch == "(":
                depth += 1
            elif ch == ")":
                if depth > 0:
                    depth -= 1
            elif depth == 0:
                if ch in ";}\n":
                    break
                if ch == ">":
                    return True
                if ch == "|":
                    # Single ``|`` is output pipe; ``||`` is logical OR.
                    if pos + 1 < len(cleaned) and cleaned[pos + 1] == "|":
                        pos += 2
                        continue
                    return True
            pos += 1
    return False


def _is_mutating_awk_invocation(args: Sequence[str]) -> bool:
    """Classify an ``awk``/``gawk``/``mawk``/``nawk`` command's argument list."""
    programs: list[str] = []
    idx = 0
    saw_source_flag = False
    while idx < len(args):
        tok = args[idx]
        if tok == "--":
            idx += 1
            if not saw_source_flag and idx < len(args):
                programs.append(args[idx])
            break
        if tok in {"-i", "--inplace"} or tok.startswith("-i") or tok.startswith("--inplace"):
            return True
        if tok in {"-f", "--file"} or tok.startswith("-f") or tok.startswith("--file="):
            # External script file contents are unknown; conservatively mutating.
            return True
        if tok in {"-e", "--source"}:
            saw_source_flag = True
            if idx + 1 < len(args):
                programs.append(args[idx + 1])
            idx += 2
            continue
        if tok.startswith("--source="):
            saw_source_flag = True
            programs.append(tok.split("=", 1)[1])
            idx += 1
            continue
        if tok in _AWK_VALUE_FLAGS:
            idx += 2
            continue
        if tok.startswith("-"):
            idx += 1
            continue
        if not saw_source_flag:
            programs.append(tok)
            saw_source_flag = True
        idx += 1
    return any(_is_mutating_awk_program(prog) for prog in programs)


def _is_mutating_git_branch(sub_args: Sequence[str]) -> bool:
    """Return False only for pure listing/querying ``git branch`` invocations."""
    list_mode = False
    positional: list[str] = []
    idx = 0
    while idx < len(sub_args):
        tok = sub_args[idx]
        if tok == "--":
            positional.extend(sub_args[idx + 1 :])
            break
        if tok in {"-l", "--list"}:
            list_mode = True
            idx += 1
            continue
        if tok in _GIT_BRANCH_MUTATING_FLAGS or any(
            tok.startswith(f"{flag}=") for flag in ("--set-upstream-to", "--delete", "--move")
        ):
            return True
        if tok in _GIT_BRANCH_VALUE_FLAGS:
            idx += 2
            continue
        if tok.startswith("-"):
            # Combined short flags such as ``-df`` or ``-m`` mutate.
            if not tok.startswith("--") and any(ch in tok[1:] for ch in "dDmMcCfut"):
                return True
            idx += 1
            continue
        positional.append(tok)
        idx += 1
    if positional and not list_mode:
        return True
    return False


def _is_mutating_git_tag(sub_args: Sequence[str]) -> bool:
    """Return False only for pure listing/verifying ``git tag`` invocations."""
    read_mode = False
    positional: list[str] = []
    idx = 0
    while idx < len(sub_args):
        tok = sub_args[idx]
        if tok == "--":
            positional.extend(sub_args[idx + 1 :])
            break
        if tok in {"-l", "--list", "-v", "--verify"}:
            read_mode = True
            idx += 1
            continue
        if tok in _GIT_TAG_MUTATING_FLAGS or any(
            tok.startswith(f"{flag}=")
            for flag in ("--message", "--file", "--local-user", "--cleanup")
        ):
            return True
        if tok in _GIT_TAG_VALUE_FLAGS:
            idx += 2
            continue
        if tok.startswith("-"):
            if not tok.startswith("--") and any(ch in tok[1:] for ch in "asudfmF"):
                return True
            idx += 1
            continue
        positional.append(tok)
        idx += 1
    if positional and not read_mode:
        return True
    return False


def _git_subcommand_and_args(args: Sequence[str]) -> tuple[str | None, list[str]]:
    """Extract ``(subcommand, sub_args)`` skipping global git flags like ``-C <dir>``."""
    takes_value = {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--config-env"}
    idx = 0
    while idx < len(args):
        tok = args[idx]
        if tok in takes_value:
            idx += 2
            continue
        if tok.startswith("-"):
            idx += 1
            continue
        return tok.lower(), list(args[idx + 1 :])
    return None, []


def _is_mutating_shell_command(command: str) -> bool:
    """Conservatively classify whether a shell command may mutate state."""
    stripped = command.strip()
    if not stripped:
        return False
    if _has_command_substitution(stripped):
        return True
    try:
        tokens = _tokenize_shell(stripped)
    except ValueError:
        return True
    segments = _split_shell_segments(tokens)
    if not segments:
        return False
    for segment in segments:
        words, has_mutating_redirect = _extract_segment_words_and_check_redirects(segment)
        if has_mutating_redirect:
            return True
        idx = 0
        while idx < len(words) and _SHELL_ENV_ASSIGN_RE.match(words[idx]):
            idx += 1
        if idx >= len(words):
            continue
        cmd = os.path.basename(words[idx]).lower()
        rest = words[idx + 1 :]
        if cmd in _READ_ONLY_SHELL_BINS:
            continue
        if cmd in _AWK_BINS:
            if _is_mutating_awk_invocation(rest):
                return True
            continue
        if cmd == "find":
            if any(tok in _FIND_MUTATING_FLAGS for tok in rest):
                return True
            continue
        if cmd == "sed":
            if any(tok == "-i" or tok.startswith("-i") or tok == "--in-place" for tok in rest):
                return True
            continue
        if cmd == "git":
            sub, sub_args = _git_subcommand_and_args(rest)
            if sub not in _READ_ONLY_GIT_SUBCOMMANDS:
                return True
            if sub == "branch" and _is_mutating_git_branch(sub_args):
                return True
            if sub == "tag" and _is_mutating_git_tag(sub_args):
                return True
            if sub == "remote" and any(tok in _GIT_REMOTE_MUTATING_SUBS for tok in sub_args):
                return True
            continue
        return True
    return False


def _extract_git_push_refs(command: str, secrets: Sequence[str] = ()) -> list[str]:
    """Parse pushed remote/refspecs from ``git push`` invocations in ``command``."""
    pushed: list[str] = []
    try:
        tokens = _tokenize_shell(command)
    except ValueError:
        return pushed
    takes_value = {
        "-o",
        "--push-option",
        "--receive-pack",
        "--exec",
        "--repo",
        "--force-with-lease",
        "-C",
        "-c",
        "--git-dir",
        "--work-tree",
    }
    for segment in _split_shell_segments(tokens):
        words, _ = _extract_segment_words_and_check_redirects(segment)
        idx = 0
        while idx < len(words) and _SHELL_ENV_ASSIGN_RE.match(words[idx]):
            idx += 1
        if idx >= len(words) or os.path.basename(words[idx]).lower() != "git":
            continue
        sub, push_args = _git_subcommand_and_args(words[idx + 1 :])
        if sub != "push":
            continue
        positional: list[str] = []
        flags: list[str] = []
        pidx = 0
        while pidx < len(push_args):
            tok = push_args[pidx]
            if tok == "--":
                positional.extend(push_args[pidx + 1 :])
                break
            if tok in takes_value:
                pidx += 2
                continue
            if tok.startswith("-"):
                if tok in {"--tags", "--all", "--mirror", "--delete", "-d"}:
                    flags.append(tok)
                pidx += 1
                continue
            positional.append(tok)
            pidx += 1
        if positional:
            ref_desc = " ".join(positional[:3])
            if flags:
                ref_desc = f"{ref_desc} ({' '.join(flags)})"
        elif flags:
            ref_desc = f"(default remote) {' '.join(flags)}"
        else:
            ref_desc = "(default remote/branch)"
        scrubbed = scrub_secrets(_collapse_ws(ref_desc), secrets).strip()
        if scrubbed:
            pushed.append(scrubbed)
    return pushed


def _is_mutating_eval_code(code: str) -> bool:
    """Return True when ``eval`` code shows state-changing operations."""
    stripped = code.strip()
    if not stripped:
        return False
    return _EVAL_MUTATING_RE.search(stripped) is not None


def _extract_exit_status(result_text: str, is_error: bool) -> str:
    match = _EXIT_CODE_RE.search(result_text or "")
    if match is not None:
        code = next((group for group in match.groups() if group is not None), None)
        if code is not None:
            return code
    return "error" if is_error else "0"


def _find_git_root(cwd: Path) -> Path | None:
    """Locate enclosing ``.git`` without spawning any subprocess."""
    try:
        current = cwd.resolve()
    except OSError:
        return None
    for parent in (current, *current.parents):
        if (parent / ".git").exists():
            return parent
    return None


def _run_git(cwd: Path, args: Sequence[str], *, timeout_s: float) -> str | None:
    """Run one bounded, non-interactive git read command, returning stdout or None."""
    if timeout_s <= 0.05:
        return None
    env = {
        key: val
        for key, val in os.environ.items()
        if key in {"PATH", "HOME", "USER", "LANG", "LC_ALL", "TZ", "TMPDIR"}
    }
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_ASKPASS"] = "/bin/false"
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.decode("utf-8", errors="replace")


def _parse_git_status_porcelain_z(raw: str) -> list[str]:
    """Parse ``git status --porcelain -z`` into clean workspace-relative paths."""
    paths: list[str] = []
    tokens = raw.split("\0")
    idx = 0
    while idx < len(tokens):
        entry = tokens[idx]
        idx += 1
        if len(entry) < 4:
            continue
        status = entry[:2]
        path_str = entry[3:]
        # Renames/copies emit ``XY new\0old\0``; consume the old path token.
        if "R" in status or "C" in status:
            if idx < len(tokens):
                idx += 1
        cleaned = path_str.strip()
        if cleaned:
            paths.append(cleaned)
    return paths


class ExecutionArtifactLedger:
    """Per-turn deterministic tracker of reads, mutations, git state, and commands."""

    def __init__(
        self,
        *,
        cwd: Path | str | None = None,
        secrets: Sequence[str] = (),
    ) -> None:
        self._cwd: Path | None = Path(cwd) if cwd is not None else None
        self._secrets: tuple[str, ...] = tuple(secrets)
        # Preserve recency via insertion-ordered dicts (pop + reinsert on reuse).
        self._primary_source_reads: dict[str, None] = {}
        self._other_source_reads: dict[str, None] = {}
        self._mutated_files: dict[str, None] = {}
        self._mutating_commands: deque[_StoredCommandEntry] = deque(maxlen=MAX_MUTATING_COMMANDS)
        self._git_pushed_refs: dict[str, None] = {}
        self._git_activity: GitActivitySnapshot | None = None
        self._mutation_count: int = 0
        self._gui_tool_calls: int = 0
        self._gui_mutation_count: int = 0

    @property
    def mutation_count(self) -> int:
        return self._mutation_count

    @property
    def gui_tool_calls(self) -> int:
        """Total desktop/GUI/browser tool executions observed in this turn."""
        return self._gui_tool_calls

    @property
    def gui_mutation_count(self) -> int:
        """State-changing desktop/GUI/browser tool executions observed in this turn."""
        return self._gui_mutation_count

    @property
    def source_files_read(self) -> tuple[str, ...]:
        """Top 16 unique non-sensitive source files read, primary formats first."""
        primary = list(self._primary_source_reads.keys())[-MAX_SOURCE_FILES_READ:]
        remaining = MAX_SOURCE_FILES_READ - len(primary)
        if remaining <= 0:
            return tuple(primary)
        others = list(self._other_source_reads.keys())[-remaining:]
        return tuple(primary + others)

    @property
    def mutated_files(self) -> tuple[str, ...]:
        return tuple(self._mutated_files.keys())

    @property
    def visual_deliverables(self) -> tuple[str, ...]:
        return tuple(path for path in self._mutated_files if _is_visual_path(path))

    @property
    def mutating_commands(self) -> tuple[MutatingCommandEntry, ...]:
        return tuple(
            MutatingCommandEntry(
                tool=entry.tool,
                summary=_truncate_command_summary(
                    scrub_secrets(entry.raw_summary, self._secrets),
                    MAX_COMMAND_SUMMARY_CHARS,
                ),
                exit_status=entry.exit_status,
            )
            for entry in self._mutating_commands
        )

    @property
    def git_pushed_refs(self) -> tuple[str, ...]:
        return tuple(self._git_pushed_refs.keys())

    @property
    def git_activity(self) -> GitActivitySnapshot | None:
        return self._git_activity

    def _add_source_read(self, raw_path: Any, *, require_file_like: bool = False) -> None:
        if not isinstance(raw_path, str) or not raw_path.strip():
            return
        if _is_sensitive_candidate(raw_path, self._cwd):
            return
        normalized = _normalize_path_str(raw_path, self._cwd)
        if not normalized or _is_sensitive_candidate(normalized, self._cwd):
            return
        if require_file_like and not Path(normalized).suffix:
            return
        cleaned = scrub_secrets(normalized, self._secrets).strip()
        if not cleaned:
            return
        if _is_primary_source_path(cleaned):
            self._primary_source_reads.pop(cleaned, None)
            self._primary_source_reads[cleaned] = None
            self._other_source_reads.pop(cleaned, None)
        elif cleaned not in self._primary_source_reads:
            self._other_source_reads.pop(cleaned, None)
            self._other_source_reads[cleaned] = None

    def _add_mutated_file(self, raw_path: Any, *, secrets: Sequence[str] = ()) -> None:
        if not isinstance(raw_path, str) or not raw_path.strip():
            return
        if _is_sensitive_candidate(raw_path, self._cwd):
            return
        normalized = _normalize_path_str(raw_path, self._cwd)
        if not normalized or _is_sensitive_candidate(normalized, self._cwd):
            return
        all_secrets = (*self._secrets, *secrets) if secrets else self._secrets
        cleaned = scrub_secrets(normalized, all_secrets).strip()
        if not cleaned:
            return
        self._mutated_files.pop(cleaned, None)
        self._mutated_files[cleaned] = None

    def record_tool_execution(
        self,
        tool_name: str,
        args: Mapping[str, Any] | None,
        result_text: str = "",
        is_error: bool = False,
        *,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        """Record one completed tool execution into the ledger."""
        name = (tool_name or "").strip().lower()
        arguments = args if isinstance(args, Mapping) else {}
        detail_map = details if isinstance(details, Mapping) else {}

        if not name:
            return

        # 1) Read / grep source tracking (successful calls only).
        if name in _READ_SOURCE_TOOLS:
            if is_error:
                return
            canonical = detail_map.get("path")
            if isinstance(canonical, str) and canonical.strip():
                self._add_source_read(canonical, require_file_like=(name == "grep"))
                return
            for key in ("path", "file_path"):
                val = arguments.get(key)
                if isinstance(val, str):
                    self._add_source_read(val, require_file_like=(name == "grep"))
            paths_val = arguments.get("paths")
            if isinstance(paths_val, Sequence) and not isinstance(paths_val, (str, bytes)):
                for item in paths_val:
                    self._add_source_read(item, require_file_like=(name == "grep"))
            return

        # 2) Explicit file-mutation tools.
        if name in _EXPLICIT_MUTATION_TOOLS:
            if not is_error:
                self._mutation_count += 1
                canonical = detail_map.get("path")
                if isinstance(canonical, str) and canonical.strip():
                    self._add_mutated_file(canonical)
                else:
                    for key in ("path", "file_path", "output_path", "target_path", "destination"):
                        val = arguments.get(key)
                        if isinstance(val, str) and val.strip():
                            self._add_mutated_file(val)
            return

        # 3) Shell execution (``bash`` / ``shell``).
        if name in {"bash", "shell"}:
            command = arguments.get("command") or arguments.get("cmd")
            if not isinstance(command, str) or not command.strip():
                return
            if not is_error:
                for ref in _extract_git_push_refs(command, self._secrets):
                    self._git_pushed_refs.pop(ref, None)
                    self._git_pushed_refs[ref] = None
            if _is_mutating_shell_command(command):
                self._mutation_count += 1
                stored = scrub_secrets(_collapse_ws(command), self._secrets)[
                    :_MAX_STORED_COMMAND_CHARS
                ]
                self._mutating_commands.append(
                    _StoredCommandEntry(
                        tool="bash",
                        raw_summary=stored,
                        exit_status=_extract_exit_status(result_text, is_error),
                    )
                )
            return

        # 4) Python ``eval`` execution.
        if name == "eval":
            code = arguments.get("code") or arguments.get("script") or arguments.get("expression")
            if not isinstance(code, str) or not code.strip():
                return
            if _is_mutating_eval_code(code):
                self._mutation_count += 1
                stored = scrub_secrets(_collapse_ws(code), self._secrets)[
                    :_MAX_STORED_COMMAND_CHARS
                ]
                self._mutating_commands.append(
                    _StoredCommandEntry(
                        tool="eval",
                        raw_summary=stored,
                        exit_status=_extract_exit_status(result_text, is_error),
                    )
                )
            return

        # 5) GUI / desktop / browser action tools (checked before _PURE_READ_TOOLS so
        # read-only desktop/browser observations still record GUI presence for
        # ``frame:final_screen`` without inflating ``mutation_count``).
        if name in {"browser", "computer"} or name.startswith(("mcp__desktop_", "desktop_")):
            self._gui_tool_calls += 1
            if name in _PURE_READ_TOOLS:
                return
            action = str(arguments.get("action") or "").strip().lower()
            if action and action in _READ_ONLY_BROWSER_ACTIONS:
                return
            self._gui_mutation_count += 1
            self._mutation_count += 1
            return

        # 6) Pure read-only tools never count as mutations.
        if name in _PURE_READ_TOOLS:
            return

    def snapshot_workspace_delta(
        self,
        cwd: Path | str,
        *,
        turn_start_ns: int,
        extra_roots: Sequence[Path | str] = (),
        git_start_head: str | None = None,
        secrets: Sequence[str] = (),
        scan_budget_ms: float = DEFAULT_SCAN_BUDGET_MS,
        max_dentries: int = DEFAULT_SCAN_MAX_DENTRIES,
        git_timeout_s: float = DEFAULT_GIT_TIMEOUT_S,
    ) -> WorkspaceDelta:
        """Scan workspace mtime changes and git delta within strict time/dentry bounds."""
        scan_start = time.monotonic()
        cwd_path = Path(cwd).expanduser()
        if self._cwd is None:
            self._cwd = cwd_path

        deadline = scan_start + max(0.01, float(scan_budget_ms) / 1000.0)
        dentry_limit = max(1, int(max_dentries))
        scanned = 0
        truncated = False
        discovered: list[str] = []

        # Deduplicate scan roots so overlapping extra_roots are not walked twice.
        roots: list[Path] = []
        seen_real: set[str] = set()
        for raw_root in (cwd_path, *(Path(r).expanduser() for r in extra_roots)):
            try:
                if not raw_root.is_dir():
                    continue
                real = str(raw_root.resolve())
            except OSError:
                continue
            if real in seen_real:
                continue
            seen_real.add(real)
            roots.append(Path(real))

        queue: deque[Path] = deque(roots)
        visited_dirs: set[str] = set(seen_real)

        while queue:
            if time.monotonic() >= deadline or scanned >= dentry_limit:
                truncated = True
                break
            current_dir = queue.popleft()
            try:
                with os.scandir(current_dir) as it:
                    for entry in it:
                        scanned += 1
                        if scanned > dentry_limit or time.monotonic() >= deadline:
                            truncated = True
                            break
                        entry_name = entry.name
                        if entry_name in SKIP_DIR_NAMES:
                            continue
                        try:
                            if entry.is_symlink():
                                continue
                            if entry.is_dir(follow_symlinks=False):
                                child_dir = Path(entry.path)
                                if _is_trash_dir(child_dir):
                                    continue
                                dir_key = str(child_dir)
                                if dir_key not in visited_dirs:
                                    visited_dirs.add(dir_key)
                                    queue.append(child_dir)
                            elif entry.is_file(follow_symlinks=False):
                                st = entry.stat(follow_symlinks=False)
                                if st.st_mtime_ns >= turn_start_ns and not _is_sensitive_path(
                                    entry.path
                                ):
                                    norm = _normalize_path_str(entry.path, self._cwd)
                                    if norm and not _is_sensitive_path(norm):
                                        self._add_mutated_file(norm, secrets=secrets)
                                        discovered.append(norm)
                        except OSError:
                            continue
            except OSError:
                continue

        # Fast git inspection (only when inside a git repo; zero subprocesses otherwise).
        git_snapshot: GitActivitySnapshot | None = None
        git_root = _find_git_root(cwd_path)
        if git_root is not None:
            git_deadline = time.monotonic() + max(0.1, float(git_timeout_s))
            all_secrets = (*self._secrets, *secrets) if secrets else self._secrets

            branch_raw = _run_git(
                cwd_path,
                ("rev-parse", "--abbrev-ref", "HEAD"),
                timeout_s=git_deadline - time.monotonic(),
            )
            branch = scrub_secrets(branch_raw.strip(), all_secrets) if branch_raw else None

            status_raw = _run_git(
                cwd_path,
                ("status", "--porcelain", "-z"),
                timeout_s=git_deadline - time.monotonic(),
            )
            dirty_list: list[str] = []
            if status_raw:
                for rel_path in _parse_git_status_porcelain_z(status_raw):
                    # Skip untracked directory stubs (``dir/``) and excluded vendor/cache/trash.
                    if rel_path.endswith("/") or _has_skipped_path_segment(rel_path):
                        continue
                    full_candidate = git_root / rel_path
                    if _is_sensitive_candidate(str(full_candidate), self._cwd):
                        continue
                    norm = _normalize_path_str(str(full_candidate), self._cwd)
                    if (
                        norm
                        and not _is_sensitive_candidate(norm, self._cwd)
                        and not _has_skipped_path_segment(norm)
                    ):
                        cleaned = scrub_secrets(norm, all_secrets)
                        dirty_list.append(cleaned)
                        self._add_mutated_file(cleaned, secrets=secrets)
                        if cleaned not in discovered:
                            discovered.append(cleaned)

            commits_list: list[str] = []
            if git_start_head and git_start_head.strip():
                rev_range = f"{git_start_head.strip()}..HEAD"
                log_raw = _run_git(
                    cwd_path,
                    ("log", rev_range, "--oneline", f"-n{MAX_GIT_COMMITS}"),
                    timeout_s=git_deadline - time.monotonic(),
                )
                if log_raw:
                    for line in log_raw.splitlines():
                        cleaned_line = scrub_secrets(line.strip(), all_secrets)
                        if cleaned_line:
                            commits_list.append(cleaned_line)
                diff_names_raw = _run_git(
                    cwd_path,
                    ("diff", "--name-only", rev_range),
                    timeout_s=git_deadline - time.monotonic(),
                )
                if diff_names_raw:
                    for rel_path in diff_names_raw.splitlines():
                        rel_path = rel_path.strip()
                        if not rel_path or _has_skipped_path_segment(rel_path):
                            continue
                        full_candidate = git_root / rel_path
                        if _is_sensitive_candidate(str(full_candidate), self._cwd):
                            continue
                        norm = _normalize_path_str(str(full_candidate), self._cwd)
                        if (
                            norm
                            and not _is_sensitive_candidate(norm, self._cwd)
                            and not _has_skipped_path_segment(norm)
                        ):
                            cleaned = scrub_secrets(norm, all_secrets)
                            self._add_mutated_file(cleaned, secrets=secrets)
                            if cleaned not in discovered:
                                discovered.append(cleaned)

            git_snapshot = GitActivitySnapshot(
                branch=branch,
                commits=tuple(commits_list[:MAX_GIT_COMMITS]),
                dirty_files=tuple(dirty_list[:MAX_GIT_DIRTY_FILES]),
                pushed_refs=self.git_pushed_refs,
            )
            self._git_activity = git_snapshot
        elif self._git_pushed_refs:
            git_snapshot = GitActivitySnapshot(pushed_refs=self.git_pushed_refs)
            self._git_activity = git_snapshot

        elapsed_ms = (time.monotonic() - scan_start) * 1000.0
        return WorkspaceDelta(
            discovered_files=tuple(discovered),
            git=git_snapshot,
            visual_deliverables=self.visual_deliverables,
            scanned_dentries=scanned,
            truncated=truncated,
            elapsed_ms=round(elapsed_ms, 2),
        )

    def render_manifest(
        self,
        *,
        max_chars: int = DEFAULT_MANIFEST_MAX_CHARS,
        secrets: Sequence[str] = (),
        todo_state: str | None = None,
    ) -> str:
        """Render a compact, secret-scrubbed structured manifest strictly <= ``max_chars``."""
        if max_chars <= 0:
            return ""
        all_secrets = (*self._secrets, *secrets) if secrets else self._secrets

        def _clean(text: str) -> str:
            return scrub_secrets(text, all_secrets)

        def _build_body(
            *,
            src_limit: int,
            mut_limit: int,
            vis_limit: int,
            dirty_limit: int,
            cmd_limit: int,
        ) -> str:
            sections: list[str] = []

            sources = self.source_files_read
            if sources:
                shown_src = sources[:src_limit]
                lines = ["Source files read:"] + [f"- {_clean(p)}" for p in shown_src]
                if len(sources) > len(shown_src):
                    lines.append(f"- (+{len(sources) - len(shown_src)} more)")
                sections.append("\n".join(lines))

            all_mutated = list(self._mutated_files.keys())
            if all_mutated:
                shown_mut = all_mutated[-mut_limit:]
                lines = ["Files created/modified:"] + [f"- {_clean(p)}" for p in shown_mut]
                if len(all_mutated) > len(shown_mut):
                    lines.append(f"- (+{len(all_mutated) - len(shown_mut)} earlier)")
                sections.append("\n".join(lines))

            all_visuals = self.visual_deliverables
            if all_visuals:
                shown_vis = all_visuals[-vis_limit:]
                lines = ["Visual deliverables (inspect via render_preview or image_path):"] + [
                    f"- {_clean(p)}" for p in shown_vis
                ]
                if len(all_visuals) > len(shown_vis):
                    lines.append(f"- (+{len(all_visuals) - len(shown_vis)} earlier)")
                sections.append("\n".join(lines))

            git_info = self._git_activity
            if git_info is None and self._git_pushed_refs:
                git_info = GitActivitySnapshot(pushed_refs=self.git_pushed_refs)
            if git_info is not None and git_info.has_activity:
                git_lines = ["Git activity:"]
                if git_info.branch:
                    git_lines.append(f"- branch: {_clean(git_info.branch)}")
                if git_info.commits:
                    git_lines.append("- commits:")
                    git_lines.extend(f"  - {_clean(c)}" for c in git_info.commits[:MAX_GIT_COMMITS])
                if git_info.pushed_refs:
                    git_lines.append("- pushed refs:")
                    git_lines.extend(f"  - {_clean(r)}" for r in git_info.pushed_refs)
                if git_info.dirty_files:
                    git_lines.append("- dirty/untracked files:")
                    git_lines.extend(f"  - {_clean(d)}" for d in git_info.dirty_files[:dirty_limit])
                sections.append("\n".join(git_lines))

            if self._mutating_commands:
                cmds = list(self._mutating_commands)[-cmd_limit:]
                cmd_lines = ["Recent mutating commands:"]
                for entry in cmds:
                    # Scrub against ALL runtime secrets BEFORE truncating to 160 chars
                    # so a secret straddling the boundary never leaks a plaintext prefix.
                    scrubbed_summary = _truncate_command_summary(
                        _clean(entry.raw_summary), MAX_COMMAND_SUMMARY_CHARS
                    )
                    cmd_lines.append(
                        f"- [{entry.tool} exit={entry.exit_status}] {scrubbed_summary}"
                    )
                sections.append("\n".join(cmd_lines))

            if todo_state and todo_state.strip():
                sections.append(f"Todo state:\n{_clean(todo_state.strip())}")

            if not sections:
                return _clean("No workspace mutations or source reads recorded.")
            return _clean("\n\n".join(sections))

        body = _build_body(
            src_limit=MAX_SOURCE_FILES_READ,
            mut_limit=MAX_MUTATED_FILES,
            vis_limit=MAX_MUTATED_FILES,
            dirty_limit=MAX_GIT_DIRTY_FILES,
            cmd_limit=MAX_MUTATING_COMMANDS,
        )
        if len(body) > max_chars:
            # Compact list sections proportionally so late sections (git activity,
            # recent mutating commands, todo state) are not starved by long file lists.
            body = _build_body(
                src_limit=8,
                mut_limit=8,
                vis_limit=6,
                dirty_limit=8,
                cmd_limit=5,
            )
        if len(body) <= max_chars:
            return body
        suffix = "\n[... truncated]"
        if max_chars <= len(suffix):
            return body[:max_chars]
        return body[: max_chars - len(suffix)].rstrip() + suffix
