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
import shlex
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
        "awk",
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
_SHELL_SEGMENT_SPLIT_RE = re.compile(r"\s*(?:&&|\|\||;|\|)\s*")
_SHELL_REDIRECT_RE = re.compile(r"(?<![0-9&])>(?!&|\s*/dev/(?:null|stderr|stdout)\b)")
_QUOTED_RE = re.compile(r"'[^']*'" + r'|"(?:\\.|[^"\\])*"')
_SHELL_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
_FIND_MUTATING_RE = re.compile(r"\s-(?:delete|exec|execdir|ok|okdir)\b")
_GIT_BRANCH_OR_TAG_MUTATING_RE = re.compile(r"\s(?:-[dDmMfca]|--delete|--move|--force)\b")
_GIT_REMOTE_MUTATING_RE = re.compile(
    r"\bgit\s+(?:-\S+\s+)*remote\s+(?:add|remove|rm|rename|set-url|prune)\b"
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


def _normalize_path_str(raw: str, cwd: Path | None) -> str:
    """Normalize a path string consistently relative to ``cwd`` when under it."""
    collapsed = _collapse_ws(raw)
    if not collapsed:
        return ""
    try:
        expanded = Path(collapsed).expanduser()
    except (OSError, RuntimeError, ValueError):
        return collapsed
    if cwd is not None:
        try:
            resolved_cwd = cwd.resolve()
            candidate = expanded if expanded.is_absolute() else (resolved_cwd / expanded)
            resolved_candidate = Path(os.path.normpath(str(candidate)))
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


def _is_mutating_shell_command(command: str) -> bool:
    """Conservatively classify whether a shell command may mutate state."""
    stripped = command.strip()
    if not stripped:
        return False
    unquoted = _QUOTED_RE.sub("''", stripped)
    if _SHELL_REDIRECT_RE.search(unquoted):
        return True
    segments = [seg.strip() for seg in _SHELL_SEGMENT_SPLIT_RE.split(stripped) if seg.strip()]
    if not segments:
        return False
    for segment in segments:
        try:
            tokens = shlex.split(segment)
        except ValueError:
            return True
        idx = 0
        while idx < len(tokens) and _SHELL_ENV_ASSIGN_RE.match(tokens[idx]):
            idx += 1
        if idx >= len(tokens):
            continue
        cmd = os.path.basename(tokens[idx]).lower()
        rest = tokens[idx + 1 :]
        if cmd in _READ_ONLY_SHELL_BINS:
            continue
        if cmd == "find":
            if _FIND_MUTATING_RE.search(" " + " ".join(rest)):
                return True
            continue
        if cmd == "sed":
            if any(tok == "-i" or tok.startswith("-i") or tok == "--in-place" for tok in rest):
                return True
            continue
        if cmd == "git":
            sub = _git_subcommand(rest)
            if sub not in _READ_ONLY_GIT_SUBCOMMANDS:
                return True
            if sub in {"branch", "tag"} and _GIT_BRANCH_OR_TAG_MUTATING_RE.search(
                " " + " ".join(rest)
            ):
                return True
            if sub == "remote" and _GIT_REMOTE_MUTATING_RE.search(segment):
                return True
            continue
        return True
    return False


def _git_subcommand(args: Sequence[str]) -> str | None:
    """Extract the git subcommand skipping global git flags like ``-C <dir>``."""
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
        return tok.lower()
    return None


def _extract_git_push_refs(command: str, secrets: Sequence[str] = ()) -> list[str]:
    """Parse pushed remote/refspecs from ``git push`` invocations in ``command``."""
    pushed: list[str] = []
    segments = [seg.strip() for seg in _SHELL_SEGMENT_SPLIT_RE.split(command) if seg.strip()]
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
    for segment in segments:
        try:
            tokens = shlex.split(segment)
        except ValueError:
            continue
        idx = 0
        while idx < len(tokens) and _SHELL_ENV_ASSIGN_RE.match(tokens[idx]):
            idx += 1
        if idx >= len(tokens) or os.path.basename(tokens[idx]).lower() != "git":
            continue
        rest = tokens[idx + 1 :]
        sub_idx = 0
        git_global_value = {"-C", "-c", "--git-dir", "--work-tree", "--namespace"}
        while sub_idx < len(rest):
            if rest[sub_idx] in git_global_value:
                sub_idx += 2
                continue
            if rest[sub_idx].startswith("-"):
                sub_idx += 1
                continue
            break
        if sub_idx >= len(rest) or rest[sub_idx].lower() != "push":
            continue
        push_args = rest[sub_idx + 1 :]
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
        self._mutating_commands: deque[MutatingCommandEntry] = deque(maxlen=MAX_MUTATING_COMMANDS)
        self._git_pushed_refs: dict[str, None] = {}
        self._git_activity: GitActivitySnapshot | None = None
        self._mutation_count: int = 0

    @property
    def mutation_count(self) -> int:
        return self._mutation_count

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
        return tuple(self._mutating_commands)

    @property
    def git_pushed_refs(self) -> tuple[str, ...]:
        return tuple(self._git_pushed_refs.keys())

    @property
    def git_activity(self) -> GitActivitySnapshot | None:
        return self._git_activity

    def _add_source_read(self, raw_path: Any, *, require_file_like: bool = False) -> None:
        if not isinstance(raw_path, str) or not raw_path.strip():
            return
        if _is_sensitive_path(raw_path):
            return
        normalized = _normalize_path_str(raw_path, self._cwd)
        if not normalized or _is_sensitive_path(normalized):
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
        if _is_sensitive_path(raw_path):
            return
        normalized = _normalize_path_str(raw_path, self._cwd)
        if not normalized or _is_sensitive_path(normalized):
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
                summary = scrub_secrets(_collapse_ws(command), self._secrets)
                if len(summary) > MAX_COMMAND_SUMMARY_CHARS:
                    summary = summary[: MAX_COMMAND_SUMMARY_CHARS - 3].rstrip() + "..."
                self._mutating_commands.append(
                    MutatingCommandEntry(
                        tool="bash",
                        summary=summary,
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
                summary = scrub_secrets(_collapse_ws(code), self._secrets)
                if len(summary) > MAX_COMMAND_SUMMARY_CHARS:
                    summary = summary[: MAX_COMMAND_SUMMARY_CHARS - 3].rstrip() + "..."
                self._mutating_commands.append(
                    MutatingCommandEntry(
                        tool="eval",
                        summary=summary,
                        exit_status=_extract_exit_status(result_text, is_error),
                    )
                )
            return

        # 5) Pure read-only tools never count as mutations.
        if name in _PURE_READ_TOOLS:
            return

        # 6) GUI / desktop / browser action tools.
        if name in {"browser", "computer"} or name.startswith(("mcp__desktop_", "desktop_")):
            action = str(arguments.get("action") or "").strip().lower()
            if action and action in _READ_ONLY_BROWSER_ACTIONS:
                return
            self._mutation_count += 1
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
                    if _is_sensitive_path(str(full_candidate)):
                        continue
                    norm = _normalize_path_str(str(full_candidate), self._cwd)
                    if (
                        norm
                        and not _is_sensitive_path(norm)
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
                        if _is_sensitive_path(str(full_candidate)):
                            continue
                        norm = _normalize_path_str(str(full_candidate), self._cwd)
                        if (
                            norm
                            and not _is_sensitive_path(norm)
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
                    cmd_lines.append(
                        f"- [{entry.tool} exit={entry.exit_status}] {_clean(entry.summary)}"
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
