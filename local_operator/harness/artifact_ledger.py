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

import ast
import fnmatch
import hashlib
import os
import re
import shlex
import shutil
import stat
import subprocess
import tempfile
import time
from collections import deque
from collections.abc import Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse, urlsplit

from local_operator.atomic_files import is_link
from local_operator.harness.artifact_integrity import (
    STRUCTURAL_FINGERPRINT_EXTENSIONS,
    StructuralFingerprint,
    capture_structural_fingerprint,
)
from local_operator.harness.verifier_browser import _is_blank_browser_tab_url, scrub_url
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
#: Maximum unique scrubbed HTTP(S) URLs retained per turn.
MAX_REFERENCED_URLS = 8
#: Maximum guardrail block summaries retained per turn.
MAX_GUARDRAIL_BLOCKS = 4
#: Maximum open browser tabs rendered in the manifest.
MAX_OPEN_BROWSER_TABS = 8
#: Per-entry display caps applied AFTER secret scrubbing in ``render_manifest()``
#: so a single long URL or tab title can never starve source/mutated file lists.
MAX_URL_DISPLAY_CHARS = 160
MAX_TAB_TITLE_DISPLAY_CHARS = 80
MAX_TAB_URL_DISPLAY_CHARS = 140
#: Maximum path candidates extracted from a single bash/eval call.
_MAX_EXTRACTED_PATHS_PER_CALL = 12
#: Default manifest character ceiling (~850 tokens).
DEFAULT_MANIFEST_MAX_CHARS = 3_800
#: Default turn-end workspace scan budgets.
DEFAULT_SCAN_BUDGET_MS = 200.0
DEFAULT_SCAN_MAX_DENTRIES = 5_000
DEFAULT_GIT_TIMEOUT_S = 2.0
#: Default turn-start workspace baseline scan bounds (off-loop, zero-FP clock guard).
#: Must cover the same traversal envelope as ``snapshot_workspace_delta`` so a
#: baseline reporting ``complete=True`` proves every file a passive delta walk
#: can visit was observed before the turn started.
DEFAULT_BASELINE_MAX_ENTRIES = DEFAULT_SCAN_MAX_DENTRIES
DEFAULT_BASELINE_MAX_WALL_MS = 150.0
DEFAULT_BASELINE_MAX_FINGERPRINTS = 16
#: Root-level subdirectories prioritized at the front of
#: :func:`capture_workspace_baseline` and :func:`collect_workspace_inventory` BFS
#: so noisy sibling folders (including large ``Downloads/`` directories) never
#: starve primary deliverable directories or their nested subdirectories.
_BASELINE_PRIORITY_ROOT_DIRS: tuple[str, ...] = ("Desktop", "Documents")
#: Bounded user-document subdirectories passively walked when ``cwd == Path.home()``
#: on a verified sole-session host (prevents scanning ``~/.cache``, ``~/Library``,
#: ``~/workspace``, or ``~/scratch`` and blowing the 5,000-dentry baseline cap).
HOME_PASSIVE_DISCOVERY_DIRS: tuple[str, ...] = (
    "Desktop",
    "Documents",
    "Pictures",
    "Videos",
    "Downloads",
)
#: Maximum subdirectory depth beneath each :data:`HOME_PASSIVE_DISCOVERY_DIRS`
#: root during home-scoped baseline and delta walks.
HOME_PASSIVE_DISCOVERY_MAX_DEPTH: int = 5
#: Secondary root-level directories walked by :func:`collect_workspace_inventory`
#: after ``Desktop/**`` and ``Documents/**`` drain, before remaining root dirs.
_INVENTORY_SECONDARY_ROOT_DIRS: tuple[str, ...] = ("Downloads",)
#: Root-level OS stub/system directories skipped during
#: :func:`capture_workspace_baseline` (Linux XDG ``Templates/`` and macOS ``Library/``).
_BASELINE_SKIP_ROOT_DIRS: frozenset[str] = frozenset({"Templates", "Library"})
#: Hard cap on pre-mutation structural fingerprints retained per turn (<6 KiB).
MAX_PRE_MUTATION_FINGERPRINTS = 32
#: OOXML/ODF deliverable extensions eligible for bounded pre-mutation backup
#: copies (enables differential baseline subtraction across integrity and
#: structural-preservation checks while staying bounded by the 4-file / 25 MiB
#: per-turn cap).
PRE_MUTATION_BACKUP_EXTENSIONS: frozenset[str] = frozenset(
    {".pptx", ".xlsx", ".xlsm", ".docx", ".odp", ".ods", ".odt"}
)
#: Maximum file size eligible for a pre-mutation OOXML backup copy (25 MiB).
PRE_MUTATION_BACKUP_MAX_BYTES = 25 * 1024 * 1024
#: Hard cap on pre-mutation OOXML backup copies per turn.
PRE_MUTATION_BACKUP_MAX_COUNT = 4
#: Dedicated lightweight markup backup extensions (kept separate from
#: :data:`PRE_MUTATION_BACKUP_EXTENSIONS` so ``.tex``/``.md`` files never
#: evict Office backups from the 4-file Office cap).
PRE_MUTATION_MARKUP_BACKUP_EXTENSIONS: frozenset[str] = frozenset({".tex", ".md"})
#: Hard cap on pre-mutation markup backup copies per turn.
PRE_MUTATION_MARKUP_BACKUP_MAX_COUNT = 4
#: Maximum file size eligible for a pre-mutation markup backup copy (2 MiB).
PRE_MUTATION_MARKUP_BACKUP_MAX_BYTES = 2 * 1024 * 1024
#: Dedicated hidden subdirectory under session scratchpad holding per-turn backups.
PRE_MUTATION_BACKUP_DIRNAME = ".pre_mutation_backups"
#: Dedicated hidden subdirectory under session scratchpad holding per-turn markup backups.
PRE_MUTATION_MARKUP_BACKUP_DIRNAME = ".pre_mutation_markup_backups"
#: Upper clock-skew slack (2 s) on passive mtime delta scans so future-dated OS
#: image files on backdated VMs never enter ``mutated_files``.
_UPPER_MTIME_SLACK_NS = 2_000_000_000
#: Intermediate workspace staging/render subdirectory names excluded from
#: deterministic integrity gates and CV target lists when a primary non-staging
#: deliverable of the same extension exists and the staging path is not named in
#: the user request.
INTERMEDIATE_STAGING_DIR_NAMES: frozenset[str] = frozenset(
    {
        "work",
        "_work",
        "tmp",
        "_tmp",
        "temp",
        "_temp",
        "staging",
        "_staging",
        "preview",
        "_preview",
        "previews",
        "render",
        "renders",
        "_renders",
        "scratch",
        "_scratch",
        "scr",
        "wip",
        "unpacked",
        "repack",
        "backup",
        "backups",
        "bak",
        "orig",
        "original",
    }
)
#: Ephemeral, lock, swap, and partial-download filename suffixes excluded from
#: passive workspace delta scans and deterministic integrity gates.
_EPHEMERAL_OR_LOCK_SUFFIXES: tuple[str, ...] = (
    "#",
    "~",
    ".tmp",
    ".temp",
    ".part",
    ".crdownload",
    ".swp",
    ".swo",
    ".bak",
    ".lock",
)
#: Git subcommands that stage, commit, rewrite, or push repository state.
_GIT_WRITE_SUBCOMMANDS: frozenset[str] = frozenset(
    {
        "add",
        "stage",
        "commit",
        "push",
        "mv",
        "rm",
        "init",
        "merge",
        "rebase",
        "cherry-pick",
        "am",
        "apply",
    }
)
#: Bounded ``git diff --stat`` ceiling and fast timeout inside ``render_manifest``.
MAX_GIT_DIFF_STAT_CHARS = 400
DEFAULT_GIT_DIFF_STAT_TIMEOUT_S = 1.0

#: Primary data and source extensions prioritized in ``source_files_read`` so the
#: verifier always retains primary inputs even after many exploratory reads.
PRIMARY_SOURCE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".csv",
        ".tsv",
        ".xlsx",
        ".xlsm",
        ".xls",
        ".docx",
        ".doc",
        ".pdf",
        ".json",
        ".yaml",
        ".yml",
        ".md",
        ".txt",
        ".tex",
        ".ics",
        ".xml",
        ".sql",
        ".py",
        ".mlt",
        ".kdenlive",
        ".db",
        ".sqlite",
        ".sqlite3",
        ".pptx",
        ".odt",
        ".ods",
        ".odp",
        ".html",
        ".htm",
        ".srt",
        ".vtt",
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
        ".xlsm",
        ".xls",
        ".odp",
        ".odt",
        ".ods",
        ".html",
        ".htm",
        ".mp4",
        ".mkv",
        ".mov",
        ".webm",
        ".avi",
        ".m4v",
    }
)

#: Combined file extensions tracked from ``bash`` / ``eval`` invocations.
_TRACKABLE_PATH_EXTENSIONS: frozenset[str] = (
    PRIMARY_SOURCE_EXTENSIONS | VISUAL_DELIVERABLE_EXTENSIONS
)
#: Hostnames that mark local web-app activity for conditional CDP tab listing.
_LOOPBACK_URL_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})
#: Common GUI desktop application binaries detected when launched via shell/service.
_GUI_APP_LAUNCH_BINS: frozenset[str] = frozenset(
    {
        "soffice",
        "libreoffice",
        "lowriter",
        "localc",
        "loimpress",
        "lodraw",
        "gimp",
        "chrome",
        "chromium",
        "chromium-browser",
        "google-chrome",
        "google-chrome-stable",
        "firefox",
        "firefox-esr",
        "shotcut",
        "vlc",
        "blender",
        "code",
        "inkscape",
        "wps",
        "et",
        "wpp",
        "freecad",
        "kdenlive",
        "audacity",
        "obs",
        "obs-studio",
    }
)
#: Transparent command wrappers skipped when identifying the launched binary.
_LAUNCHER_WRAPPER_BINS: frozenset[str] = frozenset(
    {
        "env",
        "nohup",
        "setsid",
        "nice",
        "ionice",
        "sudo",
        "dbus-launch",
        "dbus-run-session",
        "xvfb-run",
        "timeout",
    }
)
#: Per-wrapper flags that consume the following token as their argument value.
_WRAPPER_VALUE_FLAGS: Mapping[str, frozenset[str]] = {
    "env": frozenset({"-u", "--unset", "-C", "--chdir", "-S", "--split-string"}),
    "nice": frozenset({"-n", "--adjustment"}),
    "ionice": frozenset({"-c", "--class", "-n", "--classdata", "-p", "-P", "-u"}),
    "sudo": frozenset({"-u", "--user", "-g", "--group", "-C", "-h", "-p", "-r", "-t", "-U"}),
    "xvfb-run": frozenset(
        {
            "-n",
            "--server-num",
            "-f",
            "--auth-file",
            "-e",
            "--error-file",
            "-s",
            "--server-args",
            "-w",
            "--wait",
        }
    ),
    "timeout": frozenset({"-k", "--kill-after", "-s", "--signal"}),
    "dbus-launch": frozenset({"--config-file"}),
    "dbus-run-session": frozenset({"--config-file", "--dbus-daemon"}),
}
#: Non-GUI flags that turn a normally GUI binary into a CLI/headless query or converter.
_NON_GUI_APP_FLAGS: frozenset[str] = frozenset(
    {
        "--headless",
        "-headless",
        "--convert-to",
        "-convert-to",
        "--print-to-pdf",
        "--dump-dom",
        "--version",
        "-v",
        "-V",
        "--help",
        "-h",
    }
)
_NON_GUI_APP_FLAG_PREFIXES: tuple[str, ...] = (
    "--headless=",
    "--convert-to=",
    "--print-to-pdf=",
    "--screenshot=",
)
_BLENDER_NON_GUI_FLAGS: frozenset[str] = frozenset({"-b", "--background"})
_GIMP_NON_GUI_FLAGS: frozenset[str] = frozenset({"-i", "--no-interface", "-b", "--batch"})
_INKSCAPE_NON_GUI_FLAGS: frozenset[str] = frozenset({"--batch-process", "--without-gui", "-z"})
_INKSCAPE_NON_GUI_PREFIXES: tuple[str, ...] = ("--export-",)
_CODE_NON_GUI_FLAGS: frozenset[str] = frozenset(
    {"--list-extensions", "--install-extension", "--uninstall-extension", "--status"}
)
#: Pure-read tools that are coordination/wait helpers rather than verification reads.
_NON_CHECK_READ_TOOLS: frozenset[str] = frozenset(
    {"todo", "ask", "wait", "jobs", "mcp__desktop_ask_user", "desktop_ask_user"}
)
#: Shell output-file flags whose immediate argument names a mutated destination.
_SHELL_OUTPUT_FLAGS: frozenset[str] = frozenset({"-o", "--output", "--out", "-O"})
#: Commands where ``-o`` means search/format/options rather than an output file path.
_NON_OUTPUT_DASH_O_BINS: frozenset[str] = frozenset(
    {
        "grep",
        "egrep",
        "fgrep",
        "rg",
        "ag",
        "ack",
        "ps",
        "stat",
        "lsof",
        "mount",
        "findmnt",
        "ssh",
        "scp",
        "sftp",
        "git",
        "kubectl",
        "lsblk",
        "df",
    }
)
_SHELL_COPY_MOVE_BINS: frozenset[str] = frozenset({"cp", "mv", "install"})
_SHELL_FFMPEG_BINS: frozenset[str] = frozenset({"ffmpeg", "avconv"})
#: Precompiled quoted file-path matcher for ``eval`` code and inline shell scripts.
_QUOTED_PATH_RE = re.compile(r"""(?:['"])([^'"\n\r]{1,260}\.[A-Za-z0-9]{1,10})(?:['"])""")
#: Precompiled HTTP(S) URL extractor.
_HTTP_URL_RE = re.compile(r"""https?://[^\s'"<>`\\|;{}()\[\]]+""", re.IGNORECASE)
#: Narrow local write-sink detectors around a quoted path in Python ``eval`` code.
_EVAL_WRITE_BEFORE_RE = re.compile(
    r"""(?:\.(?:to_csv|to_excel|to_parquet|to_json|to_html|to_markdown|to_pickle|save|savefig"""
    r"""|write_videofile|write_audiofile|dump)\s*\(\s*$"""
    r"""|\b(?:shutil\.(?:copy\w*|move))\s*\([^,\n]+,\s*$)"""
)
_EVAL_WRITE_AFTER_RE = re.compile(
    r"""^(?:\s*\)\s*\.(?:write_text|write_bytes|write|touch)\s*\("""
    r"""|\s*,\s*(?:mode\s*=\s*)?[rbt]?['"][rbtU]*[wax+])"""
)

#: Heavy or non-deliverable directory names skipped during bounded workspace scans.
SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        "node_modules",
        ".venv",
        "venv",
        "site-packages",
        "__pycache__",
        "__MACOSX",
        ".cache",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".mozilla",
        ".thunderbird",
        ".npm",
        ".yarn",
        ".pnpm-store",
        ".cargo",
        ".rustup",
        ".conda",
        ".pyenv",
        ".nvm",
        ".gradle",
        ".m2",
        ".docker",
        ".var",
        ".snap",
        ".thumbnails",
        ".nv",
        PRE_MUTATION_BACKUP_DIRNAME,
        PRE_MUTATION_MARKUP_BACKUP_DIRNAME,
    }
)

#: Ambient browser/desktop runtime directory prefixes under ``$HOME`` skipped
#: during ``snapshot_workspace_delta`` directory walking so background app state
#: never pollutes ``mutated_files``. Explicit worker tool edits to files inside
#: these paths (e.g. ``write``/``edit`` on editor settings) are still recorded.
_SKIP_RUNTIME_SUBPATHS: tuple[str, ...] = (
    ".config/google-chrome",
    ".config/chromium",
    ".config/BraveSoftware",
    ".config/microsoft-edge",
    ".config/Code",
    ".config/libreoffice",
    ".config/Kingsoft",
    ".config/pulse",
    ".config/dconf",
    ".local/share/gvfs-metadata",
    ".local/share/Kingsoft",
    ".local/state",
    ".fontconfig",
    ".ipython",
    ".matplotlib",
    ".mesa_shader_cache",
    ".dbus",
    ".pki",
    ".gnupg",
)
_SKIP_RUNTIME_SUBPATH_PARTS: tuple[tuple[str, ...], ...] = tuple(
    tuple(sub.split("/")) for sub in _SKIP_RUNTIME_SUBPATHS
)

#: Non-dot runtime directories anchored strictly to ``$HOME/<name>`` (never
#: matched as unanchored suffixes so legitimate project/test directories like
#: ``projects/myapp/snap/`` or ``tests/snap/`` are always discovered).
_SKIP_HOME_RUNTIME_DIRS: frozenset[str] = frozenset({"snap"})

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
        "desktop_ui_tree",
        "mcp__desktop_inspect_region",
        "desktop_inspect_region",
        "mcp__desktop_screenshot",
        "desktop_screenshot",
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
#: Desktop ``actions`` batch entry ``type`` values that only observe/navigate
#: without mutating application or document state.
_READ_ONLY_DESKTOP_ACTION_TYPES: frozenset[str] = frozenset(
    {"screenshot", "wait", "move", "scroll"}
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
        "ls-remote",
    }
)
_SHELL_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
#: Shell builtins that only adjust process context without mutating workspace files.
_SHELL_NEUTRAL_SETUP_BINS: frozenset[str] = frozenset(
    {"cd", "pushd", "popd", "export", "unset", "set"}
)
#: Read-only test, lint, typecheck, and media/document inspection binaries that
#: satisfy post-mutation verification checks when exit status is 0 and no
#: workspace deliverable is modified during execution.
_VERIFICATION_SHELL_BINS: frozenset[str] = frozenset(
    {
        "pytest",
        "py.test",
        "flake8",
        "mypy",
        "pyright",
        "basedpyright",
        "pylint",
        "bandit",
        "pyflakes",
        "pycodestyle",
        "pydocstyle",
        "vulture",
        "nosetests",
        "unittest",
        "vitest",
        "jest",
        "mocha",
        "ava",
        "tap",
        "oxlint",
        "svelte-check",
        "ffprobe",
        "mediainfo",
        "pdffonts",
        "pdfimages",
        "shellcheck",
        "hadolint",
        "yamllint",
        "jsonlint",
        "htmlhint",
        "markdownlint",
        "vale",
        "chktex",
        "lacheck",
    }
)
_PYTHON_VERIFY_MODULES: frozenset[str] = frozenset(
    {
        "pytest",
        "unittest",
        "py_compile",
        "compileall",
        "doctest",
        "mypy",
        "pyright",
        "basedpyright",
        "flake8",
        "pylint",
        "bandit",
        "pyflakes",
        "pycodestyle",
        "pydocstyle",
        "vulture",
        "json.tool",
        "ast",
        "tabnanny",
    }
)
_PYTHON_BIN_RE = re.compile(r"^(?:python|pypy)(?:\d+(?:\.\d+)?)?$")
_PYTHON_VERIFY_SCRIPT_RE = re.compile(
    r"^(?:test_.*|.*_test|tests|verify.*|.*_verify|check.*|.*_check|"
    r"validate.*|.*_validate|inspect.*|.*_inspect|audit.*|.*_audit|lint.*|.*_lint)\.py$"
)
_CARGO_VERIFY_SUBS: frozenset[str] = frozenset(
    {"test", "check", "clippy", "bench", "nextest", "audit", "deny", "verify-project", "tree"}
)
_GO_VERIFY_SUBS: frozenset[str] = frozenset({"test", "vet", "list", "version", "doc"})
_DENO_VERIFY_SUBS: frozenset[str] = frozenset({"test", "check", "lint"})
_JS_PM_BINS: frozenset[str] = frozenset({"npm", "pnpm", "yarn", "bun"})
_JS_VERIFY_SCRIPTS: frozenset[str] = frozenset(
    {
        "test",
        "tests",
        "lint",
        "typecheck",
        "type-check",
        "check",
        "verify",
        "vitest",
        "jest",
        "tsc",
        "pyright",
        "pytest",
    }
)
_MAKE_VERIFY_TARGETS: frozenset[str] = frozenset(
    {"test", "tests", "check", "lint", "typecheck", "type-check", "verify"}
)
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
_SHELL_SEGMENT_OPS: frozenset[str] = frozenset({";", "&", "&&", "|", "||", "|&", "\n"})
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

#: Narrowed fallback regex used ONLY when ``ast.parse`` fails on ``eval`` code
#: (e.g. ``SyntaxError``). Excludes bare ``str.replace(...)`` and read-only SQL
#: ``SELECT``/``EXPLAIN`` while preserving real file/OS/subprocess/HTTP writes.
_EVAL_MUTATING_FALLBACK_RE = re.compile(
    r"""
    \bopen\s*\(\s*[^,()]+,\s*(?:mode\s*=\s*)?[rbt]?['"][rbtU]*[wax+]
    | \bmode\s*=\s*['"][rbtU]*[wax+]
    | \.(?:write_text|write_bytes|write|writelines|save|savefig|imwrite|imsave
           |savetxt|savez|savez_compressed|ez_save|to_csv|to_excel|to_parquet
           |to_json|to_html|to_markdown|to_pickle|to_sql|write_videofile|write_audiofile
           |unlink|rmdir|touch|mkdir|rename|chmod|symlink_to|hardlink_to
           |dump|safe_dump|dump_all|safe_dump_all|commit|executemany|executescript|backup)\s*\(
    | \b(?:os\.(?:remove|unlink|rename|renames|replace|rmdir|removedirs|makedirs|mkdir
                  |chmod|chown|symlink|link|kill|system|popen)
           |shutil\.(?:rmtree|move|copy\w*|chown|make_archive|unpack_archive)
           |subprocess\.(?:run|Popen|call|check_call|check_output|getoutput|getstatusoutput)
           |requests\.(?:post|put|patch|delete)
           |httpx\.(?:post|put|patch|delete)
           |urllib\.request\.urlretrieve)\b
    """,
    re.X,
)

#: Strict Python file-open mode pattern (including ``tarfile`` ``:`` and ``|``
#: streaming compression modes) so filenames like ``Image.open("raw_chart.png")``
#: are never misread as modes.
_FILE_MODE_RE = re.compile(r"^[rbtUwax+]+(?:[:|](?:gz|bz2|xz|\*)?)?$")
#: Read-only curl HTTP methods permitted with ``-X``/``--request``.
_CURL_READONLY_METHODS: frozenset[str] = frozenset({"GET", "HEAD"})
#: Read-only Python HTTP client methods permitted with ``.request(...)``.
_HTTP_READONLY_METHODS: frozenset[str] = frozenset({"GET", "HEAD"})
#: Curl long flags that write local files, upload/send mutating payloads, or
#: read external option files that can hide mutating flags.
_CURL_MUTATING_LONG_FLAGS: frozenset[str] = frozenset(
    {
        "--data",
        "--data-ascii",
        "--data-binary",
        "--data-raw",
        "--data-urlencode",
        "--json",
        "--form",
        "--form-string",
        "--form-escape",
        "--upload-file",
        "--output",
        "--output-dir",
        "--remote-name",
        "--remote-name-all",
        "--remote-header-name",
        "--cookie-jar",
        "--dump-header",
        "--trace",
        "--trace-ascii",
        "--config",
        "--quote",
        "--stderr",
        "--etag-save",
        "--hsts",
        "--alt-svc",
        "--mail-from",
        "--mail-rcpt",
    }
)
_CURL_MUTATING_SHORT_FLAGS: frozenset[str] = frozenset(
    {"d", "F", "T", "o", "O", "c", "D", "J", "K", "Q"}
)
#: Read-only curl short flags that consume the following argument token.
_CURL_READONLY_VALUE_SHORT_FLAGS: frozenset[str] = frozenset(
    {"H", "A", "e", "b", "u", "U", "m", "w", "x", "r", "y", "Y", "z", "E", "t"}
)
_CURL_READONLY_VALUE_LONG_FLAGS: frozenset[str] = frozenset(
    {
        "--header",
        "--user-agent",
        "--referer",
        "--cookie",
        "--user",
        "--proxy-user",
        "--max-time",
        "--connect-timeout",
        "--write-out",
        "--proxy",
        "--range",
        "--resolve",
        "--cacert",
        "--capath",
        "--cert",
        "--key",
        "--interface",
        "--max-redirs",
        "--retry",
        "--retry-delay",
        "--retry-max-time",
    }
)

#: Python ``eval`` AST classifier sets.
_EVAL_MUTATING_METHODS: frozenset[str] = frozenset(
    {
        "write_text",
        "write_bytes",
        "write",
        "writelines",
        "save",
        "savefig",
        "imwrite",
        "imsave",
        "savetxt",
        "savez",
        "savez_compressed",
        "ez_save",
        "to_csv",
        "to_excel",
        "to_parquet",
        "to_json",
        "to_html",
        "to_markdown",
        "to_pickle",
        "to_sql",
        "to_feather",
        "to_hdf",
        "to_xml",
        "to_latex",
        "to_stata",
        "write_videofile",
        "write_audiofile",
        "unlink",
        "rmdir",
        "touch",
        "mkdir",
        "rename",
        "chmod",
        "lchmod",
        "symlink_to",
        "hardlink_to",
        "dump",
        "safe_dump",
        "dump_all",
        "safe_dump_all",
        "commit",
        "executemany",
        "executescript",
        "backup",
        "extract",
        "extractall",
        "writestr",
    }
)
_EVAL_NON_MUTATING_WRITE_CALLS: frozenset[str] = frozenset({"sys.stdout.write", "sys.stderr.write"})
_EVAL_MUTATING_DOTTED_FUNCS: frozenset[str] = frozenset(
    {
        "exec",
        "builtins.exec",
        "eval",
        "builtins.eval",
        "os.remove",
        "os.unlink",
        "os.rename",
        "os.renames",
        "os.replace",
        "os.rmdir",
        "os.removedirs",
        "os.makedirs",
        "os.mkdir",
        "os.chmod",
        "os.chown",
        "os.lchmod",
        "os.lchown",
        "os.symlink",
        "os.link",
        "os.truncate",
        "os.utime",
        "os.kill",
        "os.killpg",
        "os.system",
        "os.popen",
        "os.mkfifo",
        "os.mknod",
        "os.execv",
        "os.execve",
        "os.execvp",
        "os.execvpe",
        "os.execl",
        "os.execle",
        "os.execlp",
        "os.execlpe",
        "os.spawnv",
        "os.spawnve",
        "os.spawnvp",
        "os.spawnvpe",
        "os.spawnl",
        "os.spawnle",
        "os.spawnlp",
        "os.spawnlpe",
        "pathlib.Path.replace",
        "Path.replace",
        "PosixPath.replace",
        "WindowsPath.replace",
        "shutil.rmtree",
        "shutil.move",
        "shutil.chown",
        "shutil.make_archive",
        "shutil.unpack_archive",
        "requests.post",
        "requests.put",
        "requests.patch",
        "requests.delete",
        "httpx.post",
        "httpx.put",
        "httpx.patch",
        "httpx.delete",
        "urllib.request.urlretrieve",
        "webbrowser.open",
        "webbrowser.open_new",
        "webbrowser.open_new_tab",
        "cv2.imwrite",
        "imageio.imwrite",
        "imageio.v3.imwrite",
        "matplotlib.pyplot.imsave",
        "numpy.savetxt",
        "numpy.savez",
        "numpy.savez_compressed",
        "yaml.dump",
        "yaml.safe_dump",
        "yaml.dump_all",
        "yaml.safe_dump_all",
        "json.dump",
        "pickle.dump",
    }
)
_EVAL_SUBPROCESS_FUNCS: frozenset[str] = frozenset(
    {
        "subprocess.run",
        "subprocess.Popen",
        "subprocess.call",
        "subprocess.check_call",
        "subprocess.check_output",
        "subprocess.getoutput",
        "subprocess.getstatusoutput",
    }
)
#: ``shelve`` / ``dbm`` open helpers use ``flag`` (``"r"``/``"w"``/``"c"``/``"n"``)
#: rather than standard Python file modes, and ``shelve.open`` defaults to ``"c"``.
_EVAL_DBM_OPEN_FUNCS: frozenset[str] = frozenset(
    {
        "shelve.open",
        "dbm.open",
        "dbm.ndbm.open",
        "dbm.gnu.open",
        "dbm.dumb.open",
        "dbm.sqlite3.open",
    }
)
_EVAL_PATH_OPEN_FUNCS: frozenset[str] = frozenset(
    {
        "open",
        "builtins.open",
        "io.open",
        "codecs.open",
        "gzip.open",
        "bz2.open",
        "lzma.open",
        "tarfile.open",
        "wave.open",
        "zipfile.ZipFile",
        "ZipFile",
        "tarfile.TarFile",
        "TarFile",
    }
)
_EVAL_NON_PATH_OPEN_MODULES: frozenset[str] = frozenset(
    {
        "Image",
        "PIL.Image",
        "fitz",
        "pymupdf",
        "pdfplumber",
        "tarfile",
        "gzip",
        "bz2",
        "lzma",
        "io",
        "codecs",
        "wave",
        "shelve",
        "dbm",
        "webbrowser",
    }
)
_EVAL_HTTP_RECEIVER_HINTS: tuple[str, ...] = ("http", "client", "session", "req", "api")
_EVAL_HTTP_CLIENT_CONSTRUCTORS: frozenset[str] = frozenset(
    {
        "requests.Session",
        "requests.session",
        "httpx.Client",
        "httpx.AsyncClient",
        "http.client.HTTPConnection",
        "http.client.HTTPSConnection",
        "aiohttp.ClientSession",
        "urllib3.PoolManager",
        "urllib3.ProxyManager",
        "urllib3.HTTPConnectionPool",
        "urllib3.HTTPSConnectionPool",
        "urllib3.connection_from_url",
    }
)
_EVAL_HTTP_CALL_KWARGS: frozenset[str] = frozenset(
    {"json", "headers", "files", "cookies", "auth", "timeout", "url"}
)
_SQL_MUTATING_KEYWORD_RE = re.compile(
    r"\b(?:INSERT|UPDATE|DELETE|CREATE|DROP|ALTER|VACUUM|ATTACH|DETACH|MERGE|"
    r"TRUNCATE|GRANT|REVOKE|REINDEX)\b|\bREPLACE\s+INTO\b",
    re.IGNORECASE,
)
_SQL_SELECT_HEAD_RE = re.compile(r"^SELECT(?:\s|\(|$)", re.IGNORECASE)
_SQL_EXPLAIN_HEAD_RE = re.compile(r"^EXPLAIN\s", re.IGNORECASE)
_SQL_PRAGMA_HEAD_RE = re.compile(r"^PRAGMA\s", re.IGNORECASE)
_SQL_WITH_HEAD_RE = re.compile(r"^WITH\s", re.IGNORECASE)
_SQL_SELECT_INTO_RE = re.compile(r"\bINTO\b", re.IGNORECASE)
_SQL_MUTATING_PRAGMA_RE = re.compile(
    r"^PRAGMA\s+(?:[A-Za-z_][A-Za-z0-9_]*\.)?"
    r"(?:optimize|incremental_vacuum|wal_checkpoint|shrink_memory)\b",
    re.IGNORECASE,
)
_SQL_BARE_PRAGMA_RE = re.compile(
    r"^PRAGMA\s+(?:[A-Za-z_][A-Za-z0-9_]*\.)?[A-Za-z_][A-Za-z0-9_]*$",
    re.IGNORECASE,
)
_SQL_CALL_PRAGMA_RE = re.compile(
    r"^PRAGMA\s+(?:[A-Za-z_][A-Za-z0-9_]*\.)?([A-Za-z_][A-Za-z0-9_]*)\s*\([^()]*\)$",
    re.IGNORECASE,
)
#: SQLite PRAGMAs that accept a parenthesized argument solely to query metadata
#: or run read-only checks. All other ``PRAGMA name(val)`` forms set state
#: (equivalent to ``PRAGMA name = val``) and are classified as mutating.
_SQL_READONLY_CALL_PRAGMAS: frozenset[str] = frozenset(
    {
        "table_info",
        "table_xinfo",
        "table_list",
        "index_list",
        "index_info",
        "index_xinfo",
        "foreign_key_list",
        "foreign_key_check",
        "database_list",
        "collation_list",
        "function_list",
        "module_list",
        "pragma_list",
        "compile_options",
        "integrity_check",
        "quick_check",
        "stats",
    }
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
class _StoredGuardrailBlock:
    """Internal pre-truncation guardrail refusal record for render-time scrubbing."""

    rule: str
    raw_target: str


@dataclass(frozen=True)
class GitActivitySnapshot:
    """Bounded git repository status captured at turn end."""

    branch: str | None = None
    commits: tuple[str, ...] = ()
    dirty_files: tuple[str, ...] = ()
    pushed_refs: tuple[str, ...] = ()
    diff_stat: str | None = None

    @property
    def has_activity(self) -> bool:
        return bool(
            self.branch or self.commits or self.dirty_files or self.pushed_refs or self.diff_stat
        )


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


def _is_ephemeral_or_lock_filename(name: str) -> bool:
    """Return True for dot-prefixed files, Office locks, Emacs autosaves, and temp/swap files.

    Catches WPS/LibreOffice locks (``.~q1_board_deck.pptx``, ``.~lock.*``),
    Microsoft Office owner locks (``~$budget.xlsx``), Emacs locks/autosaves
    (``.#file``, ``#file#``), macOS AppleDouble/metadata (``._file``,
    ``.DS_Store``), and temp/swap/download artifacts (``.tmp``, ``.part``,
    ``.swp``, ``.swo``, ``.bak``, ``~``).
    """
    base = os.path.basename((name or "").strip())
    if not base:
        return False
    if base.startswith(".") or base.startswith("~$"):
        return True
    return base.lower().endswith(_EPHEMERAL_OR_LOCK_SUFFIXES)


is_ephemeral_or_lock_filename = _is_ephemeral_or_lock_filename


def _is_xdg_template_path(rel_path: str) -> bool:
    """Return True when ``rel_path`` sits under Linux XDG's ``Templates/`` stub directory.

    Matches exact capitalized ``Templates`` / ``Templates/...`` only so ordinary
    project directories named lowercase ``templates/`` (e.g. Jinja/HTML templates)
    are never excluded.
    """
    cleaned = (rel_path or "").strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    cleaned = cleaned.lstrip("/")
    return cleaned == "Templates" or cleaned.startswith("Templates/")


is_xdg_template_path = _is_xdg_template_path


def _canonical_backup_key(path: Path | str) -> str:
    """Return a canonical resolved path string used to key pre-mutation backups."""
    expanded = Path(path).expanduser()
    try:
        return os.path.realpath(str(expanded))
    except OSError:
        return str(expanded)


def _maybe_copy_pre_mutation_backup(
    disk_path: Path,
    backup_dir: Path | None,
    backups: dict[str, Path],
    *,
    max_backups: int = PRE_MUTATION_BACKUP_MAX_COUNT,
    max_bytes: int = PRE_MUTATION_BACKUP_MAX_BYTES,
    allowed_extensions: frozenset[str] = PRE_MUTATION_BACKUP_EXTENSIONS,
) -> Path | None:
    """Copy a pristine pre-mutation deliverable into ``backup_dir`` when eligible.

    Bounded to ``max_backups`` files per turn and ``<= max_bytes`` per file,
    deduplicated by canonical resolved path, collision-free across identically
    named files in different subdirectories, and never raises on ``OSError``.
    """
    if backup_dir is None or max_backups <= 0:
        return None
    if disk_path.suffix.lower() not in allowed_extensions:
        return None
    canon = _canonical_backup_key(disk_path)
    existing = backups.get(canon)
    if existing is not None:
        return existing
    if len(backups) >= max_backups:
        return None
    try:
        if is_link(disk_path):
            return None
        st = disk_path.stat()
        if not stat.S_ISREG(st.st_mode) or st.st_size <= 0 or st.st_size > max_bytes:
            return None
        real_backup_root = Path(os.path.realpath(str(backup_dir)))
        try:
            Path(canon).relative_to(real_backup_root)
            return None
        except ValueError:
            pass
        if is_link(backup_dir):
            return None
        backup_dir.mkdir(parents=True, exist_ok=True)
        sha8 = hashlib.sha256(canon.encode("utf-8", errors="replace")).hexdigest()[:8]
        safe_base = Path(disk_path.name).name
        dest = backup_dir / f"{sha8}_{safe_base}"
        # Guard against both regular collisions and dangling symlinks inside
        # ``backup_dir`` (``Path.exists()`` is False for dangling symlinks).
        if os.path.lexists(dest) or is_link(dest):
            fd, unique_name = tempfile.mkstemp(
                prefix=f"{sha8}_",
                suffix=f"_{safe_base}",
                dir=str(backup_dir),
            )
            os.close(fd)
            dest = Path(unique_name)
        # Copy data only (never ``copy2``) so read-only ``0o444`` source bits
        # are not preserved onto backups (keeping Windows ``rmtree`` reliable).
        shutil.copyfile(disk_path, dest)
    except OSError:
        return None
    backups[canon] = dest
    return dest


def cleanup_pre_mutation_backups(backup_dir: Path | str | None) -> None:
    """Remove the dedicated per-turn pre-mutation backup directories safely."""
    if backup_dir is None:
        return
    try:
        target = Path(backup_dir)
        if target.name not in (PRE_MUTATION_BACKUP_DIRNAME, PRE_MUTATION_MARKUP_BACKUP_DIRNAME):
            return
        dirs_to_remove: list[Path] = [target]
        if target.name == PRE_MUTATION_BACKUP_DIRNAME:
            dirs_to_remove.append(target.parent / PRE_MUTATION_MARKUP_BACKUP_DIRNAME)
        for d in dirs_to_remove:
            # Never pass symlinks to shutil.rmtree (avoids OSError and traversal).
            if not is_link(d) and d.is_dir():
                shutil.rmtree(d, ignore_errors=True)
    except OSError:
        pass


def resolve_workspace_walk_roots(
    cwd: Path,
    *,
    home_dir: Path | None = None,
) -> tuple[tuple[Path, ...], bool]:
    """Return ``(walk_roots, is_home_scoped)`` shared by baseline and delta walks.

    When ``cwd`` resolves to the user's home directory, passive workspace scans
    are strictly bounded to existing non-symlink user-deliverable folders under
    :data:`HOME_PASSIVE_DISCOVERY_DIRS` so shared/runtime directories
    (``~/workspace``, ``~/scratch``, ``~/.cache``, ``~/Library``) are never
    walked and cannot cause baseline truncation.
    """
    resolved_cwd = Path(os.path.realpath(str(cwd.expanduser())))
    home_base = home_dir if home_dir is not None else Path.home()
    resolved_home = Path(os.path.realpath(str(home_base.expanduser())))
    if resolved_cwd == resolved_home:
        roots: list[Path] = []
        for name in HOME_PASSIVE_DISCOVERY_DIRS:
            candidate = resolved_home / name
            try:
                if is_link(candidate) or not candidate.is_dir():
                    continue
                real_candidate = Path(os.path.realpath(str(candidate)))
                if not real_candidate.is_relative_to(resolved_home):
                    continue
                roots.append(real_candidate)
            except OSError:
                continue
        return tuple(roots), True
    return (resolved_cwd,), False


@dataclass
class _WorkspaceBfsState:
    scanned: int = 0
    truncated: bool = False


def _walk_workspace_files_bfs(
    roots: Sequence[Path],
    *,
    cwd: Path,
    deadline: float,
    dentry_limit: int,
    state: _WorkspaceBfsState,
    max_depth: int | None = None,
    skip_dot_dirs: bool = False,
) -> Iterator[os.DirEntry[str]]:
    """Yield candidate regular files in ONE shared deterministic order for baseline & delta.

    Baseline completeness is only meaningful if ``capture_workspace_baseline`` and
    ``snapshot_workspace_delta`` visit the exact same directories and files with
    the exact same skip rules: otherwise a file skipped by baseline but visited by
    delta has no baseline entry and looks ``new`` to mtime comparison. Both callers
    therefore drive this single walk and must never diverge on eligibility rules.

    Order: root ``Desktop``/``Documents`` priority subtrees, then non-hidden user
    directories (BFS), then dot-directories last (skipping ``SKIP_DIR_NAMES``,
    symlinks, trash, runtime subpaths, XDG ``Templates``, and ephemeral/lock names).
    When ``skip_dot_dirs=True``, both dotfiles and dotdirs are skipped; when
    ``max_depth`` is set, regular files at ``depth`` are still yielded while
    subdirectories deeper than ``max_depth`` are not enqueued.
    """
    root_paths: set[Path] = set(roots)
    root_set_str = {str(r) for r in roots}
    visited_dirs: set[str] = set(root_set_str)
    priority_rank = {name: idx for idx, name in enumerate(_BASELINE_PRIORITY_ROOT_DIRS)}
    priority_dirs: deque[tuple[Path, int]] = deque()
    user_dirs: deque[tuple[Path, int]] = deque()
    dot_dirs: deque[tuple[Path, int]] = deque()
    if len(roots) > 1:
        # Home-scoped multi-root walk: keep Desktop/Documents subtrees in the
        # priority queue so a large Downloads/ folder never starves them.
        for r in roots:
            if r.name in priority_rank:
                priority_dirs.append((r, 0))
            else:
                user_dirs.append((r, 0))
    else:
        for r in roots:
            user_dirs.append((r, 0))

    while priority_dirs or user_dirs or dot_dirs:
        if state.scanned >= dentry_limit or time.monotonic() >= deadline:
            state.truncated = True
            return
        is_priority = False
        if priority_dirs:
            current_dir, depth = priority_dirs.popleft()
            is_priority = True
        elif user_dirs:
            current_dir, depth = user_dirs.popleft()
        else:
            current_dir, depth = dot_dirs.popleft()
        is_root = current_dir in root_paths
        root_priority_children: list[tuple[int, Path]] = []
        root_other_children: list[tuple[str, Path]] = []
        try:
            with os.scandir(current_dir) as it:
                for entry in it:
                    state.scanned += 1
                    if state.scanned > dentry_limit or time.monotonic() >= deadline:
                        state.truncated = True
                        return
                    entry_name = entry.name
                    if entry_name in SKIP_DIR_NAMES:
                        continue
                    if skip_dot_dirs and entry_name.startswith("."):
                        continue
                    try:
                        if is_link(entry):
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            if max_depth is not None and depth >= max_depth:
                                continue
                            if is_root and entry_name in _BASELINE_SKIP_ROOT_DIRS:
                                continue
                            child_dir = Path(entry.path)
                            if _is_trash_dir(child_dir) or _is_skipped_runtime_dir(child_dir):
                                continue
                            dir_norm = _normalize_path_str(entry.path, cwd)
                            if dir_norm and _is_xdg_template_path(dir_norm):
                                continue
                            dir_key = str(child_dir)
                            if dir_key in visited_dirs:
                                continue
                            visited_dirs.add(dir_key)
                            next_depth = depth + 1
                            if entry_name.startswith("."):
                                dot_dirs.append((child_dir, next_depth))
                            elif is_root and len(roots) == 1 and entry_name in priority_rank:
                                root_priority_children.append(
                                    (priority_rank[entry_name], child_dir)
                                )
                            elif is_priority:
                                # Keep nested subdirs of Desktop/Documents inside
                                # the priority queue so noisy siblings (e.g. a
                                # 600-file Downloads/) never starve them.
                                priority_dirs.append((child_dir, next_depth))
                            elif is_root and len(roots) == 1:
                                root_other_children.append((entry_name.lower(), child_dir))
                            else:
                                user_dirs.append((child_dir, next_depth))
                        elif entry.is_file(follow_symlinks=False):
                            if _is_ephemeral_or_lock_filename(entry_name):
                                continue
                            yield entry
                    except OSError:
                        continue
        except OSError:
            continue

        if is_root and len(roots) == 1:
            next_depth = depth + 1
            for _, child_dir in sorted(root_priority_children, key=lambda item: item[0]):
                priority_dirs.append((child_dir, next_depth))
            for _, child_dir in sorted(root_other_children, key=lambda item: item[0]):
                user_dirs.append((child_dir, next_depth))


def capture_pre_step_path_stats(
    candidates: Iterable[str],
    cwd: Path | str | None,
    *,
    secrets: Sequence[str] = (),
    limit: int = 64,
) -> dict[str, tuple[int, int] | None]:
    """Capture pre-tool ``(mtime_ns, size)`` for path candidates under ``cwd``.

    Keys match ``_record_extracted_path``'s normalized/scrubbed forms. A ``None``
    value means the path was checked and did not exist as a regular file before
    this specific tool call (distinct from a key absent because not measured).
    """
    cwd_path = Path(cwd).expanduser() if cwd is not None else None
    stats_map: dict[str, tuple[int, int] | None] = {}
    for raw in candidates:
        if len(stats_map) >= limit:
            break
        if not isinstance(raw, str):
            continue
        cleaned = _clean_path_candidate(raw)
        if cleaned is None or _is_sensitive_candidate(cleaned, cwd_path):
            continue
        normalized = _normalize_path_str(cleaned, cwd_path)
        if (
            not normalized
            or _has_skipped_path_segment(normalized)
            or _is_sensitive_candidate(normalized, cwd_path)
        ):
            continue
        scrubbed_norm = scrub_secrets(normalized, secrets).strip() if secrets else normalized
        try:
            expanded = Path(cleaned).expanduser()
            disk_path = (
                expanded
                if expanded.is_absolute()
                else ((cwd_path / expanded) if cwd_path is not None else expanded)
            )
            st = disk_path.stat()
            sig: tuple[int, int] | None = (
                (st.st_mtime_ns, st.st_size) if stat.S_ISREG(st.st_mode) else None
            )
        except OSError:
            sig = None
        stats_map[normalized] = sig
        if scrubbed_norm and scrubbed_norm != normalized:
            stats_map[scrubbed_norm] = sig
    return stats_map


def capture_workspace_baseline(
    cwd: Path | str,
    *,
    max_entries: int = DEFAULT_BASELINE_MAX_ENTRIES,
    max_wall_ms: float = DEFAULT_BASELINE_MAX_WALL_MS,
    max_fingerprints: int = DEFAULT_BASELINE_MAX_FINGERPRINTS,
    backup_dir: Path | str | None = None,
    backups_out: dict[str, Path] | None = None,
    markup_backups_out: dict[str, Path] | None = None,
    max_backups: int = PRE_MUTATION_BACKUP_MAX_COUNT,
    max_backup_bytes: int = PRE_MUTATION_BACKUP_MAX_BYTES,
    complete_out: list[bool] | None = None,
) -> tuple[dict[str, tuple[int, int]], dict[str, StructuralFingerprint]]:
    """Bounded off-loop turn-start snapshot of workspace file stats & structural fingerprints.

    Uses the same BFS walk and skip rules as ``snapshot_workspace_delta`` within
    ``max_entries`` and ``max_wall_ms``, returning ``(baseline_stats,
    initial_fingerprints)`` (2-tuple signature kept for existing callers). When
    ``complete_out`` is a list, appends ``True`` iff the walk finished without
    truncation (every eligible file baselined) else ``False``; callers must fail
    closed on passive mtime discovery when the baseline is incomplete. Captures up
    to ``max_fingerprints`` structural fingerprints for existing ``.pptx``,
    ``.xlsx``/``.xlsm``, ``.docx``, and ``.tex`` deliverables.
    """
    scan_start = time.monotonic()
    budget_s = max(0.001, float(max_wall_ms) / 1000.0)
    deadline = scan_start + budget_s
    entry_limit = max(1, int(max_entries))
    fp_limit = max(0, int(max_fingerprints))
    fp_reserve_s = min(0.100, budget_s * 0.25) if fp_limit > 0 else 0.0

    try:
        cwd_path = Path(cwd).expanduser()
        if not cwd_path.is_dir():
            if complete_out is not None:
                complete_out.append(False)
            return {}, {}
        resolved_cwd = Path(os.path.realpath(str(cwd_path)))
    except OSError:
        if complete_out is not None:
            complete_out.append(False)
        return {}, {}

    walk_roots, is_home_scoped = resolve_workspace_walk_roots(resolved_cwd)
    if is_home_scoped and not walk_roots:
        if complete_out is not None:
            complete_out.append(True)
        return {}, {}

    baseline_stats: dict[str, tuple[int, int]] = {}
    fp_candidates: list[tuple[str, Path]] = []
    odf_backup_candidates: list[Path] = []
    markup_backup_candidates: list[Path] = []
    state = _WorkspaceBfsState()

    for entry in _walk_workspace_files_bfs(
        walk_roots,
        cwd=resolved_cwd,
        deadline=deadline,
        dentry_limit=entry_limit,
        state=state,
        max_depth=HOME_PASSIVE_DISCOVERY_MAX_DEPTH if is_home_scoped else None,
        skip_dot_dirs=is_home_scoped,
    ):
        entry_name = entry.name
        try:
            if _is_sensitive_path(entry.path):
                continue
            rel_path = _normalize_path_str(entry.path, resolved_cwd)
            if not rel_path or _is_xdg_template_path(rel_path) or _is_sensitive_path(rel_path):
                continue
            st = entry.stat(follow_symlinks=False)
            baseline_stats[rel_path] = (st.st_mtime_ns, st.st_size)
            entry_suffix = Path(entry_name).suffix.lower()
            if (
                fp_limit > 0
                and len(fp_candidates) < fp_limit
                and entry_suffix in STRUCTURAL_FINGERPRINT_EXTENSIONS
            ):
                fp_candidates.append((rel_path, Path(entry.path)))
            elif (
                backups_out is not None
                and len(odf_backup_candidates) < max_backups
                and entry_suffix in PRE_MUTATION_BACKUP_EXTENSIONS
            ):
                odf_backup_candidates.append(Path(entry.path))
            if (
                markup_backups_out is not None
                and len(markup_backup_candidates) < PRE_MUTATION_MARKUP_BACKUP_MAX_COUNT
                and entry_suffix in PRE_MUTATION_MARKUP_BACKUP_EXTENSIONS
            ):
                markup_backup_candidates.append(Path(entry.path))
        except OSError:
            continue

    initial_fingerprints: dict[str, StructuralFingerprint] = {}
    fingerprinted_ooxml: list[Path] = []
    # Fingerprinting runs after the stat walk so it can never truncate the stat
    # baseline; only the fingerprints themselves are best-effort within budget.
    fp_deadline = max(deadline, time.monotonic() + fp_reserve_s) if fp_candidates else deadline
    for rel_path, file_path in fp_candidates:
        if time.monotonic() >= fp_deadline:
            break
        fp = capture_structural_fingerprint(file_path)
        if fp is not None:
            initial_fingerprints[rel_path] = fp
            if file_path.suffix.lower() in PRE_MUTATION_BACKUP_EXTENSIONS:
                fingerprinted_ooxml.append(file_path)

    if backup_dir is not None and backups_out is not None:
        resolved_backup_dir = Path(backup_dir).expanduser()
        for file_path in (*fingerprinted_ooxml, *odf_backup_candidates):
            if len(backups_out) >= max_backups:
                break
            _maybe_copy_pre_mutation_backup(
                file_path,
                resolved_backup_dir,
                backups_out,
                max_backups=max_backups,
                max_bytes=max_backup_bytes,
            )

    if backup_dir is not None and markup_backups_out is not None and markup_backup_candidates:
        resolved_backup_dir = Path(backup_dir).expanduser()
        resolved_markup_dir = (
            resolved_backup_dir.parent / PRE_MUTATION_MARKUP_BACKUP_DIRNAME
            if resolved_backup_dir.name == PRE_MUTATION_BACKUP_DIRNAME
            else resolved_backup_dir
        )
        for file_path in markup_backup_candidates:
            if len(markup_backups_out) >= PRE_MUTATION_MARKUP_BACKUP_MAX_COUNT:
                break
            _maybe_copy_pre_mutation_backup(
                file_path,
                resolved_markup_dir,
                markup_backups_out,
                max_backups=PRE_MUTATION_MARKUP_BACKUP_MAX_COUNT,
                max_bytes=PRE_MUTATION_MARKUP_BACKUP_MAX_BYTES,
                allowed_extensions=PRE_MUTATION_MARKUP_BACKUP_EXTENSIONS,
            )

    if complete_out is not None:
        complete_out.append(not state.truncated)
    return baseline_stats, initial_fingerprints


def _format_inventory_size(size_bytes: int) -> str:
    """Render a compact human-readable file size tag for workspace inventory rows."""
    if size_bytes < 1024:
        return f"{max(0, size_bytes)}B"
    if size_bytes < 1024 * 1024:
        return f"{max(1, round(size_bytes / 1024))}KB"
    return f"{size_bytes / (1024 * 1024):.1f}MB"


def collect_workspace_inventory(
    cwd: Path | str,
    *,
    max_entries: int = 40,
    max_depth: int = 2,
    budget_ms: float = 30.0,
    secrets: Sequence[str] = (),
) -> tuple[str, ...]:
    """Bounded, zero-LLM workspace directory overview for contract verification.

    Walks non-hidden user files and subdirectories under ``cwd`` up to
    ``max_depth`` via pure-stdlib ``os.scandir`` BFS, prioritizing root
    ``Desktop/``, ``Documents/``, and ``Downloads/`` while strictly enforcing
    all sensitive-path, symlink, ephemeral/lock, trash, and runtime filters.
    """
    entry_limit = max(0, int(max_entries))
    if entry_limit == 0:
        return ()
    depth_limit = max(0, int(max_depth))

    try:
        cwd_path = Path(cwd).expanduser()
        if not cwd_path.is_dir():
            return ()
        resolved_cwd = Path(os.path.realpath(str(cwd_path)))
    except OSError:
        return ()

    deadline = time.monotonic() + max(0.001, float(budget_ms) / 1000.0)
    items: list[str] = []
    priority_dirs: deque[tuple[Path, int]] = deque()
    secondary_dirs: deque[tuple[Path, int]] = deque()
    other_dirs: deque[tuple[Path, int]] = deque([(resolved_cwd, 0)])
    visited_dirs: set[str] = {str(resolved_cwd)}
    priority_rank = {name: idx for idx, name in enumerate(_BASELINE_PRIORITY_ROOT_DIRS)}
    secondary_rank = {name: idx for idx, name in enumerate(_INVENTORY_SECONDARY_ROOT_DIRS)}
    # Bound per-directory scandir collection before sorting so huge flat dirs
    # (e.g. 50k files) respect ``budget_ms`` without eagerly materializing all dentries.
    per_dir_cap = max(entry_limit * 4, 256)
    scanned = 0

    while (priority_dirs or secondary_dirs or other_dirs) and len(items) < entry_limit:
        if scanned >= 16 and time.monotonic() >= deadline:
            break
        if priority_dirs:
            current_dir, depth = priority_dirs.popleft()
            queue_tier = "priority"
        elif secondary_dirs:
            current_dir, depth = secondary_dirs.popleft()
            queue_tier = "secondary"
        else:
            current_dir, depth = other_dirs.popleft()
            queue_tier = "other"
        is_root = depth == 0
        root_priority_children: list[tuple[int, Path]] = []
        root_secondary_children: list[tuple[int, Path]] = []
        root_other_children: list[tuple[str, Path]] = []
        raw_entries: list[os.DirEntry[str]] = []
        try:
            with os.scandir(current_dir) as it:
                dir_seen = 0
                for entry in it:
                    dir_seen += 1
                    if dir_seen % 32 == 0 and time.monotonic() >= deadline:
                        break
                    name = entry.name
                    if name in SKIP_DIR_NAMES or name.startswith("."):
                        continue
                    if len(raw_entries) < per_dir_cap or (
                        is_root and (name in priority_rank or name in secondary_rank)
                    ):
                        raw_entries.append(entry)
                    elif not is_root:
                        break
            raw_entries.sort(key=lambda e: e.name.lower())
        except OSError:
            continue

        for entry in raw_entries:
            scanned += 1
            if len(items) >= entry_limit or (scanned >= 16 and time.monotonic() >= deadline):
                break
            entry_name = entry.name
            if entry_name in SKIP_DIR_NAMES or entry_name.startswith("."):
                continue
            try:
                if is_link(entry):
                    continue
                if entry.is_dir(follow_symlinks=False):
                    if is_root and entry_name in _BASELINE_SKIP_ROOT_DIRS:
                        continue
                    child_dir = Path(entry.path)
                    if _is_trash_dir(child_dir) or _is_skipped_runtime_dir(child_dir):
                        continue
                    rel_dir = _normalize_path_str(entry.path, resolved_cwd)
                    if (
                        not rel_dir
                        or _is_xdg_template_path(rel_dir)
                        or _is_sensitive_path(entry.path)
                        or _is_sensitive_path(rel_dir)
                    ):
                        continue
                    dir_key = str(child_dir)
                    if depth < depth_limit:
                        if dir_key not in visited_dirs:
                            visited_dirs.add(dir_key)
                            if is_root:
                                rank = priority_rank.get(entry_name)
                                if rank is not None:
                                    root_priority_children.append((rank, child_dir))
                                else:
                                    sec_rank = secondary_rank.get(entry_name)
                                    if sec_rank is not None:
                                        root_secondary_children.append((sec_rank, child_dir))
                                    else:
                                        root_other_children.append((entry_name.lower(), child_dir))
                            elif queue_tier == "priority":
                                priority_dirs.append((child_dir, depth + 1))
                            elif queue_tier == "secondary":
                                secondary_dirs.append((child_dir, depth + 1))
                            else:
                                other_dirs.append((child_dir, depth + 1))
                        # List non-root project subdirectories explicitly so H1 sees
                        # nested project folders even before descending or if budget caps.
                        if not is_root:
                            items.append(scrub_secrets(f"{rel_dir}/ (dir)", secrets))
                    else:
                        items.append(scrub_secrets(f"{rel_dir}/ (dir)", secrets))
                elif entry.is_file(follow_symlinks=False):
                    if _is_ephemeral_or_lock_filename(entry_name) or _is_sensitive_path(entry.path):
                        continue
                    rel_path = _normalize_path_str(entry.path, resolved_cwd)
                    if (
                        not rel_path
                        or _is_xdg_template_path(rel_path)
                        or _is_sensitive_path(rel_path)
                    ):
                        continue
                    st = entry.stat(follow_symlinks=False)
                    items.append(
                        scrub_secrets(
                            f"{rel_path} ({_format_inventory_size(st.st_size)})",
                            secrets,
                        )
                    )
            except OSError:
                continue

        if is_root:
            for _, child_dir in sorted(root_priority_children, key=lambda item: item[0]):
                priority_dirs.append((child_dir, 1))
            for _, child_dir in sorted(root_secondary_children, key=lambda item: item[0]):
                secondary_dirs.append((child_dir, 1))
            for _, child_dir in sorted(root_other_children, key=lambda item: item[0]):
                other_dirs.append((child_dir, 1))

    return tuple(items[:entry_limit])


def _is_trash_dir(path: Path) -> bool:
    parts = path.parts
    if len(parts) >= 3 and parts[-3:] == (".local", "share", "Trash"):
        return True
    return False


def _is_skipped_runtime_dir(path: Path) -> bool:
    """Return True when ``path`` matches a noisy desktop/browser runtime prefix."""
    parts = path.parts
    for seq in _SKIP_RUNTIME_SUBPATH_PARTS:
        seq_len = len(seq)
        if len(parts) >= seq_len and parts[-seq_len:] == seq:
            return True
    if any(part in _SKIP_HOME_RUNTIME_DIRS for part in parts):
        try:
            home_dir = Path.home().resolve()
            resolved_path = path.resolve()
        except (OSError, RuntimeError):
            return False
        for name in _SKIP_HOME_RUNTIME_DIRS:
            anchored = home_dir / name
            if resolved_path == anchored or anchored in resolved_path.parents:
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
        if is_link(candidate):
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


_CMD_SUB_PLACEHOLDER = "__LOP_CMDSUB__"


def _extract_dollar_substitutions(
    command: str, *, max_depth: int = 2
) -> tuple[str, list[str]] | None:
    """Parse ``$(...)`` substitutions outside single quotes, failing closed on ambiguity.

    Returns ``(command_with_placeholder_tokens, inner_commands)`` or ``None`` on
    backticks, unclosed ``$(``, arithmetic ``$((...))`` ambiguity, empty ``$()``,
    or nesting deeper than ``max_depth``.
    """
    if max_depth < 1:
        return None
    out_chars: list[str] = []
    inner_cmds: list[str] = []
    in_single = False
    in_double = False
    idx = 0
    length = len(command)
    while idx < length:
        ch = command[idx]
        if in_single:
            out_chars.append(ch)
            if ch == "'":
                in_single = False
            idx += 1
            continue
        if ch == "\\":
            if idx + 1 >= length:
                return None
            out_chars.append(ch)
            out_chars.append(command[idx + 1])
            idx += 2
            continue
        if ch == "'" and not in_double:
            in_single = True
            out_chars.append(ch)
            idx += 1
            continue
        if ch == '"':
            in_double = not in_double
            out_chars.append(ch)
            idx += 1
            continue
        if ch == "`":
            return None
        if ch == "$" and idx + 1 < length and command[idx + 1] == "(":
            # Reject arithmetic expansion ``$((...))`` (ambiguous syntax / side effects).
            if idx + 2 < length and command[idx + 2] == "(":
                return None
            idx += 2
            inner_start = idx
            paren_depth = 1
            sub_depth = 1
            sub_single = False
            sub_double = False
            while idx < length and paren_depth > 0:
                sc = command[idx]
                if sub_single:
                    if sc == "'":
                        sub_single = False
                    idx += 1
                    continue
                if sc == "\\":
                    if idx + 1 >= length:
                        return None
                    idx += 2
                    continue
                if sc == "'" and not sub_double:
                    sub_single = True
                    idx += 1
                    continue
                if sc == '"':
                    sub_double = not sub_double
                    idx += 1
                    continue
                if sc == "`":
                    return None
                if sc == "$" and idx + 1 < length and command[idx + 1] == "(":
                    if idx + 2 < length and command[idx + 2] == "(":
                        return None
                    sub_depth += 1
                    if sub_depth > max_depth:
                        return None
                    paren_depth += 1
                    idx += 2
                    continue
                if not sub_double:
                    if sc == "(":
                        paren_depth += 1
                    elif sc == ")":
                        paren_depth -= 1
                        if paren_depth == 0:
                            break
                elif sc == ")":
                    # Inside double quotes, ')' is literal unless closing nothing.
                    pass
                idx += 1
            if paren_depth != 0 or idx >= length or sub_single or sub_double:
                return None
            inner = command[inner_start:idx].strip()
            if not inner:
                return None
            inner_cmds.append(inner)
            out_chars.append(_CMD_SUB_PLACEHOLDER)
            idx += 1  # consume closing ')'
            continue
        out_chars.append(ch)
        idx += 1
    if in_single or in_double:
        return None
    return "".join(out_chars), inner_cmds


@dataclass(frozen=True)
class _ShellToken:
    value: str
    is_op: bool = False
    adjacent_prev: bool = False


def _tokenize_shell(
    command: str,
    *,
    heredoc_bodies_out: list[str] | None = None,
) -> list[_ShellToken]:
    """Quote-aware POSIX shell tokenizer preserving unquoted operators and newlines.

    Unquoted newlines emit a ``"\\n"`` segment-separator operator (respecting
    backslash line continuations and skipping ``<<`` / ``<<-`` heredoc bodies)
    so newline-separated multi-line shell scripts split into per-command
    segments just like ``;``-separated commands. When ``heredoc_bodies_out`` is
    provided, each consumed heredoc body is appended in source order. Raises
    ``ValueError`` on unterminated quotes or trailing escapes.
    """
    tokens: list[_ShellToken] = []
    idx = 0
    length = len(command)
    two_char_ops = ("&&", "||", "|&", ">>", ">&", "&>", ">|", "<<", "<>")
    one_char_ops = frozenset({";", "&", "|", ">", "<"})
    prev_was_space = True
    pending_heredocs: list[tuple[str, bool]] = []
    expect_heredoc_strip: bool | None = None

    while idx < length:
        ch = command[idx]
        if ch == "\\" and idx + 1 < length:
            # Backslash line continuation joins lines inside the same command segment.
            if command[idx + 1] == "\n":
                prev_was_space = True
                idx += 2
                continue
            if command[idx + 1] == "\r" and idx + 2 < length and command[idx + 2] == "\n":
                prev_was_space = True
                idx += 3
                continue
        if ch in " \t\r":
            prev_was_space = True
            idx += 1
            continue
        if ch == "\n":
            expect_heredoc_strip = None
            tokens.append(_ShellToken("\n", is_op=True, adjacent_prev=False))
            prev_was_space = True
            idx += 1
            if pending_heredocs:
                # Consume queued heredoc bodies verbatim so literal lines inside
                # heredocs (e.g. README/script text) are never parsed as commands.
                for delim, strip_tabs in pending_heredocs:
                    body_lines: list[str] = []
                    while idx < length:
                        nl = command.find("\n", idx)
                        if nl == -1:
                            line = command[idx:]
                            idx = length
                        else:
                            line = command[idx:nl]
                            idx = nl + 1
                        candidate = line.rstrip("\r")
                        if strip_tabs:
                            candidate = candidate.lstrip("\t")
                        if candidate == delim:
                            break
                        if heredoc_bodies_out is not None:
                            body_lines.append(candidate)
                    if heredoc_bodies_out is not None:
                        heredoc_bodies_out.append("\n".join(body_lines))
                pending_heredocs.clear()
            continue
        if ch == "#":
            # Unquoted comment runs to end of line.
            while idx < length and command[idx] != "\n":
                idx += 1
            prev_was_space = True
            continue
        # Unquoted operators.
        if command[idx : idx + 3] == "<<<":
            expect_heredoc_strip = None
            tokens.append(_ShellToken("<<<", is_op=True, adjacent_prev=not prev_was_space))
            idx += 3
            prev_was_space = False
            continue
        if command[idx : idx + 3] == "<<-":
            expect_heredoc_strip = True
            tokens.append(_ShellToken("<<", is_op=True, adjacent_prev=not prev_was_space))
            idx += 3
            prev_was_space = False
            continue
        if idx + 1 < length and command[idx : idx + 2] in two_char_ops:
            op = command[idx : idx + 2]
            expect_heredoc_strip = False if op == "<<" else None
            tokens.append(_ShellToken(op, is_op=True, adjacent_prev=not prev_was_space))
            idx += 2
            prev_was_space = False
            continue
        if ch in one_char_ops:
            expect_heredoc_strip = None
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
                if command[idx + 1] == "\n":
                    idx += 2
                elif command[idx + 1] == "\r" and idx + 2 < length and command[idx + 2] == "\n":
                    idx += 3
                else:
                    buf.append(command[idx + 1])
                    idx += 2
            else:
                buf.append(c)
                idx += 1
        word_val = "".join(buf)
        if expect_heredoc_strip is not None:
            if word_val:
                pending_heredocs.append((word_val, expect_heredoc_strip))
            expect_heredoc_strip = None
        tokens.append(_ShellToken(word_val, is_op=False, adjacent_prev=adjacent_prev))
        prev_was_space = False
    return tokens


def _split_shell_segments_with_ops(
    tokens: Sequence[_ShellToken],
) -> list[tuple[str | None, list[_ShellToken]]]:
    """Split shell tokens on segment operators, preserving the preceding operator."""
    segments: list[tuple[str | None, list[_ShellToken]]] = []
    current: list[_ShellToken] = []
    preceding_op: str | None = None
    for tok in tokens:
        if tok.is_op and tok.value in _SHELL_SEGMENT_OPS:
            if current:
                segments.append((preceding_op, current))
                current = []
            preceding_op = tok.value
        else:
            current.append(tok)
    if current:
        segments.append((preceding_op, current))
    return segments


def _split_shell_segments(tokens: Sequence[_ShellToken]) -> list[list[_ShellToken]]:
    """Split shell tokens on unquoted ``;``, ``&``, ``&&``, ``|``, ``||``, ``|&``, ``\\n``."""
    return [seg for _op, seg in _split_shell_segments_with_ops(tokens)]


def _extract_heredoc_bodies(command: str) -> list[str]:
    """Return consumed ``<<`` / ``<<-`` heredoc bodies in source order."""
    bodies: list[str] = []
    try:
        _tokenize_shell(command, heredoc_bodies_out=bodies)
    except ValueError:
        return []
    return bodies


def _extract_segment_words_and_check_redirects(
    segment: Sequence[_ShellToken],
    *,
    allow_temp_redirects: bool = False,
    cwd: Path | None = None,
    base_cwd: Path | None = None,
    scratchpad_dir: Path | None = None,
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
            is_temp_target = allow_temp_redirects and _is_temp_or_scratchpad_path(
                target, cwd=cwd, base_cwd=base_cwd, scratchpad_dir=scratchpad_dir
            )
            if tok.value == ">&":
                if (
                    target not in {"0", "1", "2", "-"}
                    and target not in _BENIGN_REDIRECT_TARGETS
                    and not is_temp_target
                ):
                    return words, True
            elif target not in _BENIGN_REDIRECT_TARGETS and not is_temp_target:
                return words, True
            idx += 2
            continue
        if tok.is_op and tok.value in {"<", "<<", "<<<"}:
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


def _is_mutating_curl_invocation(args: Sequence[str]) -> bool:
    """Return False only for pure HTTP GET/HEAD ``curl`` calls without local writes."""
    idx = 0
    length = len(args)
    while idx < length:
        tok = args[idx]
        if tok == "--":
            break
        if tok == "--request":
            if idx + 1 >= length:
                return True
            if args[idx + 1].strip().upper() not in _CURL_READONLY_METHODS:
                return True
            idx += 2
            continue
        if tok.startswith("--request="):
            if tok.split("=", 1)[1].strip().upper() not in _CURL_READONLY_METHODS:
                return True
            idx += 1
            continue
        if tok.startswith("--"):
            flag_name = tok.split("=", 1)[0]
            is_expand = flag_name.startswith("--expand-")
            effective_flag = f"--{flag_name[len('--expand-'):]}" if is_expand else flag_name
            if (
                flag_name in _CURL_MUTATING_LONG_FLAGS
                or effective_flag in _CURL_MUTATING_LONG_FLAGS
                or effective_flag.startswith(("--data", "--form"))
                or (is_expand and effective_flag == "--request")
            ):
                return True
            if "=" not in tok and (
                flag_name in _CURL_READONLY_VALUE_LONG_FLAGS
                or effective_flag in _CURL_READONLY_VALUE_LONG_FLAGS
            ):
                idx += 2
                continue
            idx += 1
            continue
        if tok.startswith("-") and len(tok) > 1:
            chars = tok[1:]
            consumed_next = False
            for pos, ch in enumerate(chars):
                if ch in _CURL_MUTATING_SHORT_FLAGS:
                    return True
                if ch == "X":
                    method = chars[pos + 1 :]
                    if not method:
                        if idx + 1 >= length:
                            return True
                        method = args[idx + 1]
                        consumed_next = True
                    if method.strip().upper() not in _CURL_READONLY_METHODS:
                        return True
                    break
                if ch in _CURL_READONLY_VALUE_SHORT_FLAGS:
                    if pos + 1 >= len(chars):
                        consumed_next = True
                    break
            idx += 2 if consumed_next else 1
            continue
        idx += 1
    return False


def _is_read_only_shell_segment_words(cmd: str, rest: Sequence[str]) -> bool:
    """Return True when ``(cmd, rest)`` is a strictly read-only shell command."""
    if cmd in _READ_ONLY_SHELL_BINS:
        return True
    if cmd == "curl":
        return not _is_mutating_curl_invocation(rest)
    if cmd in _AWK_BINS:
        return not _is_mutating_awk_invocation(rest)
    if cmd == "find":
        return not any(tok in _FIND_MUTATING_FLAGS for tok in rest)
    if cmd == "sed":
        return not any(tok == "-i" or tok.startswith("-i") or tok == "--in-place" for tok in rest)
    if cmd == "git":
        sub, sub_args = _git_subcommand_and_args(rest)
        if sub not in _READ_ONLY_GIT_SUBCOMMANDS:
            return False
        if sub == "branch" and _is_mutating_git_branch(sub_args):
            return False
        if sub == "tag" and _is_mutating_git_tag(sub_args):
            return False
        if sub == "remote" and any(tok in _GIT_REMOTE_MUTATING_SUBS for tok in sub_args):
            return False
        if sub == "ls-remote" and any(
            tok in {"--upload-pack", "--exec", "-u"}
            or tok.startswith(("--upload-pack=", "--exec=", "-u"))
            for tok in sub_args
        ):
            return False
        return True
    return False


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
        if _is_read_only_shell_segment_words(cmd, rest):
            continue
        return True
    return False


def _resolve_lexical_path(raw_path: str, cwd: Path | None) -> Path:
    """Resolve ``raw_path`` against ``cwd`` and normalize symlinks where possible."""
    expanded = Path(raw_path).expanduser()
    candidate = (
        expanded if expanded.is_absolute() else ((cwd / expanded) if cwd is not None else expanded)
    )
    try:
        return candidate.resolve()
    except OSError:
        return Path(os.path.abspath(str(candidate)))


def _expand_scratch_or_tmp_prefix(
    raw_path: str, *, scratchpad_dir: Path | str | None = None
) -> str:
    """Expand leading ``$LOCAL_OPERATOR_SCRATCHPAD`` and ``$TMPDIR`` without ambient env reads."""
    raw = raw_path.strip()
    if not raw or "$" not in raw:
        return raw
    if scratchpad_dir is not None:
        scratch_str = str(Path(scratchpad_dir).expanduser()).rstrip("/")
        for prefix in ("${LOCAL_OPERATOR_SCRATCHPAD}", "$LOCAL_OPERATOR_SCRATCHPAD"):
            if raw == prefix:
                return scratch_str
            if raw.startswith(prefix + "/"):
                return scratch_str + raw[len(prefix) :]
    tmp_str = tempfile.gettempdir().rstrip("/")
    for prefix in ("${TMPDIR}", "$TMPDIR"):
        if raw == prefix:
            return tmp_str
        if raw.startswith(prefix + "/"):
            return tmp_str + raw[len(prefix) :]
    return raw


def _is_temp_or_scratchpad_path(
    raw_path: str | Path,
    *,
    cwd: Path | None = None,
    base_cwd: Path | None = None,
    scratchpad_dir: Path | str | None = None,
) -> bool:
    """Return True when ``raw_path`` points inside the scratchpad or OS temp dir.

    A path inside ``cwd`` (other than ``scratchpad_dir``) is treated as a
    workspace path even when ``cwd`` itself lives under the OS temp directory
    (e.g. sandboxes or ``pytest`` ``tmp_path`` workspaces). Optional ``base_cwd``
    propagates a preceding ``cd`` target for relative resolution while keeping
    ``cwd`` strictly as the protected workspace root.
    """
    raw = str(raw_path).strip() if raw_path is not None else ""
    if not raw or _CMD_SUB_PLACEHOLDER in raw:
        return False
    expanded_raw = _expand_scratch_or_tmp_prefix(raw, scratchpad_dir=scratchpad_dir)
    if "$" in expanded_raw:
        return False
    resolve_base = base_cwd if base_cwd is not None else cwd
    resolved = _resolve_lexical_path(expanded_raw, resolve_base)
    scratch_path = Path(scratchpad_dir) if isinstance(scratchpad_dir, str) else scratchpad_dir
    if scratch_path is not None:
        try:
            scratch_root = scratch_path.expanduser().resolve()
        except OSError:
            scratch_root = scratch_path.expanduser()
        try:
            if resolved == scratch_root or resolved.is_relative_to(scratch_root):
                return True
        except ValueError:
            pass
    if cwd is not None:
        try:
            cwd_root = cwd.expanduser().resolve()
        except OSError:
            cwd_root = Path(os.path.abspath(str(cwd.expanduser())))
        try:
            if resolved == cwd_root or resolved.is_relative_to(cwd_root):
                return False
        except ValueError:
            pass
    for root_raw in (tempfile.gettempdir(), "/tmp", "/private/tmp"):
        try:
            root = Path(root_raw).resolve()
        except OSError:
            root = Path(root_raw)
        try:
            if resolved == root or resolved.is_relative_to(root):
                return True
        except ValueError:
            continue
    return False


def _strip_exe_suffix(cmd_name: str) -> str:
    return cmd_name[:-4] if cmd_name.endswith(".exe") else cmd_name


def _unwrap_shell_verify_command(words: Sequence[str]) -> tuple[str, list[str]] | None:
    """Skip leading env assignments and benign runner wrappers (``env``, ``uv run``, ``npx``)."""
    idx = 0
    n = len(words)
    # Cap wrapper unwrapping to avoid pathological loops on crafted input.
    for _ in range(8):
        while idx < n and _SHELL_ENV_ASSIGN_RE.match(words[idx]):
            idx += 1
        if idx >= n:
            return None
        cmd = _strip_exe_suffix(os.path.basename(words[idx]).lower())
        if cmd in {"command", "time"}:
            idx += 1
            while idx < n and words[idx].startswith("-"):
                idx += 1
            continue
        if cmd == "env":
            idx += 1
            while idx < n:
                tok = words[idx]
                if tok in {"-u", "--unset", "-C", "--chdir", "-S", "--split-string"}:
                    idx += 2
                    continue
                if tok.startswith("-") or _SHELL_ENV_ASSIGN_RE.match(tok):
                    idx += 1
                    continue
                break
            continue
        if cmd == "nice":
            idx += 1
            while idx < n and words[idx].startswith("-"):
                if words[idx] in {"-n", "--adjustment"}:
                    idx += 2
                else:
                    idx += 1
            continue
        if cmd in {"timeout", "gtimeout"}:
            idx += 1
            while idx < n and words[idx].startswith("-"):
                if words[idx] in {"-k", "--kill-after", "-s", "--signal"}:
                    idx += 2
                else:
                    idx += 1
            if idx < n:
                # Skip duration argument.
                idx += 1
            continue
        if cmd == "uv" and idx + 1 < n and words[idx + 1].lower() == "run":
            idx += 2
            while idx < n and words[idx].startswith("-"):
                tok = words[idx]
                if tok in {
                    "--python",
                    "-p",
                    "--with",
                    "--with-editable",
                    "--with-requirements",
                    "--project",
                    "--directory",
                    "--package",
                    "--extra",
                    "--group",
                    "--env-file",
                }:
                    idx += 2
                elif tok == "--":
                    idx += 1
                    break
                else:
                    idx += 1
            continue
        if cmd == "uvx":
            idx += 1
            while idx < n and words[idx].startswith("-"):
                tok = words[idx]
                if tok in {"--from", "--with", "--python", "-p", "--index", "--index-url"}:
                    idx += 2
                elif tok == "--":
                    idx += 1
                    break
                else:
                    idx += 1
            continue
        if cmd in {"poetry", "pipenv", "pdm", "hatch"} and idx + 1 < n and words[idx + 1] == "run":
            idx += 2
            continue
        if cmd == "bundle" and idx + 1 < n and words[idx + 1] == "exec":
            idx += 2
            continue
        if cmd in {"npx", "pnpx", "bunx"}:
            idx += 1
            while idx < n and words[idx].startswith("-"):
                tok = words[idx]
                if tok in {"-p", "--package", "-c", "--call"}:
                    idx += 2
                elif tok == "--":
                    idx += 1
                    break
                else:
                    idx += 1
            continue
        return cmd, list(words[idx + 1 :])
    return None


def _is_ruff_verify_args(args: Sequence[str]) -> bool:
    """Return True for read-only ``ruff check`` or ``ruff format --check/--diff``."""
    if not args:
        return False
    sub = args[0].lower()
    sub_args = args[1:]
    if sub == "check":
        return not any(
            tok in {"--fix", "--fix-only", "--unsafe-fixes"} or tok.startswith("--output-file")
            for tok in sub_args
        )
    if sub == "format":
        return any(tok in {"--check", "--diff"} for tok in sub_args)
    return False


def _is_python_verify_invocation(
    args: Sequence[str],
    *,
    heredoc_bodies: Sequence[str] = (),
) -> bool:
    """Return True for non-mutating Python verification/test/lint invocations."""
    idx = 0
    n = len(args)
    while idx < n:
        tok = args[idx]
        if tok == "--":
            idx += 1
            break
        if tok == "-m":
            if idx + 1 >= n:
                return False
            mod = args[idx + 1].lower()
            mod_args = args[idx + 2 :]
            if mod in _PYTHON_VERIFY_MODULES:
                return True
            if mod == "ruff":
                return _is_ruff_verify_args(mod_args)
            if mod in {"black", "isort"}:
                return any(t in {"--check", "--diff"} for t in mod_args)
            if mod in {"zipfile", "tarfile"}:
                has_read = any(t in {"-l", "--list", "-t", "--test"} for t in mod_args)
                has_write = any(
                    t in {"-c", "--create", "-e", "--extract"} or t.startswith(("-c", "-e"))
                    for t in mod_args
                )
                return has_read and not has_write
            return False
        if tok.startswith("-m") and len(tok) > 2:
            mod = tok[2:].lower()
            return mod in _PYTHON_VERIFY_MODULES
        if tok == "-c":
            if idx + 1 >= n:
                return False
            if _CMD_SUB_PLACEHOLDER in args[idx + 1]:
                return False
            return not _is_mutating_eval_code(args[idx + 1])
        if tok.startswith("-c") and len(tok) > 2:
            if _CMD_SUB_PLACEHOLDER in tok[2:]:
                return False
            return not _is_mutating_eval_code(tok[2:])
        if tok in {"-W", "-X"}:
            idx += 2
            continue
        if tok.startswith("-") and tok != "-":
            idx += 1
            continue
        # Positional script path: accept explicit test/verify/check/lint scripts
        # or stdin heredoc (``python3 - <<'PY'``) whose body is non-mutating.
        if tok == "-":
            return bool(heredoc_bodies) and all(
                _CMD_SUB_PLACEHOLDER not in body and not _is_mutating_eval_code(body)
                for body in heredoc_bodies
            )
        script_path = Path(tok)
        script_name = script_path.name.lower()
        if not script_name.endswith(".py"):
            return False
        if _PYTHON_VERIFY_SCRIPT_RE.match(script_name):
            return True
        if any(part.lower() in {"tests", "test"} for part in script_path.parts[:-1]):
            return True
        return False
    # Bare ``python3 <<'PY'`` (no script or -c argument; heredoc piped on stdin).
    if heredoc_bodies:
        return all(
            _CMD_SUB_PLACEHOLDER not in body and not _is_mutating_eval_code(body)
            for body in heredoc_bodies
        )
    return False


_READONLY_INSPECT_SHELL_BINS: frozenset[str] = frozenset(
    {"ffprobe", "mediainfo", "identify", "ss", "lsof", "pgrep", "pstree", "fc-list", "fc-match"}
)
_SQLITE_MUTATING_DOT_PREFIXES: tuple[str, ...] = (
    ".save",
    ".backup",
    ".import",
    ".output",
    ".once",
    ".restore",
    ".read",
    ".shell",
    ".system",
)


def _is_readonly_sqlite3_args(args: Sequence[str]) -> bool:
    """Return True for non-interactive read-only ``sqlite3`` query invocations."""
    value_flags = {
        "-separator",
        "--separator",
        "-newline",
        "--newline",
        "-nullvalue",
        "--nullvalue",
        "-lookaside",
        "--lookaside",
        "-maxsize",
        "--maxsize",
        "-pagesize",
        "--pagesize",
        "-nonce",
        "--nonce",
    }
    sql_chunks: list[str] = []
    positionals: list[str] = []
    idx = 0
    n = len(args)
    while idx < n:
        tok = args[idx]
        low = tok.lower()
        if tok == "--":
            positionals.extend(args[idx + 1 :])
            break
        # Reject ``-init`` (executes arbitrary SQL/dot-commands from a script
        # file) and ``-A`` / ``-append`` (archive/append mutating modes).
        if (
            tok == "-A"
            or low in {"-init", "--init", "-append", "--append"}
            or low.startswith(("-init=", "--init="))
        ):
            return False
        if low in {"-cmd", "--cmd"}:
            if idx + 1 >= n:
                return False
            sql_chunks.append(args[idx + 1])
            idx += 2
            continue
        if low.startswith(("-cmd=", "--cmd=")):
            sql_chunks.append(tok.split("=", 1)[1])
            idx += 1
            continue
        if low in value_flags:
            if idx + 1 >= n:
                return False
            idx += 2
            continue
        if tok.startswith("-") and tok != "-":
            idx += 1
            continue
        positionals.append(tok)
        idx += 1
    # ``sqlite3 <db> <sql...>``: require at least db + SQL (never bare interactive shell).
    if len(positionals) >= 2:
        sql_chunks.extend(positionals[1:])
    if not sql_chunks:
        return False
    saw_sql = False
    for chunk in sql_chunks:
        for raw_line in chunk.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("."):
                low_line = line.lower()
                if any(low_line.startswith(p) for p in _SQLITE_MUTATING_DOT_PREFIXES):
                    return False
                continue
            if not _is_readonly_sql(line):
                return False
            saw_sql = True
    return saw_sql


def _is_temp_pdftoppm_invocation(
    args: Sequence[str],
    *,
    cmd: str = "pdftoppm",
    cwd: Path | None,
    base_cwd: Path | None = None,
    scratchpad_dir: Path | None,
) -> bool:
    """Return True for ``pdftoppm``/``pdftocairo`` writing to stdout or temp/scratchpad."""
    value_flags = {
        "-f",
        "-l",
        "-r",
        "-rx",
        "-ry",
        "-scale-to",
        "-scale-to-x",
        "-scale-to-y",
        "-x",
        "-y",
        "-W",
        "-H",
        "-sz",
        "-paper",
        "-paperw",
        "-paperh",
        "-opw",
        "-upw",
        "-sep",
        "-jpegopt",
        "-tiffcompression",
        "-freetype",
        "-thinlinemode",
        "-aa",
        "-aaVector",
        "-icc",
        "-antialias",
    }
    positionals: list[str] = []
    idx = 0
    n = len(args)
    while idx < n:
        tok = args[idx]
        if tok == "--":
            positionals.extend(args[idx + 1 :])
            break
        if tok in value_flags:
            if idx + 1 >= n:
                return False
            idx += 2
            continue
        if tok.startswith("-") and tok != "-":
            idx += 1
            continue
        positionals.append(tok)
        idx += 1
    if len(positionals) == 1:
        # Only ``pdftoppm`` writes to stdout with 1 positional; ``pdftocairo``
        # derives ``<stem>-1.<ext>`` in cwd unless an explicit 2nd positional
        # (``-`` for stdout or a temp/scratchpad prefix) is given.
        return cmd == "pdftoppm"
    if len(positionals) != 2:
        return False
    out_prefix = positionals[1]
    if out_prefix == "-" and cmd == "pdftocairo":
        return True
    return _is_temp_or_scratchpad_path(
        out_prefix, cwd=cwd, base_cwd=base_cwd, scratchpad_dir=scratchpad_dir
    )


def _is_readonly_unzip_args(args: Sequence[str]) -> bool:
    """Return True for list/test/stdout-only ``unzip`` invocations."""
    has_ro_mode = False
    for tok in args:
        if not tok.startswith("-") or tok == "-":
            continue
        flags = tok[1:]
        if any(ch in flags for ch in ("d", "o", "u", "f")):
            return False
        if any(ch in flags for ch in ("l", "t", "p", "Z")):
            has_ro_mode = True
    return has_ro_mode


def _is_readonly_tar_args(args: Sequence[str]) -> bool:
    """Return True for list-only (``-t``/``--list``) ``tar`` invocations."""
    has_list = False
    for idx, tok in enumerate(args):
        if tok in {
            "-x",
            "--extract",
            "--get",
            "-c",
            "--create",
            "-r",
            "--append",
            "-u",
            "--update",
        }:
            return False
        if tok in {"-t", "--list"}:
            has_list = True
            continue
        if tok.startswith("-") and not tok.startswith("--"):
            flags = tok[1:]
            if any(ch in flags for ch in ("x", "c", "r", "u", "A", "d")):
                return False
            if "t" in flags:
                has_list = True
        elif idx == 0 and tok.isalpha() and len(tok) <= 6:
            if any(ch in tok for ch in ("x", "c", "r", "u", "A", "d")):
                return False
            if "t" in tok:
                has_list = True
    return has_list


def _is_readonly_exiftool_args(args: Sequence[str]) -> bool:
    """Return True for read-only ``exiftool`` metadata inspection."""
    for tok in args:
        if "=" in tok:
            return False
        low = tok.lower()
        if low in {
            "-overwrite_original",
            "-overwrite_original_in_place",
            "-o",
            "-w",
            "-w!",
            "-tagsfromfile",
            "-delete_original",
            "-delete_original!",
        }:
            return False
    return bool(args)


def _is_libreoffice_temp_convert(
    args: Sequence[str],
    *,
    cwd: Path | None,
    base_cwd: Path | None = None,
    scratchpad_dir: Path | None,
) -> bool:
    """Return True for headless ``libreoffice/soffice --convert-to`` writing to tmp/scratchpad."""
    has_headless = False
    has_convert = False
    outdir: str | None = None
    idx = 0
    n = len(args)
    while idx < n:
        tok = args[idx]
        low = tok.lower()
        if low == "--headless":
            has_headless = True
        elif low == "--convert-to" and idx + 1 < n:
            has_convert = True
            idx += 2
            continue
        elif low.startswith("--convert-to="):
            has_convert = True
        elif low == "--outdir" and idx + 1 < n:
            outdir = args[idx + 1]
            idx += 2
            continue
        elif low.startswith("--outdir="):
            outdir = tok.split("=", 1)[1]
        idx += 1
    if not (has_headless and has_convert and outdir):
        return False
    return _is_temp_or_scratchpad_path(
        outdir, cwd=cwd, base_cwd=base_cwd, scratchpad_dir=scratchpad_dir
    )


_WMCTRL_READONLY_FLAG_CHARS: frozenset[str] = frozenset("ldmGpxuv")
_WMCTRL_QUERY_ACTION_CHARS: frozenset[str] = frozenset("ldm")
_XDOTOOL_READONLY_SUBS: frozenset[str] = frozenset(
    {
        "getactivewindow",
        "getwindowfocus",
        "getwindowgeometry",
        "getwindowpid",
        "getwindowname",
        "search",
        "getdisplaygeometry",
        "getmouselocation",
    }
)
_XDOTOOL_SEARCH_VALUE_FLAGS: frozenset[str] = frozenset(
    {"--pid", "--screen", "--desktop", "--limit", "--maxdepth"}
)
_XDOTOOL_BOOL_FLAGS: frozenset[str] = frozenset(
    {
        "--name",
        "--class",
        "--classname",
        "--role",
        "--shell",
        "--sync",
        "--onlyvisible",
        "--all",
        "--any",
        "-h",
        "--help",
    }
)
_XDOTOOL_MUTATING_SUBS: frozenset[str] = frozenset(
    {
        "windowactivate",
        "windowfocus",
        "windowmove",
        "windowsize",
        "windowclose",
        "windowkill",
        "windowminimize",
        "windowraise",
        "windowmap",
        "windowunmap",
        "windowreparent",
        "windowstate",
        "key",
        "keydown",
        "keyup",
        "type",
        "click",
        "mousedown",
        "mouseup",
        "mousemove",
        "mousemove_relative",
        "set_window",
        "set_desktop",
        "set_num_desktops",
        "set_desktop_viewport",
        "set_desktop_for_window",
        "exec",
        "behave",
        "behave_screen_edge",
    }
)
_XDOTOOL_WINID_RE = re.compile(r"^(?:0x[0-9a-fA-F]+|\d+|%\d+|%@|@)$")


def _is_readonly_wmctrl_args(args: Sequence[str]) -> bool:
    """Return True strictly for read-only ``wmctrl`` listing/query invocations."""
    if not args:
        return False
    saw_query_action = False
    for tok in args:
        if not tok.startswith("-") or tok.startswith("--") or len(tok) < 2:
            return False
        chars = tok[1:]
        if not all(ch in _WMCTRL_READONLY_FLAG_CHARS for ch in chars):
            return False
        if any(ch in _WMCTRL_QUERY_ACTION_CHARS for ch in chars):
            saw_query_action = True
    return saw_query_action


def _is_readonly_xprop_args(args: Sequence[str]) -> bool:
    """Return True for read-only ``xprop`` property queries (rejects -set/-remove/-f/-spy)."""
    for tok in args:
        if tok in {"-set", "-remove", "-f", "-spy"} or tok.startswith(("-set=", "-remove=", "-f=")):
            return False
    return True


_XDOTOOL_SINGLE_WINDOW_QUERY_SUBS: frozenset[str] = frozenset(
    {"getwindowgeometry", "getwindowpid", "getwindowname"}
)
_XPROP_VALUE_FLAGS: frozenset[str] = frozenset(
    {"-display", "-d", "-name", "-font", "-len", "-format"}
)


def _is_segment_cmdsub_allowed(
    words: Sequence[str],
    cmd: str,
    rest: Sequence[str],
    *,
    segment: Sequence[_ShellToken],
    heredoc_bodies: Sequence[str] = (),
) -> bool:
    """Enforce a strict value-position allowlist whenever ``_CMD_SUB_PLACEHOLDER`` appears.

    Fail closed for all commands except verified non-flag value slots on
    ``xprop -id $(...)``, single-window ``xdotool`` queries, and redirect-free
    ``echo``/``printf``, preventing ``$(...)`` flag/code injection into read-only
    parsers (``python3 -c``, ``awk``, ``sed``, ``find``, ``curl``, ``git``, etc.).
    """
    if any(_CMD_SUB_PLACEHOLDER in body for body in heredoc_bodies):
        return False
    if not any(_CMD_SUB_PLACEHOLDER in w for w in words):
        return True
    # Reject placeholder inside env assignments, command wrappers, or the binary name.
    prefix_len = len(words) - len(rest)
    if any(_CMD_SUB_PLACEHOLDER in w for w in words[:prefix_len]):
        return False
    if cmd == "xprop":
        idx = 0
        n = len(rest)
        saw_id_sub = False
        while idx < n:
            tok = rest[idx]
            if tok == "-id":
                if idx + 1 >= n:
                    return False
                val = rest[idx + 1]
                if _CMD_SUB_PLACEHOLDER in val:
                    if val != _CMD_SUB_PLACEHOLDER:
                        return False
                    saw_id_sub = True
                idx += 2
                continue
            if tok in _XPROP_VALUE_FLAGS:
                if idx + 1 >= n or _CMD_SUB_PLACEHOLDER in rest[idx + 1]:
                    return False
                idx += 2
                continue
            if _CMD_SUB_PLACEHOLDER in tok:
                return False
            idx += 1
        return saw_id_sub
    if cmd == "xdotool":
        if len(rest) < 2 or rest[0].lower() not in _XDOTOOL_SINGLE_WINDOW_QUERY_SUBS:
            return False
        sub = rest[0].lower()
        middle = rest[1:-1]
        if middle:
            if sub != "getwindowgeometry" or any(m.lower() != "--shell" for m in middle):
                return False
        return rest[-1] == _CMD_SUB_PLACEHOLDER
    if cmd in {"echo", "printf"}:
        if cmd == "printf" and any(tok == "-v" or tok.startswith("-v") for tok in rest):
            return False
        _w, has_any_redirect = _extract_segment_words_and_check_redirects(
            segment, allow_temp_redirects=False
        )
        return not has_any_redirect
    return False


def _is_readonly_xdotool_args(args: Sequence[str]) -> bool:
    """Return True strictly for read-only ``xdotool`` query commands (rejects chained mutations)."""
    if not args:
        return False
    idx = 0
    n = len(args)
    saw_query = False
    in_search = False
    while idx < n:
        tok = args[idx]
        low = tok.lower()
        if low in _XDOTOOL_MUTATING_SUBS:
            return False
        if low in _XDOTOOL_READONLY_SUBS:
            saw_query = True
            in_search = low == "search"
            idx += 1
            continue
        if not saw_query:
            return False
        if in_search and low in _XDOTOOL_SEARCH_VALUE_FLAGS:
            if idx + 1 >= n:
                return False
            idx += 2
            continue
        if low in _XDOTOOL_BOOL_FLAGS:
            idx += 1
            continue
        if tok == _CMD_SUB_PLACEHOLDER:
            if (
                args[0].lower() not in _XDOTOOL_SINGLE_WINDOW_QUERY_SUBS
                or idx != n - 1
                or any(m.lower() != "--shell" for m in args[1:-1])
            ):
                return False
            idx += 1
            continue
        if _XDOTOOL_WINID_RE.match(tok):
            idx += 1
            continue
        if in_search and not tok.startswith("-"):
            # ``xdotool search [flags] <pattern>`` accepts at most one positional
            # pattern; reject any trailing chained command after the pattern.
            in_search = False
            idx += 1
            continue
        return False
    return saw_query


def _is_temp_only_rm_args(
    args: Sequence[str],
    *,
    cwd: Path | None,
    base_cwd: Path | None = None,
    scratchpad_dir: Path | None,
) -> bool:
    """Return True ONLY when ``rm`` targets concrete paths strictly inside scratchpad or /tmp."""
    allowed_short = frozenset("frRvd")
    allowed_long = frozenset({"--force", "--recursive", "--verbose", "--dir"})
    paths: list[str] = []
    after_double_dash = False
    for tok in args:
        if not after_double_dash:
            if tok == "--":
                after_double_dash = True
                continue
            if tok.startswith("--"):
                if tok not in allowed_long:
                    return False
                continue
            if tok.startswith("-") and len(tok) > 1:
                if not all(ch in allowed_short for ch in tok[1:]):
                    return False
                continue
        paths.append(tok)
    if not paths:
        return False

    temp_roots: set[Path] = set()
    for root_raw in (tempfile.gettempdir(), "/tmp", "/private/tmp"):
        try:
            temp_roots.add(Path(root_raw).resolve())
        except OSError:
            temp_roots.add(Path(root_raw))
    scratch_root: Path | None = None
    if scratchpad_dir is not None:
        try:
            scratch_root = scratchpad_dir.expanduser().resolve()
        except OSError:
            scratch_root = scratchpad_dir.expanduser()
    cwd_root: Path | None = None
    if cwd is not None:
        try:
            cwd_root = cwd.expanduser().resolve()
        except OSError:
            cwd_root = Path(os.path.abspath(str(cwd.expanduser())))

    resolve_base = base_cwd if base_cwd is not None else cwd
    for raw_p in paths:
        if not raw_p or _CMD_SUB_PLACEHOLDER in raw_p:
            return False
        expanded = _expand_scratch_or_tmp_prefix(raw_p, scratchpad_dir=scratchpad_dir)
        if "$" in expanded:
            return False
        has_glob = any(ch in expanded for ch in ("*", "?", "["))
        if has_glob:
            if ".." in Path(expanded).parts:
                return False
            # Walk up to the longest non-glob prefix directory and ensure it stays
            # strictly inside scratchpad or OS temp (outside workspace cwd).
            parts = Path(expanded).parts
            static_parts: list[str] = []
            glob_parts: list[str] = []
            hit_glob = False
            for part in parts:
                if hit_glob or any(ch in part for ch in ("*", "?", "[")):
                    hit_glob = True
                    glob_parts.append(part)
                else:
                    static_parts.append(part)
            prefix_str = str(Path(*static_parts)) if static_parts else "."
            if not _is_temp_or_scratchpad_path(
                prefix_str, cwd=cwd, base_cwd=base_cwd, scratchpad_dir=scratchpad_dir
            ):
                return False
            resolved_prefix = _resolve_lexical_path(prefix_str, resolve_base)
            # Never allow bare wildcard deletion of all of /tmp (e.g. ``rm -rf /tmp/*``).
            if resolved_prefix in temp_roots and (
                not glob_parts or glob_parts[0] in {"*", "**", "*.*"}
            ):
                return False
            # Reject any glob whose static parent is an ancestor of ``cwd_root``
            # whenever the glob could match an ancestor component of ``cwd_root``
            # (e.g. ``rm -rf /tmp/.../proj*`` when ``cwd`` is ``/tmp/.../project/subdir``).
            if cwd_root is not None:
                try:
                    if cwd_root == resolved_prefix:
                        return False
                    if cwd_root.is_relative_to(resolved_prefix):
                        rel_parts = cwd_root.relative_to(resolved_prefix).parts
                        for g_idx, g_part in enumerate(glob_parts):
                            if g_part == "**" or "[" in g_part:
                                return False
                            if g_idx >= len(rel_parts):
                                return False
                            if fnmatch.fnmatchcase(rel_parts[g_idx].lower(), g_part.lower()):
                                if g_idx == len(glob_parts) - 1 or g_idx == len(rel_parts) - 1:
                                    return False
                                continue
                            break
                except ValueError:
                    pass
            continue

        if not _is_temp_or_scratchpad_path(
            expanded, cwd=cwd, base_cwd=base_cwd, scratchpad_dir=scratchpad_dir
        ):
            return False
        resolved = _resolve_lexical_path(expanded, resolve_base)
        if resolved in temp_roots or (scratch_root is not None and resolved == scratch_root):
            return False
        # Never allow deleting ``cwd`` or any ancestor directory of ``cwd`` (e.g. when
        # ``cwd`` lives under ``/tmp`` or pytest ``tmp_path``).
        if cwd_root is not None:
            try:
                if cwd_root == resolved or cwd_root.is_relative_to(resolved):
                    return False
            except ValueError:
                pass
        if scratch_root is not None:
            try:
                if scratch_root.is_relative_to(resolved):
                    return False
            except ValueError:
                pass
    return True


def _is_temp_only_rm_cleanup_command(
    command: str,
    *,
    cwd: Path | None = None,
    scratchpad_dir: Path | None = None,
) -> bool:
    """Return True when ``command`` consists solely of neutral setup + temp-only ``rm``.

    Used to preserve ``post_last_mutation_read_checks`` across benign temp/scratchpad
    cleanup without resetting PLR and without minting fake verification credit.
    Only propagates ``cd`` targets across ``&&`` (never ``;``, ``||``, ``|``, ``&``, or ``\\n``).
    """
    stripped = command.strip()
    if not stripped or _has_command_substitution(stripped):
        return False
    try:
        tokens = _tokenize_shell(stripped)
    except ValueError:
        return False
    segments_with_ops = _split_shell_segments_with_ops(tokens)
    if not segments_with_ops:
        return False
    cd_strict_cwd: Path | None = cwd
    saw_temp_rm = False
    for preceding_op, segment in segments_with_ops:
        if preceding_op is not None and preceding_op != "&&":
            cd_strict_cwd = cwd
        words, has_mutating_redirect = _extract_segment_words_and_check_redirects(
            segment,
            allow_temp_redirects=False,
            cwd=cwd,
            base_cwd=cd_strict_cwd,
            scratchpad_dir=scratchpad_dir,
        )
        if has_mutating_redirect:
            return False
        unwrapped = _unwrap_shell_verify_command(words)
        if unwrapped is None:
            continue
        cmd, rest = unwrapped
        if cmd in _SHELL_NEUTRAL_SETUP_BINS:
            if cmd == "cd":
                new_dir = _resolve_static_cd_target(
                    rest, cwd=cwd, effective_cwd=cd_strict_cwd, scratchpad_dir=scratchpad_dir
                )
                cd_strict_cwd = new_dir if new_dir is not None else cwd
            continue
        if cmd == "rm":
            if not _is_temp_only_rm_args(
                rest, cwd=cwd, base_cwd=cd_strict_cwd, scratchpad_dir=scratchpad_dir
            ):
                return False
            saw_temp_rm = True
            continue
        return False
    return saw_temp_rm


def _resolve_static_cd_target(
    args: Sequence[str],
    *,
    cwd: Path | None,
    effective_cwd: Path | None,
    scratchpad_dir: Path | None,
) -> Path | None:
    """Resolve a static ``cd <dir>`` target against ``effective_cwd``, or ``None`` if ambiguous."""
    targets: list[str] = []
    idx = 0
    while idx < len(args):
        tok = args[idx]
        if tok == "--":
            targets.extend(args[idx + 1 :])
            break
        if tok in {"-L", "-P", "-e"}:
            idx += 1
            continue
        if tok.startswith("-"):
            return None
        targets.append(tok)
        idx += 1
    if len(targets) != 1:
        return None
    raw_dir = targets[0]
    if not raw_dir or raw_dir == "-" or _CMD_SUB_PLACEHOLDER in raw_dir:
        return None
    expanded = _expand_scratch_or_tmp_prefix(raw_dir, scratchpad_dir=scratchpad_dir)
    if "$" in expanded:
        return None
    base = effective_cwd if effective_cwd is not None else cwd
    return _resolve_lexical_path(expanded, base)


def _is_js_pm_verify_invocation(args: Sequence[str]) -> bool:
    """Return True for read-only test/lint/typecheck npm/pnpm/yarn/bun invocations."""
    if not args:
        return False
    pm_value_flags = {
        "--prefix",
        "-C",
        "--dir",
        "--filter",
        "-F",
        "--workspace",
        "-w",
        "--cwd",
    }
    idx = 0
    n = len(args)
    while idx < n and args[idx].startswith("-"):
        if args[idx] in pm_value_flags:
            idx += 2
        else:
            idx += 1
    if idx >= n:
        return False
    sub = args[idx].lower()
    rest = args[idx + 1 :]
    if sub in {"run", "run-script"}:
        if not rest:
            return False
        sub = rest[0].lower()
        rest = rest[1:]
    if sub in {"t", "tst"}:
        sub = "test"
    if any(tok in {"--fix", "--write"} for tok in rest):
        return False
    if sub.endswith(":fix") or sub.endswith("-fix"):
        return False
    if sub in _JS_VERIFY_SCRIPTS:
        return True
    return any(
        sub.startswith(prefix) or sub.endswith(suffix)
        for prefix, suffix in (
            ("test:", ":test"),
            ("tests:", ":tests"),
            ("lint:", ":lint"),
            ("check:", ":check"),
            ("typecheck:", ":typecheck"),
            ("type-check:", ":type-check"),
        )
    )


def _is_verification_segment_words(
    cmd: str,
    rest: Sequence[str],
    *,
    cwd: Path | None = None,
    base_cwd: Path | None = None,
    scratchpad_dir: Path | None = None,
    heredoc_bodies: Sequence[str] = (),
) -> bool:
    """Return True when ``(cmd, rest)`` is a recognized verification/test/lint/inspect command."""
    if cmd in _VERIFICATION_SHELL_BINS or cmd in _READONLY_INSPECT_SHELL_BINS:
        return True
    if cmd == "wmctrl":
        return _is_readonly_wmctrl_args(rest)
    if cmd == "xprop":
        return _is_readonly_xprop_args(rest)
    if cmd == "xdotool":
        return _is_readonly_xdotool_args(rest)
    if cmd == "pdfimages":
        return any(tok == "-list" for tok in rest)
    if cmd == "unzip":
        return _is_readonly_unzip_args(rest)
    if cmd in {"tar", "gtar", "bsdtar"}:
        return _is_readonly_tar_args(rest)
    if cmd in {"pdftoppm", "pdftocairo"}:
        return _is_temp_pdftoppm_invocation(
            rest, cmd=cmd, cwd=cwd, base_cwd=base_cwd, scratchpad_dir=scratchpad_dir
        )
    if cmd == "sqlite3":
        return _is_readonly_sqlite3_args(rest)
    if cmd == "exiftool":
        return _is_readonly_exiftool_args(rest)
    if cmd == "xmllint":
        return not any(tok in {"-o", "--output"} or tok.startswith("--output=") for tok in rest)
    if cmd == "eslint":
        return not any(
            tok in {"--fix", "--fix-type", "-o", "--output-file"}
            or tok.startswith(("--fix-type=", "--output-file="))
            for tok in rest
        )
    if cmd == "biome":
        return (
            bool(rest)
            and rest[0].lower() in {"check", "lint"}
            and not any(tok in {"--write", "--apply", "--apply-unsafe"} for tok in rest[1:])
        )
    if cmd == "qpdf":
        return "--check" in rest
    if cmd == "mutool":
        return bool(rest) and rest[0].lower() in {"info", "show"}
    if cmd == "ruff":
        return _is_ruff_verify_args(rest)
    if cmd in {"black", "isort", "prettier", "rustfmt"}:
        return any(tok in {"--check", "--diff"} for tok in rest)
    if cmd == "gofmt":
        return any(tok in {"-l", "-d"} for tok in rest) and "-w" not in rest
    if cmd == "tsc":
        return any(tok.lower() == "--noemit" for tok in rest)
    if cmd == "cargo":
        sub = next((tok.lower() for tok in rest if not tok.startswith("-")), "")
        return sub in _CARGO_VERIFY_SUBS and "--fix" not in rest
    if cmd == "go":
        sub = next((tok.lower() for tok in rest if not tok.startswith("-")), "")
        return sub in _GO_VERIFY_SUBS
    if cmd == "deno":
        sub = next((tok.lower() for tok in rest if not tok.startswith("-")), "")
        if sub in _DENO_VERIFY_SUBS:
            return True
        if sub == "fmt":
            return "--check" in rest
        return False
    if cmd in _JS_PM_BINS:
        return _is_js_pm_verify_invocation(rest)
    if cmd in {"node", "tsx"}:
        return any(tok in {"--test", "-c", "--check"} for tok in rest)
    if cmd in {"playwright", "cypress"}:
        sub = next((tok.lower() for tok in rest if not tok.startswith("-")), "")
        return sub in {"test", "run"}
    if cmd in {"make", "just"}:
        targets: list[str] = []
        skip_next = False
        for tok in rest:
            if skip_next:
                skip_next = False
                continue
            if tok in {"-f", "-C", "--file", "--directory", "-j"}:
                skip_next = True
                continue
            if tok.startswith("-") or _SHELL_ENV_ASSIGN_RE.match(tok):
                continue
            targets.append(tok.lower())
        return bool(targets) and all(t in _MAKE_VERIFY_TARGETS for t in targets)
    if cmd in {"libreoffice", "soffice"}:
        return _is_libreoffice_temp_convert(
            rest, cwd=cwd, base_cwd=base_cwd, scratchpad_dir=scratchpad_dir
        )
    if _PYTHON_BIN_RE.match(cmd):
        return _is_python_verify_invocation(rest, heredoc_bodies=heredoc_bodies)
    return False


def _is_verification_shell_command(
    command: str,
    *,
    cwd: Path | None = None,
    base_cwd: Path | None = None,
    scratchpad_dir: Path | None = None,
    _sub_depth: int = 0,
) -> bool:
    """Return True when ``command`` is redirect-free verification/inspection.

    Every segment must be either neutral shell setup (``cd``/``export``),
    strictly read-only, or a recognized test/lint/typecheck/inspection command,
    with at least one read-only or verification segment present. Allows bounded
    read-only ``$(...)`` substitutions whose inner commands themselves pass
    :func:`_is_verification_shell_command` (zero redirects, zero mutating bins).
    """
    stripped = command.strip()
    if not stripped:
        return False
    if _has_command_substitution(stripped):
        if _sub_depth >= 2:
            return False
        parsed = _extract_dollar_substitutions(stripped, max_depth=2 - _sub_depth)
        if parsed is None:
            return False
        stripped, inner_cmds = parsed
        for inner in inner_cmds:
            if not _is_verification_shell_command(
                inner,
                cwd=cwd,
                base_cwd=base_cwd,
                scratchpad_dir=scratchpad_dir,
                _sub_depth=_sub_depth + 1,
            ):
                return False
    heredoc_bodies: list[str] = []
    try:
        tokens = _tokenize_shell(stripped, heredoc_bodies_out=heredoc_bodies)
    except ValueError:
        return False
    segments_with_ops = _split_shell_segments_with_ops(tokens)
    if not segments_with_ops:
        return False
    heredoc_cursor = 0
    saw_check_segment = False
    effective_cwd: Path | None = base_cwd if base_cwd is not None else cwd
    cd_strict_cwd: Path | None = base_cwd if base_cwd is not None else cwd
    for preceding_op, segment in segments_with_ops:
        if preceding_op in {"||", "|", "|&", "&"}:
            effective_cwd = cwd
        if preceding_op is not None and preceding_op != "&&":
            cd_strict_cwd = cwd
        seg_heredoc_count = sum(1 for tok in segment if tok.is_op and tok.value == "<<")
        seg_heredocs = heredoc_bodies[heredoc_cursor : heredoc_cursor + seg_heredoc_count]
        heredoc_cursor += seg_heredoc_count
        words, has_mutating_redirect = _extract_segment_words_and_check_redirects(
            segment, cwd=cwd, base_cwd=effective_cwd, scratchpad_dir=scratchpad_dir
        )
        if has_mutating_redirect:
            return False
        unwrapped = _unwrap_shell_verify_command(words)
        if unwrapped is None:
            if any(_CMD_SUB_PLACEHOLDER in w for w in words) or any(
                _CMD_SUB_PLACEHOLDER in b for b in seg_heredocs
            ):
                return False
            continue
        cmd, rest = unwrapped
        if not _is_segment_cmdsub_allowed(
            words, cmd, rest, segment=segment, heredoc_bodies=seg_heredocs
        ):
            return False
        if cmd in _SHELL_NEUTRAL_SETUP_BINS:
            if cmd == "cd":
                new_dir = _resolve_static_cd_target(
                    rest, cwd=cwd, effective_cwd=effective_cwd, scratchpad_dir=scratchpad_dir
                )
                effective_cwd = new_dir if new_dir is not None else cwd
                new_strict_dir = _resolve_static_cd_target(
                    rest, cwd=cwd, effective_cwd=cd_strict_cwd, scratchpad_dir=scratchpad_dir
                )
                cd_strict_cwd = new_strict_dir if new_strict_dir is not None else cwd
            continue
        if cmd == "rm":
            if _is_temp_only_rm_args(
                rest, cwd=cwd, base_cwd=cd_strict_cwd, scratchpad_dir=scratchpad_dir
            ):
                # Neutral temp/scratchpad cleanup: allowed alongside real verification
                # segments, but never mints verification credit on its own.
                continue
            return False
        if _is_read_only_shell_segment_words(cmd, rest) or _is_verification_segment_words(
            cmd,
            rest,
            cwd=cwd,
            base_cwd=effective_cwd,
            scratchpad_dir=scratchpad_dir,
            heredoc_bodies=seg_heredocs,
        ):
            saw_check_segment = True
            continue
        return False
    return saw_check_segment


def _extract_python_inline_or_scratch_body(
    args: Sequence[str],
    *,
    heredoc_bodies: Sequence[str] = (),
    cwd: Path | None = None,
    base_cwd: Path | None = None,
    scratchpad_dir: Path | None = None,
) -> str | None:
    """Return Python source text for ``-c``, heredoc ``<<``, or scratchpad script calls."""
    idx = 0
    n = len(args)
    resolve_base = base_cwd if base_cwd is not None else cwd
    while idx < n:
        tok = args[idx]
        if tok == "--":
            idx += 1
            break
        if tok == "-c":
            if idx + 1 >= n or _CMD_SUB_PLACEHOLDER in args[idx + 1]:
                return None
            return args[idx + 1]
        if tok.startswith("-c") and len(tok) > 2:
            if _CMD_SUB_PLACEHOLDER in tok[2:]:
                return None
            return tok[2:]
        if tok == "-m" or tok.startswith("-m"):
            return None
        if tok in {"-W", "-X"}:
            idx += 2
            continue
        if tok.startswith("-") and tok != "-":
            idx += 1
            continue
        if tok == "-":
            if not heredoc_bodies or any(_CMD_SUB_PLACEHOLDER in b for b in heredoc_bodies):
                return None
            return "\n".join(heredoc_bodies)
        if _is_temp_or_scratchpad_path(
            tok, cwd=cwd, base_cwd=base_cwd, scratchpad_dir=scratchpad_dir
        ):
            try:
                expanded = _expand_scratch_or_tmp_prefix(tok, scratchpad_dir=scratchpad_dir)
                p = Path(expanded).expanduser()
                if not p.is_absolute() and resolve_base is not None:
                    p = resolve_base / p
                if not is_link(p) and p.is_file() and p.stat().st_size <= 262_144:
                    return p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                return None
        return None
    if not heredoc_bodies or any(_CMD_SUB_PLACEHOLDER in b for b in heredoc_bodies):
        return None
    return "\n".join(heredoc_bodies)


def _is_inspectable_python_or_status_bash(
    command: str,
    *,
    cwd: Path | None = None,
    scratchpad_dir: Path | None = None,
) -> bool:
    """Return True for shell inspection scripts whose workspace effect is disk-verifiable.

    Accepts combinations of neutral setup, read-only/verification commands, and
    inline/heredoc/scratchpad Python scripts that contain zero external HTTP,
    ``tool()``, ``exec()``, or mutating subprocess calls (so post-exec workspace
    mtime/dir-mtime delta proves whether any deliverable actually changed).
    """
    stripped = command.strip()
    if not stripped or _detect_git_write_activity(stripped):
        return False
    if _has_command_substitution(stripped):
        parsed = _extract_dollar_substitutions(stripped, max_depth=2)
        if parsed is None:
            return False
        stripped, inner_cmds = parsed
        for inner in inner_cmds:
            if not _is_verification_shell_command(
                inner, cwd=cwd, scratchpad_dir=scratchpad_dir, _sub_depth=1
            ):
                return False
    heredoc_bodies: list[str] = []
    try:
        tokens = _tokenize_shell(stripped, heredoc_bodies_out=heredoc_bodies)
    except ValueError:
        return False
    segments_with_ops = _split_shell_segments_with_ops(tokens)
    if not segments_with_ops:
        return False
    heredoc_cursor = 0
    saw_inspect = False
    effective_cwd: Path | None = cwd
    cd_strict_cwd: Path | None = cwd
    for preceding_op, segment in segments_with_ops:
        if preceding_op in {"||", "|", "|&", "&"}:
            effective_cwd = cwd
        if preceding_op is not None and preceding_op != "&&":
            cd_strict_cwd = cwd
        seg_heredoc_count = sum(1 for tok in segment if tok.is_op and tok.value == "<<")
        seg_heredocs = heredoc_bodies[heredoc_cursor : heredoc_cursor + seg_heredoc_count]
        heredoc_cursor += seg_heredoc_count
        words, has_non_temp_redirect = _extract_segment_words_and_check_redirects(
            segment,
            allow_temp_redirects=True,
            cwd=cwd,
            base_cwd=effective_cwd,
            scratchpad_dir=scratchpad_dir,
        )
        if has_non_temp_redirect:
            return False
        unwrapped = _unwrap_shell_verify_command(words)
        if unwrapped is None:
            if any(_CMD_SUB_PLACEHOLDER in w for w in words) or any(
                _CMD_SUB_PLACEHOLDER in b for b in seg_heredocs
            ):
                return False
            continue
        cmd, rest = unwrapped
        if not _is_segment_cmdsub_allowed(
            words, cmd, rest, segment=segment, heredoc_bodies=seg_heredocs
        ):
            return False
        if cmd in _SHELL_NEUTRAL_SETUP_BINS:
            if cmd == "cd":
                new_dir = _resolve_static_cd_target(
                    rest, cwd=cwd, effective_cwd=effective_cwd, scratchpad_dir=scratchpad_dir
                )
                effective_cwd = new_dir if new_dir is not None else cwd
                new_strict_dir = _resolve_static_cd_target(
                    rest, cwd=cwd, effective_cwd=cd_strict_cwd, scratchpad_dir=scratchpad_dir
                )
                cd_strict_cwd = new_strict_dir if new_strict_dir is not None else cwd
            continue
        if cmd == "rm":
            if _is_temp_only_rm_args(
                rest, cwd=cwd, base_cwd=cd_strict_cwd, scratchpad_dir=scratchpad_dir
            ):
                # Neutral temp/scratchpad cleanup: never sets saw_inspect on its own.
                continue
            return False
        if _is_read_only_shell_segment_words(cmd, rest) or _is_verification_segment_words(
            cmd,
            rest,
            cwd=cwd,
            base_cwd=effective_cwd,
            scratchpad_dir=scratchpad_dir,
            heredoc_bodies=seg_heredocs,
        ):
            saw_inspect = True
            continue
        if _PYTHON_BIN_RE.match(cmd):
            py_body = _extract_python_inline_or_scratch_body(
                rest,
                heredoc_bodies=seg_heredocs,
                cwd=cwd,
                base_cwd=effective_cwd,
                scratchpad_dir=scratchpad_dir,
            )
            if (
                py_body
                and not _eval_has_external_or_subprocess_mutation(
                    py_body, cwd=cwd, scratchpad_dir=scratchpad_dir
                )
                and not _python_code_explicitly_writes_non_temp(
                    py_body, cwd=cwd, scratchpad_dir=scratchpad_dir
                )
            ):
                saw_inspect = True
                continue
        return False
    return saw_inspect


_TRIVIAL_TRAILING_SHELL_BINS: frozenset[str] = frozenset(
    {"echo", "printf", "true", ":", "sleep", "rm"}
)


def _has_trailing_verification_segment(
    command: str,
    *,
    cwd: Path | None = None,
    scratchpad_dir: Path | None = None,
) -> bool:
    """Return True if compound ``cmd && verify`` ends with a substantive verification segment.

    Only inspects trailing statements joined strictly by ``&&``, ``;``, or ``\\n``
    (never ``||`` or ``&`` background). Rejects trivial trailing commands like
    ``echo``/``printf``/``true``/``cd``. Callers cap credit at ``+1`` per bash call.
    """
    stripped = command.strip()
    if not stripped:
        return False
    heredoc_bodies: list[str] = []
    try:
        tokens = _tokenize_shell(stripped, heredoc_bodies_out=heredoc_bodies)
    except ValueError:
        return False

    # Split into top-level chains separated by statement operators while keeping
    # pipelines (``|``, ``|&``) grouped inside each chain.
    chain_ops = frozenset({"&&", "||", ";", "&", "\n"})
    chains: list[tuple[str | None, list[_ShellToken], list[str]]] = []
    cur_tokens: list[_ShellToken] = []
    preceding_op: str | None = None
    heredoc_cursor = 0
    for tok in tokens:
        if tok.is_op and tok.value in chain_ops:
            if cur_tokens:
                hc = sum(1 for t in cur_tokens if t.is_op and t.value == "<<")
                chains.append(
                    (preceding_op, cur_tokens, heredoc_bodies[heredoc_cursor : heredoc_cursor + hc])
                )
                heredoc_cursor += hc
                cur_tokens = []
            preceding_op = tok.value
        else:
            cur_tokens.append(tok)
    if cur_tokens:
        hc = sum(1 for t in cur_tokens if t.is_op and t.value == "<<")
        chains.append(
            (preceding_op, cur_tokens, heredoc_bodies[heredoc_cursor : heredoc_cursor + hc])
        )
    if len(chains) < 2:
        return False

    # Propagate static ``cd`` targets forward so trailing segments know effective_cwd.
    effective_cwds: list[Path | None] = []
    strict_cwds: list[Path | None] = []
    eff_cwd: Path | None = cwd
    strict_cwd: Path | None = cwd
    for op, chain_toks, _c_heredocs in chains:
        if op in {"||", "&"}:
            eff_cwd = cwd
        if op is not None and op != "&&":
            strict_cwd = cwd
        effective_cwds.append(eff_cwd)
        strict_cwds.append(strict_cwd)
        pipe_segs = _split_shell_segments(chain_toks)
        if len(pipe_segs) == 1:
            words, has_redir = _extract_segment_words_and_check_redirects(
                pipe_segs[0], cwd=cwd, base_cwd=eff_cwd, scratchpad_dir=scratchpad_dir
            )
            unwrapped = _unwrap_shell_verify_command(words) if not has_redir else None
            if unwrapped is not None and unwrapped[0] == "cd":
                new_dir = _resolve_static_cd_target(
                    unwrapped[1], cwd=cwd, effective_cwd=eff_cwd, scratchpad_dir=scratchpad_dir
                )
                eff_cwd = new_dir if new_dir is not None else cwd
                new_strict = _resolve_static_cd_target(
                    unwrapped[1], cwd=cwd, effective_cwd=strict_cwd, scratchpad_dir=scratchpad_dir
                )
                strict_cwd = new_strict if new_strict is not None else cwd

    # Walk backward from the final chain across strict sequential connectors.
    saw_substantive_trailing = False
    for idx in range(len(chains) - 1, 0, -1):
        op, chain_toks, c_heredocs = chains[idx]
        if op not in {"&&", ";", "\n"}:
            break
        chain_cwd = effective_cwds[idx]
        chain_strict_cwd = strict_cwds[idx]
        pipe_segs = _split_shell_segments(chain_toks)
        if not pipe_segs:
            continue
        chain_ok = True
        chain_substantive = False
        hc_pos = 0
        for p_idx, p_seg in enumerate(pipe_segs):
            p_hc = sum(1 for t in p_seg if t.is_op and t.value == "<<")
            p_bodies = c_heredocs[hc_pos : hc_pos + p_hc]
            hc_pos += p_hc
            if any(not t.is_op and ("$(" in t.value or "`" in t.value) for t in p_seg):
                chain_ok = False
                break
            words, has_redir = _extract_segment_words_and_check_redirects(
                p_seg,
                allow_temp_redirects=False,
                cwd=cwd,
                base_cwd=chain_cwd,
                scratchpad_dir=scratchpad_dir,
            )
            if has_redir:
                chain_ok = False
                break
            unwrapped = _unwrap_shell_verify_command(words)
            if unwrapped is None:
                continue
            cmd, rest = unwrapped
            if cmd in _SHELL_NEUTRAL_SETUP_BINS:
                continue
            if cmd == "rm":
                # Only propagate cd across ``&&`` (never ``|`` inside a pipeline either).
                rm_base = chain_strict_cwd if p_idx == 0 else cwd
                if not _is_temp_only_rm_args(
                    rest, cwd=cwd, base_cwd=rm_base, scratchpad_dir=scratchpad_dir
                ):
                    chain_ok = False
                    break
                continue
            is_ro = _is_read_only_shell_segment_words(cmd, rest) or _is_verification_segment_words(
                cmd,
                rest,
                cwd=cwd,
                base_cwd=chain_cwd,
                scratchpad_dir=scratchpad_dir,
                heredoc_bodies=p_bodies,
            )
            if not is_ro:
                chain_ok = False
                break
            if cmd not in _TRIVIAL_TRAILING_SHELL_BINS:
                chain_substantive = True
        if not chain_ok:
            break
        if chain_substantive:
            saw_substantive_trailing = True
    return saw_substantive_trailing


def _is_scratch_only_explicit_write(
    raw_targets: Sequence[str],
    *,
    cwd: Path | None,
    scratchpad_dir: Path | None,
    prompt_paths: Sequence[str] = (),
) -> bool:
    """Return True when every explicit ``write``/``edit`` targets scratchpad or non-prompt /tmp."""
    if not raw_targets:
        return False
    scratch_root: Path | None = None
    if scratchpad_dir is not None:
        try:
            scratch_root = scratchpad_dir.expanduser().resolve()
        except OSError:
            scratch_root = scratchpad_dir.expanduser()

    prompt_resolved: set[Path] = set()
    prompt_raw_norm: set[str] = set()
    for raw_p in prompt_paths:
        s = str(raw_p).strip()
        if not s:
            continue
        prompt_raw_norm.add(s)
        prompt_resolved.add(_resolve_lexical_path(s, cwd))

    for raw_t in raw_targets:
        t_str = str(raw_t).strip()
        if not t_str:
            return False
        resolved = _resolve_lexical_path(t_str, cwd)
        if scratch_root is not None:
            try:
                if resolved == scratch_root or resolved.is_relative_to(scratch_root):
                    continue
            except ValueError:
                pass
        # Only treat OS /tmp writes as scratch-only when a real workspace cwd exists
        # (so synthetic cwd=None unit tests under tmp_path still count writes normally)
        # AND the path was not explicitly requested in prompt_paths.
        if (
            cwd is not None
            and _is_temp_or_scratchpad_path(t_str, cwd=cwd, scratchpad_dir=scratchpad_dir)
            and resolved not in prompt_resolved
            and t_str not in prompt_raw_norm
        ):
            continue
        return False
    return True


_PATH_CTOR_DOTTED_NAMES: frozenset[str] = frozenset(
    {
        "Path",
        "pathlib.Path",
        "PosixPath",
        "pathlib.PosixPath",
        "WindowsPath",
        "pathlib.WindowsPath",
    }
)


def _extract_constant_path_str(
    node: ast.AST | None,
    module_aliases: Mapping[str, str],
    symbol_aliases: Mapping[str, str],
) -> str | None:
    """Extract a statically known path string from a literal, ``Path(...)``, or ``/`` join."""
    if node is None:
        return None
    direct = _extract_constant_str(node)
    if direct is not None:
        return direct
    if isinstance(node, ast.Call):
        dotted = _resolve_ast_dotted_name(node.func, module_aliases, symbol_aliases) or ""
        if dotted in _PATH_CTOR_DOTTED_NAMES and node.args and not node.keywords:
            parts: list[str] = []
            for arg in node.args:
                piece = _extract_constant_path_str(arg, module_aliases, symbol_aliases)
                if piece is None:
                    return None
                parts.append(piece)
            return os.path.join(*parts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        left = _extract_constant_path_str(node.left, module_aliases, symbol_aliases)
        right = _extract_constant_path_str(node.right, module_aliases, symbol_aliases)
        if left is not None and right is not None:
            return os.path.join(left, right)
    return None


def _is_proven_temp_or_null_path_node(
    node: ast.AST | None,
    module_aliases: Mapping[str, str],
    symbol_aliases: Mapping[str, str],
    *,
    cwd: Path | None,
    scratchpad_dir: Path | None,
) -> bool:
    """Return True only when ``node`` statically resolves to temp, scratchpad, or ``/dev/null``."""
    path_str = _extract_constant_path_str(node, module_aliases, symbol_aliases)
    if path_str is None:
        return False
    stripped = path_str.strip()
    if not stripped:
        return False
    if stripped in _BENIGN_REDIRECT_TARGETS or stripped.lower() == "nul":
        return True
    return _is_temp_or_scratchpad_path(stripped, cwd=cwd, scratchpad_dir=scratchpad_dir)


def _is_readonly_db_connect_call(
    call: ast.Call,
    dotted: str,
    module_aliases: Mapping[str, str],
    symbol_aliases: Mapping[str, str],
    *,
    cwd: Path | None,
    scratchpad_dir: Path | None,
) -> bool:
    """Return True only when a DB connect call is provably in-memory, temp, or read-only URI."""
    if any(kw.arg is None for kw in call.keywords) or any(
        isinstance(arg, ast.Starred) for arg in call.args
    ):
        return False
    db_node = (
        call.args[0]
        if call.args
        else (_get_call_keyword(call, "database") or _get_call_keyword(call, "filename"))
    )
    if db_node is None:
        return False
    db_str = _extract_constant_path_str(db_node, module_aliases, symbol_aliases)
    if db_str is None:
        return False
    stripped = db_str.strip()
    if stripped in {"", ":memory:"}:
        return True
    if _is_proven_temp_or_null_path_node(
        db_node, module_aliases, symbol_aliases, cwd=cwd, scratchpad_dir=scratchpad_dir
    ):
        return True
    if dotted == "duckdb.connect":
        ro_kw = _get_call_keyword(call, "read_only")
        return isinstance(ro_kw, ast.Constant) and ro_kw.value is True
    uri_kw = _get_call_keyword(call, "uri")
    if isinstance(uri_kw, ast.Constant) and uri_kw.value is True:
        parsed = urlsplit(stripped)
        if parsed.scheme.lower() == "file":
            modes = [m.lower() for m in parse_qs(parsed.query).get("mode", ())]
            return bool(modes) and all(m == "ro" for m in modes)
    return False


def _python_code_explicitly_writes_non_temp(
    code: str,
    *,
    cwd: Path | None = None,
    scratchpad_dir: Path | None = None,
) -> bool:
    """Return True when Python code writes a file not statically proven temp/scratchpad/null.

    Fails closed on dynamic or variable output targets (e.g. ``open(out, "w")``,
    ``p.write_text(...)``, ``wb.save(out)``, ``shutil.copy(src, dst)``) because
    ``bash`` Python invocations lack PEP 578 syscall write tracking and POSIX
    directory ``st_mtime_ns`` does not advance on in-place overwrites or writes
    inside subdirectories.
    """
    stripped = (code or "").strip()
    if not stripped:
        return False
    try:
        tree = ast.parse(stripped)
    except (SyntaxError, ValueError):
        return True
    module_aliases, symbol_aliases = _collect_eval_imports(tree)

    def _proven_temp(target: ast.AST | None) -> bool:
        return _is_proven_temp_or_null_path_node(
            target,
            module_aliases,
            symbol_aliases,
            cwd=cwd,
            scratchpad_dir=scratchpad_dir,
        )

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        dotted = _resolve_ast_dotted_name(node.func, module_aliases, symbol_aliases) or ""
        attr = node.func.attr if isinstance(node.func, ast.Attribute) else None
        has_kw_unpack = any(kw.arg is None for kw in node.keywords)
        has_arg_unpack = any(isinstance(arg, ast.Starred) for arg in node.args)

        # 1) ``open(...)`` / ``io.open(...)`` / ``ZipFile(...)`` / ``tarfile.open(...)`` etc.
        if dotted in _EVAL_PATH_OPEN_FUNCS:
            if has_kw_unpack or has_arg_unpack:
                return True
            mode_kw = _get_call_keyword(node, "mode")
            mode_node = (
                mode_kw if mode_kw is not None else (node.args[1] if len(node.args) >= 2 else None)
            )
            if mode_node is not None:
                mode_str = _extract_constant_str(mode_node)
                if mode_str is None or _is_mutating_file_mode(mode_str):
                    path_node = (
                        node.args[0]
                        if node.args
                        else (
                            _get_call_keyword(node, "file")
                            or _get_call_keyword(node, "filename")
                            or _get_call_keyword(node, "name")
                        )
                    )
                    if not _proven_temp(path_node):
                        return True
            continue

        # 2) ``shelve.open`` / ``dbm.open`` (mutating unless ``flag == "r"``).
        if dotted in _EVAL_DBM_OPEN_FUNCS:
            if has_kw_unpack or has_arg_unpack:
                return True
            flag_kw = _get_call_keyword(node, "flag")
            flag_node = (
                flag_kw if flag_kw is not None else (node.args[1] if len(node.args) >= 2 else None)
            )
            if flag_node is None or _extract_constant_str(flag_node) != "r":
                if not _proven_temp(node.args[0] if node.args else None):
                    return True
            continue

        # 3) ``os.open`` (mutating unless ``os.O_RDONLY``).
        if dotted == "os.open":
            if has_kw_unpack or has_arg_unpack:
                return True
            flag_name = (
                _resolve_ast_dotted_name(node.args[1], module_aliases, symbol_aliases) or ""
                if len(node.args) >= 2
                else ""
            )
            if flag_name not in {"os.O_RDONLY", "O_RDONLY"}:
                if not _proven_temp(node.args[0] if node.args else None):
                    return True
            continue

        # 4) ``Path.open(...)`` / module ``.open(...)``.
        if attr == "open" and isinstance(node.func, ast.Attribute):
            receiver_dotted = (
                _resolve_ast_dotted_name(node.func.value, module_aliases, symbol_aliases) or ""
            )
            mode_kw = _get_call_keyword(node, "mode")
            if receiver_dotted in _EVAL_NON_PATH_OPEN_MODULES:
                mode_node = (
                    mode_kw
                    if mode_kw is not None
                    else (node.args[1] if len(node.args) >= 2 else None)
                )
                if mode_node is not None:
                    mode_str = _extract_constant_str(mode_node)
                    if mode_str is None or _is_mutating_file_mode(mode_str):
                        if not _proven_temp(node.args[0] if node.args else None):
                            return True
                continue
            if has_kw_unpack or has_arg_unpack:
                return True
            if mode_kw is not None:
                mode_str = _extract_constant_str(mode_kw)
                if mode_str is None or _is_mutating_file_mode(mode_str):
                    if not _proven_temp(node.func.value):
                        return True
                continue
            if node.args:
                first_str = _extract_constant_str(node.args[0])
                if first_str is None:
                    return True
                if _is_mutating_file_mode(first_str):
                    if not _proven_temp(node.func.value):
                        return True
                    continue
                if not _FILE_MODE_RE.fullmatch(first_str) and len(node.args) >= 2:
                    second_str = _extract_constant_str(node.args[1])
                    if second_str is None or _is_mutating_file_mode(second_str):
                        if not _proven_temp(node.args[0]):
                            return True
            continue

        # 5) ``shutil.*`` and ``os.*`` filesystem mutation helpers.
        if dotted.startswith("shutil.copy"):
            if has_kw_unpack or has_arg_unpack:
                return True
            dst_node = node.args[1] if len(node.args) >= 2 else _get_call_keyword(node, "dst")
            if not _proven_temp(dst_node):
                return True
            continue
        if dotted in {
            "shutil.move",
            "shutil.rmtree",
            "shutil.chown",
            "shutil.make_archive",
            "shutil.unpack_archive",
        }:
            return True
        if dotted in {"os.makedirs", "os.mkdir"}:
            if has_kw_unpack or has_arg_unpack:
                return True
            dir_node = (
                node.args[0]
                if node.args
                else (_get_call_keyword(node, "name") or _get_call_keyword(node, "path"))
            )
            if not _proven_temp(dir_node):
                return True
            continue
        if dotted in {
            "os.remove",
            "os.unlink",
            "os.rename",
            "os.renames",
            "os.replace",
            "os.rmdir",
            "os.removedirs",
            "os.chmod",
            "os.chown",
            "os.lchmod",
            "os.lchown",
            "os.symlink",
            "os.link",
            "os.truncate",
            "os.utime",
            "os.mkfifo",
            "os.mknod",
        }:
            return True
        if dotted == "urllib.request.urlretrieve":
            if has_kw_unpack or has_arg_unpack:
                return True
            dst_node = node.args[1] if len(node.args) >= 2 else _get_call_keyword(node, "filename")
            if not _proven_temp(dst_node):
                return True
            continue
        if dotted in {
            "cv2.imwrite",
            "imageio.imwrite",
            "imageio.v3.imwrite",
            "matplotlib.pyplot.imsave",
            "numpy.savetxt",
            "numpy.savez",
            "numpy.savez_compressed",
        }:
            if has_kw_unpack or has_arg_unpack:
                return True
            dst_node = (
                node.args[0]
                if node.args
                else (
                    _get_call_keyword(node, "fname")
                    or _get_call_keyword(node, "filename")
                    or _get_call_keyword(node, "file")
                    or _get_call_keyword(node, "uri")
                )
            )
            if not _proven_temp(dst_node):
                return True
            continue

        # 6) ``Path`` write/mkdir/unlink/replace helpers.
        if attr in {"write_text", "write_bytes", "touch", "mkdir"} and isinstance(
            node.func, ast.Attribute
        ):
            if not _proven_temp(node.func.value):
                return True
            continue
        if attr in {
            "unlink",
            "rmdir",
            "rename",
            "chmod",
            "lchmod",
            "symlink_to",
            "hardlink_to",
        }:
            return True
        if attr == "replace" and isinstance(node.func, ast.Attribute):
            if not (
                isinstance(node.func.value, ast.Constant)
                and isinstance(node.func.value.value, (str, bytes))
            ):
                if (
                    len(node.args) == 1
                    and not node.keywords
                    and not isinstance(node.args[0], (ast.Dict, ast.List, ast.Set))
                ) or (
                    not node.args and len(node.keywords) == 1 and node.keywords[0].arg == "target"
                ):
                    return True

        # 7) DataFrame/serializer methods that return strings when no path is passed.
        if attr in {"to_csv", "to_json", "to_html", "to_markdown", "to_latex", "to_xml"}:
            if has_kw_unpack or has_arg_unpack:
                return True
            dst_node = (
                node.args[0]
                if node.args
                else (_get_call_keyword(node, "path_or_buf") or _get_call_keyword(node, "buf"))
            )
            if dst_node is not None and not _is_constant_none(dst_node):
                if not _proven_temp(dst_node):
                    return True
            continue

        # 8) Object save/export/write-out methods (fail closed on dynamic targets).
        if attr == "to_sql":
            return True
        if attr in {
            "save",
            "savefig",
            "imwrite",
            "imsave",
            "savetxt",
            "savez",
            "savez_compressed",
            "ez_save",
            "to_excel",
            "to_parquet",
            "to_pickle",
            "to_feather",
            "to_hdf",
            "to_stata",
            "write_videofile",
            "write_audiofile",
        }:
            if has_kw_unpack or has_arg_unpack:
                return True
            dst_node = (
                node.args[0]
                if node.args
                else (
                    _get_call_keyword(node, "fname")
                    or _get_call_keyword(node, "filename")
                    or _get_call_keyword(node, "path")
                    or _get_call_keyword(node, "path_or_buf")
                    or _get_call_keyword(node, "excel_writer")
                    or _get_call_keyword(node, "file")
                    or _get_call_keyword(node, "fp")
                )
            )
            if not _proven_temp(dst_node):
                return True
            continue

        # 9) Archive extraction methods.
        if attr in {"extract", "extractall"}:
            if has_kw_unpack or has_arg_unpack:
                return True
            dst_node = _get_call_keyword(node, "path")
            if dst_node is None:
                if attr == "extractall" and node.args:
                    dst_node = node.args[0]
                elif attr == "extract" and len(node.args) >= 2:
                    dst_node = node.args[1]
            if not _proven_temp(dst_node):
                return True
            continue

        # 10) Any other call passing a mutating ``mode=`` keyword argument.
        mode_kw = _get_call_keyword(node, "mode")
        if mode_kw is not None:
            mode_str = _extract_constant_str(mode_kw)
            if mode_str is not None and _is_mutating_file_mode(mode_str):
                if not _proven_temp(node.args[0] if node.args else None):
                    return True
    return False


def _classify_archive_extract_segment(
    cmd: str,
    rest: Sequence[str],
    heredoc_bodies: Sequence[str] = (),
) -> tuple[bool, str | None]:
    """Return ``(is_archive_extract, optional_dest_dir_hint)`` for one shell segment."""
    if cmd == "unzip":
        if _is_readonly_unzip_args(rest):
            return False, None
        dest: str | None = None
        idx = 0
        while idx < len(rest):
            tok = rest[idx]
            if tok == "-d" and idx + 1 < len(rest):
                dest = rest[idx + 1]
                idx += 2
                continue
            if tok.startswith("-d") and len(tok) > 2:
                dest = tok[2:]
            idx += 1
        return True, dest
    if cmd in {"tar", "gtar", "bsdtar"}:
        extracting = False
        dest = None
        idx = 0
        while idx < len(rest):
            tok = rest[idx]
            if tok in {"-x", "--extract", "--get"}:
                extracting = True
            elif tok in {"-C", "--directory"} and idx + 1 < len(rest):
                dest = rest[idx + 1]
                idx += 2
                continue
            elif tok.startswith("--directory="):
                dest = tok.split("=", 1)[1]
            elif tok.startswith("-C") and len(tok) > 2:
                dest = tok[2:]
            elif tok.startswith("-") and not tok.startswith("--"):
                flags = tok[1:]
                if "x" in flags and "c" not in flags and "t" not in flags:
                    extracting = True
            elif idx == 0 and tok.isalpha() and len(tok) <= 6:
                if "x" in tok and "c" not in tok and "t" not in tok:
                    extracting = True
            idx += 1
        return (True, dest) if extracting else (False, None)
    if cmd in {"7z", "7za", "7zz", "unrar"}:
        sub = next((t.lower() for t in rest if not t.startswith("-")), "")
        if sub not in {"x", "e"}:
            return False, None
        dest = None
        for tok in rest:
            if tok.startswith("-o") and len(tok) > 2:
                dest = tok[2:]
                break
        return True, dest
    if _PYTHON_BIN_RE.match(cmd):
        idx = 0
        n = len(rest)
        while idx < n:
            tok = rest[idx]
            if tok == "-m" and idx + 1 < n:
                mod = rest[idx + 1].lower()
                mod_args = rest[idx + 2 :]
                if mod in {"zipfile", "tarfile"}:
                    for m_i, m_tok in enumerate(mod_args):
                        if m_tok in {"-e", "--extract"}:
                            dest_hint = mod_args[m_i + 2] if m_i + 2 < len(mod_args) else None
                            return True, dest_hint
                return False, None
            if tok == "-c" and idx + 1 < n:
                return (_is_archive_extract_eval_code(rest[idx + 1]), None)
            if tok.startswith("-c") and len(tok) > 2:
                return (_is_archive_extract_eval_code(tok[2:]), None)
            if tok == "-" and heredoc_bodies:
                return (_is_archive_extract_eval_code("\n".join(heredoc_bodies)), None)
            if tok.startswith("-"):
                idx += 1
                continue
            break
        if heredoc_bodies:
            return (_is_archive_extract_eval_code("\n".join(heredoc_bodies)), None)
    return False, None


def _is_archive_extract_shell_command(command: str) -> tuple[bool, bool, tuple[str, ...]]:
    """Return ``(has_extract, has_subsequent_mutating_segment, dest_dir_hints)``."""
    stripped = (command or "").strip()
    if not stripped:
        return False, False, ()
    heredoc_bodies: list[str] = []
    try:
        tokens = _tokenize_shell(stripped, heredoc_bodies_out=heredoc_bodies)
    except ValueError:
        return False, False, ()
    segments = _split_shell_segments(tokens)
    if not segments:
        return False, False, ()
    has_extract = False
    has_subseq_mut = False
    dest_hints: list[str] = []
    heredoc_cursor = 0
    for segment in segments:
        seg_heredoc_count = sum(1 for tok in segment if tok.is_op and tok.value == "<<")
        seg_heredocs = heredoc_bodies[heredoc_cursor : heredoc_cursor + seg_heredoc_count]
        heredoc_cursor += seg_heredoc_count
        words, has_redirect = _extract_segment_words_and_check_redirects(segment)
        unwrapped = _unwrap_shell_verify_command(words)
        if unwrapped is None:
            if has_extract and has_redirect:
                has_subseq_mut = True
            continue
        cmd, rest = unwrapped
        is_ext, dest_hint = _classify_archive_extract_segment(cmd, rest, seg_heredocs)
        if is_ext:
            has_extract = True
            if dest_hint and dest_hint not in dest_hints:
                dest_hints.append(dest_hint)
            if has_redirect:
                has_subseq_mut = True
            continue
        if has_extract:
            if has_redirect:
                has_subseq_mut = True
            elif cmd not in _SHELL_NEUTRAL_SETUP_BINS and not _is_read_only_shell_segment_words(
                cmd, rest
            ):
                has_subseq_mut = True
    return has_extract, has_subseq_mut, tuple(dest_hints)


def _detect_git_write_activity(command: str) -> bool:
    """Return True when ``command`` invokes a state-changing git subcommand (add/commit/push)."""
    stripped = (command or "").strip()
    if not stripped or "git" not in stripped.lower():
        return False
    try:
        tokens = _tokenize_shell(stripped)
    except ValueError:
        return bool(
            re.search(
                r"\bgit\b[^\n;&|]*\b(?:add|stage|commit|push|mv|rm|init|merge|rebase)\b",
                stripped,
                re.IGNORECASE,
            )
        )
    for segment in _split_shell_segments(tokens):
        words, _ = _extract_segment_words_and_check_redirects(segment)
        idx = 0
        while idx < len(words) and _SHELL_ENV_ASSIGN_RE.match(words[idx]):
            idx += 1
        if idx >= len(words) or os.path.basename(words[idx]).lower() != "git":
            continue
        sub, _ = _git_subcommand_and_args(words[idx + 1 :])
        if sub in _GIT_WRITE_SUBCOMMANDS:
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


def _is_mutating_file_mode(value: str) -> bool:
    """Return True when ``value`` is a Python file mode that writes or creates."""
    return bool(_FILE_MODE_RE.fullmatch(value)) and any(ch in value for ch in "wax+")


def _extract_constant_str(node: ast.AST) -> str | None:
    """Extract a static string literal (including constant ``+`` concatenations)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _extract_constant_str(node.left)
        right = _extract_constant_str(node.right)
        if left is not None and right is not None:
            return left + right
    return None


def _is_constant_none(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def _sanitize_sql_for_classification(sql: str) -> str:
    """Strip SQL comments and replace quoted literals with spaces for keyword inspection.

    Returns an empty string on unclosed comments or string literals so malformed
    SQL fails closed as mutating.
    """
    out: list[str] = []
    idx = 0
    length = len(sql)
    while idx < length:
        ch = sql[idx]
        if ch == "-" and idx + 1 < length and sql[idx + 1] == "-":
            idx += 2
            while idx < length and sql[idx] != "\n":
                idx += 1
            out.append(" ")
            continue
        if ch == "/" and idx + 1 < length and sql[idx + 1] == "*":
            end = sql.find("*/", idx + 2)
            if end == -1:
                return ""
            idx = end + 2
            out.append(" ")
            continue
        if ch in ("'", '"'):
            quote = ch
            idx += 1
            closed = False
            while idx < length:
                if sql[idx] == quote:
                    if idx + 1 < length and sql[idx + 1] == quote:
                        idx += 2
                        continue
                    idx += 1
                    closed = True
                    break
                idx += 1
            if not closed:
                return ""
            out.append(" ")
            continue
        out.append(ch)
        idx += 1
    return "".join(out).strip().rstrip(" \t\r\n;")


def _is_readonly_sql(sql: str) -> bool:
    """Return True only when ``sql`` is a single clearly read-only SQL statement."""
    cleaned = _sanitize_sql_for_classification(sql)
    if not cleaned or ";" in cleaned:
        return False
    if _SQL_SELECT_HEAD_RE.match(cleaned) is not None:
        # Reject ``SELECT ... INTO <table|OUTFILE|DUMPFILE>`` table/file writes.
        return _SQL_SELECT_INTO_RE.search(cleaned) is None
    if _SQL_EXPLAIN_HEAD_RE.match(cleaned) is not None:
        # Postgres ``EXPLAIN ANALYZE <DML>`` executes the inner statement; verify
        # that any ANALYZE-bearing EXPLAIN wraps a read-only query.
        if re.search(r"\bANALYZE\b", cleaned, re.IGNORECASE):
            return bool(
                re.search(r"\bSELECT\b", cleaned, re.IGNORECASE)
                and _SQL_MUTATING_KEYWORD_RE.search(cleaned) is None
                and _SQL_SELECT_INTO_RE.search(cleaned) is None
            )
        return True
    if _SQL_PRAGMA_HEAD_RE.match(cleaned) is not None:
        if "=" in cleaned or _SQL_MUTATING_PRAGMA_RE.match(cleaned) is not None:
            return False
        if "(" in cleaned:
            pragma_match = _SQL_CALL_PRAGMA_RE.match(cleaned)
            if pragma_match is None:
                return False
            return pragma_match.group(1).lower() in _SQL_READONLY_CALL_PRAGMAS
        return _SQL_BARE_PRAGMA_RE.match(cleaned) is not None
    if _SQL_WITH_HEAD_RE.match(cleaned) is not None:
        return bool(
            re.search(r"\bSELECT\b", cleaned, re.IGNORECASE)
            and _SQL_MUTATING_KEYWORD_RE.search(cleaned) is None
            and _SQL_SELECT_INTO_RE.search(cleaned) is None
        )
    return False


def _collect_eval_imports(tree: ast.AST) -> tuple[dict[str, str], dict[str, str]]:
    """Collect ``import`` and ``from ... import`` aliases for AST call resolution."""
    module_aliases: dict[str, str] = {}
    symbol_aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    module_aliases[alias.asname] = alias.name
                else:
                    top = alias.name.split(".")[0]
                    module_aliases[top] = top
        elif isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                if alias.name == "*":
                    continue
                local = alias.asname or alias.name
                symbol_aliases[local] = f"{node.module}.{alias.name}"
    return module_aliases, symbol_aliases


def _raw_ast_dotted_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _raw_ast_dotted_name(node.value)
        if base:
            return f"{base}.{node.attr}"
    return None


def _resolve_ast_dotted_name(
    node: ast.AST,
    module_aliases: Mapping[str, str],
    symbol_aliases: Mapping[str, str],
) -> str | None:
    if isinstance(node, ast.Name):
        if node.id in symbol_aliases:
            return symbol_aliases[node.id]
        return module_aliases.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        base = _resolve_ast_dotted_name(node.value, module_aliases, symbol_aliases)
        if base:
            return f"{base}.{node.attr}"
    return None


def _is_http_client_ctor_call(
    node: ast.AST,
    module_aliases: Mapping[str, str],
    symbol_aliases: Mapping[str, str],
) -> bool:
    if not isinstance(node, ast.Call):
        return False
    dotted = _resolve_ast_dotted_name(node.func, module_aliases, symbol_aliases) or ""
    return dotted in _EVAL_HTTP_CLIENT_CONSTRUCTORS


def _collect_eval_http_clients(
    tree: ast.AST,
    module_aliases: Mapping[str, str],
    symbol_aliases: Mapping[str, str],
) -> set[str]:
    """Collect locally assigned and ``with``/``async with``-bound HTTP client names."""
    clients: set[str] = set()
    aliases: list[tuple[str, str]] = []

    def _record_binding(target: ast.AST, value: ast.AST) -> None:
        target_name = _raw_ast_dotted_name(target)
        if not target_name:
            return
        if _is_http_client_ctor_call(value, module_aliases, symbol_aliases):
            clients.add(target_name)
        else:
            src_name = _raw_ast_dotted_name(value)
            if src_name:
                aliases.append((target_name, src_name))

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                _record_binding(target, node.value)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            _record_binding(node.target, node.value)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    _record_binding(item.optional_vars, item.context_expr)
        elif isinstance(node, ast.NamedExpr):
            _record_binding(node.target, node.value)

    changed = True
    while changed:
        changed = False
        for dst, src in aliases:
            if src in clients and dst not in clients:
                clients.add(dst)
                changed = True
    return clients


def _looks_like_http_url_node(node: ast.AST) -> bool:
    static = _extract_constant_str(node)
    if static is not None:
        return static.strip().lower().startswith(("http://", "https://"))
    if isinstance(node, ast.JoinedStr) and node.values:
        first = node.values[0]
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            return first.value.strip().lower().startswith(("http://", "https://"))
    return False


def _is_http_client_receiver(
    receiver: ast.AST,
    http_clients: AbstractSet[str],
    module_aliases: Mapping[str, str],
    symbol_aliases: Mapping[str, str],
    dotted: str,
) -> bool:
    if _is_http_client_ctor_call(receiver, module_aliases, symbol_aliases):
        return True
    raw_receiver = _raw_ast_dotted_name(receiver)
    if raw_receiver and raw_receiver in http_clients:
        return True
    return any(hint in dotted.lower() for hint in _EVAL_HTTP_RECEIVER_HINTS)


def _get_call_keyword(call: ast.Call, name: str) -> ast.expr | None:
    for kw in call.keywords:
        if kw.arg == name:
            return kw.value
    return None


def _is_safe_subprocess_stream(
    node: ast.expr, module_aliases: Mapping[str, str], symbol_aliases: Mapping[str, str]
) -> bool:
    if _is_constant_none(node):
        return True
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int)
        and not isinstance(node.value, bool)
        and node.value < 0
    ):
        return True
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
    ):
        val = node.operand.value
        return isinstance(val, int) and not isinstance(val, bool) and val > 0
    resolved = _resolve_ast_dotted_name(node, module_aliases, symbol_aliases) or ""
    leaf = resolved.rsplit(".", 1)[-1]
    return leaf in {"PIPE", "DEVNULL", "STDOUT"}


def _is_mutating_subprocess_call(
    call: ast.Call,
    module_aliases: Mapping[str, str],
    symbol_aliases: Mapping[str, str],
) -> bool:
    if any(kw.arg is None for kw in call.keywords) or any(
        isinstance(arg, ast.Starred) for arg in call.args
    ):
        return True
    # Fail closed on ``executable=`` / ``preexec_fn=`` overrides and positional
    # ``Popen(args, bufsize, executable, stdin, stdout, stderr, preexec_fn, ...)``.
    for dangerous_kw in ("executable", "preexec_fn"):
        val = _get_call_keyword(call, dangerous_kw)
        if val is not None and not _is_constant_none(val):
            return True
    if len(call.args) >= 3 and not _is_constant_none(call.args[2]):
        return True
    if len(call.args) >= 5 and not _is_safe_subprocess_stream(
        call.args[4], module_aliases, symbol_aliases
    ):
        return True
    if len(call.args) >= 6 and not _is_safe_subprocess_stream(
        call.args[5], module_aliases, symbol_aliases
    ):
        return True
    if len(call.args) >= 7:
        return True
    for stream_kw in ("stdout", "stderr"):
        val = _get_call_keyword(call, stream_kw)
        if val is not None and not _is_safe_subprocess_stream(val, module_aliases, symbol_aliases):
            return True
    cmd_node = call.args[0] if call.args else _get_call_keyword(call, "args")
    if cmd_node is None:
        return True
    shell_kw = _get_call_keyword(call, "shell")
    if shell_kw is not None and not isinstance(shell_kw, ast.Constant):
        return True
    shell_is_true = isinstance(shell_kw, ast.Constant) and bool(shell_kw.value)
    cmd_str = _extract_constant_str(cmd_node)
    if cmd_str is not None:
        return _is_mutating_shell_command(cmd_str)
    if isinstance(cmd_node, (ast.List, ast.Tuple)) and cmd_node.elts:
        parts: list[str] = []
        for elt in cmd_node.elts:
            piece = _extract_constant_str(elt)
            if piece is None:
                return True
            parts.append(piece)
        if shell_is_true:
            return _is_mutating_shell_command(parts[0]) if len(parts) == 1 else True
        return _is_mutating_shell_command(" ".join(shlex.quote(p) for p in parts))
    return True


def _is_mutating_eval_call(
    call: ast.Call,
    module_aliases: Mapping[str, str],
    symbol_aliases: Mapping[str, str],
    http_clients: AbstractSet[str] = frozenset(),
) -> bool:
    dotted = _resolve_ast_dotted_name(call.func, module_aliases, symbol_aliases) or ""
    attr = call.func.attr if isinstance(call.func, ast.Attribute) else None
    has_kw_unpack = any(kw.arg is None for kw in call.keywords)
    has_arg_unpack = any(isinstance(arg, ast.Starred) for arg in call.args)

    if dotted in _EVAL_MUTATING_DOTTED_FUNCS:
        return True
    if dotted == "tool" or dotted.startswith("tool."):
        # Parent tool bridge calls (e.g. GUI actions / writes) execute outside
        # eval_worker's local syscall hook and must never count as pure reads.
        return True
    if dotted.startswith("shutil.copy"):
        return True

    # 1) Subprocess invocations: read-only only when the command is static and
    #    passes ``_is_mutating_shell_command`` with no file stdout/stderr sink.
    if dotted in _EVAL_SUBPROCESS_FUNCS:
        return _is_mutating_subprocess_call(call, module_aliases, symbol_aliases)

    # 2a) ``shelve.open`` / ``dbm.open``: mutating unless ``flag`` / ``args[1]``
    #     is explicitly the constant string ``"r"``.
    if dotted in _EVAL_DBM_OPEN_FUNCS:
        if has_kw_unpack or has_arg_unpack:
            return True
        flag_kw = _get_call_keyword(call, "flag")
        if flag_kw is not None and len(call.args) >= 2:
            return True
        flag_node = (
            flag_kw if flag_kw is not None else (call.args[1] if len(call.args) >= 2 else None)
        )
        if flag_node is None:
            return True
        return _extract_constant_str(flag_node) != "r"

    # 2b) ``open(...)`` / ``Path.open(...)`` / ``ZipFile(...)`` / ``mode=...``.
    mode_kw = _get_call_keyword(call, "mode")
    if mode_kw is not None:
        mode_str = _extract_constant_str(mode_kw)
        if mode_str is not None and _is_mutating_file_mode(mode_str):
            return True
        if mode_str is None and (dotted in _EVAL_PATH_OPEN_FUNCS or attr == "open"):
            return True

    if dotted in _EVAL_PATH_OPEN_FUNCS:
        if has_kw_unpack or has_arg_unpack:
            return True
        if len(call.args) >= 2:
            arg_mode = _extract_constant_str(call.args[1])
            if arg_mode is None or _is_mutating_file_mode(arg_mode):
                return True
        return False

    if attr == "open":
        assert isinstance(call.func, ast.Attribute)
        receiver_dotted = (
            _resolve_ast_dotted_name(call.func.value, module_aliases, symbol_aliases) or ""
        )
        if receiver_dotted in _EVAL_NON_PATH_OPEN_MODULES:
            if len(call.args) >= 2:
                arg_mode = _extract_constant_str(call.args[1])
                if arg_mode is not None and _is_mutating_file_mode(arg_mode):
                    return True
            return False
        if has_kw_unpack or has_arg_unpack:
            return True
        if len(call.args) >= 1:
            first_str = _extract_constant_str(call.args[0])
            if first_str is None:
                return True
            if _is_mutating_file_mode(first_str):
                return True
            if _FILE_MODE_RE.fullmatch(first_str):
                return False
            if len(call.args) >= 2:
                second_str = _extract_constant_str(call.args[1])
                if second_str is None or _is_mutating_file_mode(second_str):
                    return True
        return False

    if dotted == "os.open":
        if has_kw_unpack or has_arg_unpack:
            return True
        if len(call.args) >= 2:
            flag_name = _resolve_ast_dotted_name(call.args[1], module_aliases, symbol_aliases) or ""
            if flag_name in {"os.O_RDONLY", "O_RDONLY"}:
                return False
        return True

    # 3) ``.replace(...)``: ``os.replace``/``Path.replace`` only — never bare
    #    ``str.replace(old, new[, count])`` or string-literal ``.replace(...)``.
    if attr == "replace":
        assert isinstance(call.func, ast.Attribute)
        if isinstance(call.func.value, ast.Constant) and isinstance(
            call.func.value.value, (str, bytes)
        ):
            return False
        if len(call.args) == 1 and not call.keywords:
            return not isinstance(call.args[0], (ast.Dict, ast.List, ast.Set))
        if not call.args and len(call.keywords) == 1 and call.keywords[0].arg == "target":
            return True
        return False

    # 4) SQLite/DB ``.execute(...)``: allow static read-only SELECT/EXPLAIN/
    #    read-only PRAGMA/WITH...SELECT; flag DML/DDL and dynamic SQL.
    if attr == "execute":
        sql_node = (
            call.args[0]
            if call.args
            else (
                _get_call_keyword(call, "sql")
                or _get_call_keyword(call, "statement")
                or _get_call_keyword(call, "query")
            )
        )
        if sql_node is None:
            return True
        sql_str = _extract_constant_str(sql_node)
        if sql_str is None:
            return True
        return not _is_readonly_sql(sql_str)

    # 5) HTTP mutations via ``urllib.request``, ``requests``, ``httpx``,
    #    ``http.client``, ``aiohttp``, or ``urllib3`` clients.
    if dotted in {"urllib.request.urlopen", "urlopen"}:
        if has_kw_unpack or has_arg_unpack:
            return True
        if len(call.args) >= 2 and not _is_constant_none(call.args[1]):
            return True
        data_kw = _get_call_keyword(call, "data")
        if data_kw is not None and not _is_constant_none(data_kw):
            return True
        return False

    if dotted in {"urllib.request.Request", "Request"}:
        if has_kw_unpack or has_arg_unpack:
            return True
        if len(call.args) >= 2 and not _is_constant_none(call.args[1]):
            return True
        data_kw = _get_call_keyword(call, "data")
        if data_kw is not None and not _is_constant_none(data_kw):
            return True
        method_kw = _get_call_keyword(call, "method")
        if method_kw is not None:
            method_str = _extract_constant_str(method_kw)
            if method_str is None or method_str.strip().upper() not in _HTTP_READONLY_METHODS:
                return True
        return False

    has_http_kwarg = any(kw.arg in _EVAL_HTTP_CALL_KWARGS for kw in call.keywords)
    if dotted in {"requests.request", "httpx.request", "urllib3.request"} or (
        attr in {"request", "putrequest"}
        and isinstance(call.func, ast.Attribute)
        and (
            _is_http_client_receiver(
                call.func.value, http_clients, module_aliases, symbol_aliases, dotted
            )
            or has_http_kwarg
            or (len(call.args) >= 2 and _looks_like_http_url_node(call.args[1]))
        )
    ):
        method_node = call.args[0] if call.args else _get_call_keyword(call, "method")
        if method_node is None:
            return True
        method_str = _extract_constant_str(method_node)
        return method_str is None or method_str.strip().upper() not in _HTTP_READONLY_METHODS

    if attr in {"post", "put", "patch", "delete"} and isinstance(call.func, ast.Attribute):
        if _is_http_client_receiver(
            call.func.value, http_clients, module_aliases, symbol_aliases, dotted
        ):
            return True
        if has_http_kwarg:
            return True
        url_node = call.args[0] if call.args else _get_call_keyword(call, "url")
        if url_node is not None and _looks_like_http_url_node(url_node):
            return True

    # 6) General mutating file/save/export/archive/DB methods.
    if attr in _EVAL_MUTATING_METHODS:
        if dotted in _EVAL_NON_MUTATING_WRITE_CALLS:
            return False
        return True

    return False


def _is_mutating_eval_code(code: str) -> bool:
    """Return True when ``eval`` code shows state-changing operations.

    Uses ``ast.parse`` so comments, string literals, bare ``str.replace(...)``,
    and read-only SQL ``SELECT``/``EXPLAIN``/query-``PRAGMA``/``WITH ... SELECT``
    queries never inflate ``mutation_count``, falling back to a narrowed regex
    only on syntax/parse errors.
    """
    stripped = code.strip()
    if not stripped:
        return False
    try:
        tree = ast.parse(stripped)
    except (SyntaxError, ValueError):
        return _EVAL_MUTATING_FALLBACK_RE.search(stripped) is not None
    module_aliases, symbol_aliases = _collect_eval_imports(tree)
    http_clients = _collect_eval_http_clients(tree, module_aliases, symbol_aliases)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _is_mutating_eval_call(
            node, module_aliases, symbol_aliases, http_clients
        ):
            return True
    return False


_EVAL_DYNAMIC_EXEC_FUNCS: frozenset[str] = frozenset(
    {"exec", "eval", "builtins.exec", "builtins.eval", "compile"}
)
_EVAL_OS_UNLINK_OR_RENAME_FUNCS: frozenset[str] = frozenset(
    {
        "os.remove",
        "os.unlink",
        "os.rmdir",
        "os.rename",
        "os.replace",
        "shutil.rmtree",
        "shutil.move",
    }
)


_STRICT_OUTPUT_FREE_SUBPROCESS_BINS: frozenset[str] = frozenset(
    {
        "ffprobe",
        "mediainfo",
        "identify",
        "pdfinfo",
        "pdffonts",
        "file",
        "stat",
        "wc",
        "sha256sum",
        "md5sum",
        "shasum",
        "ls",
    }
)
_DYNAMIC_ARG_READONLY_GIT_SUBS: frozenset[str] = frozenset(
    {"status", "log", "diff", "show", "rev-parse", "ls-files", "ls-tree"}
)
_GIT_SUBPROCESS_DISALLOWED_FLAGS: frozenset[str] = frozenset(
    {"-o", "--output", "-c", "--ext-diff", "--textconv", "--exec", "--upload-pack"}
)


def _is_dynamic_readonly_git_subprocess(elts: Sequence[ast.expr]) -> bool:
    """Return True for read-only ``git`` argv lists with dynamic path/ref args."""
    idx = 1
    n = len(elts)
    sub: str | None = None
    while idx < n:
        piece = _extract_constant_str(elts[idx])
        if piece is None:
            return False
        if piece == "-C":
            idx += 2
            continue
        if piece in _GIT_SUBPROCESS_DISALLOWED_FLAGS or piece.startswith(
            ("--output=", "--exec=", "--upload-pack=", "-c")
        ):
            return False
        if piece.startswith("-"):
            idx += 1
            continue
        sub = piece.lower()
        idx += 1
        break
    if sub not in _DYNAMIC_ARG_READONLY_GIT_SUBS:
        return False
    for tail in elts[idx:]:
        piece = _extract_constant_str(tail)
        if piece is not None:
            if piece in _GIT_SUBPROCESS_DISALLOWED_FLAGS or piece.startswith(
                ("--output=", "--exec=", "--upload-pack=", "-o")
            ):
                return False
            continue
        # Reject flag-prefixed dynamic strings (e.g. ``f"--output={p}"``, ``f"-o{p}"``,
        # ``"--output=" + p``, or ``"--output={}".format(p)``).
        if isinstance(tail, ast.JoinedStr) and tail.values:
            first = tail.values[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                if first.value.startswith("-"):
                    return False
        elif isinstance(tail, ast.BinOp) and isinstance(tail.op, ast.Add):
            left_str = _extract_constant_str(tail.left)
            if left_str is not None and left_str.startswith("-"):
                return False
        elif (
            isinstance(tail, ast.Call)
            and isinstance(tail.func, ast.Attribute)
            and tail.func.attr == "format"
        ):
            fmt_str = _extract_constant_str(tail.func.value)
            if fmt_str is not None and fmt_str.startswith("-"):
                return False
    return True


def _is_verification_subprocess_call(
    call: ast.Call,
    module_aliases: Mapping[str, str],
    symbol_aliases: Mapping[str, str],
    *,
    cwd: Path | None = None,
    scratchpad_dir: Path | None = None,
) -> bool:
    """Return True when a subprocess call runs a read-only/verification command."""
    if not _is_mutating_subprocess_call(call, module_aliases, symbol_aliases):
        return True
    if any(kw.arg is None for kw in call.keywords) or any(
        isinstance(arg, ast.Starred) for arg in call.args
    ):
        return False
    for dangerous_kw in ("executable", "preexec_fn"):
        val = _get_call_keyword(call, dangerous_kw)
        if val is not None and not _is_constant_none(val):
            return False
    if len(call.args) >= 3 and not _is_constant_none(call.args[2]):
        return False
    if len(call.args) >= 5 and not _is_safe_subprocess_stream(
        call.args[4], module_aliases, symbol_aliases
    ):
        return False
    if len(call.args) >= 6 and not _is_safe_subprocess_stream(
        call.args[5], module_aliases, symbol_aliases
    ):
        return False
    if len(call.args) >= 7:
        return False
    for stream_kw in ("stdout", "stderr"):
        val = _get_call_keyword(call, stream_kw)
        if val is not None and not _is_safe_subprocess_stream(val, module_aliases, symbol_aliases):
            return False
    cmd_node = call.args[0] if call.args else _get_call_keyword(call, "args")
    if cmd_node is None:
        return False
    shell_kw = _get_call_keyword(call, "shell")
    if shell_kw is not None and not isinstance(shell_kw, ast.Constant):
        return False
    shell_is_true = isinstance(shell_kw, ast.Constant) and bool(shell_kw.value)
    cmd_str = _extract_constant_str(cmd_node)
    if cmd_str is not None:
        return _is_verification_shell_command(cmd_str, cwd=cwd, scratchpad_dir=scratchpad_dir)
    if isinstance(cmd_node, (ast.List, ast.Tuple)) and cmd_node.elts:
        parts: list[str] = []
        all_static = True
        for elt in cmd_node.elts:
            piece = _extract_constant_str(elt)
            if piece is None:
                all_static = False
                break
            parts.append(piece)
        if all_static:
            if shell_is_true:
                return (
                    _is_verification_shell_command(parts[0], cwd=cwd, scratchpad_dir=scratchpad_dir)
                    if len(parts) == 1
                    else False
                )
            return _is_verification_shell_command(
                " ".join(shlex.quote(p) for p in parts),
                cwd=cwd,
                scratchpad_dir=scratchpad_dir,
            )
        if not shell_is_true:
            head = _extract_constant_str(cmd_node.elts[0])
            if head is not None:
                head_bin = _strip_exe_suffix(os.path.basename(head).lower())
                if head_bin in _STRICT_OUTPUT_FREE_SUBPROCESS_BINS:
                    return True
                if head_bin == "git":
                    return _is_dynamic_readonly_git_subprocess(cmd_node.elts)
    return False


def _eval_has_external_or_subprocess_mutation(
    code: str,
    *,
    cwd: Path | None = None,
    scratchpad_dir: Path | None = None,
) -> bool:
    """Return True if ``code`` performs external side effects beyond local file open().

    Conservatively fails closed (returns ``True``) on syntax errors, ``tool()``
    bridge calls, ``exec``/``eval``, mutating HTTP requests, direct OS unlink/
    rename calls, or subprocess invocations that are not strictly read-only or
    verification commands. Used alongside syscall ``written_files`` (``eval``)
    and post-exec workspace mtime deltas (``bash``) to prove an inspection cell
    caused zero deliverable mutations.
    """
    stripped = (code or "").strip()
    if not stripped:
        return False
    try:
        tree = ast.parse(stripped)
    except (SyntaxError, ValueError):
        return True
    module_aliases, symbol_aliases = _collect_eval_imports(tree)
    http_clients = _collect_eval_http_clients(tree, module_aliases, symbol_aliases)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        dotted = _resolve_ast_dotted_name(node.func, module_aliases, symbol_aliases) or ""
        attr = node.func.attr if isinstance(node.func, ast.Attribute) else None
        has_kw_unpack = any(kw.arg is None for kw in node.keywords)
        has_arg_unpack = any(isinstance(arg, ast.Starred) for arg in node.args)

        if dotted == "tool" or dotted.startswith("tool."):
            return True
        if dotted in _EVAL_DYNAMIC_EXEC_FUNCS or dotted in _EVAL_OS_UNLINK_OR_RENAME_FUNCS:
            return True
        if dotted in _EVAL_SUBPROCESS_FUNCS:
            if not _is_verification_subprocess_call(
                node,
                module_aliases,
                symbol_aliases,
                cwd=cwd,
                scratchpad_dir=scratchpad_dir,
            ):
                return True
            continue
        if dotted in {"os.system", "os.popen"} or dotted.startswith(
            ("os.spawn", "os.exec", "os.posix_spawn")
        ):
            return True
        # C-level DB writes (e.g. libsqlite3 / duckdb / apsw) bypass Python's
        # PEP 578 ``open`` audit hook; fail closed on non-readonly DB opens,
        # commits, scripts/backups, and non-SELECT or dynamic SQL.
        if dotted in {
            "sqlite3.connect",
            "sqlite3.Connection",
            "duckdb.connect",
            "apsw.Connection",
        }:
            if not _is_readonly_db_connect_call(
                node,
                dotted,
                module_aliases,
                symbol_aliases,
                cwd=cwd,
                scratchpad_dir=scratchpad_dir,
            ):
                return True
            continue
        if attr in {"commit", "executemany", "executescript", "backup"}:
            return True
        if attr == "execute":
            sql_node = (
                node.args[0]
                if node.args
                else (
                    _get_call_keyword(node, "sql")
                    or _get_call_keyword(node, "statement")
                    or _get_call_keyword(node, "query")
                )
            )
            if sql_node is None:
                return True
            sql_str = _extract_constant_str(sql_node)
            if sql_str is None or not _is_readonly_sql(sql_str):
                return True
            continue
        # Mutating HTTP checks (mirrors _is_mutating_eval_call branch 5).
        if dotted in {"urllib.request.urlopen", "urlopen"}:
            if has_kw_unpack or has_arg_unpack:
                return True
            if len(node.args) >= 2 and not _is_constant_none(node.args[1]):
                return True
            data_kw = _get_call_keyword(node, "data")
            if data_kw is not None and not _is_constant_none(data_kw):
                return True
            continue
        if dotted in {"urllib.request.Request", "Request"}:
            if has_kw_unpack or has_arg_unpack:
                return True
            if len(node.args) >= 2 and not _is_constant_none(node.args[1]):
                return True
            data_kw = _get_call_keyword(node, "data")
            if data_kw is not None and not _is_constant_none(data_kw):
                return True
            method_kw = _get_call_keyword(node, "method")
            if method_kw is not None:
                method_str = _extract_constant_str(method_kw)
                if method_str is None or method_str.strip().upper() not in _HTTP_READONLY_METHODS:
                    return True
            continue
        has_http_kwarg = any(kw.arg in _EVAL_HTTP_CALL_KWARGS for kw in node.keywords)
        if dotted in {"requests.request", "httpx.request", "urllib3.request"} or (
            attr in {"request", "putrequest"}
            and isinstance(node.func, ast.Attribute)
            and (
                _is_http_client_receiver(
                    node.func.value, http_clients, module_aliases, symbol_aliases, dotted
                )
                or has_http_kwarg
                or (len(node.args) >= 2 and _looks_like_http_url_node(node.args[1]))
            )
        ):
            method_node = node.args[0] if node.args else _get_call_keyword(node, "method")
            if method_node is None:
                return True
            method_str = _extract_constant_str(method_node)
            if method_str is None or method_str.strip().upper() not in _HTTP_READONLY_METHODS:
                return True
            continue
        if attr in {"post", "put", "patch", "delete"} and isinstance(node.func, ast.Attribute):
            if _is_http_client_receiver(
                node.func.value, http_clients, module_aliases, symbol_aliases, dotted
            ):
                return True
            if has_http_kwarg:
                return True
            url_node = node.args[0] if node.args else _get_call_keyword(node, "url")
            if url_node is not None and _looks_like_http_url_node(url_node):
                return True
    return False


def _classify_archive_extract_eval_code(code: str) -> tuple[bool, bool, tuple[str, ...]]:
    """Return ``(is_extract, uses_subprocess, dest_hints)`` for ``eval`` archive code.

    ``is_extract`` is True only when the cell extracts an archive without also
    mutating/saving Office or markup deliverables in the same cell.
    """
    stripped = (code or "").strip()
    if not stripped:
        return False, False, ()
    try:
        tree = ast.parse(stripped)
    except (SyntaxError, ValueError):
        return False, False, ()
    module_aliases, symbol_aliases = _collect_eval_imports(tree)
    has_extract = False
    uses_subprocess = False
    has_write_back = False
    dest_hints: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        dotted = _resolve_ast_dotted_name(node.func, module_aliases, symbol_aliases) or ""
        attr = node.func.attr if isinstance(node.func, ast.Attribute) else None
        if attr in {"extract", "extractall"}:
            has_extract = True
            dst_node = _get_call_keyword(node, "path")
            if dst_node is None:
                if attr == "extractall" and node.args:
                    dst_node = node.args[0]
                elif attr == "extract" and len(node.args) >= 2:
                    dst_node = node.args[1]
            dst_str = _extract_constant_path_str(dst_node, module_aliases, symbol_aliases)
            if dst_str:
                dest_hints.append(dst_str)
        elif dotted == "shutil.unpack_archive":
            has_extract = True
            dst_node = (
                node.args[1] if len(node.args) >= 2 else _get_call_keyword(node, "extract_dir")
            )
            dst_str = _extract_constant_path_str(dst_node, module_aliases, symbol_aliases)
            if dst_str:
                dest_hints.append(dst_str)
        elif dotted in _EVAL_SUBPROCESS_FUNCS or dotted in {"os.system", "os.popen"}:
            cmd_node = node.args[0] if node.args else _get_call_keyword(node, "args")
            cmd_str = _extract_constant_str(cmd_node) if cmd_node is not None else None
            if cmd_str is None and isinstance(cmd_node, (ast.List, ast.Tuple)) and cmd_node.elts:
                pieces: list[str] = []
                for elt in cmd_node.elts:
                    p = _extract_constant_str(elt)
                    if p is None:
                        pieces = []
                        break
                    pieces.append(p)
                if pieces:
                    cmd_str = " ".join(shlex.quote(p) for p in pieces)
            if cmd_str:
                is_ext, subseq_mut, hints = _is_archive_extract_shell_command(cmd_str)
                if is_ext and not subseq_mut:
                    has_extract = True
                    uses_subprocess = True
                    cwd_hint = _extract_constant_path_str(
                        _get_call_keyword(node, "cwd"), module_aliases, symbol_aliases
                    )
                    for h in hints:
                        if h:
                            if cwd_hint and not os.path.isabs(h):
                                dest_hints.append(os.path.join(cwd_hint, h))
                            else:
                                dest_hints.append(h)
                    if not hints and cwd_hint:
                        dest_hints.append(cwd_hint)
        elif attr in {"save", "to_excel", "write_text", "write_bytes"}:
            has_write_back = True
    is_extract = has_extract and not has_write_back
    return is_extract, (uses_subprocess if is_extract else False), tuple(dict.fromkeys(dest_hints))


def _is_archive_extract_eval_code(code: str) -> bool:
    """Return True when ``eval`` code extracts an archive without editing Office/markup files."""
    is_extract, _uses_subproc, _hints = _classify_archive_extract_eval_code(code)
    return is_extract


def _is_readonly_desktop_actions(arguments: Mapping[str, Any]) -> bool:
    """Return True when ``arguments['actions']`` is a non-empty batch of read-only GUI ops."""
    actions = arguments.get("actions")
    if not isinstance(actions, Sequence) or isinstance(actions, (str, bytes, bytearray)):
        return False
    if not actions:
        return False
    for entry in actions:
        if not isinstance(entry, Mapping):
            return False
        action_type = entry.get("type")
        if not isinstance(action_type, str):
            return False
        if action_type.strip().lower() not in _READ_ONLY_DESKTOP_ACTION_TYPES:
            return False
    return True


def _is_localhost_url(url: str) -> bool:
    """Return True when ``url`` targets loopback (localhost / 127.0.0.1 / ::1)."""
    try:
        parsed = urlparse((url or "").strip())
    except ValueError:
        return False
    return (parsed.hostname or "").strip().lower() in _LOOPBACK_URL_HOSTS


def _extract_urls_from_text(text: str, *, limit: int = MAX_REFERENCED_URLS) -> list[str]:
    """Extract candidate HTTP(S) URLs from command, code, or tool arguments."""
    if not text or "http" not in text.lower():
        return []
    found: list[str] = []
    seen: set[str] = set()
    for match in _HTTP_URL_RE.finditer(text):
        raw = match.group(0).rstrip(".,;:!?")
        if not raw or raw in seen:
            continue
        seen.add(raw)
        found.append(raw)
        if len(found) >= limit:
            break
    return found


def _clean_path_candidate(raw: str) -> str | None:
    """Validate and clean one shell/eval path token against basic noise filters."""
    cleaned = (raw or "").strip().strip("\"'")
    if not cleaned:
        return None
    if cleaned.startswith("-") or cleaned.startswith("$"):
        return None
    if any(ch in cleaned for ch in "*?[]\n\r\x00`") or "://" in cleaned or "$(" in cleaned:
        return None
    suffix = Path(cleaned).suffix.lower()
    if not suffix or suffix not in _TRACKABLE_PATH_EXTENSIONS:
        return None
    if cleaned.lower() == suffix:
        return None
    if _has_skipped_path_segment(cleaned):
        return None
    return cleaned


def _is_non_gui_app_invocation(base: str, rest_args: Sequence[str]) -> bool:
    """Return True when flags turn a GUI desktop binary into a headless/batch CLI call."""
    lowered_args = [w.lower() for w in rest_args]
    flag_set = set(lowered_args)
    if flag_set & _NON_GUI_APP_FLAGS:
        return True
    if any(arg.startswith(_NON_GUI_APP_FLAG_PREFIXES) for arg in lowered_args):
        return True
    if base == "blender" and (flag_set & _BLENDER_NON_GUI_FLAGS):
        return True
    if base == "gimp":
        if flag_set & _GIMP_NON_GUI_FLAGS:
            return True
        # Combined short flags such as ``gimp -idf`` or ``gimp -ib``.
        if any(
            arg.startswith("-")
            and not arg.startswith("--")
            and len(arg) > 2
            and any(ch in arg[1:] for ch in ("i", "b"))
            for arg in lowered_args
        ):
            return True
    if base == "inkscape":
        if flag_set & _INKSCAPE_NON_GUI_FLAGS:
            return True
        if any(arg.startswith(_INKSCAPE_NON_GUI_PREFIXES) for arg in lowered_args):
            return True
    if base == "code" and (flag_set & _CODE_NON_GUI_FLAGS):
        return True
    return False


def _detect_gui_app_launch(command: str) -> bool:
    """Return True when ``command`` launches a common interactive GUI desktop app."""
    stripped = (command or "").strip()
    if not stripped:
        return False
    try:
        tokens = _tokenize_shell(stripped)
    except ValueError:
        tokens = [_ShellToken(part) for part in stripped.split()]
    for segment in _split_shell_segments(tokens):
        words, _ = _extract_segment_words_and_check_redirects(segment)
        idx = 0
        while idx < len(words):
            tok = words[idx]
            if _SHELL_ENV_ASSIGN_RE.match(tok):
                idx += 1
                continue
            base = os.path.basename(tok).lower()
            if base in _LAUNCHER_WRAPPER_BINS:
                idx += 1
                value_flags = _WRAPPER_VALUE_FLAGS.get(base, frozenset())
                while idx < len(words):
                    w = words[idx]
                    if w == "--":
                        idx += 1
                        break
                    if base == "env" and _SHELL_ENV_ASSIGN_RE.match(w):
                        idx += 1
                        continue
                    if w in value_flags:
                        idx += 2
                        continue
                    if w.startswith("-"):
                        idx += 1
                        continue
                    break
                if base == "timeout" and idx < len(words):
                    idx += 1  # skip duration argument (e.g. ``10`` or ``30s``)
                continue
            if base in _GUI_APP_LAUNCH_BINS:
                if _is_non_gui_app_invocation(base, words[idx + 1 :]):
                    break
                return True
            break
    return False


def _extract_quoted_paths_from_code(
    code: str, *, limit: int = _MAX_EXTRACTED_PATHS_PER_CALL
) -> list[tuple[str, bool]]:
    """Extract up to ``limit`` quoted path candidates and write-sink hints from code."""
    results: list[tuple[str, bool]] = []
    seen: set[str] = set()
    for match in _QUOTED_PATH_RE.finditer(code):
        candidate = _clean_path_candidate(match.group(1))
        if candidate is None or candidate in seen:
            continue
        before = code[max(0, match.start() - 60) : match.start()]
        after = code[match.end() : min(len(code), match.end() + 48)]
        looks_write = bool(
            _EVAL_WRITE_BEFORE_RE.search(before) or _EVAL_WRITE_AFTER_RE.search(after)
        )
        seen.add(candidate)
        results.append((candidate, looks_write))
        if len(results) >= limit:
            break
    return results


_SHELL_STATIC_VAR_ASSIGN_RE = re.compile(
    r"""(?:^|[\n;&|])[ \t]*(?:export[ \t]+)?"""
    r"""([A-Za-z_][A-Za-z0-9_]*)=(?:"([^"\n\r]*)"|'([^'\n\r]*)'|([^\s;&|"'<>]+))"""
)
_SHELL_HOME_VAR_RE = re.compile(r"\$\{HOME\}|\$HOME(?![A-Za-z0-9_])")
_SHELL_VAR_REF_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)")
_PROMPT_URL_STRIP_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s\"'<>)\]]+")
_PROMPT_QUOTED_PATH_RE = re.compile(
    r"""[`"']([^`"'<>|\n\r]{0,220}/[^`"'<>|\n\r]{1,120}\.[A-Za-z0-9]{1,8})[`"']"""
)
_PROMPT_UNQUOTED_PATH_RE = re.compile(
    r"""(?<![A-Za-z0-9_@/:])"""
    r"""((?:\$\{HOME\}|\$HOME|~)?/[A-Za-z0-9._/+-]{1,240}\.[A-Za-z0-9]{1,8}"""
    r"""|(?:[A-Za-z0-9._-]+/)+[A-Za-z0-9._-]+\.[A-Za-z0-9]{1,8})"""
    r"""(?![A-Za-z0-9_/])"""
)


def _extract_simple_shell_vars(command: str, *, home_str: str | None = None) -> dict[str, str]:
    """Statically extract up to 16 scalar shell variable assignments (zero shell eval).

    Rejects command substitutions (``$(...)``), backticks, newlines, and overly
    long values so dynamic shell constructs never produce synthetic paths.
    """
    if not command or "=" not in command:
        return {}
    resolved_home = home_str if home_str is not None else str(Path.home())
    found: dict[str, str] = {}
    for match in _SHELL_STATIC_VAR_ASSIGN_RE.finditer(command):
        if len(found) >= 16:
            break
        var_name = match.group(1)
        dq_val, sq_val, bare_val = match.group(2), match.group(3), match.group(4)
        is_single_quoted = sq_val is not None
        raw_val = sq_val if is_single_quoted else (dq_val if dq_val is not None else bare_val)
        if raw_val is None or len(raw_val) > 512:
            continue
        if "$(" in raw_val or "`" in raw_val or "\n" in raw_val or "\r" in raw_val:
            continue
        # Resolve only $HOME / ${HOME} on word boundaries inside double-quoted or
        # unquoted values (non-recursive single pass) so ``OUT="$HOME/Desktop/out.pdf"``
        # works without corrupting sibling vars like ``$HOME_DIR``.
        if not is_single_quoted and "$" in raw_val:
            raw_val = _SHELL_HOME_VAR_RE.sub(lambda _m: resolved_home, raw_val)
        found[var_name] = raw_val
    return found


def _expand_static_shell_path(
    raw: str,
    shell_vars: Mapping[str, str],
    *,
    home_str: str,
) -> str:
    """Single-pass static expansion of ``$HOME``, ``${HOME}``, and known scalar vars.

    Leaves unknown ``$VAR`` references untouched so :func:`_clean_path_candidate`
    continues to reject unexpanded shell variables.
    """
    if not raw or "$" not in raw:
        return raw

    def _replace(match: re.Match[str]) -> str:
        name = match.group(1) or match.group(2) or ""
        if name == "HOME":
            return shell_vars.get("HOME", home_str)
        if name in shell_vars:
            return shell_vars[name]
        return match.group(0)

    return _SHELL_VAR_REF_RE.sub(_replace, raw)


def extract_prompt_mentioned_paths(
    request_text: str,
    *,
    cwd: Path | str | None = None,
    limit: int = 16,
) -> tuple[str, ...]:
    """Extract explicit trackable file paths mentioned in a user request.

    Supports absolute paths (``/abs/path.ext``), ``~/...``, ``$HOME/...``,
    ``${HOME}/...``, and relative directory paths containing ``/``
    (``Desktop/deck.pptx``, ``Documents/budget.xlsx``), while stripping URLs
    and skipping sensitive paths or excluded directory segments.
    """
    if not request_text or limit <= 0:
        return ()
    cwd_path = Path(cwd).expanduser() if cwd is not None else None
    home_str = str(Path.home())
    # Strip URLs first so URL path segments (e.g. https://example.com/a/b.pdf)
    # never impersonate local filesystem paths.
    scrubbed_text = _PROMPT_URL_STRIP_RE.sub(" ", request_text)

    extracted: list[str] = []
    seen_norm: set[str] = set()

    def _consider(raw_cand: str) -> None:
        if len(extracted) >= limit:
            return
        expanded = _expand_static_shell_path(raw_cand.strip(), {}, home_str=home_str)
        cleaned = _clean_path_candidate(expanded)
        if cleaned is None or _is_sensitive_candidate(cleaned, cwd_path):
            return
        norm = _normalize_path_str(cleaned, cwd_path)
        if (
            not norm
            or norm in seen_norm
            or _has_skipped_path_segment(norm)
            or _is_sensitive_candidate(norm, cwd_path)
        ):
            return
        seen_norm.add(norm)
        extracted.append(cleaned)

    for match in _PROMPT_QUOTED_PATH_RE.finditer(scrubbed_text):
        _consider(match.group(1))
        if len(extracted) >= limit:
            return tuple(extracted)
    for match in _PROMPT_UNQUOTED_PATH_RE.finditer(scrubbed_text):
        _consider(match.group(1))
        if len(extracted) >= limit:
            break
    return tuple(extracted)


def _extract_bash_path_candidates(
    command: str,
    *,
    limit: int = _MAX_EXTRACTED_PATHS_PER_CALL,
    cwd: Path | None = None,
    scratchpad_dir: Path | None = None,
) -> list[tuple[str, bool]]:
    """Extract up to ``limit`` ``(raw_path, is_write_target)`` pairs from a shell command."""
    candidates: list[tuple[str, bool]] = []
    seen_index: dict[str, int] = {}
    home_str = str(Path.home())
    shell_vars = _extract_simple_shell_vars(command, home_str=home_str)
    if scratchpad_dir is not None and "LOCAL_OPERATOR_SCRATCHPAD" not in shell_vars:
        shell_vars["LOCAL_OPERATOR_SCRATCHPAD"] = str(scratchpad_dir)
    if "TMPDIR" not in shell_vars:
        shell_vars["TMPDIR"] = tempfile.gettempdir()
    effective_cwd: Path | None = cwd

    def _expand(raw: str) -> str:
        return _expand_static_shell_path(raw, shell_vars, home_str=home_str)

    def _add(raw: str, is_write: bool, *, apply_cwd: bool = False) -> None:
        cleaned = _clean_path_candidate(_expand(raw))
        if cleaned is None:
            return
        if (
            apply_cwd
            and effective_cwd is not None
            and effective_cwd != cwd
            and not os.path.isabs(cleaned)
            and not cleaned.startswith(("~", "$"))
        ):
            cleaned = str(effective_cwd / cleaned)
        if cleaned in seen_index:
            if is_write:
                candidates[seen_index[cleaned]] = (cleaned, True)
            return
        if len(candidates) >= limit:
            return
        seen_index[cleaned] = len(candidates)
        candidates.append((cleaned, is_write))

    try:
        tokens = _tokenize_shell(command)
    except ValueError:
        for part in command.split():
            if len(candidates) >= limit:
                break
            _add(part, False)
        for path_str, looks_write in _extract_quoted_paths_from_code(command, limit=limit):
            if len(candidates) >= limit:
                break
            _add(path_str, looks_write)
        return candidates

    for preceding_op, segment in _split_shell_segments_with_ops(tokens):
        if len(candidates) >= limit:
            break
        if preceding_op in {"||", "|", "|&", "&"}:
            effective_cwd = cwd
        # Determine the leading command binary in this segment.
        cmd_bin = ""
        cmd_idx = -1
        for i, tok in enumerate(segment):
            if tok.is_op:
                break
            if _SHELL_ENV_ASSIGN_RE.match(tok.value):
                continue
            cmd_bin = os.path.basename(tok.value).lower()
            cmd_idx = i
            break

        if cmd_bin == "cd":
            cd_words = [tok.value for tok in segment[cmd_idx + 1 :] if not tok.is_op]
            has_op = any(tok.is_op for tok in segment)
            if not has_op:
                new_dir = _resolve_static_cd_target(
                    cd_words,
                    cwd=cwd,
                    effective_cwd=effective_cwd,
                    scratchpad_dir=scratchpad_dir,
                )
                effective_cwd = new_dir if new_dir is not None else cwd
            else:
                effective_cwd = cwd
            continue

        # Collect non-flag positional indices for cp/mv/tee/ffmpeg/soffice output heuristics.
        positionals: list[int] = []
        has_target_dir_flag = False
        soffice_convert_fmt = ""
        soffice_outdir = ""
        idx = cmd_idx + 1 if cmd_idx >= 0 else 0
        seg_len = len(segment)
        skip_next = False
        while idx < seg_len:
            tok = segment[idx]
            if skip_next:
                skip_next = False
                idx += 1
                continue
            if tok.is_op and tok.value in _SHELL_REDIRECT_OPS:
                if idx + 1 < seg_len and not segment[idx + 1].is_op:
                    target = segment[idx + 1].value
                    if target not in _BENIGN_REDIRECT_TARGETS and target not in {
                        "0",
                        "1",
                        "2",
                        "-",
                    }:
                        _add(target, True, apply_cwd=True)
                    idx += 2
                    continue
                idx += 1
                continue
            if tok.is_op and tok.value in {"<", "<<", "<<<"}:
                if idx + 1 < seg_len and not segment[idx + 1].is_op and tok.value == "<":
                    _add(segment[idx + 1].value, False)
                idx += 2
                continue
            if tok.is_op:
                idx += 1
                continue

            val = tok.value
            if cmd_bin in {"soffice", "libreoffice"}:
                if val in {"--convert-to", "-convert-to"}:
                    if idx + 1 < seg_len and not segment[idx + 1].is_op:
                        soffice_convert_fmt = _expand(segment[idx + 1].value).strip()
                        idx += 2
                        continue
                    idx += 1
                    continue
                if val.startswith(("--convert-to=", "-convert-to=")):
                    soffice_convert_fmt = _expand(val.split("=", 1)[1]).strip()
                    idx += 1
                    continue
                if val in {"--outdir", "-outdir"}:
                    if idx + 1 < seg_len and not segment[idx + 1].is_op:
                        soffice_outdir = _expand(segment[idx + 1].value).strip()
                        idx += 2
                        continue
                    idx += 1
                    continue
                if val.startswith(("--outdir=", "-outdir=")):
                    soffice_outdir = _expand(val.split("=", 1)[1]).strip()
                    idx += 1
                    continue
            if val in _SHELL_OUTPUT_FLAGS:
                is_readonly_dash_o = (val == "-o" and cmd_bin in _NON_OUTPUT_DASH_O_BINS) or (
                    cmd_bin in _READ_ONLY_SHELL_BINS
                )
                if is_readonly_dash_o:
                    idx += 1
                    continue
                if idx + 1 < seg_len and not segment[idx + 1].is_op:
                    _add(segment[idx + 1].value, True, apply_cwd=True)
                    idx += 2
                    continue
                idx += 1
                continue
            if val.startswith(("--output=", "--out=")):
                if cmd_bin not in _READ_ONLY_SHELL_BINS and cmd_bin not in _NON_OUTPUT_DASH_O_BINS:
                    _add(val.split("=", 1)[1], True, apply_cwd=True)
                idx += 1
                continue
            if cmd_bin in _SHELL_COPY_MOVE_BINS and (
                val in {"-t", "--target-directory"} or val.startswith("--target-directory=")
            ):
                has_target_dir_flag = True
                if val in {"-t", "--target-directory"}:
                    skip_next = True
                idx += 1
                continue
            if cmd_bin in _SHELL_FFMPEG_BINS and val == "-i":
                if idx + 1 < seg_len and not segment[idx + 1].is_op:
                    _add(segment[idx + 1].value, False)
                    idx += 2
                    continue
            if val.startswith("-"):
                idx += 1
                continue

            # A bare fd digit immediately before a redirect operator (``2>``,
            # ``2>&1``) belongs to the redirection, not positional operands.
            if (
                val.isdigit()
                and idx + 1 < seg_len
                and segment[idx + 1].is_op
                and segment[idx + 1].value in _SHELL_REDIRECT_OPS
            ):
                idx += 1
                continue

            positionals.append(idx)
            # Inline script snippets (e.g. ``python3 -c "open('data.csv')"``).
            if any(ch in val for ch in ("'", '"', "\n")):
                for qpath, _looks_write in _extract_quoted_paths_from_code(
                    val, limit=max(1, limit - len(candidates))
                ):
                    _add(qpath, False)
            idx += 1

        # Synthesize LibreOffice CLI converted output path(s) as explicit write targets.
        if (
            cmd_bin in {"soffice", "libreoffice"}
            and soffice_convert_fmt
            and soffice_outdir
            and not soffice_outdir.startswith("$")
        ):
            out_ext = soffice_convert_fmt.split(":", 1)[0].strip().lstrip(".").lower()
            if out_ext and out_ext.isalnum():
                for tok_i in positionals:
                    if len(candidates) >= limit:
                        break
                    src_expanded = _expand(segment[tok_i].value).strip().strip("\"'")
                    stem = Path(src_expanded).stem if src_expanded else ""
                    if stem:
                        _add(
                            os.path.join(soffice_outdir, f"{stem}.{out_ext}"),
                            True,
                            apply_cwd=True,
                        )

        # Classify positional tokens by command semantics.
        for pos_rank, tok_i in enumerate(positionals):
            if len(candidates) >= limit:
                break
            val = segment[tok_i].value
            is_last = pos_rank == len(positionals) - 1
            is_write = False
            if (
                cmd_bin in _SHELL_COPY_MOVE_BINS
                and len(positionals) >= 2
                and not has_target_dir_flag
            ):
                is_write = is_last
            elif cmd_bin == "tee":
                is_write = True
            elif cmd_bin in _SHELL_FFMPEG_BINS and is_last:
                is_write = True
            _add(val, is_write, apply_cwd=is_write)

    # Also scan heredoc bodies (e.g. ``python3 <<'PY' ... PY``) for quoted paths.
    if "<<" in command and len(candidates) < limit:
        for qpath, _looks_write in _extract_quoted_paths_from_code(
            command, limit=max(1, limit - len(candidates))
        ):
            _add(qpath, False)

    return candidates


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
    # Imported here: the package is heavy, and a session has it loaded already.
    from local_operator.guardrails import git_launcher

    try:
        completed = git_launcher.run(
            args,
            cwd=str(cwd),
            base=env,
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


_GIT_BRACE_RENAME_RE = re.compile(
    r"^(?P<prefix>[^{]*)\{(?P<old>[^{}]*)\s+=>\s+(?P<new>[^{}]*)\}(?P<suffix>.*)$"
)


def _expand_git_stat_paths(path_part: str) -> tuple[str, ...]:
    """Expand ``git diff --stat`` path specs (including ``a => b`` and ``{a => b}`` renames)."""
    cleaned = path_part.strip()
    if not cleaned:
        return ()

    def _norm(p: str) -> str:
        s = p.strip().strip('"').strip("'")
        while "//" in s:
            s = s.replace("//", "/")
        return s.strip("/") if s.startswith("/") and not path_part.startswith("/") else s

    m = _GIT_BRACE_RENAME_RE.match(cleaned)
    if m is not None:
        prefix = m.group("prefix")
        suffix = m.group("suffix")
        old_p = _norm(f"{prefix}{m.group('old')}{suffix}")
        new_p = _norm(f"{prefix}{m.group('new')}{suffix}")
        return tuple(p for p in (old_p, new_p) if p)
    if " => " in cleaned:
        old_raw, new_raw = cleaned.split(" => ", 1)
        old_p = _norm(old_raw)
        new_p = _norm(new_raw)
        return tuple(p for p in (old_p, new_p) if p)
    normed = _norm(cleaned)
    return (normed,) if normed else ()


def _collect_git_diff_stat(
    cwd: Path,
    *,
    git_root: Path,
    git_start_head: str | None = None,
    timeout_s: float = DEFAULT_GIT_DIFF_STAT_TIMEOUT_S,
    secrets: Sequence[str] = (),
    max_chars: int = MAX_GIT_DIFF_STAT_CHARS,
) -> str | None:
    """Collect a bounded, secret-scrubbed ``git diff --stat`` summary (<= ``max_chars``)."""
    bounded_timeout = min(DEFAULT_GIT_DIFF_STAT_TIMEOUT_S, max(0.0, float(timeout_s)))
    if bounded_timeout <= 0.05 or max_chars <= 0:
        return None
    raw: str | None = None
    if git_start_head and git_start_head.strip():
        raw = _run_git(
            cwd,
            ("diff", "--stat", git_start_head.strip()),
            timeout_s=bounded_timeout,
        )
    if raw is None:
        raw = _run_git(cwd, ("diff", "--stat", "HEAD"), timeout_s=bounded_timeout)
    if raw is None:
        raw = _run_git(cwd, ("diff", "--stat"), timeout_s=bounded_timeout)
    if not raw or not raw.strip():
        return None

    safe_lines: list[str] = []
    for raw_line in raw.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        if "|" in stripped:
            path_part = stripped.split("|", 1)[0].strip()
            candidates = _expand_git_stat_paths(path_part)
            if not candidates or any(
                _has_skipped_path_segment(cand)
                or _is_sensitive_candidate(str(git_root / cand), cwd)
                or _is_sensitive_path(cand)
                for cand in candidates
            ):
                continue
        safe_lines.append(scrub_secrets(stripped, secrets))
    if not safe_lines:
        return None
    joined = "\n".join(safe_lines)
    if len(joined) <= max_chars:
        return joined
    return _truncate_command_summary(joined, max_chars)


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


def _has_symlink_component_under_root(disk_path: Path, root: Path) -> bool:
    """Return True if ``disk_path`` or any ancestor inside ``root`` is a symlink."""
    try:
        abs_root = Path(os.path.abspath(str(root.expanduser())))
        abs_disk = Path(os.path.abspath(str(disk_path.expanduser())))
        rel = abs_disk.relative_to(abs_root)
    except ValueError:
        try:
            real_root = Path(os.path.realpath(str(root.expanduser())))
            abs_disk = Path(os.path.abspath(str(disk_path.expanduser())))
            rel = abs_disk.relative_to(real_root)
            abs_root = real_root
        except (OSError, ValueError):
            return False
    cur = abs_root
    for part in rel.parts:
        cur = cur / part
        try:
            if is_link(cur):
                return True
        except OSError:
            return True
    return False


class ExecutionArtifactLedger:
    """Per-turn deterministic tracker of reads, mutations, git state, and commands."""

    def __init__(
        self,
        *,
        cwd: Path | str | None = None,
        secrets: Sequence[str] = (),
        turn_start_ns: int | None = None,
        baseline_stats: Mapping[str, tuple[int, int]] | None = None,
        initial_fingerprints: Mapping[str, StructuralFingerprint] | None = None,
        git_start_head: str | None = None,
        scratchpad_dir: Path | str | None = None,
        initial_backups: Mapping[str, Path] | None = None,
        initial_markup_backups: Mapping[str, Path] | None = None,
    ) -> None:
        self._cwd: Path | None = Path(cwd) if cwd is not None else None
        self._secrets: tuple[str, ...] = tuple(secrets)
        self._turn_start_ns: int = (
            int(turn_start_ns) if turn_start_ns is not None else time.time_ns()
        )
        # Preserve recency via insertion-ordered dicts (pop + reinsert on reuse).
        self._primary_source_reads: dict[str, None] = {}
        self._other_source_reads: dict[str, None] = {}
        self._mutated_files: dict[str, None] = {}
        # Mutated files tracked directly from explicit tool executions (write/edit/
        # bash/eval), excluding passive turn-end filesystem/git delta scans.
        self._explicit_mutated_files: dict[str, None] = {}
        self._mutating_commands: deque[_StoredCommandEntry] = deque(maxlen=MAX_MUTATING_COMMANDS)
        self._referenced_urls: dict[str, None] = {}
        self._guardrail_blocks: list[_StoredGuardrailBlock] = []
        self._git_pushed_refs: dict[str, None] = {}
        self._git_activity: GitActivitySnapshot | None = None
        self._git_start_head: str | None = (
            git_start_head.strip()
            if isinstance(git_start_head, str) and git_start_head.strip()
            else None
        )
        self._has_git_write_activity: bool = False
        self._baseline_stats: dict[str, tuple[int, int]] = (
            dict(baseline_stats) if baseline_stats else {}
        )
        self._pre_mutation_fingerprints: dict[str, StructuralFingerprint] = (
            dict(initial_fingerprints) if initial_fingerprints else {}
        )
        self._scratchpad_dir: Path | None = (
            Path(scratchpad_dir).expanduser()
            if scratchpad_dir is not None and str(scratchpad_dir).strip()
            else None
        )
        self._backup_dir: Path | None = (
            self._scratchpad_dir / PRE_MUTATION_BACKUP_DIRNAME
            if self._scratchpad_dir is not None
            else None
        )
        self._markup_backup_dir: Path | None = (
            self._scratchpad_dir / PRE_MUTATION_MARKUP_BACKUP_DIRNAME
            if self._scratchpad_dir is not None
            else None
        )
        self._pre_mutation_backups: dict[str, Path] = {}
        if initial_backups:
            for raw_key, backup_path in initial_backups.items():
                if len(self._pre_mutation_backups) >= PRE_MUTATION_BACKUP_MAX_COUNT:
                    break
                canon = _canonical_backup_key(raw_key)
                self._pre_mutation_backups[canon] = Path(backup_path)
        self._pre_mutation_markup_backups: dict[str, Path] = {}
        if initial_markup_backups:
            for raw_key, backup_path in initial_markup_backups.items():
                if len(self._pre_mutation_markup_backups) >= PRE_MUTATION_MARKUP_BACKUP_MAX_COUNT:
                    break
                canon = _canonical_backup_key(raw_key)
                self._pre_mutation_markup_backups[canon] = Path(backup_path)
        self._file_mutation_count: int = 0
        # Non-desktop MCP calls without a read-only declaration. Kept separate
        # from file/indirect mutation counts because remote side effects do not
        # imply local workspace writes (or trigger workspace delta scans).
        self._mcp_mutation_count: int = 0
        # Shell/eval/service mutations that may write workspace files outside
        # explicit tool path arguments (unlike pure write/edit tools).
        self._indirect_mutation_count: int = 0
        self._gui_tool_calls: int = 0
        self._programmatic_tool_calls: int = 0
        self._gui_mutation_count: int = 0
        self._has_gui_app_launch: bool = False
        self._has_localhost_url: bool = False
        self._post_mutation_read_checks: int = 0
        self._last_mutation_seq: int = 0
        self._post_last_mutation_read_checks: int = 0
        self._last_post_mutation_read_seq: int = 0
        self._last_post_mutation_read_ns: int = 0
        # Monotonic tool-execution sequence, last indirect-mutation sequence,
        # last image-inspection timestamp, and per-path explicit mutation/direct-
        # write sequences for Step 2.30/2.35.
        self._step_seq: int = 0
        self._last_indirect_mutation_seq: int = 0
        self._last_image_inspection_seq: int = 0
        self._last_image_inspection_ns: int = 0
        self._mutated_file_seqs: dict[str, int] = {}
        self._explicit_write_file_seqs: dict[str, int] = {}
        self._mutated_file_mtimes: dict[str, int] = {}
        self._mutated_file_sizes: dict[str, int] = {}

    @staticmethod
    def is_ephemeral_or_lock_filename(name: str) -> bool:
        """Return True for dot-prefixed, Office lock, autosave, or temp/swap filenames."""
        return _is_ephemeral_or_lock_filename(name)

    @staticmethod
    def is_xdg_template_path(rel_path: str) -> bool:
        """Return True when ``rel_path`` sits under the XDG ``Templates/`` stub directory."""
        return _is_xdg_template_path(rel_path)

    def set_workspace_baseline(
        self,
        baseline_stats: Mapping[str, tuple[int, int]],
        initial_fingerprints: Mapping[str, StructuralFingerprint] | None = None,
        *,
        git_start_head: str | None = None,
        initial_backups: Mapping[str, Path] | None = None,
        initial_markup_backups: Mapping[str, Path] | None = None,
    ) -> None:
        """Attach a turn-start workspace baseline without overwriting prior fingerprints."""
        self._baseline_stats = dict(baseline_stats)
        if initial_fingerprints:
            for rel_path, fp in initial_fingerprints.items():
                if (
                    rel_path not in self._pre_mutation_fingerprints
                    and len(self._pre_mutation_fingerprints) < MAX_PRE_MUTATION_FINGERPRINTS
                ):
                    self._pre_mutation_fingerprints[rel_path] = fp
        if initial_backups:
            for raw_key, backup_path in initial_backups.items():
                canon = _canonical_backup_key(raw_key)
                if (
                    canon not in self._pre_mutation_backups
                    and len(self._pre_mutation_backups) < PRE_MUTATION_BACKUP_MAX_COUNT
                ):
                    self._pre_mutation_backups[canon] = Path(backup_path)
        if initial_markup_backups:
            for raw_key, backup_path in initial_markup_backups.items():
                canon = _canonical_backup_key(raw_key)
                if (
                    canon not in self._pre_mutation_markup_backups
                    and len(self._pre_mutation_markup_backups)
                    < PRE_MUTATION_MARKUP_BACKUP_MAX_COUNT
                ):
                    self._pre_mutation_markup_backups[canon] = Path(backup_path)
        if isinstance(git_start_head, str) and git_start_head.strip():
            self._git_start_head = git_start_head.strip()

    def clear_backups(self) -> None:
        """Remove any per-turn pre-mutation backups without dropping telemetry."""
        cleanup_pre_mutation_backups(self._backup_dir)
        cleanup_pre_mutation_backups(self._markup_backup_dir)
        self._pre_mutation_backups.clear()
        self._pre_mutation_markup_backups.clear()

    def clear(self) -> None:
        """Reset tracked turn artifacts and remove any per-turn pre-mutation backups."""
        self.clear_backups()
        self._pre_mutation_fingerprints.clear()
        self._baseline_stats.clear()
        self._primary_source_reads.clear()
        self._other_source_reads.clear()
        self._mutated_files.clear()
        self._explicit_mutated_files.clear()
        self._mutating_commands.clear()
        self._referenced_urls.clear()
        self._guardrail_blocks.clear()
        self._git_pushed_refs.clear()
        self._git_activity = None
        self._has_git_write_activity = False
        self._file_mutation_count = 0
        self._mcp_mutation_count = 0
        self._indirect_mutation_count = 0
        self._gui_tool_calls = 0
        self._programmatic_tool_calls = 0
        self._gui_mutation_count = 0
        self._has_gui_app_launch = False
        self._has_localhost_url = False
        self._post_mutation_read_checks = 0
        self._last_mutation_seq = 0
        self._post_last_mutation_read_checks = 0
        self._last_post_mutation_read_seq = 0
        self._last_post_mutation_read_ns = 0
        self._step_seq = 0
        self._last_indirect_mutation_seq = 0
        self._last_image_inspection_seq = 0
        self._last_image_inspection_ns = 0
        self._mutated_file_seqs.clear()
        self._explicit_write_file_seqs.clear()
        self._mutated_file_mtimes.clear()
        self._mutated_file_sizes.clear()

    def capture_pre_mutation_fingerprint(
        self, raw_path: str | Path
    ) -> StructuralFingerprint | None:
        """Lazily capture a pre-mutation :class:`StructuralFingerprint` for ``raw_path``.

        No-ops if the file is unsupported, already fingerprinted, already marked
        mutated in this turn, missing, or once the per-turn cap is reached.
        """
        raw_str = str(raw_path).strip()
        if not raw_str:
            return None
        normalized = _normalize_path_str(raw_str, self._cwd)
        if not normalized:
            return None
        cleaned = scrub_secrets(normalized, self._secrets).strip()
        if not cleaned:
            return None
        existing = self._pre_mutation_fingerprints.get(cleaned)
        if existing is not None:
            return existing
        if cleaned in self._mutated_files:
            return None
        suffix = Path(cleaned).suffix.lower()
        is_fp_ext = suffix in STRUCTURAL_FINGERPRINT_EXTENSIONS
        is_office_backup_ext = suffix in PRE_MUTATION_BACKUP_EXTENSIONS
        is_markup_backup_ext = suffix in PRE_MUTATION_MARKUP_BACKUP_EXTENSIONS
        if not is_fp_ext and not is_office_backup_ext and not is_markup_backup_ext:
            return None
        try:
            expanded = Path(raw_str).expanduser()
            disk_path = (
                expanded
                if expanded.is_absolute()
                else ((self._cwd / expanded) if self._cwd is not None else expanded)
            )
            if is_link(disk_path) or not disk_path.is_file():
                return None
            if self._cwd is not None and _has_symlink_component_under_root(disk_path, self._cwd):
                return None
            # Never fingerprint or re-back-up files already residing inside a
            # pre-mutation backup directory (e.g. when a session inspects its
            # own backup copy during Step 2.25 remediation).
            real_disk_path = Path(os.path.realpath(str(disk_path)))
            if (
                PRE_MUTATION_BACKUP_DIRNAME in real_disk_path.parts
                or PRE_MUTATION_MARKUP_BACKUP_DIRNAME in real_disk_path.parts
            ):
                return None
            for bdir in (self._backup_dir, self._markup_backup_dir):
                if bdir is not None:
                    real_backup_root = Path(os.path.realpath(str(bdir)))
                    try:
                        real_disk_path.relative_to(real_backup_root)
                        return None
                    except ValueError:
                        pass
        except OSError:
            return None
        if not is_fp_ext:
            if is_office_backup_ext:
                _maybe_copy_pre_mutation_backup(
                    disk_path,
                    self._backup_dir,
                    self._pre_mutation_backups,
                )
            return None
        if len(self._pre_mutation_fingerprints) >= MAX_PRE_MUTATION_FINGERPRINTS:
            return None
        fp = capture_structural_fingerprint(disk_path)
        if fp is not None:
            self._pre_mutation_fingerprints[cleaned] = fp
            if is_office_backup_ext:
                _maybe_copy_pre_mutation_backup(
                    disk_path,
                    self._backup_dir,
                    self._pre_mutation_backups,
                )
            elif is_markup_backup_ext:
                _maybe_copy_pre_mutation_backup(
                    disk_path,
                    self._markup_backup_dir,
                    self._pre_mutation_markup_backups,
                    max_backups=PRE_MUTATION_MARKUP_BACKUP_MAX_COUNT,
                    max_bytes=PRE_MUTATION_MARKUP_BACKUP_MAX_BYTES,
                    allowed_extensions=PRE_MUTATION_MARKUP_BACKUP_EXTENSIONS,
                )
        return fp

    def is_tracked_mutated_path(self, raw_path: str | Path) -> bool:
        """Return True if ``raw_path`` was already mutated by the agent in this turn."""
        raw_str = str(raw_path).strip()
        if not raw_str:
            return False
        normalized = _normalize_path_str(raw_str, self._cwd)
        if not normalized:
            return False
        cleaned = scrub_secrets(normalized, self._secrets).strip()
        return bool(cleaned and cleaned in self._mutated_files)

    def has_pre_mutation_backup(self, raw_path: str | Path) -> bool:
        """Return True if ``raw_path`` already has an Office or markup baseline backup."""
        raw_str = str(raw_path).strip()
        if not raw_str:
            return False
        try:
            expanded = Path(raw_str).expanduser()
            disk_path = (
                expanded
                if expanded.is_absolute()
                else ((self._cwd / expanded) if self._cwd is not None else expanded)
            )
            canon = _canonical_backup_key(disk_path)
        except OSError:
            return False
        return canon in self._pre_mutation_backups or canon in self._pre_mutation_markup_backups

    def capture_extracted_baseline_backup(self, raw_path: str | Path) -> Path | None:
        """Capture a pristine backup for a mid-turn archive-extracted baseline file.

        Reuses existing Office/markup backup directories and per-turn caps (<=4
        each), is strictly idempotent (never overwrites an existing backup), and
        does not bail out if archive extraction itself added ``raw_path`` to
        ``_mutated_files``.
        """
        raw_str = str(raw_path).strip()
        if not raw_str:
            return None
        if _is_temp_or_scratchpad_path(raw_str, cwd=self._cwd, scratchpad_dir=self._scratchpad_dir):
            return None
        normalized = _normalize_path_str(raw_str, self._cwd)
        if not normalized or _is_sensitive_candidate(normalized, self._cwd):
            return None
        cleaned = scrub_secrets(normalized, self._secrets).strip()
        if not cleaned:
            return None
        suffix = Path(cleaned).suffix.lower()
        is_office = suffix in PRE_MUTATION_BACKUP_EXTENSIONS
        is_markup = suffix in PRE_MUTATION_MARKUP_BACKUP_EXTENSIONS
        if not is_office and not is_markup:
            return None
        try:
            expanded = Path(raw_str).expanduser()
            disk_path = (
                expanded
                if expanded.is_absolute()
                else ((self._cwd / expanded) if self._cwd is not None else expanded)
            )
            if is_link(disk_path) or not disk_path.is_file():
                return None
            if self._cwd is not None and _has_symlink_component_under_root(disk_path, self._cwd):
                return None
            real_disk_path = Path(os.path.realpath(str(disk_path)))
            if (
                PRE_MUTATION_BACKUP_DIRNAME in real_disk_path.parts
                or PRE_MUTATION_MARKUP_BACKUP_DIRNAME in real_disk_path.parts
            ):
                return None
            for bdir in (self._backup_dir, self._markup_backup_dir):
                if bdir is not None:
                    real_backup_root = Path(os.path.realpath(str(bdir)))
                    try:
                        real_disk_path.relative_to(real_backup_root)
                        return None
                    except ValueError:
                        pass
        except OSError:
            return None

        backup_path: Path | None = None
        if is_office:
            backup_path = _maybe_copy_pre_mutation_backup(
                disk_path,
                self._backup_dir,
                self._pre_mutation_backups,
            )
        elif is_markup:
            backup_path = _maybe_copy_pre_mutation_backup(
                disk_path,
                self._markup_backup_dir,
                self._pre_mutation_markup_backups,
                max_backups=PRE_MUTATION_MARKUP_BACKUP_MAX_COUNT,
                max_bytes=PRE_MUTATION_MARKUP_BACKUP_MAX_BYTES,
                allowed_extensions=PRE_MUTATION_MARKUP_BACKUP_EXTENSIONS,
            )

        if (
            suffix in STRUCTURAL_FINGERPRINT_EXTENSIONS
            and cleaned not in self._pre_mutation_fingerprints
            and len(self._pre_mutation_fingerprints) < MAX_PRE_MUTATION_FINGERPRINTS
        ):
            fp = capture_structural_fingerprint(disk_path)
            if fp is not None:
                self._pre_mutation_fingerprints[cleaned] = fp
        return backup_path

    def _scan_recent_extracted_baselines(self, dest_hints: Sequence[str] = ()) -> int:
        """Bounded (<=50ms / <=500 dentries) backup scan after shell archive extraction."""
        if self._cwd is None:
            return 0
        office_full = len(self._pre_mutation_backups) >= PRE_MUTATION_BACKUP_MAX_COUNT
        markup_full = len(self._pre_mutation_markup_backups) >= PRE_MUTATION_MARKUP_BACKUP_MAX_COUNT
        if office_full and markup_full:
            return 0

        eligible_exts = PRE_MUTATION_BACKUP_EXTENSIONS | PRE_MUTATION_MARKUP_BACKUP_EXTENSIONS
        roots: list[Path] = []
        seen_roots: set[str] = set()
        for hint in dest_hints[:4]:
            if not hint or _is_temp_or_scratchpad_path(
                hint, cwd=self._cwd, scratchpad_dir=self._scratchpad_dir
            ):
                continue
            try:
                cand = Path(hint).expanduser()
                if not cand.is_absolute():
                    cand = self._cwd / cand
                if not is_link(cand) and cand.is_dir():
                    real_cand = Path(os.path.realpath(str(cand)))
                    key = str(real_cand)
                    if key not in seen_roots:
                        seen_roots.add(key)
                        roots.append(real_cand)
            except OSError:
                continue
        if not roots:
            walk_roots, _home_scoped = resolve_workspace_walk_roots(self._cwd)
            roots = list(walk_roots)
        if not roots:
            return 0

        deadline = time.monotonic() + 0.05
        state = _WorkspaceBfsState()
        captured = 0
        for entry in _walk_workspace_files_bfs(
            roots,
            cwd=self._cwd,
            deadline=deadline,
            dentry_limit=500,
            state=state,
            max_depth=5,
        ):
            if (
                len(self._pre_mutation_backups) >= PRE_MUTATION_BACKUP_MAX_COUNT
                and len(self._pre_mutation_markup_backups) >= PRE_MUTATION_MARKUP_BACKUP_MAX_COUNT
            ):
                break
            suffix = Path(entry.name).suffix.lower()
            if suffix not in eligible_exts:
                continue
            entry_path = Path(entry.path)
            if _is_temp_or_scratchpad_path(
                str(entry_path), cwd=self._cwd, scratchpad_dir=self._scratchpad_dir
            ):
                continue
            rel_path = _normalize_path_str(str(entry_path), self._cwd)
            if not rel_path or rel_path in self._mutated_files:
                continue
            canon = _canonical_backup_key(entry_path)
            if canon in self._pre_mutation_backups or canon in self._pre_mutation_markup_backups:
                continue
            # Archive tools (unzip/tar) preserve historical archived mtimes, so
            # prefer absence from turn-start baseline stats; fall back to inode
            # ctime when no baseline snapshot exists.
            if self._baseline_stats:
                if (
                    rel_path in self._baseline_stats
                    or str(entry_path) in self._baseline_stats
                    or canon in self._baseline_stats
                ):
                    continue
            elif self._turn_start_ns > 0:
                try:
                    st = entry.stat(follow_symlinks=False)
                except OSError:
                    continue
                if st.st_ctime_ns < self._turn_start_ns - 2_000_000_000:
                    continue
            if self.capture_extracted_baseline_backup(entry_path) is not None:
                captured += 1
        return captured

    def capture_pre_step_dir_mtimes(self) -> dict[str, int]:
        """Snapshot directory ``st_mtime_ns`` for ``cwd`` and up to 5 tracked deliverable dirs."""
        mtimes: dict[str, int] = {}
        dirs: list[Path] = []
        if self._cwd is not None:
            dirs.append(self._cwd)
        for rel_path in self._mutated_files:
            if len(dirs) >= 6:
                break
            if _is_temp_or_scratchpad_path(
                rel_path, cwd=self._cwd, scratchpad_dir=self._scratchpad_dir
            ):
                continue
            try:
                p = Path(rel_path).expanduser()
                if not p.is_absolute() and self._cwd is not None:
                    p = self._cwd / p
                dirs.append(p.parent)
            except OSError:
                continue
        for d in dirs:
            if len(mtimes) >= 6:
                break
            try:
                real_d = os.path.realpath(str(d))
                if real_d in mtimes:
                    continue
                st = os.stat(real_d)
                if stat.S_ISDIR(st.st_mode):
                    mtimes[real_d] = st.st_mtime_ns
            except OSError:
                continue
        return mtimes

    def _any_pre_step_deliverable_changed(
        self,
        pre_step_stats: Mapping[str, tuple[int, int] | None] | None,
        pre_step_dir_mtimes: Mapping[str, int] | None = None,
    ) -> bool:
        """Return True if any non-temp pre-step file stat or tracked directory mtime changed."""
        if pre_step_stats:
            for raw_key, pre_sig in pre_step_stats.items():
                if not raw_key or _is_temp_or_scratchpad_path(
                    raw_key, cwd=self._cwd, scratchpad_dir=self._scratchpad_dir
                ):
                    continue
                try:
                    expanded = Path(raw_key).expanduser()
                    disk_path = (
                        expanded
                        if expanded.is_absolute()
                        else ((self._cwd / expanded) if self._cwd is not None else expanded)
                    )
                    st = disk_path.stat()
                except OSError:
                    if pre_sig is not None:
                        return True
                    continue
                if not stat.S_ISREG(st.st_mode):
                    continue
                if pre_sig is None or (st.st_mtime_ns, st.st_size) != pre_sig:
                    return True
        if pre_step_dir_mtimes:
            for dir_str, prev_mtime in pre_step_dir_mtimes.items():
                try:
                    st = os.stat(dir_str)
                except OSError:
                    return True
                if st.st_mtime_ns != prev_mtime:
                    return True
        return False

    @property
    def file_mutation_count(self) -> int:
        """Non-GUI state-changing executions (file edits, mutating bash/eval, services)."""
        return self._file_mutation_count

    @property
    def mutation_count(self) -> int:
        return self._file_mutation_count + self._gui_mutation_count

    @property
    def mcp_mutation_count(self) -> int:
        """Successful non-desktop MCP calls not declared read-only by metadata."""
        return self._mcp_mutation_count

    @property
    def gui_tool_calls(self) -> int:
        """Total desktop/GUI/browser tool executions observed in this turn."""
        return self._gui_tool_calls

    @property
    def programmatic_tool_calls(self) -> int:
        """Total programmatic shell/eval tool executions observed in this turn."""
        return self._programmatic_tool_calls

    @property
    def gui_mutation_count(self) -> int:
        """State-changing desktop/GUI/browser tool executions observed in this turn."""
        return self._gui_mutation_count

    @property
    def has_gui_app_launch(self) -> bool:
        """True when a shell or service command launched an interactive GUI app."""
        return self._has_gui_app_launch

    @property
    def has_indirect_mutations(self) -> bool:
        """True when shell, eval, service, or GUI mutations may have written files indirectly."""
        return (
            self._indirect_mutation_count > 0
            or bool(self._mutating_commands)
            or self._gui_mutation_count > 0
            or self._has_gui_app_launch
        )

    @property
    def has_localhost_url(self) -> bool:
        """True when any recorded HTTP(S) URL targeted localhost / 127.0.0.1 / ::1."""
        return self._has_localhost_url

    @property
    def post_mutation_read_checks(self) -> int:
        """Successful read/inspection checks executed after at least one mutation."""
        return self._post_mutation_read_checks

    @property
    def post_last_mutation_read_checks(self) -> int:
        """Successful read/inspection checks executed strictly after the most recent mutation."""
        return self._post_last_mutation_read_checks

    @property
    def last_post_mutation_read_seq(self) -> int:
        """Step sequence of the most recent non-error read/inspection after a mutation."""
        return self._last_post_mutation_read_seq

    @property
    def last_post_mutation_read_ns(self) -> int:
        """Wall-clock timestamp (ns) of the most recent non-error post-mutation read check."""
        return self._last_post_mutation_read_ns

    @property
    def step_seq(self) -> int:
        """Monotonic count of recorded tool executions in this turn."""
        return self._step_seq

    @property
    def last_mutation_seq(self) -> int:
        """Step sequence of the most recent genuine workspace/GUI mutation."""
        return self._last_mutation_seq

    @property
    def last_indirect_mutation_seq(self) -> int:
        """Step sequence of the most recent indirect (bash/eval/service/GUI) mutation."""
        return self._last_indirect_mutation_seq

    @property
    def last_image_inspection_seq(self) -> int:
        """Step sequence of the most recent non-error tool execution with image content."""
        return self._last_image_inspection_seq

    @property
    def last_image_inspection_ns(self) -> int:
        """Wall-clock timestamp (ns) of the most recent non-error image-returning tool call."""
        return self._last_image_inspection_ns

    @property
    def mutated_file_seqs(self) -> dict[str, int]:
        """Read-only copy of per-path step sequences for explicitly mutated files."""
        return dict(self._mutated_file_seqs)

    @property
    def explicit_write_file_seqs(self) -> dict[str, int]:
        """Read-only copy of per-path step sequences for direct write tools/sinks.

        Updated only on non-error explicit file-mutation tools (``write``,
        ``edit``, ``generate_image``, etc.) and direct ``bash``/``eval`` write
        targets, never on conservative read-only script invocations referencing
        an already-tracked file. Used by Step 2.30 to defeat 1s-coarse-mtime /
        same-tick races without false-positiving on ``python verify.py`` runs.
        """
        return dict(self._explicit_write_file_seqs)

    @property
    def referenced_urls(self) -> tuple[str, ...]:
        """Up to 8 unique scrubbed HTTP(S) URLs referenced during this turn."""
        return tuple(self._referenced_urls.keys())[:MAX_REFERENCED_URLS]

    @property
    def guardrail_blocks(self) -> list[str]:
        """Up to 4 secret-scrubbed guardrail block summaries encountered in this turn."""
        rendered: list[str] = []
        for entry in self._guardrail_blocks[:MAX_GUARDRAIL_BLOCKS]:
            rendered.append(self._format_guardrail_block(entry, self._secrets))
        return rendered

    @staticmethod
    def _scrub_embedded_urls(text: str, secrets: Sequence[str]) -> str:
        """Scrub embedded HTTP(S) URLs (including short query params) inside free text."""
        if not text or "http" not in text.lower():
            return text
        return _HTTP_URL_RE.sub(lambda m: scrub_url(m.group(0), secrets), text)

    def _format_guardrail_block(self, entry: _StoredGuardrailBlock, secrets: Sequence[str]) -> str:
        clean_rule = scrub_secrets(_collapse_ws(entry.rule), secrets).strip() or "guardrail"
        scrubbed_target = scrub_secrets(
            self._scrub_embedded_urls(_collapse_ws(entry.raw_target), secrets),
            secrets,
        ).strip()
        clean_target = _truncate_command_summary(scrubbed_target, 140)
        return f"[{clean_rule}] {clean_target}" if clean_target else f"[{clean_rule}]"

    def record_guardrail_block(self, rule: str, target_summary: str = "") -> None:
        """Record a triggered built-in guardrail block (capped at 4, secret-scrubbed)."""
        clean_rule = scrub_secrets(_collapse_ws(str(rule or "")), self._secrets).strip()
        if not clean_rule:
            return
        collapsed_target = _collapse_ws(str(target_summary or ""))
        raw_target = scrub_secrets(
            self._scrub_embedded_urls(collapsed_target, self._secrets),
            self._secrets,
        )[:_MAX_STORED_COMMAND_CHARS].strip()
        entry = _StoredGuardrailBlock(rule=clean_rule, raw_target=raw_target)
        if entry in self._guardrail_blocks:
            return
        if len(self._guardrail_blocks) >= MAX_GUARDRAIL_BLOCKS:
            return
        self._guardrail_blocks.append(entry)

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
    def explicit_mutated_files(self) -> tuple[str, ...]:
        """Mutated files recorded directly from tool executions (excluding passive delta scans)."""
        return tuple(self._explicit_mutated_files.keys())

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

    @property
    def has_git_write_activity(self) -> bool:
        """True when git add/commit/push or tracked git changes occurred in this turn."""
        if self._has_git_write_activity or self._git_pushed_refs:
            return True
        if self._git_activity is not None and bool(
            self._git_activity.commits
            or self._git_activity.dirty_files
            or self._git_activity.pushed_refs
        ):
            return True
        return False

    @property
    def git_start_head(self) -> str | None:
        """Turn-start git HEAD SHA when captured inside a git repository."""
        return self._git_start_head

    @property
    def baseline_stats(self) -> dict[str, tuple[int, int]]:
        """Read-only copy of turn-start ``rel_path -> (st_mtime_ns, st_size)`` baseline."""
        return dict(self._baseline_stats)

    @property
    def pre_mutation_fingerprints(self) -> dict[str, StructuralFingerprint]:
        """Read-only copy of captured pre-mutation structural fingerprints."""
        return dict(self._pre_mutation_fingerprints)

    @property
    def pre_mutation_backups(self) -> dict[str, Path]:
        """Read-only copy of canonical resolved path -> pristine pre-mutation OOXML backup."""
        return dict(self._pre_mutation_backups)

    @property
    def pre_mutation_markup_backups(self) -> dict[str, Path]:
        """Read-only copy of canonical resolved path -> pristine pre-mutation markup backup."""
        return dict(self._pre_mutation_markup_backups)

    def _add_source_read(
        self,
        raw_path: Any,
        *,
        require_file_like: bool = False,
        force_primary: bool = False,
        preserve_existing_order: bool = False,
    ) -> None:
        if not isinstance(raw_path, str) or not raw_path.strip():
            return
        if _has_skipped_path_segment(raw_path) or _is_sensitive_candidate(raw_path, self._cwd):
            return
        normalized = _normalize_path_str(raw_path, self._cwd)
        if (
            not normalized
            or _has_skipped_path_segment(normalized)
            or _is_sensitive_candidate(normalized, self._cwd)
        ):
            return
        if require_file_like and not Path(normalized).suffix:
            return
        cleaned = scrub_secrets(normalized, self._secrets).strip()
        if not cleaned:
            return
        if force_primary or _is_primary_source_path(cleaned):
            if preserve_existing_order and cleaned in self._primary_source_reads:
                return
            self._primary_source_reads.pop(cleaned, None)
            self._primary_source_reads[cleaned] = None
            self._other_source_reads.pop(cleaned, None)
        elif cleaned not in self._primary_source_reads:
            if preserve_existing_order and cleaned in self._other_source_reads:
                return
            self._other_source_reads.pop(cleaned, None)
            self._other_source_reads[cleaned] = None
        if (
            cleaned not in self._pre_mutation_fingerprints
            and cleaned not in self._mutated_files
            and Path(cleaned).suffix.lower()
            in (STRUCTURAL_FINGERPRINT_EXTENSIONS | PRE_MUTATION_BACKUP_EXTENSIONS)
        ):
            self.capture_pre_mutation_fingerprint(raw_path)

    def _add_mutated_file(
        self,
        raw_path: Any,
        *,
        secrets: Sequence[str] = (),
        explicit: bool = False,
        step_seq: int | None = None,
        direct_write_seq: int | None = None,
        mtime_ns: int | None = None,
    ) -> None:
        if not isinstance(raw_path, str) or not raw_path.strip():
            return
        if _has_skipped_path_segment(raw_path) or _is_sensitive_candidate(raw_path, self._cwd):
            return
        normalized = _normalize_path_str(raw_path, self._cwd)
        if (
            not normalized
            or _has_skipped_path_segment(normalized)
            or _is_sensitive_candidate(normalized, self._cwd)
        ):
            return
        all_secrets = (*self._secrets, *secrets) if secrets else self._secrets
        cleaned = scrub_secrets(normalized, all_secrets).strip()
        if not cleaned:
            return
        self._mutated_files.pop(cleaned, None)
        self._mutated_files[cleaned] = None
        if explicit:
            self._explicit_mutated_files.pop(cleaned, None)
            self._explicit_mutated_files[cleaned] = None
            file_size: int | None = None
            if mtime_ns is None and step_seq is not None and step_seq > 0:
                try:
                    expanded = Path(raw_path).expanduser()
                    disk_path = (
                        expanded
                        if expanded.is_absolute()
                        else ((self._cwd / expanded) if self._cwd is not None else expanded)
                    )
                    st = disk_path.stat()
                    if stat.S_ISREG(st.st_mode):
                        mtime_ns = st.st_mtime_ns
                        file_size = st.st_size
                except OSError:
                    pass
            elif step_seq is not None and step_seq > 0:
                try:
                    expanded = Path(raw_path).expanduser()
                    disk_path = (
                        expanded
                        if expanded.is_absolute()
                        else ((self._cwd / expanded) if self._cwd is not None else expanded)
                    )
                    st = disk_path.stat()
                    if stat.S_ISREG(st.st_mode):
                        file_size = st.st_size
                except OSError:
                    pass
            if step_seq is not None and step_seq > 0:
                self._mutated_file_seqs[cleaned] = step_seq
            if direct_write_seq is not None and direct_write_seq > 0:
                self._explicit_write_file_seqs[cleaned] = direct_write_seq
            if mtime_ns is not None:
                prev_mtime = self._mutated_file_mtimes.get(cleaned, -1)
                if mtime_ns > prev_mtime:
                    self._mutated_file_mtimes[cleaned] = mtime_ns
            if file_size is not None:
                self._mutated_file_sizes[cleaned] = file_size

    def _add_url(self, raw_url: Any) -> None:
        if not isinstance(raw_url, str) or not raw_url.strip():
            return
        scrubbed = scrub_url(raw_url, self._secrets).strip()
        if not scrubbed or not scrubbed.lower().startswith(("http://", "https://")):
            return
        if _is_localhost_url(scrubbed):
            self._has_localhost_url = True
        if scrubbed in self._referenced_urls:
            self._referenced_urls.pop(scrubbed, None)
            self._referenced_urls[scrubbed] = None
            return
        if len(self._referenced_urls) >= MAX_REFERENCED_URLS:
            oldest = next(iter(self._referenced_urls))
            self._referenced_urls.pop(oldest, None)
        self._referenced_urls[scrubbed] = None

    def _record_extracted_path(
        self,
        raw_path: str,
        *,
        is_write_target: bool,
        is_error: bool,
        from_eval: bool = False,
        is_mutating_call: bool = True,
        pre_step_stats: Mapping[str, tuple[int, int] | None] | None = None,
    ) -> None:
        """Filter and classify one bash/eval path candidate as mutated or read.

        Attribution requires causal write provenance from THIS command: either a
        syntactic write target of a successful mutating call, or a measured
        before/after ``(mtime_ns, size)`` change during THIS specific tool call.
        ``mtime >= turn_start_ns`` alone is NEVER sufficient — on a shared
        directory another session's fresh files satisfy that predicate.
        """
        cleaned = _clean_path_candidate(raw_path)
        if cleaned is None:
            return
        if _is_sensitive_candidate(cleaned, self._cwd):
            return
        normalized = _normalize_path_str(cleaned, self._cwd)
        if (
            not normalized
            or _has_skipped_path_segment(normalized)
            or _is_sensitive_candidate(normalized, self._cwd)
        ):
            return

        exists_regular = False
        mtime_ns: int | None = None
        file_size: int | None = None
        disk_path_str: str | None = None
        try:
            expanded = Path(cleaned).expanduser()
            disk_path = (
                expanded
                if expanded.is_absolute()
                else ((self._cwd / expanded) if self._cwd is not None else expanded)
            )
            disk_path_str = str(disk_path)
            st = disk_path.stat()
            if stat.S_ISREG(st.st_mode):
                exists_regular = True
                mtime_ns = st.st_mtime_ns
                file_size = st.st_size
        except OSError:
            pass

        scrubbed_norm = scrub_secrets(normalized, self._secrets).strip()
        unchanged_from_baseline = False
        if (
            exists_regular
            and mtime_ns is not None
            and file_size is not None
            and self._baseline_stats
        ):
            stat_sig = (mtime_ns, file_size)
            baseline_entry = self._baseline_stats.get(scrubbed_norm)
            if baseline_entry is None:
                baseline_entry = self._baseline_stats.get(normalized)
            if baseline_entry is None and disk_path_str is not None:
                baseline_entry = self._baseline_stats.get(disk_path_str)
            if baseline_entry == stat_sig:
                unchanged_from_baseline = True

        # Distinguish "measured absent before this call" (key present, value None)
        # from "not measured" (key absent) so an absent-at-start file created by
        # this command is proven to be new without relying on turn-start mtime.
        has_pre_entry = False
        pre_entry: tuple[int, int] | None = None
        if pre_step_stats is not None:
            for key in (scrubbed_norm, normalized, disk_path_str):
                if key and key in pre_step_stats:
                    has_pre_entry = True
                    pre_entry = pre_step_stats[key]
                    break
        changed_during_step = (
            has_pre_entry
            and exists_regular
            and mtime_ns is not None
            and file_size is not None
            and (pre_entry is None or (mtime_ns, file_size) != pre_entry)
        )

        unchanged_during_step = (
            has_pre_entry
            and pre_entry is not None
            and exists_regular
            and mtime_ns is not None
            and file_size is not None
            and (mtime_ns, file_size) == pre_entry
        )
        direct_write = (
            is_write_target
            and is_mutating_call
            and not is_error
            and (not from_eval or exists_regular)
            and not unchanged_from_baseline
            and not unchanged_during_step
        )
        # Only syntactic write targets earn explicit attribution: non-target
        # operands of a mutating command (e.g. ``python3 -c ... model_input.png``)
        # can change on disk from a concurrent writer and must never be promoted
        # to explicit writes by mtime/size correlation alone. Indirect non-target
        # writes in an exclusive workspace use passive discovery instead.
        in_place_change = (
            not direct_write
            and is_write_target
            and is_mutating_call
            and not is_error
            and changed_during_step
        )
        if direct_write or in_place_change:
            self._add_mutated_file(
                cleaned,
                explicit=True,
                step_seq=self._step_seq,
                direct_write_seq=self._step_seq if direct_write else None,
                mtime_ns=mtime_ns,
            )
            return

        # An already-owned deliverable whose ``(mtime_ns, size)`` provably
        # changed DURING this mutating call (pre/post ``pre_step_stats`` measured
        # around ``tool.execute``) is re-inspected by Step 2.30 via exact disk
        # mtime: bump its mutation sequence WITHOUT promoting it to explicit or
        # setting ``direct_write_seq``.
        if (
            changed_during_step
            and is_mutating_call
            and not is_error
            and mtime_ns is not None
            and scrubbed_norm in self._mutated_files
        ):
            self._mutated_file_seqs[scrubbed_norm] = self._step_seq
            prev_mtime = self._mutated_file_mtimes.get(scrubbed_norm, -1)
            if mtime_ns > prev_mtime:
                self._mutated_file_mtimes[scrubbed_norm] = mtime_ns
            return

        # Read-only touches of already-tracked deliverables keep
        # ``_mutated_file_mtimes`` fresh WITHOUT bumping ``mutated_file_seqs``
        # (preserves the external GUI Ctrl+S non-retrigger contract).
        if (
            not is_error
            and exists_regular
            and mtime_ns is not None
            and scrubbed_norm in self._mutated_files
        ):
            prev_mtime = self._mutated_file_mtimes.get(scrubbed_norm, -1)
            if mtime_ns > prev_mtime:
                self._mutated_file_mtimes[scrubbed_norm] = mtime_ns
            return

        if is_error:
            return
        if from_eval and is_write_target:
            # Non-mutated / non-existent write target in dry or mock eval code:
            # do not invent a source read or a deliverable.
            return
        if scrubbed_norm in self._mutated_files:
            return
        if changed_during_step and is_mutating_call and not is_error:
            # Non-target operand proven modified DURING this mutating call: never
            # record a post-hoc source read, because ``_add_source_read`` would
            # capture current (already-written) bytes as the "pre-mutation"
            # structural fingerprint and mask later Step 2.25 structural/formula
            # diffs once passive discovery claims the file.
            return
        if _is_primary_source_path(cleaned) or exists_regular:
            self._add_source_read(
                cleaned,
                force_primary=True,
                preserve_existing_order=True,
            )

    def _note_mutation_seq(self) -> None:
        """Record a real mutation step and reset post-last-mutation read checks."""
        self._last_mutation_seq = self._step_seq
        self._post_last_mutation_read_checks = 0

    def _note_post_mutation_read_check(self, is_error: bool) -> None:
        if not is_error and self.mutation_count > 0:
            self._post_mutation_read_checks += 1
            self._post_last_mutation_read_checks += 1
            self._last_post_mutation_read_seq = self._step_seq
            self._last_post_mutation_read_ns = time.time_ns()

    def _check_tracked_deliverable_mtimes_advanced(
        self,
        pre_step_mtimes: Mapping[str, int],
        *,
        pre_step_sizes: Mapping[str, int] | None = None,
    ) -> bool:
        """Return True if any non-scratchpad tracked deliverable changed on disk.

        Also refreshes ``_mutated_file_mtimes``/``_mutated_file_sizes`` and
        bumps ``_mutated_file_seqs`` to ``self._step_seq`` for any deliverable
        that changed on disk during a verification command so Step 2.35 treats
        that deliverable as newly mutated.
        """
        advanced = False
        for rel_path, prev_mtime in pre_step_mtimes.items():
            if _is_temp_or_scratchpad_path(
                rel_path, cwd=self._cwd, scratchpad_dir=self._scratchpad_dir
            ):
                continue
            try:
                expanded = Path(rel_path).expanduser()
                disk_path = (
                    expanded
                    if expanded.is_absolute()
                    else ((self._cwd / expanded) if self._cwd is not None else expanded)
                )
                st = disk_path.stat()
            except OSError:
                continue
            prev_size = pre_step_sizes.get(rel_path) if pre_step_sizes else None
            if stat.S_ISREG(st.st_mode) and (
                st.st_mtime_ns > prev_mtime or (prev_size is not None and st.st_size != prev_size)
            ):
                self._mutated_file_mtimes[rel_path] = st.st_mtime_ns
                self._mutated_file_sizes[rel_path] = st.st_size
                self._mutated_file_seqs[rel_path] = self._step_seq
                advanced = True
        return advanced

    def _record_prompt_path_mutations(
        self,
        prompt_paths: Sequence[str],
        pre_step_stats: Mapping[str, tuple[int, int] | None] | None,
    ) -> bool:
        """Attribute prompt-mentioned deliverables whose stat changed during this tool call.

        Requires a pre-step measurement captured immediately before ``tool.execute``
        (after any approval wait) so peer writes that occurred earlier never match.
        Returns True if any non-temp/non-scratchpad prompt path changed.
        """
        if not prompt_paths or pre_step_stats is None:
            return False
        upper_mtime_ns = time.time_ns() + _UPPER_MTIME_SLACK_NS
        current_euid: int | None = None
        if hasattr(os, "geteuid"):
            current_euid = os.geteuid()
        any_changed = False
        for raw_path in prompt_paths:
            if not isinstance(raw_path, str):
                continue
            cleaned = _clean_path_candidate(raw_path)
            if (
                cleaned is None
                or _is_sensitive_candidate(cleaned, self._cwd)
                or _is_temp_or_scratchpad_path(
                    cleaned, cwd=self._cwd, scratchpad_dir=self._scratchpad_dir
                )
            ):
                continue
            normalized = _normalize_path_str(cleaned, self._cwd)
            if (
                not normalized
                or _has_skipped_path_segment(normalized)
                or _is_sensitive_candidate(normalized, self._cwd)
                or _is_temp_or_scratchpad_path(
                    normalized, cwd=self._cwd, scratchpad_dir=self._scratchpad_dir
                )
            ):
                continue
            scrubbed_norm = (
                scrub_secrets(normalized, self._secrets).strip() if self._secrets else normalized
            )
            try:
                expanded = Path(cleaned).expanduser()
                disk_path = (
                    expanded
                    if expanded.is_absolute()
                    else ((self._cwd / expanded) if self._cwd is not None else expanded)
                )
                disk_str = str(disk_path)
                st = disk_path.stat()
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            if current_euid is not None and current_euid != 0 and st.st_uid != current_euid:
                continue
            if self._turn_start_ns and not (
                self._turn_start_ns <= st.st_mtime_ns <= upper_mtime_ns
            ):
                continue
            has_pre_entry = False
            pre_entry: tuple[int, int] | None = None
            for key in (normalized, scrubbed_norm, cleaned, disk_str):
                if key and key in pre_step_stats:
                    has_pre_entry = True
                    pre_entry = pre_step_stats[key]
                    break
            if not has_pre_entry:
                continue
            if pre_entry is not None and (st.st_mtime_ns, st.st_size) == pre_entry:
                continue
            self._add_mutated_file(
                cleaned,
                explicit=True,
                step_seq=self._step_seq,
                direct_write_seq=None,
                mtime_ns=st.st_mtime_ns,
            )
            any_changed = True
        return any_changed

    def record_tool_execution(
        self,
        tool_name: str,
        args: Mapping[str, Any] | None,
        result_text: str = "",
        is_error: bool = False,
        *,
        details: Mapping[str, Any] | None = None,
        has_image_content: bool = False,
        pre_step_stats: Mapping[str, tuple[int, int] | None] | None = None,
        pre_step_dir_mtimes: Mapping[str, int] | None = None,
        prompt_paths: Sequence[str] = (),
        mcp_read_only: bool = False,
    ) -> None:
        """Record one completed tool execution into the ledger."""
        name = (tool_name or "").strip().lower()
        arguments = args if isinstance(args, Mapping) else {}
        detail_map = details if isinstance(details, Mapping) else {}

        if not name:
            return

        self._step_seq += 1
        if not is_error and has_image_content:
            self._last_image_inspection_seq = self._step_seq
            self._last_image_inspection_ns = time.time_ns()

        # 1) Read / grep source tracking (successful calls only).
        if name in _READ_SOURCE_TOOLS:
            if is_error:
                return
            self._note_post_mutation_read_check(is_error)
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
                raw_targets: list[str] = []
                canonical = detail_map.get("path")
                if isinstance(canonical, str) and canonical.strip():
                    raw_targets.append(canonical)
                else:
                    for key in ("path", "file_path", "output_path", "target_path", "destination"):
                        val = arguments.get(key)
                        if isinstance(val, str) and val.strip():
                            raw_targets.append(val)
                is_scratch_only = _is_scratch_only_explicit_write(
                    raw_targets,
                    cwd=self._cwd,
                    scratchpad_dir=self._scratchpad_dir,
                    prompt_paths=prompt_paths,
                )
                if not is_scratch_only:
                    self._file_mutation_count += 1
                    self._note_mutation_seq()
                for target_path in raw_targets:
                    self._add_mutated_file(
                        target_path,
                        explicit=True,
                        step_seq=self._step_seq,
                        direct_write_seq=self._step_seq,
                    )
            return

        # 3) Shell execution (``bash`` / ``shell``).
        if name in {"bash", "shell"}:
            self._programmatic_tool_calls += 1
            command = arguments.get("command") or arguments.get("cmd")
            if not isinstance(command, str) or not command.strip():
                return
            if _detect_git_write_activity(command):
                self._has_git_write_activity = True
            if not is_error:
                for ref in _extract_git_push_refs(command, self._secrets):
                    self._git_pushed_refs.pop(ref, None)
                    self._git_pushed_refs[ref] = None
                if _detect_gui_app_launch(command):
                    self._has_gui_app_launch = True
                for url in _extract_urls_from_text(command):
                    self._add_url(url)
            had_prior_mutation = self.mutation_count > 0
            is_mutating_cmd = _is_mutating_shell_command(command)
            exit_status = _extract_exit_status(result_text, is_error)
            detail_exit = detail_map.get("exit_code")
            command_failed = (
                is_error
                or exit_status != "0"
                or (
                    isinstance(detail_exit, int)
                    and not isinstance(detail_exit, bool)
                    and detail_exit != 0
                )
                or bool(detail_map.get("not_run"))
                or bool(detail_map.get("__guardrail"))
            )
            is_verification_cmd = is_mutating_cmd and _is_verification_shell_command(
                command,
                cwd=self._cwd,
                scratchpad_dir=self._scratchpad_dir,
            )
            is_inspect_bash = (
                is_mutating_cmd
                and not is_verification_cmd
                and _is_inspectable_python_or_status_bash(
                    command,
                    cwd=self._cwd,
                    scratchpad_dir=self._scratchpad_dir,
                )
            )
            is_temp_rm_cleanup = (
                is_mutating_cmd
                and not is_verification_cmd
                and not is_inspect_bash
                and _is_temp_only_rm_cleanup_command(
                    command,
                    cwd=self._cwd,
                    scratchpad_dir=self._scratchpad_dir,
                )
            )
            is_inspect_cmd = is_verification_cmd or is_inspect_bash or is_temp_rm_cleanup
            pre_step_mtimes = dict(self._mutated_file_mtimes) if is_inspect_cmd else {}
            pre_step_sizes = dict(self._mutated_file_sizes) if is_inspect_cmd else {}
            step_mutated_deliverable = False
            if not command_failed and self._cwd is not None:
                has_arch_extract, has_subseq_mut, arch_dest_hints = (
                    _is_archive_extract_shell_command(command)
                )
                if has_arch_extract and not has_subseq_mut:
                    self._scan_recent_extracted_baselines(arch_dest_hints)
            for candidate, is_write_target in _extract_bash_path_candidates(
                command, cwd=self._cwd, scratchpad_dir=self._scratchpad_dir
            ):
                if (
                    is_inspect_cmd
                    and is_write_target
                    and not _is_temp_or_scratchpad_path(
                        candidate, cwd=self._cwd, scratchpad_dir=self._scratchpad_dir
                    )
                ):
                    step_mutated_deliverable = True
                self._record_extracted_path(
                    candidate,
                    is_write_target=(is_write_target and is_mutating_cmd),
                    is_error=command_failed,
                    from_eval=False,
                    is_mutating_call=is_mutating_cmd,
                    pre_step_stats=pre_step_stats,
                )
            if is_mutating_cmd and not command_failed and prompt_paths:
                if self._record_prompt_path_mutations(prompt_paths, pre_step_stats):
                    step_mutated_deliverable = True
            if is_inspect_cmd and self._check_tracked_deliverable_mtimes_advanced(
                pre_step_mtimes, pre_step_sizes=pre_step_sizes
            ):
                step_mutated_deliverable = True
            if is_inspect_cmd and self._any_pre_step_deliverable_changed(
                pre_step_stats, pre_step_dir_mtimes
            ):
                step_mutated_deliverable = True
            if is_mutating_cmd:
                # Non-verification python/status bash scripts require real
                # pre-step directory-mtime provenance so disk-delta cleanliness
                # is positively proven (never inferred on synthetic ledger calls).
                has_delta_proof = bool(pre_step_dir_mtimes)
                is_pure_verify_pass = (
                    (is_verification_cmd or (is_inspect_bash and has_delta_proof))
                    and had_prior_mutation
                    and not command_failed
                    and not step_mutated_deliverable
                )
                is_neutral_temp_cleanup = (
                    is_temp_rm_cleanup and not command_failed and not step_mutated_deliverable
                )
                if is_neutral_temp_cleanup:
                    # Neutral temp/scratchpad-only cleanup (like B1 scratchpad write):
                    # preserves post_last_mutation_read_checks without resetting or
                    # minting fake verification credit.
                    return
                self._file_mutation_count += 1
                self._indirect_mutation_count += 1
                self._last_indirect_mutation_seq = self._step_seq
                stored = scrub_secrets(_collapse_ws(command), self._secrets)[
                    :_MAX_STORED_COMMAND_CHARS
                ]
                self._mutating_commands.append(
                    _StoredCommandEntry(
                        tool="bash",
                        raw_summary=stored,
                        exit_status=exit_status,
                    )
                )
                if is_pure_verify_pass:
                    self._note_post_mutation_read_check(is_error)
                else:
                    self._note_mutation_seq()
                    if not command_failed and _has_trailing_verification_segment(
                        command,
                        cwd=self._cwd,
                        scratchpad_dir=self._scratchpad_dir,
                    ):
                        # Grant at most +1 post-mutation read check for a substantive
                        # trailing verification segment (e.g. ``build.py && stat out.pdf``).
                        self._note_post_mutation_read_check(is_error=False)
            else:
                self._note_post_mutation_read_check(is_error)
            return

        # 4) Python ``eval`` execution.
        if name == "eval":
            self._programmatic_tool_calls += 1
            code = arguments.get("code") or arguments.get("script") or arguments.get("expression")
            if not isinstance(code, str) or not code.strip():
                return
            if not is_error:
                for url in _extract_urls_from_text(code):
                    self._add_url(url)
            had_prior_mutation = self.mutation_count > 0
            is_mutating_eval = _is_mutating_eval_code(code)
            raw_written = detail_map.get("written_files")
            pre_step_mtimes = (
                dict(self._mutated_file_mtimes) if (is_mutating_eval and had_prior_mutation) else {}
            )
            pre_step_sizes = (
                dict(self._mutated_file_sizes) if (is_mutating_eval and had_prior_mutation) else {}
            )
            step_mutated_deliverable = False
            if not is_error:
                is_eval_archive_extract, eval_uses_subprocess, eval_arch_dest_hints = (
                    _classify_archive_extract_eval_code(code)
                )
            else:
                is_eval_archive_extract = False
                eval_uses_subprocess = False
                eval_arch_dest_hints = ()
            eval_extracted_backups = 0
            eligible_extract_exts = (
                PRE_MUTATION_BACKUP_EXTENSIONS | PRE_MUTATION_MARKUP_BACKUP_EXTENSIONS
            )
            if isinstance(raw_written, list):
                # Authoritative syscall-level write list from eval_worker: exact,
                # even when the cell raised partway through (``is_error=True``).
                # Quoted strings in dead code or read-only operands never promote.
                for item in raw_written[:256]:
                    if not isinstance(item, str) or not item.strip():
                        continue
                    item_mtime: int | None = None
                    item_size: int | None = None
                    item_disk_str: str | None = None
                    item_resolved_str: str | None = None
                    try:
                        expanded = Path(item).expanduser()
                        disk_path = (
                            expanded
                            if expanded.is_absolute()
                            else ((self._cwd / expanded) if self._cwd is not None else expanded)
                        )
                        item_disk_str = str(disk_path)
                        item_resolved_str = str(disk_path.resolve())
                        st = disk_path.stat()
                        if stat.S_ISREG(st.st_mode):
                            item_mtime = st.st_mtime_ns
                            item_size = st.st_size
                    except OSError:
                        pass
                    # Never claim a path that failed stat, vanished, or is not a
                    # regular file (defense in depth for direct callers).
                    if item_mtime is None or item_size is None:
                        continue
                    norm_item = _normalize_path_str(item, self._cwd)
                    scrubbed_item = scrub_secrets(norm_item, self._secrets).strip()
                    stat_sig = (item_mtime, item_size)
                    # Cross-check pre-step stats (falling back to turn baseline):
                    # a hand-crafted ``written_files`` entry whose (mtime_ns, size)
                    # never changed is NOT a proven write.
                    ref_found = False
                    ref_entry: tuple[int, int] | None = None
                    lookup_keys = (
                        norm_item,
                        scrubbed_item,
                        item_disk_str,
                        item_resolved_str,
                    )
                    if pre_step_stats is not None:
                        for key in lookup_keys:
                            if key and key in pre_step_stats:
                                ref_found = True
                                ref_entry = pre_step_stats[key]
                                break
                    if not ref_found and self._baseline_stats:
                        for key in lookup_keys:
                            if key and key in self._baseline_stats:
                                ref_found = True
                                ref_entry = self._baseline_stats[key]
                                break
                    if ref_found and ref_entry is not None and ref_entry == stat_sig:
                        continue
                    is_item_temp = _is_temp_or_scratchpad_path(
                        item, cwd=self._cwd, scratchpad_dir=self._scratchpad_dir
                    )
                    if not is_item_temp:
                        step_mutated_deliverable = True
                    if (
                        is_eval_archive_extract
                        and not is_item_temp
                        and Path(norm_item).suffix.lower() in eligible_extract_exts
                        and not any(key and key in self._baseline_stats for key in lookup_keys)
                    ):
                        if self.capture_extracted_baseline_backup(item) is not None:
                            eval_extracted_backups += 1
                    self._add_mutated_file(
                        item,
                        explicit=True,
                        step_seq=self._step_seq,
                        direct_write_seq=self._step_seq,
                        mtime_ns=item_mtime,
                    )
                if (
                    is_eval_archive_extract
                    and self._cwd is not None
                    and (eval_uses_subprocess or eval_extracted_backups == 0)
                ):
                    self._scan_recent_extracted_baselines(eval_arch_dest_hints)
                # Quoted path candidates are still useful for ``source_files_read``
                # (already-written ones are skipped by ``_mutated_files`` check).
                for candidate, _looks_write in _extract_quoted_paths_from_code(code):
                    self._record_extracted_path(
                        candidate,
                        is_write_target=False,
                        is_error=False,
                        from_eval=True,
                        is_mutating_call=False,
                    )
            else:
                if is_eval_archive_extract and self._cwd is not None:
                    self._scan_recent_extracted_baselines(eval_arch_dest_hints)
                # Synthetic/mock eval executors without syscall write tracking:
                # fall back to quoted targets + measured pre/post step changes.
                for candidate, looks_write in _extract_quoted_paths_from_code(code):
                    self._record_extracted_path(
                        candidate,
                        is_write_target=looks_write,
                        is_error=is_error,
                        from_eval=True,
                        is_mutating_call=is_mutating_eval,
                        pre_step_stats=pre_step_stats,
                    )
            if is_mutating_eval:
                if not is_error and prompt_paths:
                    if self._record_prompt_path_mutations(prompt_paths, pre_step_stats):
                        step_mutated_deliverable = True
                if pre_step_mtimes and self._check_tracked_deliverable_mtimes_advanced(
                    pre_step_mtimes, pre_step_sizes=pre_step_sizes
                ):
                    step_mutated_deliverable = True
                if self._any_pre_step_deliverable_changed(pre_step_stats, pre_step_dir_mtimes):
                    step_mutated_deliverable = True
                self._file_mutation_count += 1
                self._indirect_mutation_count += 1
                self._last_indirect_mutation_seq = self._step_seq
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
                eval_is_pure_read_check = (
                    had_prior_mutation
                    and not is_error
                    and isinstance(raw_written, list)
                    and not step_mutated_deliverable
                    and not _eval_has_external_or_subprocess_mutation(
                        code, cwd=self._cwd, scratchpad_dir=self._scratchpad_dir
                    )
                )
                if eval_is_pure_read_check:
                    self._note_post_mutation_read_check(is_error)
                else:
                    self._note_mutation_seq()
            else:
                self._note_post_mutation_read_check(is_error)
            return

        # 4b) Background service launcher (may start a GUI desktop app or local web app).
        if name in {"start_service", "mcp__desktop_start_service", "desktop_start_service"}:
            svc_cmd = arguments.get("command")
            if isinstance(svc_cmd, str) and svc_cmd.strip() and not is_error:
                if _detect_gui_app_launch(svc_cmd):
                    self._has_gui_app_launch = True
                for url in _extract_urls_from_text(svc_cmd):
                    self._add_url(url)
            if not is_error:
                self._file_mutation_count += 1
                self._note_mutation_seq()
                self._indirect_mutation_count += 1
                self._last_indirect_mutation_seq = self._step_seq
            return

        # 5) GUI / desktop / browser action tools (checked before _PURE_READ_TOOLS so
        # read-only desktop/browser observations still record GUI presence for
        # ``frame:final_screen`` without inflating ``mutation_count``).
        if name in {"browser", "computer"} or name.startswith(("mcp__desktop_", "desktop_")):
            self._gui_tool_calls += 1
            if name == "browser" and not is_error:
                self._add_url(arguments.get("url"))
            if name in _PURE_READ_TOOLS:
                if name not in _NON_CHECK_READ_TOOLS:
                    self._note_post_mutation_read_check(is_error)
                return
            action = str(arguments.get("action") or "").strip().lower()
            if action and action in _READ_ONLY_BROWSER_ACTIONS:
                self._note_post_mutation_read_check(is_error)
                return
            if (
                not action
                and (
                    name in {"mcp__desktop_actions", "desktop_actions"}
                    or name.endswith("__desktop_actions")
                )
                and _is_readonly_desktop_actions(arguments)
            ):
                self._note_post_mutation_read_check(is_error)
                return
            if not is_error and prompt_paths:
                self._record_prompt_path_mutations(prompt_paths, pre_step_stats)
            self._gui_mutation_count += 1
            self._note_mutation_seq()
            self._last_indirect_mutation_seq = self._step_seq
            return

        # 6) Pure read-only tools never count as mutations.
        if name in _PURE_READ_TOOLS:
            if not is_error and name in {"web_fetch", "web_read", "fetch"}:
                self._add_url(arguments.get("url"))
                urls_val = arguments.get("urls")
                if isinstance(urls_val, Sequence) and not isinstance(urls_val, (str, bytes)):
                    for item in urls_val:
                        self._add_url(item)
            if name not in _NON_CHECK_READ_TOOLS:
                self._note_post_mutation_read_check(is_error)
            return

        # 7) Non-desktop MCP tools lacking readOnlyHint/read_only metadata may
        # mutate external services (issues, pages, PRs). Unlike ``task``/
        # ``jobs``/``wait`` (which never reach here or don't start with mcp__),
        # an executed external mutation is real side-effecting work to audit.
        if name.startswith("mcp__") and not mcp_read_only and not is_error:
            self._mcp_mutation_count += 1

    def record_discovered_files(
        self,
        paths: Iterable[str],
        *,
        secrets: Sequence[str] = (),
    ) -> None:
        """Merge validated discoveries from a COMPLETE exclusive-workspace delta.

        Kept separate from :meth:`snapshot_workspace_delta` so taking a snapshot
        has zero ledger side effects, and uses ``explicit=False`` so
        ``explicit_mutated_files`` stays strictly tool-attributed while
        ``mutated_files`` and ``render_manifest`` include owned discoveries.
        """
        for path in paths:
            self._add_mutated_file(path, secrets=secrets, explicit=False)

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
        baseline_stats: Mapping[str, tuple[int, int]] | None = None,
        allow_passive_discovery: bool = True,
        baseline_complete: bool = True,
    ) -> WorkspaceDelta:
        """Pure workspace mtime/git delta snapshot within strict time/dentry bounds.

        Never mutates ``_mutated_files`` / ``_explicit_mutated_files`` as a side
        effect. ``discovered_files`` is non-empty ONLY when passive discovery is
        allowed, the turn-start baseline completed in full (so unmodified
        pre-existing files are provably excluded), and the walk itself finished
        without truncation.
        """
        scan_start = time.monotonic()
        scan_start_ns = time.time_ns()
        upper_mtime_ns = scan_start_ns + _UPPER_MTIME_SLACK_NS
        current_euid: int | None = None
        if hasattr(os, "geteuid"):
            current_euid = os.geteuid()
        effective_baseline = baseline_stats if baseline_stats is not None else self._baseline_stats
        effective_git_start_head = (
            git_start_head if git_start_head is not None else self._git_start_head
        )
        if (
            self._git_start_head is None
            and isinstance(git_start_head, str)
            and git_start_head.strip()
        ):
            self._git_start_head = git_start_head.strip()

        cwd_path = Path(cwd).expanduser()
        if self._cwd is None:
            self._cwd = cwd_path
        walk_cwd = Path(self._cwd)

        deadline = scan_start + max(0.01, float(scan_budget_ms) / 1000.0)
        dentry_limit = max(1, int(max_dentries))
        discovered: list[str] = []

        # Deduplicate scan roots so overlapping extra_roots are not walked twice.
        walk_roots, is_home_scoped = resolve_workspace_walk_roots(cwd_path)
        roots: list[Path] = []
        seen_real: set[str] = set()
        for raw_root in (*walk_roots, *(Path(r).expanduser() for r in extra_roots)):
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

        state = _WorkspaceBfsState()
        for entry in _walk_workspace_files_bfs(
            roots,
            cwd=walk_cwd,
            deadline=deadline,
            dentry_limit=dentry_limit,
            state=state,
            max_depth=HOME_PASSIVE_DISCOVERY_MAX_DEPTH if is_home_scoped else None,
            skip_dot_dirs=is_home_scoped,
        ):
            try:
                st = entry.stat(follow_symlinks=False)
                if not (turn_start_ns <= st.st_mtime_ns <= upper_mtime_ns):
                    continue
                if current_euid is not None and current_euid != 0 and st.st_uid != current_euid:
                    continue
                if _is_sensitive_path(entry.path):
                    continue
                real_entry = Path(os.path.realpath(entry.path))
                if not any(real_entry.is_relative_to(root) for root in roots):
                    continue
                norm = _normalize_path_str(entry.path, walk_cwd)
                if not norm or _is_sensitive_path(norm) or _is_xdg_template_path(norm):
                    continue
                stat_sig = (st.st_mtime_ns, st.st_size)
                if effective_baseline and (
                    effective_baseline.get(norm) == stat_sig
                    or effective_baseline.get(entry.path) == stat_sig
                ):
                    continue
                discovered.append(norm)
            except OSError:
                continue
        scanned = state.scanned
        truncated = state.truncated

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

            # NOTE: porcelain ``dirty_files`` and commit-range paths stay in
            # ``git_snapshot`` metadata ONLY — they carry no mtime/baseline proof
            # (and can sit outside cwd or predate the turn) so never enter
            # ``discovered_files``. Passive discoveries come solely from the
            # mtime/baseline BFS walk above.
            commits_list: list[str] = []
            if effective_git_start_head and effective_git_start_head.strip():
                rev_range = f"{effective_git_start_head.strip()}..HEAD"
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

            diff_stat = _collect_git_diff_stat(
                cwd_path,
                git_root=git_root,
                git_start_head=effective_git_start_head,
                timeout_s=min(DEFAULT_GIT_DIFF_STAT_TIMEOUT_S, git_deadline - time.monotonic()),
                secrets=all_secrets,
            )

            git_snapshot = GitActivitySnapshot(
                branch=branch,
                commits=tuple(commits_list[:MAX_GIT_COMMITS]),
                dirty_files=tuple(dirty_list[:MAX_GIT_DIRTY_FILES]),
                pushed_refs=self.git_pushed_refs,
                diff_stat=diff_stat,
            )
            self._git_activity = git_snapshot
        elif self._git_pushed_refs:
            git_snapshot = GitActivitySnapshot(pushed_refs=self.git_pushed_refs)
            self._git_activity = git_snapshot

        # Fail closed on non-exclusive cwd, incomplete baseline, or partial walk:
        # git metadata in ``git_snapshot`` still reports branch/commits/dirty set,
        # but ``discovered_files`` must never claim files from partial evidence.
        if not allow_passive_discovery or not baseline_complete or truncated:
            discovered = []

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
        open_browser_tabs: Sequence[Any] | None = None,
    ) -> str:
        """Render a compact, secret-scrubbed structured manifest strictly <= ``max_chars``."""
        if max_chars <= 0:
            return ""
        all_secrets = (*self._secrets, *secrets) if secrets else self._secrets

        def _clean(text: str) -> str:
            return scrub_secrets(text, all_secrets)

        def _format_path_with_size(path_str: str) -> str:
            label = _clean(path_str)
            try:
                candidate = Path(path_str).expanduser()
                if not candidate.is_absolute():
                    if self._cwd is None:
                        return label
                    candidate = self._cwd / candidate
                st = candidate.stat()
                if stat.S_ISREG(st.st_mode):
                    return f"{label} ({st.st_size} B)"
            except OSError:
                return label
            return label

        # Resolve git info once outside compaction passes so lazy ``git diff --stat``
        # runs at most once (only when inside a git repo and not already captured).
        resolved_git_info = self._git_activity
        if resolved_git_info is None:
            lazy_diff_stat: str | None = None
            if self._cwd is not None:
                git_root = _find_git_root(self._cwd)
                if git_root is not None:
                    lazy_diff_stat = _collect_git_diff_stat(
                        self._cwd,
                        git_root=git_root,
                        timeout_s=DEFAULT_GIT_DIFF_STAT_TIMEOUT_S,
                        secrets=all_secrets,
                    )
            if self._git_pushed_refs or lazy_diff_stat:
                resolved_git_info = GitActivitySnapshot(
                    pushed_refs=self.git_pushed_refs,
                    diff_stat=lazy_diff_stat,
                )

        normalized_tabs: list[tuple[str, str, str]] = []
        if open_browser_tabs:
            for fallback_idx, tab in enumerate(open_browser_tabs):
                if isinstance(tab, Mapping):
                    raw_idx = tab.get("index", fallback_idx)
                    raw_title = str(tab.get("title") or "").strip()
                    raw_url = str(tab.get("url") or "").strip()
                else:
                    raw_idx = getattr(tab, "index", fallback_idx)
                    raw_title = str(getattr(tab, "title", "") or "").strip()
                    raw_url = str(getattr(tab, "url", "") or "").strip()
                if _is_blank_browser_tab_url(raw_url):
                    continue
                safe_url = _truncate_command_summary(
                    scrub_url(raw_url, all_secrets).strip(),
                    MAX_TAB_URL_DISPLAY_CHARS,
                )
                if not safe_url:
                    continue
                safe_title = _truncate_command_summary(
                    _clean(raw_title or "(untitled)"),
                    MAX_TAB_TITLE_DISPLAY_CHARS,
                )
                normalized_tabs.append((str(raw_idx), safe_title, safe_url))
                if len(normalized_tabs) >= MAX_OPEN_BROWSER_TABS:
                    break

        def _build_body(
            *,
            src_limit: int,
            mut_limit: int,
            vis_limit: int,
            url_limit: int,
            tab_limit: int,
            block_limit: int,
            dirty_limit: int,
            cmd_limit: int,
            include_diff_stat: bool,
        ) -> str:
            sections: list[str] = []

            sources = self.source_files_read
            if sources:
                shown_src = sources[:src_limit]
                lines = ["Source files read:"] + [
                    f"- {_format_path_with_size(p)}" for p in shown_src
                ]
                if len(sources) > len(shown_src):
                    lines.append(f"- (+{len(sources) - len(shown_src)} more)")
                sections.append("\n".join(lines))

            all_mutated = list(self._mutated_files.keys())
            if all_mutated:
                shown_mut = all_mutated[-mut_limit:]
                lines = ["Files created/modified:"] + [
                    f"- {_format_path_with_size(p)}" for p in shown_mut
                ]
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

            all_urls = list(self._referenced_urls.keys())
            if all_urls and url_limit > 0:
                shown_urls = all_urls[-url_limit:]
                lines = ["Referenced URLs:"]
                for u in shown_urls:
                    safe_u = _truncate_command_summary(
                        scrub_url(u, all_secrets), MAX_URL_DISPLAY_CHARS
                    )
                    lines.append(f"- {safe_u}")
                if len(all_urls) > len(shown_urls):
                    lines.append(f"- (+{len(all_urls) - len(shown_urls)} earlier)")
                sections.append("\n".join(lines))

            if normalized_tabs and tab_limit > 0:
                shown_tabs = normalized_tabs[:tab_limit]
                lines = ["Open browser tabs (inspect directly via browser_inspect=<idx>):"] + [
                    f"- [{idx}] {title} — {url}" for idx, title, url in shown_tabs
                ]
                if len(normalized_tabs) > len(shown_tabs):
                    lines.append(f"- (+{len(normalized_tabs) - len(shown_tabs)} more)")
                sections.append("\n".join(lines))

            if self._guardrail_blocks and block_limit > 0:
                shown_blocks = self._guardrail_blocks[:block_limit]
                block_lines = ["Guardrail blocks encountered (verify clean recovery):"] + [
                    f"- {self._format_guardrail_block(entry, all_secrets)}"
                    for entry in shown_blocks
                ]
                sections.append("\n".join(block_lines))

            if resolved_git_info is not None and resolved_git_info.has_activity:
                git_lines = ["Git activity:"]
                if resolved_git_info.branch:
                    git_lines.append(f"- branch: {_clean(resolved_git_info.branch)}")
                if resolved_git_info.commits:
                    git_lines.append("- commits:")
                    git_lines.extend(
                        f"  - {_clean(c)}" for c in resolved_git_info.commits[:MAX_GIT_COMMITS]
                    )
                if resolved_git_info.pushed_refs:
                    git_lines.append("- pushed refs:")
                    git_lines.extend(f"  - {_clean(r)}" for r in resolved_git_info.pushed_refs)
                if resolved_git_info.dirty_files:
                    git_lines.append("- dirty/untracked files:")
                    git_lines.extend(
                        f"  - {_clean(d)}" for d in resolved_git_info.dirty_files[:dirty_limit]
                    )
                if include_diff_stat and resolved_git_info.diff_stat:
                    cleaned_stat = _truncate_command_summary(
                        _clean(resolved_git_info.diff_stat), MAX_GIT_DIFF_STAT_CHARS
                    )
                    git_lines.append("- diff stat:")
                    git_lines.extend(f"  {line}" for line in cleaned_stat.splitlines())
                if len(git_lines) > 1:
                    sections.append("\n".join(git_lines))

            if self._mutating_commands and cmd_limit > 0:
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

            if (
                self.mutation_count > 0
                or self._mutated_files
                or self._post_mutation_read_checks > 0
            ):
                sections.append(
                    f"Worker post-mutation read checks: {self._post_mutation_read_checks}"
                )

            if todo_state and todo_state.strip():
                sections.append(f"Todo state:\n{_clean(todo_state.strip())}")

            if not sections:
                return _clean("No workspace mutations or source reads recorded.")
            return _clean("\n\n".join(sections))

        # Progressive budget passes: shrink secondary sections (URLs, tabs, blocks,
        # commands) FIRST so primary source reads and mutated deliverables are never
        # starved by long URLs or noisy auxiliary sections.
        compaction_passes = (
            {
                "src_limit": MAX_SOURCE_FILES_READ,
                "mut_limit": MAX_MUTATED_FILES,
                "vis_limit": MAX_MUTATED_FILES,
                "url_limit": MAX_REFERENCED_URLS,
                "tab_limit": MAX_OPEN_BROWSER_TABS,
                "block_limit": MAX_GUARDRAIL_BLOCKS,
                "dirty_limit": MAX_GIT_DIRTY_FILES,
                "cmd_limit": MAX_MUTATING_COMMANDS,
                "include_diff_stat": True,
            },
            {
                "src_limit": MAX_SOURCE_FILES_READ,
                "mut_limit": MAX_MUTATED_FILES,
                "vis_limit": MAX_MUTATED_FILES,
                "url_limit": 4,
                "tab_limit": 4,
                "block_limit": MAX_GUARDRAIL_BLOCKS,
                "dirty_limit": 10,
                "cmd_limit": 4,
                "include_diff_stat": True,
            },
            {
                "src_limit": MAX_SOURCE_FILES_READ,
                "mut_limit": MAX_MUTATED_FILES,
                "vis_limit": 8,
                "url_limit": 2,
                "tab_limit": 2,
                "block_limit": 2,
                "dirty_limit": 6,
                "cmd_limit": 2,
                "include_diff_stat": False,
            },
            {
                "src_limit": 8,
                "mut_limit": 8,
                "vis_limit": 6,
                "url_limit": 2,
                "tab_limit": 2,
                "block_limit": 2,
                "dirty_limit": 6,
                "cmd_limit": 3,
                "include_diff_stat": False,
            },
        )
        body = ""
        for limits in compaction_passes:
            body = _build_body(**limits)
            if len(body) <= max_chars:
                return body
        suffix = "\n[... truncated]"
        if max_chars <= len(suffix):
            return body[:max_chars]
        return body[: max_chars - len(suffix)].rstrip() + suffix
