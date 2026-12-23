"""Pre-commit and pre-push secret-leak guardrail for ``bash`` tool calls.

WHY THIS EXISTS
---------------
``tools/secret_sinks.py`` guards ``lop secret get`` -> stdout flows, and
``redaction_shapes.py`` scrubs tool results and transcripts — yet neither
scanned staged changes or outgoing git commits before ``git commit`` /
``git push`` ran. In unattended runs an agent can write a hardcoded API key
(for example ``wandb_api_key = "..."`` or an ``sk-ant-...`` / ``AKIA...``
token) or stage ``.env`` and push it to a remote, creating an irreversible
credential leak.

DESIGN & CONSTRAINTS
--------------------
- **0 ms on non-git commands:** fast case-insensitive substring prefilter
  before calling the shared shell lexer (``guardrails/resolve.py`` ->
  ``tools/search_guard.py``).
- **No eager directory defaults:** never falls back to ``os.getcwd()`` or
  ``os.path.expanduser("~")`` (see ``test_cwd_omission_census.py``). Missing
  ``cwd`` fails open cleanly.
- **Bounded & fail-open on git errors/timeouts:** every git subprocess uses
  stream-capped ``Popen`` reads (<= 2 MiB + 1 byte), a ``<= 3 s`` deadline,
  ``GIT_TERMINAL_PROMPT=0``, and ``-c core.quotePath=false -c
  diff.mnemonicPrefix=false -c diff.relative=false -c diff.noprefix=false``
  across at most 20 outgoing commits.
- **Zero false positives on ordinary source code, never prints raw secrets:**
  restricts :mod:`local_operator.redaction_shapes` matching to an explicit
  high-precision allowlist (:data:`HIGH_PRECISION_CREDENTIAL_SHAPES`) —
  excluding broad rules like ``cookie-header`` and generic
  ``credential-assignment`` — paired with a high-entropy assignment scanner
  and explicit placeholder / env-ref / ARN / GCP-path exemptions. Refusals
  report only file path, line number (or ``secret-file``), and shape name.
- **Always enforced:** wired as a built-in pre-execution check in
  :mod:`local_operator.guardrails.check` so ``ApprovalPolicy.auto()``,
  ``--yolo``, ``ephemeral_sandbox_deletes=True``, and ``guardrails.enabled:
  false`` cannot bypass it.
"""

from __future__ import annotations

import fnmatch
import math
import re
import subprocess
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from local_operator import redaction_shapes
from local_operator.guardrails import git_launcher, hostpath
from local_operator.guardrails.hostpath import os
from local_operator.guardrails.nested_shell import NestedScripts, bare_command
from local_operator.guardrails.repository_reach import (
    git_reach,
    is_git_dir,
    leaves_host,
)
from local_operator.guardrails.resolve import (
    _MAX_PEEL_DEPTH,
    _unquote,
)
from local_operator.tools.search_guard import _peel, _words

#: Built-in guardrail rule identifier surfaced in refusal messages and logs.
PRE_PUSH_SECRET_LEAK_RULE = "pre-push-secret-leak"

#: Maximum diff bytes read per git invocation (2 MiB).
MAX_DIFF_BYTES = 2 * 1024 * 1024
#: Maximum outgoing unpushed commits scanned on ``git push``.
MAX_PUSH_COMMITS = 20
#: Hard per-subprocess timeout for local git inspection calls.
GIT_SUBPROCESS_TIMEOUT_S = 3.0
#: Cap findings listed in one refusal message so output stays concise.
MAX_FINDINGS_REPORTED = 10
#: Per-file read cap when scanning untracked/explicitly targeted files on disk.
_MAX_UNTRACKED_FILE_BYTES = 256 * 1024
#: Cap number of untracked or glob-expanded files scanned per commit check.
_MAX_UNTRACKED_FILES = 128
#: Cap number of parent SHAs inspected from ``MERGE_HEAD`` during a merge commit.
_REMOTE_MERGE_MAX_PARENTS = 32
#: Pathspec batch size for per-parent diff comparisons during a remote merge.
_REMOTE_MERGE_DIFF_CHUNK_SIZE = 200
#: Directories skipped when expanding directory operands of ``git add``.
_SKIP_WALK_DIRS = frozenset({".git", "node_modules", ".venv", "__pycache__"})
#: Directories skipped during pure-Python walks of uninitialized worktrees
#: (before ``git init`` has created ``.git``).
_UNINIT_SKIP_WALK_DIRS = _SKIP_WALK_DIRS | frozenset({".cache", "dist", "build"})
#: Bounded byte read cap per ``.gitignore`` file during uninitialized worktree walks.
_MAX_GITIGNORE_BYTES = 64 * 1024
#: Rolling source context passed to line scans for open-call verification.
_SCAN_CONTEXT_CHARS = 16 * 1024

#: Explicit high-precision allowlist of labels from
#: :data:`local_operator.redaction_shapes.CREDENTIAL_SHAPES`.
#:
#: Deliberately excludes broad/context-sensitive shapes such as
#: ``cookie-header`` (matches ``cookie: str`` type annotations), generic
#: ``credential-assignment`` (matches SQL ``WHERE key='quota-warn:global:global'``
#: and synthetic test strings), and generic ``dsn-password`` / ``jwt`` so
#: legitimate source diffs have zero false positives. Every name listed here is
#: pinned by a unit test against ``CREDENTIAL_SHAPES``.
HIGH_PRECISION_CREDENTIAL_SHAPES: frozenset[str] = frozenset(
    {
        "pem-private-key",
        "gcp-service-account-key",
        "gcp-service-account-value",
        "gcp-service-account-value-open",
        "aws-access-key-id",
        "github-token",
        "github-pat",
        "google-api-key",
        "google-oauth-token",
        "slack-token",
        "slack-webhook-url",
        "stripe-key",
        "sendgrid-key",
        "vendor-prefixed-token",
        "minerva-api-key",
        "npmrc-auth-token",
    }
)

#: Compiled high-precision subset of ``CREDENTIAL_SHAPES``, evaluated directly so
#: earlier broad rules (like ``credential-assignment``) never swallow or mask an
#: issuer-prefixed token before its true high-precision shape sees it.
_HIGH_PRECISION_SHAPES: tuple[redaction_shapes.Shape, ...] = tuple(
    shape
    for shape in redaction_shapes.CREDENTIAL_SHAPES
    if shape.label in HIGH_PRECISION_CREDENTIAL_SHAPES
)

#: Global ``git`` options that consume the next argument token as their value.
_GIT_GLOBAL_VALUE_FLAGS = frozenset(
    {
        "-C",
        "-c",
        "--git-dir",
        "--work-tree",
        "--namespace",
        "--super-prefix",
        "--config-env",
        "--exec-path",
    }
)

#: ``git commit`` options that ALWAYS consume the next argument token as their
#: value. Optional-value flags (``-S``/``--gpg-sign``, ``-u``/``--untracked-files``)
#: are deliberately excluded because git only reads their value when attached
#: (``-S<keyid>``, ``--gpg-sign=<keyid>``, ``-uno``, ``--untracked-files=no``),
#: never consuming the following token (e.g. ``git commit -S -a -m "msg"``).
_GIT_COMMIT_VALUE_FLAGS = frozenset(
    {
        "-m",
        "--message",
        "-F",
        "--file",
        "-C",
        "--reuse-message",
        "-c",
        "--reedit-message",
        "--fixup",
        "--squash",
        "--author",
        "--date",
        "-t",
        "--template",
        "--cleanup",
        "--trailer",
        "--pathspec-from-file",
    }
)

#: ``git init`` options that ALWAYS consume the next argument token as their
#: value. Optional-value flags (``--shared``) only take values via ``=`` and
#: must never swallow the target directory operand.
_GIT_INIT_VALUE_FLAGS = frozenset(
    {
        "-b",
        "--initial-branch",
        "--template",
        "--separate-git-dir",
        "--object-format",
        "--ref-format",
    }
)

#: ``git push`` options that ALWAYS consume the next argument token as their
#: value. Optional-value flags (``--force-with-lease``, ``--signed``,
#: ``--recurse-submodules``) take values only via ``=`` and must never swallow
#: the remote name in ``git push --force-with-lease origin leaky``.
_GIT_PUSH_VALUE_FLAGS = frozenset(
    {
        "--repo",
        "--receive-pack",
        "--exec",
        "-o",
        "--push-option",
    }
)

#: Safe template / public suffixes exempt from secret-filename blocking.
_SAFE_FILENAME_SUFFIXES = (
    ".example",
    ".sample",
    ".template",
    ".dist",
    ".tpl",
    ".schema",
    ".defaults",
    ".pub",
)

#: Exact basenames (lowercased) that commonly hold raw credentials or private keys.
_SECRET_EXACT_BASENAMES = frozenset(
    {
        ".env",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "id_dsa",
        "id_xmss",
        "credentials.json",
        "client_secret.json",
        "client_secrets.json",
        "service-account.json",
        "service_account.json",
        "secrets.json",
        "secrets.yaml",
        "secrets.yml",
        ".netrc",
        ".npmrc",
        ".pypirc",
        ".pgpass",
        ".htpasswd",
    }
)

#: Glob patterns (lowercased basename) for secret / key-material files.
_SECRET_BASENAME_GLOBS = (
    "*.pem",
    "*.p12",
    "*.pfx",
    "*.jks",
    "*.keystore",
    "*.pkcs12",
    "service-account-*.json",
    "service_account_*.json",
)

#: Unified (``@@ ... +N ... @@``) and combined (``@@@ ... +N ... @@@``) hunk header.
_HUNK_HEADER_RE = re.compile(r"^(@{2,})\s+.*?\+(\d+)(?:,\d+)?\s+\1(?:\s|$)")

#: Full 40-hex (SHA-1) or 64-hex (SHA-256) git commit object ID.
_COMMIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}(?:[0-9a-fA-F]{24})?$")

#: Single-line PEM private-key header (multiline PEM blocks are scanned line-by-line in diffs).
_PEM_HEADER_RE = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")

#: Standalone W&B v1 API token prefix not yet in ``redaction_shapes.CREDENTIAL_SHAPES``.
_WANDB_V1_TOKEN_RE = re.compile(r"\b(wandb_v1_[A-Za-z0-9_\-]{20,})\b")

#: High-precision credential assignment in code/config (catches idioms such as
#: ``wandb_api_key = "..."``, ``wandb.login(key="...")``, ``secret_key: "..."``,
#: ``"WANDB_API_KEY": "..."``, ``os.environ["WANDB_API_KEY"] = "..."``,
#: ``access_token = "..."``, ``private_key = "..."``). Requires a >=16-char
#: non-whitespace quoted literal (or unquoted UPPER_CASE env-file style value).
_HIGH_PRECISION_ASSIGNMENT_RE = re.compile(r"""(?ix)
    (?:
        \b(?:
            (?:[a-z0-9_]+_)?(?:api_?key|secret_?key|access_?token|private_?key|
            auth_?token|bearer_?token|client_?secret|api_?secret|refresh_?token|
            signing_?key|encryption_?key|master_?key|session_?token|
            wandb_?(?:api_?)?key|openai_?(?:api_?)?key|anthropic_?(?:api_?)?key|
            aws_?secret_?(?:access_?)?key|github_?token|gitlab_?token)
            |
            wandb\.login\s*\([^)\n]*?\bkey
        )
        ['"]?(?:\s*\])?\s*[:=]\s*
        (?P<q>['"])(?P<val>[^'"\s]{16,})(?P=q)
    )
    """)

#: Upper-case shell/dotenv assignment without quotes, e.g.
#: ``export WANDB_API_KEY=a1b2c3d4...`` or ``WANDB_API_KEY=a1b2c3d4...``.
_UNQUOTED_ENV_ASSIGNMENT_RE = re.compile(r"""(?x)
    (?:^|[\s;])(?:export\s+)?
    [A-Z][A-Z0-9_]*_(?:API_KEY|SECRET_KEY|ACCESS_TOKEN|PRIVATE_KEY|AUTH_TOKEN|CLIENT_SECRET)
    =(?P<val>[^\s#'"`]{16,})
    """)

#: Known issuer-prefixed credential token patterns whose own spelling is strong
#: evidence regardless of assignment context.
_STRONG_VALUE_PREFIX_RE = re.compile(
    r"^(?:"
    r"AKIA[0-9A-Z]{16}|ASIA[0-9A-Z]{16}|"
    r"sk-ant-[A-Za-z0-9_\-]{12,}|sk-proj-[A-Za-z0-9_\-]{12,}|"
    r"sk-or-v1-[A-Za-z0-9_\-]{16,}|"
    r"gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
    r"glpat-[A-Za-z0-9_\-]{16,}|"
    r"xox[baprs]-[A-Za-z0-9\-]{16,}|"
    r"AIza[0-9A-Za-z_\-]{30,}|"
    r"wandb_v1_[A-Za-z0-9_\-]{20,}"
    r")$"
)

#: Environment-variable, GitHub Actions, shell parameter expansion, or template
#: expressions that are NOT hardcoded secrets (including ``${{secrets.FOO}}``
#: and ``${WANDB_API_KEY:-fallback_val}``).
_ENV_OR_TEMPLATE_VALUE_RE = re.compile(
    r"(?i)(?:"
    r"\$\{\{[^}]+\}\}"
    r"|\$\{[^}]+\}"
    r"|^\$[A-Za-z_][A-Za-z0-9_]*$"
    r"|^\{\{[^}]+\}\}$"
    r"|^\[\[[^\]]+\]\]$"
    r"|^<[^<>\s]{2,}>$"
    r"|%(?:[A-Za-z_][A-Za-z0-9_]*)%"
    r")"
)
_ENV_LOOKUP_LINE_RE = re.compile(
    r"(?i)\b(?:os\.environ(?:\.get)?|os\.getenv|process\.env|ENV\[|System\.getenv|getenv\s*\()"
)

#: Cloud resource identifiers, paths, URLs, and colon-delimited state keys that
#: are identifiers/configuration rather than secret values.
_RESOURCE_OR_PATH_LITERAL_RE = re.compile(
    r"(?i)^(?:"
    r"arn:aws[a-z-]*:[^\s]+|"
    r"projects/[^/\s]+/(?:secrets|locations|keys|serviceAccounts)/[^\s]+|"
    r"/(?:[^\s]+)|"
    r"\./[^\s]+|"
    r"\.\./[^\s]+|"
    r"https?://[^@\s]+|"
    r"application/[a-z0-9.+-]+|"
    r"[a-z0-9._-]+(?::[a-z0-9._-]+){1,}"
    r")$"
)

#: Plain English hyphen/underscore slugs (e.g. ``different-key``,
#: ``fixture_subscription_key``) containing only lowercase letters + separators.
_PLAIN_SLUG_RE = re.compile(r"^[a-z]+(?:[-_][a-z]+)+$")

#: Explicit placeholder/synthetic markers exempted on name-driven assignments.
_PLACEHOLDER_MARKERS = (
    "your_",
    "your-",
    "replace_",
    "replace-",
    "replace_me",
    "replaceme",
    "changeme",
    "change_me",
    "change-me",
    "placeholder",
    "example",
    "dummy",
    "fake",
    "fictional",
    "fixture",
    "synthetic",
    "test_key",
    "test-key",
    "test_token",
    "test-token",
    "test_secret",
    "test-secret",
    "sample_",
    "sample-",
    "mock_",
    "mock-",
    "redacted",
    "insert_",
    "put_your",
    "enter_your",
    "todo",
)

#: Repeated filler characters (``xxxx``, ``****``, ``0000``, ``....``).
_REPEATED_FILLER_RE = re.compile(r"^[xX*._0-9\-]+$")

#: Pure hex string >= 32 chars (e.g. 40-char W&B / SHA-1 style API keys).
_LONG_HEX_RE = re.compile(r"^[0-9a-fA-F]{32,}$")

#: Obvious sequential synthetic digit runs used in test fixtures (never applied
#: to strong issuer-prefixed shapes).
_SEQUENTIAL_TEST_RUNS = ("0123456789", "1234567890", "abcdefghij")


@dataclass(frozen=True)
class SecretFinding:
    """One secret finding to surface in a refusal — NEVER stores the raw value."""

    path: str
    line: int | None
    shape: str


@dataclass(frozen=True)
class _GitAction:
    """One parsed ``git commit`` or ``git push`` invocation with its repo target."""

    op: str  # "commit" or "push"
    repo_dir: str
    git_dir: str | None = None
    work_tree: str | None = None
    preceded_by_init: bool = False
    init_root: str | None = None
    commit_all: bool = False
    commit_paths: tuple[str, ...] = ()
    staged_by_earlier_add_all: bool = False
    staged_by_earlier_add_dot: bool = False
    staged_by_earlier_add_update: bool = False
    staged_by_earlier_add_force: bool = False
    staged_by_earlier_add_paths: tuple[str, ...] = ()
    push_refs: tuple[str, ...] = ()
    push_all: bool = False


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts: dict[str, int] = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def _is_repeated_filler(value: str) -> bool:
    if len(set(value.lower())) <= 3:
        return True
    if _REPEATED_FILLER_RE.match(value) and len(set(value.lower())) <= 4:
        return True
    if "xxx" in value.lower() or "***" in value:
        return True
    return False


def _is_placeholder_or_env_ref(value: str, line: str, *, strong_shape: bool = False) -> bool:
    """Return True when ``value`` is clearly a template, placeholder, or env ref."""
    stripped = value.strip().strip("\"'")
    if not stripped:
        return True
    if _ENV_OR_TEMPLATE_VALUE_RE.search(stripped):
        return True
    # Only exempt env-lookup lines when the matched value itself sits inside the
    # env-lookup key (e.g. ``os.environ["WANDB_API_KEY"]``), not when a real
    # hardcoded fallback sits alongside ``os.getenv("KEY", "sk-ant-real...")``.
    if not strong_shape and _ENV_LOOKUP_LINE_RE.search(line):
        if re.search(
            r"""(?:os\.environ(?:\.get)?|os\.getenv|ENV)\s*[\[(]\s*['"]"""
            + re.escape(stripped)
            + r"""['"]""",
            line,
        ):
            return True
    if _is_repeated_filler(stripped):
        return True
    lowered = stripped.lower()
    if strong_shape:
        # Strong issuer-prefixed tokens exempt only obvious template stubs
        # (``sk-ant-YOUR_KEY``, ``sk-ant-placeholder``, ``ghp_replace_me``).
        return any(
            marker in lowered
            for marker in ("your_", "your-", "replace_", "replace-", "placeholder", "changeme")
        )
    if _RESOURCE_OR_PATH_LITERAL_RE.match(stripped):
        return True
    if _PLAIN_SLUG_RE.match(stripped):
        return True
    if any(marker in lowered for marker in _PLACEHOLDER_MARKERS):
        return True
    if any(seq in lowered for seq in _SEQUENTIAL_TEST_RUNS):
        return True
    return False


def _looks_like_secret_literal(value: str) -> bool:
    """High-precision filter for quoted/env values on credential-named assignments."""
    if len(value) < 16:
        return False
    if _RESOURCE_OR_PATH_LITERAL_RE.match(value):
        return False
    if _PLAIN_SLUG_RE.match(value):
        return False
    if _is_repeated_filler(value):
        return False
    # Colon-delimited labels/URIs are rarely raw API keys (except base64/pem).
    if ":" in value and not value.endswith("="):
        return False
    if _LONG_HEX_RE.match(value) and _shannon_entropy(value) >= 2.8:
        return True
    has_lower = any(c.islower() for c in value)
    has_upper = any(c.isupper() for c in value)
    has_digit = any(c.isdigit() for c in value)
    has_symbol = any(not c.isalnum() for c in value)
    classes = sum((has_lower, has_upper, has_digit, has_symbol))
    entropy = _shannon_entropy(value)
    if has_digit and classes >= 2 and entropy >= 3.2:
        return True
    if len(value) >= 20 and has_lower and has_upper and entropy >= 3.5:
        return True
    return False


def is_secret_filename(path: str) -> bool:
    """Whether ``path`` names a credential or private-key file that must not be committed."""
    base = os.path.basename(path.strip()).lower()
    if not base:
        return False
    if any(base.endswith(suffix) for suffix in _SAFE_FILENAME_SUFFIXES):
        return False
    if base in _SECRET_EXACT_BASENAMES:
        return True
    if base.startswith(".env."):
        return True
    return any(fnmatch.fnmatchcase(base, pattern) for pattern in _SECRET_BASENAME_GLOBS)


def scan_line_for_secret_shapes(line: str, *, context: str = "") -> list[str]:
    """Return deduplicated secret shape names matched in ``line`` (never raw values).

    ``context`` is optional source text immediately before ``line``. The vendor
    keyword guard uses it to verify an open call across lines; without context the
    guard fails closed and only same-line calls can release.
    """
    if not line or not line.strip():
        return []
    shapes: dict[str, None] = {}

    if _PEM_HEADER_RE.search(line):
        shapes.setdefault("pem-private-key", None)

    for match in _WANDB_V1_TOKEN_RE.finditer(line):
        val = match.group(1)
        if not _is_placeholder_or_env_ref(val, line, strong_shape=True):
            shapes.setdefault("wandb-api-key", None)

    # Evaluate ONLY the high-precision allowlisted shapes from
    # ``redaction_shapes.CREDENTIAL_SHAPES`` so broad rules like
    # ``cookie-header`` or generic ``credential-assignment`` never fire on
    # ordinary source code and never mask issuer tokens before their own rule.
    if redaction_shapes.has_shape_anchor(line):
        for shape in _HIGH_PRECISION_SHAPES:
            vendor_context = (
                context if shape.label == "vendor-prefixed-token" and "=" in line else ""
            )
            haystack = vendor_context + line if vendor_context else line
            start = len(vendor_context)
            for match in shape.pattern.finditer(haystack, start):
                if match.start() >= start + len(line):
                    break
                if shape.guard is not None and not shape.guard(match):
                    continue
                value = redaction_shapes._hit_value(shape, match)
                if not value:
                    continue
                if redaction_shapes._reject_argument_shape_hit(shape.label, value, match):
                    continue
                if _is_placeholder_or_env_ref(value, line, strong_shape=True):
                    continue
                shapes.setdefault(shape.label, None)

    for regex in (_HIGH_PRECISION_ASSIGNMENT_RE, _UNQUOTED_ENV_ASSIGNMENT_RE):
        for match in regex.finditer(line):
            val = match.group("val")
            strong = bool(_STRONG_VALUE_PREFIX_RE.match(val))
            if _is_placeholder_or_env_ref(val, line, strong_shape=strong):
                continue
            if strong or _looks_like_secret_literal(val):
                shapes.setdefault("api-key-assignment", None)

    return list(shapes)


def _resolve_path(raw: str, base_cwd: str, home: str | None) -> str | None:
    """Resolve a shell path token against ``base_cwd``; return ``None`` if dynamic."""
    cleaned = _unquote(raw.strip())
    if not cleaned:
        return None
    if any(tok in cleaned for tok in ("$(", "`", "$")):
        if home is None:
            return None
        if cleaned == "$HOME" or cleaned.startswith("$HOME/"):
            cleaned = home + cleaned[len("$HOME") :]
        elif cleaned == "${HOME}" or cleaned.startswith("${HOME}/"):
            cleaned = home + cleaned[len("${HOME}") :]
        else:
            return None
    if cleaned == "~":
        if home is None:
            return None
        cleaned = home
    elif cleaned.startswith("~/"):
        if home is None:
            return None
        cleaned = os.path.join(home, cleaned[2:])
    if os.path.isabs(cleaned):
        return os.path.normpath(cleaned)
    return os.path.normpath(os.path.join(base_cwd, cleaned))


def _is_git_program(program: str) -> bool:
    return os.path.basename(program).lower() in ("git", "git.exe")


def _matching_init_dir(target_dir: str, init_dirs: set[str]) -> str | None:
    """Return the deepest pending ``git init`` root containing ``target_dir``."""
    if not init_dirs:
        return None
    norm_target = os.path.normpath(target_dir)
    best: str | None = None
    for root in init_dirs:
        try:
            if os.path.commonpath([root, norm_target]) == root:
                if best is None or len(root) > len(best):
                    best = root
        except ValueError:
            continue
    return best


@dataclass
class _Adds:
    """What ``git add`` calls run in one directory stage."""

    all: bool = False
    dot: bool = False
    update: bool = False
    force: bool = False
    paths: list[str] = field(default_factory=list)


@dataclass
class _Earlier:
    """What the parts of a command read so far did, for the commit after them.

    One for the whole command, shared by every shell in it: a commit takes what the
    index holds, whichever shell ran the ``git add``. What belongs to one shell, its
    directory above all, stays in :func:`_read_git_actions`.
    """

    #: The folder the command starts in.
    start: str
    #: Read every ``cd`` as lasting, see :func:`_extract_git_actions`.
    keeps_cd: bool = False
    #: Per action found: it and all before it ran in ``start``, so its folder is no guess.
    sure: list[bool] = field(default_factory=list)
    #: Where the script read last ended up.
    cwd: str = ""
    #: ``git init [dir]`` targets, whose ``.git`` may not exist on disk yet.
    init_dirs: set[str] = field(default_factory=set)
    #: By index (:meth:`index_of`), then by the directory ``git add`` ran in.
    adds: dict[str, dict[str, _Adds]] = field(default_factory=dict)
    _indexes: dict[str, str] = field(default_factory=dict)
    _staged: dict[tuple[str, str], _Adds] = field(default_factory=dict)
    _strayed: bool = False

    def found_in(self, folder: str) -> None:
        """Note that a commit or push was found in ``folder``."""
        self.sure.append(folder == self.start and not self._strayed)

    def init(self, folder: str) -> None:
        self._strayed = self._strayed or folder != self.start
        self.init_dirs.add(folder)
        self._indexes.clear()

    def init_root(self, folder: str) -> str | None:
        """The new repository ``folder`` is in, unless one of its own is nearer."""
        root = _matching_init_dir(folder, self.init_dirs)
        if root is None:
            return None
        marker = os.path.join(root, ".git")
        return root if self.index_of(folder, None) in (marker, os.path.realpath(marker)) else None

    def index_of(self, folder: str, git_dir: str | None) -> str:
        """The repository whose index git uses in ``folder``, found as git finds it."""
        if git_dir is not None:
            named = os.path.normpath(git_dir)
            return os.path.realpath(named) if os.path.exists(named) else named
        # Every folder passed is remembered: a command naming many folders below
        # one another would otherwise climb the same ones again for each.
        passed: list[str] = []
        start = at = os.path.normpath(folder)
        while at not in self._indexes:
            passed.append(at)
            marker, parent = os.path.join(at, ".git"), os.path.dirname(at)
            if os.path.isfile(marker) or is_git_dir(marker):
                self._indexes[at] = os.path.realpath(marker)
            elif at in self.init_dirs:
                self._indexes[at] = marker
            elif parent == at:
                self._indexes[at] = ""
            else:
                at = parent
        found = self._indexes[at]
        self._indexes.update(dict.fromkeys(passed, found))
        return found or start  # no repository yet: only the same folder is the same

    def add(self, index: str, folder: str) -> _Adds:
        """Where to note what one more ``git add`` run in ``folder`` stages."""
        self._strayed = self._strayed or folder != self.start
        self._staged.clear()
        return self.adds.setdefault(index, {}).setdefault(folder, _Adds())

    def staged(self, index: str, folder: str) -> _Adds:
        """Everything staged in ``index``, as a commit run in ``folder`` would name it."""
        known = self._staged.get((index, folder))
        if known is not None:
            return known
        found = self._staged[index, folder] = _Adds()
        for ran_in, adds in self.adds.get(index, {}).items():
            found.all = found.all or adds.all
            found.update = found.update or adds.update
            found.force = found.force or adds.force
            if ran_in == folder:
                found.dot = found.dot or adds.dot
                found.paths += adds.paths
                continue
            found.paths += [ran_in] if adds.dot else []
            # A ``:`` starts git's own notation, which is no path.
            found.paths += [
                path if path.startswith(":") else os.path.join(ran_in, path) for path in adds.paths
            ]
        return found


def _extract_git_actions(command: str, cwd: str, home: str | None) -> list[_GitAction]:
    """Extract all ``git commit`` / ``git push`` actions with their resolved repo dirs.

    An action outside the starting folder is listed for a second place when another
    reading puts it there. A ``cd`` in a condition may be skipped and one to a missing
    folder fails, so the text alone does not say where a command runs after them. The
    second reading takes every ``cd`` to last, even one in a subshell. Following child
    shells can then add a place to scan, but not take one away.
    """
    start = os.path.normpath(cwd)
    earlier = _Earlier(start)
    actions = _read_git_actions(command, start, home, earlier)
    if all(earlier.sure):
        return actions
    others = _read_git_actions(command, start, home, _Earlier(start, keeps_cd=True))
    return actions + [
        other
        for n, other in enumerate(others)
        if n >= len(actions) or not (earlier.sure[n] or other == actions[n])
    ]


def _read_git_actions(
    command: str,
    cwd: str,
    home: str | None,
    earlier: _Earlier,
    *,
    depth: int = 0,
    substituted: bool = False,
) -> list[_GitAction]:
    """One reading of a script. ``substituted`` marks the inside of ``$(…)``."""
    cur_dir = os.path.normpath(cwd)
    earlier.cwd = cur_dir
    if depth > _MAX_PEEL_DEPTH:
        return []
    actions: list[_GitAction] = []
    nested = NestedScripts(command, depth)
    for index, piece in enumerate(nested.pieces):
        if not earlier.keeps_cd:
            cur_dir = nested.starts_in(index, cur_dir)
        for body in nested.substitutions(index):
            actions += _read_git_actions(
                body, cur_dir, home, earlier, depth=depth + 1, substituted=True
            )
            if earlier.keeps_cd:
                cur_dir = earlier.cwd
        seg = bare_command(piece)
        if not seg:
            continue
        program, rest = _peel(seg)
        if not program:
            continue

        if program in ("cd", "pushd"):
            if earlier.keeps_cd and substituted and index == 0:
                continue  # ``out=$(cd new; git init …)``: right here if there is no ``new``
            tokens = _words(rest)
            target_tok: str | None = None
            for tok in tokens:
                u = _unquote(tok)
                if u == "--":
                    continue
                if u.startswith("-") and u != "-":
                    continue
                target_tok = tok
                break
            if target_tok is None:
                if home is not None:
                    cur_dir = os.path.normpath(home)
            elif _unquote(target_tok) != "-":
                resolved = _resolve_path(target_tok, cur_dir, home)
                if resolved is not None:
                    cur_dir = resolved
            continue

        if not _is_git_program(program):
            # A ``cd`` in ``eval`` lasts, but may not run: what follows is read from here.
            for script in nested.scripts(index, cur_dir):
                actions += _read_git_actions(script, cur_dir, home, earlier, depth=depth + 1)
            continue

        tokens = [_unquote(t) for t in _words(rest)]
        repo_dir = cur_dir
        git_dir: str | None = None
        work_tree: str | None = None
        idx = 0
        n = len(tokens)

        # Parse global git options preceding the subcommand.
        while idx < n:
            tok = tokens[idx]
            if not tok.startswith("-"):
                break
            if tok == "-C":
                if idx + 1 < n:
                    resolved = _resolve_path(tokens[idx + 1], repo_dir, home)
                    if resolved is not None:
                        repo_dir = resolved
                    idx += 2
                    continue
                idx += 1
                continue
            if tok.startswith("-C") and len(tok) > 2:
                resolved = _resolve_path(tok[2:], repo_dir, home)
                if resolved is not None:
                    repo_dir = resolved
                idx += 1
                continue
            if tok == "--git-dir" and idx + 1 < n:
                git_dir = _resolve_path(tokens[idx + 1], repo_dir, home)
                idx += 2
                continue
            if tok.startswith("--git-dir="):
                git_dir = _resolve_path(tok[len("--git-dir=") :], repo_dir, home)
                idx += 1
                continue
            if tok == "--work-tree" and idx + 1 < n:
                work_tree = _resolve_path(tokens[idx + 1], repo_dir, home)
                idx += 2
                continue
            if tok.startswith("--work-tree="):
                work_tree = _resolve_path(tok[len("--work-tree=") :], repo_dir, home)
                idx += 1
                continue
            if tok in _GIT_GLOBAL_VALUE_FLAGS:
                idx += 2
                continue
            idx += 1

        if idx >= n:
            continue
        subcmd = tokens[idx]
        sub_args = tokens[idx + 1 :]
        folder = work_tree or repo_dir

        if subcmd == "init":
            is_bare = False
            init_dir_arg: str | None = None
            after_dd = False
            j = 0
            while j < len(sub_args):
                arg = sub_args[j]
                if after_dd:
                    if init_dir_arg is None:
                        init_dir_arg = arg
                    j += 1
                    continue
                if arg == "--":
                    after_dd = True
                    j += 1
                    continue
                if arg == "--bare":
                    is_bare = True
                    j += 1
                    continue
                if arg in _GIT_INIT_VALUE_FLAGS:
                    j += 2
                    continue
                if arg.startswith("--"):
                    j += 1
                    continue
                if arg.startswith("-") and len(arg) > 1:
                    # Handle bundled short flags like ``-qb main <dir>`` where a
                    # trailing ``b`` (not an attached value like ``-bsub``)
                    # consumes the following branch-name token.
                    flags = arg[1:]
                    if "b" in flags and flags.index("b") == len(flags) - 1:
                        j += 2
                        continue
                    j += 1
                    continue
                if init_dir_arg is None:
                    init_dir_arg = arg
                j += 1
            if not is_bare:
                init_target = (
                    _resolve_path(init_dir_arg, repo_dir, home)
                    if init_dir_arg is not None
                    else (work_tree or repo_dir)
                )
                if init_target is not None:
                    earlier.init(os.path.normpath(init_target))
            continue

        if subcmd == "add":
            staged = earlier.add(earlier.index_of(repo_dir, git_dir), folder)
            after_dd = False
            for arg in sub_args:
                if after_dd:
                    staged.paths.append(arg)
                    continue
                if arg == "--":
                    after_dd = True
                    continue
                if arg in ("-A", "--all"):
                    # Even with a path, which names the wrong place when the folder
                    # here is a guess (an unread or skipped ``cd``).
                    staged.all = True
                elif arg in ("-u", "--update"):
                    staged.update = True
                elif arg in ("-f", "--force"):
                    staged.force = True
                elif arg.startswith("-"):
                    if not arg.startswith("--"):
                        short = arg[1:]
                        staged.all = staged.all or "A" in short
                        staged.update = staged.update or "u" in short
                        staged.force = staged.force or "f" in short
                elif arg in (".", "./"):
                    staged.dot = True
                else:
                    staged.paths.append(arg)
            continue

        if subcmd == "commit":
            commit_all = False
            commit_paths: list[str] = []
            after_dd = False
            j = 0
            while j < len(sub_args):
                arg = sub_args[j]
                if after_dd:
                    commit_paths.append(arg)
                    j += 1
                    continue
                if arg == "--":
                    after_dd = True
                    j += 1
                    continue
                if arg in ("-a", "--all"):
                    commit_all = True
                    j += 1
                    continue
                if arg in _GIT_COMMIT_VALUE_FLAGS:
                    j += 2
                    continue
                if arg.startswith("--"):
                    j += 1
                    continue
                if arg.startswith("-") and len(arg) > 1:
                    # Handle bundled short flags like ``-am "msg"``; optional-value
                    # flags ``-S`` and ``-u`` never consume the next token.
                    flags = arg[1:]
                    if "a" in flags:
                        commit_all = True
                    if flags[-1] in ("m", "F", "C", "c", "t"):
                        j += 2
                        continue
                    j += 1
                    continue
                commit_paths.append(arg)
                j += 1
            matched_init = earlier.init_root(folder)
            earlier.found_in(folder)
            staged = earlier.staged(earlier.index_of(repo_dir, git_dir), folder)
            actions.append(
                _GitAction(
                    op="commit",
                    repo_dir=repo_dir,
                    git_dir=git_dir,
                    work_tree=work_tree,
                    preceded_by_init=matched_init is not None,
                    init_root=matched_init,
                    commit_all=commit_all,
                    commit_paths=tuple(commit_paths),
                    staged_by_earlier_add_all=staged.all,
                    staged_by_earlier_add_dot=staged.dot,
                    staged_by_earlier_add_update=staged.update,
                    staged_by_earlier_add_force=staged.force,
                    staged_by_earlier_add_paths=tuple(staged.paths),
                )
            )
            continue

        if subcmd == "push":
            positionals: list[str] = []
            push_all = False
            j = 0
            while j < len(sub_args):
                arg = sub_args[j]
                if arg == "--":
                    positionals.extend(sub_args[j + 1 :])
                    break
                if arg in ("--all", "--mirror", "--branches"):
                    push_all = True
                    j += 1
                    continue
                if arg in _GIT_PUSH_VALUE_FLAGS:
                    j += 2
                    continue
                if arg.startswith("-"):
                    j += 1
                    continue
                positionals.append(arg)
                j += 1
            # Extract ALL non-delete local source refs from refspecs
            # (e.g. ``git push origin main leaky`` scans both ``main`` and ``leaky``).
            push_refs: list[str] = []
            for spec in positionals[1:]:
                src = spec.lstrip("+").split(":", 1)[0]
                if src:
                    push_refs.append(src)
            matched_init = earlier.init_root(folder)
            earlier.found_in(folder)
            actions.append(
                _GitAction(
                    op="push",
                    repo_dir=repo_dir,
                    git_dir=git_dir,
                    work_tree=work_tree,
                    preceded_by_init=matched_init is not None,
                    init_root=matched_init,
                    push_refs=tuple(push_refs),
                    push_all=push_all,
                )
            )

    earlier.cwd = cur_dir
    return actions


def _run_git(
    args: Sequence[str],
    *,
    cwd: str,
    git_dir: str | None = None,
    work_tree: str | None = None,
    env: Mapping[str, str] | None = None,
    timeout: float = GIT_SUBPROCESS_TIMEOUT_S,
    fail_on_truncation: bool = False,
    failures: list[int] | None = None,
    timed_out: list[bool] | None = None,
) -> bytes | None:
    """Run one stream-capped read-only git command.

    Raises :class:`_BusyGitRead` when the settings read timed out, and
    :class:`_Unscannable` when git cannot start or its settings cannot be
    switched off, so a refused read is never mistaken for an empty diff.
    Returns ``None`` on other errors and timeouts, marking a timeout in
    ``timed_out``. Scan callers use :func:`_run_git_or_busy_hold`, which
    retries a timed-out read once and then refuses with the busy hold.

    Uses ``-c core.quotePath=false -c diff.mnemonicPrefix=false -c
    diff.relative=false -c diff.noprefix=false`` so non-ASCII paths and diff
    prefixes parse predictably, and caps stdout reads at ``MAX_DIFF_BYTES + 1``
    bytes via ``Popen`` so giant binary diffs cannot exhaust memory. When
    ``fail_on_truncation`` is True, returns ``None`` if stdout exceeded
    ``MAX_DIFF_BYTES`` so security-sensitive set-exclusion callers never act on
    an incomplete result. ``failures`` collects the exit code when git itself
    reported an error, as opposed to a timeout. ``timed_out`` (when given)
    receives ``True`` when the read was cut short by the timeout, for callers
    that cannot treat ``None`` as a negative answer (a slow probe is not a
    repository fact).
    """
    if not os.path.isdir(cwd):
        return None
    try:
        start_in = git_reach(cwd, args)
        located = ["--git-dir", git_reach(git_dir)] if git_dir else []
        located += ["--work-tree", hostpath.reach(work_tree)] if work_tree else []
    except OSError:
        return None  # ``uncheckable_repository`` has rated the command for this
    cmd = [
        "-c",
        "core.quotePath=false",
        "-c",
        "diff.mnemonicPrefix=false",
        "-c",
        "diff.relative=false",
        "-c",
        "diff.noprefix=false",
        *located,
        *args,
    ]

    sub_env = dict(os.environ)
    if env:
        for key in ("PATH", "HOME", "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
            if key in env:
                sub_env[key] = env[key]
    sub_env["LC_ALL"] = "C"

    try:
        cmd, sub_env = git_launcher.prepare(
            cmd, cwd=cwd, base=sub_env, keep_location=True, timeout=timeout
        )
        proc = subprocess.Popen(
            cmd,
            cwd=start_in,
            env=sub_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
    except git_launcher.GitUnreadable as exc:
        if "timed out" in str(exc):
            raise _BusyGitRead(
                f"the git settings read for {cwd} timed out while the machine was busy "
                "(busy hold); this is not a repository setting",
                "Wait for the machine to be less busy, then re-issue the identical command "
                "once; Guard checks it afresh. Nothing in the repository needs to change.",
            ) from exc
        raise _Unscannable(
            f"{cwd} has git settings this check cannot switch off, so it cannot "
            "read the changes to scan",
            "Check the changes with `git status` and `git diff` there yourself, and "
            "remove the repository setting that names a program, then run the command again.",
        ) from exc
    except OSError as exc:
        raise _Unscannable(
            f"git could not be started to read the changes in {cwd}",
            "Check the changes with `git status` and `git diff` there yourself, then "
            "run the command again.",
        ) from exc

    chunks: list[bytes] = []
    cap = MAX_DIFF_BYTES + 1
    deadline = time.monotonic() + timeout
    stdout = proc.stdout
    assert stdout is not None
    unreadable: list[OSError] = []

    def _read() -> None:
        # Owns the pipe, closing included: closing it from the caller while a
        # read is blocked could hand that read a reused descriptor.
        total = 0
        try:
            with stdout:
                while total < cap and (chunk := os.read(stdout.fileno(), min(65536, cap - total))):
                    chunks.append(chunk)
                    total += len(chunk)
        except OSError as exc:
            unreadable.append(exc)

    # A thread, not ``selectors``: ``select`` accepts only sockets on Windows, so
    # registering a pipe raised, that read as "git failed", and every commit and
    # push there went unscanned. A blocking read behind a timed join works the
    # same on every host.
    reader = threading.Thread(target=_read, name="guard-git-read", daemon=True)
    reader.start()
    reader.join(timeout)
    if unreadable:
        proc.kill()
        proc.wait()
        raise _Unscannable(
            f"git's output could not be read in {cwd}",
            "Check the changes with `git status` and `git diff` there yourself, then "
            "run the command again.",
        ) from unreadable[0]
    if reader.is_alive():
        proc.kill()
        proc.wait()
        if timed_out is not None:
            timed_out.append(True)
        return None
    truncated = sum(map(len, chunks)) >= cap
    if truncated:
        proc.terminate()
        try:
            proc.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    else:
        try:
            proc.wait(timeout=max(0.05, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            if timed_out is not None:
                timed_out.append(True)
            return None

    if truncated and fail_on_truncation:
        return None
    if not truncated and proc.returncode != 0:
        if failures is not None:
            failures.append(proc.returncode)
        return None
    return b"".join(chunks)[:MAX_DIFF_BYTES]


class _Unscannable(Exception):
    """There is something to scan, but not without trusting the repository.

    Carries ``(why, what to do instead)``. Refusing is the only answer this check
    has besides passing, and a pass would mean "scanned and clean".
    """


class _BusyGitRead(_Unscannable):
    """A git read timed out while the machine was busy; a retry may succeed."""


def _run_git_or_busy_hold(
    args: Sequence[str],
    *,
    cwd: str,
    git_dir: str | None = None,
    work_tree: str | None = None,
    env: Mapping[str, str] | None = None,
    timeout: float = GIT_SUBPROCESS_TIMEOUT_S,
    fail_on_truncation: bool = False,
    failures: list[int] | None = None,
    busy: str = "the changes to scan could not be read",
) -> bytes | None:
    """Run one scan-time git read, retrying a timed-out read once.

    A read cut short by the timeout returns ``None``, the same result as a real
    git error, so callers cannot tell a busy machine from a negative answer.
    Treating a timeout as an error sent commit scans into whole-file fallbacks
    that re-flagged unchanged lines, or skipped the scan silently. Retry once;
    if the retry also times out, refuse with the transient ``(busy hold)``.
    Real git errors still return ``None`` so existing error fallbacks run.
    """
    for attempt in range(2):
        timed_out: list[bool] = []
        try:
            result = _run_git(
                args,
                cwd=cwd,
                git_dir=git_dir,
                work_tree=work_tree,
                env=env,
                timeout=timeout,
                fail_on_truncation=fail_on_truncation,
                failures=failures,
                timed_out=timed_out,
            )
        except _BusyGitRead:
            if attempt == 0:
                continue
            raise
        if not timed_out:
            return result
    raise _Unscannable(
        f"the git read for {cwd} timed out while the machine was busy " f"(busy hold); {busy}",
        "Wait for the machine to be less busy, then re-issue the identical command "
        "once; Guard checks it afresh. Nothing in the repository needs to change.",
    )


def _refuse_unnamed_bare(
    action: _GitAction, effective_cwd: str, env: Mapping[str, str] | None
) -> None:
    """Raise when git finds a repository here only because it is laid out as a bare one."""

    def found(*settings: str) -> bool:
        probe = _run_git_or_busy_hold(
            [*settings, "rev-parse", "--git-dir"],
            cwd=effective_cwd,
            git_dir=action.git_dir,
            work_tree=action.work_tree,
            env=env,
            busy="the repository layout could not be checked",
        )
        return probe is not None

    if not found() and found("-c", "safe.bareRepository=all"):
        raise _Unscannable(
            f"{effective_cwd} is laid out as a bare repository, which this check reads "
            "only when the command names it",
            f"Name it and run the command again: `git --git-dir=<path> {action.op} ...`.",
        )


def _refuse_missing_objects(
    action: _GitAction,
    effective_cwd: str,
    env: Mapping[str, str] | None,
    failures: Sequence[int],
) -> None:
    """Raise when a content read failed in a partial clone.

    This check does not download, so an object only the remote holds ends the read.
    """
    if failures and _run_git_or_busy_hold(
        ["config", "--get-regexp", r"^(extensions\.partialclone|remote\..*\.promisor)$"],
        cwd=effective_cwd,
        git_dir=action.git_dir,
        work_tree=action.work_tree,
        env=env,
        busy="the clone configuration could not be read",
    ):
        read = "git diff HEAD" if action.op == "commit" else "git log -p HEAD --not --remotes"
        raise _Unscannable(
            f"{effective_cwd} is a partial clone without some of the file versions to compare, "
            "and this check does not download",
            f"Fetch them by running `{read}` there, then run the command again.",
        )


def _parse_null_paths(raw: bytes | None) -> list[str] | None:
    """Decode NUL-delimited ``git diff -z --name-only`` output into paths."""
    if raw is None:
        return None
    return [path for path in raw.decode("utf-8", errors="replace").split("\x00") if path]


def _parse_null_name_status(raw: bytes | None) -> list[tuple[str, str]] | None:
    """Decode NUL-delimited ``git diff -z --name-status`` into ``(status, path)`` pairs."""
    if raw is None:
        return None
    if not raw:
        return []
    parts = raw.decode("utf-8", errors="replace").split("\x00")
    # Git terminates every record with NUL, leaving a single trailing empty token.
    if parts and parts[-1] == "":
        parts.pop()
    entries: list[tuple[str, str]] = []
    i = 0
    total_parts = len(parts)
    while i < total_parts:
        status = parts[i]
        i += 1
        if not status:
            continue
        if status[0] in ("R", "C"):
            # Rename/copy emits <status>\0<old>\0<new>\0; keep the destination path.
            if i + 1 >= total_parts:
                return None
            path = parts[i + 1]
            i += 2
        else:
            if i >= total_parts:
                return None
            path = parts[i]
            i += 1
        if path:
            entries.append((status, path))
    return entries


def _iter_added_diff_lines(diff_bytes: bytes) -> Iterator[tuple[str, int, str]]:
    """Yield ``(path, line_no, text)`` for newly added lines in unified or combined diffs.

    Handles both standard unified diffs (``diff --git``, ``@@ ... +N ... @@``,
    single ``+`` prefix) and git combined diffs (``diff --cc`` / ``diff --combined``,
    ``@@@ ... +N ... @@@``, N-char parent prefix where only ``"+" * N`` lines are
    genuinely new and absent from every parent).

    Tracks ``in_header`` / ``saw_diff_header`` so added body lines starting with
    ``"+++ "`` (for example indented lines in a 3-parent octopus combined diff)
    are never misparsed as file headers.
    """
    text = diff_bytes.decode("utf-8", errors="replace")
    cur_file = ""
    cur_line = 0
    diff_parents = 1
    in_header = True
    saw_diff_header = False

    for raw_line in text.splitlines():
        if raw_line.startswith(("diff --git ", "diff --cc ", "diff --combined ")):
            saw_diff_header = True
            in_header = True
            cur_file = ""
            cur_line = 0
            diff_parents = 1
            continue
        if in_header or (not saw_diff_header and diff_parents == 1):
            if raw_line.startswith("+++ "):
                target = raw_line[4:].strip()
                if target == "/dev/null":
                    cur_file = ""
                elif target.startswith("b/"):
                    cur_file = target[2:]
                else:
                    cur_file = target
                cur_line = 0
                diff_parents = 1
                in_header = False
                continue
            if raw_line.startswith("--- "):
                continue
        if raw_line.startswith("@@"):
            m = _HUNK_HEADER_RE.match(raw_line)
            if m is not None:
                diff_parents = len(m.group(1)) - 1
                cur_line = int(m.group(2))
                in_header = False
                continue
        if in_header or not cur_file:
            continue

        if diff_parents == 1:
            if raw_line.startswith("+"):
                line_no = cur_line if cur_line > 0 else 1
                yield (cur_file, line_no, raw_line[1:])
                if cur_line > 0:
                    cur_line += 1
            elif raw_line.startswith(" ") and cur_line > 0:
                cur_line += 1
        elif len(raw_line) >= diff_parents:
            prefix = raw_line[:diff_parents]
            if prefix == "+" * diff_parents:
                line_no = cur_line if cur_line > 0 else 1
                yield (cur_file, line_no, raw_line[diff_parents:])
                if cur_line > 0:
                    cur_line += 1
            elif "-" not in prefix and all(ch in (" ", "+") for ch in prefix):
                # Line is present in the merge result and inherited from at
                # least one parent; advance the result-file line counter.
                if cur_line > 0:
                    cur_line += 1


def _collect_added_diff_lines(diff_bytes: bytes) -> list[tuple[str, int, str]]:
    """Collect newly added ``(path, line_no, text)`` entries from unified or combined diffs."""
    return list(_iter_added_diff_lines(diff_bytes))


def _worktree_context_loader(
    action: _GitAction, effective_cwd: str, env: Mapping[str, str] | None
) -> Callable[[str, int], str | None]:
    """Stream final worktree lines before an added line, relative to repo top."""
    top: list[str | None] = []

    def load(rel_path: str, line_no: int) -> str | None:
        if line_no <= 1:
            return ""
        if not top:
            out = _run_git_or_busy_hold(
                ["rev-parse", "--show-toplevel"],
                cwd=effective_cwd,
                git_dir=action.git_dir,
                work_tree=action.work_tree,
                env=env,
            )
            top.append(out.decode("utf-8", errors="replace").strip() if out else None)
        root = top[0]
        if not root or hostpath.leads_out(os.path.join(root, rel_path)):
            return None
        full = hostpath.host_file(os.path.join(root, rel_path))
        try:
            if not full.is_file() or full.is_symlink():
                return None
            tail = ""
            seen = 0
            with full.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    seen += 1
                    if seen >= line_no:
                        break
                    tail = (tail + line)[-_SCAN_CONTEXT_CHARS:]
            return tail if seen >= line_no else None
        except OSError:
            return None

    return load


def _object_context_loader(
    action: _GitAction,
    effective_cwd: str,
    env: Mapping[str, str] | None,
    failures: list[int],
    object_spec: Callable[[str], str],
) -> Callable[[str, int], str | None]:
    """Lazily read a git object's lines before an added line."""
    cache: dict[str, list[str] | None] = {}

    def load(rel_path: str, line_no: int) -> str | None:
        if line_no <= 1:
            return ""
        if rel_path not in cache:
            raw = _run_git_or_busy_hold(
                ["show", object_spec(rel_path)],
                cwd=effective_cwd,
                git_dir=action.git_dir,
                work_tree=action.work_tree,
                env=env,
                failures=failures,
            )
            cache[rel_path] = (
                raw.decode("utf-8", errors="replace").splitlines() if raw is not None else None
            )
        lines = cache[rel_path]
        if lines is None or line_no > len(lines):
            return None
        prior = "\n".join(lines[: line_no - 1])
        if prior:
            prior += "\n"
        return prior[-_SCAN_CONTEXT_CHARS:]

    return load


def _index_context_loader(
    action: _GitAction,
    effective_cwd: str,
    env: Mapping[str, str] | None,
    failures: list[int],
) -> Callable[[str, int], str | None]:
    """Lazily read staged (index) file context for an added line."""
    return _object_context_loader(
        action, effective_cwd, env, failures, lambda rel_path: f":{rel_path}"
    )


def _commit_context_loader(
    action: _GitAction,
    effective_cwd: str,
    env: Mapping[str, str] | None,
    commit: str,
    failures: list[int],
) -> Callable[[str, int], str | None]:
    """Lazily read file context at the outgoing commit that contains an added line."""
    return _object_context_loader(
        action, effective_cwd, env, failures, lambda rel_path: f"{commit}:{rel_path}"
    )


def _scan_unified_diff(
    diff_bytes: bytes,
    findings: list[SecretFinding],
    *,
    context_loader: Callable[[str, int], str | None] | None = None,
) -> None:
    """Scan added lines in a unified or combined diff without exposing raw secret text."""
    seen: set[tuple[str, int | None, str]] = {(f.path, f.line, f.shape) for f in findings}
    for path, line_no, added_text in _iter_added_diff_lines(diff_bytes):
        context = ""
        if (
            context_loader is not None
            and "=" in added_text
            and redaction_shapes.has_shape_anchor(added_text)
        ):
            context = context_loader(path, line_no) or ""
        for shape in scan_line_for_secret_shapes(added_text, context=context):
            key = (path, line_no, shape)
            if key not in seen:
                seen.add(key)
                findings.append(SecretFinding(path=path, line=line_no, shape=shape))
                if len(findings) >= MAX_FINDINGS_REPORTED:
                    return


def _scan_filenames(name_bytes: bytes, findings: list[SecretFinding]) -> None:
    seen: set[tuple[str, int | None, str]] = {(f.path, f.line, f.shape) for f in findings}
    for raw in name_bytes.decode("utf-8", errors="replace").splitlines():
        rel = raw.strip()
        if not rel or not is_secret_filename(rel):
            continue
        key = (rel, None, "secret-file")
        if key not in seen:
            seen.add(key)
            findings.append(SecretFinding(path=rel, line=None, shape="secret-file"))
            if len(findings) >= MAX_FINDINGS_REPORTED:
                return


def _scan_worktree_file(
    base_dir: str, rel_path: str, findings: list[SecretFinding], *, budget: list[int]
) -> None:
    """Scan one untracked/explicitly targeted file on disk within ``budget[0]`` bytes."""
    seen: set[tuple[str, int | None, str]] = {(f.path, f.line, f.shape) for f in findings}
    display_path = rel_path.replace("\\", "/")
    if is_secret_filename(display_path):
        key = (display_path, None, "secret-file")
        if key not in seen:
            seen.add(key)
            findings.append(SecretFinding(path=display_path, line=None, shape="secret-file"))
            if len(findings) >= MAX_FINDINGS_REPORTED:
                return

    if budget[0] <= 0:
        return
    if hostpath.leads_out(os.path.join(base_dir, rel_path)):
        return
    full = hostpath.host_file(os.path.join(base_dir, rel_path))
    try:
        if not full.is_file() or full.is_symlink():
            return
        read_limit = min(_MAX_UNTRACKED_FILE_BYTES, budget[0])
        with full.open("rb") as fh:
            data = fh.read(read_limit)
    except OSError:
        return
    budget[0] -= len(data)
    if b"\x00" in data[:4096]:
        return  # Skip binary files.
    context = ""
    for line_no, line in enumerate(data.decode("utf-8", errors="replace").splitlines(), start=1):
        for shape in scan_line_for_secret_shapes(line, context=context):
            key = (display_path, line_no, shape)
            if key not in seen:
                seen.add(key)
                findings.append(SecretFinding(path=display_path, line=line_no, shape=shape))
                if len(findings) >= MAX_FINDINGS_REPORTED:
                    return
        context = (context + line + "\n")[-_SCAN_CONTEXT_CHARS:]


@dataclass(frozen=True)
class _GitignoreRule:
    """One compiled rule from a ``.gitignore`` file."""

    negated: bool
    dir_only: bool
    match_basename: bool
    regex: re.Pattern[str]


def _is_within_root(path: str, real_root: str) -> bool:
    """Return True when ``path`` resolves inside ``real_root``."""
    try:
        real_target = os.path.realpath(path)
        return os.path.commonpath([real_root, real_target]) == real_root
    except (OSError, ValueError):
        return False


def _gitignore_glob_to_regex(pattern: str) -> re.Pattern[str] | None:
    """Translate a ``.gitignore`` glob pattern into a full-match regex."""
    out: list[str] = ["^"]
    i = 0
    n = len(pattern)
    while i < n:
        ch = pattern[i]
        if ch == "\\" and i + 1 < n:
            out.append(re.escape(pattern[i + 1]))
            i += 2
            continue
        if ch == "*":
            if i + 1 < n and pattern[i + 1] == "*":
                if i + 2 < n and pattern[i + 2] == "/":
                    out.append("(?:.*/)?")
                    i += 3
                else:
                    out.append(".*")
                    i += 2
            else:
                out.append("[^/]*")
                i += 1
            continue
        if ch == "?":
            out.append("[^/]")
            i += 1
            continue
        if ch == "[":
            j = i + 1
            if j < n and pattern[j] in ("!", "^"):
                j += 1
            if j < n and pattern[j] == "]":
                j += 1
            while j < n and pattern[j] != "]":
                j += 1
            if j >= n:
                out.append(r"\[")
                i += 1
            else:
                inner = pattern[i + 1 : j]
                if inner.startswith("!"):
                    inner = "^" + inner[1:]
                inner = inner.replace("\\", r"\\")
                out.append(f"[{inner}]")
                i = j + 1
            continue
        out.append(re.escape(ch))
        i += 1
    out.append("$")
    try:
        return re.compile("".join(out))
    except re.error:
        return None


def _parse_gitignore_line(raw_line: str) -> _GitignoreRule | None:
    """Parse one ``.gitignore`` line into a :class:`_GitignoreRule`."""
    line = raw_line.rstrip("\r\n")
    # Strip trailing unescaped spaces per gitignore(5).
    while line.endswith(" ") and not line.endswith("\\ "):
        line = line[:-1]
    if not line or line.startswith("#"):
        return None

    negated = False
    if line.startswith("!"):
        negated = True
        line = line[1:]
    elif line.startswith(r"\#") or line.startswith(r"\!"):
        line = line[1:]

    if not line:
        return None

    dir_only = line.endswith("/")
    if dir_only:
        line = line.rstrip("/")
    if not line:
        return None

    anchored = line.startswith("/")
    if anchored:
        line = line.lstrip("/")
    if not line:
        return None
    if "/" in line:
        anchored = True

    regex = _gitignore_glob_to_regex(line)
    if regex is None:
        return None
    return _GitignoreRule(
        negated=negated,
        dir_only=dir_only,
        match_basename=not anchored,
        regex=regex,
    )


def _load_gitignore_rules(dir_path: str, real_root: str) -> list[_GitignoreRule]:
    """Load bounded ``.gitignore`` rules from ``dir_path`` if present and safe."""
    gi_path = os.path.join(dir_path, ".gitignore")
    try:
        if not os.path.isfile(gi_path) or os.path.islink(gi_path):
            return []
        if not _is_within_root(gi_path, real_root):
            return []
        with open(hostpath.reach(gi_path), "rb") as fh:
            raw = fh.read(_MAX_GITIGNORE_BYTES)
    except OSError:
        return []
    rules: list[_GitignoreRule] = []
    for line in raw.decode("utf-8", errors="replace").splitlines():
        parsed = _parse_gitignore_line(line)
        if parsed is not None:
            rules.append(parsed)
    return rules


def _collect_gitignore_layers(
    root_dir: str,
    rel_dir: str,
    real_root: str,
    cache: dict[str, list[_GitignoreRule]],
) -> list[tuple[str, list[_GitignoreRule]]]:
    """Collect ``(layer_rel_dir, rules)`` from ``root_dir`` down to ``rel_dir``."""
    prefixes: list[str] = [""]
    if rel_dir:
        parts = rel_dir.split("/")
        for i in range(1, len(parts) + 1):
            prefixes.append("/".join(parts[:i]))
    layers: list[tuple[str, list[_GitignoreRule]]] = []
    for prefix in prefixes:
        if prefix not in cache:
            disk_dir = root_dir if not prefix else os.path.join(root_dir, *prefix.split("/"))
            cache[prefix] = _load_gitignore_rules(disk_dir, real_root)
        if cache[prefix]:
            layers.append((prefix, cache[prefix]))
    return layers


def _is_gitignored(
    rel_posix: str,
    *,
    is_dir: bool,
    rule_layers: Sequence[tuple[str, Sequence[_GitignoreRule]]],
) -> bool:
    """Evaluate layered ``.gitignore`` rules on ``rel_posix`` (last match wins)."""
    ignored = False
    for layer_prefix, rules in rule_layers:
        if not layer_prefix:
            local_rel = rel_posix
        elif rel_posix.startswith(layer_prefix + "/"):
            local_rel = rel_posix[len(layer_prefix) + 1 :]
        else:
            continue
        if not local_rel:
            continue
        basename = local_rel.rsplit("/", 1)[-1]
        for rule in rules:
            if rule.dir_only and not is_dir:
                continue
            target = basename if rule.match_basename else local_rel
            if rule.regex.match(target):
                ignored = not rule.negated
    return ignored


def _is_path_or_ancestor_gitignored(
    root_dir: str,
    rel_posix: str,
    *,
    is_dir: bool,
    real_root: str,
    cache: dict[str, list[_GitignoreRule]],
) -> bool:
    """Check whether ``rel_posix`` or any of its parent directories is ignored."""
    parts = [p for p in rel_posix.split("/") if p]
    if not parts:
        return False
    # Check each parent directory prefix first (git never re-includes inside an ignored dir).
    for i in range(1, len(parts)):
        parent_rel = "/".join(parts[:i])
        parent_dir = "/".join(parts[: i - 1])
        layers = _collect_gitignore_layers(root_dir, parent_dir, real_root, cache)
        if _is_gitignored(parent_rel, is_dir=True, rule_layers=layers):
            return True
    file_dir = "/".join(parts[:-1])
    layers = _collect_gitignore_layers(root_dir, file_dir, real_root, cache)
    return _is_gitignored(rel_posix, is_dir=is_dir, rule_layers=layers)


def _has_symlink_component_below(base_dir: str, target_path: str) -> bool:
    """Return True if any path segment strictly below ``base_dir`` is a symlink."""
    norm_base = os.path.normpath(base_dir)
    norm_target = os.path.normpath(target_path)
    try:
        rel = os.path.relpath(norm_target, norm_base)
    except ValueError:
        return False
    if rel == "." or rel == ".." or rel.startswith(".." + os.sep):
        return False
    cur = norm_base
    for part in rel.split(os.sep):
        cur = os.path.join(cur, part)
        if os.path.islink(cur):
            return True
    return False


def _resolve_walk_start(root_dir: str, real_root: str, start_dir: str | None) -> str | None:
    """Resolve ``start_dir`` canonically under ``real_root`` without traversing child symlinks.

    Allows ``root_dir`` itself to be a symlinked repo directory (canonicalized to
    ``real_root``), while rejecting any symlinked child directory or path that
    escapes ``real_root``.
    """
    if start_dir is None:
        return real_root
    norm_root = os.path.normpath(root_dir)
    norm_start = os.path.normpath(start_dir)
    if norm_start == norm_root or norm_start == real_root:
        return real_root
    if os.path.islink(norm_start):
        return None
    if _has_symlink_component_below(norm_root, norm_start) or _has_symlink_component_below(
        real_root, norm_start
    ):
        return None
    real_start = os.path.realpath(norm_start)
    if not _is_within_root(real_start, real_root):
        return None
    return real_start


def _walk_uninitialized_worktree(
    root_dir: str,
    *,
    start_dir: str | None = None,
    respect_gitignore: bool = True,
    limit: int = _MAX_UNTRACKED_FILES,
) -> list[str]:
    """Pure-Python bounded walk of a worktree before ``.git`` exists.

    Respects root and nested ``.gitignore`` globs (including rules matching
    ``start_dir`` or its ancestors under ``root_dir``) unless
    ``respect_gitignore`` is False (``git add -f``), skips heavy/internal
    directories (``_UNINIT_SKIP_WALK_DIRS``), never traverses symlinked child
    directories, and skips any symlink resolving outside ``root_dir``.
    Canonicalizes a symlinked ``root_dir`` so repos accessed via a symlinked
    workspace path still scan cleanly. Returns up to ``limit`` POSIX-style paths
    relative to ``root_dir``.
    """
    if limit <= 0 or not os.path.isdir(root_dir):
        return []
    real_root = os.path.realpath(root_dir)
    if not os.path.isdir(real_root):
        return []
    walk_root = _resolve_walk_start(root_dir, real_root, start_dir)
    if walk_root is None or not os.path.isdir(walk_root):
        return []

    try:
        raw_start_rel = os.path.relpath(walk_root, real_root)
    except ValueError:
        return []
    if raw_start_rel == ".." or raw_start_rel.startswith(".." + os.sep):
        return []
    start_rel = "" if raw_start_rel == "." else raw_start_rel.replace("\\", "/")

    gi_cache: dict[str, list[_GitignoreRule]] = {}
    if start_rel:
        if any(part in _UNINIT_SKIP_WALK_DIRS for part in start_rel.split("/")):
            return []
        if respect_gitignore and _is_path_or_ancestor_gitignored(
            real_root,
            start_rel,
            is_dir=True,
            real_root=real_root,
            cache=gi_cache,
        ):
            return []

    out: list[str] = []

    for dirpath, dirnames, filenames in os.walk(walk_root, topdown=True, followlinks=False):
        try:
            raw_rel_dir = os.path.relpath(dirpath, real_root)
        except ValueError:
            dirnames[:] = []
            continue
        if raw_rel_dir == ".." or raw_rel_dir.startswith(".." + os.sep):
            dirnames[:] = []
            continue
        rel_dir = "" if raw_rel_dir == "." else raw_rel_dir.replace("\\", "/")
        layers = (
            _collect_gitignore_layers(real_root, rel_dir, real_root, gi_cache)
            if respect_gitignore
            else ()
        )

        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            if dname in _UNINIT_SKIP_WALK_DIRS:
                continue
            dpath = os.path.join(dirpath, dname)
            if os.path.islink(dpath):
                continue
            child_rel = f"{rel_dir}/{dname}" if rel_dir else dname
            if respect_gitignore and _is_gitignored(child_rel, is_dir=True, rule_layers=layers):
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            fpath = os.path.join(dirpath, fname)
            if os.path.islink(fpath) and not _is_within_root(fpath, real_root):
                continue
            file_rel = f"{rel_dir}/{fname}" if rel_dir else fname
            if respect_gitignore and _is_gitignored(file_rel, is_dir=False, rule_layers=layers):
                continue
            out.append(file_rel)
            if len(out) >= limit:
                return out

    return out


def _expand_uninitialized_pathspec(
    root_dir: str,
    base_dir: str,
    raw_spec: str,
    *,
    real_root: str,
    respect_gitignore: bool,
    limit: int,
    gi_cache: dict[str, list[_GitignoreRule]],
) -> list[str]:
    """Expand one file, directory, or glob operand inside an uninitialized worktree."""
    spec = raw_spec.strip()
    if not spec or spec.startswith("-") or limit <= 0:
        return []
    if hostpath.leads_out(os.path.join(base_dir, spec)):
        return []
    has_glob = any(ch in spec for ch in ("*", "?", "["))
    candidates: list[Path] = []
    if has_glob:
        pattern = spec if os.path.isabs(spec) else os.path.join(base_dir, spec)
        for matched in sorted(hostpath.glob(pattern, recursive=True))[:limit]:
            candidates.append(hostpath.host_file(matched))
    else:
        target = hostpath.host_file(os.path.join(base_dir, spec))
        if target.exists() or target.is_symlink():
            candidates.append(target)

    norm_root = os.path.normpath(root_dir)
    out: list[str] = []
    for cand in candidates:
        if len(out) >= limit:
            break
        cand_str = str(cand)
        is_root_cand = os.path.normpath(cand_str) in (norm_root, real_root)
        if not is_root_cand and cand.is_symlink() and not _is_within_root(cand_str, real_root):
            continue
        if cand.is_dir():
            if (not is_root_cand and cand.is_symlink()) or not _is_within_root(cand_str, real_root):
                continue
            out.extend(
                _walk_uninitialized_worktree(
                    root_dir,
                    start_dir=cand_str,
                    respect_gitignore=respect_gitignore,
                    limit=limit - len(out),
                )
            )
            continue
        if cand.is_file():
            parent_dir = os.path.dirname(cand_str)
            if _has_symlink_component_below(norm_root, parent_dir) or _has_symlink_component_below(
                real_root, parent_dir
            ):
                continue
            real_parent = os.path.realpath(parent_dir)
            if not _is_within_root(real_parent, real_root):
                continue
            cand_canonical = os.path.join(real_parent, os.path.basename(cand_str))
            if not _is_within_root(cand_canonical, real_root):
                continue
            try:
                raw_rel = os.path.relpath(cand_canonical, real_root)
            except ValueError:
                continue
            if raw_rel == ".." or raw_rel.startswith(".." + os.sep):
                continue
            rel_posix = raw_rel.replace("\\", "/")
            if respect_gitignore and _is_path_or_ancestor_gitignored(
                real_root,
                rel_posix,
                is_dir=False,
                real_root=real_root,
                cache=gi_cache,
            ):
                continue
            out.append(rel_posix)
    return out


def _scan_uninitialized_commit_action(
    action: _GitAction, effective_cwd: str
) -> list[SecretFinding]:
    """Scan candidate files for a commit whose ``.git`` repo does not exist yet."""
    if not os.path.isdir(effective_cwd):
        return []
    findings: list[SecretFinding] = []
    budget = [MAX_DIFF_BYTES]
    root_dir = (
        action.init_root
        if (action.init_root and os.path.isdir(action.init_root))
        else effective_cwd
    )
    real_root = os.path.realpath(root_dir)
    respect_gitignore = not action.staged_by_earlier_add_force
    explicit_specs = (*action.staged_by_earlier_add_paths, *action.commit_paths)

    walk_whole = (
        action.staged_by_earlier_add_all
        or action.staged_by_earlier_add_dot
        or (action.preceded_by_init and not explicit_specs)
    )
    scanned_rel: set[str] = set()
    if walk_whole:
        walk_start = (
            root_dir
            if (action.staged_by_earlier_add_all or not action.staged_by_earlier_add_dot)
            else effective_cwd
        )
        for rel in _walk_uninitialized_worktree(
            root_dir,
            start_dir=walk_start,
            respect_gitignore=respect_gitignore,
            limit=_MAX_UNTRACKED_FILES,
        ):
            scanned_rel.add(rel)
            _scan_worktree_file(real_root, rel, findings, budget=budget)
            if len(findings) >= MAX_FINDINGS_REPORTED:
                return findings

    if explicit_specs and len(findings) < MAX_FINDINGS_REPORTED:
        gi_cache: dict[str, list[_GitignoreRule]] = {}
        for spec in explicit_specs:
            remaining = _MAX_UNTRACKED_FILES - len(scanned_rel)
            if remaining <= 0:
                break
            for rel in _expand_uninitialized_pathspec(
                root_dir,
                effective_cwd,
                spec,
                real_root=real_root,
                respect_gitignore=respect_gitignore,
                limit=remaining,
                gi_cache=gi_cache,
            ):
                if rel in scanned_rel:
                    continue
                scanned_rel.add(rel)
                _scan_worktree_file(real_root, rel, findings, budget=budget)
                if len(findings) >= MAX_FINDINGS_REPORTED:
                    return findings

    return findings


def _expand_pathspec_targets(
    base_dir: str,
    raw_spec: str,
    *,
    action: _GitAction,
    env: Mapping[str, str] | None,
    limit: int,
) -> list[str]:
    """Expand one file, directory, or glob operand relative to ``base_dir``."""
    spec = raw_spec.strip()
    if not spec or spec.startswith("-"):
        return []
    if hostpath.leads_out(os.path.join(base_dir, spec)):
        return []
    has_glob = any(ch in spec for ch in ("*", "?", "["))
    candidates: list[Path] = []
    if has_glob:
        pattern = spec if os.path.isabs(spec) else os.path.join(base_dir, spec)
        for matched in sorted(hostpath.glob(pattern, recursive=True))[:limit]:
            candidates.append(hostpath.host_file(matched))
    else:
        target = hostpath.host_file(os.path.join(base_dir, spec))
        if target.exists():
            candidates.append(target)

    out: list[str] = []
    for cand in candidates:
        if len(out) >= limit:
            break
        if cand.is_symlink():
            continue
        if cand.is_file():
            try:
                rel = os.path.relpath(str(cand), base_dir)
            except ValueError:
                rel = str(cand)
            out.append(rel)
            continue
        if cand.is_dir():
            # Respect ``.gitignore`` when ``git add <dir>`` did NOT pass ``-f``
            # by querying git for untracked + modified files under that dir,
            # falling back to a bounded walk when ``-f`` was passed.
            if not action.staged_by_earlier_add_force:
                rel_dir = os.path.relpath(str(cand), base_dir)
                listed = _run_git_or_busy_hold(
                    ["ls-files", "--others", "--modified", "--exclude-standard", "--", rel_dir],
                    cwd=base_dir,
                    git_dir=action.git_dir,
                    work_tree=action.work_tree,
                    env=env,
                )
                if listed is not None:
                    for line in listed.decode("utf-8", errors="replace").splitlines():
                        item = line.strip()
                        if item:
                            out.append(item)
                            if len(out) >= limit:
                                break
                    continue
                # No git repo available to expand `.gitignore`: fall back to
                # our pure-Python `.gitignore`-aware walk.
                out.extend(
                    _walk_uninitialized_worktree(
                        base_dir,
                        start_dir=str(cand),
                        respect_gitignore=True,
                        limit=limit - len(out),
                    )
                )
                continue
            for root_dir, dirnames, filenames in os.walk(cand):
                dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_WALK_DIRS)
                for fname in sorted(filenames):
                    fpath = Path(root_dir) / fname
                    if fpath.is_symlink():
                        continue
                    try:
                        out.append(os.path.relpath(str(fpath), base_dir))
                    except ValueError:
                        out.append(str(fpath))
                    if len(out) >= limit:
                        break
                if len(out) >= limit:
                    break
    return out


def _is_uninitialized_init_target(action: _GitAction, effective_cwd: str) -> bool:
    """Return True when ``git init`` preceded this action and ``.git`` does not yet exist."""
    if not action.preceded_by_init:
        return False
    if action.git_dir is not None:
        return not os.path.exists(action.git_dir)
    return not os.path.exists(os.path.join(action.init_root or effective_cwd, ".git"))


def _read_remote_merge_parents(
    action: _GitAction,
    effective_cwd: str,
    env: Mapping[str, str] | None,
) -> list[str]:
    """Return merge parent commit SHAs from ``MERGE_HEAD`` already reachable from ``--remotes``.

    During ``git merge origin/main``, ``MERGE_HEAD`` names the upstream commit(s)
    being merged into ``HEAD``. Every candidate SHA is first verified to be a
    commit object (``<sha>^{commit}``) so non-commit SHAs (trees/blobs/missing
    objects) fail closed. Reachability from ``refs/remotes/`` is then checked in
    three fast-path tiers (all fail-closed on errors/timeouts):

    1. Ancestor of ``refs/remotes/origin/HEAD`` (fast single-ref graph check).
    2. Exact match against remote-tracking tips via ``for-each-ref refs/remotes/``
       (zero graph walk, fetched lazily once per call).
    3. Full ``rev-list --max-count=1 <sha>^{commit} --not --remotes`` fallback
       with an extended timeout for older non-tip commits on non-default remotes.
    """
    mh_out = _run_git_or_busy_hold(
        ["rev-parse", "--git-path", "MERGE_HEAD"],
        cwd=effective_cwd,
        git_dir=action.git_dir,
        work_tree=action.work_tree,
        env=env,
    )
    if not mh_out:
        return []
    mh_rel = mh_out.decode("utf-8", errors="replace").strip()
    if not mh_rel:
        return []
    mh_path = mh_rel if os.path.isabs(mh_rel) else os.path.join(effective_cwd, mh_rel)
    try:
        with open(hostpath.reach(mh_path), encoding="utf-8", errors="replace") as fh:
            raw_lines = fh.read(_REMOTE_MERGE_MAX_PARENTS * 128).splitlines()[
                :_REMOTE_MERGE_MAX_PARENTS
            ]
    except OSError:
        return []

    remote_parents: list[str] = []
    seen: set[str] = set()
    remote_tips: set[str] | None = None
    remote_tips_loaded = False
    rev_list_timeout = max(GIT_SUBPROCESS_TIMEOUT_S * 3, 10.0)

    for line in raw_lines:
        sha = line.strip()
        if not _COMMIT_SHA_RE.match(sha):
            continue
        # Strictly verify the candidate resolves to a commit object before any
        # reachability check: ``git rev-list <tree_sha> --not --remotes`` exits
        # 0 with empty stdout on non-commit objects, which would otherwise look
        # falsely remote-reachable.
        commit_out = _run_git_or_busy_hold(
            ["rev-parse", "--verify", "--quiet", f"{sha}^{{commit}}"],
            cwd=effective_cwd,
            git_dir=action.git_dir,
            work_tree=action.work_tree,
            env=env,
        )
        if not commit_out:
            continue
        verified_sha = commit_out.decode("utf-8", errors="replace").strip()
        if not _COMMIT_SHA_RE.match(verified_sha) or verified_sha in seen:
            continue
        seen.add(verified_sha)
        commit_ref = f"{verified_sha}^{{commit}}"

        # Tier 1: fast ancestor check against default remote HEAD.
        if (
            _run_git_or_busy_hold(
                ["merge-base", "--is-ancestor", commit_ref, "refs/remotes/origin/HEAD"],
                cwd=effective_cwd,
                git_dir=action.git_dir,
                work_tree=action.work_tree,
                env=env,
            )
            is not None
        ):
            remote_parents.append(verified_sha)
            continue

        # Tier 2: zero-walk tip membership across all remote-tracking refs
        # (loaded lazily at most once per call; fail closed on truncation).
        if not remote_tips_loaded:
            remote_tips_loaded = True
            tips_out = _run_git_or_busy_hold(
                ["for-each-ref", "--format=%(objectname)", "refs/remotes/"],
                cwd=effective_cwd,
                git_dir=action.git_dir,
                work_tree=action.work_tree,
                env=env,
                fail_on_truncation=True,
            )
            if tips_out is not None:
                remote_tips = {
                    tip.strip().lower()
                    for tip in tips_out.decode("utf-8", errors="replace").splitlines()
                    if tip.strip()
                }
        if remote_tips is not None:
            if verified_sha.lower() in remote_tips:
                remote_parents.append(verified_sha)
                continue
            if not remote_tips:
                # Repo has zero remote-tracking refs; nothing can be remote.
                continue

        # Tier 3: fallback graph walk for older non-tip commits on non-default
        # remote branches, with an extended timeout for large ref sets.
        unpushed = _run_git_or_busy_hold(
            ["rev-list", "--max-count=1", commit_ref, "--not", "--remotes"],
            cwd=effective_cwd,
            git_dir=action.git_dir,
            work_tree=action.work_tree,
            env=env,
            timeout=rev_list_timeout,
        )
        if unpushed is not None and not unpushed.strip():
            remote_parents.append(verified_sha)
    return remote_parents


def _scan_staged_remote_merge(
    action: _GitAction,
    effective_cwd: str,
    env: Mapping[str, str] | None,
    remote_merge_parents: Sequence[str],
    findings: list[SecretFinding],
) -> bool:
    """Scan staged merge changes excluding files/lines already verbatim in remote parents.

    Returns ``True`` when the remote-merge-aware scan completed (with or without
    findings), or ``False`` if a required git query failed or truncated so the
    caller falls back fail-safely to the full ``HEAD`` staged scan.
    """
    # Include ``T`` (typechange) so replacing a tracked symlink (e.g. ``.env``
    # or ``link.py``) with a regular file is never silently skipped.
    staged_vs_head = _parse_null_paths(
        _run_git_or_busy_hold(
            ["diff", "--cached", "--no-renames", "--name-only", "--diff-filter=ACMRT", "-z"],
            cwd=effective_cwd,
            git_dir=action.git_dir,
            work_tree=action.work_tree,
            env=env,
            fail_on_truncation=True,
        )
    )
    if staged_vs_head is None:
        return False

    added_or_typechanged_sets: list[set[str]] = []
    changed_sets: list[set[str]] = []
    for parent in remote_merge_parents:
        status_vs_p = _parse_null_name_status(
            _run_git_or_busy_hold(
                [
                    "diff",
                    "--cached",
                    "--no-renames",
                    "--name-status",
                    "--diff-filter=ACMRT",
                    "-z",
                    parent,
                ],
                cwd=effective_cwd,
                git_dir=action.git_dir,
                work_tree=action.work_tree,
                env=env,
                fail_on_truncation=True,
            )
        )
        if status_vs_p is None:
            return False
        added_or_typechanged_sets.append(
            {path for status, path in status_vs_p if status[:1] in ("A", "T", "R", "C")}
        )
        changed_sets.append({path for _, path in status_vs_p})

    # 1a. Filenames: catch brand-new secret files, renames into secret names
    #     (``foo -> .env`` via ``--no-renames``), and symlink->regular-file
    #     typechanges (``T``) without re-flagging filenames already tracked
    #     unchanged in a remote merge parent.
    new_filenames = [
        path for path in staged_vs_head if all(path in s for s in added_or_typechanged_sets)
    ]
    if new_filenames:
        _scan_filenames("\n".join(new_filenames).encode("utf-8"), findings)
    if len(findings) >= MAX_FINDINGS_REPORTED:
        return True

    # 1b. Diff lines: only scan files whose staged content differs from HEAD AND
    #     every remote merge parent, intersecting added ``(path, line_no)`` keys
    #     so lines inherited verbatim (even line-shifted) from remote parents do
    #     not false-positive while brand-new merge-resolution lines do.
    candidate_paths = [path for path in staged_vs_head if all(path in s for s in changed_sets)]
    if not candidate_paths:
        return True

    seen: set[tuple[str, int | None, str]] = {(f.path, f.line, f.shape) for f in findings}
    for offset in range(0, len(candidate_paths), _REMOTE_MERGE_DIFF_CHUNK_SIZE):
        if len(findings) >= MAX_FINDINGS_REPORTED:
            break
        chunk = candidate_paths[offset : offset + _REMOTE_MERGE_DIFF_CHUNK_SIZE]
        # ``:(top,literal)`` keeps repo-root-relative paths from ``--name-only``
        # valid when ``effective_cwd`` is a subdirectory and disables globbing.
        pathspecs = [f":(top,literal){path}" for path in chunk]
        head_diff = _run_git_or_busy_hold(
            [
                "diff",
                "--cached",
                "--unified=0",
                "--no-color",
                "--no-ext-diff",
                "--no-renames",
                "--",
                *pathspecs,
            ],
            cwd=effective_cwd,
            git_dir=action.git_dir,
            work_tree=action.work_tree,
            env=env,
            fail_on_truncation=True,
        )
        if head_diff is None:
            # Fail safe to the full HEAD staged scan on error or truncation.
            return False
        if not head_diff:
            continue
        # Filter to lines matching at least one secret shape before querying
        # remote parents: set intersection commutes with predicate filtering,
        # so clean conflict-resolved files skip parent ``diff`` calls entirely
        # and large non-secret files cannot crowd out smaller files in ``p_diff``.
        suspicious: list[tuple[str, int, tuple[str, ...]]] = []
        for path, line_no, added_text in _iter_added_diff_lines(head_diff):
            shapes = tuple(scan_line_for_secret_shapes(added_text))
            if shapes:
                suspicious.append((path, line_no, shapes))
        if not suspicious:
            continue
        for parent in remote_merge_parents:
            surviving_paths = list(dict.fromkeys(path for path, _, _ in suspicious))
            p_pathspecs = [f":(top,literal){path}" for path in surviving_paths]
            p_diff = _run_git_or_busy_hold(
                [
                    "diff",
                    "--cached",
                    "--unified=0",
                    "--no-color",
                    "--no-ext-diff",
                    "--no-renames",
                    parent,
                    "--",
                    *p_pathspecs,
                ],
                cwd=effective_cwd,
                git_dir=action.git_dir,
                work_tree=action.work_tree,
                env=env,
                fail_on_truncation=True,
            )
            if p_diff is not None:
                p_added_keys = {
                    (path, line_no) for path, line_no, _ in _collect_added_diff_lines(p_diff)
                }
            elif len(surviving_paths) == 1:
                # Single-file parent diff failed or truncated (> MAX_DIFF_BYTES):
                # fail safe by keeping all suspicious lines for this file.
                continue
            else:
                # Multi-file parent diff failed or truncated (e.g. one large
                # branch file crowding out later files in the chunk): isolate
                # per-file so a big diff never drops secrets in smaller files.
                p_added_keys = set()
                for path in surviving_paths:
                    single_diff = _run_git_or_busy_hold(
                        [
                            "diff",
                            "--cached",
                            "--unified=0",
                            "--no-color",
                            "--no-ext-diff",
                            "--no-renames",
                            parent,
                            "--",
                            f":(top,literal){path}",
                        ],
                        cwd=effective_cwd,
                        git_dir=action.git_dir,
                        work_tree=action.work_tree,
                        env=env,
                        fail_on_truncation=True,
                    )
                    if single_diff is not None:
                        for p_path, line_no, _ in _collect_added_diff_lines(single_diff):
                            p_added_keys.add((p_path, line_no))
                    else:
                        # Single file still exceeded MAX_DIFF_BYTES or failed:
                        # fail safe by keeping every suspicious line for it.
                        for h_path, line_no, _ in suspicious:
                            if h_path == path:
                                p_added_keys.add((h_path, line_no))
            suspicious = [entry for entry in suspicious if (entry[0], entry[1]) in p_added_keys]
            if not suspicious:
                break

        for path, line_no, shapes in suspicious:
            for shape in shapes:
                key = (path, line_no, shape)
                if key not in seen:
                    seen.add(key)
                    findings.append(SecretFinding(path=path, line=line_no, shape=shape))
                    if len(findings) >= MAX_FINDINGS_REPORTED:
                        return True
    return True


def _scan_commit_action(action: _GitAction, env: Mapping[str, str] | None) -> list[SecretFinding]:
    findings: list[SecretFinding] = []
    effective_cwd = (
        action.work_tree
        if (action.work_tree and os.path.isdir(action.work_tree))
        else action.repo_dir
    )

    has_same_cmd_targets = bool(
        action.commit_all
        or action.commit_paths
        or action.staged_by_earlier_add_all
        or action.staged_by_earlier_add_dot
        or action.staged_by_earlier_add_update
        or action.staged_by_earlier_add_paths
    )
    # When ``git init`` appears earlier in the same compound command and the
    # target directory has no ``.git`` yet, scan it directly rather than letting
    # ``git`` walk up into an unrelated ancestor repository.
    if _is_uninitialized_init_target(action, effective_cwd):
        if not (action.preceded_by_init or has_same_cmd_targets):
            return []
        return _scan_uninitialized_commit_action(action, effective_cwd)

    # 1. Always scan staged filenames + staged diff. During a merge whose
    #    ``MERGE_HEAD`` parent(s) are already reachable from ``--remotes``,
    #    exclude files and lines carried verbatim from those remote parent(s).
    remote_merge_parents = _read_remote_merge_parents(action, effective_cwd, env)
    handled_remote_merge = False
    if remote_merge_parents:
        handled_remote_merge = _scan_staged_remote_merge(
            action,
            effective_cwd,
            env,
            remote_merge_parents,
            findings,
        )
    failures: list[int] = []
    if not handled_remote_merge:
        staged_names = _run_git_or_busy_hold(
            ["diff", "--cached", "--name-only", "--diff-filter=ACMRT"],
            cwd=effective_cwd,
            git_dir=action.git_dir,
            work_tree=action.work_tree,
            env=env,
            failures=failures,
            busy="the staged changes to scan could not be read",
        )
        if staged_names is None:
            _refuse_unnamed_bare(action, effective_cwd, env)
            _refuse_missing_objects(action, effective_cwd, env, failures)
            # Not an initialized git repo yet: when preceded by ``git init`` or
            # carrying same-command ``git add`` / commit pathspecs, walk the
            # working tree directly; otherwise fail-open cleanly. A timed-out
            # read is refused above and never reaches this fallback.
            if not (action.preceded_by_init or has_same_cmd_targets):
                return []
            return _scan_uninitialized_commit_action(action, effective_cwd)
        _scan_filenames(staged_names, findings)
        if len(findings) < MAX_FINDINGS_REPORTED:
            staged_diff = _run_git_or_busy_hold(
                ["diff", "--cached", "--unified=0", "--no-color", "--no-ext-diff"],
                cwd=effective_cwd,
                git_dir=action.git_dir,
                work_tree=action.work_tree,
                env=env,
                failures=failures,
            )
            if staged_diff:
                _scan_unified_diff(
                    staged_diff,
                    findings,
                    context_loader=_index_context_loader(action, effective_cwd, env, failures),
                )

    # 2. ``git commit -a`` or preceding ``git add -A / . / -u`` in the same command:
    #    scan unstaged modifications to tracked files too.
    if (
        action.commit_all
        or action.staged_by_earlier_add_all
        or action.staged_by_earlier_add_dot
        or action.staged_by_earlier_add_update
    ) and len(findings) < MAX_FINDINGS_REPORTED:
        # ``dirty``: edits inside a submodule are not part of this commit.
        wt_names = _run_git_or_busy_hold(
            ["diff", "--name-only", "--diff-filter=ACMRT", "--ignore-submodules=dirty"],
            cwd=effective_cwd,
            git_dir=action.git_dir,
            work_tree=action.work_tree,
            env=env,
            failures=failures,
        )
        if wt_names:
            _scan_filenames(wt_names, findings)
        if len(findings) < MAX_FINDINGS_REPORTED:
            wt_diff = _run_git_or_busy_hold(
                ["diff", "--unified=0", "--no-color", "--ignore-submodules=dirty"],
                cwd=effective_cwd,
                git_dir=action.git_dir,
                work_tree=action.work_tree,
                env=env,
                failures=failures,
            )
            if wt_diff:
                _scan_unified_diff(
                    wt_diff,
                    findings,
                    context_loader=_worktree_context_loader(action, effective_cwd, env),
                )

    # 3. Preceding ``git add -A`` (repo-wide from top-level) or ``git add .``
    #    (from current working directory) in the same command: scan untracked
    #    non-ignored files that ``git add`` is about to stage before ``git commit``.
    budget = [MAX_DIFF_BYTES]
    if (action.staged_by_earlier_add_all or action.staged_by_earlier_add_dot) and len(
        findings
    ) < MAX_FINDINGS_REPORTED:
        scan_root = effective_cwd
        if action.staged_by_earlier_add_all and not action.work_tree:
            top_out = _run_git_or_busy_hold(
                ["rev-parse", "--show-toplevel"],
                cwd=effective_cwd,
                git_dir=action.git_dir,
                work_tree=action.work_tree,
                env=env,
            )
            if top_out:
                resolved_top = top_out.decode("utf-8", errors="replace").strip()
                if resolved_top and os.path.isdir(resolved_top):
                    scan_root = resolved_top
        ls_args = ["ls-files", "--others"]
        if not action.staged_by_earlier_add_force:
            ls_args.append("--exclude-standard")
        untracked = _run_git_or_busy_hold(
            ls_args,
            cwd=scan_root,
            git_dir=action.git_dir,
            work_tree=action.work_tree,
            env=env,
        )
        if untracked:
            for rel in untracked.decode("utf-8", errors="replace").splitlines()[
                :_MAX_UNTRACKED_FILES
            ]:
                rel = rel.strip()
                if not rel:
                    continue
                _scan_worktree_file(scan_root, rel, findings, budget=budget)
                if len(findings) >= MAX_FINDINGS_REPORTED:
                    break

    # 4. Explicit file, directory, or glob operands named in ``git add <paths>``
    #    or ``git commit <paths>``.
    explicit_specs = (*action.staged_by_earlier_add_paths, *action.commit_paths)
    if explicit_specs and len(findings) < MAX_FINDINGS_REPORTED:
        expanded: list[str] = []
        seen_paths: set[str] = set()
        for spec in explicit_specs:
            remaining = _MAX_UNTRACKED_FILES - len(expanded)
            if remaining <= 0:
                break
            for rel in _expand_pathspec_targets(
                effective_cwd, spec, action=action, env=env, limit=remaining
            ):
                if rel not in seen_paths:
                    seen_paths.add(rel)
                    expanded.append(rel)
        if expanded:
            # ``git commit -- <path>`` keeps its existing whole-file scan: an
            # explicit commit operand is reviewed in full even outside the delta.
            commit_expanded: set[str] = set()
            for spec in action.commit_paths:
                remaining = _MAX_UNTRACKED_FILES - len(commit_expanded)
                if remaining <= 0:
                    break
                commit_expanded.update(
                    _expand_pathspec_targets(
                        effective_cwd, spec, action=action, env=env, limit=remaining
                    )
                )
            # For same-command ``git add <path> && git commit``, a tracked file's
            # unchanged lines are already in git history and are not added by the
            # commit; full-scanning them made an unrelated change fail on an old
            # line. Scan working-tree additions for those tracked paths and keep
            # the full scan for untracked paths.
            tracked_out = _run_git_or_busy_hold(
                ["ls-files", "-z", "--", *expanded],
                cwd=effective_cwd,
                git_dir=action.git_dir,
                work_tree=action.work_tree,
                env=env,
            )
            tracked_paths = (
                set(_parse_null_paths(tracked_out) or []) if tracked_out is not None else None
            )
            diff_paths: list[str] = []
            for rel in expanded:
                if rel in commit_expanded:
                    _scan_worktree_file(effective_cwd, rel, findings, budget=budget)
                elif tracked_paths is not None and rel in tracked_paths:
                    diff_paths.append(rel)
                else:
                    _scan_worktree_file(effective_cwd, rel, findings, budget=budget)
                if len(findings) >= MAX_FINDINGS_REPORTED:
                    break
            if diff_paths and len(findings) < MAX_FINDINGS_REPORTED:
                wt_diff = _run_git_or_busy_hold(
                    [
                        "diff",
                        "HEAD",
                        "--unified=0",
                        "--no-color",
                        "--no-ext-diff",
                        "--",
                        *diff_paths,
                    ],
                    cwd=effective_cwd,
                    git_dir=action.git_dir,
                    work_tree=action.work_tree,
                    env=env,
                )
                if wt_diff is None:
                    for rel in diff_paths:
                        _scan_worktree_file(effective_cwd, rel, findings, budget=budget)
                        if len(findings) >= MAX_FINDINGS_REPORTED:
                            break
                elif wt_diff:
                    _scan_unified_diff(
                        wt_diff,
                        findings,
                        context_loader=_worktree_context_loader(action, effective_cwd, env),
                    )

    if not findings:
        _refuse_missing_objects(action, effective_cwd, env, failures)
    return findings


def _collect_push_commits(action: _GitAction, env: Mapping[str, str] | None) -> list[str]:
    """Collect up to ``MAX_PUSH_COMMITS`` unique outgoing unpushed commit SHAs."""
    effective_cwd = (
        action.work_tree
        if (action.work_tree and os.path.isdir(action.work_tree))
        else action.repo_dir
    )
    commits: list[str] = []
    seen: set[str] = set()

    def _add_from(ref_args: Sequence[str]) -> bool:
        out = _run_git_or_busy_hold(
            ["rev-list", f"--max-count={MAX_PUSH_COMMITS}", *ref_args, "--not", "--remotes"],
            cwd=effective_cwd,
            git_dir=action.git_dir,
            work_tree=action.work_tree,
            env=env,
        )
        if out is None:
            return False
        for line in out.decode("utf-8", errors="replace").splitlines():
            sha = line.strip()
            if sha and sha not in seen:
                seen.add(sha)
                commits.append(sha)
                if len(commits) >= MAX_PUSH_COMMITS:
                    break
        return True

    if action.push_all:
        _add_from(["--all"])
        return commits

    if action.push_refs:
        any_resolved = False
        for ref in action.push_refs:
            if _add_from([ref]):
                any_resolved = True
            if len(commits) >= MAX_PUSH_COMMITS:
                break
        if any_resolved:
            return commits

    _add_from(["HEAD"])
    return commits


def _scan_push_action(action: _GitAction, env: Mapping[str, str] | None) -> list[SecretFinding]:
    effective_cwd = (
        action.work_tree
        if (action.work_tree and os.path.isdir(action.work_tree))
        else action.repo_dir
    )
    if _is_uninitialized_init_target(action, effective_cwd):
        # The repository is being initialized in the same compound command and
        # has no ``.git`` on disk yet; any commit created alongside it was
        # already scanned by ``_scan_commit_action``. Do not let ``git rev-list``
        # walk up into an unrelated ancestor repository.
        return []
    commits = _collect_push_commits(action, env)
    if not commits:
        _refuse_unnamed_bare(action, effective_cwd, env)
        return []

    findings: list[SecretFinding] = []
    failures: list[int] = []
    # Check added/modified filenames across outgoing commits (catches binary keystores too).
    names_out = _run_git_or_busy_hold(
        ["show", "--format=", "--name-only", "--diff-filter=ACMRT", *commits],
        cwd=effective_cwd,
        git_dir=action.git_dir,
        work_tree=action.work_tree,
        env=env,
        failures=failures,
    )
    if names_out:
        _scan_filenames(names_out, findings)

    if len(findings) < MAX_FINDINGS_REPORTED:
        # Scan each outgoing commit against its own file content: a later commit
        # in the same push may have moved or closed the call containing the
        # added line, so the worktree/index cannot supply its context.
        for commit in commits:
            diff_out = _run_git_or_busy_hold(
                ["show", "--format=", "--unified=0", "--no-color", "--no-ext-diff", commit],
                cwd=effective_cwd,
                git_dir=action.git_dir,
                work_tree=action.work_tree,
                env=env,
                failures=failures,
            )
            if diff_out:
                _scan_unified_diff(
                    diff_out,
                    findings,
                    context_loader=_commit_context_loader(
                        action, effective_cwd, env, commit, failures
                    ),
                )
            if len(findings) >= MAX_FINDINGS_REPORTED:
                break
    if not findings:
        _refuse_missing_objects(action, effective_cwd, env, failures)

    return findings


def format_secret_leak_refusal(op: str, findings: Sequence[SecretFinding]) -> str:
    """Format an actionable refusal listing path, line, and shape — NEVER raw values.

    Splits findings into code-line leaks (``item.line is not None``) vs standalone
    secret files (``item.line is None``, e.g. ``.env``, ``*.pem``) so required
    source/config files are edited in place rather than dropped from git.
    """
    lines: list[str] = []
    for item in findings[:MAX_FINDINGS_REPORTED]:
        if item.line is not None:
            lines.append(f"- {item.path}:{item.line} ({item.shape})")
        else:
            lines.append(f"- {item.path} ({item.shape})")
    listing = "\n".join(lines)

    code_findings = [item for item in findings if item.line is not None]
    file_findings = [item for item in findings if item.line is None]

    remediation_parts: list[str] = []
    if code_findings:
        remediation_parts.append(
            "Keep required code/script/config files in the repository: edit the flagged "
            "line(s) in place to load credentials from an environment variable or "
            "untracked config (e.g. `os.environ.get(...)`) rather than dropping or "
            "unstaging the file from git, then re-stage and commit/push."
        )
    if file_findings:
        if op == "push":
            remediation_parts.append(
                "For standalone secret files, add them to `.gitignore` and remove them from "
                "the outgoing commit(s) (for example `git reset --soft HEAD~1`, "
                "`git rm --cached <file>` or `git reset HEAD <file>`)."
            )
        else:
            remediation_parts.append(
                "For standalone secret files, add them to `.gitignore` and unstage them with "
                "`git rm --cached <file>` or `git reset HEAD <file>`."
            )

    if op == "push":
        if code_findings and not file_findings:
            remediation_parts.append(
                "Amend or rewrite the outgoing commit(s) so the secret is removed from git "
                "history (for example `git reset --soft HEAD~1`, edit the flagged line(s) "
                "in place, re-stage and re-commit), then re-run `git push` once clean."
            )
        elif file_findings:
            remediation_parts.append(
                "Rewrite or amend the outgoing commit(s) so the secret is removed from git "
                "history, then re-run `git push` once clean."
            )
        else:
            remediation_parts.append(
                "Remove the secret from the outgoing commit(s), then re-run `git push` once clean."
            )
    elif file_findings and not code_findings:
        remediation_parts.append("Then re-run `git commit` once clean.")
    elif not code_findings:
        remediation_parts.append("Fix the flagged finding(s) and re-run `git commit`.")

    remediation = " ".join(remediation_parts)
    return (
        f"BLOCKED by guardrail [{PRE_PUSH_SECRET_LEAK_RULE}]: refused `git {op}` because "
        f"staged or outgoing changes contain potential credentials:\n"
        f"{listing}\n"
        "Nothing was run. Raw secret values are intentionally omitted. "
        f"{remediation}"
    )


def _format_unscannable_refusal(op: str, why: str, instead: str) -> str:
    return (
        f"BLOCKED by guardrail [{PRE_PUSH_SECRET_LEAK_RULE}]: refused `git {op}` because its "
        f"changes could not be checked for credentials: {why}.\n"
        f"Nothing was run. {instead}"
    )


def uncheckable_repository(
    command: str, *, cwd: str | None, env: Mapping[str, str] | None = None
) -> str:
    """Why a commit or push in ``command`` cannot be scanned, or an empty string.

    Every other failed scan lets the command through, because git itself will most
    likely fail the same way. Here it would not: Guard declines to follow the
    repository where git goes on. So the command is rated as unresolved instead.
    """
    if not hostpath.active() or not cwd or "git" not in command.lower():
        return ""
    home = hostpath.environment(env).get("HOME") if env else None
    for action in _extract_git_actions(command, hostpath.internal(cwd), home):
        places = (action.repo_dir, action.git_dir, action.work_tree)
        adds = bool(
            action.staged_by_earlier_add_all
            or action.staged_by_earlier_add_dot
            or action.staged_by_earlier_add_paths
        )
        if any(leaves_host(p, untracked=adds) for p in places if p):
            return (
                f"git {action.op} in a repository that uses a network share Guard does not "
                "open, so it can't be checked for secrets"
            )
    return ""


def check_git_secret_leak(
    command: str,
    *,
    cwd: str | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[str, str] | None:
    """Check a shell command for staged/unpushed secrets before ``git commit`` / ``git push``.

    Returns ``(refusal_text, summary_targets)`` when blocked, or ``None`` when
    allowed. Designed to cost ~0 ms on non-git commands and fail-open when
    ``cwd`` is omitted, not a git directory, or git subprocesses time out.
    """
    if not command or "git" not in command.lower():
        return None
    if not cwd:
        return None

    # Bash runs the command, so ``/c/repo``, ``C:/repo`` and ``C:\\repo`` must all
    # reach the repository: one Guard cannot find is one it does not scan.
    home = hostpath.environment(env).get("HOME") if env else None
    cwd = hostpath.settled(cwd)
    actions = _extract_git_actions(command, cwd, home)
    if not actions:
        return None

    # A script can name one commit many times; the same one is scanned once.
    for action in dict.fromkeys(actions):
        try:
            findings = (
                _scan_commit_action(action, env)
                if action.op == "commit"
                else _scan_push_action(action, env)
            )
        except _Unscannable as exc:
            why, instead = exc.args
            return _format_unscannable_refusal(action.op, why, instead), why
        if findings:
            targets = "; ".join(
                f"{f.path}:{f.line} ({f.shape})" if f.line is not None else f"{f.path} ({f.shape})"
                for f in findings[:6]
            )
            return format_secret_leak_refusal(action.op, findings), targets
    return None
