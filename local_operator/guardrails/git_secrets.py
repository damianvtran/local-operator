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
- **0 ms on non-git commands:** fast substring prefilter before calling the
  shared shell lexer (``guardrails/resolve.py`` -> ``tools/search_guard.py``).
- **Bounded & fail-open on git errors/timeouts:** every git subprocess uses a
  ``<= 3 s`` timeout with ``GIT_TERMINAL_PROMPT=0`` and caps diff scanning at
  2 MiB and 20 outgoing commits. Non-git directories or timeouts never hang
  normal workflows.
- **High precision, never prints raw secrets:** reuses
  :mod:`local_operator.redaction_shapes` plus a high-precision assignment
  scanner with explicit placeholder/env-ref exemptions. Refusals report only
  file path, line number (or secret-filename category), and matched shape name
  — never the credential value itself.
- **Always enforced:** wired as a built-in pre-execution check in
  :mod:`local_operator.guardrails.check` so ``ApprovalPolicy.auto()``,
  ``--yolo``, ``ephemeral_sandbox_deletes=True``, and ``guardrails.enabled:
  false`` cannot bypass it.
"""

from __future__ import annotations

import fnmatch
import math
import os
import re
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from local_operator import redaction_shapes
from local_operator.guardrails.resolve import _MAX_PEEL_DEPTH, _unquote, lex
from local_operator.tools.search_guard import _peel, _shell_c_inner, _words

#: Built-in guardrail rule identifier surfaced in refusal messages and logs.
PRE_PUSH_SECRET_LEAK_RULE = "pre-push-secret-leak"

#: Maximum diff bytes scanned per git invocation (2 MiB).
MAX_DIFF_BYTES = 2 * 1024 * 1024
#: Maximum outgoing unpushed commits scanned on ``git push``.
MAX_PUSH_COMMITS = 20
#: Hard per-subprocess timeout for local git inspection calls.
GIT_SUBPROCESS_TIMEOUT_S = 3.0
#: Cap findings listed in one refusal message so output stays concise.
MAX_FINDINGS_REPORTED = 10
#: Per-file read cap when scanning untracked files targeted by ``git add``.
_MAX_UNTRACKED_FILE_BYTES = 256 * 1024
#: Cap number of untracked files scanned for compound ``git add . && git commit``.
_MAX_UNTRACKED_FILES = 128

#: Shell prefix keywords / grouping tokens stripped before peeling a segment.
_PREFIX_TOKENS = frozenset({"then", "do", "else", "elif", "if", "while", "until", "!", "{", "("})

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

#: ``git commit`` options that consume the next argument token as their value.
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
        "--untracked-files",
        "-u",
        "-S",
        "--gpg-sign",
        "--pathspec-from-file",
    }
)

#: ``git push`` options that consume the next argument token as their value.
_GIT_PUSH_VALUE_FLAGS = frozenset(
    {
        "--repo",
        "--receive-pack",
        "--exec",
        "-o",
        "--push-option",
        "--signed",
        "--force-with-lease",
        "--recurse-submodules",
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

#: Unified diff hunk header matching the new-file starting line number.
_HUNK_NEW_START_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")

#: Single-line PEM private-key header (multiline PEM blocks are scanned line-by-line in diffs).
_PEM_HEADER_RE = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")

#: High-precision credential assignment in code/config (catches idioms such as
#: ``wandb_api_key = "..."``, ``wandb.login(key="...")``, ``secret_key: "..."``,
#: ``access_token = "..."``, ``private_key = "..."``).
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
        \s*[:=]\s*
        (?P<q>['"])(?P<val>[^'"\s]{12,})(?P=q)
    )
    """)

#: Shapes whose issuer-prefixed spelling is itself strong credential evidence;
#: only obvious template/repeated-char stubs exempt them, never general words
#: like ``example`` (for instance ``AKIAIOSFODNN7EXAMPLE`` still blocks).
_STRONG_TOKEN_SHAPES = frozenset(
    {
        "aws-access-key-id",
        "github-token",
        "gitlab-token",
        "google-api-key",
        "slack-token",
        "stripe-key",
        "vendor-prefixed-token",
        "anthropic-api-key",
        "openai-api-key",
        "jwt",
        "pem-private-key",
        "private-key",
        "private-key-block",
    }
)

#: Known issuer-prefixed credential token patterns whose own spelling is strong
#: evidence regardless of whether ``redaction_shapes`` classifies the match as
#: a named assignment or a standalone token.
_STRONG_VALUE_PREFIX_RE = re.compile(
    r"^(?:"
    r"AKIA[0-9A-Z]{16}|ASIA[0-9A-Z]{16}|"
    r"sk-ant-[A-Za-z0-9_\-]{12,}|sk-proj-[A-Za-z0-9_\-]{12,}|"
    r"gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
    r"glpat-[A-Za-z0-9_\-]{16,}|"
    r"xox[baprs]-[A-Za-z0-9\-]{16,}|"
    r"AIza[0-9A-Za-z_\-]{30,}"
    r")$"
)

#: Environment-variable or runtime-lookup expressions that are NOT hardcoded secrets.
_ENV_REF_VALUE_RE = re.compile(
    r"(?i)(?:^\$\{?[A-Za-z_][A-Za-z0-9_]*\}?$"
    r"|^\{\{.*\}\}$"
    r"|^\[\[.*\]\]$"
    r"|^<[^<>\s]{2,}>$"
    r"|%(?:[A-Za-z_][A-Za-z0-9_]*)%)"
)
_ENV_LOOKUP_LINE_RE = re.compile(
    r"(?i)\b(?:os\.environ(?:\.get)?|os\.getenv|process\.env|ENV\[|System\.getenv|getenv\s*\()"
)

#: Explicit placeholder markers exempted on name-driven assignments.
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

#: Plain paths, URLs without credentials, and MIME types are not API keys.
_NON_SECRET_LITERAL_RE = re.compile(
    r"^(?:/[^\s]*|\./[^\s]*|\.\./[^\s]*|https?://[^@\s]+|application/[a-z0-9.+-]+)$",
    re.IGNORECASE,
)

#: Pure hex string >= 32 chars (e.g. 40-char W&B / SHA-1 style API keys).
_LONG_HEX_RE = re.compile(r"^[0-9a-fA-F]{32,}$")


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
    commit_all: bool = False
    commit_paths: tuple[str, ...] = ()
    staged_by_earlier_add_all: bool = False
    staged_by_earlier_add_update: bool = False
    staged_by_earlier_add_paths: tuple[str, ...] = ()
    push_ref: str | None = None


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
    if _ENV_REF_VALUE_RE.match(stripped):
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
    if any(marker in lowered for marker in _PLACEHOLDER_MARKERS):
        return True
    return False


def _looks_like_secret_literal(value: str) -> bool:
    """High-precision filter for quoted values on credential-named assignments."""
    if len(value) < 12:
        return False
    if _NON_SECRET_LITERAL_RE.match(value):
        return False
    if _is_repeated_filler(value):
        return False
    if _LONG_HEX_RE.match(value) and _shannon_entropy(value) >= 2.8:
        return True
    classes = sum(
        (
            any(c.islower() for c in value),
            any(c.isupper() for c in value),
            any(c.isdigit() for c in value),
            any(not c.isalnum() for c in value),
        )
    )
    entropy = _shannon_entropy(value)
    if len(value) >= 16 and entropy >= 3.0 and classes >= 2:
        return True
    if classes >= 2 and entropy >= 2.8 and any(c.isdigit() for c in value):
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


def scan_line_for_secret_shapes(line: str) -> list[str]:
    """Return deduplicated secret shape names matched in ``line`` (never raw values)."""
    if not line or not line.strip():
        return []
    shapes: dict[str, None] = {}

    if _PEM_HEADER_RE.search(line):
        shapes.setdefault("pem-private-key", None)

    _, hits = redaction_shapes.scrub_shapes_with_hits(
        line, reject=redaction_shapes._reject_argument_shape_hit
    )
    for hit in hits:
        strong = hit.label in _STRONG_TOKEN_SHAPES or bool(
            _STRONG_VALUE_PREFIX_RE.match(hit.value.strip().strip("\"'"))
        )
        if _is_placeholder_or_env_ref(hit.value, line, strong_shape=strong):
            continue
        shapes.setdefault(hit.label, None)

    for match in _HIGH_PRECISION_ASSIGNMENT_RE.finditer(line):
        val = match.group("val")
        strong = bool(_STRONG_VALUE_PREFIX_RE.match(val))
        if _is_placeholder_or_env_ref(val, line, strong_shape=strong):
            continue
        if strong or _looks_like_secret_literal(val):
            shapes.setdefault("api-key-assignment", None)

    return list(shapes)


def _resolve_path(raw: str, base_cwd: str, home: str) -> str | None:
    """Resolve a shell path token against ``base_cwd``; return ``None`` if dynamic."""
    cleaned = _unquote(raw.strip())
    if not cleaned:
        return None
    if any(tok in cleaned for tok in ("$(", "`", "$")):
        if cleaned == "$HOME" or cleaned.startswith("$HOME/"):
            cleaned = home + cleaned[len("$HOME") :]
        elif cleaned == "${HOME}" or cleaned.startswith("${HOME}/"):
            cleaned = home + cleaned[len("${HOME}") :]
        else:
            return None
    if cleaned == "~":
        cleaned = home
    elif cleaned.startswith("~/"):
        cleaned = os.path.join(home, cleaned[2:])
    if os.path.isabs(cleaned):
        return os.path.normpath(cleaned)
    return os.path.normpath(os.path.join(base_cwd, cleaned))


def _strip_leading_prefixes(segment: str) -> str:
    text = segment.strip()
    while text:
        if text[0] in ("(", "{", "!"):
            text = text[1:].lstrip()
            continue
        words = _words(text)
        if words and _unquote(words[0]) in _PREFIX_TOKENS:
            text = text[len(words[0]) :].lstrip()
            continue
        break
    return text


def _extract_git_actions(
    command: str,
    cwd: str,
    home: str,
    *,
    depth: int = 0,
) -> list[_GitAction]:
    """Extract all ``git commit`` / ``git push`` actions with their resolved repo dirs."""
    if depth > _MAX_PEEL_DEPTH:
        return []
    actions: list[_GitAction] = []
    cur_dir = os.path.normpath(cwd)
    # Track preceding ``git add`` in the SAME compound command per repo dir so
    # ``git add secret.py && git commit -m "x"`` scans before ``git add`` runs.
    pending_add_all: dict[str, bool] = {}
    pending_add_update: dict[str, bool] = {}
    pending_add_paths: dict[str, list[str]] = {}

    lexed = lex(command)
    for raw_seg, _piped, _sep in lexed.segments:
        seg = _strip_leading_prefixes(raw_seg)
        if not seg:
            continue

        inner = _shell_c_inner(seg, depth=depth)
        if inner is not None:
            actions.extend(_extract_git_actions(_unquote(inner), cur_dir, home, depth=depth + 1))
            continue

        program, rest = _peel(seg)
        if not program:
            continue

        if program in ("cd", "pushd"):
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
                cur_dir = home
            elif _unquote(target_tok) != "-":
                resolved = _resolve_path(target_tok, cur_dir, home)
                if resolved is not None:
                    cur_dir = resolved
            continue

        if program != "git":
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

        if subcmd == "add":
            add_all = False
            add_update = False
            add_paths: list[str] = []
            after_dd = False
            for arg in sub_args:
                if after_dd:
                    add_paths.append(arg)
                    continue
                if arg == "--":
                    after_dd = True
                    continue
                if arg in ("-A", "--all"):
                    add_all = True
                elif arg in ("-u", "--update"):
                    add_update = True
                elif arg.startswith("-"):
                    if "A" in arg[1:] and not arg.startswith("--"):
                        add_all = True
                    if "u" in arg[1:] and not arg.startswith("--"):
                        add_update = True
                else:
                    if arg in (".", "./"):
                        add_all = True
                    else:
                        add_paths.append(arg)
            if add_all:
                pending_add_all[repo_dir] = True
            if add_update:
                pending_add_update[repo_dir] = True
            if add_paths:
                pending_add_paths.setdefault(repo_dir, []).extend(add_paths)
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
                    # Handle bundled short flags like ``-am "msg"`` or ``-a -m "msg"``.
                    flags = arg[1:]
                    if "a" in flags:
                        commit_all = True
                    # If the last char is a value-taking flag (e.g. ``-am``),
                    # skip the following value token.
                    if flags[-1] in ("m", "F", "C", "c", "t", "u", "S"):
                        j += 2
                        continue
                    j += 1
                    continue
                commit_paths.append(arg)
                j += 1
            actions.append(
                _GitAction(
                    op="commit",
                    repo_dir=repo_dir,
                    git_dir=git_dir,
                    work_tree=work_tree,
                    commit_all=commit_all,
                    commit_paths=tuple(commit_paths),
                    staged_by_earlier_add_all=pending_add_all.get(repo_dir, False),
                    staged_by_earlier_add_update=pending_add_update.get(repo_dir, False),
                    staged_by_earlier_add_paths=tuple(pending_add_paths.get(repo_dir, ())),
                )
            )
            continue

        if subcmd == "push":
            positionals: list[str] = []
            j = 0
            while j < len(sub_args):
                arg = sub_args[j]
                if arg == "--":
                    positionals.extend(sub_args[j + 1 :])
                    break
                if arg in _GIT_PUSH_VALUE_FLAGS:
                    j += 2
                    continue
                if arg.startswith("-"):
                    j += 1
                    continue
                positionals.append(arg)
                j += 1
            # Second positional (e.g. ``git push origin feature``) may name a local ref.
            push_ref: str | None = None
            if len(positionals) >= 2:
                spec = positionals[1].lstrip("+")
                src = spec.split(":", 1)[0]
                if src:
                    push_ref = src
            actions.append(
                _GitAction(
                    op="push",
                    repo_dir=repo_dir,
                    git_dir=git_dir,
                    work_tree=work_tree,
                    push_ref=push_ref,
                )
            )

    return actions


def _run_git(
    args: Sequence[str],
    *,
    cwd: str,
    git_dir: str | None = None,
    work_tree: str | None = None,
    env: Mapping[str, str] | None = None,
    timeout: float = GIT_SUBPROCESS_TIMEOUT_S,
) -> bytes | None:
    """Run one bounded read-only git command; fail-open (return ``None``) on errors."""
    if not os.path.isdir(cwd):
        return None
    cmd = ["git"]
    if git_dir:
        cmd.extend(["--git-dir", git_dir])
    if work_tree:
        cmd.extend(["--work-tree", work_tree])
    cmd.extend(args)

    sub_env = dict(os.environ)
    if env:
        for key in ("PATH", "HOME", "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
            if key in env:
                sub_env[key] = env[key]
    sub_env["GIT_TERMINAL_PROMPT"] = "0"
    sub_env["GIT_ASKPASS"] = "/bin/false"
    sub_env["LC_ALL"] = "C"

    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            env=sub_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout[:MAX_DIFF_BYTES]


def _scan_unified_diff(diff_bytes: bytes, findings: list[SecretFinding]) -> None:
    """Scan added (``+``) lines in a unified diff without exposing raw secret text."""
    text = diff_bytes.decode("utf-8", errors="replace")
    cur_file = ""
    cur_line = 0
    seen: set[tuple[str, int | None, str]] = {(f.path, f.line, f.shape) for f in findings}

    for raw_line in text.splitlines():
        if raw_line.startswith("+++ "):
            target = raw_line[4:].strip()
            if target == "/dev/null":
                cur_file = ""
            elif target.startswith("b/"):
                cur_file = target[2:]
            else:
                cur_file = target
            cur_line = 0
            continue
        if raw_line.startswith("--- "):
            continue
        if raw_line.startswith("@@ "):
            m = _HUNK_NEW_START_RE.match(raw_line)
            cur_line = int(m.group(1)) if m else 0
            continue
        if raw_line.startswith("+") and cur_file:
            added_text = raw_line[1:]
            line_no = cur_line if cur_line > 0 else 1
            for shape in scan_line_for_secret_shapes(added_text):
                key = (cur_file, line_no, shape)
                if key not in seen:
                    seen.add(key)
                    findings.append(SecretFinding(path=cur_file, line=line_no, shape=shape))
                    if len(findings) >= MAX_FINDINGS_REPORTED:
                        return
            if cur_line > 0:
                cur_line += 1
        elif raw_line.startswith(" ") and cur_line > 0:
            cur_line += 1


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
    if is_secret_filename(rel_path):
        key = (rel_path, None, "secret-file")
        if key not in seen:
            seen.add(key)
            findings.append(SecretFinding(path=rel_path, line=None, shape="secret-file"))
            if len(findings) >= MAX_FINDINGS_REPORTED:
                return

    if budget[0] <= 0:
        return
    full = Path(base_dir) / rel_path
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
    for line_no, line in enumerate(data.decode("utf-8", errors="replace").splitlines(), start=1):
        for shape in scan_line_for_secret_shapes(line):
            key = (rel_path, line_no, shape)
            if key not in seen:
                seen.add(key)
                findings.append(SecretFinding(path=rel_path, line=line_no, shape=shape))
                if len(findings) >= MAX_FINDINGS_REPORTED:
                    return


def _scan_commit_action(action: _GitAction, env: Mapping[str, str] | None) -> list[SecretFinding]:
    findings: list[SecretFinding] = []
    # 1. Always scan staged filenames + staged diff.
    staged_names = _run_git(
        ["diff", "--cached", "--name-only", "--diff-filter=ACMR"],
        cwd=action.repo_dir,
        git_dir=action.git_dir,
        work_tree=action.work_tree,
        env=env,
    )
    if staged_names is None:
        # Not a git repo, or git timed out -> fail-open.
        return []
    _scan_filenames(staged_names, findings)
    if len(findings) < MAX_FINDINGS_REPORTED:
        staged_diff = _run_git(
            ["diff", "--cached", "--unified=0", "--no-color", "--no-ext-diff"],
            cwd=action.repo_dir,
            git_dir=action.git_dir,
            work_tree=action.work_tree,
            env=env,
        )
        if staged_diff:
            _scan_unified_diff(staged_diff, findings)

    # 2. ``git commit -a`` or preceding ``git add -A / . / -u`` in the same command:
    #    scan unstaged modifications to tracked files too.
    if (
        action.commit_all or action.staged_by_earlier_add_all or action.staged_by_earlier_add_update
    ) and len(findings) < MAX_FINDINGS_REPORTED:
        wt_names = _run_git(
            ["diff", "--name-only", "--diff-filter=ACMR"],
            cwd=action.repo_dir,
            git_dir=action.git_dir,
            work_tree=action.work_tree,
            env=env,
        )
        if wt_names:
            _scan_filenames(wt_names, findings)
        if len(findings) < MAX_FINDINGS_REPORTED:
            wt_diff = _run_git(
                ["diff", "--unified=0", "--no-color", "--no-ext-diff"],
                cwd=action.repo_dir,
                git_dir=action.git_dir,
                work_tree=action.work_tree,
                env=env,
            )
            if wt_diff:
                _scan_unified_diff(wt_diff, findings)

    # 3. Preceding ``git add -A / .`` in the same command: also scan untracked
    #    non-ignored files that ``git add`` is about to stage before ``git commit``.
    budget = [MAX_DIFF_BYTES]
    if action.staged_by_earlier_add_all and len(findings) < MAX_FINDINGS_REPORTED:
        untracked = _run_git(
            ["ls-files", "--others", "--exclude-standard"],
            cwd=action.repo_dir,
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
                _scan_worktree_file(action.repo_dir, rel, findings, budget=budget)
                if len(findings) >= MAX_FINDINGS_REPORTED:
                    break

    # 4. Explicit file paths named in ``git add <paths>`` or ``git commit <paths>``.
    explicit_paths = (*action.staged_by_earlier_add_paths, *action.commit_paths)
    if explicit_paths and len(findings) < MAX_FINDINGS_REPORTED:
        for rel in explicit_paths[:_MAX_UNTRACKED_FILES]:
            if rel.startswith("-"):
                continue
            _scan_worktree_file(action.repo_dir, rel, findings, budget=budget)
            if len(findings) >= MAX_FINDINGS_REPORTED:
                break

    return findings


def _scan_push_action(action: _GitAction, env: Mapping[str, str] | None) -> list[SecretFinding]:
    ref = action.push_ref or "HEAD"
    rev_out = _run_git(
        ["rev-list", f"--max-count={MAX_PUSH_COMMITS}", ref, "--not", "--remotes"],
        cwd=action.repo_dir,
        git_dir=action.git_dir,
        work_tree=action.work_tree,
        env=env,
    )
    if rev_out is None and action.push_ref:
        # Refspec might be a non-local expression; fall back to HEAD.
        rev_out = _run_git(
            ["rev-list", f"--max-count={MAX_PUSH_COMMITS}", "HEAD", "--not", "--remotes"],
            cwd=action.repo_dir,
            git_dir=action.git_dir,
            work_tree=action.work_tree,
            env=env,
        )
    if not rev_out:
        return []
    commits = [
        line.strip()
        for line in rev_out.decode("utf-8", errors="replace").splitlines()
        if line.strip()
    ]
    if not commits:
        return []

    findings: list[SecretFinding] = []
    # Check added/modified filenames across outgoing commits (catches binary keystores too).
    names_out = _run_git(
        ["show", "--format=", "--name-only", "--diff-filter=ACMR", *commits],
        cwd=action.repo_dir,
        git_dir=action.git_dir,
        work_tree=action.work_tree,
        env=env,
    )
    if names_out:
        _scan_filenames(names_out, findings)

    if len(findings) < MAX_FINDINGS_REPORTED:
        diff_out = _run_git(
            ["show", "--format=", "--unified=0", "--no-color", "--no-ext-diff", *commits],
            cwd=action.repo_dir,
            git_dir=action.git_dir,
            work_tree=action.work_tree,
            env=env,
        )
        if diff_out:
            _scan_unified_diff(diff_out, findings)

    return findings


def format_secret_leak_refusal(op: str, findings: Sequence[SecretFinding]) -> str:
    """Format an actionable refusal listing path, line, and shape — NEVER raw values."""
    lines: list[str] = []
    for item in findings[:MAX_FINDINGS_REPORTED]:
        if item.line is not None:
            lines.append(f"- {item.path}:{item.line} ({item.shape})")
        else:
            lines.append(f"- {item.path} ({item.shape})")
    listing = "\n".join(lines)
    if op == "push":
        remediation = (
            "Remove the hardcoded secret (load it from an environment variable instead) or "
            "add secret files to `.gitignore`, amend or rewrite the outgoing commit(s) so "
            "the secret is removed from git history (for example `git reset --soft HEAD~1`, "
            "`git reset HEAD <file>`, fix and re-commit), then re-run `git push` once clean."
        )
    else:
        remediation = (
            "Remove the hardcoded secret (load it from an environment variable instead) or "
            "add secret files to `.gitignore`, unstage with `git reset HEAD <file>` or "
            "`git rm --cached <file>`, then re-stage the clean file and re-run `git commit`."
        )
    return (
        f"BLOCKED by guardrail [{PRE_PUSH_SECRET_LEAK_RULE}]: refused `git {op}` because "
        f"staged or outgoing changes contain potential credentials:\n"
        f"{listing}\n"
        "Nothing was run. Raw secret values are intentionally omitted. "
        f"{remediation}"
    )


def check_git_secret_leak(
    command: str,
    *,
    cwd: str | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[str, str] | None:
    """Check a shell command for staged/unpushed secrets before ``git commit`` / ``git push``.

    Returns ``(refusal_text, summary_targets)`` when blocked, or ``None`` when
    allowed. Designed to cost ~0 ms on non-git commands and fail-open on
    non-git directories or git subprocess timeouts.
    """
    if not command or "git" not in command:
        return None

    home = (env.get("HOME") if env else None) or os.path.expanduser("~")
    base_cwd = cwd or os.getcwd()
    actions = _extract_git_actions(command, base_cwd, home)
    if not actions:
        return None

    for action in actions:
        findings = (
            _scan_commit_action(action, env)
            if action.op == "commit"
            else _scan_push_action(action, env)
        )
        if findings:
            targets = "; ".join(
                f"{f.path}:{f.line} ({f.shape})" if f.line is not None else f"{f.path} ({f.shape})"
                for f in findings[:6]
            )
            return format_secret_leak_refusal(action.op, findings), targets
    return None
