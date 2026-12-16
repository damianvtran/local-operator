"""Pre-execution guardrail blocking secret-to-transform/print leaks in ``bash``.

WHY THIS EXISTS
---------------
On 2026-12-16 an agent decoded a Kubernetes secret into a shell variable and
piped it through ``sed`` to inspect the DSN scheme and host. When a text
transform (``sed``, ``awk``, ``cut``, ``tr``, ``rev``, parameter slicing, etc.)
does not match the expected input shape, it fails OPEN and emits raw or mutated
credential bytes into the transcript — where output redaction cannot recognize
truncated or scheme-stripped fragments (e.g. scheme-less ``user:pass``).

``harness/secret_sinks.py`` already guards ``lop secret get`` flows, but
external secret stores (``kubectl get secret``, ``aws secretsmanager``,
``aws ssm --with-decryption``, ``gcloud secrets``, ``vault``, ``op``, macOS
``security``, targeted ``printenv``) are outside the local store. This module
adds a fast, stdlib-only pre-execution taint pass in the guardrail checkpoint
that refuses secret-to-transform and secret-capture-to-print pipelines BEFORE
execution while preserving safe workflows (``lop secret inspect``, key-only
``jq 'keys'`` / ``cut -d= -f1``, ``wc``/``shasum``, and direct consumers).
"""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace

from local_operator.harness.secret_sinks import (
    EMITTERS,
    LENGTH_ONLY,
    REDIRECTS,
    STAGE_ENDS,
    LexFault,
    _Body,
    _Op,
    _Word,
    is_respelling_expansion,
    is_secret_inspect_stage,
    stage_transforms,
    tokenize_shell,
)
from local_operator.redaction_shapes import is_count_shaped, is_credential_name

#: Built-in guardrail rule identifier surfaced in refusal messages and logs.
SECRET_TRANSFORM_RULE = "secret-transform-leak"

#: Fast prefilter so ordinary bash commands skip shell tokenization (~0 ms).
_PREFILTER_RE = re.compile(
    r"kubectl|\boc\b|secretsmanager|\bssm\b|gcloud|"
    r"\bvault\s+(?:(?:-\S+\s+)*(?:kv\s+)?)?(?:get|read)\b|"
    r"printenv|\benv\b|\bset\b|"
    r"\bop\s+(?:(?:--\S+(?:=\S+|\s+\S+)?\s+)*)(?:read|item)\b|"
    r"security\s+find-(?:generic|internet)-password|"
    r"(?:lop|local-operator|local_operator(?:\.cli)?)\s+secret",
    re.IGNORECASE,
)

#: Shell prefix tokens stripped before inspecting a stage's command word.
_PREFIX_TOKENS = frozenset({"!", "then", "do", "else", "elif", "if", "while", "until", "{"})

#: Variable assignment word ``NAME=...``, ``NAME+=...``, ``NAME[i]=...``.
_ASSIGNMENT_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\[[^\]]*\])?\+?=")

#: Variable references inside expandable shell pieces (excludes ``${#var}`` length).
_VAR_REF_RE = re.compile(r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)|([A-Za-z_][A-Za-z0-9_]*))")

#: Precommand wrappers stepped over before classifying a stage.
#: Maps command name -> (flags consuming next token, positional count consumed).
_WRAPPERS: dict[str, tuple[frozenset[str], int]] = {
    "command": (frozenset(), 0),
    "builtin": (frozenset(), 0),
    "exec": (frozenset({"-a"}), 0),
    "nohup": (frozenset(), 0),
    "nice": (frozenset({"-n", "--adjustment"}), 0),
    "timeout": (frozenset({"-s", "-k", "--signal", "--kill-after"}), 1),
    "gtimeout": (frozenset({"-s", "-k", "--signal", "--kill-after"}), 1),
    "stdbuf": (frozenset({"-i", "-o", "-e", "--input", "--output", "--error"}), 0),
    "gstdbuf": (frozenset({"-i", "-o", "-e", "--input", "--output", "--error"}), 0),
    "time": (frozenset({"-f", "-o", "--format", "--output"}), 0),
    "sudo": (
        frozenset(
            {
                "-u",
                "--user",
                "-g",
                "--group",
                "-C",
                "-p",
                "--prompt",
                "-r",
                "-t",
                "-h",
                "--host",
                "-D",
                "--chdir",
                "-T",
                "--command-timeout",
            }
        ),
        0,
    ),
    "env": (frozenset({"-u", "--unset", "-C", "--chdir", "-P"}), 0),
}

#: Binding builtins that assign shell variables rather than running an external command.
_BINDING_BUILTINS = frozenset({"export", "local", "readonly", "declare", "typeset"})

#: Builtins that read stdin into shell variables.
_READ_BUILTINS = frozenset({"read", "mapfile", "readarray"})

#: Shell interpreters whose ``-c`` argument is recursively scanned.
_SHELL_INTERPRETERS = frozenset({"sh", "bash", "zsh", "dash", "ksh"})
_SHELL_C_FLAG_RE = re.compile(r"^-[A-Za-z]*c[A-Za-z]*$")

#: Fail-open text transform commands that leak raw or mutated fragments on non-match.
_FAIL_OPEN_TRANSFORMS = frozenset(
    {
        "sed",
        "gsed",
        "awk",
        "gawk",
        "mawk",
        "nawk",
        "cut",
        "tr",
        "rev",
        "strings",
        "od",
        "xxd",
        "hexdump",
        "fold",
        "paste",
        "column",
        "expand",
        "unexpand",
        "fmt",
        "pr",
        "iconv",
        "dd",
        "head",
        "tail",
        "perl",
        "base32",
        "basenc",
    }
)

_GREP_COMMANDS = frozenset({"grep", "egrep", "fgrep", "rg"})
_JQ_YQ_COMMANDS = frozenset({"jq", "yq"})
_LOP_PROGRAMS = frozenset({"lop", "lop.exe", "local-operator", "local-operator.exe"})
_VERSIONED_PYTHON_RE = re.compile(r"^python3?(?:\.\d+)*$")

#: Inline interpreter printing detectors (aligned with ``secret_sinks.py``).
_PYTHON_PRINT_RE = re.compile(r"\bprint\s*\(|\bsys\.std(?:out|err)\b")
_NODE_PRINT_RE = re.compile(
    r"\bconsole\.(?:log|info|warn|error|dir|debug)\b|\bprocess\.std(?:out|err)\b"
)
_RUBY_PRINT_RE = re.compile(
    r"\b(?:puts|print|printf|pp|p|warn|abort|raise)\b|\$std(?:out|err)\b|\bSTD(?:OUT|ERR)\b"
)
_PERL_PRINT_RE = re.compile(r"\b(?:print|printf|say|warn|die)\b")

#: Credential keywords inside ``env | grep ...`` that turn bare ``env`` into a targeted dump.
_CREDENTIAL_GREP_RE = re.compile(
    r"(?:secret|token|pass(?:wd|word)?|pwd|dsn|key|auth|cred(?:ential)?|"
    r"bearer|jwt|cookie|mongo|postgres|redis|mysql|database_url|db_url|"
    r"private|cert|webhook|apikey|api_key)",
    re.IGNORECASE,
)

#: Devices that discard output or route to stdout/stderr.
_DISCARD_DEVICES = frozenset({"/dev/null"})
_STDOUT_DEVICES = frozenset({"/dev/stdout", "/dev/fd/1", "/proc/self/fd/1"})
_STDERR_DEVICES = frozenset({"/dev/stderr", "/dev/fd/2", "/proc/self/fd/2"})

#: Kubectl/oc global options that take the next token as their value.
_KUBECTL_ARG_FLAGS = frozenset(
    {
        "-n",
        "--namespace",
        "--context",
        "--kubeconfig",
        "--cluster",
        "--user",
        "-s",
        "--server",
        "--token",
        "--as",
        "--as-group",
        "--as-uid",
        "--certificate-authority",
        "--client-certificate",
        "--client-key",
        "--request-timeout",
        "--cache-dir",
        "-v",
        "--v",
        "--vmodule",
        "--impersonate",
        "--impersonate-group",
        "--impersonate-uid",
        "--tls-server-name",
        "--profile",
        "--profile-output",
        "-l",
        "--selector",
        "--field-selector",
        "-c",
        "--container",
    }
)

#: Kubectl secret output formats that can emit secret data.
_KUBECTL_SECRET_OUTPUTS = frozenset(
    {
        "jsonpath",
        "jsonpath-file",
        "go-template",
        "go-template-file",
        "json",
        "yaml",
        "custom-columns",
    }
)

#: AWS CLI options taking the next token as their value.
_AWS_ARG_FLAGS = frozenset(
    {
        "--profile",
        "--region",
        "--endpoint-url",
        "--output",
        "--query",
        "--color",
        "--cli-read-timeout",
        "--cli-connect-timeout",
        "--ca-bundle",
        "--cli-input-json",
        "--cli-input-yaml",
    }
)

#: gcloud global options taking the next token as their value.
_GCLOUD_ARG_FLAGS = frozenset(
    {
        "--project",
        "--account",
        "--configuration",
        "--impersonate-service-account",
        "--format",
        "--filter",
        "--limit",
        "--verbosity",
        "--zone",
        "--region",
        "--location",
        "--secret",
        "--iam-account",
        "--key-file-type",
    }
)

#: Docker exec/run options taking the next token as their value.
_DOCKER_ARG_FLAGS = frozenset(
    {
        "-u",
        "--user",
        "-w",
        "--workdir",
        "-e",
        "--env",
        "--env-file",
        "--name",
        "--entrypoint",
        "--network",
        "-v",
        "--volume",
        "-p",
        "--publish",
        "--platform",
        "--context",
        "-H",
        "--host",
    }
)

#: Strict positive allowlist for key-name-only ``jq`` / ``yq`` programs on ``secret-object``.
_KEY_ONLY_JQ_OBJECT_RE = re.compile(
    r"^(?:\.\s*\|\s*)?"
    r"(?:(?:\.(?:data|stringData|SecretString)(?:\?)?(?:\s*//\s*\{\})?"
    r"|\(\s*\.(?:data|stringData)(?:\?)?\s*//\s*\{\}\s*\))\s*\|\s*)?"
    r"(?:fromjson\s*\|\s*)?"
    r"(?:keys|keys_unsorted)(?:\[\])?$"
)

#: Strict positive allowlist for key-name-only ``jq`` on AWS Secrets Manager JSON string output.
_KEY_ONLY_JQ_AWS_JSON_RE = re.compile(
    r"^(?:\.\s*\|\s*)?(?:\.SecretString\s*\|\s*)?fromjson\s*\|\s*(?:keys|keys_unsorted)(?:\[\])?$"
)

#: Strict allowlist for key-only ``sed`` env extractors (``s/=.*//``).
_KEY_ONLY_SED_ENV_RE = re.compile(r"^s([/|#,:])=\.\*(?:\$)?\1\1g?$")

#: Strict allowlist for key-only ``awk`` env extractors (``{print $1}``).
_KEY_ONLY_AWK_ENV_RE = re.compile(r"^\{\s*print\s+\$1\s*;?\s*\}$")
_KEY_ONLY_AWK_BEGIN_ENV_RE = re.compile(
    r"^BEGIN\s*\{\s*FS\s*=\s*['\"]=['\"]\s*;?\s*\}\s*\{\s*print\s+\$1\s*;?\s*\}$"
)

#: Maximum recursion depth for nested substitutions / ``sh -c``.
_MAX_DEPTH = 6


@dataclass(frozen=True)
class _Taint:
    """Secret provenance flowing across stages, variables, and same-command files."""

    #: One of ``decoded-value``, ``secret-object``, ``env-dump``, ``env-dump-filtered``,
    #: ``bare-env``, ``lop-value``.
    kind: str
    source_label: str
    #: True when bare top-level stdout of this source itself dumps raw decoded secret bytes.
    is_single_decoder: bool = False
    #: Name of the fail-open transform / slicing step that mutated this taint, if any.
    transformed_by: str = ""


def _device_norm(path: str) -> str:
    parts = [seg for seg in path.split("/") if seg not in ("", ".")]
    if not parts:
        return "/" if path.startswith("/") else path
    return ("/" if path.startswith("/") else "") + "/".join(parts)


def _word_text(word: _Word) -> str:
    return "".join(piece.text for piece in word.pieces if piece.kind != "subst")


def _format_refusal(source_label: str, sink_label: str) -> str:
    from local_operator.guardrails.check import BLOCK_MARKER, REFUSAL_SCOPE

    return (
        f"{BLOCK_MARKER} {SECRET_TRANSFORM_RULE} (block): this bash command pipes or captures "
        f"secret material ({source_label}) into a fail-open text transform or print sink "
        f"({sink_label}). Text transforms like `sed`, `awk`, `cut`, `tr`, or parameter slicing "
        "fail OPEN when a pattern does not match, leaking raw credentials into the transcript "
        "where output redaction cannot recognize mutated fragments. Nothing was run.\n"
        "Use a safe, structured alternative instead:\n"
        "  - Inspect shape/metadata without printing raw bytes: "
        "`<source> | lop secret inspect` (or `lop secret inspect NAME` for stored secrets)\n"
        "  - List key names only: `kubectl get secret NAME -o jsonpath='{.data}' | jq 'keys'` "
        "or `env | cut -d= -f1`\n"
        "  - Consume the credential directly: pass `$(...)` or pipe straight into the target "
        "tool (`mongosh`, `psql`, `curl`, `lop secret run --secret NAME -- <cmd>`).\n"
        "Rewriting this command to use `lop secret inspect`, key-only `jq 'keys'`/`cut -d= -f1`, "
        "or direct consumer interpolation is the prescribed safe path (a new action, not a "
        "reroute). Do not re-spell the text transform (`awk`/`perl`/`python -c`/`cut`/`tr`) to "
        f"inspect raw bytes. {REFUSAL_SCOPE}"
    )


def _is_key_only_jq_yq(args: Sequence[str], taint: _Taint) -> bool:
    """True when ``jq``/``yq`` prints strictly key names and never values."""
    if taint.kind == "secret-object":
        allow_aws_only = False
    elif taint.kind == "decoded-value" and "aws secretsmanager" in taint.source_label:
        allow_aws_only = True
    else:
        return False

    skip_next = False
    program: str | None = None
    for arg in args:
        if skip_next:
            skip_next = False
            continue
        if arg in ("-f", "--from-file"):
            # Program comes from an external file we cannot verify.
            return False
        if arg in ("--indent", "--arg", "--argjson", "--rawfile", "--slurpfile", "-o", "-p"):
            skip_next = True
            continue
        if arg == "--":
            continue
        if arg.startswith("-") and arg != "-":
            continue
        if program is None:
            program = arg
        else:
            # Extra positional arguments are input files, not another filter.
            break

    if program is None:
        return False
    prog = program.strip()
    if "," in prog:
        return False
    if allow_aws_only:
        return bool(_KEY_ONLY_JQ_AWS_JSON_RE.fullmatch(prog))
    return bool(_KEY_ONLY_JQ_OBJECT_RE.fullmatch(prog))


def _jq_program_text(args: Sequence[str]) -> str:
    skip_next = False
    for arg in args:
        if skip_next:
            skip_next = False
            continue
        if arg in ("--indent", "--arg", "--argjson", "--rawfile", "--slurpfile", "-o", "-p", "-f"):
            skip_next = True
            continue
        if arg == "--" or (arg.startswith("-") and arg != "-"):
            continue
        return arg
    return ""


def _is_key_only_env_extractor(command: str, args: Sequence[str]) -> bool:
    """True when ``cut``/``awk``/``sed`` prints strictly ``KEY`` names from ``KEY=VALUE``."""
    if command == "cut":
        delim: str | None = None
        fields: str | None = None
        idx = 0
        while idx < len(args):
            arg = args[idx]
            if arg in ("-s", "--only-delimited", "--"):
                idx += 1
                continue
            if arg == "--complement" or arg.startswith(("-b", "-c", "--bytes", "--characters")):
                return False
            if arg == "-d":
                if idx + 1 >= len(args):
                    return False
                delim = args[idx + 1]
                idx += 2
                continue
            if arg.startswith("-d") and len(arg) > 2:
                delim = arg[2:]
                idx += 1
                continue
            if arg.startswith("--delimiter="):
                delim = arg.split("=", 1)[1]
                idx += 1
                continue
            if arg == "--delimiter":
                if idx + 1 >= len(args):
                    return False
                delim = args[idx + 1]
                idx += 2
                continue
            if arg == "-f":
                if idx + 1 >= len(args):
                    return False
                fields = args[idx + 1]
                idx += 2
                continue
            if arg.startswith("-f") and len(arg) > 2:
                fields = arg[2:]
                idx += 1
                continue
            if arg.startswith("--fields="):
                fields = arg.split("=", 1)[1]
                idx += 1
                continue
            if arg == "--fields":
                if idx + 1 >= len(args):
                    return False
                fields = args[idx + 1]
                idx += 2
                continue
            if arg.startswith("-"):
                return False
            idx += 1
        return delim == "=" and fields == "1"

    if command in ("awk", "gawk", "mawk", "nawk"):
        fs_eq = False
        program: str | None = None
        idx = 0
        while idx < len(args):
            arg = args[idx]
            if arg in ("-f", "--file"):
                return False
            if arg == "-F":
                if idx + 1 >= len(args):
                    return False
                fs_eq = args[idx + 1] == "="
                idx += 2
                continue
            if arg.startswith("-F") and len(arg) > 2:
                fs_eq = arg[2:] == "="
                idx += 1
                continue
            if arg == "-v":
                if idx + 1 >= len(args):
                    return False
                if args[idx + 1] == "FS==":
                    fs_eq = True
                idx += 2
                continue
            if arg.startswith("-v"):
                if arg[2:] == "FS==":
                    fs_eq = True
                idx += 1
                continue
            if arg.startswith("-"):
                return False
            if program is None:
                program = arg.strip()
            idx += 1
        if program is None:
            return False
        if fs_eq and _KEY_ONLY_AWK_ENV_RE.fullmatch(program):
            return True
        return bool(_KEY_ONLY_AWK_BEGIN_ENV_RE.fullmatch(program))

    if command in ("sed", "gsed"):
        scripts: list[str] = []
        idx = 0
        while idx < len(args):
            arg = args[idx]
            if arg in ("-E", "-r", "--regexp-extended", "--"):
                idx += 1
                continue
            if arg == "-e":
                if idx + 1 >= len(args):
                    return False
                scripts.append(args[idx + 1].strip())
                idx += 2
                continue
            if arg.startswith("-e") and len(arg) > 2:
                scripts.append(arg[2:].strip())
                idx += 1
                continue
            if arg.startswith("-"):
                return False
            if not scripts:
                scripts.append(arg.strip())
            idx += 1
        return len(scripts) == 1 and bool(_KEY_ONLY_SED_ENV_RE.fullmatch(scripts[0]))

    return False


def _is_base64_decode(command: str, args: Sequence[str]) -> bool:
    if command == "base64":
        for arg in args:
            if arg in ("-d", "--decode", "-D"):
                return True
            if (
                arg.startswith("-")
                and not arg.startswith("--")
                and ("d" in arg[1:] or "D" in arg[1:])
            ):
                return True
        return False
    if command == "openssl":
        has_b64 = any(arg in ("base64", "-base64", "-a") for arg in args)
        has_dec = any(arg in ("-d", "-decode") for arg in args)
        return has_b64 and has_dec
    return False


def _is_in_place_sed(command: str, args: Sequence[str]) -> bool:
    if command not in ("sed", "gsed"):
        return False
    return any(
        arg == "-i"
        or arg.startswith("--in-place")
        or (arg.startswith("-") and not arg.startswith("--") and "i" in arg[1:])
        for arg in args
    )


def _extract_shell_c_script(args: Sequence[str]) -> str | None:
    for idx, arg in enumerate(args):
        if arg == "--":
            break
        if _SHELL_C_FLAG_RE.fullmatch(arg) and idx + 1 < len(args):
            return args[idx + 1]
    return None


def _extract_inline_interpreter_code(command: str, args: Sequence[str]) -> tuple[str | None, bool]:
    """Return ``(inline_code, always_prints)`` for python/node/ruby/perl."""
    if command in ("python", "python3") or _VERSIONED_PYTHON_RE.fullmatch(command):
        for idx, arg in enumerate(args):
            if arg == "--":
                break
            if arg == "-c" and idx + 1 < len(args):
                return args[idx + 1], False
            if arg.startswith("-c") and len(arg) > 2:
                return arg[2:], False
            if arg.startswith("-") and not arg.startswith("--") and "c" in arg[1:]:
                if idx + 1 < len(args):
                    return args[idx + 1], False
        return None, False

    if command in ("node", "nodejs"):
        for idx, arg in enumerate(args):
            if arg == "--":
                break
            if arg in ("-e", "--eval") and idx + 1 < len(args):
                return args[idx + 1], False
            if arg in ("-p", "--print") and idx + 1 < len(args):
                return args[idx + 1], True
            if arg.startswith("--eval="):
                return arg.split("=", 1)[1], False
            if arg.startswith("--print="):
                return arg.split("=", 1)[1], True
        return None, False

    if command == "ruby":
        codes: list[str] = []
        always_print = False
        idx = 0
        while idx < len(args):
            arg = args[idx]
            if arg == "--":
                break
            if arg == "-p":
                always_print = True
            elif arg == "-e" and idx + 1 < len(args):
                codes.append(args[idx + 1])
                idx += 2
                continue
            elif arg.startswith("-e") and len(arg) > 2:
                codes.append(arg[2:])
            idx += 1
        return ("\n".join(codes) if codes else None), always_print

    if command == "perl":
        codes = []
        always_print = False
        idx = 0
        while idx < len(args):
            arg = args[idx]
            if arg == "--":
                break
            if arg.startswith("-") and not arg.startswith("--"):
                if "p" in arg[1:]:
                    always_print = True
                if "e" in arg[1:] or "E" in arg[1:]:
                    if arg in ("-e", "-E") and idx + 1 < len(args):
                        codes.append(args[idx + 1])
                        idx += 2
                        continue
                    # Clustered e.g. `-pe` followed by script token
                    if idx + 1 < len(args):
                        codes.append(args[idx + 1])
                        idx += 2
                        continue
            idx += 1
        return ("\n".join(codes) if codes else None), always_print

    return None, False


def _inline_code_prints(command: str, code: str, always_prints: bool) -> bool:
    if always_prints:
        return True
    if command in ("python", "python3") or _VERSIONED_PYTHON_RE.fullmatch(command):
        return bool(_PYTHON_PRINT_RE.search(code))
    if command in ("node", "nodejs"):
        return bool(_NODE_PRINT_RE.search(code))
    if command == "ruby":
        return bool(_RUBY_PRINT_RE.search(code))
    if command == "perl":
        return bool(_PERL_PRINT_RE.search(code))
    return False


def _is_grep_credential_filter(args: Sequence[str]) -> bool:
    """True when ``grep``/``rg`` patterns target credential variable names."""
    parts: list[str] = []
    idx = 0
    while idx < len(args):
        arg = args[idx]
        if arg in ("-e", "--regexp") and idx + 1 < len(args):
            parts.append(args[idx + 1])
            idx += 2
            continue
        if arg.startswith("--regexp="):
            parts.append(arg.split("=", 1)[1])
            idx += 1
            continue
        if arg in ("-f", "--file", "-m", "--max-count", "-A", "-B", "-C"):
            idx += 2
            continue
        if arg.startswith("-"):
            idx += 1
            continue
        parts.append(arg)
        idx += 1
    return any(_CREDENTIAL_GREP_RE.search(part) for part in parts)


def _strip_wrappers(words: list[_Word]) -> tuple[list[_Word], list[_Word]]:
    """Strip prefix keywords, inline assignments, and precommand wrappers.

    Returns ``(inline_assignments, remaining_command_words)``.
    """
    assignments: list[_Word] = []
    idx = 0
    n = len(words)
    while idx < n:
        text = _word_text(words[idx]).strip()
        if text in _PREFIX_TOKENS:
            idx += 1
            continue
        if _ASSIGNMENT_RE.match(text):
            assignments.append(words[idx])
            idx += 1
            continue
        base = text.rsplit("/", 1)[-1].lower()
        if base not in _WRAPPERS:
            break
        arg_flags, positional_count = _WRAPPERS[base]
        # Bare `env` (with no command word following flags/assignments) IS a command, not a wrapper.
        probe = idx + 1
        extra_assigns: list[_Word] = []
        pos_seen = 0
        env_split = False
        while probe < n:
            tok = _word_text(words[probe]).strip()
            if tok == "--":
                probe += 1
                break
            if base == "env" and tok in ("-S", "--split-string"):
                env_split = True
                break
            if base == "env" and _ASSIGNMENT_RE.match(tok):
                extra_assigns.append(words[probe])
                probe += 1
                continue
            if tok.startswith("-") and len(tok) > 1:
                if tok in arg_flags and probe + 1 < n:
                    probe += 2
                else:
                    probe += 1
                continue
            if pos_seen < positional_count:
                pos_seen += 1
                probe += 1
                continue
            break
        if env_split or probe >= n:
            # No wrapped command follows (e.g. bare `env` or `env -i`): keep as the command.
            break
        assignments.extend(extra_assigns)
        idx = probe
    return assignments, words[idx:]


class _Analyzer:
    """Single-pass left-to-right shell taint analyzer."""

    def __init__(self) -> None:
        self.tainted_vars: dict[str, _Taint] = {}
        self.tainted_paths: dict[str, _Taint] = {}
        self.hit: tuple[str, str] | None = None

    def _record_hit(self, source_label: str, sink_label: str) -> None:
        if self.hit is None:
            self.hit = (source_label, sink_label)

    def analyze(
        self,
        text: str,
        *,
        in_subst: bool = False,
        pipe_in: _Taint | None = None,
        in_secret_run: bool = False,
        in_container_exec: bool = False,
        depth: int = 0,
    ) -> _Taint | None:
        if depth > _MAX_DEPTH or self.hit is not None:
            return None
        try:
            tokens = tokenize_shell(text)
        except LexFault:
            return None

        # Split tokens into sequential pipelines of stages, attaching heredoc
        # `_Body` tokens (emitted right after `\n`) back to the exact stage
        # whose `<<` / `<<-` operator introduced them.
        pipelines: list[list[list[_Word | _Op | _Body]]] = []
        cur_pipeline: list[list[_Word | _Op | _Body]] = []
        cur_stage: list[_Word | _Op | _Body] = []
        pending_heredocs: list[list[_Word | _Op | _Body]] = []
        for item in tokens:
            if isinstance(item, _Body):
                if pending_heredocs:
                    pending_heredocs.pop(0).append(item)
                continue
            if isinstance(item, _Op) and item.text in STAGE_ENDS:
                if cur_stage:
                    cur_pipeline.append(cur_stage)
                    cur_stage = []
                if cur_pipeline:
                    pipelines.append(cur_pipeline)
                    cur_pipeline = []
            elif isinstance(item, _Op) and item.text in ("|", "|&"):
                if cur_stage:
                    cur_pipeline.append(cur_stage)
                    cur_stage = []
            else:
                cur_stage.append(item)
                if isinstance(item, _Op) and item.text in ("<<", "<<-"):
                    pending_heredocs.append(cur_stage)
        if cur_stage:
            cur_pipeline.append(cur_stage)
        if cur_pipeline:
            pipelines.append(cur_pipeline)

        last_output: _Taint | None = None
        for stages in pipelines:
            if self.hit is not None:
                return None

            stage_in = pipe_in
            for idx, st in enumerate(stages):
                if self.hit is not None:
                    return None
                writes_to_pipe = idx < len(stages) - 1
                stage_in = self._analyze_stage(
                    st,
                    pipe_in=stage_in,
                    writes_to_pipe=writes_to_pipe,
                    in_subst=in_subst,
                    in_secret_run=in_secret_run,
                    in_container_exec=in_container_exec,
                    depth=depth,
                )
            if stage_in is not None:
                last_output = stage_in
            pipe_in = None
        return last_output

    def _extract_redirections(self, stage: Sequence[_Word | _Op | _Body]) -> tuple[
        set[int],
        bool,
        str | None,
        bool,
        list[_Word],
        list[str],
        list[_Body],
    ]:
        """Extract redirections, stdout destination, stdin words/paths, and heredoc bodies."""
        redir_indices: set[int] = set()
        stdout_discarded = False
        stdout_file: str | None = None
        to_stderr = False
        stdin_words: list[_Word] = []
        stdin_paths: list[str] = []
        bodies: list[_Body] = [item for item in stage if isinstance(item, _Body)]

        i = 0
        n = len(stage)
        while i < n:
            item = stage[i]
            if isinstance(item, _Op) and item.text in REDIRECTS:
                op = item.text
                redir_indices.add(i)
                fd = "0" if op.startswith("<") else "1"
                if i > 0:
                    prev = stage[i - 1]
                    if isinstance(prev, _Word) and prev.span[1] == item.span[0]:
                        prev_txt = _word_text(prev).strip()
                        if prev_txt.isdigit() or (
                            prev_txt.startswith("{") and prev_txt.endswith("}")
                        ):
                            fd = prev_txt
                            redir_indices.add(i - 1)
                target: _Word | None = None
                if i + 1 < n:
                    nxt = stage[i + 1]
                    if isinstance(nxt, _Word):
                        target = nxt
                        redir_indices.add(i + 1)
                        i += 2
                    else:
                        i += 1
                else:
                    i += 1
                if target is None:
                    continue
                target_txt = _word_text(target).strip()
                if op == "<<<":
                    stdin_words.append(target)
                elif op == "<":
                    if any(p.kind == "subst" for p in target.pieces):
                        stdin_words.append(target)
                    else:
                        stdin_paths.append(target_txt)
                elif op in (">", ">>", ">|", "&>", "&>>"):
                    if op in ("&>", "&>>") or fd == "1":
                        dev = _device_norm(target_txt)
                        if dev in _DISCARD_DEVICES:
                            stdout_discarded = True
                            stdout_file = None
                            to_stderr = False
                        elif dev in _STDOUT_DEVICES:
                            stdout_discarded = False
                            stdout_file = None
                        elif dev in _STDERR_DEVICES:
                            to_stderr = True
                            stdout_discarded = False
                            stdout_file = None
                        else:
                            stdout_file = os.path.normpath(target_txt)
                            stdout_discarded = False
                            to_stderr = False
                elif op == ">&" and fd == "1":
                    if target_txt == "2":
                        to_stderr = True
                    elif target_txt == "-":
                        stdout_discarded = True
            else:
                i += 1

        return (
            redir_indices,
            stdout_discarded,
            stdout_file,
            to_stderr,
            stdin_words,
            stdin_paths,
            bodies,
        )

    def _eval_word_taint(
        self,
        word: _Word,
        *,
        depth: int,
        extra_vars: dict[str, _Taint] | None = None,
    ) -> tuple[_Taint | None, bool]:
        """Evaluate substitutions and variable references in ``word``.

        Returns ``(taint, used_parameter_slicing)``.
        """
        found_taint: _Taint | None = None
        sliced = False
        for piece in word.pieces:
            if piece.kind == "subst":
                sub_taint = self.analyze(piece.text, in_subst=True, depth=depth + 1)
                if self.hit is not None:
                    return None, False
                if sub_taint is not None:
                    found_taint = _merge_taint(found_taint, sub_taint)
            elif piece.kind == "expand":
                for match in _VAR_REF_RE.finditer(piece.text):
                    var_name = match.group(1) or match.group(2)
                    if not var_name:
                        continue
                    var_taint = (extra_vars or {}).get(var_name) or self.tainted_vars.get(var_name)
                    if var_taint is None:
                        continue
                    if is_respelling_expansion(piece.text, match):
                        sliced = True
                        var_taint = replace(
                            var_taint,
                            transformed_by=var_taint.transformed_by or "parameter-slicing",
                        )
                    found_taint = _merge_taint(found_taint, var_taint)
        return found_taint, sliced

    def _eval_body_taint(self, body: _Body, *, depth: int) -> _Taint | None:
        found: _Taint | None = None
        piece = body.piece
        if piece.kind != "expand":
            return None
        for match in _VAR_REF_RE.finditer(piece.text):
            var_name = match.group(1) or match.group(2)
            if not var_name:
                continue
            var_taint = self.tainted_vars.get(var_name)
            if var_taint is not None:
                if is_respelling_expansion(piece.text, match):
                    var_taint = replace(
                        var_taint,
                        transformed_by=var_taint.transformed_by or "parameter-slicing",
                    )
                found = _merge_taint(found, var_taint)
        return found

    def _file_arg_taint(self, arg_texts: Sequence[str]) -> _Taint | None:
        for arg in arg_texts:
            if not arg or arg.startswith("-"):
                continue
            norm = os.path.normpath(arg)
            if norm in self.tainted_paths:
                return self.tainted_paths[norm]
        return None

    def _bind_assignment(self, word: _Word, *, depth: int, target_map: dict[str, _Taint]) -> None:
        text = _word_text(word)
        match = _ASSIGNMENT_RE.match(text)
        if match is None:
            return
        var_name = match.group(1)
        taint, sliced = self._eval_word_taint(word, depth=depth)
        if self.hit is not None:
            return
        if taint is not None and taint.kind != "bare-env":
            if sliced and not taint.transformed_by:
                taint = replace(taint, transformed_by="parameter-slicing")
            target_map[var_name] = taint
        else:
            target_map.pop(var_name, None)

    def _analyze_stage(
        self,
        stage: list[_Word | _Op | _Body],
        *,
        pipe_in: _Taint | None,
        writes_to_pipe: bool,
        in_subst: bool,
        in_secret_run: bool,
        in_container_exec: bool,
        depth: int,
    ) -> _Taint | None:
        (
            redir_indices,
            stdout_discarded,
            stdout_file,
            to_stderr,
            stdin_words,
            stdin_paths,
            bodies,
        ) = self._extract_redirections(stage)

        # Compute stdin taint from pipe, `< tainted_file`, `< <(source)`, `<<< "$raw"`, heredoc.
        stdin_taint: _Taint | None = pipe_in
        for sw in stdin_words:
            wt, _ = self._eval_word_taint(sw, depth=depth)
            if self.hit is not None:
                return None
            if wt is not None:
                stdin_taint = _merge_taint(stdin_taint, wt)
        for sp in stdin_paths:
            norm = os.path.normpath(sp)
            if norm in self.tainted_paths:
                stdin_taint = _merge_taint(stdin_taint, self.tainted_paths[norm])
        for body in bodies:
            bt = self._eval_body_taint(body, depth=depth)
            if bt is not None:
                stdin_taint = _merge_taint(stdin_taint, bt)

        words = [
            item
            for idx, item in enumerate(stage)
            if isinstance(item, _Word) and idx not in redir_indices
        ]
        # Drop comment words (unquoted `# ...` runs emitted by the lexer have
        # exact span length, unlike single-quoted `'#...'` or escaped `\#...`).
        words = [
            w
            for w in words
            if not (
                len(w.pieces) == 1
                and w.pieces[0].kind == "literal"
                and w.pieces[0].text.startswith("#")
                and len(w.pieces[0].text) == (w.pieces[0].span[1] - w.pieces[0].span[0])
            )
        ]
        if not words:
            return None

        inline_assigns, cmd_words = _strip_wrappers(words)

        # Stage consisting solely of variable assignments: `raw="$(source)"`.
        if not cmd_words:
            for assign_word in inline_assigns:
                self._bind_assignment(assign_word, depth=depth, target_map=self.tainted_vars)
            return None

        # Transient env bindings attached to this stage (`FOO=$(source) cmd`).
        transient_vars: dict[str, _Taint] = {}
        for assign_word in inline_assigns:
            self._bind_assignment(assign_word, depth=depth, target_map=transient_vars)
            if self.hit is not None:
                return None

        cmd_word = cmd_words[0]
        arg_words = cmd_words[1:]
        cmd_raw = _word_text(cmd_word).strip()
        command = cmd_raw.rsplit("/", 1)[-1].lower()
        arg_texts = [_word_text(w) for w in arg_words]

        # Reaches visible stdout/stderr?
        reaches_stdout = (
            not in_subst and not writes_to_pipe and not stdout_discarded and stdout_file is None
        ) or to_stderr

        # --- 1. Binding builtins (`export raw="$(source)"`, `declare`, `local`, `readonly`) ---
        if command in _BINDING_BUILTINS:
            printing_flag = any(
                a == "-p" or (a.startswith("-") and not a.startswith("--") and "p" in a[1:])
                for a in arg_texts
            )
            operands = [w for w, t in zip(arg_words, arg_texts) if not t.startswith("-")]
            if not operands or printing_flag:
                # `declare -p raw` or bare `export -p` printing a tainted variable.
                if operands:
                    for op_w in operands:
                        vname = _word_text(op_w).split("=", 1)[0]
                        vt = transient_vars.get(vname) or self.tainted_vars.get(vname)
                        if vt is not None and vt.kind not in ("bare-env", "lop-value"):
                            if reaches_stdout:
                                self._record_hit(vt.source_label, command)
                            return vt
                return None
            for op_w in operands:
                op_t = _word_text(op_w)
                if _ASSIGNMENT_RE.match(op_t):
                    self._bind_assignment(op_w, depth=depth, target_map=self.tainted_vars)
                    if self.hit is not None:
                        return None
            return None

        # --- 2. `read` / `mapfile` / `readarray` binding stdin into variables ---
        if command in _READ_BUILTINS:
            skip_next = False
            var_names: list[str] = []
            for arg in arg_texts:
                if skip_next:
                    skip_next = False
                    continue
                if arg in ("-d", "-n", "-N", "-p", "-t", "-u", "-a", "-i"):
                    if arg == "-a":
                        skip_next = False
                    else:
                        skip_next = True
                    continue
                if arg.startswith("-"):
                    continue
                var_names.append(arg)
            if stdin_taint is not None and stdin_taint.kind != "bare-env":
                for vn in var_names or ["REPLY"]:
                    self.tainted_vars[vn] = stdin_taint
            else:
                for vn in var_names:
                    self.tainted_vars.pop(vn, None)
            return None

        # --- 3. Safe sinks (`lop secret inspect`, `LENGTH_ONLY`, key-only `jq`/`yq`, env) ---
        if is_secret_inspect_stage(stage):
            # Ensure no tainted secret entered `lop secret inspect`'s own argv.
            arg_taint, _ = self._eval_args_taint(arg_words, depth=depth, extra_vars=transient_vars)
            if self.hit is not None:
                return None
            if arg_taint is not None and arg_taint.kind not in ("bare-env", "lop-value"):
                # Passing raw secret bytes as NAME argument to `lop secret inspect` leaks in stderr.
                if reaches_stdout:
                    self._record_hit(arg_taint.source_label, "lop secret inspect argv")
            return None

        if command in LENGTH_ONLY:
            # Evaluate any nested substitutions just in case, then clear taint.
            self._eval_args_taint(arg_words, depth=depth, extra_vars=transient_vars)
            return None

        if command in _JQ_YQ_COMMANDS and stdin_taint is not None:
            if _is_key_only_jq_yq(arg_texts, stdin_taint):
                return None

        if (
            stdin_taint is not None
            and stdin_taint.kind in ("env-dump", "env-dump-filtered", "bare-env")
            and not stdin_taint.transformed_by
            and _is_key_only_env_extractor(command, arg_texts)
        ):
            return None

        # --- 4. Shell sub-invocations (`sh -c '...'`, `bash -c '...'`) ---
        if command in _SHELL_INTERPRETERS:
            inner_script = _extract_shell_c_script(arg_texts)
            if inner_script is not None:
                saved = dict(self.tainted_vars)
                self.tainted_vars.update(transient_vars)
                try:
                    out = self.analyze(
                        inner_script,
                        in_subst=in_subst
                        or writes_to_pipe
                        or stdout_file is not None
                        or stdout_discarded,
                        pipe_in=stdin_taint,
                        in_secret_run=in_secret_run,
                        in_container_exec=in_container_exec,
                        depth=depth + 1,
                    )
                finally:
                    self.tainted_vars = saved
                if self.hit is not None:
                    return None
                if out is not None and stdout_file is not None:
                    self.tainted_paths[stdout_file] = out
                    return None
                if stdout_discarded:
                    return None
                return out

        # --- 5. Evaluate nested substitutions & variable references in args FIRST ---
        arg_taint, arg_sliced = self._eval_args_taint(
            arg_words, depth=depth, extra_vars=transient_vars
        )
        if self.hit is not None:
            return None

        # --- 6. Check if this stage IS a secret source ---
        src_taint = self._classify_source(
            command,
            arg_words,
            arg_texts,
            in_secret_run=in_secret_run,
            in_container_exec=in_container_exec,
            depth=depth,
            writes_to_pipe=writes_to_pipe,
            in_subst=in_subst,
            stdout_discarded=stdout_discarded,
            stdout_file=stdout_file,
            to_stderr=to_stderr,
        )
        if self.hit is not None:
            return None
        if src_taint is not None:
            if src_taint.is_single_decoder and reaches_stdout:
                self._record_hit(src_taint.source_label, "stderr" if to_stderr else "bare stdout")
                return None
            if stdout_file is not None:
                self.tainted_paths[stdout_file] = src_taint
                return None
            if stdout_discarded:
                return None
            return src_taint

        # --- 7. `base64` / `openssl base64` (decode upgrades; encode transforms) ---
        if command in ("base64", "openssl"):
            flow = _merge_taint(stdin_taint, self._file_arg_taint(arg_texts))
            if flow is not None and flow.kind != "bare-env":
                if _is_base64_decode(command, arg_texts):
                    decoded = _Taint(
                        kind="decoded-value",
                        source_label=f"{flow.source_label} | base64 -d",
                        is_single_decoder=True,
                        transformed_by=flow.transformed_by,
                    )
                    if reaches_stdout:
                        self._record_hit(
                            decoded.source_label, "stderr" if to_stderr else "bare stdout"
                        )
                        return None
                    if stdout_file is not None:
                        self.tainted_paths[stdout_file] = decoded
                        return None
                    if stdout_discarded:
                        return None
                    return decoded
                if command == "base64":
                    # Re-encoding an already-decoded or secret value with `base64` defeats masking.
                    out = replace(flow, transformed_by=flow.transformed_by or "base64")
                    if reaches_stdout:
                        self._record_hit(flow.source_label, out.transformed_by)
                        return None
                    if stdout_file is not None:
                        self.tainted_paths[stdout_file] = out
                        return None
                    if stdout_discarded:
                        return None
                    return out

        # --- 8. `jq` / `yq` (non-key-only): preserve taint across pipe/subst, block bare stdout ---
        if command in _JQ_YQ_COMMANDS:
            flow = _merge_taint(stdin_taint, self._file_arg_taint(arg_texts))
            if flow is not None and flow.kind != "bare-env":
                prog = _jq_program_text(arg_texts)
                if "@base64d" in prog:
                    flow = _Taint(
                        kind="decoded-value",
                        source_label=f"{flow.source_label} | {command} @base64d",
                        is_single_decoder=True,
                        transformed_by=flow.transformed_by,
                    )
                if reaches_stdout:
                    self._record_hit(flow.source_label, flow.transformed_by or command)
                    return None
                if stdout_file is not None:
                    self.tainted_paths[stdout_file] = flow
                    return None
                if stdout_discarded:
                    return None
                return flow

        # --- 9. `grep` / `egrep` / `fgrep` / `rg` ---
        if command in _GREP_COMMANDS:
            flow = _merge_taint(stdin_taint, self._file_arg_taint(arg_texts))
            if flow is not None:
                if flow.kind == "bare-env":
                    if not _is_grep_credential_filter(arg_texts):
                        return None
                    filtered = _Taint(
                        kind="env-dump-filtered",
                        source_label=f"{flow.source_label} | {command}",
                    )
                    if stdout_file is not None:
                        self.tainted_paths[stdout_file] = filtered
                        return None
                    if stdout_discarded:
                        return None
                    return filtered
                out = replace(flow, transformed_by=flow.transformed_by or command)
                if reaches_stdout:
                    self._record_hit(flow.source_label, out.transformed_by)
                    return None
                if stdout_file is not None:
                    self.tainted_paths[stdout_file] = out
                    return None
                if stdout_discarded:
                    return None
                return out

        # --- 10. Fail-open text transforms (`sed`, `awk`, `cut`, `tr`, `rev`, `xxd`, ...) ---
        if command in _FAIL_OPEN_TRANSFORMS:
            if _is_in_place_sed(command, arg_texts):
                return None
            # For `perl`, check whether inline `-e` prints before blocking.
            if command == "perl":
                code, always_prints = _extract_inline_interpreter_code(command, arg_texts)
                if code is not None and not _inline_code_prints(command, code, always_prints):
                    return None
            flow = _merge_taint(
                _merge_taint(stdin_taint, self._file_arg_taint(arg_texts)), arg_taint
            )
            if flow is not None and flow.kind != "bare-env":
                out = replace(flow, transformed_by=flow.transformed_by or command)
                if reaches_stdout:
                    self._record_hit(flow.source_label, out.transformed_by)
                    return None
                if stdout_file is not None:
                    self.tainted_paths[stdout_file] = out
                    return None
                if stdout_discarded:
                    return None
                return out

        # --- 11. Inline interpreters (`python`/`python3`/`node`/`ruby`) that print ---
        if command in (
            "python",
            "python3",
            "node",
            "nodejs",
            "ruby",
        ) or _VERSIONED_PYTHON_RE.fullmatch(command):
            code, always_prints = _extract_inline_interpreter_code(command, arg_texts)
            if code is not None and _inline_code_prints(command, code, always_prints):
                # Check taint from stdin, file args, argv, env, or tainted paths in code.
                flow = _merge_taint(
                    _merge_taint(stdin_taint, self._file_arg_taint(arg_texts)), arg_taint
                )
                for tv in transient_vars.values():
                    if tv.kind != "bare-env":
                        flow = _merge_taint(flow, tv)
                if flow is None:
                    for vname, vt in self.tainted_vars.items():
                        if vt.kind != "bare-env" and re.search(rf"\b{re.escape(vname)}\b", code):
                            flow = _merge_taint(flow, vt)
                if flow is None:
                    for path_key, path_taint in self.tainted_paths.items():
                        if path_key in code:
                            flow = _merge_taint(flow, path_taint)
                if flow is not None and flow.kind != "bare-env":
                    flag = "-c" if command.startswith("python") else "-e"
                    sink = flow.transformed_by or f"{command} {flag}"
                    out = replace(flow, transformed_by=sink)
                    if reaches_stdout:
                        self._record_hit(flow.source_label, sink)
                        return None
                    if stdout_file is not None:
                        self.tainted_paths[stdout_file] = out
                        return None
                    if stdout_discarded:
                        return None
                    return out
            return None

        # --- 12. Verbatim emitters (`echo`, `printf`, `cat`, `tee`, `sort`, `uniq`, ...) ---
        if command in EMITTERS:
            # Handle `printf -v DEST ...` (writes to a shell variable, not stdout).
            if command == "printf" and len(arg_texts) >= 2 and arg_texts[0] == "-v":
                dest_var = arg_texts[1]
                if arg_taint is not None and arg_taint.kind != "bare-env":
                    self.tainted_vars[dest_var] = arg_taint
                else:
                    self.tainted_vars.pop(dest_var, None)
                return None

            flow = _merge_taint(
                _merge_taint(stdin_taint, self._file_arg_taint(arg_texts)), arg_taint
            )
            if flow is None:
                return None
            if flow.kind == "bare-env":
                # Ordinary `env | sort`, `env | uniq`, `env | cat` never block.
                return flow if writes_to_pipe else None

            is_transform = (
                bool(flow.transformed_by) or arg_sliced or stage_transforms(command, arg_texts)
            )
            sink_label = (
                flow.transformed_by
                if flow.transformed_by
                else ("parameter-slicing" if arg_sliced else command)
            )
            out = replace(flow, transformed_by=sink_label if is_transform else "")

            # `tee` writes both to its file operands AND stdout.
            if command == "tee":
                for arg in arg_texts:
                    if arg.startswith("-") or arg == "":
                        continue
                    dev = _device_norm(arg)
                    if dev in _STDERR_DEVICES:
                        self._record_hit(flow.source_label, sink_label)
                        return None
                    if dev not in _DISCARD_DEVICES and dev not in _STDOUT_DEVICES:
                        self.tainted_paths[os.path.normpath(arg)] = out

            if flow.kind == "lop-value" and not is_transform:
                # Verbatim `echo "$(lop secret get X)"` stays on `secret_sinks.py`'s
                # warn+preregister path; still propagate across pipes so `printf "$raw" | sed`
                # blocks at `sed`!
                if stdout_file is not None:
                    self.tainted_paths[stdout_file] = out
                    return None
                if stdout_discarded:
                    return None
                return out if (writes_to_pipe or in_subst) else None

            if reaches_stdout:
                self._record_hit(flow.source_label, sink_label)
                return None
            if stdout_file is not None:
                self.tainted_paths[stdout_file] = out
                return None
            if stdout_discarded:
                return None
            return out

        # --- 13. Real consumer (curl, psql, mongosh, docker login, lop secret set, ...) ---
        return None

    def _eval_args_taint(
        self,
        arg_words: Sequence[_Word],
        *,
        depth: int,
        extra_vars: dict[str, _Taint] | None = None,
    ) -> tuple[_Taint | None, bool]:
        found: _Taint | None = None
        sliced = False
        for w in arg_words:
            wt, ws = self._eval_word_taint(w, depth=depth, extra_vars=extra_vars)
            if self.hit is not None:
                return None, False
            if wt is not None:
                found = _merge_taint(found, wt)
            if ws:
                sliced = True
        return found, sliced

    def _classify_source(
        self,
        command: str,
        arg_words: Sequence[_Word],
        arg_texts: Sequence[str],
        *,
        in_secret_run: bool,
        in_container_exec: bool,
        depth: int,
        writes_to_pipe: bool,
        in_subst: bool,
        stdout_discarded: bool,
        stdout_file: str | None,
        to_stderr: bool,
    ) -> _Taint | None:
        # 1. Kubernetes (`kubectl` / `oc`)
        if command in ("kubectl", "oc"):
            return self._classify_kubectl(
                command,
                arg_texts,
                depth=depth,
                writes_to_pipe=writes_to_pipe,
                in_subst=in_subst,
                stdout_discarded=stdout_discarded,
                stdout_file=stdout_file,
                to_stderr=to_stderr,
            )

        # 2. Docker (`docker exec` / `docker run` running `env` / `printenv`)
        if command == "docker":
            return self._classify_docker(
                arg_texts,
                depth=depth,
                writes_to_pipe=writes_to_pipe,
                in_subst=in_subst,
                stdout_discarded=stdout_discarded,
                stdout_file=stdout_file,
                to_stderr=to_stderr,
            )

        # 3. AWS Secrets Manager / SSM Parameter Store
        if command == "aws":
            return self._classify_aws(arg_texts)

        # 4. GCP (`gcloud`)
        if command == "gcloud":
            return self._classify_gcloud(arg_texts)

        # 5. Vault / 1Password / macOS Keychain
        if command == "vault":
            return self._classify_vault(arg_texts)
        if command == "op":
            return self._classify_op(arg_texts)
        if command == "security":
            return self._classify_security(arg_texts)

        # 6. `lop secret` (`get` / `run`)
        lop_taint = self._classify_lop_secret(
            command,
            arg_texts,
            depth=depth,
            writes_to_pipe=writes_to_pipe,
            in_subst=in_subst,
            stdout_discarded=stdout_discarded,
            stdout_file=stdout_file,
            to_stderr=to_stderr,
        )
        if lop_taint is not None or self.hit is not None:
            return lop_taint

        # 7. Env dumpers (`printenv`, bare `env`, bare `set`)
        if command == "printenv":
            vars_requested = [a for a in arg_texts if not a.startswith("-")]
            if vars_requested:
                # Named `printenv VAR`: taint ONLY if VAR is credential-named (and not a count).
                cred_vars = [
                    v for v in vars_requested if is_credential_name(v) and not is_count_shaped(v)
                ]
                if cred_vars:
                    return _Taint(
                        kind="decoded-value",
                        source_label=f"printenv {cred_vars[0]}",
                        is_single_decoder=False,
                    )
                return None
            # Bare `printenv` (all env vars)
            if in_secret_run or in_container_exec:
                return _Taint(kind="env-dump", source_label="printenv")
            return _Taint(kind="bare-env", source_label="printenv")

        if command == "env":
            # Bare `env` (strip_wrappers already kept it only when no child command follows).
            if in_secret_run or in_container_exec:
                return _Taint(kind="env-dump", source_label="env")
            return _Taint(kind="bare-env", source_label="env")

        if command == "set":
            # Only bare `set` with zero arguments dumps vars (`set -euo pipefail` does not).
            if not arg_texts:
                if in_secret_run or in_container_exec:
                    return _Taint(kind="env-dump", source_label="set")
                return _Taint(kind="bare-env", source_label="set")
            return None

        return None

    def _classify_kubectl(
        self,
        command: str,
        args: Sequence[str],
        *,
        depth: int,
        writes_to_pipe: bool,
        in_subst: bool,
        stdout_discarded: bool,
        stdout_file: str | None,
        to_stderr: bool,
    ) -> _Taint | None:
        pos: list[str] = []
        output_val: str | None = None
        remote_cmd: list[str] = []
        idx = 0
        n = len(args)
        while idx < n:
            arg = args[idx]
            if arg == "--":
                remote_cmd = list(args[idx + 1 :])
                break
            if arg in ("-o", "--output"):
                if idx + 1 < n:
                    output_val = args[idx + 1]
                    idx += 2
                    continue
            if arg.startswith("-o") and len(arg) > 2:
                output_val = arg[2:].lstrip("=")
                idx += 1
                continue
            if arg.startswith("--output="):
                output_val = arg.split("=", 1)[1]
                idx += 1
                continue
            if arg in _KUBECTL_ARG_FLAGS and idx + 1 < n:
                idx += 2
                continue
            if arg.startswith("-"):
                idx += 1
                continue
            pos.append(arg)
            idx += 1

        if not pos:
            return None

        subcmd = pos[0].lower()
        # `kubectl exec ... -- env` / `kubectl exec ... -- sh -c 'env | ...'`
        if subcmd in ("exec", "run"):
            child = remote_cmd if remote_cmd else pos[2:]
            return self._classify_container_child(
                f"{command} {subcmd}",
                child,
                depth=depth,
                writes_to_pipe=writes_to_pipe,
                in_subst=in_subst,
                stdout_discarded=stdout_discarded,
                stdout_file=stdout_file,
                to_stderr=to_stderr,
            )

        # `kubectl get secret|secrets ...`
        if subcmd != "get" or len(pos) < 2 or output_val is None:
            return None
        resource = pos[1].lower()
        is_secret = (
            resource in ("secret", "secrets")
            or resource.startswith("secret/")
            or resource.startswith("secrets/")
        )
        if not is_secret:
            return None

        fmt_kind, _, expr = output_val.partition("=")
        fmt_kind = fmt_kind.lower()
        if fmt_kind not in _KUBECTL_SECRET_OUTPUTS:
            return None

        # Exclude metadata/type-only jsonpath / go-template / custom-columns expressions.
        if fmt_kind in ("jsonpath", "go-template", "custom-columns"):
            lower_expr = expr.lower()
            if (
                ".data" not in lower_expr
                and ".stringdata" not in lower_expr
                and "base64decode" not in lower_expr
                and (".metadata" in lower_expr or ".type" in lower_expr)
            ):
                return None

        if "base64decode" in output_val:
            return _Taint(
                kind="decoded-value",
                source_label=f"{command} get secret (base64decode)",
                is_single_decoder=True,
            )
        return _Taint(
            kind="secret-object",
            source_label=f"{command} get secret",
            is_single_decoder=False,
        )

    def _classify_docker(
        self,
        args: Sequence[str],
        *,
        depth: int,
        writes_to_pipe: bool,
        in_subst: bool,
        stdout_discarded: bool,
        stdout_file: str | None,
        to_stderr: bool,
    ) -> _Taint | None:
        idx = 0
        n = len(args)
        # Skip docker global flags before subcommand.
        while idx < n and args[idx].startswith("-"):
            if args[idx] in _DOCKER_ARG_FLAGS and idx + 1 < n:
                idx += 2
            else:
                idx += 1
        if idx >= n or args[idx].lower() not in ("exec", "run"):
            return None
        subcmd = args[idx].lower()
        idx += 1
        # Skip subcommand flags until container/image name, then collect remote command.
        container_seen = False
        child: list[str] = []
        while idx < n:
            arg = args[idx]
            if not container_seen:
                if arg in _DOCKER_ARG_FLAGS and idx + 1 < n:
                    idx += 2
                    continue
                if arg.startswith("-"):
                    idx += 1
                    continue
                container_seen = True
                idx += 1
                continue
            child = list(args[idx:])
            break
        return self._classify_container_child(
            f"docker {subcmd}",
            child,
            depth=depth,
            writes_to_pipe=writes_to_pipe,
            in_subst=in_subst,
            stdout_discarded=stdout_discarded,
            stdout_file=stdout_file,
            to_stderr=to_stderr,
        )

    def _classify_container_child(
        self,
        prefix_label: str,
        child: Sequence[str],
        *,
        depth: int,
        writes_to_pipe: bool,
        in_subst: bool,
        stdout_discarded: bool,
        stdout_file: str | None,
        to_stderr: bool,
    ) -> _Taint | None:
        if not child:
            return None
        child_cmd = child[0].rsplit("/", 1)[-1].lower()
        child_args = list(child[1:])
        if child_cmd in _SHELL_INTERPRETERS:
            script = _extract_shell_c_script(child_args)
            if script is not None:
                return self.analyze(
                    script,
                    in_subst=in_subst
                    or writes_to_pipe
                    or stdout_file is not None
                    or stdout_discarded,
                    in_container_exec=True,
                    depth=depth + 1,
                )
            return None
        if child_cmd == "env" and not [a for a in child_args if not a.startswith("-")]:
            return _Taint(kind="env-dump", source_label=f"{prefix_label} env")
        if child_cmd == "printenv":
            vars_req = [a for a in child_args if not a.startswith("-")]
            if not vars_req:
                return _Taint(kind="env-dump", source_label=f"{prefix_label} printenv")
            cred = [v for v in vars_req if is_credential_name(v) and not is_count_shaped(v)]
            if cred:
                return _Taint(
                    kind="decoded-value", source_label=f"{prefix_label} printenv {cred[0]}"
                )
        return None

    def _classify_aws(self, args: Sequence[str]) -> _Taint | None:
        pos: list[str] = []
        output_fmt = ""
        query_val = ""
        with_decryption = False
        idx = 0
        n = len(args)
        while idx < n:
            arg = args[idx]
            if arg == "--with-decryption":
                with_decryption = True
                idx += 1
                continue
            if arg == "--output" and idx + 1 < n:
                output_fmt = args[idx + 1].lower()
                idx += 2
                continue
            if arg.startswith("--output="):
                output_fmt = arg.split("=", 1)[1].lower()
                idx += 1
                continue
            if arg == "--query" and idx + 1 < n:
                query_val = args[idx + 1]
                idx += 2
                continue
            if arg.startswith("--query="):
                query_val = arg.split("=", 1)[1]
                idx += 1
                continue
            if arg in _AWS_ARG_FLAGS and idx + 1 < n:
                idx += 2
                continue
            if arg.startswith("-"):
                # Operation-specific flags like `--secret-id VAL`, `--name VAL` take a value.
                if "=" not in arg and idx + 1 < n and not args[idx + 1].startswith("-"):
                    if len(pos) >= 2:
                        idx += 2
                        continue
                idx += 1
                continue
            pos.append(arg.lower())
            idx += 1

        if len(pos) < 2:
            return None
        service, operation = pos[0], pos[1]
        if service == "secretsmanager" and operation == "get-secret-value":
            is_decoded = (
                output_fmt == "text"
                or "secretstring" in query_val.lower()
                or "secretbinary" in query_val.lower()
            )
            return _Taint(
                kind="decoded-value" if is_decoded else "secret-object",
                source_label="aws secretsmanager get-secret-value",
                is_single_decoder=False,
            )
        if (
            service == "ssm"
            and operation in ("get-parameter", "get-parameters", "get-parameters-by-path")
            and with_decryption
        ):
            is_decoded = output_fmt == "text" or "value" in query_val.lower()
            return _Taint(
                kind="decoded-value" if is_decoded else "secret-object",
                source_label=f"aws ssm {operation}",
                is_single_decoder=False,
            )
        return None

    def _classify_gcloud(self, args: Sequence[str]) -> _Taint | None:
        pos: list[str] = []
        idx = 0
        n = len(args)
        while idx < n:
            arg = args[idx]
            if arg in _GCLOUD_ARG_FLAGS and idx + 1 < n:
                idx += 2
                continue
            if arg.startswith("-"):
                if arg == "-":
                    pos.append(arg)
                idx += 1
                continue
            pos.append(arg)
            idx += 1

        # Strip optional `beta` / `alpha` track prefix.
        if pos and pos[0].lower() in ("beta", "alpha"):
            pos = pos[1:]
        lower = [p.lower() for p in pos]

        if len(lower) >= 3 and lower[:3] == ["secrets", "versions", "access"]:
            return _Taint(
                kind="decoded-value",
                source_label="gcloud secrets versions access",
                is_single_decoder=True,
            )

        if len(lower) >= 4 and lower[:4] == ["iam", "service-accounts", "keys", "create"]:
            target = pos[4] if len(pos) >= 5 else ""
            if target in ("-", "/dev/stdout", "/dev/fd/1"):
                return _Taint(
                    kind="decoded-value",
                    source_label="gcloud iam service-accounts keys create -",
                    is_single_decoder=True,
                )
            if target:
                # Writing key to a file is allowed; track path in case a later stage transforms it.
                self.tainted_paths[os.path.normpath(target)] = _Taint(
                    kind="decoded-value",
                    source_label="gcloud iam service-accounts keys create",
                    is_single_decoder=False,
                )
            return None

        if len(lower) >= 2 and lower[0] == "auth":
            if lower[1] in ("print-access-token", "print-identity-token") or (
                len(lower) >= 3
                and lower[1] == "application-default"
                and lower[2] in ("print-access-token", "print-identity-token")
            ):
                return _Taint(
                    kind="decoded-value",
                    source_label="gcloud auth print-token",
                    is_single_decoder=False,
                )
        return None

    def _classify_vault(self, args: Sequence[str]) -> _Taint | None:
        pos: list[str] = []
        has_field = False
        idx = 0
        n = len(args)
        while idx < n:
            arg = args[idx]
            if arg.startswith("-field=") or arg == "-field":
                has_field = True
                idx += 2 if arg == "-field" and idx + 1 < n else 1
                continue
            if arg in ("-namespace", "-address", "-format", "-mount", "-version") and idx + 1 < n:
                idx += 2
                continue
            if arg.startswith("-"):
                idx += 1
                continue
            pos.append(arg.lower())
            idx += 1
        if len(pos) >= 2 and pos[0] == "kv" and pos[1] == "get":
            return _Taint(
                kind="decoded-value" if has_field else "secret-object",
                source_label="vault kv get",
                is_single_decoder=False,
            )
        if pos and pos[0] == "read":
            return _Taint(
                kind="decoded-value" if has_field else "secret-object",
                source_label="vault read",
                is_single_decoder=False,
            )
        return None

    def _classify_op(self, args: Sequence[str]) -> _Taint | None:
        pos: list[str] = []
        has_reveal = False
        idx = 0
        n = len(args)
        while idx < n:
            arg = args[idx]
            if arg == "--reveal":
                has_reveal = True
                idx += 1
                continue
            if (
                arg in ("--account", "--vault", "--fields", "--format", "--session", "-o")
                and idx + 1 < n
            ):
                idx += 2
                continue
            if arg.startswith("-"):
                idx += 1
                continue
            pos.append(arg.lower())
            idx += 1
        if pos and pos[0] == "read":
            return _Taint(kind="decoded-value", source_label="op read")
        if len(pos) >= 2 and pos[0] == "item" and pos[1] == "get" and has_reveal:
            return _Taint(kind="decoded-value", source_label="op item get --reveal")
        return None

    def _classify_security(self, args: Sequence[str]) -> _Taint | None:
        if not args:
            return None
        sub = args[0].lower()
        if sub not in ("find-generic-password", "find-internet-password"):
            return None
        has_w = any(
            a == "-w" or (a.startswith("-") and not a.startswith("--") and "w" in a[1:])
            for a in args[1:]
        )
        if has_w:
            return _Taint(kind="decoded-value", source_label=f"security {sub} -w")
        return None

    def _classify_lop_secret(
        self,
        command: str,
        args: Sequence[str],
        *,
        depth: int,
        writes_to_pipe: bool,
        in_subst: bool,
        stdout_discarded: bool,
        stdout_file: str | None,
        to_stderr: bool,
    ) -> _Taint | None:
        secret_args: list[str] | None = None
        if command in _LOP_PROGRAMS:
            if args and args[0] == "secret":
                secret_args = list(args[1:])
        elif command in ("python", "python3") or _VERSIONED_PYTHON_RE.fullmatch(command):
            pos = 0
            while pos < len(args) and args[pos].startswith("-") and args[pos] != "-m":
                pos += 1
            if (
                pos + 2 < len(args)
                and args[pos] == "-m"
                and args[pos + 1] in ("local_operator", "local_operator.cli")
                and args[pos + 2] == "secret"
            ):
                secret_args = list(args[pos + 3 :])

        if not secret_args:
            return None
        verb = secret_args[0]
        rest = secret_args[1:]
        if verb == "get":
            name = next((a for a in rest if not a.startswith("-")), "")
            if name:
                return _Taint(kind="lop-value", source_label="lop secret get")
            return None

        if verb == "run":
            # Extract child command after `--` or after the last `--secret VAL` option.
            child: list[str] = []
            if "--" in rest:
                sep = rest.index("--")
                child = list(rest[sep + 1 :])
            else:
                idx = 0
                while idx < len(rest):
                    if rest[idx] == "--secret" and idx + 1 < len(rest):
                        idx += 2
                    elif rest[idx].startswith("--secret="):
                        idx += 1
                    else:
                        child = list(rest[idx:])
                        break
            if not child:
                return None
            # Strip wrappers from child (`lop secret run --secret FOO -- env ...`).
            child_cmd = child[0].rsplit("/", 1)[-1].lower()
            child_args = child[1:]
            if child_cmd in _SHELL_INTERPRETERS:
                script = _extract_shell_c_script(child_args)
                if script is not None:
                    return self.analyze(
                        script,
                        in_subst=in_subst
                        or writes_to_pipe
                        or stdout_file is not None
                        or stdout_discarded,
                        in_secret_run=True,
                        depth=depth + 1,
                    )
                return None
            if child_cmd in ("env", "printenv", "set"):
                if child_cmd == "set" and child_args:
                    return None
                if child_cmd == "env":
                    # `env -i` or `env KEY=VAL cmd` with a real command is a consumer, not a dump.
                    non_assign = [
                        a
                        for a in child_args
                        if not a.startswith("-") and not _ASSIGNMENT_RE.match(a)
                    ]
                    if non_assign:
                        return None
                return _Taint(
                    kind="env-dump",
                    source_label=f"lop secret run -- {child_cmd}",
                )
        return None


def _merge_taint(first: _Taint | None, second: _Taint | None) -> _Taint | None:
    if first is None:
        return second
    if second is None:
        return first
    # Prefer non-`bare-env` taint, and preserve any `transformed_by` marker.
    if first.kind == "bare-env" and second.kind != "bare-env":
        return second
    if second.kind == "bare-env" and first.kind != "bare-env":
        return first
    # Prefer external secrets over `lop-value`, and transformed over untransformed.
    primary = first
    if first.kind == "lop-value" and second.kind != "lop-value":
        primary = second
    elif not first.transformed_by and second.transformed_by:
        primary = second
    transformed_by = primary.transformed_by or first.transformed_by or second.transformed_by
    return replace(primary, transformed_by=transformed_by)


def check_secret_transform_leak(command: str) -> tuple[str, str] | None:
    """Return ``(refusal_text, summary_targets)`` on a secret transform/print leak.

    Returns ``None`` when the command is safe (or cannot be lexed cleanly for
    non-``lop`` commands).
    """
    if not command or not _PREFILTER_RE.search(command):
        return None
    analyzer = _Analyzer()
    analyzer.analyze(command)
    if analyzer.hit is None:
        return None
    source_label, sink_label = analyzer.hit
    return _format_refusal(source_label, sink_label), f"{source_label} -> {sink_label}"
