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

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace

from local_operator.guardrails import hostpath
from local_operator.guardrails.hostpath import os
from local_operator.harness.secret_sinks import (
    EMITTERS,
    LENGTH_ONLY,
    REDIRECTS,
    STAGE_ENDS,
    LexFault,
    _Body,
    _Op,
    _Word,
    edits_in_place,
    has_pythoninspect_env,
    is_respelling_expansion,
    is_secret_inspect_stage,
    iter_expansions,
    python_is_interactive,
    python_module_invocation,
    sed_in_place_is_safe,
    stage_transforms,
    tokenize_shell,
)
from local_operator.redaction_shapes import is_count_shaped, is_credential_name

#: Built-in guardrail rule identifier surfaced in refusal messages and logs.
SECRET_TRANSFORM_RULE = "secret-transform-leak"

#: Fast, strictly linear-time prefilter so ordinary bash commands skip shell
#: tokenization (~0 ms). Uses a flat keyword alternation with zero nested
#: quantifiers (no ReDoS, and never skips valid global flags before subcommands
#: such as ``vault -address ... kv get``, ``security -v find-generic-password``,
#: or ``op -v read``).
_PREFILTER_RE = re.compile(
    r"\b(?:kubectl|oc|secretsmanager|ssm|gcloud|vault|printenv|env|set|op|security)\b|"
    r"(?:lop|local-operator|local_operator(?:\.cli)?)\s+secret",
    re.IGNORECASE,
)

#: Shell prefix tokens stripped before inspecting a stage's command word.
_PREFIX_TOKENS = frozenset({"!", "then", "do", "else", "elif", "if", "while", "until", "{"})

#: Variable assignment word ``NAME=...``, ``NAME+=...``, ``NAME[i]=...``.
_ASSIGNMENT_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\[[^\]]*\])?\+?=")

#: Variable references inside expandable shell pieces (includes positional
#: parameters ``$0``..``$9``, ``${10}``, ``$@``, ``$*``, while still excluding
#: ``${#var}`` length expansions).
_VAR_REF_RE = re.compile(
    r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*|[0-9]+|[@*])|([A-Za-z_][A-Za-z0-9_]*|[0-9]|[@*]))"
)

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
_PYTHON_PRINT_RE = re.compile(
    r"\bprint\s*\(|\bsys\.std(?:out|err)\b|\bos\.write\s*\(|\blogging\.\w+\s*\("
)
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
        "jsonpath-as-json",
        "jsonpath-file",
        "go-template",
        "go-template-file",
        "template",
        "templatefile",
        "json",
        "yaml",
        "custom-columns",
        "custom-columns-file",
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
_KEY_ONLY_AWK_ENV_RE = re.compile(r"^\{\s*print\s+\$1\s*+;?\s*\}$")
_KEY_ONLY_AWK_BEGIN_ENV_RE = re.compile(
    r"^BEGIN\s*\{\s*FS\s*=\s*['\"]=['\"]\s*+;?\s*\}\s*\{\s*print\s+\$1\s*+;?\s*\}$"
)

#: ``jq``/``yq`` options consuming TWO following tokens (``--arg name value``).
_JQ_TWO_ARG_FLAGS = frozenset({"--arg", "--argjson", "--rawfile", "--slurpfile", "--argfile"})

#: ``jq``/``yq`` options consuming ONE following token.
_JQ_ONE_ARG_FLAGS = frozenset(
    {"--indent", "-o", "--output-format", "-p", "--input-format", "-L", "--library-path"}
)

#: ``xargs`` options consuming ONE mandatory following token when standalone.
#: Note: ``--replace`` / ``-i`` / ``--eof`` / ``-e`` / ``--max-lines`` / ``-l`` take
#: optional arguments in GNU ``xargs`` and are parsed explicitly in ``_analyze_xargs``
#: so they never accidentally consume the target utility name.
_XARGS_ONE_ARG_FLAGS = frozenset(
    {
        "-I",
        "-J",
        "-L",
        "-n",
        "-P",
        "-s",
        "-E",
        "-d",
        "-a",
        "-R",
        "-S",
        "--max-args",
        "--max-procs",
        "--max-chars",
        "--delimiter",
        "--arg-file",
        "--process-slot-var",
    }
)
_XARGS_SHORT_ARG_CHARS = frozenset("IJLnPsEdaRS")

#: Strict positive allowlist regexes for metadata/type-only ``kubectl get secret``
#: output templates (``jsonpath``, ``go-template``, ``custom-columns``). Anything
#: outside these safe fields — including root ``.`` dumps, ``@``/``$``, variables,
#: pipes, ``index``, ``with``, ``data``/``stringData``, and ``*-file`` templates —
#: fails closed as secret-bearing.
#:
#: ``.metadata`` is NOT safe as a whole (round 3, PR #5386, W3-3): Secrets created
#: with ``kubectl apply`` or ``--save-config`` carry the entire object, base64
#: ``data`` included, in ``metadata.annotations["kubectl.kubernetes.io/
#: last-applied-configuration"]``, and ``managedFields`` can echo field values too.
#: Only these scalar identity fields plus ``labels`` (a map of short, non-secret
#: selectors; optionally one key) are admitted; bare ``.metadata``,
#: ``annotations*``, ``managedFields*`` and any other subtree fail closed.
_KUBECTL_SAFE_METADATA_SCALARS = "name|namespace|uid|creationTimestamp|resourceVersion|generation"
_KUBECTL_SAFE_JSONPATH_FIELD_RE = re.compile(
    r"^(?:\.items\[(?:\*|\d+)\])?"
    r"(?:"
    rf"\.metadata\.(?:{_KUBECTL_SAFE_METADATA_SCALARS})"
    # One label key: a plain segment (escaped dots allowed, as in
    # ``app\.kubernetes\.io/name``) or a single quoted bracket key.
    r"|\.metadata\.labels(?:\.(?:[A-Za-z0-9_/-]|\\\.)+"
    r"|\[(?:'[^'{}@$\]\\]*'|\"[^\"{}@$\]\\]*\")\])?"
    r"|\.(?:type|kind|apiVersion|immutable)"
    r")$"
)
_KUBECTL_SAFE_JSONPATH_LITERAL_RE = re.compile(r'^(?:"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\')$')
_KUBECTL_SAFE_JSONPATH_RANGE_RE = re.compile(r"^range\s+\.items(?:\[\*\])?$")
#: Go-template twin of the JSONPath field allowlist (same W3-3 rationale). Label
#: keys containing dots/slashes need ``index``, which stays rejected.
_KUBECTL_SAFE_GOTEMPLATE_FIELD = (
    rf"\.(?:metadata\.(?:{_KUBECTL_SAFE_METADATA_SCALARS})"
    r"|metadata\.labels(?:\.[A-Za-z_][A-Za-z0-9_]*)?"
    r"|type|kind|apiVersion|immutable)"
)
_KUBECTL_SAFE_GOTEMPLATE_FIELD_RE = re.compile(rf"^{_KUBECTL_SAFE_GOTEMPLATE_FIELD}$")
_KUBECTL_SAFE_GOTEMPLATE_PRINTF_RE = re.compile(
    r'^printf\s+"(?:[^"\\]|\\.)*"' rf"(?:\s+{_KUBECTL_SAFE_GOTEMPLATE_FIELD})+$"
)
_KUBECTL_SAFE_GOTEMPLATE_LITERAL_RE = re.compile(r'^(?:"(?:[^"\\]|\\.)*"|`[^`]*`)$')
_KUBECTL_SAFE_GOTEMPLATE_RANGE_RE = re.compile(r"^range\s+\.items$")
#: A keys-only iteration of the ``.data`` map: ``range $k, $v := .data`` (both
#: variables required: Go's single-variable ``range $v := .data`` binds the map
#: VALUE, not the key). Printing ONLY the bound key variable yields the
#: secret's key names (the same metadata-level output the refusal prescribes
#: as ``-o jsonpath='{.data}' | jq 'keys'``); the bound value variable stays
#: rejected by the loop (it is not the key variable). The names must differ,
#: so a template cannot bind one name twice and print the value under the
#: key's name.
_KUBECTL_SAFE_GOTEMPLATE_KEY_RANGE_RE = re.compile(
    r"^range\s+\$([A-Za-z_][A-Za-z0-9_]*)\s*,\s*\$([A-Za-z_][A-Za-z0-9_]*)\s*:=\s*\.data$"
)

#: Maximum recursion depth for nested substitutions / ``sh -c``.
_MAX_DEPTH = 6


@dataclass
class _GroupStage:
    """Compound shell group: subshell ``(...)``, brace group ``{ ...; }``, or loop."""

    kind: str  # "(" | "{" | "loop"
    inner_tokens: list[_Word | _Op | _Body]
    redir_tokens: list[_Word | _Op | _Body]
    loop_keyword: str = ""


_StageOrGroup = list[_Word | _Op | _Body] | _GroupStage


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


def _word_has_outer_expansion(word: _Word) -> bool:
    """True when the OUTER shell may rewrite ``word`` before its command sees it.

    Round 4, PR #5394 (W4-1): ``xargs -I{}`` substitutes the placeholder in the
    argv it receives, i.e. AFTER the outer shell expanded ``$X``, ``$(...)``,
    backticks, ``~``, globs and brace lists. ``X='{}'; ... | xargs -I{} sh -c "echo
    $X | rev"`` therefore smuggles the placeholder past a scan of the source text.
    The test over-approximates on purpose: an escaped ``\\$`` inside double quotes
    is not distinguishable in the lexer's pieces and also counts, so callers only
    consult it when ``xargs`` stdin is actually secret.
    """
    unquoted: list[str] = []
    for piece in word.pieces:
        if piece.kind == "subst":
            return True
        if piece.kind != "expand":
            continue
        if "$" in piece.text or "`" in piece.text:
            return True
        if not piece.quoted:
            unquoted.append(piece.text)
    bare = "".join(unquoted)
    # Tilde / pathname expansion, or a brace list (`{a,b}` / `{a..b}`) that can
    # assemble the placeholder from quoted fragments (`{'{',}}`).
    if any(ch in bare for ch in "~*?["):
        return True
    return "{" in bare and ("," in bare or ".." in bare)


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

    skip_count = 0
    after_dd = False
    program: str | None = None
    for arg in args:
        if skip_count > 0:
            skip_count -= 1
            continue
        if not after_dd:
            if arg == "--":
                after_dd = True
                continue
            if (
                arg in ("-f", "--from-file")
                or arg.startswith("--from-file=")
                or (arg.startswith("-") and not arg.startswith("--") and "f" in arg[1:])
            ):
                # Program comes from an external file we cannot verify.
                return False
            if arg in _JQ_TWO_ARG_FLAGS:
                skip_count = 2
                continue
            if arg in _JQ_ONE_ARG_FLAGS:
                skip_count = 1
                continue
            if arg.startswith("-") and arg != "-":
                continue
        if program is None:
            program = arg
        else:
            # Extra positional arguments are input files, not another filter.
            break

    if skip_count > 0 or program is None:
        return False
    prog = program.strip()
    if "," in prog:
        return False
    if allow_aws_only:
        return bool(_KEY_ONLY_JQ_AWS_JSON_RE.fullmatch(prog))
    return bool(_KEY_ONLY_JQ_OBJECT_RE.fullmatch(prog))


def _jq_program_text(args: Sequence[str]) -> str:
    skip_count = 0
    after_dd = False
    for arg in args:
        if skip_count > 0:
            skip_count -= 1
            continue
        if not after_dd:
            if arg == "--":
                after_dd = True
                continue
            if arg in _JQ_TWO_ARG_FLAGS:
                skip_count = 2
                continue
            if arg in _JQ_ONE_ARG_FLAGS or arg in ("-f", "--from-file"):
                skip_count = 1
                continue
            if arg.startswith("-") and arg != "-":
                continue
        return arg
    return ""


def _is_key_only_env_extractor(command: str, args: Sequence[str]) -> bool:
    """True when ``cut``/``awk``/``sed`` prints strictly ``KEY`` names from stdin ``KEY=VALUE``.

    Rejects any non-``-`` file operand because passing a file causes the tool to
    ignore piped ``env`` stdin and read that file instead (e.g.
    ``env | cut -d= -f1 /tmp/secret``).
    """
    if command == "cut":
        delim: str | None = None
        fields: str | None = None
        after_dd = False
        idx = 0
        while idx < len(args):
            arg = args[idx]
            if not after_dd:
                if arg == "--":
                    after_dd = True
                    idx += 1
                    continue
                if arg in ("-s", "--only-delimited"):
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
                if arg.startswith("-") and arg != "-":
                    return False
            if arg != "-":
                # File operand bypasses piped `env` stdin.
                return False
            idx += 1
        return delim == "=" and fields == "1"

    if command in ("awk", "gawk", "mawk", "nawk"):
        fs_eq = False
        program: str | None = None
        after_dd = False
        idx = 0
        while idx < len(args):
            arg = args[idx]
            if not after_dd:
                if arg == "--":
                    after_dd = True
                    idx += 1
                    continue
                if arg in ("-f", "--file") or arg.startswith(("--file=", "-f")):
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
                if arg.startswith("-") and arg != "-":
                    return False
            if program is None:
                program = arg.strip()
            elif arg != "-":
                # File operand bypasses piped `env` stdin.
                return False
            idx += 1
        if program is None:
            return False
        if fs_eq and _KEY_ONLY_AWK_ENV_RE.fullmatch(program):
            return True
        return bool(_KEY_ONLY_AWK_BEGIN_ENV_RE.fullmatch(program))

    if command in ("sed", "gsed"):
        scripts: list[str] = []
        after_dd = False
        idx = 0
        while idx < len(args):
            arg = args[idx]
            if not after_dd:
                if arg == "--":
                    after_dd = True
                    idx += 1
                    continue
                if arg in ("-E", "-r", "--regexp-extended"):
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
                if arg.startswith("--expression="):
                    scripts.append(arg.split("=", 1)[1].strip())
                    idx += 1
                    continue
                if arg == "--expression":
                    if idx + 1 >= len(args):
                        return False
                    scripts.append(args[idx + 1].strip())
                    idx += 2
                    continue
                if arg.startswith("-") and arg != "-":
                    return False
            if not scripts:
                scripts.append(arg.strip())
            elif arg != "-":
                # File operand bypasses piped `env` stdin.
                return False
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
    """True only when ``sed -i``/``gsed -i`` edits a real file in place and cannot print.

    Reuses ``secret_sinks.py``'s ``edits_in_place`` and ``sed_in_place_is_safe``
    (validating both GNU and BSD ``sed -i`` argument parses, rejecting
    ``w``/``W``/``e``/``p``/``P``/``=``/``l``/``F``/``-f``/``--debug``, and
    requiring real non-stdin/non-stdout/stderr file operands so ambiguous forms
    such as ``sed -i d 'w /dev/stdout' /tmp/x`` are never exempted).
    """
    if command not in ("sed", "gsed") or not edits_in_place(command, args):
        return False
    return sed_in_place_is_safe(args)


def _substitute_xargs_placeholder(
    script: str, placeholder: str, var_key: str
) -> tuple[str, bool, bool]:
    """Replace literal ``xargs`` ``-I``/``-J``/``--replace`` placeholders with a synthetic var.

    Tracks POSIX single- and double-quote state so placeholders inside single quotes
    (e.g. ``sh -c "echo '{}'"``) expand during inner shell analysis instead of hiding
    inside literal pieces.

    Returns ``(script, replaced, exhaustive)``. ``exhaustive`` is ``False`` when
    fewer occurrences were rewritten than ``xargs`` itself would substitute; callers
    must then fail closed, because an unrewritten occurrence is raw secret text the
    inner-shell analysis cannot see.
    """
    if not placeholder or placeholder not in script:
        return script, False, True
    out: list[str] = []
    in_sq = False
    in_dq = False
    idx = 0
    n = len(script)
    plen = len(placeholder)
    substituted = 0
    while idx < n:
        if script.startswith(placeholder, idx):
            out.append(f"'\"${{{var_key}}}\"'" if in_sq else f"${{{var_key}}}")
            substituted += 1
            idx += plen
            continue
        ch = script[idx]
        if not in_sq and ch == "\\" and idx + 1 < n:
            # Round 3, PR #5386 (W3-1): `xargs` rewrites the placeholder textually
            # BEFORE the inner shell parses the script, so `\{}` becomes
            # `\<value>`: the backslash only quotes the value's first byte and the
            # whole value still prints. Consuming `\{` as one escape pair used to
            # hide the placeholder. Match it right after the backslash and drop the
            # escape so the synthetic var stays a live (tainted) reference.
            if script.startswith(placeholder, idx + 1):
                out.append(f"${{{var_key}}}")
                substituted += 1
                idx += 1 + plen
                continue
            out.append(script[idx : idx + 2])
            idx += 2
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        out.append(ch)
        idx += 1
    # `xargs` replaces every non-overlapping occurrence scanning left to right
    # (`str.count` semantics). The scan above checks every offset, so the counts
    # agree by construction; the comparison keeps any future quoting/escape branch
    # that skips an offset from silently reopening W3-1.
    return "".join(out), substituted > 0, substituted == script.count(placeholder)


def _extract_jsonpath_blocks(expr: str) -> list[str] | None:
    """Extract top-level ``{...}`` JSONPath blocks; return ``None`` on unbalanced/nested braces."""
    blocks: list[str] = []
    pos = 0
    n = len(expr)
    while pos < n:
        open_idx = expr.find("{", pos)
        close_idx = expr.find("}", pos)
        if close_idx != -1 and (open_idx == -1 or close_idx < open_idx):
            return None
        if open_idx == -1:
            break
        end_idx = expr.find("}", open_idx + 1)
        if end_idx == -1:
            return None
        body = expr[open_idx + 1 : end_idx]
        if "{" in body:
            return None
        blocks.append(body)
        pos = end_idx + 1
    return blocks


def _extract_gotemplate_actions(expr: str) -> list[str] | None:
    """Extract ``{{...}}`` Go template actions; return ``None`` on unbalanced/nested delimiters."""
    actions: list[str] = []
    pos = 0
    n = len(expr)
    while pos < n:
        open_idx = expr.find("{{", pos)
        close_idx = expr.find("}}", pos)
        if close_idx != -1 and (open_idx == -1 or close_idx < open_idx):
            return None
        if open_idx == -1:
            break
        end_idx = expr.find("}}", open_idx + 2)
        if end_idx == -1:
            return None
        body = expr[open_idx + 2 : end_idx]
        if "{{" in body:
            return None
        actions.append(body)
        pos = end_idx + 2
    return actions


def _kubectl_output_is_metadata_only(fmt_kind: str, expr: str) -> bool:
    """Strict positive allowlist for metadata/type-only ``kubectl get secret -o ...`` outputs.

    Returns ``True`` ONLY when every expression in the template provably reads
    exclusively allowlisted scalar ``.metadata`` fields or ``.metadata.labels``,
    ``.type``, ``.kind``, ``.apiVersion``, or ``.immutable`` (optionally over
    ``.items``), or the bound key variable of a ``range $k, $v := .data`` key
    listing (key names only, never the value variable). Any file-backed format,
    unbalanced delimiter, root dump (``.``, ``@``, ``$``), variable binding,
    pipeline, dynamic indexing, or unknown construct fails closed (``False``).
    """
    if fmt_kind in ("jsonpath", "jsonpath-as-json"):
        blocks = _extract_jsonpath_blocks(expr)
        if not blocks:
            return False
        range_depth = 0
        saw_safe_field = False
        for block in blocks:
            inner = block.strip()
            if not inner or "@" in inner or "$" in inner:
                return False
            if _KUBECTL_SAFE_JSONPATH_LITERAL_RE.fullmatch(inner):
                continue
            if _KUBECTL_SAFE_JSONPATH_RANGE_RE.fullmatch(inner):
                range_depth += 1
                continue
            if inner == "end":
                if range_depth <= 0:
                    return False
                range_depth -= 1
                continue
            if _KUBECTL_SAFE_JSONPATH_FIELD_RE.fullmatch(inner):
                saw_safe_field = True
                continue
            return False
        return range_depth == 0 and saw_safe_field

    if fmt_kind in ("go-template", "template"):
        actions = _extract_gotemplate_actions(expr)
        if not actions:
            return False
        range_depth = 0
        saw_safe_field = False
        # One entry per open range: the bound KEY variable name of a
        # ``.data`` key listing, or ``None`` for a ``range .items``.
        key_vars: list[str | None] = []
        for raw_action in actions:
            inner = raw_action
            if inner.startswith("-") and len(inner) > 1 and inner[1].isspace():
                inner = inner[1:]
            if inner.endswith("-") and len(inner) > 1 and inner[-2].isspace():
                inner = inner[:-1]
            inner = inner.strip()
            if not inner:
                return False
            if _KUBECTL_SAFE_GOTEMPLATE_LITERAL_RE.fullmatch(inner):
                continue
            if _KUBECTL_SAFE_GOTEMPLATE_RANGE_RE.fullmatch(inner):
                range_depth += 1
                key_vars.append(None)
                continue
            key_range = _KUBECTL_SAFE_GOTEMPLATE_KEY_RANGE_RE.fullmatch(inner)
            if key_range is not None and key_range.group(1) != key_range.group(2):
                range_depth += 1
                key_vars.append(key_range.group(1))
                continue
            if inner == "end":
                if range_depth <= 0:
                    return False
                range_depth -= 1
                key_vars.pop()
                continue
            if _KUBECTL_SAFE_GOTEMPLATE_FIELD_RE.fullmatch(
                inner
            ) or _KUBECTL_SAFE_GOTEMPLATE_PRINTF_RE.fullmatch(inner):
                saw_safe_field = True
                continue
            # Inside a `.data` key listing only the bound KEY variable prints,
            # and it prints a key name: the value variable (`$v`, `$_`) stays
            # outside the allowlist like every other variable.
            if key_vars and key_vars[-1] is not None and inner == "$" + key_vars[-1]:
                saw_safe_field = True
                continue
            return False
        return range_depth == 0 and saw_safe_field

    if fmt_kind == "custom-columns":
        spec = expr.strip()
        if not spec:
            return False
        for col in spec.split(","):
            _header, sep, path = col.partition(":")
            if not sep:
                return False
            path = path.strip()
            if path.startswith("{") and path.endswith("}"):
                path = path[1:-1].strip()
            if not _KUBECTL_SAFE_JSONPATH_FIELD_RE.fullmatch(path):
                return False
        return True

    return False


#: Shell long options that consume the following word (``bash --rcfile FILE``).
#: zsh ``--emulate sh`` takes a value too (round-1 review on PR #5399, M2).
_SHELL_LONG_VALUE_OPTS = frozenset({"--rcfile", "--init-file", "--emulate"})


def _shell_c_script_index(args: Sequence[str]) -> int | None:
    """Index of the ``-c`` script operand in a shell's argv, or ``None``."""
    operand_idx, saw_c = _shell_operand_index(args)
    return operand_idx if saw_c else None


def _shell_operand_index(args: Sequence[str]) -> tuple[int | None, bool]:
    """``(first operand index or None, saw -c)`` for a shell's argv.

    The first operand is the ``-c`` script, or the script path without ``-c``.

    Mirrors how ``bash``/``sh``/``zsh``/``dash`` read their invocation: ``-c`` is
    only a FLAG, and the script is the first non-option operand after ALL options
    (round-2 review on PR #5394, comment 7793053089). So ``sh -c -- 'x'``,
    ``sh -c - 'x'``, ``bash -c -x 'x'``, ``bash -ec 'x'`` and ``bash -O extglob -c
    'x'`` all run ``x``; treating the word right after ``-c`` as the script made
    ``--`` the "script" and skipped analysis entirely. An ``o``/``O`` takes the
    rest of its word as the value, or the next word when it ends the cluster;
    ``--``/``-`` end option parsing.
    """
    idx = 0
    n = len(args)
    saw_c = False
    while idx < n:
        arg = args[idx].strip()
        if arg in ("--", "-"):
            idx += 1
            break
        if arg.startswith("--"):
            idx += 2 if arg in _SHELL_LONG_VALUE_OPTS else 1
            continue
        if len(arg) > 1 and arg[0] in "-+":
            flags = arg[1:]
            consumed = 0
            for fidx, ch in enumerate(flags):
                if ch in "oO":
                    # zsh/ksh read `-oerrexit` as `-o errexit`: the rest of the
                    # word is the value (so a `c` inside it is no flag), and only
                    # a trailing `o`/`O` takes the next word (round-1 review on
                    # PR #5399, R1-2: counting every `o` made `-oerrexit` swallow
                    # `-c`, and the script was never analysed). bash rejects the
                    # attached form outright, so reading it this way only matters
                    # for shells that then run the script.
                    if fidx + 1 == len(flags):
                        consumed += 1
                    break
                if ch == "c" and arg[0] == "-":
                    saw_c = True
            idx += 1 + consumed
            continue
        break
    return (idx if idx < n else None), saw_c


def _extract_shell_c_invocation(
    arg_words: Sequence[_Word],
) -> tuple[_Word, list[_Word]] | None:
    """Extract ``(script_word, positional_words)`` from ``sh``/``bash -c`` args."""
    script_idx = _shell_c_script_index([_word_text(w) for w in arg_words])
    if script_idx is None:
        return None
    return arg_words[script_idx], list(arg_words[script_idx + 1 :])


def _extract_shell_c_script(args: Sequence[str]) -> str | None:
    script_idx = _shell_c_script_index(args)
    return None if script_idx is None else args[script_idx]


def _extract_inline_interpreter_code(command: str, args: Sequence[str]) -> tuple[str | None, bool]:
    """Return ``(inline_code, always_prints)`` for python/node/ruby/perl."""
    if command in ("python", "python3") or _VERSIONED_PYTHON_RE.fullmatch(command):
        idx = 0
        n = len(args)
        while idx < n:
            arg = args[idx]
            if arg == "--":
                break
            if arg in ("-W", "-X"):
                idx += 2
                continue
            if arg.startswith(("-W", "-X")) and len(arg) > 2:
                idx += 1
                continue
            if arg == "-m" or arg.startswith("-m"):
                break
            if not arg.startswith("-") or arg == "-" or arg.startswith("--"):
                break
            flags = arg[1:]
            fidx = 0
            skip_next = False
            while fidx < len(flags):
                ch = flags[fidx]
                if ch in ("W", "X"):
                    if fidx + 1 >= len(flags):
                        skip_next = True
                    break
                if ch == "m":
                    return None, False
                if ch == "c":
                    attached = flags[fidx + 1 :]
                    if attached:
                        return attached, False
                    if idx + 1 < n:
                        return args[idx + 1], False
                    return None, False
                fidx += 1
            idx += 2 if skip_next else 1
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


#: Interpreters whose inline program (``-c``/``-e``/``-E``/``-p``) is analysed.
_INLINE_CODE_INTERPRETERS = frozenset({"python", "python3", "node", "nodejs", "ruby", "perl"})


#: Interpreter options whose value is the NEXT word when not attached. Unknown
#: options are read as flags, which can only end the checked region LATER (a
#: value mistaken for the script path is checked like the script path).
_NODE_VALUE_OPTS = frozenset(
    {
        "-e",
        "--eval",
        "-p",
        "--print",
        "-r",
        "--require",
        "--import",
        "--loader",
        "--experimental-loader",
        "-C",
        "--conditions",
        "--input-type",
        "--title",
        "--env-file",
        "--inspect-port",
    }
)
#: Per-letter grammar of short-option clusters: ``value`` letters take the rest
#: of the word or (when last) the next word; ``attached`` letters take only the
#: rest of the word; ``terminal`` letters (python ``-c``/``-m``) end option
#: parsing at their value.
_CLUSTER_GRAMMAR: dict[str, tuple[str, str, str]] = {
    "python": ("WX", "", "cm"),
    "ruby": ("eIrCE", "xFiK0TW", ""),
    "perl": ("eE", "iIlMmxC0dDF", ""),
    "node": ("eprC", "", ""),
}


def _interpreter_region_end(command: str, args: Sequence[str]) -> int | None:
    """Last argv index the interpreter itself reads as options, code or the script.

    Round-1 review on PR #5399 (R1-4): ``xargs python3 migrate.py --env "$ENV"``
    was refused because the whole argv was checked when no ``-c``/``-e`` was
    present. Options stop at the first non-option operand (the script path, or
    python's ``-c`` code / ``-m`` module), and everything after it is the
    program's own argv: data, like the operands after an ``sh -c`` script. The
    region still covers the script word itself, so ``python3 "$SCRIPT"`` and
    ``sh "$@"`` stay refused. Returns ``None`` when every word is an option.
    """
    if command in _SHELL_INTERPRETERS:
        return _shell_operand_index(args)[0]
    family = (
        "python"
        if command in ("python", "python3") or _VERSIONED_PYTHON_RE.fullmatch(command)
        else "node" if command in ("node", "nodejs") else command
    )
    value_letters, attached_letters, terminal_letters = _CLUSTER_GRAMMAR.get(family, ("", "", ""))
    idx = 0
    n = len(args)
    while idx < n:
        arg = args[idx].strip()
        if arg == "--":
            return idx + 1 if idx + 1 < n else None
        if arg == "-" or not arg.startswith("-"):
            return idx
        if arg.startswith("--"):
            takes_value = family == "node" and arg in _NODE_VALUE_OPTS
            if family == "python" and arg == "--check-hash-based-pycs":
                takes_value = True
            idx += 2 if takes_value else 1
            continue
        if family == "node" and arg in _NODE_VALUE_OPTS:
            idx += 2
            continue
        flags = arg[1:]
        step = 1
        for fidx, ch in enumerate(flags):
            last = fidx + 1 == len(flags)
            if ch in terminal_letters:
                return idx if not last else (idx + 1 if idx + 1 < n else idx)
            if ch in value_letters:
                step = 2 if last else 1
                break
            if ch in attached_letters:
                break
        idx += step
    return None


def _inline_code_region_end(command: str, args: Sequence[str]) -> int | None:
    """Index of the last word contributing inline code, or ``None`` when there is none.

    Reuses ``_extract_inline_interpreter_code`` as the grammar: the region ends at
    the shortest prefix that already yields the full program (``ruby``/``perl``
    may join several ``-e`` words), so options and code words are covered while
    later argv operands stay data.
    """
    full = _extract_inline_interpreter_code(command, args)
    if full[0] is None:
        return None
    for end in range(len(args)):
        if _extract_inline_interpreter_code(command, args[: end + 1]) == full:
            return end
    return len(args) - 1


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


#: GNU ``env`` long options; GNU ``getopt_long`` accepts any unambiguous prefix
#: (``--un HOME`` is ``--unset HOME``, ``--s 'cmd'`` is ``--split-string``).
_ENV_LONG_OPTS = (
    "argv0",
    "ignore-environment",
    "null",
    "unset",
    "chdir",
    "split-string",
    "block-signal",
    "default-signal",
    "ignore-signal",
    "list-signal-handling",
    "debug",
    "help",
    "version",
)
#: Long options whose value may be the NEXT word (mandatory argument).
_ENV_LONG_VALUE_OPTS = frozenset({"argv0", "unset", "chdir", "split-string"})
#: Short options taking a value, attached (``-uHOME``) or as the next word: GNU
#: ``-a``/``-u``/``-C``/``-S`` and BSD ``-u``/``-C``/``-P``/``-S`` (`env` usage on
#: macOS). GNU ``-a``/``--argv0`` (coreutils 9.x) was missing, so ``env -a x
#: VAR={}`` took ``x`` as the utility (round-1 review on PR #5399, M1).
_ENV_SHORT_VALUE_FLAGS = frozenset("auCPS")


@dataclass(frozen=True)
class _EnvArgv:
    """How ``env`` itself reads its argv (indices are into the args after ``env``)."""

    #: ``NAME=value`` operands ``env`` exports (and prints when no utility follows).
    assign_indices: tuple[int, ...] = ()
    #: The wrapped utility, or ``None`` for a bare ``env`` that dumps its environment.
    utility_index: int | None = None
    #: Index of the word carrying ``-S``/``--split-string`` (``None`` when absent).
    split_index: int | None = None
    #: Payload attached to that word (``-S'cmd'``, ``--split-string=cmd``).
    split_inline: str | None = None
    #: Index of a separate payload word (``-S 'cmd'``).
    split_word_index: int | None = None


def _parse_env_argv(args: Sequence[str]) -> _EnvArgv:
    """Parse ``env`` options, ``NAME=value`` operands and the utility like ``env`` does.

    Round-2 review on PR #5394 (comment 7793053089): a hand-rolled walk took
    ``--`` as the end of the whole wrapper (``env -i -- VAR={}`` became a bare
    shell assignment) and ``-iu HOME`` as a flag followed by the utility ``HOME``,
    so both hid an ``env`` that prints ``VAR=<secret>``. ``env`` uses ``getopt``
    in stop-at-first-operand mode: options (clusters, attached or separate
    values, ``-``/``-i``, ``--``) come first, then every operand containing ``=``
    is an assignment, and the first one without ``=`` is the utility.
    """
    idx = 0
    n = len(args)
    while idx < n:
        arg = args[idx].strip()
        if arg == "--":
            idx += 1
            break
        if arg == "-":
            # POSIX spelling of `env -i` (round 4, PR #5394).
            idx += 1
            continue
        if arg.startswith("--"):
            name, eq, value = arg[2:].partition("=")
            matches = [opt for opt in _ENV_LONG_OPTS if opt.startswith(name)] if name else []
            full = name if name in _ENV_LONG_OPTS else (matches[0] if len(matches) == 1 else "")
            if full == "split-string":
                if eq:
                    return _EnvArgv(split_index=idx, split_inline=value)
                return _EnvArgv(split_index=idx, split_word_index=idx + 1 if idx + 1 < n else None)
            idx += 2 if full in _ENV_LONG_VALUE_OPTS and not eq else 1
            continue
        if len(arg) > 1 and arg[0] == "-":
            flags = arg[1:]
            consumed = 0
            for fidx, ch in enumerate(flags):
                if ch == "S":
                    rest = flags[fidx + 1 :]
                    if rest:
                        return _EnvArgv(split_index=idx, split_inline=rest)
                    return _EnvArgv(
                        split_index=idx, split_word_index=idx + 1 if idx + 1 < n else None
                    )
                if ch in _ENV_SHORT_VALUE_FLAGS:
                    consumed = 1 if fidx + 1 == len(flags) else 0
                    break
            idx += 1 + consumed
            continue
        break
    assigns: list[int] = []
    while idx < n and "=" in args[idx]:
        assigns.append(idx)
        idx += 1
    return _EnvArgv(assign_indices=tuple(assigns), utility_index=idx if idx < n else None)


def _assignment_name(text: str, *, env_style: bool = False) -> str | None:
    """Variable name bound by ``text`` (``NAME=value``), or ``None``.

    ``env_style`` accepts any ``NAME=`` spelling, as ``env`` exports (and a bare
    ``env`` prints) ``A.B=value`` too, where a shell assignment needs an identifier.
    """
    match = _ASSIGNMENT_RE.match(text)
    if match is not None:
        return match.group(1)
    if env_style and "=" in text:
        return text.split("=", 1)[0]
    return None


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
        base = hostpath.program_name(text).lower()
        if base not in _WRAPPERS:
            break
        if base == "env":
            env_argv = _parse_env_argv([_word_text(w) for w in words[idx + 1 :]])
            if env_argv.split_index is not None or env_argv.utility_index is None:
                # `env -S ...` (analysed by `_analyze_env_split`) or a bare `env`
                # dump (no utility follows): `env` itself is the command.
                break
            assignments.extend(words[idx + 1 + pos] for pos in env_argv.assign_indices)
            idx += 1 + env_argv.utility_index
            continue
        arg_flags, positional_count = _WRAPPERS[base]
        probe = idx + 1
        pos_seen = 0
        while probe < n:
            tok = _word_text(words[probe]).strip()
            if tok == "--":
                probe += 1
                break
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
        if probe >= n:
            # No wrapped command follows: keep the wrapper as the command.
            break
        idx = probe
    return assignments, words[idx:]


def _is_plain_word(item: _Word | _Op | _Body, values: frozenset[str]) -> bool:
    """True when ``item`` is an unquoted single-piece keyword word in ``values``."""
    return (
        isinstance(item, _Word)
        and len(item.pieces) == 1
        and item.pieces[0].kind == "expand"
        and not item.pieces[0].quoted
        and item.pieces[0].text in values
    )


def _is_var_sliced(text: str, match: re.Match[str]) -> bool:
    """True when ``match`` is a respelling/slicing expansion (incl. ``${arr[0]:0:8}``)."""
    if is_respelling_expansion(text, match):
        return True
    if not match.group(0).startswith("${"):
        return False
    pos = match.end()
    if pos < len(text) and text[pos] == "[":
        close = text.find("]", pos + 1)
        if close >= 0 and close + 1 < len(text):
            rest = text[close + 1 : close + 3]
            if rest[0] in "#%/^,@":
                return True
            if rest[0] == ":" and rest[1:2] not in ("-", "=", "?", "+"):
                return True
    return False


def _collect_trailing_redirs(
    tokens: Sequence[_Word | _Op | _Body], start: int
) -> tuple[list[_Word | _Op | _Body], int]:
    """Collect redirection tokens immediately following a compound group closer."""
    redirs: list[_Word | _Op | _Body] = []
    j = start
    n = len(tokens)
    while j < n:
        cur = tokens[j]
        if isinstance(cur, _Op) and cur.text in REDIRECTS:
            redirs.append(cur)
            if j + 1 < n and isinstance(tokens[j + 1], _Word):
                redirs.append(tokens[j + 1])
                j += 2
            else:
                j += 1
            continue
        if isinstance(cur, _Word) and j + 1 < n:
            nxt = tokens[j + 1]
            if isinstance(nxt, _Op) and nxt.text in REDIRECTS and cur.span[1] == nxt.span[0]:
                txt = _word_text(cur).strip()
                if txt.isdigit() or (txt.startswith("{") and txt.endswith("}")):
                    redirs.append(cur)
                    redirs.append(nxt)
                    if j + 2 < n and isinstance(tokens[j + 2], _Word):
                        redirs.append(tokens[j + 2])
                        j += 3
                    else:
                        j += 2
                    continue
        break
    return redirs, j


def _find_matching_paren(tokens: Sequence[_Word | _Op | _Body], open_idx: int) -> int | None:
    depth = 1
    i = open_idx + 1
    n = len(tokens)
    while i < n:
        item = tokens[i]
        if isinstance(item, _Op):
            if item.text == "(":
                depth += 1
            elif item.text == ")":
                depth -= 1
                if depth == 0:
                    return i
        i += 1
    return None


_CMD_START_KEYWORDS = frozenset({"!", "then", "do", "else", "elif", "if", "while", "until", "{"})


def _find_matching_brace(tokens: Sequence[_Word | _Op | _Body], open_idx: int) -> int | None:
    depth = 1
    at_cmd_start = True
    i = open_idx + 1
    n = len(tokens)
    while i < n:
        item = tokens[i]
        if isinstance(item, _Op):
            if item.text in STAGE_ENDS or item.text in ("|", "|&"):
                at_cmd_start = True
        elif isinstance(item, _Word):
            if at_cmd_start and _is_plain_word(item, frozenset({"{"})):
                depth += 1
                at_cmd_start = True
            elif at_cmd_start and _is_plain_word(item, frozenset({"}"})):
                depth -= 1
                if depth == 0:
                    return i
                at_cmd_start = True
            elif at_cmd_start and _is_plain_word(item, _CMD_START_KEYWORDS):
                at_cmd_start = True
            else:
                at_cmd_start = False
        i += 1
    return None


def _find_matching_done(tokens: Sequence[_Word | _Op | _Body], open_idx: int) -> int | None:
    depth = 1
    first_tok = tokens[open_idx]
    first_kw = _word_text(first_tok) if isinstance(first_tok, _Word) else ""
    at_cmd_start = first_kw in ("while", "until")
    i = open_idx + 1
    n = len(tokens)
    while i < n:
        item = tokens[i]
        if isinstance(item, _Op):
            if item.text in STAGE_ENDS or item.text in ("|", "|&"):
                at_cmd_start = True
        elif isinstance(item, _Word):
            if at_cmd_start and _is_plain_word(item, frozenset({"while", "until"})):
                depth += 1
                at_cmd_start = True
            elif at_cmd_start and _is_plain_word(item, frozenset({"for"})):
                depth += 1
                at_cmd_start = False
            elif at_cmd_start and _is_plain_word(item, frozenset({"done"})):
                depth -= 1
                if depth == 0:
                    return i
                at_cmd_start = True
            elif at_cmd_start and _is_plain_word(item, _CMD_START_KEYWORDS):
                at_cmd_start = True
            else:
                at_cmd_start = False
        i += 1
    return None


def _stage_has_no_command(cur_stage: Sequence[_Word | _Op | _Body]) -> bool:
    for item in cur_stage:
        if isinstance(item, _Word):
            if not _is_plain_word(item, _PREFIX_TOKENS):
                return False
    return True


def _unfulfilled_heredoc_count(tokens: Sequence[_Word | _Op | _Body]) -> int:
    count = 0
    for item in tokens:
        if isinstance(item, _Op) and item.text in ("<<", "<<-"):
            count += 1
        elif isinstance(item, _Body) and count > 0:
            count -= 1
    return count


def _parse_pipelines(tokens: Sequence[_Word | _Op | _Body]) -> list[list[_StageOrGroup]]:
    """Split shell tokens into sequential pipelines, preserving compound groups.

    Recognizes subshells ``(...)``, brace groups ``{ ...; }``, and loops
    ``while``/``until``/``for ... done`` (with their trailing redirections) as
    compound pipeline stages so group outputs flow into downstream pipes and
    trailing loop redirections (e.g. ``done < <(source)``) flow into the loop body.
    """
    pipelines: list[list[_StageOrGroup]] = []
    cur_pipeline: list[_StageOrGroup] = []
    cur_stage: list[_Word | _Op | _Body] = []
    pending_heredocs: list[list[_Word | _Op | _Body]] = []

    i = 0
    n = len(tokens)
    while i < n:
        item = tokens[i]
        if isinstance(item, _Body):
            if pending_heredocs:
                pending_heredocs.pop(0).append(item)
            i += 1
            continue

        if _stage_has_no_command(cur_stage):
            close_idx: int | None = None
            group_kind = ""
            loop_kw = ""
            if isinstance(item, _Op) and item.text == "(":
                close_idx = _find_matching_paren(tokens, i)
                group_kind = "("
            elif _is_plain_word(item, frozenset({"{"})):
                close_idx = _find_matching_brace(tokens, i)
                group_kind = "{"
            elif isinstance(item, _Word) and _is_plain_word(
                item, frozenset({"while", "until", "for"})
            ):
                close_idx = _find_matching_done(tokens, i)
                group_kind = "loop"
                loop_kw = _word_text(item)

            if close_idx is not None:
                inner = list(tokens[i + 1 : close_idx])
                redirs, next_i = _collect_trailing_redirs(tokens, close_idx + 1)
                group = _GroupStage(
                    kind=group_kind,
                    inner_tokens=inner,
                    redir_tokens=redirs,
                    loop_keyword=loop_kw,
                )
                for _ in range(_unfulfilled_heredoc_count(inner)):
                    pending_heredocs.append(group.redir_tokens)
                for tok in redirs:
                    if isinstance(tok, _Op) and tok.text in ("<<", "<<-"):
                        pending_heredocs.append(group.redir_tokens)
                cur_stage = []
                cur_pipeline.append(group)
                i = next_i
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
        i += 1

    if cur_stage:
        cur_pipeline.append(cur_stage)
    if cur_pipeline:
        pipelines.append(cur_pipeline)
    return pipelines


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
        return self._analyze_tokens(
            tokens,
            in_subst=in_subst,
            pipe_in=pipe_in,
            inherited_stdin=None,
            in_secret_run=in_secret_run,
            in_container_exec=in_container_exec,
            depth=depth,
        )

    def _analyze_tokens(
        self,
        tokens: Sequence[_Word | _Op | _Body],
        *,
        in_subst: bool,
        pipe_in: _Taint | None,
        inherited_stdin: _Taint | None,
        in_secret_run: bool,
        in_container_exec: bool,
        depth: int,
    ) -> _Taint | None:
        if depth > _MAX_DEPTH or self.hit is not None:
            return None
        pipelines = _parse_pipelines(tokens)
        last_output: _Taint | None = None
        for stages in pipelines:
            if self.hit is not None:
                return None
            stage_in = pipe_in
            for idx, st in enumerate(stages):
                if self.hit is not None:
                    return None
                writes_to_pipe = idx < len(stages) - 1
                stage_inherited = inherited_stdin if idx == 0 else None
                if isinstance(st, _GroupStage):
                    stage_in = self._analyze_group(
                        st,
                        pipe_in=stage_in,
                        inherited_stdin=stage_inherited,
                        writes_to_pipe=writes_to_pipe,
                        in_subst=in_subst,
                        in_secret_run=in_secret_run,
                        in_container_exec=in_container_exec,
                        depth=depth,
                    )
                else:
                    stage_in = self._analyze_stage(
                        st,
                        pipe_in=stage_in,
                        inherited_stdin=stage_inherited,
                        writes_to_pipe=writes_to_pipe,
                        in_subst=in_subst,
                        in_secret_run=in_secret_run,
                        in_container_exec=in_container_exec,
                        depth=depth,
                    )
            if stage_in is not None:
                last_output = _merge_taint(last_output, stage_in)
            pipe_in = None
        return last_output

    def _analyze_group(
        self,
        group: _GroupStage,
        *,
        pipe_in: _Taint | None,
        inherited_stdin: _Taint | None,
        writes_to_pipe: bool,
        in_subst: bool,
        in_secret_run: bool,
        in_container_exec: bool,
        depth: int,
    ) -> _Taint | None:
        if depth > _MAX_DEPTH or self.hit is not None:
            return None
        (
            _redir_indices,
            stdout_discarded,
            stdout_file,
            to_stderr,
            stdin_words,
            stdin_paths,
            bodies,
        ) = self._extract_redirections(group.redir_tokens)

        group_stdin = _merge_taint(pipe_in, inherited_stdin)
        for sw in stdin_words:
            wt, _ = self._eval_word_taint(sw, depth=depth)
            if self.hit is not None:
                return None
            if wt is not None:
                group_stdin = _merge_taint(group_stdin, wt)
        for sp in stdin_paths:
            norm = os.path.normpath(sp)
            if norm in self.tainted_paths:
                group_stdin = _merge_taint(group_stdin, self.tainted_paths[norm])
        for body in bodies:
            bt = self._eval_body_taint(body, depth=depth)
            if self.hit is not None:
                return None
            if bt is not None:
                group_stdin = _merge_taint(group_stdin, bt)

        inner_captured = (
            in_subst or writes_to_pipe or stdout_file is not None or stdout_discarded
        ) and not to_stderr

        inner_tokens = group.inner_tokens
        saved_vars: dict[str, _Taint] | None = (
            dict(self.tainted_vars) if group.kind == "(" else None
        )
        try:
            # Handle `for VAR [in WORDS...]; do ... done` header binding.
            if group.kind == "loop" and group.loop_keyword == "for":
                sep_idx = next(
                    (
                        k
                        for k, tok in enumerate(inner_tokens)
                        if (isinstance(tok, _Op) and tok.text in (";", "\n"))
                        or _is_plain_word(tok, frozenset({"do"}))
                    ),
                    len(inner_tokens),
                )
                header_words = [t for t in inner_tokens[:sep_idx] if isinstance(t, _Word)]
                if header_words:
                    loop_var = _word_text(header_words[0]).strip()
                    if len(header_words) >= 2 and _word_text(header_words[1]).strip() == "in":
                        val_taint, val_sliced = self._eval_args_taint(header_words[2:], depth=depth)
                        if self.hit is not None:
                            return None
                        if val_taint is not None and val_taint.kind != "bare-env":
                            if val_sliced and not val_taint.transformed_by:
                                val_taint = replace(val_taint, transformed_by="parameter-slicing")
                            self.tainted_vars[loop_var] = val_taint
                        else:
                            self.tainted_vars.pop(loop_var, None)
                    elif len(header_words) == 1 and "@" in self.tainted_vars:
                        self.tainted_vars[loop_var] = self.tainted_vars["@"]
                inner_tokens = inner_tokens[sep_idx + 1 :]

            out = self._analyze_tokens(
                inner_tokens,
                in_subst=inner_captured,
                pipe_in=None,
                inherited_stdin=group_stdin,
                in_secret_run=in_secret_run,
                in_container_exec=in_container_exec,
                depth=depth + 1,
            )
        finally:
            if saved_vars is not None:
                self.tainted_vars = saved_vars

        if self.hit is not None:
            return None
        if out is not None:
            if stdout_file is not None:
                self.tainted_paths[stdout_file] = out
                return None
            if stdout_discarded:
                return None
        return out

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
                    if _is_var_sliced(piece.text, match):
                        sliced = True
                        var_taint = replace(
                            var_taint,
                            transformed_by=var_taint.transformed_by or "parameter-slicing",
                        )
                    found_taint = _merge_taint(found_taint, var_taint)
                # Compound array assignments like ``arr=($(source))`` fold ``(...)``
                # into a single ``expand`` piece in ``tokenize_shell``; scan any
                # embedded ``$(...)`` or backticks inside it.
                if "$(" in piece.text or "`" in piece.text:
                    for inner, _span in iter_expansions(piece.text):
                        sub_taint = self.analyze(inner, in_subst=True, depth=depth + 1)
                        if self.hit is not None:
                            return None, False
                        if sub_taint is not None:
                            found_taint = _merge_taint(found_taint, sub_taint)
        return found_taint, sliced

    def _eval_body_taint(self, body: _Body, *, depth: int) -> _Taint | None:
        found: _Taint | None = None
        piece = body.piece
        if piece.kind != "expand":
            # Synthetic placeholder vars were already expanded by an outer ``xargs -I``
            # or double-quoted ``sh -c`` before the inner shell parsed ``<<'EOF'``.
            for vname, vt in self.tainted_vars.items():
                if vname.startswith("__lop_") and f"${{{vname}}}" in piece.text:
                    found = _merge_taint(found, vt)
            return found
        for match in _VAR_REF_RE.finditer(piece.text):
            var_name = match.group(1) or match.group(2)
            if not var_name:
                continue
            var_taint = self.tainted_vars.get(var_name)
            if var_taint is not None:
                if _is_var_sliced(piece.text, match):
                    var_taint = replace(
                        var_taint,
                        transformed_by=var_taint.transformed_by or "parameter-slicing",
                    )
                found = _merge_taint(found, var_taint)
        # Unquoted heredoc bodies also execute ``$(...)`` and backtick substitutions.
        if "$(" in piece.text or "`" in piece.text:
            for inner, _span in iter_expansions(piece.text):
                sub_taint = self.analyze(inner, in_subst=True, depth=depth + 1)
                if self.hit is not None:
                    return None
                if sub_taint is not None:
                    found = _merge_taint(found, sub_taint)
        return found

    def _materialize_script_word(
        self,
        word: _Word,
        *,
        depth: int,
        extra_vars: dict[str, _Taint],
        synth_vars: dict[str, _Taint],
    ) -> str:
        """Reconstruct a ``sh -c``/``eval`` script word while preserving outer-shell taint."""
        out_parts: list[str] = []
        in_sq = False

        def _update_sq(segment: str) -> None:
            nonlocal in_sq
            idx = 0
            while idx < len(segment):
                ch = segment[idx]
                if not in_sq and ch == "\\":
                    idx += 2
                    continue
                if ch == "'":
                    in_sq = not in_sq
                idx += 1

        for piece in word.pieces:
            if piece.kind == "literal":
                out_parts.append(piece.text)
                _update_sq(piece.text)
                continue
            if piece.kind == "subst":
                sub_taint = self.analyze(piece.text, in_subst=True, depth=depth + 1)
                if self.hit is not None:
                    return ""
                if sub_taint is not None and sub_taint.kind != "bare-env":
                    key = f"__lop_sub_{len(synth_vars)}"
                    synth_vars[key] = sub_taint
                    out_parts.append(f"'\"${{{key}}}\"'" if in_sq else f"${{{key}}}")
                else:
                    out_parts.append("" if in_sq else "''")
                continue
            text = piece.text
            last = 0
            for match in _VAR_REF_RE.finditer(text):
                prefix = text[last : match.start()]
                out_parts.append(prefix)
                _update_sq(prefix)
                var_name = match.group(1) or match.group(2)
                var_taint = (
                    extra_vars.get(var_name) or self.tainted_vars.get(var_name)
                    if var_name
                    else None
                )
                if var_taint is not None and var_taint.kind != "bare-env":
                    if _is_var_sliced(text, match):
                        var_taint = replace(
                            var_taint,
                            transformed_by=var_taint.transformed_by or "parameter-slicing",
                        )
                    key = f"__lop_var_{len(synth_vars)}"
                    synth_vars[key] = var_taint
                    end_pos = match.end()
                    if match.group(0).startswith("${"):
                        close = text.find("}", end_pos)
                        if close >= 0:
                            end_pos = close + 1
                    out_parts.append(f"'\"${{{key}}}\"'" if in_sq else f"${{{key}}}")
                    last = end_pos
                else:
                    seg = text[match.start() : match.end()]
                    out_parts.append(seg)
                    _update_sq(seg)
                    last = match.end()
            tail = text[last:]
            out_parts.append(tail)
            _update_sq(tail)
        return "".join(out_parts)

    def _file_arg_taint(self, arg_texts: Sequence[str]) -> _Taint | None:
        for arg in arg_texts:
            if not arg or arg.startswith("-"):
                continue
            norm = os.path.normpath(arg)
            if norm in self.tainted_paths:
                return self.tainted_paths[norm]
        return None

    def _bind_assignment(
        self,
        word: _Word,
        *,
        depth: int,
        target_map: dict[str, _Taint],
        env_style: bool = False,
    ) -> None:
        var_name = _assignment_name(_word_text(word), env_style=env_style)
        if var_name is None:
            return
        taint, sliced = self._eval_word_taint(word, depth=depth)
        if self.hit is not None:
            return
        if taint is not None and taint.kind != "bare-env":
            if sliced and not taint.transformed_by:
                taint = replace(taint, transformed_by="parameter-slicing")
            target_map[var_name] = taint
        else:
            target_map.pop(var_name, None)

    def _bind_transient_assignment(
        self,
        word: _Word,
        *,
        depth: int,
        target_map: dict[str, _Taint],
        xargs_arg_taint: _Taint | None,
        xargs_replace_str: str | None,
    ) -> None:
        """Bind a per-command ``NAME=value`` (leading or ``env`` operand) into ``target_map``.

        Round 3, PR #5386 (W3-2): under ``xargs -I{}`` the placeholder is rewritten
        inside assignment operands too, so ``xargs -I{} env VAR={} sh -c 'echo "$VAR"'``
        hands the secret to ``$VAR`` even though ``{}`` is literal to the outer shell.
        The placeholder taints ``NAME`` when it appears in the quote-removed word
        (so ``VAR={""}`` / ``VAR={'}'``, which ``xargs`` receives as ``VAR={}``,
        count) or in any command-substitution text, whose output ``xargs`` would
        also rewrite. Round 4, PR #5394 (W4-1): any other outer expansion in the
        word (``VAR=$X`` with ``X='{}'``, ``VAR="$(printf '{%s}')"``) may produce
        the placeholder too, so it taints ``NAME`` as well. The value is data, not
        code, so tainting (rather than refusing) is exact here.
        """
        self._bind_assignment(word, depth=depth, target_map=target_map, env_style=True)
        if self.hit is not None:
            return
        if (
            not xargs_replace_str
            or xargs_arg_taint is None
            or xargs_arg_taint.kind == "bare-env"
            or (
                xargs_replace_str not in _word_text(word)
                and not any(xargs_replace_str in piece.text for piece in word.pieces)
                and not _word_has_outer_expansion(word)
            )
        ):
            return
        var_name = _assignment_name(_word_text(word), env_style=True)
        if var_name is None:
            return
        merged = _merge_taint(target_map.get(var_name), xargs_arg_taint)
        if merged is not None:
            target_map[var_name] = merged

    def _refuse_dynamic_interpreter_argv(
        self,
        command: str,
        arg_words: Sequence[_Word],
        arg_texts: Sequence[str],
        *,
        xargs_arg_taint: _Taint | None,
    ) -> bool:
        """Fail closed on a shell/interpreter under secret ``xargs`` input whose code is unknown.

        Round-2 review on PR #5394 (comment 7793053089): the W4-1 rule only looked
        at a literal ``-c`` script under ``-I``. ``xargs sh "$@"``, ``sh "${A[@]}"``,
        ``IFS=, ... sh $X``, ``sh -c "$S"`` and ``python3 -c "$S"`` / ``perl -e
        "$S"`` / ``node -e "$S"`` / ``ruby -e "$S"`` take their options and code
        from the outer shell, so the guard cannot see ``-c`` or the program text
        while ``xargs`` appends (or substitutes) the secret as its argv. Everything
        up to and including the script/code word must be literal; operands after
        a literal script are data and keep the existing taint handling. With no
        literal script found, any outer-expanded word refuses.
        """
        if xargs_arg_taint is None or xargs_arg_taint.kind == "bare-env":
            return False
        if not (
            command in _SHELL_INTERPRETERS
            or command in _INLINE_CODE_INTERPRETERS
            or _VERSIONED_PYTHON_RE.fullmatch(command)
        ):
            return False
        region_end = _interpreter_region_end(command, arg_texts)
        if command not in _SHELL_INTERPRETERS and region_end is not None:
            # With `-e`/`-p` code before it, node/ruby/perl read the first operand
            # as the program's argv, not as a script: stop just before it.
            code_end = _inline_code_region_end(command, arg_texts)
            if code_end is not None and code_end < region_end:
                region_end -= 1
        region = arg_words if region_end is None else arg_words[: region_end + 1]
        if not any(_word_has_outer_expansion(word) for word in region):
            return False
        self._record_hit(
            xargs_arg_taint.source_label, f"{command} script/argv via outer-shell expansion"
        )
        return True

    def _refuse_outer_expanded_xargs_script(
        self,
        script_words: Sequence[_Word],
        *,
        xargs_arg_taint: _Taint | None,
        xargs_replace_str: str | None,
    ) -> bool:
        """Fail closed on an ``xargs -I`` script whose text the outer shell still rewrites.

        Round 4, PR #5394 (W4-1): ``sh -c``/``bash -c``/``eval``/``env -S`` script
        words are CODE. An outer ``$X``/``$(...)``/backtick (or glob/brace list)
        can inject both the placeholder and arbitrary commands around it
        (``X='{}; echo {} | rev'; ... | xargs -I{} sh -c "mongosh $X"``), so
        tainting the reference would still pass the injected pipeline. With secret
        ``xargs`` stdin and an active placeholder the script is refused outright;
        benign ``xargs`` use (untainted stdin, or no ``-I``) is untouched.
        """
        if not xargs_replace_str or xargs_arg_taint is None or xargs_arg_taint.kind == "bare-env":
            return False
        if not any(_word_has_outer_expansion(word) for word in script_words):
            return False
        self._record_hit(
            xargs_arg_taint.source_label, "xargs placeholder via outer-shell expansion"
        )
        return True

    def _analyze_stage(
        self,
        stage: list[_Word | _Op | _Body],
        *,
        pipe_in: _Taint | None,
        inherited_stdin: _Taint | None = None,
        writes_to_pipe: bool,
        in_subst: bool,
        in_secret_run: bool,
        in_container_exec: bool,
        depth: int,
        xargs_arg_taint: _Taint | None = None,
        xargs_replace_str: str | None = None,
        from_xargs: bool = False,
        outer_stdout_override: tuple[bool, str | None, bool] | None = None,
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
        if outer_stdout_override is not None:
            o_disc, o_file, o_stderr = outer_stdout_override
            if not stdout_discarded and stdout_file is None and not to_stderr:
                stdout_discarded, stdout_file, to_stderr = o_disc, o_file, o_stderr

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
            if self.hit is not None:
                return None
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
            self._bind_transient_assignment(
                assign_word,
                depth=depth,
                target_map=transient_vars,
                xargs_arg_taint=xargs_arg_taint,
                xargs_replace_str=xargs_replace_str,
            )
            if self.hit is not None:
                return None

        cmd_word = cmd_words[0]
        arg_words = cmd_words[1:]
        cmd_raw = _word_text(cmd_word).strip()
        command = hostpath.program_name(cmd_raw).lower()
        arg_texts = [_word_text(w) for w in arg_words]

        # Bare `env NAME=value` (no wrapped command) prints its own bindings, so a
        # tainted assignment operand makes the dump secret-bearing (round 3, PR
        # #5386, W3-2: `xargs -I{} env VAR={} | rev`). `env -S` binds its own.
        if command == "env":
            bare_env = _parse_env_argv(arg_texts)
            # Operands are found the way `env` finds them (after `--`, clusters
            # such as `-iu HOME`, and with any `NAME=` spelling `env` accepts).
            for pos in bare_env.assign_indices if bare_env.split_index is None else ():
                self._bind_transient_assignment(
                    arg_words[pos],
                    depth=depth,
                    target_map=transient_vars,
                    xargs_arg_taint=xargs_arg_taint,
                    xargs_replace_str=xargs_replace_str,
                )
                if self.hit is not None:
                    return None

        # Inherited group/loop stdin flows to commands that read stdin, never to
        # `echo`/`printf` which only emit their operands.
        if inherited_stdin is not None and command not in ("echo", "printf", "print"):
            stdin_taint = _merge_taint(stdin_taint, inherited_stdin)

        # Reaches visible stdout/stderr?
        reaches_stdout = (
            not in_subst and not writes_to_pipe and not stdout_discarded and stdout_file is None
        ) or to_stderr
        inner_captured = (
            in_subst or writes_to_pipe or stdout_file is not None or stdout_discarded
        ) and not to_stderr

        # --- 1. Binding builtins (`export raw="$(source)"`, `declare`, `local`, `readonly`) ---
        if command in _BINDING_BUILTINS:
            printing_flag = any(
                a == "-p" or (a.startswith("-") and not a.startswith("--") and "p" in a[1:])
                for a in arg_texts
            )
            operands = [w for w, t in zip(arg_words, arg_texts) if not t.startswith("-")]
            if not operands or printing_flag:
                # `declare -p raw`, bare `declare -p`, bare `export -p`, bare `readonly -p`, etc.
                found_var_taint: _Taint | None = None
                if operands:
                    for op_w in operands:
                        vname = _word_text(op_w).split("=", 1)[0]
                        vt = transient_vars.get(vname) or self.tainted_vars.get(vname)
                        if vt is not None and vt.kind != "bare-env":
                            found_var_taint = _merge_taint(found_var_taint, vt)
                else:
                    for vt in (*transient_vars.values(), *self.tainted_vars.values()):
                        if vt.kind != "bare-env":
                            found_var_taint = _merge_taint(found_var_taint, vt)
                if found_var_taint is not None:
                    if found_var_taint.kind != "lop-value" or found_var_taint.transformed_by:
                        if reaches_stdout:
                            self._record_hit(found_var_taint.source_label, command)
                            return None
                    if stdout_file is not None:
                        self.tainted_paths[stdout_file] = found_var_taint
                        return None
                    if stdout_discarded:
                        return None
                    return found_var_taint if (writes_to_pipe or in_subst) else None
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
            arg_taint = _merge_taint(arg_taint, xargs_arg_taint)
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

        file_taint = self._file_arg_taint(arg_texts)
        if command in _JQ_YQ_COMMANDS:
            jq_taint = file_taint if file_taint is not None else stdin_taint
            if jq_taint is not None and _is_key_only_jq_yq(arg_texts, jq_taint):
                return None

        if (
            file_taint is None
            and stdin_taint is not None
            and stdin_taint.kind in ("env-dump", "env-dump-filtered", "bare-env")
            and not stdin_taint.transformed_by
            and _is_key_only_env_extractor(command, arg_texts)
        ):
            return None

        # --- 4. Dynamic wrappers & sub-shells (`xargs`, `env -S`, `eval`, `sh -c`) ---
        if command == "xargs":
            return self._analyze_xargs(
                arg_words,
                arg_texts,
                stdin_taint=stdin_taint,
                writes_to_pipe=writes_to_pipe,
                in_subst=in_subst,
                stdout_discarded=stdout_discarded,
                stdout_file=stdout_file,
                to_stderr=to_stderr,
                reaches_stdout=reaches_stdout,
                in_secret_run=in_secret_run,
                in_container_exec=in_container_exec,
                transient_vars=transient_vars,
                depth=depth,
            )

        if command == "env" and self._has_env_split_string(arg_texts):
            return self._analyze_env_split(
                arg_words,
                arg_texts,
                stdin_taint=stdin_taint,
                writes_to_pipe=writes_to_pipe,
                in_subst=in_subst,
                stdout_discarded=stdout_discarded,
                stdout_file=stdout_file,
                to_stderr=to_stderr,
                reaches_stdout=reaches_stdout,
                in_secret_run=in_secret_run,
                in_container_exec=in_container_exec,
                transient_vars=transient_vars,
                depth=depth,
                env_word=cmd_word,
                xargs_arg_taint=xargs_arg_taint,
                xargs_replace_str=xargs_replace_str,
                from_xargs=from_xargs,
            )

        if self._refuse_dynamic_interpreter_argv(
            command, arg_words, arg_texts, xargs_arg_taint=xargs_arg_taint
        ):
            return None

        if command == "eval":
            eval_words = arg_words[1:] if arg_texts and arg_texts[0] == "--" else arg_words
            if self._refuse_outer_expanded_xargs_script(
                eval_words, xargs_arg_taint=xargs_arg_taint, xargs_replace_str=xargs_replace_str
            ):
                return None
            if eval_words:
                synth_vars: dict[str, _Taint] = {}
                script_pieces: list[str] = []
                for ew in eval_words:
                    script_pieces.append(
                        self._materialize_script_word(
                            ew, depth=depth, extra_vars=transient_vars, synth_vars=synth_vars
                        )
                    )
                    if self.hit is not None:
                        return None
                eval_script = " ".join(script_pieces)
                if xargs_arg_taint is not None and xargs_arg_taint.kind != "bare-env":
                    xkey = f"__lop_xargs_{len(synth_vars)}"
                    if xargs_replace_str:
                        eval_script, replaced, exhaustive = _substitute_xargs_placeholder(
                            eval_script, xargs_replace_str, xkey
                        )
                        if not exhaustive:
                            self._record_hit(xargs_arg_taint.source_label, "xargs placeholder")
                            return None
                        if replaced:
                            synth_vars[xkey] = xargs_arg_taint
                    else:
                        synth_vars[xkey] = xargs_arg_taint
                        eval_script = f"{eval_script} ${{{xkey}}}"
                saved_trans: dict[str, _Taint | None] = {
                    k: self.tainted_vars.get(k) for k in transient_vars
                }
                self.tainted_vars.update(transient_vars)
                self.tainted_vars.update(synth_vars)
                try:
                    out = self.analyze(
                        eval_script,
                        in_subst=inner_captured,
                        pipe_in=stdin_taint,
                        in_secret_run=in_secret_run,
                        in_container_exec=in_container_exec,
                        depth=depth + 1,
                    )
                finally:
                    for k in synth_vars:
                        self.tainted_vars.pop(k, None)
                    for k, prev in saved_trans.items():
                        if prev is None:
                            if self.tainted_vars.get(k) == transient_vars.get(k):
                                self.tainted_vars.pop(k, None)
                        elif self.tainted_vars.get(k) == transient_vars.get(k):
                            self.tainted_vars[k] = prev
                if self.hit is not None:
                    return None
                if out is not None and stdout_file is not None:
                    self.tainted_paths[stdout_file] = out
                    return None
                if stdout_discarded:
                    return None
                return out
            return None

        if command in _SHELL_INTERPRETERS:
            inv = _extract_shell_c_invocation(arg_words)
            if inv is not None:
                script_word, positional_words = inv
                synth_vars = {}
                inner_script = self._materialize_script_word(
                    script_word,
                    depth=depth,
                    extra_vars=transient_vars,
                    synth_vars=synth_vars,
                )
                if self.hit is not None:
                    return None
                pos_taints: dict[str, _Taint] = {}
                all_pos_taint: _Taint | None = None
                for pos_idx, pw in enumerate(positional_words):
                    pt, ps = self._eval_word_taint(pw, depth=depth, extra_vars=transient_vars)
                    if self.hit is not None:
                        return None
                    if pt is not None and pt.kind != "bare-env":
                        if ps and not pt.transformed_by:
                            pt = replace(pt, transformed_by="parameter-slicing")
                        pos_taints[str(pos_idx)] = pt
                        if pos_idx >= 1:
                            all_pos_taint = _merge_taint(all_pos_taint, pt)
                if xargs_arg_taint is not None and xargs_arg_taint.kind != "bare-env":
                    if xargs_replace_str:
                        # `xargs -I`/`-J`/`--replace` substitutes placeholder literals
                        # directly into the `-c` script and/or explicit positional args.
                        xkey = f"__lop_xargs_{len(synth_vars)}"
                        inner_script, replaced, exhaustive = _substitute_xargs_placeholder(
                            inner_script, xargs_replace_str, xkey
                        )
                        if not exhaustive:
                            self._record_hit(xargs_arg_taint.source_label, "xargs placeholder")
                            return None
                        if replaced:
                            synth_vars[xkey] = xargs_arg_taint
                        for pos_idx, pw in enumerate(positional_words):
                            # Positional operands are data (`$1`), so an outer
                            # expansion that may yield the placeholder taints
                            # them instead of refusing (round 4, W4-1).
                            if xargs_replace_str in _word_text(pw) or _word_has_outer_expansion(pw):
                                merged_pos = _merge_taint(
                                    pos_taints.get(str(pos_idx)), xargs_arg_taint
                                )
                                if merged_pos is not None:
                                    pos_taints[str(pos_idx)] = merged_pos
                                if pos_idx >= 1:
                                    all_pos_taint = _merge_taint(all_pos_taint, xargs_arg_taint)
                    else:
                        # `xargs` appends stdin items after explicit positional operands.
                        if not positional_words:
                            merged_zero = _merge_taint(pos_taints.get("0"), xargs_arg_taint)
                            if merged_zero is not None:
                                pos_taints["0"] = merged_zero
                        merged_one = _merge_taint(pos_taints.get("1"), xargs_arg_taint)
                        if merged_one is not None:
                            pos_taints["1"] = merged_one
                        next_pos = str(len(positional_words))
                        merged_next = _merge_taint(pos_taints.get(next_pos), xargs_arg_taint)
                        if merged_next is not None:
                            pos_taints[next_pos] = merged_next
                        all_pos_taint = _merge_taint(all_pos_taint, xargs_arg_taint)
                if all_pos_taint is not None:
                    pos_taints["@"] = all_pos_taint
                    pos_taints["*"] = all_pos_taint

                # A script the lexer cannot read (an unbalanced quote after ANSI-C
                # decoding, say) used to be skipped silently, yet bash runs every
                # line before the faulty one. With secret material flowing into the
                # script (stdin, `xargs`, tainted vars or operands), fail closed.
                try:
                    tokenize_shell(inner_script)
                except LexFault:
                    script_taint = _merge_taint(stdin_taint, xargs_arg_taint)
                    for vt in (*transient_vars.values(), *synth_vars.values()):
                        script_taint = _merge_taint(script_taint, vt)
                    for vt in pos_taints.values():
                        script_taint = _merge_taint(script_taint, vt)
                    if script_taint is not None and script_taint.kind != "bare-env":
                        self._record_hit(script_taint.source_label, f"unparseable {command} -c")
                        return None

                saved = dict(self.tainted_vars)
                # Clear outer positional params so only this subshell's operands bind.
                for k in list(self.tainted_vars):
                    if k.isdigit() or k in ("@", "*"):
                        self.tainted_vars.pop(k, None)
                self.tainted_vars.update(transient_vars)
                self.tainted_vars.update(synth_vars)
                self.tainted_vars.update(pos_taints)
                try:
                    out = self.analyze(
                        inner_script,
                        in_subst=inner_captured,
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
        arg_taint = _merge_taint(arg_taint, xargs_arg_taint)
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
            transient_vars=transient_vars,
            from_xargs=from_xargs,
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
            is_python = command in ("python", "python3") or bool(
                _VERSIONED_PYTHON_RE.fullmatch(command)
            )
            if (
                is_python
                and stdin_taint is not None
                and stdin_taint.kind != "bare-env"
                and (
                    python_is_interactive(arg_texts)
                    or has_pythoninspect_env([_word_text(w).strip() for w in inline_assigns])
                )
            ):
                # Interactive Python (`-i` / `PYTHONINSPECT=1`) reads piped stdin as
                # REPL input after `-m`/`-c`/script exits and echoes raw secret lines in
                # NameError/SyntaxError tracebacks directly to stderr.
                self._record_hit(stdin_taint.source_label, f"{command} -i")
                return None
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

    @staticmethod
    def _has_env_split_string(arg_texts: Sequence[str]) -> bool:
        return _parse_env_argv(arg_texts).split_index is not None

    def _analyze_xargs(
        self,
        arg_words: Sequence[_Word],
        arg_texts: Sequence[str],
        *,
        stdin_taint: _Taint | None,
        writes_to_pipe: bool,
        in_subst: bool,
        stdout_discarded: bool,
        stdout_file: str | None,
        to_stderr: bool,
        reaches_stdout: bool,
        in_secret_run: bool,
        in_container_exec: bool,
        transient_vars: dict[str, _Taint],
        depth: int,
    ) -> _Taint | None:
        if depth > _MAX_DEPTH or self.hit is not None:
            return None
        input_taint = stdin_taint
        replace_str: str | None = None
        idx = 0
        n = len(arg_words)
        while idx < n:
            tok = arg_texts[idx]
            if tok == "--":
                idx += 1
                break
            if not tok.startswith("-") or tok == "-":
                break
            # Evaluate any substitutions embedded inside xargs flag tokens.
            self._eval_word_taint(arg_words[idx], depth=depth, extra_vars=transient_vars)
            if self.hit is not None:
                return None
            if tok in ("-a", "--arg-file") and idx + 1 < n:
                arg_file_path = os.path.normpath(arg_texts[idx + 1])
                if arg_file_path in self.tainted_paths:
                    input_taint = _merge_taint(input_taint, self.tainted_paths[arg_file_path])
                idx += 2
                continue
            if tok.startswith("--arg-file="):
                arg_file_path = os.path.normpath(tok.split("=", 1)[1])
                if arg_file_path in self.tainted_paths:
                    input_taint = _merge_taint(input_taint, self.tainted_paths[arg_file_path])
                idx += 1
                continue
            if tok.startswith("-a") and len(tok) > 2:
                arg_file_path = os.path.normpath(tok[2:])
                if arg_file_path in self.tainted_paths:
                    input_taint = _merge_taint(input_taint, self.tainted_paths[arg_file_path])
                idx += 1
                continue
            if tok in ("-I", "-J"):
                if idx + 1 < n:
                    self._eval_word_taint(
                        arg_words[idx + 1], depth=depth, extra_vars=transient_vars
                    )
                    if self.hit is not None:
                        return None
                    replace_str = arg_texts[idx + 1]
                    idx += 2
                else:
                    idx += 1
                continue
            if tok == "--replace":
                replace_str = "{}"
                idx += 1
                continue
            if tok.startswith("--replace="):
                replace_str = tok.split("=", 1)[1] or "{}"
                idx += 1
                continue
            if tok == "--max-lines":
                # GNU `--max-lines` takes an optional count; only consume a numeric arg.
                if idx + 1 < n and arg_texts[idx + 1].isdigit():
                    idx += 2
                else:
                    idx += 1
                continue
            if tok in ("--eof",) or tok.startswith(("--eof=", "--max-lines=")):
                idx += 1
                continue
            if tok in _XARGS_ONE_ARG_FLAGS:
                if idx + 1 < n:
                    self._eval_word_taint(
                        arg_words[idx + 1], depth=depth, extra_vars=transient_vars
                    )
                    if self.hit is not None:
                        return None
                    idx += 2
                else:
                    idx += 1
                continue
            if tok.startswith("--"):
                idx += 1
                continue
            # Short option cluster (e.g. `-0n1`, `-0I {}`, `-I{}`, `-J{}`, `-0i`, `-iVAL`).
            flags = tok[1:]
            consume_next = False
            for fidx, ch in enumerate(flags):
                if ch == "i":
                    # GNU deprecated alias for `--replace[=replace-str]`; never consumes next token.
                    replace_str = flags[fidx + 1 :] or "{}"
                    break
                if ch == "e":
                    # GNU deprecated optional-arg `--eof[=eof-str]`; never consumes next token.
                    break
                if ch == "l":
                    # Optional numeric arg; only consume next token if purely digits.
                    if fidx + 1 >= len(flags) and idx + 1 < n and arg_texts[idx + 1].isdigit():
                        consume_next = True
                    break
                if ch in _XARGS_SHORT_ARG_CHARS:
                    if fidx + 1 >= len(flags):
                        consume_next = True
                        if idx + 1 < n:
                            self._eval_word_taint(
                                arg_words[idx + 1], depth=depth, extra_vars=transient_vars
                            )
                            if self.hit is not None:
                                return None
                            if ch in ("I", "J"):
                                replace_str = arg_texts[idx + 1]
                            elif ch == "a":
                                arg_file_path = os.path.normpath(arg_texts[idx + 1])
                                if arg_file_path in self.tainted_paths:
                                    input_taint = _merge_taint(
                                        input_taint, self.tainted_paths[arg_file_path]
                                    )
                    elif ch in ("I", "J"):
                        replace_str = flags[fidx + 1 :]
                    elif ch == "a":
                        arg_file_path = os.path.normpath(flags[fidx + 1 :])
                        if arg_file_path in self.tainted_paths:
                            input_taint = _merge_taint(
                                input_taint, self.tainted_paths[arg_file_path]
                            )
                    break
            idx += 2 if consume_next and idx + 1 < n else 1

        # Round 4, PR #5394 (W4-1): the parse above reads source text, but `xargs`
        # parses the argv the OUTER shell produced. `P='{}'; ... | xargs -I "$P" sh
        # -c 'echo {} | rev'` hides the placeholder, and a quoted `"$OPT"` holding
        # `-I{}` is taken for the utility name while `xargs` treats it as an option.
        # With secret input, refuse when any option word, option value, or the
        # utility word itself is still rewritten by the outer shell.
        if input_taint is not None and input_taint.kind != "bare-env":
            if any(_word_has_outer_expansion(word) for word in arg_words[: idx + 1]):
                self._record_hit(
                    input_taint.source_label, "xargs options via outer-shell expansion"
                )
                return None

        target_words: list[_Word | _Op | _Body] = list(arg_words[idx:])
        if not target_words:
            # Bare `xargs` defaults to `echo`, emitting tainted stdin to stdout.
            if input_taint is None:
                return None
            if input_taint.kind == "bare-env":
                return input_taint if writes_to_pipe else None
            if reaches_stdout:
                self._record_hit(input_taint.source_label, "xargs")
                return None
            if stdout_file is not None:
                self.tainted_paths[stdout_file] = input_taint
                return None
            if stdout_discarded:
                return None
            return input_taint

        return self._analyze_stage(
            target_words,
            pipe_in=None,
            writes_to_pipe=writes_to_pipe,
            in_subst=in_subst,
            in_secret_run=in_secret_run,
            in_container_exec=in_container_exec,
            depth=depth + 1,
            xargs_arg_taint=input_taint,
            xargs_replace_str=replace_str,
            from_xargs=True,
            outer_stdout_override=(stdout_discarded, stdout_file, to_stderr),
        )

    def _analyze_env_split(
        self,
        arg_words: Sequence[_Word],
        arg_texts: Sequence[str],
        *,
        stdin_taint: _Taint | None,
        writes_to_pipe: bool,
        in_subst: bool,
        stdout_discarded: bool,
        stdout_file: str | None,
        to_stderr: bool,
        reaches_stdout: bool,
        in_secret_run: bool,
        in_container_exec: bool,
        transient_vars: dict[str, _Taint],
        depth: int,
        env_word: _Word,
        xargs_arg_taint: _Taint | None = None,
        xargs_replace_str: str | None = None,
        from_xargs: bool = False,
    ) -> _Taint | None:
        if depth > _MAX_DEPTH or self.hit is not None:
            return None
        env_argv = _parse_env_argv(arg_texts)
        if env_argv.split_index is None:
            return None
        payload_word: _Word | None = None
        payload_inline = env_argv.split_inline
        if payload_inline is not None:
            payload_src: _Word | None = arg_words[env_argv.split_index]
            trailing_words = list(arg_words[env_argv.split_index + 1 :])
        elif env_argv.split_word_index is not None:
            payload_word = payload_src = arg_words[env_argv.split_word_index]
            trailing_words = list(arg_words[env_argv.split_word_index + 1 :])
        else:
            return None

        # The `-S` payload is re-parsed as a command line (code), so it gets the
        # same W4-1 refusal as an `sh -c` script under a secret `xargs -I`.
        if payload_src is not None and self._refuse_outer_expanded_xargs_script(
            [payload_src], xargs_arg_taint=xargs_arg_taint, xargs_replace_str=xargs_replace_str
        ):
            return None

        synth_vars: dict[str, _Taint] = {}
        if payload_word is not None:
            split_text = self._materialize_script_word(
                payload_word, depth=depth, extra_vars=transient_vars, synth_vars=synth_vars
            )
            if self.hit is not None:
                return None
        elif payload_inline is not None:
            split_text = payload_inline
        else:
            return None

        try:
            split_tokens = tokenize_shell(split_text)
        except LexFault:
            if stdin_taint is not None and stdin_taint.kind != "bare-env" and reaches_stdout:
                self._record_hit(stdin_taint.source_label, "env -S")
            return None

        # `env` splices the split words into its argv in place of `-S` and keeps
        # parsing options from there, so re-run the stage as `env <split...>
        # <rest...>`: `env -S '-i VAR={}'` is a bare dump, `env -S 'sh -c ...'`
        # wraps `sh`. (Options before `-S` only change the environment.)
        split_words = [t for t in split_tokens if isinstance(t, _Word)]
        if not split_words and not trailing_words:
            return None
        stage_tokens: list[_Word | _Op | _Body] = [env_word, *split_words, *trailing_words]

        saved = dict(self.tainted_vars)
        self.tainted_vars.update(transient_vars)
        self.tainted_vars.update(synth_vars)
        try:
            return self._analyze_stage(
                stage_tokens,
                pipe_in=stdin_taint,
                writes_to_pipe=writes_to_pipe,
                in_subst=in_subst,
                in_secret_run=in_secret_run,
                in_container_exec=in_container_exec,
                depth=depth + 1,
                xargs_arg_taint=xargs_arg_taint,
                xargs_replace_str=xargs_replace_str,
                from_xargs=from_xargs,
                outer_stdout_override=(stdout_discarded, stdout_file, to_stderr),
            )
        finally:
            self.tainted_vars = saved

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
        transient_vars: dict[str, _Taint] | None = None,
        from_xargs: bool = False,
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
            from_xargs=from_xargs,
        )
        if lop_taint is not None or self.hit is not None:
            return lop_taint

        # 7. Env dumpers (`printenv`, bare `env`, bare `set`)
        if command == "printenv":
            vars_requested = [a for a in arg_texts if not a.startswith("-")]
            if vars_requested:
                # Taint whenever VAR holds a tracked secret variable (even under a
                # generic name like `raw`), OR when VAR is credential-named.
                tainted_hit: _Taint | None = None
                for v in vars_requested:
                    vt = (transient_vars or {}).get(v) or self.tainted_vars.get(v)
                    if vt is not None and vt.kind != "bare-env":
                        tainted_hit = _merge_taint(tainted_hit, vt)
                if tainted_hit is not None:
                    return replace(
                        tainted_hit,
                        is_single_decoder=(
                            tainted_hit.kind != "lop-value" or bool(tainted_hit.transformed_by)
                        ),
                    )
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
            has_tainted_var = any(
                vt.kind != "bare-env"
                for vt in (*(transient_vars or {}).values(), *self.tainted_vars.values())
            )
            if in_secret_run or in_container_exec or has_tainted_var:
                return _Taint(kind="env-dump", source_label="printenv")
            return _Taint(kind="bare-env", source_label="printenv")

        if command == "env":
            # Bare `env` (strip_wrappers already kept it only when no child command follows).
            if in_secret_run or in_container_exec:
                return _Taint(kind="env-dump", source_label="env")
            # Its own tainted `NAME=value` operands (bound by `_analyze_stage`) are
            # printed verbatim as `NAME=<value>` (round 3, PR #5386, W3-2). That is
            # the operand's own secret, not an ordinary environment dump, so it
            # keeps its taint and the `printenv NAME` decoder flag (round 4, PR
            # #5394, W4-2): `... | base64 -d | xargs -I{} env -i VAR={}` prints
            # the decoded value exactly like `printenv VAR` would.
            operand_taint: _Taint | None = None
            for vt in (transient_vars or {}).values():
                if vt.kind != "bare-env":
                    operand_taint = _merge_taint(operand_taint, vt)
            if operand_taint is not None:
                return replace(
                    operand_taint,
                    is_single_decoder=(
                        operand_taint.kind != "lop-value" or bool(operand_taint.transformed_by)
                    ),
                )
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

        # Exclude strictly metadata/type-only jsonpath / go-template / custom-columns
        # expressions via a positive allowlist. File-backed formats, root dumps
        # (`.`, `@`, `$`), variable bindings, pipes, and any unknown syntax fail closed.
        if _kubectl_output_is_metadata_only(fmt_kind, expr):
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
        child_cmd = hostpath.program_name(child[0]).lower()
        child_args = list(child[1:])
        if child_cmd in _SHELL_INTERPRETERS:
            script = _extract_shell_c_script(child_args)
            if script is not None:
                return self.analyze(
                    script,
                    in_subst=(
                        in_subst or writes_to_pipe or stdout_file is not None or stdout_discarded
                    )
                    and not to_stderr,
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
            if (
                arg
                in (
                    "-namespace",
                    "-address",
                    "-format",
                    "-mount",
                    "-version",
                    "-ca-cert",
                    "-ca-path",
                    "-client-cert",
                    "-client-key",
                    "-tls-server-name",
                    "-wrap-ttl",
                )
                and idx + 1 < n
            ):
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
                arg
                in (
                    "--account",
                    "--vault",
                    "--fields",
                    "--format",
                    "--session",
                    "--config",
                    "--out-file",
                    "-o",
                )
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
        # Skip global `security` flags before the subcommand (e.g. `security -v find-*`).
        idx = 0
        n = len(args)
        while idx < n and args[idx].startswith("-"):
            if args[idx] == "-p" and idx + 1 < n:
                idx += 2
            else:
                idx += 1
        if idx >= n:
            return None
        sub = args[idx].lower()
        if sub not in ("find-generic-password", "find-internet-password"):
            return None
        sub_arg_flags = frozenset(
            {"-a", "-c", "-C", "-D", "-G", "-j", "-l", "-s", "-r", "-t", "-p", "-P"}
        )
        has_w = False
        j = idx + 1
        while j < n:
            arg = args[j]
            if arg in sub_arg_flags and j + 1 < n:
                j += 2
                continue
            if arg == "-w" or (arg.startswith("-") and not arg.startswith("--") and "w" in arg[1:]):
                has_w = True
                break
            j += 1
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
        from_xargs: bool = False,
    ) -> _Taint | None:
        secret_args: list[str] | None = None
        if command in _LOP_PROGRAMS:
            if args and args[0] == "secret":
                secret_args = list(args[1:])
        elif command in ("python", "python3") or _VERSIONED_PYTHON_RE.fullmatch(command):
            inv = python_module_invocation(args)
            if inv is not None:
                module_name, mod_args = inv
                if (
                    module_name in ("local_operator", "local_operator.cli")
                    and mod_args
                    and mod_args[0] == "secret"
                ):
                    secret_args = mod_args[1:]

        if not secret_args:
            return None
        verb = secret_args[0]
        rest = secret_args[1:]
        if verb == "get":
            name = next((a for a in rest if not a.startswith("-")), "")
            if name or from_xargs:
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
            child_cmd = hostpath.program_name(child[0]).lower()
            child_args = child[1:]
            if child_cmd in _SHELL_INTERPRETERS:
                script = _extract_shell_c_script(child_args)
                if script is not None:
                    return self.analyze(
                        script,
                        in_subst=(
                            in_subst
                            or writes_to_pipe
                            or stdout_file is not None
                            or stdout_discarded
                        )
                        and not to_stderr,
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
