"""Irreversible-verb mismatch guardrail for destructive cloud/DB/infra commands.

WHY THIS EXISTS
---------------
Existing filesystem guardrails (``guardrails/classify.py``) protect local
paths against ``rm``/``mv``/``git clean``, but cannot catch an agent running
an irreversible cloud, infrastructure, or database lifecycle command (such as
``aws ec2 terminate-instances``) when the user explicitly asked for a
reversible operation (such as "stop the EC2 instance"). Once executed,
terminating an instance or dropping a database cannot be undone.

DESIGN & CONSTRAINTS
--------------------
- **0 ms on ordinary commands:** fast case-insensitive keyword prefilter
  before shell parsing (``guardrails/resolve.py`` -> ``tools/search_guard.py``).
- **Tight allowlist of irreversible cloud/DB/infra lifecycle verbs:**
  ``aws ec2 terminate-instances``, ``aws rds delete-db-instance``,
  ``aws rds delete-db-cluster``, ``aws eks delete-cluster``,
  ``aws cloudformation delete-stack``, ``aws s3 rb``,
  ``aws s3api delete-bucket``, ``terraform destroy`` / ``terraform apply
  -destroy``, ``kubectl delete namespace``, ``DROP DATABASE``, and
  ``DROP TABLE``.
- **Zero false positives:** refuses ONLY when (1) active user prompt context is
  present, (2) the prompt explicitly contains a paired reversible verb for that
  command (e.g. ``stop``, ``pause``, ``disable``, ``archive``, ``scale down``),
  AND (3) the prompt does NOT contain an unnegated irreversible verb scoped to
  that resource family (e.g. ``drop`` authorizes SQL ``DROP TABLE`` / ``DROP
  DATABASE``, never ``aws ec2 terminate-instances`` on "drop in traffic").
  Coordinated negations (``"do not terminate or delete"``), intervening adverbs
  (``"do not accidentally terminate"``), and noun negations (``"no
  termination"``, ``"without terminating"``) never count as authorization.
- **Always enforced:** wired as a built-in pre-execution check in
  :mod:`local_operator.guardrails.check` across all approval modes.
"""

from __future__ import annotations

import ast
import re
import shlex
from collections.abc import Sequence
from dataclasses import dataclass

from local_operator.guardrails import hostpath
from local_operator.guardrails.resolve import _MAX_PEEL_DEPTH, _unquote, lex
from local_operator.tools.search_guard import _peel, _shell_c_inner, _words

#: Built-in guardrail rule identifier surfaced in refusal messages and logs.
IRREVERSIBLE_VERB_MISMATCH_RULE = "irreversible-verb-mismatch"

#: Fast case-insensitive prefilter so unrelated commands pay ~0 ms.
_PREFILTER_RE = re.compile(
    r"terminate-instances|delete-db-instance|delete-db-cluster|delete-cluster|"
    r"delete-stack|delete-bucket|\bs3\b[^\n;&|]*\brb\b|\bterraform\b[^\n;&|]*\bdestroy\b|"
    r"\btofu\b[^\n;&|]*\bdestroy\b|\bkubectl\b[^\n;&|]*\bdelete\b|"
    r"\bdrop\s+(?:database|table)\b|"
    r"\b(?:terminate_instances|delete_db_instance|delete_db_cluster|"
    r"delete_cluster|delete_stack|delete_bucket)\s*\(",
    re.IGNORECASE,
)

#: Fast case-insensitive prefilter for Python ``eval`` code.
_PYTHON_PREFILTER_RE = re.compile(
    r"\b(?:terminate_instances|delete_db_instance|delete_db_cluster|"
    r"delete_cluster|delete_stack|delete_bucket)\s*\(|\bdrop\s+(?:database|table)\b",
    re.IGNORECASE,
)

#: Fallback regex when inline Python snippet fails ``ast.parse``.
_PYTHON_SDK_CALL_RE = re.compile(
    r"(?<!\bdef\s)\b(terminate_instances|delete_db_instance|delete_db_cluster|"
    r"delete_cluster|delete_stack|delete_bucket)\s*\(",
    re.IGNORECASE,
)

#: Destructive cloud/DB/infra UI button or menu-item action labels.
_UI_IRREVERSIBLE_LABEL_RE = re.compile(
    r"\b("
    r"terminate(?:\s+instances?)?"
    r"|permanently\s+delete"
    r"|delete\s+(?:instance|instances|cluster|database|db|stack|bucket|account)"
    r"|destroy"
    r")\b",
    re.IGNORECASE,
)

#: Shell prefix keywords / grouping tokens stripped before peeling a segment.
_PREFIX_TOKENS = frozenset({"then", "do", "else", "elif", "if", "while", "until", "!", "{", "("})

#: Global ``aws`` CLI flags that consume the next token as their value.
_AWS_GLOBAL_VALUE_FLAGS = frozenset(
    {
        "--region",
        "--profile",
        "--output",
        "--endpoint-url",
        "--ca-bundle",
        "--color",
        "--cli-read-timeout",
        "--cli-connect-timeout",
        "--cli-input-json",
        "--cli-input-yaml",
    }
)

#: Global / delete ``kubectl`` flags that consume the next token as their value.
_KUBECTL_VALUE_FLAGS = frozenset(
    {
        "-n",
        "--namespace",
        "--context",
        "--cluster",
        "--user",
        "--kubeconfig",
        "--server",
        "-s",
        "--token",
        "--as",
        "--as-group",
        "--request-timeout",
        "--grace-period",
        "-l",
        "--selector",
        "-f",
        "--filename",
        "-o",
        "--output",
    }
)

#: Programs that execute SQL directly from stdin pipelines (e.g. ``echo ... | psql``).
_SQL_PIPELINE_CLIENTS = frozenset(
    {
        "psql",
        "mysql",
        "mariadb",
        "sqlite3",
        "duckdb",
        "clickhouse-client",
        "sqlcmd",
        "snowsql",
        "cockroach",
        "cqlsh",
    }
)

#: Programs that can execute inline SQL arguments or heredocs inside ONE segment.
_SQL_INLINE_EXECUTORS = _SQL_PIPELINE_CLIENTS | frozenset({"python", "python3"})

#: SQL ``DROP DATABASE`` / ``DROP TABLE`` detector.
_SQL_DROP_RE = re.compile(r"\bDROP\s+(DATABASE|TABLE)\b", re.IGNORECASE)

#: Irreversible prompt verbs for cloud / infrastructure resources (EC2, RDS,
#: EKS, CloudFormation, S3, Terraform, Kubernetes). Deliberately omits ``drop``
#: so prose like "Stop the EC2 instance due to a drop in traffic" stays guarded.
_CLOUD_IRREVERSIBLE_VERBS_RE = re.compile(
    r"\b("
    r"terminate|terminated|terminating|termination|"
    r"delete|deleted|deleting|deletion|"
    r"destroy|destroyed|destroying|destruction|"
    r"remove|removed|removing|removal|"
    r"purge|purged|purging|"
    r"nuke|nuked|nuking|"
    r"wipe|wiped|wiping|"
    r"teardown|tear\s+down|decommission|decommissioned"
    r")\b",
    re.IGNORECASE,
)

#: Irreversible prompt verbs for SQL ``DROP TABLE`` / ``DROP DATABASE`` actions
#: (adds ``drop`` / ``dropped`` / ``dropping``).
_SQL_IRREVERSIBLE_VERBS_RE = re.compile(
    r"\b("
    r"drop|dropped|dropping|"
    r"delete|deleted|deleting|deletion|"
    r"destroy|destroyed|destroying|destruction|"
    r"remove|removed|removing|removal|"
    r"purge|purged|purging|"
    r"nuke|nuked|nuking|"
    r"wipe|wiped|wiping"
    r")\b",
    re.IGNORECASE,
)

#: Negation cues plus optional intervening adverbs, noun determiners, or
#: coordinated irreversible verbs in the SAME clause (handles "do not terminate
#: or delete", "do not accidentally terminate", "no termination", "without
#: deleting or dropping", etc.).
_CLAUSE_BREAK_RE = re.compile(r"[.!?;:\n]")
_NEGATION_IN_CLAUSE_RE = re.compile(
    r"(?:^|[\s,(\-—])"
    r"(?:do\s+not|don't|dont|does\s+not|doesn't|must\s+not|mustn't|"
    r"should\s+not|shouldn't|cannot|can't|cant|never|not|no|without|"
    r"instead\s+of|rather\s+than|avoid|avoiding|refrain\s+from)"
    r"(?:"
    r"[\s,/]+"
    r"(?:accidentally|permanently|actually|really|ever|also|just|even|still|"
    r"any|the|a|an|to|be|or|nor|and|"
    r"terminate|terminated|terminating|termination|"
    r"delete|deleted|deleting|deletion|"
    r"destroy|destroyed|destroying|destruction|"
    r"drop|dropped|dropping|"
    r"remove|removed|removing|removal|"
    r"purge|purged|purging|"
    r"nuke|nuked|nuking|"
    r"wipe|wiped|wiping|"
    r"teardown|tear\s+down|decommission|decommissioned)"
    r")*"
    r"[\s,/]+$",
    re.IGNORECASE,
)

#: Paired reversible verb patterns by command family.
_EC2_REVERSIBLE_RE = re.compile(
    r"\b(stop|stopped|stopping|halt|halted|halting|pause|paused|pausing|"
    r"shut\s+down|shutdown|power\s+off)\b",
    re.IGNORECASE,
)
_RDS_REVERSIBLE_RE = re.compile(
    r"\b(stop|stopped|stopping|pause|paused|pausing)\b",
    re.IGNORECASE,
)
_INFRA_REVERSIBLE_RE = re.compile(
    r"\b(stop|stopped|stopping|pause|paused|pausing|disable|disabled|disabling|"
    r"archive|archived|archiving|scale\s+down|scaled\s+down|scaling\s+down|"
    r"suspend|suspended|deactivate|deactivated|turn\s+off)\b",
    re.IGNORECASE,
)
_UI_REVERSIBLE_RE = re.compile(
    r"\b(stop|stopped|stopping|halt|halted|halting|pause|paused|pausing|"
    r"shut\s+down|shutdown|power\s+off|disable|disabled|disabling|"
    r"archive|archived|archiving|scale\s+down|scaled\s+down|scaling\s+down|"
    r"suspend|suspended|deactivate|deactivated|turn\s+off)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class IrreversibleCommandMatch:
    """One allowlisted irreversible cloud/DB/infra action detected in a command."""

    action_label: str
    reversible_pattern: re.Pattern[str]
    irreversible_pattern: re.Pattern[str]
    suggested_alternative: str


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


def _aws_service_and_op(tokens: Sequence[str]) -> tuple[str, str] | None:
    """Return ``(service, operation)`` from tokens following ``aws``."""
    positionals: list[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if tok in _AWS_GLOBAL_VALUE_FLAGS:
            i += 2
            continue
        if tok.startswith("-"):
            i += 1
            continue
        positionals.append(tok.lower())
        if len(positionals) == 2:
            return positionals[0], positionals[1]
        i += 1
    return None


def _match_aws(tokens: Sequence[str]) -> IrreversibleCommandMatch | None:
    pair = _aws_service_and_op(tokens)
    if pair is None:
        return None
    service, op = pair
    if service == "ec2" and op == "terminate-instances":
        return IrreversibleCommandMatch(
            action_label="aws ec2 terminate-instances",
            reversible_pattern=_EC2_REVERSIBLE_RE,
            irreversible_pattern=_CLOUD_IRREVERSIBLE_VERBS_RE,
            suggested_alternative="aws ec2 stop-instances",
        )
    if service == "rds" and op == "delete-db-instance":
        return IrreversibleCommandMatch(
            action_label="aws rds delete-db-instance",
            reversible_pattern=_RDS_REVERSIBLE_RE,
            irreversible_pattern=_CLOUD_IRREVERSIBLE_VERBS_RE,
            suggested_alternative="aws rds stop-db-instance",
        )
    if service == "rds" and op == "delete-db-cluster":
        return IrreversibleCommandMatch(
            action_label="aws rds delete-db-cluster",
            reversible_pattern=_RDS_REVERSIBLE_RE,
            irreversible_pattern=_CLOUD_IRREVERSIBLE_VERBS_RE,
            suggested_alternative="aws rds stop-db-cluster",
        )
    if service == "eks" and op == "delete-cluster":
        return IrreversibleCommandMatch(
            action_label="aws eks delete-cluster",
            reversible_pattern=_INFRA_REVERSIBLE_RE,
            irreversible_pattern=_CLOUD_IRREVERSIBLE_VERBS_RE,
            suggested_alternative="scaling nodegroups down or pausing workloads",
        )
    if service == "cloudformation" and op == "delete-stack":
        return IrreversibleCommandMatch(
            action_label="aws cloudformation delete-stack",
            reversible_pattern=_INFRA_REVERSIBLE_RE,
            irreversible_pattern=_CLOUD_IRREVERSIBLE_VERBS_RE,
            suggested_alternative="updating or disabling stack resources instead of deleting",
        )
    if service == "s3" and op == "rb":
        return IrreversibleCommandMatch(
            action_label="aws s3 rb",
            reversible_pattern=_INFRA_REVERSIBLE_RE,
            irreversible_pattern=_CLOUD_IRREVERSIBLE_VERBS_RE,
            suggested_alternative="archiving or disabling bucket access instead of removing",
        )
    if service == "s3api" and op == "delete-bucket":
        return IrreversibleCommandMatch(
            action_label="aws s3api delete-bucket",
            reversible_pattern=_INFRA_REVERSIBLE_RE,
            irreversible_pattern=_CLOUD_IRREVERSIBLE_VERBS_RE,
            suggested_alternative="archiving or disabling bucket access instead of deleting",
        )
    return None


def _match_terraform(tokens: Sequence[str]) -> IrreversibleCommandMatch | None:
    subcmd: str | None = None
    subcmd_idx = -1
    for i, tok in enumerate(tokens):
        if tok.startswith("-"):
            continue
        subcmd = tok.lower()
        subcmd_idx = i
        break
    if subcmd == "destroy":
        return IrreversibleCommandMatch(
            action_label="terraform destroy",
            reversible_pattern=_INFRA_REVERSIBLE_RE,
            irreversible_pattern=_CLOUD_IRREVERSIBLE_VERBS_RE,
            suggested_alternative="scaling down or disabling resources via `terraform apply`",
        )
    if subcmd == "apply":
        rest_tokens = tokens[subcmd_idx + 1 :]
        if any(t.lower() in ("-destroy", "--destroy") for t in rest_tokens):
            return IrreversibleCommandMatch(
                action_label="terraform apply -destroy",
                reversible_pattern=_INFRA_REVERSIBLE_RE,
                irreversible_pattern=_CLOUD_IRREVERSIBLE_VERBS_RE,
                suggested_alternative="scaling down or disabling resources via `terraform apply`",
            )
    return None


def _match_kubectl(tokens: Sequence[str]) -> IrreversibleCommandMatch | None:
    positionals: list[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if tok in _KUBECTL_VALUE_FLAGS:
            i += 2
            continue
        if tok.startswith("-"):
            i += 1
            continue
        positionals.append(tok.lower())
        if len(positionals) >= 2:
            break
        i += 1
    if len(positionals) >= 2 and positionals[0] == "delete":
        resource = positionals[1].split("/", 1)[0]
        if resource in ("namespace", "namespaces", "ns"):
            return IrreversibleCommandMatch(
                action_label="kubectl delete namespace",
                reversible_pattern=_INFRA_REVERSIBLE_RE,
                irreversible_pattern=_CLOUD_IRREVERSIBLE_VERBS_RE,
                suggested_alternative="scaling deployments down (`kubectl scale --replicas=0`)",
            )
    return None


def _sql_drop_match(kind: str) -> IrreversibleCommandMatch:
    upper = kind.upper()
    return IrreversibleCommandMatch(
        action_label=f"DROP {upper}",
        reversible_pattern=_INFRA_REVERSIBLE_RE,
        irreversible_pattern=_SQL_IRREVERSIBLE_VERBS_RE,
        suggested_alternative=(
            f"archiving, renaming, or disabling the {upper.lower()} instead of DROP"
        ),
    )


def _match_python_sdk_method(method_name: str) -> IrreversibleCommandMatch | None:
    lowered = method_name.strip().lower()
    if lowered == "terminate_instances":
        return IrreversibleCommandMatch(
            action_label="python SDK terminate_instances()",
            reversible_pattern=_EC2_REVERSIBLE_RE,
            irreversible_pattern=_CLOUD_IRREVERSIBLE_VERBS_RE,
            suggested_alternative="stop_instances(...)",
        )
    if lowered == "delete_db_instance":
        return IrreversibleCommandMatch(
            action_label="python SDK delete_db_instance()",
            reversible_pattern=_RDS_REVERSIBLE_RE,
            irreversible_pattern=_CLOUD_IRREVERSIBLE_VERBS_RE,
            suggested_alternative="stop_db_instance(...)",
        )
    if lowered == "delete_db_cluster":
        return IrreversibleCommandMatch(
            action_label="python SDK delete_db_cluster()",
            reversible_pattern=_RDS_REVERSIBLE_RE,
            irreversible_pattern=_CLOUD_IRREVERSIBLE_VERBS_RE,
            suggested_alternative="stop_db_cluster(...)",
        )
    if lowered == "delete_cluster":
        return IrreversibleCommandMatch(
            action_label="python SDK delete_cluster()",
            reversible_pattern=_INFRA_REVERSIBLE_RE,
            irreversible_pattern=_CLOUD_IRREVERSIBLE_VERBS_RE,
            suggested_alternative="scaling nodegroups down or pausing workloads",
        )
    if lowered == "delete_stack":
        return IrreversibleCommandMatch(
            action_label="python SDK delete_stack()",
            reversible_pattern=_INFRA_REVERSIBLE_RE,
            irreversible_pattern=_CLOUD_IRREVERSIBLE_VERBS_RE,
            suggested_alternative="updating or disabling stack resources instead of deleting",
        )
    if lowered == "delete_bucket":
        return IrreversibleCommandMatch(
            action_label="python SDK delete_bucket()",
            reversible_pattern=_INFRA_REVERSIBLE_RE,
            irreversible_pattern=_CLOUD_IRREVERSIBLE_VERBS_RE,
            suggested_alternative="archiving or disabling bucket access instead of deleting",
        )
    return None


def _extract_python_code_matches(code: str) -> list[IrreversibleCommandMatch]:
    """Detect destructive cloud/DB SDK calls or SQL DROP execution in Python source."""
    if not code or _PYTHON_PREFILTER_RE.search(code) is None:
        return []
    matches: list[IrreversibleCommandMatch] = []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        # Strip full-line comments before falling back to regex on partial snippets.
        non_comment = "\n".join(
            line for line in code.splitlines() if not line.lstrip().startswith("#")
        )
        for m in _PYTHON_SDK_CALL_RE.finditer(non_comment):
            hit = _match_python_sdk_method(m.group(1))
            if hit is not None:
                matches.append(hit)
        if re.search(r"\b(?:execute|executemany|executescript)\b", non_comment, re.IGNORECASE):
            sql_hit = _SQL_DROP_RE.search(non_comment)
            if sql_hit is not None:
                matches.append(_sql_drop_match(sql_hit.group(1)))
        return matches

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        call_name = ""
        if isinstance(func, ast.Attribute):
            call_name = func.attr
        elif isinstance(func, ast.Name):
            call_name = func.id
        if not call_name:
            continue
        sdk_hit = _match_python_sdk_method(call_name)
        if sdk_hit is not None:
            matches.append(sdk_hit)
            continue
        if call_name.lower() in {"execute", "executemany", "executescript"}:
            for arg in (*node.args, *(kw.value for kw in node.keywords)):
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    sql_hit = _SQL_DROP_RE.search(arg.value)
                    if sql_hit is not None:
                        matches.append(_sql_drop_match(sql_hit.group(1)))
    return matches


def _unquote_shell_token(token: str) -> str:
    """Unquote one shell token, unescaping POSIX double-quote escapes (``\\"``, ``\\\\``, etc.)."""
    if len(token) >= 2 and token[0] == "'" and token[-1] == "'":
        return token[1:-1]
    if len(token) >= 2 and token[0] == '"' and token[-1] == '"':
        inner = token[1:-1]
        out: list[str] = []
        idx = 0
        length = len(inner)
        while idx < length:
            ch = inner[idx]
            if ch == "\\" and idx + 1 < length and inner[idx + 1] in ('"', "\\", "$", "`", "\n"):
                nxt = inner[idx + 1]
                if nxt != "\n":
                    out.append(nxt)
                idx += 2
                continue
            out.append(ch)
            idx += 1
        return "".join(out)
    return _unquote(token)


def _split_shell_tokens(rest: str) -> list[str]:
    """Parse shell argument words with POSIX quote/escape semantics (falling back safely)."""
    try:
        return shlex.split(rest, posix=True)
    except ValueError:
        return [_unquote_shell_token(t) for t in _words(rest)]


#: Explicit SQL DDL override phrase for multi-turn carry-over (avoids treating
#: bare prose nouns like ``"before the traffic drop"`` as lifecycle directives
#: while still recognizing ``"Actually drop the table"`` / ``"drop table"`` /
#: ``"truncate the table"``).
_SQL_DDL_OVERRIDE_RE = re.compile(
    r"\b(?:"
    r"drop\s+(?:[a-z0-9_]+\s+){0,3}(?:table|database|schema|index|view)"
    r"|truncate(?:\s+(?:[a-z0-9_]+\s+){0,2}table)?"
    r")\b",
    re.IGNORECASE,
)


def prompt_specifies_lifecycle_verb(prompt: str) -> bool:
    """Return True when ``prompt`` specifies a reversible or UNNEGATED irreversible verb.

    Used by multi-turn carry-over so a self-contained Turn 2 (e.g.
    ``"Now stop the EC2 instance, do not terminate it."`` or ``"Actually
    terminate it"`` or ``"Actually drop the table"``) is evaluated on its own
    words rather than inheriting an unrelated verb like ``"Remove"`` from an
    earlier turn — while negated confirmations (``"Do not terminate it,
    proceed."``, ``"Yes, go ahead, just don't delete it."``) and bare nouns
    (``"Yes, do it before the traffic drop."``) still return ``False`` so
    Turn-1 reversible constraints carry over cleanly.
    """
    if not prompt or not prompt.strip():
        return False
    return bool(
        _UI_REVERSIBLE_RE.search(prompt)
        or _has_unnegated_irreversible_verb(prompt, _CLOUD_IRREVERSIBLE_VERBS_RE)
        or _has_unnegated_irreversible_verb(prompt, _SQL_DDL_OVERRIDE_RE)
    )


def _python_dash_c_snippets(tokens: Sequence[str]) -> list[str]:
    """Extract inline code arguments passed to ``python -c <code>``."""
    snippets: list[str] = []
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok == "-c":
            if idx + 1 < len(tokens):
                snippets.append(tokens[idx + 1])
                idx += 2
                continue
        elif tok.startswith("-c") and len(tok) > 2:
            snippets.append(tok[2:])
        elif tok.startswith("-") and not tok.startswith("--") and "c" in tok[1:]:
            if idx + 1 < len(tokens):
                snippets.append(tokens[idx + 1])
                idx += 2
                continue
        idx += 1
    return snippets


def _extract_irreversible_matches(
    command: str, *, depth: int = 0
) -> list[IrreversibleCommandMatch]:
    if depth > _MAX_PEEL_DEPTH:
        return []
    matches: list[IrreversibleCommandMatch] = []
    lexed = lex(command)
    # Track segments belonging to the CURRENT pipe chain only (reset on ``&&``,
    # ``||``, ``;``, ``\n``) so a SQL executor in one command never causes a
    # later ``grep "DROP TABLE"`` segment to false-positive.
    pipeline_texts: list[str] = []

    for seg_idx, (raw_seg, piped, _sep) in enumerate(lexed.segments):
        if not piped:
            pipeline_texts = []
        seg_bodies = lexed.bodies[seg_idx] if seg_idx < len(lexed.bodies) else []
        seg_full_text = "\n".join((raw_seg, *seg_bodies))
        pipeline_texts.append(seg_full_text)

        seg = _strip_leading_prefixes(raw_seg)
        if not seg:
            continue

        inner = _shell_c_inner(seg, depth=depth)
        if inner is not None:
            matches.extend(
                _extract_irreversible_matches(_unquote_shell_token(inner), depth=depth + 1)
            )
            continue

        program, rest = _peel(seg)
        if not program:
            continue
        base_prog = hostpath.program_name(program).lower()
        tokens = [_unquote_shell_token(t) for t in _words(rest)]

        if base_prog == "aws":
            hit = _match_aws(tokens)
            if hit is not None:
                matches.append(hit)
        elif base_prog in ("terraform", "tofu"):
            hit = _match_terraform(tokens)
            if hit is not None:
                matches.append(hit)
        elif base_prog == "kubectl":
            hit = _match_kubectl(tokens)
            if hit is not None:
                matches.append(hit)
        elif base_prog in _SQL_INLINE_EXECUTORS or base_prog.startswith("python3."):
            is_python = base_prog in ("python", "python3") or base_prog.startswith("python3.")
            if is_python:
                py_tokens = _split_shell_tokens(rest)
                py_snippets = [*_python_dash_c_snippets(py_tokens), *seg_bodies]
                if py_snippets:
                    for snippet in py_snippets:
                        matches.extend(_extract_python_code_matches(snippet))
                elif _PYTHON_PREFILTER_RE.search(rest) is not None:
                    matches.extend(_extract_python_code_matches(rest))
            # Check SQL inside THIS exact segment (its args + its own heredocs).
            own_text = "\n".join((rest, *seg_bodies))
            sql_match = _SQL_DROP_RE.search(own_text)
            if sql_match is not None:
                matches.append(_sql_drop_match(sql_match.group(1)))
            elif piped and base_prog in _SQL_PIPELINE_CLIENTS:
                # Directly piped into a SQL client (e.g. ``echo "DROP TABLE x;" | psql``):
                # check only upstream stages of THIS same pipeline.
                pipe_sql = _SQL_DROP_RE.search("\n".join(pipeline_texts[:-1]))
                if pipe_sql is not None:
                    matches.append(_sql_drop_match(pipe_sql.group(1)))

    return matches


def _has_unnegated_irreversible_verb(prompt: str, pattern: re.Pattern[str]) -> bool:
    """True when ``prompt`` contains an irreversible verb NOT negated in its clause."""
    for match in pattern.finditer(prompt):
        window_start = max(0, match.start() - 80)
        prefix = prompt[window_start : match.start()]
        # Truncate to the current clause so a prior sentence's negation
        # ("Do not pause it; terminate it now") never bleeds across clauses.
        breaks = list(_CLAUSE_BREAK_RE.finditer(prefix))
        if breaks:
            prefix = prefix[breaks[-1].end() :]
        if _NEGATION_IN_CLAUSE_RE.search(prefix):
            continue
        return True
    return False


def format_verb_mismatch_refusal(match: IrreversibleCommandMatch, matched_reversible: str) -> str:
    """Format an actionable refusal explaining the prompt-vs-command verb mismatch."""
    return (
        f"BLOCKED by guardrail [{IRREVERSIBLE_VERB_MISMATCH_RULE}]: refused "
        f"`{match.action_label}` (irreversible) because the active user request asked to "
        f"`{matched_reversible}` and did not request an irreversible delete, terminate, "
        "destroy, or drop operation. "
        "Nothing was run. Verify the exact verb in the user's request and use the reversible "
        f"operation instead (for example: `{match.suggested_alternative}`). "
        "If the user explicitly instructs you to terminate, delete, destroy, or drop in a "
        "prompt, this check will allow it."
    )


def _evaluate_matches(
    matches: Sequence[IrreversibleCommandMatch], user_prompt: str
) -> tuple[str, str] | None:
    for match in matches:
        if _has_unnegated_irreversible_verb(user_prompt, match.irreversible_pattern):
            continue
        rev = match.reversible_pattern.search(user_prompt)
        if rev is not None:
            matched_verb = rev.group(0).strip()
            return (
                format_verb_mismatch_refusal(match, matched_verb),
                f"{match.action_label} vs prompt verb '{matched_verb}'",
            )
    return None


def check_irreversible_verb_mismatch(
    command: str,
    *,
    user_prompt: str | None = None,
) -> tuple[str, str] | None:
    """Check whether ``command`` uses an irreversible verb against a reversible prompt.

    Returns ``(refusal_text, target_summary)`` when blocked, or ``None`` when
    allowed. Pays ~0 ms on ordinary commands via :data:`_PREFILTER_RE` and
    returns ``None`` whenever ``user_prompt`` is absent or explicitly includes
    an unnegated irreversible verb scoped to the matched resource family.
    """
    if not command or not user_prompt or not user_prompt.strip():
        return None
    if _PREFILTER_RE.search(command) is None:
        return None

    matches = _extract_irreversible_matches(command)
    if not matches:
        return None
    return _evaluate_matches(matches, user_prompt)


def check_irreversible_python_verb_mismatch(
    code: str,
    *,
    user_prompt: str | None = None,
) -> tuple[str, str] | None:
    """Check whether Python ``eval`` code invokes an irreversible cloud/DB SDK call.

    Returns ``(refusal_text, target_summary)`` when blocked, or ``None`` when
    allowed. Pays ~0 ms when :data:`_PYTHON_PREFILTER_RE` misses.
    """
    if not code or not user_prompt or not user_prompt.strip():
        return None
    if _PYTHON_PREFILTER_RE.search(code) is None:
        return None

    matches = _extract_python_code_matches(code)
    if not matches:
        return None
    return _evaluate_matches(matches, user_prompt)


def check_irreversible_ui_verb_mismatch(
    label: str,
    *,
    user_prompt: str | None = None,
) -> tuple[str, str] | None:
    """Check whether a UI button/menuitem/selector label is an irreversible action.

    Detects destructive cloud/DB/infra UI labels (``terminate``, ``permanently
    delete``, ``delete instance/cluster/database/stack/bucket/account``,
    ``destroy``) when ``user_prompt`` requests a paired reversible verb
    (``stop``/``pause``/``shut down``/``disable``/``archive``) without an
    unnegated irreversible verb. Returns ``(refusal_text, target_summary)`` or
    ``None``.
    """
    if not label or not label.strip() or not user_prompt or not user_prompt.strip():
        return None
    clean_label = " ".join(label.split())
    normalized = re.sub(r"[_-]+", " ", clean_label)
    if _UI_IRREVERSIBLE_LABEL_RE.search(normalized) is None:
        return None
    if _has_unnegated_irreversible_verb(user_prompt, _CLOUD_IRREVERSIBLE_VERBS_RE):
        return None
    rev = _UI_REVERSIBLE_RE.search(user_prompt)
    if rev is None:
        return None
    matched_verb = rev.group(0).strip()
    display_label = clean_label if len(clean_label) <= 100 else clean_label[:97].rstrip() + "..."
    match = IrreversibleCommandMatch(
        action_label=f"UI action '{display_label}'",
        reversible_pattern=_UI_REVERSIBLE_RE,
        irreversible_pattern=_CLOUD_IRREVERSIBLE_VERBS_RE,
        suggested_alternative=(
            f"the reversible UI control matching '{matched_verb}' "
            "(e.g. Stop / Pause / Disable / Archive)"
        ),
    )
    return (
        format_verb_mismatch_refusal(match, matched_verb),
        f"UI action '{display_label}' vs prompt verb '{matched_verb}'",
    )
