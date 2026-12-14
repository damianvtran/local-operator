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
  ``aws s3api delete-bucket``, ``terraform destroy``,
  ``kubectl delete namespace``, ``DROP DATABASE``, and ``DROP TABLE``.
- **Zero false positives:** refuses ONLY when (1) active user prompt context is
  present, (2) the prompt explicitly contains a paired reversible verb for that
  command (e.g. ``stop``, ``pause``, ``disable``, ``archive``, ``scale down``),
  AND (3) the prompt does NOT contain an unnegated irreversible verb
  (``terminate``, ``delete``, ``destroy``, ``drop``, ``remove``, ``purge``,
  ``nuke``, ``wipe``). Negated prohibitions such as ``"do not terminate"`` do
  not count as authorization to terminate.
- **Always enforced:** wired as a built-in pre-execution check in
  :mod:`local_operator.guardrails.check` across all approval modes.
"""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from dataclasses import dataclass

from local_operator.guardrails.resolve import _MAX_PEEL_DEPTH, _unquote, lex
from local_operator.tools.search_guard import _peel, _shell_c_inner, _words

#: Built-in guardrail rule identifier surfaced in refusal messages and logs.
IRREVERSIBLE_VERB_MISMATCH_RULE = "irreversible-verb-mismatch"

#: Fast case-insensitive prefilter so unrelated commands pay ~0 ms.
_PREFILTER_RE = re.compile(
    r"terminate-instances|delete-db-instance|delete-db-cluster|delete-cluster|"
    r"delete-stack|delete-bucket|\bs3\b[^\n;&|]*\brb\b|\bterraform\b[^\n;&|]*\bdestroy\b|"
    r"\btofu\b[^\n;&|]*\bdestroy\b|\bkubectl\b[^\n;&|]*\bdelete\b|"
    r"\bdrop\s+(?:database|table)\b",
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

#: Global ``kubectl`` flags that consume the next token as their value.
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
    }
)

#: Programs that execute SQL statements (avoids false positives on ``grep "DROP TABLE"``).
_SQL_EXECUTORS = frozenset(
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
        "python",
        "python3",
    }
)

#: SQL ``DROP DATABASE`` / ``DROP TABLE`` detector.
_SQL_DROP_RE = re.compile(r"\bDROP\s+(DATABASE|TABLE)\b", re.IGNORECASE)

#: Unnegated irreversible verbs in the active user request that authorize an
#: irreversible lifecycle command.
_IRREVERSIBLE_PROMPT_VERBS_RE = re.compile(
    r"\b("
    r"terminate|terminated|terminating|termination|"
    r"delete|deleted|deleting|deletion|"
    r"destroy|destroyed|destroying|destruction|"
    r"drop|dropped|dropping|"
    r"remove|removed|removing|removal|"
    r"purge|purged|purging|"
    r"nuke|nuked|nuking|"
    r"wipe|wiped|wiping|"
    r"teardown|tear\s+down|decommission|decommissioned"
    r")\b",
    re.IGNORECASE,
)

#: Negation phrases immediately preceding an irreversible verb (e.g.
#: "Stop the instance, do not terminate it" must NOT count as authorizing terminate).
_NEGATION_PREFIX_RE = re.compile(
    r"(?:^|[\s,;(\-—])(?:do\s+not|don't|dont|never|not|without|"
    r"instead\s+of|rather\s+than|avoid|refrain\s+from)\s+(?:to\s+)?$",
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


@dataclass(frozen=True)
class IrreversibleCommandMatch:
    """One allowlisted irreversible cloud/DB/infra action detected in a command."""

    action_label: str
    reversible_pattern: re.Pattern[str]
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
            suggested_alternative="aws ec2 stop-instances",
        )
    if service == "rds" and op == "delete-db-instance":
        return IrreversibleCommandMatch(
            action_label="aws rds delete-db-instance",
            reversible_pattern=_RDS_REVERSIBLE_RE,
            suggested_alternative="aws rds stop-db-instance",
        )
    if service == "rds" and op == "delete-db-cluster":
        return IrreversibleCommandMatch(
            action_label="aws rds delete-db-cluster",
            reversible_pattern=_RDS_REVERSIBLE_RE,
            suggested_alternative="aws rds stop-db-cluster",
        )
    if service == "eks" and op == "delete-cluster":
        return IrreversibleCommandMatch(
            action_label="aws eks delete-cluster",
            reversible_pattern=_INFRA_REVERSIBLE_RE,
            suggested_alternative="scaling nodegroups down or pausing workloads",
        )
    if service == "cloudformation" and op == "delete-stack":
        return IrreversibleCommandMatch(
            action_label="aws cloudformation delete-stack",
            reversible_pattern=_INFRA_REVERSIBLE_RE,
            suggested_alternative="updating or disabling stack resources instead of deleting",
        )
    if service == "s3" and op == "rb":
        return IrreversibleCommandMatch(
            action_label="aws s3 rb",
            reversible_pattern=_INFRA_REVERSIBLE_RE,
            suggested_alternative="archiving or disabling bucket access instead of removing",
        )
    if service == "s3api" and op == "delete-bucket":
        return IrreversibleCommandMatch(
            action_label="aws s3api delete-bucket",
            reversible_pattern=_INFRA_REVERSIBLE_RE,
            suggested_alternative="archiving or disabling bucket access instead of deleting",
        )
    return None


def _match_terraform(tokens: Sequence[str]) -> IrreversibleCommandMatch | None:
    for tok in tokens:
        if tok.startswith("-"):
            continue
        if tok.lower() == "destroy":
            return IrreversibleCommandMatch(
                action_label="terraform destroy",
                reversible_pattern=_INFRA_REVERSIBLE_RE,
                suggested_alternative="scaling down or disabling resources via `terraform apply`",
            )
        # First positional is the terraform subcommand (e.g. ``plan``, ``apply``).
        return None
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
                suggested_alternative="scaling deployments down (`kubectl scale --replicas=0`)",
            )
    return None


def _extract_irreversible_matches(
    command: str, *, depth: int = 0
) -> list[IrreversibleCommandMatch]:
    if depth > _MAX_PEEL_DEPTH:
        return []
    matches: list[IrreversibleCommandMatch] = []
    lexed = lex(command)
    has_sql_executor = False

    for raw_seg, _piped, _sep in lexed.segments:
        seg = _strip_leading_prefixes(raw_seg)
        if not seg:
            continue

        inner = _shell_c_inner(seg, depth=depth)
        if inner is not None:
            matches.extend(_extract_irreversible_matches(_unquote(inner), depth=depth + 1))
            continue

        program, rest = _peel(seg)
        if not program:
            continue
        base_prog = os.path.basename(program).lower()
        tokens = [_unquote(t) for t in _words(rest)]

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
        elif base_prog in _SQL_EXECUTORS or base_prog.startswith("python3."):
            has_sql_executor = True
            sql_match = _SQL_DROP_RE.search(rest)
            if sql_match is not None:
                kind = sql_match.group(1).upper()
                matches.append(
                    IrreversibleCommandMatch(
                        action_label=f"DROP {kind}",
                        reversible_pattern=_INFRA_REVERSIBLE_RE,
                        suggested_alternative=(
                            f"archiving, renaming, or disabling the {kind.lower()} instead of DROP"
                        ),
                    )
                )

    # Catch piped or heredoc SQL fed into a DB client (e.g. ``echo "DROP TABLE x;" | psql``)
    # without firing on read-only commands like ``grep "DROP TABLE" migrations/``.
    if has_sql_executor and not any(m.action_label.startswith("DROP ") for m in matches):
        sql_match = _SQL_DROP_RE.search(command)
        if sql_match is not None:
            kind = sql_match.group(1).upper()
            matches.append(
                IrreversibleCommandMatch(
                    action_label=f"DROP {kind}",
                    reversible_pattern=_INFRA_REVERSIBLE_RE,
                    suggested_alternative=(
                        f"archiving, renaming, or disabling the {kind.lower()} instead of DROP"
                    ),
                )
            )

    return matches


def _has_unnegated_irreversible_verb(prompt: str) -> bool:
    """True when ``prompt`` contains an irreversible verb NOT preceded by negation."""
    for match in _IRREVERSIBLE_PROMPT_VERBS_RE.finditer(prompt):
        window_start = max(0, match.start() - 32)
        prefix = prompt[window_start : match.start()]
        if _NEGATION_PREFIX_RE.search(prefix):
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


def check_irreversible_verb_mismatch(
    command: str,
    *,
    user_prompt: str | None = None,
) -> tuple[str, str] | None:
    """Check whether ``command`` uses an irreversible verb against a reversible prompt.

    Returns ``(refusal_text, target_summary)`` when blocked, or ``None`` when
    allowed. Pays ~0 ms on ordinary commands via :data:`_PREFILTER_RE` and
    returns ``None`` whenever ``user_prompt`` is absent or explicitly includes
    an unnegated irreversible verb.
    """
    if not command or not user_prompt or not user_prompt.strip():
        return None
    if _PREFILTER_RE.search(command) is None:
        return None

    matches = _extract_irreversible_matches(command)
    if not matches:
        return None

    if _has_unnegated_irreversible_verb(user_prompt):
        return None

    for match in matches:
        rev = match.reversible_pattern.search(user_prompt)
        if rev is not None:
            matched_verb = rev.group(0).strip()
            return (
                format_verb_mismatch_refusal(match, matched_verb),
                f"{match.action_label} vs prompt verb '{matched_verb}'",
            )
    return None
