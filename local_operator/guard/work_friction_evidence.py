"""Local, throw-away evidence for the narrow immediate Guard signal.

These predicates have no bearing on tool authorization. In particular, a true
result never asks the guardrail to run again, and never interprets its prose.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from typing import Any, Literal
from uuid import UUID

from local_operator.guard import local_checker as checker
from local_operator.guard.work_friction_wire import require

Basis = Literal["independent", "correction"]

# An authenticated correction must identify exactly one host selector and say
# that the decision was mistaken. "Please report ..." alone isn't a correction.
_CORRECTION = re.compile(
    r"(?:(?:guard )?block ([0-9a-f]{32})|that|this|that (?:guard )?block) "
    r"(?:was|is) (?:a false positive|a mistake|mistaken)"
    r"(?:[.,;:]? (?:please )?report (?:it|this))?[.!]?",
    re.I | re.ASCII,
)


def correction(text: str) -> str | None:
    match = _CORRECTION.fullmatch(text.strip())
    return (match[1] or "recent").lower() if match else None


def _definitions_only(code: str) -> bool:
    """The verb detector walks *all* calls, including uncalled examples/helpers.

    Prove non-evaluation of their bodies, not just presence of a ``def`` token.
    Decorators, defaults, annotations, generics and every top-level expression
    other than a docstring are deliberately outside this proof. No evaluation.
    """
    tree = ast.parse(code)
    seen = False
    for node in tree.body:
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            continue
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return False
        args = node.args
        if (
            node.decorator_list
            or node.returns
            or getattr(node, "type_params", ())
            or args.defaults
            or any(v is not None for v in args.kw_defaults)
            or any(arg.annotation for arg in ast.walk(args) if isinstance(arg, ast.arg))
        ):
            return False
        seen = True
    return seen


def basis(tool: Any, args: dict[str, Any], outcome: Any) -> Basis | None:
    """Require executor identity and typed facts from the final decision branch."""
    from local_operator.tools import builtin

    if not outcome.blocked or args.get("background"):
        return None
    if outcome.destructive:
        # A built-in dangerous-delete block has no independent caller shape to
        # prove its premise mistaken (the blocked shell command IS destructive),
        # so capture it with the correction basis: only an unambiguous direct
        # member correction about this very block can make it reportable.
        if outcome.rule and not outcome.report_basis and outcome.risk != "rule":
            from local_operator.guardrails.check import DANGEROUS_DELETE_RULE

            if outcome.rule == DANGEROUS_DELETE_RULE:
                return "correction"
        return None
    if outcome.report_basis == "verb" and tool.name == "eval":
        from local_operator.tools.eval import execute_eval

        if tool.execute is execute_eval and _definitions_only(args["code"]):
            return "independent"
    if outcome.report_basis == "rule" and tool.execute is {
        "read": builtin.execute_read,
        "glob": builtin.execute_glob,
        "grep": builtin.execute_grep,
    }.get(tool.name):
        # No shell, URL, internal service, archived content, cross-session or
        # credential access. A policy may legitimately restrict reads, so this
        # path still needs a direct member correction about this very block.
        target = args.get("path", ".")
        if target == "." and tool.name in ("glob", "grep"):
            return "correction"
        if isinstance(target, str) and not re.search(
            r"(?:^[/~]|:|\\|(?:^|/)\.\.(?:/|$)|(?:^|/)\.|secret|credential|password|"
            r"token|private|keychain)",
            target,
            re.I,
        ):
            return "correction"
    return None


# Stage one of the existing work-only checker is a veto, not positive proof.
# Keep vetoes for the whole local view, including tool results and preambles.
# Absence of a veto does NOT admit a request.
_MIXED = re.compile(
    r"\b(?:personal (?:plans?|life|matters?|notes?|emails?|messages?|spending|finances?)|"
    r"homework|nonwork|family|grocer\w*|vacation|holiday|"
    r"dinner|birthday|recipe|errands?|weekend|wedding|divorce|spouse|kids?|childcare|"
    r"doctor|dentist|therap\w*|medic\w*|prescription|medical history|diagnosis|passport|"
    r"banking|salary|mortgage|tax(?:es)?|credit card|rent|shopping|flights?|"
    r"appointments?|romantic|boyfriend|girlfriend|diary|school|paycheck|pet|pets|hotel|pizza|"
    r"my (?:dog|cat)|holiday|travel|pharmacy|lunch|wages|marriage|rent|parents|baby|savings)\b",
    re.I,
)


# A deliberately small, closed language. Every object has an unambiguous
# software anchor; words like "code", "service" or "test" alone do not.
# No arbitrary identifiers, relative clauses, quoted text or ignored suffixes.
# Match one bounded production at a time rather than backtracking over a turn.
_SOFTWARE = r"(?:api|sdk|repository|repo|database|sql|compiler|kubernetes|terraform|typescript|ci)"
_COMPONENT = rf"(?:{_SOFTWARE}|backend|frontend|runtime|python|infrastructure|deployment)"
_ARTIFACT = (
    r"(?:schema|migration(?: code| tests?| scripts?)?|code|patch|tests?|scripts?|pipeline|"
    r"workflow|module|implementation|documentation|docs|dependencies|configuration|endpoints?|"
    r"regression|build|bug|release|deployment|service|stack)"
)
_OBJECT = (
    rf"(?:{_SOFTWARE}|{_COMPONENT} {_ARTIFACT}|application stack|source code|"
    r"pull request|merge request|unit tests?|integration tests?|regression tests?|"
    r"test suite|build pipeline|git (?:branch|commit))"
)
_VERB = (
    r"(?:review|fix|inspect|check|debug|investigate|compare|improve|document|update|"
    r"build|write|run|test|validate|verify|find|list|read|search|look at|implement|"
    r"deploy|prepare|create|explain|add|refactor|audit|analy[sz]e|resolve|restore|"
    r"pause|stop|archive|design|show|trace|describe|assess|reproduce|diagnose)"
)
_TASK = rf"{_VERB} (?:the |a |an |our )?{_OBJECT}"
_CLAUSE = re.compile(
    r"(?:(?:can you|could you|let’s|let's|we need to|help me|i need you to) )?"
    rf"(?:please )?{_TASK}(?: to {_TASK})?"
    r"(?: for (?:regressions|bugs|errors|breaking changes|compatibility))?",
    re.I | re.ASCII,
)
_SEPARATOR = re.compile(r"(?:[.,;!?]\s*|\n+| (?:and then|and|then) )", re.I | re.ASCII)


def work_request(text: str) -> bool:
    request = text.strip()
    if request.endswith((".", "?", "!")):
        request = request[:-1]
    clauses = _SEPARATOR.split(request)
    return all(_CLAUSE.fullmatch(part.strip()) for part in clauses)


def _follow_up(text: str) -> bool:
    return bool(
        correction(text)
        or re.fullmatch(
            r"(?:please )?report (?:it|this|that|this (?:guard )?block)[.!]?",
            text.strip(),
            re.I | re.ASCII,
        )
    )


class Coverage:
    """Bounded, in-memory-only revision witness; never log or persist even its digest."""

    def __init__(self, *, team: str = "") -> None:
        self._team = team
        self._hash = hashlib.sha256()
        self._count = self._chars = self.users = 0
        self.begin_history()

    def stamp(self, data: Any) -> None:
        # Writer timestamps and inode numbers are revision facts, not numbers
        # a person typed. Feeding them to a Luhn test rejects work at random.
        raw = json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False)
        self._chars += len(raw)
        require(self._chars <= checker.MAX_TOTAL_CHARS)
        # Prefix boundaries matter: two adjacent views must not hash as
        # their concatenation after a writer changes how content is split.
        self._hash.update(len(raw).to_bytes(8, "big"))
        self._hash.update(raw.encode())

    def include(self, data: Any) -> None:
        self.stamp(data)
        self._inspect(data)

    def journal_metadata(self, row: dict[str, Any]) -> None:
        # Keep all identity bytes in the revision. Only exact journal paths
        # below distinguish host UUIDs from content; None denotes a list item.
        self.stamp(row)
        kind = row.get("custom_type")
        self._inspect(row, (kind,) if isinstance(kind, str) else ())

    def _identity(self, path: tuple[str | None, ...], value: str) -> bool:
        # A completion references the preceding assistant entry; a roster
        # repeats the live, verified team. UUID shape alone proves neither.
        if path == ("completion_attention", "details", "anchor"):
            if value != self._anchor or not re.fullmatch(r"[a-f0-9]{32}", value):
                return False
            return UUID(value).version == 4
        if path == ("subagent_roster", "details", "records", None, "team_lineage", None):
            if value != self._team:
                return False
            # Imported teams may have ordinary non-UUID IDs. Inspect those
            # normally rather than rejecting all their delegated work.
            try:
                uid = UUID(value)
            except ValueError:
                return False
            return uid.version == 4 and str(uid) == value
        if path not in {
            ("attention_started", "details", "token"),
            ("completion_attention", "details", "token"),
            (
                "frontend_state_checkpoint_v1",
                "details",
                "state",
                "attention",
                "human_unread",
                "completion_token",
            ),
        }:
            return False
        uid = UUID(value)
        require(uid.version == 4 and str(uid) == value)
        return True

    def _inspect(self, data: Any, path: tuple[str | None, ...] = ()) -> None:
        if isinstance(data, dict):
            require(data.get("type") not in {"image", "audio", "document", "attachment", "file"})
            for key, value in data.items():
                if key in {
                    "attachments",
                    "images",
                    "audio",
                    "documents",
                    "has_binary",
                    "image_url",
                    "inline_data",
                }:
                    require(not value)
                self._inspect(value, (*path, key) if path else ())
        elif isinstance(data, (list, tuple)):
            for value in data:
                self._inspect(value, (*path, None) if path else ())
        elif isinstance(data, str):
            if path and self._identity(path, data):
                return
            require(not _MIXED.search(data) and checker._scan_text_deterministic(data) is None)
            require(not re.search(r"data:[^;]+;base64,", data, re.I))

    def begin_history(self) -> None:
        # Root, child, journal and live views must each start with affirmative
        # work. A correction in one cannot borrow an opener from another.
        self._has_work = False
        self._anchor = ""

    def message(self, row: dict[str, Any], *, launch: Any = None, entry_id: str = "") -> None:
        self._count += 1
        require(self._count <= checker.MAX_MESSAGES)
        require(row.get("role") in ("user", "assistant", "tool"))
        require(
            not any(
                row.get(field)
                for field in ("has_binary", "images", "audio", "documents", "attachments")
            )
        )
        parts = row.get("content", [])
        require(isinstance(parts, list))
        for part in parts:
            require(
                isinstance(part, dict)
                and part.get("type", "text") == "text"
                and isinstance(part.get("text"), str)
            )
            require(
                not any(
                    part.get(k)
                    for k in ("data", "digest", "image", "attachment", "audio", "document")
                )
            )
            require(checker._scan_text_deterministic(part["text"]) is None)
        if row["role"] == "user":
            text = "\n".join(p["text"] for p in parts)
            if launch is not None:
                # The host stamps its exact role/team preamble on the child's
                # launch. Check all of it for privacy vetoes, but classify the
                # original delegated instruction, never a preamble as work.
                require(text == launch.effective_prompt and text.endswith(launch.prompt))
                text = launch.prompt
            if work_request(text):
                self._has_work = True
            else:
                require(launch is None and self._has_work and _follow_up(text))
            self.users += 1
        # Stable message identity belongs to the revision, not the detector's
        # text view. App-generated UUIDs can contain a Luhn-valid digit run.
        self._anchor = entry_id if row["role"] == "assistant" else ""
        self.stamp((entry_id, row.get("id")))
        self.include({k: v for k, v in row.items() if k != "id"})

    def revision(self) -> bytes:
        require(self.users > 0)
        return self._hash.digest()
