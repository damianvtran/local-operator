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

    if not outcome.blocked or outcome.destructive or args.get("background"):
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
# This smaller, deterministic lane supports explicit software/project work. A
# mixed or unrecognised request, even in an otherwise clear thread, stays local.
_WORK = re.compile(
    r"\b(?:api|backend|frontend|service|repository|repo|database|schema|sql|migration|"
    r"release|build|deployment|implementation|patch|pull request|merge request|pr|ci|"
    r"unit tests?|tests?|regression|code|docs?|documentation|project|source|bug|"
    r"compiler|runtime|server|sdk|guardrail|work(?:space|flow|tree)|refactor|"
    r"integration|ticket|issue|sprint|branch|commit|pipeline|cluster|infrastructure|"
    r"application|module|table|python|package|kubernetes|terraform|typescript)\b",
    re.I,
)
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


_ACTION = re.compile(
    r"^(?:(?:please|can you|could you|let’s|let's|we need to|help me|i need you to)\s+)*"
    r"(?:review|fix|inspect|check|debug|investigate|compare|improve|document|update|"
    r"build|write|run|test|validate|verify|find|list|read|search|look at|implement|"
    r"deploy|prepare|create|explain|add|refactor|audit|analy[sz]e|resolve|restore|"
    r"pause|stop|archive|design|show|trace|describe|assess|reproduce|diagnose)\b",
    re.I,
)


def _work_text(text: str) -> bool:
    if correction(text) or re.fullmatch(
        r"(?:please )?report (?:it|this|that|this (?:guard )?block)[.!]?", text.strip(), re.I
    ):
        return True
    if re.search(
        r"\b(?:personal|private|my|health|non-work|cat|dog|mine|our family)\b", text, re.I
    ):
        return False
    clauses = [
        part.strip()
        for part in re.split(
            r"[,;!?\n]|\.\s+|\b(?:and then|and|also|plus|meanwhile|then|but|afterwards)\b",
            text,
            flags=re.I,
        )
        if part.strip()
    ]
    return bool(clauses) and all(_ACTION.match(part) and _WORK.search(part) for part in clauses)


class Coverage:
    """Bounded, in-memory-only revision witness; never log or persist even its digest."""

    def __init__(self) -> None:
        self._hash = hashlib.sha256()
        self._count = self._chars = self.users = 0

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

    def _inspect(self, data: Any) -> None:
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
                self._inspect(value)
        elif isinstance(data, (list, tuple)):
            for value in data:
                self._inspect(value)
        elif isinstance(data, str):
            require(not _MIXED.search(data) and checker._scan_text_deterministic(data) is None)
            require(not re.search(r"data:[^;]+;base64,", data, re.I))

    def message(self, row: dict[str, Any], *, launch: Any = None) -> None:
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
            require(_work_text(text))
            self.users += 1
        # Stable message identity belongs to the revision, not the detector's
        # text view. App-generated UUIDs can contain a Luhn-valid digit run.
        self.stamp(row.get("id"))
        self.include({k: v for k, v in row.items() if k != "id"})

    def revision(self) -> bytes:
        require(self.users > 0)
        return self._hash.digest()
