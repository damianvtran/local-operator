"""What a session's own transcript says about WHERE it worked (move working set, §3.2).

WHY THIS EXISTS (live moves, 2026-12-23): a session started from the home folder does
its work through bash: ``cd ~/proj/.worktrees/x && …``. Neither its recorded cwd nor
the file tools' provenance records name that worktree, so the move called it "only
mentioned" and would have left uncommitted files behind without a word. The evidence
was in the transcript all along, in the arguments of the session's OWN tool calls.

TWO READINGS OF ONE PASS, kept apart because they carry different trust:

- ``ran``: folders the session's own calls ran in or wrote to (``cd``, ``git -C``, a
  ``cwd`` argument, a redirection, ``git worktree add``). The session chose these.
- ``mentions``: any path string anywhere in the transcript, which includes fetched web
  text and files it only read. Review R8 / security S5: a mention must never cause a
  repository to be sent, so nothing here may promote one.

BOUNDED BY SHAPE, NOT BY A HEAD LIMIT. The old reader stopped after a byte count and
again after 4000 distinct paths, so a long session's LATER worktrees were invisible.
This one streams every line once, looks for two literal strings before doing anything
else, and parses JSON only for lines that hold a tool call.

This is a reader of ordinary commands, not a shell. A folder reached through something
it cannot follow (a computed path, a script) is not in ``ran``. If a command spells its
path out it is in ``named``, and a move names that folder's unsaved work before it goes.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: One path argument: double-quoted, single-quoted or bare.
_ARG = r"""(?:"([^"\n]{1,1024})"|'([^'\n]{1,1024})'|([^\s;&|()<>"'`]{1,1024}))"""
#: Python call wrappers around a literal: ``os.path.expanduser("~/x")``, ``Path("/x")``.
_WRAP = r"(?:[A-Za-z_][\w.]*\(\s*)*"

#: The constructs that say "the command ran, or wrote, here", in source order so a
#: relative ``cd`` resolves against the one before it. Each alternative is anchored on a
#: literal keyword, which keeps the scan linear on large heredocs.
_STEP = re.compile(
    r"(?:(?<![\w./-])(?P<cd>cd|pushd)\s+(?:--\s+)?" + _ARG + r")"
    r"|(?:(?<=\s)(?P<dash_c>-C)\s*" + _ARG + r")"
    r"|(?:--(?P<tree>work-tree|git-dir)[=\s]\s*" + _ARG + r")"
    r"|(?:\b(?P<kw>cwd|workdir|chdir)\s*[=(]\s*" + _WRAP + _ARG + r")"
    r"|(?:\bworktree\s+(?P<add>add)\b(?P<add_args>[^;&|\n]{0,2048}))"
    r"|(?:(?P<redirect>>{1,2})\s*" + _ARG + r")"
    r"|(?:(?<![\w$.-])(?P<name>[A-Za-z_]\w{0,63})\s*=\s*" + _WRAP + _ARG + r")"
)
_VARIABLE = re.compile(r"\$(?:\{([A-Za-z_]\w*)\}|([A-Za-z_]\w*))")
_WORD = re.compile(_ARG)
#: ``git worktree add`` options that take a value, so the value is not read as the path.
_ADD_VALUE_OPTIONS = frozenset({"-b", "-B", "--reason"})
#: Argument names that hold a command or program text, and those that name a folder.
_TEXT_ARGUMENTS = ("command", "code")
_DIRECTORY_ARGUMENTS = ("cwd", "workdir", "working_dir", "working_directory")
#: Tools whose ``path`` is a write.
WRITING_TOOLS = frozenset({"write", "edit"})
#: What may follow the home prefix in a mention (same alphabet as before this module).
_MENTION_TAIL = re.compile(r"[A-Za-z0-9._@+\-/]{1,512}")


@dataclass
class TranscriptEvidence:
    """The absolute paths one transcript names, by how they were named."""

    ran: set[str] = field(default_factory=set)
    #: Files its write/edit tools named: the one thing in a transcript that says the
    #: session CHANGED something at a path, rather than ran or read there.
    wrote: set[str] = field(default_factory=set)
    #: Paths written out in the text of its own commands (``sed -i … ~/x/a``, ``cp``,
    #: a script). No list of commands could say which of them changed something, so
    #: they stay as weak as a mention for PLANNING; only their unsaved work is always
    #: checked and named (``workset.Manifest.named_work``).
    named: set[str] = field(default_factory=set)
    mentions: set[str] = field(default_factory=set)
    #: Tool-call id -> tool name, so a provenance record can be told read from write.
    calls: dict[str, str] = field(default_factory=dict)
    #: False when the transcript exists but could not be read to its end. "Nothing
    #: found" and "could not look" must stay different answers (fail closed).
    complete: bool = True


def read_evidence(session_dir: Path, *, home: Path, cwd: str = "") -> TranscriptEvidence:
    """Stream ``session_dir``'s whole transcript once. ``cwd`` is where its calls start.

    Archive-aware through ``compression.iter_lines``, so a compressed session reads the
    same as a plain one. A session with no transcript is complete and empty.
    """
    # Lazy, like the other network-side readers: compression pulls session helpers the
    # relay does not need at import time.
    from local_operator.session import compression

    out = TranscriptEvidence()
    home_text = os.path.normpath(str(home))
    # eval keeps its variables between calls, a shell does not.
    kernel: dict[str, str] = {}
    try:
        for line in compression.iter_lines(Path(session_dir)):
            _collect_mentions(line, home_text, out.mentions)
            if '"tool_calls"' in line:
                for call_id, name, arguments in _own_calls(line):
                    out.calls[call_id] = name
                    _collect_ran(name, arguments, home_text, cwd or home_text, kernel, out)
    except FileNotFoundError:
        pass
    except (compression.ArchiveError, OSError):
        out.complete = False
    return out


def _collect_mentions(line: str, home: str, into: set[str]) -> None:
    # ``str.find`` first: almost every line of a long transcript has neither string,
    # and a regex that starts at every "/" was most of the old reader's cost.
    for prefix in (home + os.sep, "~/"):
        at = line.find(prefix)
        while at != -1:
            tail = _MENTION_TAIL.match(line, at + len(prefix))
            end = at + len(prefix)
            if tail is not None:
                end = tail.end()
                into.add(home + os.sep + tail.group(0).rstrip(".,/"))
            at = line.find(prefix, end)


def _own_calls(line: str) -> Iterator[tuple[str, str, Mapping[str, Any]]]:
    """``(call id, tool name, arguments)`` for the calls THIS row's assistant message made.

    Only the structured ``tool_calls`` member counts. The same JSON quoted inside a
    tool result or a pasted message is text, i.e. at most a mention.
    """
    try:
        row = json.loads(line)
    except ValueError:
        return
    if not isinstance(row, dict):
        return
    payload = row.get("payload")
    message = payload if isinstance(payload, dict) else row
    if message.get("role") != "assistant":
        return
    calls = message.get("tool_calls")
    for call in calls if isinstance(calls, list) else []:
        if not isinstance(call, dict):
            continue
        arguments = call.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                continue
        if isinstance(arguments, dict):
            yield str(call.get("id") or ""), str(call.get("name") or ""), arguments


def _collect_ran(
    tool: str,
    arguments: Mapping[str, Any],
    home: str,
    cwd: str,
    kernel: dict[str, str],
    into: TranscriptEvidence,
) -> None:
    here = cwd
    for key in _DIRECTORY_ARGUMENTS:
        value = arguments.get(key)
        if isinstance(value, str):
            folder = _resolve(value, here, home, {})
            if folder:
                into.ran.add(folder)
                here = folder
    if tool in WRITING_TOOLS and isinstance(arguments.get("path"), str):
        written = _resolve(str(arguments["path"]), here, home, {})
        if written:
            into.wrote.add(written)
    for key in _TEXT_ARGUMENTS:
        text = arguments.get(key)
        if isinstance(text, str):
            _collect_mentions(text, home, into.named)
            into.ran.update(
                folders_in(text, home=home, cwd=here, names=kernel if key == "code" else {})
            )


def folders_in(text: str, *, home: str, cwd: str, names: dict[str, str]) -> set[str]:
    """The folders ``text`` (a shell command or program) runs in or writes to.

    ``names`` holds variables assigned a literal path and is updated in place.
    """
    out: set[str] = set()
    here = cwd
    for step in _STEP.finditer(text):
        if step.group("add"):
            target = _worktree_add_target(step.group("add_args") or "")
            folder = _resolve(target, here, home, names) if target else ""
            if folder:
                out.add(folder)
            continue
        value = next((g for g in _argument_groups(step) if g), "")
        if step.group("name"):
            assigned = _resolve(value, here, home, names) if value[:1] in ("~", "/", "$") else ""
            if assigned:
                names[step.group("name")] = assigned
            continue
        if step.group("kw") and value in names:
            value = names[value]  # ``cwd=worktree``: a bare Python name
        folder = _resolve(value, here, home, names)
        if not folder:
            continue
        if step.group("redirect"):
            out.add(os.path.dirname(folder))
            continue
        out.add(folder)
        if step.group("cd") or (step.group("kw") == "chdir"):
            here = folder
    return out


def _argument_groups(step: re.Match[str]) -> list[str | None]:
    """The unnamed ``_ARG`` captures of ``step`` (every named group is a keyword)."""
    named = set(step.re.groupindex.values())
    return [step.group(i) for i in range(1, step.re.groups + 1) if i not in named]


def _worktree_add_target(arguments: str) -> str:
    skip = False
    for match in _WORD.finditer(arguments):
        word = next((g for g in match.groups() if g), "")
        if skip:
            skip = False
        elif word in _ADD_VALUE_OPTIONS:
            skip = True
        elif not word.startswith("-"):
            return word
    return ""


def _resolve(value: str, cwd: str, home: str, names: Mapping[str, str]) -> str:
    """``value`` as an absolute path, or "" when it cannot be known from the text."""
    unknown = False

    def expand(match: re.Match[str]) -> str:
        nonlocal unknown
        name = match.group(1) or match.group(2)
        found = home if name == "HOME" else (cwd if name == "PWD" else names.get(name, ""))
        unknown = unknown or not found
        return found

    text = _VARIABLE.sub(expand, value.strip())
    if unknown or not text or "$" in text or "\0" in text or text == "-":
        return ""
    if text == "~" or text.startswith("~/"):
        text = home + text[1:]
    elif text.startswith("~"):
        return ""  # another user's home
    return os.path.normpath(os.path.join(cwd, text))
