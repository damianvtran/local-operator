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
it cannot follow (a computed path, a script) is not in ``ran``. Every path a command
writes, in whatever spelling, is in ``named``, and a move names that folder's unsaved work
before it goes.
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
#: One word of a command, quotes included, so ``"$R"/feat/a.txt`` stays whole.
_COMMAND_WORD = re.compile(r"[^\s;&|()<>`,\[\]]+")
_QUOTING = str.maketrans("", "", "\"'\\")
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
    #: Paths written in the text of its own commands (``sed -i … ~/x/a``, ``cp``, a
    #: script), also as ``$HOME/x``, ``$R/x`` or relative (``_paths_in``). No list of
    #: commands could say which of them changed something, so they stay as weak as a
    #: mention for PLANNING; only their unsaved work is always checked and named
    #: (``workset.Manifest.named_work``).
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
            shell = key == "command"
            into.ran.update(
                folders_in(
                    text,
                    home=home,
                    cwd=here,
                    names={} if shell else kernel,
                    shell=shell,
                    named=into.named,
                )
            )


def folders_in(
    text: str,
    *,
    home: str,
    cwd: str,
    names: dict[str, str],
    shell: bool = False,
    named: set[str] | None = None,
) -> set[str]:
    """The folders ``text`` (a shell command or program) runs in or writes to.

    ``names`` holds variables assigned a literal path and is updated in place; in a
    ``shell`` any literal counts, because ``W=feat`` is half of ``$R/$W``. ``named``
    receives every path the text writes (:func:`_paths_in`), each read with the folder and
    the variables as they are at that point.
    """
    out: set[str] = set()
    here = cwd
    words = [] if named is None else [w for w in _COMMAND_WORD.finditer(text) if "/" in w[0]]
    read = 0

    def name_words(before: int) -> None:
        nonlocal read
        while named is not None and read < len(words) and words[read].start() < before:
            named.update(_paths_in(words[read][0], here, home, names))
            read += 1

    for step in _STEP.finditer(text):
        name_words(step.end())
        if step.group("add"):
            target = _worktree_add_target(step.group("add_args") or "")
            folder = _resolve(target, here, home, names) if target else ""
            if folder:
                out.add(folder)
            continue
        value = next((g for g in _argument_groups(step) if g), "")
        if step.group("name"):
            if value[:1] in ("~", "/"):
                assigned = _resolve(value, here, home, names)
            elif shell or value[:1] == "$":
                assigned = _expanded(value, here, home, names)
                assigned = "" if "$" in assigned else assigned
            else:
                assigned = ""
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
    name_words(len(text))
    return out


def _paths_in(word: str, here: str, home: str, names: Mapping[str, str]) -> Iterator[str]:
    """The paths under ``home`` one word of a command writes.

    Most words with a slash are not paths (``s/a/b/``, ``origin/main``, a URL), and a
    question about a folder nobody touched teaches people to stop reading them. So:

    - nothing after a colon is read: it belongs to a URL, another host or a revision;
    - a relative word counts only when its first part exists in ``here``;
    - a word with a part that cannot be known (``$f``, ``$(…)``) counts up to that part;
    - like a mention, a path outside the home folder is not one: it could not move.
    """
    word = word.translate(_QUOTING)
    for part in dict.fromkeys((word, word.rpartition("=")[2])):  # ``--out=x/y``, ``of=x/y``
        text = _expanded(part.partition(":")[0], here, home, names)
        if "$" in text:
            text = text[: text.rfind("/", 0, text.index("$")) + 1]
        if "/" not in text:
            continue
        first = text.partition("/")[0]
        if first not in ("", "~") and not os.path.lexists(os.path.join(here, first)):
            continue
        path = _resolve(text, here, home, {})
        if path.startswith(home + os.sep):
            yield path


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


def _expanded(value: str, cwd: str, home: str, names: Mapping[str, str]) -> str:
    """``value`` with its known variables replaced; an unknown one leaves a ``$``."""
    known = {**names, "HOME": home, "PWD": cwd}
    return _VARIABLE.sub(lambda m: known.get(m.group(1) or m.group(2)) or "$", value)


def _resolve(value: str, cwd: str, home: str, names: Mapping[str, str]) -> str:
    """``value`` as an absolute path, or "" when it cannot be known from the text."""
    text = _expanded(value.strip(), cwd, home, names)
    if not text or "$" in text or "\0" in text or text == "-":
        return ""
    if text == "~" or text.startswith("~/"):
        text = home + text[1:]
    elif text.startswith("~"):
        return ""  # another user's home
    return os.path.normpath(os.path.join(cwd, text))
