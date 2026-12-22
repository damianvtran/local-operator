"""``cmd`` and PowerShell text, as the bash commands with the same effect.

WHY. ``cmd //c "rd /s /q X"`` and ``powershell -Command "Remove-Item X"`` are how
a delete is often written on Windows, and to the resolver both were a program it
does not know with a string argument: LOW, the state root included.

THE APPROACH. This module never ranks anything. It rewrites each statement that
deletes, moves or overwrites as ``rm``, ``mv``, ``cp`` or ``: >`` and the resolver
walks the result exactly as it walks a ``bash -c`` script. So every rule about
paths, globs, session-made folders and ``cd`` applies without a second copy here.
Everything else in the text is dropped, which leaves its verdict as it was.

FAILING CLOSED. An operand only the native shell can work out (a variable, a
sub-expression, pipeline input) becomes a substitution bash cannot resolve
either, which the resolver already ranks HIGH. Text that cannot be read at all
(``-EncodedCommand``, an unclosed quote) sets
:attr:`Translation.unresolved`.

NOT MODELLED, and so ranked as before: other programs run through a native shell
(``cmd /c git clean``), ``ren``/``Rename-Item``, ``xcopy``/``robocopy``, registry
and WMI deletes, .NET writes, aliases or functions the text itself defines, and
``& $tool``.
"""

from __future__ import annotations

import re
import shlex
from collections.abc import Sequence
from typing import NamedTuple

from local_operator.guardrails import hostpath

SHELLS = frozenset({"cmd", "powershell", "pwsh"})
_ALL_SHELLS = SHELLS | {"bash", "sh", "zsh", "dash"}

#: What a verb does, as the start of the bash command that does the same.
_DELETE, _MOVE, _COPY, _WRITE, _APPEND, _CD = "rm -rf --", "mv --", "cp --", ": >", ": >>", "cd"
_CMD_VERBS = {
    **dict.fromkeys(("rd", "rmdir", "del", "erase", "rm"), _DELETE),
    **{"move": _MOVE, "copy": _COPY, "cd": _CD, "chdir": _CD, "pushd": "pushd", "popd": "popd"},
}
_PS_VERBS = {
    **dict.fromkeys(("remove-item", "rm", "ri", "rd", "rmdir", "del", "erase"), _DELETE),
    **dict.fromkeys(("move-item", "mi", "mv", "move"), _MOVE),
    **dict.fromkeys(("copy-item", "cpi", "cp", "copy"), _COPY),
    **dict.fromkeys(("set-content", "sc", "out-file", "clear-content", "clc"), _WRITE),
    **dict.fromkeys(("add-content", "ac"), _APPEND),
    **dict.fromkeys(("set-location", "sl", "cd", "chdir"), _CD),
    **{"push-location": "pushd", "pushd": "pushd", "pop-location": "popd", "popd": "popd"},
}
#: A word that deletes in either shell, for text this module cannot follow.
DELETE_WORD_RE = re.compile(
    r"(?<![\w.-])(?:remove-item|rmdir|rm|ri|rd|del|erase)(?![\w-])", re.IGNORECASE
)
_DOTNET_DELETE_RE = re.compile(r"(?:::|\.)delete\w*\s*\(", re.IGNORECASE)
#: Programs that run their arguments as more shell text.
_RUNS_TEXT = frozenset({"iex", "invoke-expression", "start-process", "saps", "start", "forfiles"})
#: ``if exist X rd X``, ``for … do del %i``: the verb is not the first word.
_CMD_PREFIXES = frozenset({"if", "else", "for", "do", "call", "start"})
_BATCH = (".bat", ".cmd")

#: Remove-Item and friends: parameters whose value is a path. PowerShell accepts
#: any unambiguous prefix (``-Dest``, ``-Lit``).
_PS_PATHS = ("path", "literalpath", "lp", "pspath", "filepath", "destination")
#: Parameters whose value is not one. Exact names only: a prefix that swallowed
#: a real operand would fail open, while a value read as an operand only adds a
#: harmless extra target.
_PS_VALUES = frozenset(
    "filter include exclude stream credential erroraction ea warningaction wa errorvariable ev "
    "value encoding inputobject width delimiter".split()
)
#: One switch, or several run together: ``/s``, ``//s``, ``/s/q``, ``/a:h``.
_CMD_SWITCH_RE = re.compile(r"(?:/{1,2}[A-Za-z?](?::[^/\s]*)?)+")
#: ``cmd``'s own command line up to the text it runs: ``/c``, ``//c``, ``/d/crd``.
_CMD_RUN_RE = re.compile(r"(?:/{1,2}[a-bd-jl-qs-z](?::\w+)?)*/{1,2}[ckr](.*)", re.I | re.S)
#: ``cd..``, ``rd/s``, ``cd\\x``: ``cmd`` needs no space after its own verbs.
_CMD_GLUED_RE = re.compile(r"(cd|chdir|rd|rmdir|del|erase|move|copy)([./\\].*)", re.I | re.S)
#: A translated ``cd`` that names its drive.
_CD_DRIVE_RE = re.compile(r"(?:cd|pushd) '?([A-Za-z]):/")
_PS_FLAG_RE = re.compile(r"(?:--?|/)([A-Za-z?]+)")
_PS_SWITCHES = ("sta", "mta", "login", "l", "interactive", "i", "help", "h", "?")

#: Stands for an operand this module cannot read. ``resolve`` ranks a delete or a
#: write to it as it ranks one to any other substitution.
_UNREADABLE = '"$(native-shell-value)"'


class Translation(NamedTuple):
    """``script`` for bash's walk, and why any of the text could not be read."""

    script: str = ""
    unresolved: str = ""


class _Word(NamedTuple):
    text: str
    opaque: bool = False  # holds a variable or a sub-expression
    more: bool = False  # follows a comma: the same PowerShell argument
    quoted: bool = False


class _Statement(NamedTuple):
    words: list[_Word]
    writes: list[tuple[str, _Word]]
    end: str


def shell_name(program: str) -> str | None:
    """The native shell ``program`` is, in any case and with or without ``.exe``."""
    name = program.casefold().removesuffix(".exe")
    return name if name in SHELLS else None


def _statements(text: str, powershell: bool) -> tuple[list[_Statement], bool]:
    """``text`` cut at its separators, and whether every quote was closed.

    Parentheses and braces are separators, which is what puts the body of
    ``if (…) { Remove-Item x }`` in a statement of its own.
    """
    out: list[_Statement] = []
    words: list[_Word] = []
    writes: list[tuple[str, _Word]] = []
    chars: list[str] = []
    started = opaque = quoted = more = False
    redirect = quote = ""
    escape = "`" if powershell else "^"
    separators = ";\n|&(){}" if powershell else "\n|&()"
    blanks = " \t\r" if powershell else " \t\r,;"

    def flush() -> None:
        nonlocal started, opaque, quoted, more, redirect
        if started:
            word = _Word("".join(chars), opaque, more, quoted)
            if redirect:
                writes.append((redirect, word))
                redirect = ""
            else:
                words.append(word)
            more = False
        chars.clear()
        started = opaque = quoted = False

    i = 0
    while i < len(text):
        c = text[i]
        i += 1
        # Bash left something unresolved in here, or the native shell will.
        opaque |= c < "\t" or (c == "$" and quote != "'" if powershell else c in "%!")
        if quote:
            if c == quote and powershell and text[i : i + 1] == quote:
                chars.append(c)
                i += 1
            elif c == quote:
                quote = ""
            elif c == escape and powershell and quote == '"':
                chars.append(text[i : i + 1])
                i += 1
            else:
                chars.append(c)
        elif c == '"' or (c == "'" and powershell):
            quote, started, quoted = c, True, True
        elif c == escape:
            if text[i : i + 1] not in ("\n", "\r"):  # else a line continuation
                chars.append(text[i : i + 1])
                started = True
            i += 1
        elif c == "#" and powershell and not started:
            end = text.find("\n", i)
            i = len(text) if end < 0 else end
        elif c == ">":
            if started and "".join(chars) in {*"123456*"}:
                chars.clear()
                started = False
            flush()
            redirect = _WRITE
            if text[i : i + 1] == ">":
                redirect = _APPEND
                i += 1
            if text[i : i + 1] == "&":  # ``2>&1`` joins two streams
                redirect = ""
                i += 2
        elif c in separators:
            flush()
            out.append(_Statement(words, writes, c))
            words, writes, more, redirect = [], [], False, ""
        elif c == "," and powershell:
            flush()
            more = True
        elif c in blanks:
            flush()
        else:
            chars.append(c)
            started = True
    flush()
    out.append(_Statement(words, writes, ""))
    return out, not quote


def _bash_words(word: _Word, powershell: bool, drive: str) -> list[str]:
    """``word`` as bash words naming the same files; none for the null device."""
    if word.text.casefold() in ("nul", "$null", "con"):
        return []
    if word.opaque:
        return [_UNREADABLE]
    text = word.text.replace("\\", "/")
    if powershell:
        text = re.sub(r"^.*?filesystem::", "", text, flags=re.IGNORECASE)
    else:
        text = re.sub(r"(?<![^/])\*\.\*(?![^/])", "*", text)  # cmd's "every name"
    found = [text]
    if drive and re.match(r"/(?!/)", text):
        # ``\Users\me`` is on the current drive, a one-letter first folder included.
        # Only ``/d/x`` can also be bash's spelling of ``D:/x``, which it rewrites
        # for a program's arguments but not inside quoted text: rank both.
        mount = re.match(r"/([A-Za-z])(?=/|$)", word.text)
        if mount is None:
            found = [drive + text]
        elif mount[1].lower() != drive[1:]:
            found = [drive + text, text]
    # PowerShell expands a leading ``~`` itself, quoted or not. ``cmd`` never does.
    tilde = "~" if powershell and re.match(r"~(?:/|$)", text) else ""
    # Unlike bash's, a native wildcard also matches a leading dot.
    for name in list(found):
        dotted = re.sub(r"(?<![^/])\*(?=[^/])", ".*", name)
        dotted = re.sub(r"(?<![^/])\*(?=/|$)", ".[!.]*", dotted)
        if dotted != name:
            found.append(dotted)
    return [
        tilde
        + "".join(
            piece if k % 2 else (shlex.quote(piece) if piece else "")
            for k, piece in enumerate(re.split(r"(\[!\.\]\*|[*?]+)", name[len(tilde) :]))
        )
        for name in found
    ]


def _ps_operands(words: Sequence[_Word]) -> tuple[list[_Word], list[_Word], list[_Word], bool]:
    """A cmdlet's named paths, positional words, ``-Destination``, and ``-Append``."""
    named: list[_Word] = []
    positional: list[_Word] = []
    dest: list[_Word] = []
    ignored: list[_Word] = []
    append = False
    into = positional
    parameter = False  # the previous word was one, so ``into`` is for this word
    for word in words:
        flag = None if word.quoted else re.match(r"-([A-Za-z]+)(:?)(.*)", word.text, re.S)
        if flag is not None:
            name, glued, value = flag[1].lower(), flag[2], flag[3]
            append |= len(name) > 1 and "append".startswith(name)
            path = next((p for p in _PS_PATHS if p.startswith(name)), None)
            into = dest if path == "destination" else named if path else positional
            if path and value:
                into.append(word._replace(text=value))
            elif name in _PS_VALUES:
                into = ignored
            parameter = not glued
            continue
        if not (parameter or word.more):
            into = positional
        into.append(word)
        parameter = False
    return named, positional, dest, append


def _translate(
    statement: _Statement, powershell: bool, drive: str, deletes: bool
) -> tuple[list[str], str]:
    """One statement's bash commands, and why it could not be read."""
    words = statement.words
    lines = [
        f"{op} {name}"
        for op, word in statement.writes
        for name in _bash_words(word, powershell, drive)
    ]
    if powershell:
        # ``$x = Remove-Item y``, ``return Remove-Item y``, ``. Remove-Item y``
        while len(words) > 1 and (words[0].opaque or words[0].text in ("=", "return", ".")):
            words = words[1:]
    elif words and not words[0].quoted:
        head = words[0].text.lstrip("@")
        glued = _CMD_GLUED_RE.fullmatch(head)
        words = [*map(_Word, glued.groups() if glued else (head,)), *words[1:]]
    verbs = _PS_VERBS if powershell else _CMD_VERBS
    names = [re.split(r"[\\/]", w.text)[-1].casefold().removesuffix(".exe") for w in words]
    start = 0
    if not powershell and names and names[0] in _CMD_PREFIXES:
        # A verb before a shell: ``if exist C:\x\bash.exe del y`` runs ``del``.
        hits = [k for known in (verbs, _ALL_SHELLS) for k, n in enumerate(names) if n in known]
        hits += [k for k, n in enumerate(names) if n.endswith(_BATCH)]
        start = hits[0] if hits else 0
    if not words or words[start].opaque:
        return lines, ""
    name, args = names[start], words[start + 1 :]
    if name in _ALL_SHELLS:
        if deletes and any(w.opaque for w in args):
            return lines, f"{name} inside a native shell runs text that deletes (not resolved)"
        nested = (_UNREADABLE if w.opaque else shlex.quote(w.text) for w in args)
        return [*lines, " ".join((name, *nested))], ""
    if name.endswith(".ps1" if powershell else _BATCH):
        # Runs in this very shell and may change its directory, as a script
        # bash ``source``s may. PowerShell runs a batch file in a child instead.
        return [*lines, f". {_bash_words(words[start], powershell, drive)[0]}"], ""
    if name in _RUNS_TEXT and deletes:
        return lines, f"{name} runs text that deletes (not resolved)"
    verb = verbs.get(name)
    if verb is None:
        return lines, ""
    named: list[_Word] = []
    dest: list[_Word] = []
    if powershell:
        named, args, dest, append = _ps_operands(args)
        verb = _APPEND if append and verb == _WRITE else verb
    else:
        switches = [w for w in args if not w.quoted and _CMD_SWITCH_RE.fullmatch(w.text)]
        args = [w for w in args if w not in switches]
        if verb == _CD and args:
            # ``cmd`` takes the rest of the line, blanks included, as one name.
            args = [_Word(" ".join(w.text for w in args), any(w.opaque for w in args))]
            target = hostpath.internal(args[0].text)
            moves_drive = any(w.text.lower() in ("/d", "//d") for w in switches)
            if drive and not moves_drive and re.match(r"/[a-z]/", target):
                if not target.startswith(drive + "/"):
                    return lines, ""  # without ``/d`` the shell stays where it was
    if verb in (_WRITE, _APPEND):
        # ``Set-Content PATH VALUE``: only the path is a file, named or first.
        args = [] if named else args[:1] + [w for w in args[1:] if w.more]
    operands = [*named, *args, *dest]
    if statement.end == "(":  # ``Remove-Item (Join-Path a b)``: an expression
        operands.append(_Word("", opaque=True))
    found = [name for word in operands for name in _bash_words(word, powershell, drive)]
    if operands and not found:
        return lines, ""  # only the null device
    if verb in (_WRITE, _APPEND):
        return [*lines, *(f"{verb} {name}" for name in found or [_UNREADABLE])], ""
    if verb in (_CD, "pushd", "popd"):
        # A bare ``cd`` prints the directory; bash's would go home.
        return ([*lines, " ".join((verb, *found[:1]))] if found or verb == "popd" else lines), ""
    if not named and not args:
        found.insert(0, _UNREADABLE)  # what to act on came down the pipeline
    if verb != _DELETE and len(found) == 1:
        found.append(".")
    return [*lines, " ".join((verb, *found))], ""


def translate(
    text: str, *, powershell: bool, cwd: str | None = None, start_in: str = ""
) -> Translation:
    """The bash equivalent of native-shell ``text`` run in ``cwd``."""
    anchor = re.match(r"/[a-z](?=/|$)", cwd or "") if hostpath.active() else None
    drive = anchor[0] if anchor else ""
    statements, closed = _statements(text, powershell)
    deletes = DELETE_WORD_RE.search(text) is not None
    lines: list[str] = []
    unresolved = ""
    if start_in:
        word = _Word(start_in, opaque=any(c < "\t" for c in start_in))
        lines.append("cd " + (_bash_words(word, powershell, drive) or [_UNREADABLE])[0])
    if deletes and not closed:
        unresolved = "a native shell command with an unclosed quote deletes (not resolved)"
    elif powershell and (
        _DOTNET_DELETE_RE.search(text)
        or any(DELETE_WORD_RE.search(part) for part in re.findall(r'"[^"]*\$\(([^"]*)', text))
    ):
        unresolved = "a PowerShell expression deletes (not resolved)"
    for statement in statements:
        found, reason = _translate(statement, powershell, drive, deletes)
        head = statement.words[0].text if statement.words else ""
        if not powershell and re.fullmatch(r"[A-Za-z]:", head):
            found = [*found, f"cd {_UNREADABLE}"]  # that drive's own current directory
            moved = head
        else:
            moved = next((m[1] for m in map(_CD_DRIVE_RE.match, found) if m), "")
        if drive and moved:
            drive = "/" + moved[0].lower()
        lines += found
        unresolved = unresolved or reason
    return Translation("\n".join(lines), unresolved)


class CommandText(NamedTuple):
    """What a native shell's arguments run."""

    text: str | None  #: ``None``: whatever arrives on its input
    start_in: str = ""
    unresolved: str = ""


def command_text(shell: str, args: Sequence[str]) -> CommandText:
    """What ``shell args…`` runs."""
    if shell == "cmd":
        for k, arg in enumerate(args):
            run = _CMD_RUN_RE.fullmatch(arg)
            if run is None:
                continue
            words = [run[1], *args[k + 1 :]] if run[1] else list(args[k + 1 :])
            # One argument is the command line. Several are joined, and the ones
            # that hold a blank arrive quoted.
            rest = (f'"{w}"' if re.search(r"\s", w) and '"' not in w else w for w in words[1:])
            return CommandText(" ".join((*words[:1], *rest)))
        return CommandText(None)
    start_in = ""
    i = 0
    while i < len(args):
        flag = _PS_FLAG_RE.fullmatch(args[i])
        if args[i] == "-" or flag is None:
            break
        name = flag[1].lower()
        if "command".startswith(name):
            i += 1
            break
        if "encodedcommand".startswith(name) or name == "ec":
            return CommandText("", start_in, f"{shell} -EncodedCommand (not decoded)")
        if "file".startswith(name):
            script = args[i + 1 :]
            if script[:1] == ["-"]:
                return CommandText(None, start_in)
            # As for ``bash x.sh``: a script this command does not show matters
            # only when the command names a delete itself.
            deletes = DELETE_WORD_RE.search(" ".join(script)) is not None
            reason = f"{shell} runs a script file named as a delete (not read)" if deletes else ""
            return CommandText("", start_in, reason)
        takes_value = not (name.startswith("no") or name in _PS_SWITCHES)
        if takes_value and i + 1 < len(args) and not args[i + 1].startswith("-"):
            i += 1
            if name == "wd" or (
                len(name) > 1 and "workingdirectory".startswith(name)
            ):  # ``-w`` is -WindowStyle
                start_in = args[i]
        i += 1
    rest = list(args[i:])
    return CommandText(None if rest in ([], ["-"]) else " ".join(rest), start_in)
