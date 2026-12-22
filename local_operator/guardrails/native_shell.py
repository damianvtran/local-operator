"""``cmd`` and PowerShell text, as the bash commands with the same effect.

WHY. ``cmd //c "rd /s /q X"`` and ``powershell -Command "Remove-Item X"`` are how
a delete is often written on Windows, and to the resolver both were a program it
does not know with a string argument: LOW, the state root included.

THE APPROACH. This module never ranks anything. It rewrites each statement as the
bash with the same effect, and the resolver walks the result exactly as it walks
a ``bash -c`` script. So every rule about paths, globs, session-made folders and
``cd`` applies without a second copy here. There are three cases:

* a verb that deletes, moves, copies or writes becomes ``rm``, ``mv``, ``cp`` or
  ``: >``;
* any OTHER command that exists only in a native shell, and is not known to be
  read-only, counts as overwriting each path it names. The list to maintain is
  the harmless one, so a cmdlet nobody listed is ranked, not missed;
* a program (``git``, ``npm``, ``python``) is the same program bash would run, so
  its words pass through and its own rules apply, the secret scan included.

FAILING CLOSED. An operand only the native shell can work out (a variable, a
sub-expression, pipeline input) becomes a substitution bash cannot resolve
either, which the resolver already ranks HIGH. Text that cannot be read at all
(``-EncodedCommand``, an unclosed quote) sets
:attr:`Translation.unresolved`.

NOT MODELLED: registry and WMI deletes, .NET writes, aliases or functions the
text itself defines, ``& $tool``, a method named to ``ForEach-Object``, a command
whose overwrite target is a variable where no path is expected, and splatted
arguments of a command that is not itself a delete or an overwrite.
"""

from __future__ import annotations

import re
import shlex
from collections.abc import Sequence
from typing import NamedTuple

from local_operator.guardrails import hostpath
from local_operator.guardrails.hostpath import os

SHELLS = frozenset({"cmd", "powershell", "pwsh"})
_ALL_SHELLS = SHELLS | {"bash", "sh", "zsh", "dash"}

#: What a verb does, as the start of the bash command that does the same.
_DELETE, _MOVE, _COPY, _WRITE, _APPEND, _CD = "rm -rf --", "mv --", "cp --", ": >", ": >>", "cd"
_MKDIR, _COPY_TREE = "mkdir -p --", "cp -r --"
#: Something, a file or a whole tree, lands on the path that follows. A copy and
#: not ``: >``, because the path may be the directory it lands in.
_PUT = "cp -r -- /dev/null"
#: As :data:`_PUT`, for a verb that reads its first path and writes the second.
_PUT_DEST = "<destination>"
#: As :data:`_PUT`, for a verb that writes only when ``-OutFile`` says where.
_PUT_OUTFILE = "<-OutFile>"
_RENAME = "<rename>"
_CMD_VERBS = {
    **dict.fromkeys(("rd", "rmdir", "del", "erase", "rm"), _DELETE),
    **{"move": _MOVE, "copy": _COPY, "cd": _CD, "chdir": _CD, "pushd": "pushd", "popd": "popd"},
    **dict.fromkeys(("ren", "rename"), _RENAME),
    **dict.fromkeys(("md", "mkdir"), _MKDIR),
}
_PS_VERBS = {
    **dict.fromkeys(("remove-item", "rm", "ri", "rd", "rmdir", "del", "erase"), _DELETE),
    **dict.fromkeys(("move-item", "mi", "mv", "move"), _MOVE),
    **dict.fromkeys(("copy-item", "cpi", "cp", "copy"), _COPY),
    **dict.fromkeys(("set-content", "sc", "out-file", "clear-content", "clc"), _WRITE),
    **dict.fromkeys(("tee-object", "tee", "export-csv", "epcsv", "export-clixml"), _WRITE),
    **dict.fromkeys(("new-item", "ni"), _PUT),
    **dict.fromkeys(("expand-archive", "compress-archive", "start-bitstransfer"), _PUT_DEST),
    **dict.fromkeys(("invoke-webrequest", "iwr", "invoke-restmethod", "irm"), _PUT_OUTFILE),
    **dict.fromkeys(("rename-item", "rni", "ren"), _RENAME),
    **dict.fromkeys(("md", "mkdir"), _MKDIR),
    **dict.fromkeys(("add-content", "ac"), _APPEND),
    **dict.fromkeys(("set-location", "sl", "cd", "chdir"), _CD),
    **{"push-location": "pushd", "pushd": "pushd", "pop-location": "popd", "popd": "popd"},
}
_METHOD_DELETE = r"(?:::|\.)delete\w*\s*\("
_METHOD_DELETE_RE = re.compile(_METHOD_DELETE, re.IGNORECASE)
#: What deletes in either shell, for text this module cannot follow.
DELETE_WORD_RE = re.compile(
    r"(?<![\w.-])(?:remove-item|rmdir|rm|ri|rd|del|erase)(?![\w-])|" + _METHOD_DELETE,
    re.IGNORECASE,
)
#: .NET calls that turn a string into code.
_RUNS_STRING_RE = re.compile(
    r"\[(?:[\w.]+\.)?(?:scriptblock|powershell)\]::create|invokescript|addscript|newscriptblock",
    re.IGNORECASE,
)
#: Commands that only show their arguments.
_PS_PRINTS_RE = re.compile(
    r"write-(?:host|output|verbose|warning|error|debug|information|progress)|echo|write"
)
#: Programs that run their arguments as more shell text.
_RUNS_TEXT = frozenset({"iex", "invoke-expression", "start-process", "saps", "start"})
#: ``if exist X rd X``, ``for … do del %i``: the verb is not the first word.
_CMD_PREFIXES = frozenset({"if", "else", "for", "do", "call", "start"})
_BATCH = (".bat", ".cmd")
#: ``cmd`` commands and Windows tools that change no file's contents. Not ``find``,
#: ``sort`` or ``timeout``: a ``cmd`` started from Git Bash runs bash's own.
_CMD_READS = frozenset(
    "assoc attrib break call chcp cls color comp date dir dpath echo endlocal exit fc findstr "
    "for ftype goto hostname icacls if else do more path pause prompt rem set setlocal shift "
    "start systeminfo takeown taskkill tasklist time title tree type ver verify vol where "
    "whoami".split()
)
#: PowerShell's approved verbs say what a cmdlet does; these only read or print.
_PS_READ_RE = re.compile(
    r"(?:get|test|select|measure|compare|write|convert|convertto|convertfrom|resolve|join|"
    r"split|sort|where|group|find|show|read|wait|foreach|import|receive|enter|exit|search|trace|"
    r"debug|assert)-\w+|format-(?:table|list|wide|custom|hex)|"
    r"out-(?:null|string|host|default|gridview|printer)|clear-host|invoke-item"
)
#: Aliases of those, and keywords: none starts a program.
_PS_READS = frozenset(
    "cat gc type ls dir gci gi gp echo write pwd gl ps gps select sls where ? sort measure ft fl "
    "fw group diff compare foreach % cls clear sleep h history man help gm gcm gal gv ipmo ipcsv "
    "oh ii rvpa cvpa kill spps set sv "
    "if elseif else for in while until do switch try catch finally trap function filter param "
    "begin process end return throw break continue exit class enum using data".split()
)
_CMDLET_RE = re.compile(r"[a-z]+-[a-z]\w*")
_PROGRAM_RE = re.compile(r"[a-z_][\w.+-]*")
#: Windows tools bash has no equivalent of, which write the paths they name.
_WINDOWS_WRITERS = frozenset(
    "bitsadmin certutil cipher esentutl expand fsutil makecab mklink replace".split()
)
#: Programs that write only the file named after one switch.
_WRITING_SWITCH = {
    "icacls": re.compile(r"/{1,2}save", re.IGNORECASE),
    "sort": re.compile(r"[-/]{1,2}o\w*", re.IGNORECASE),
}
_COPY_TOOLS = ("robocopy", "xcopy")
#: Windows programs started from bash as readily as from ``cmd``.
BASH_TOOLS = frozenset({*_COPY_TOOLS, "forfiles", "icacls"})
_WINDOWS_READ_FLAG_RE = re.compile(r"[-/]{1,2}(?:hashfile|dump|verify)", re.IGNORECASE)
_TOOL_SWITCH_RE = re.compile(r"(?:/{1,2}-?|-)[A-Za-z?]\w*(?::.*)?", re.DOTALL)
_URL_RE = re.compile(r"[A-Za-z][\w+.-]+://")

#: Remove-Item and friends: parameters whose value is a path. PowerShell accepts
#: any unambiguous prefix (``-Dest``, ``-Lit``).
_PS_PATHS = (
    *("path", "literalpath", "lp", "pspath", "filepath", "outfile"),
    *("destination", "destinationpath"),
)
#: Parameters whose value is not one. Exact names only: a prefix that swallowed
#: a real operand would fail open. A value read as an operand only adds a target,
#: so no verb may take just the first word it is given for its path.
_PS_VALUES = frozenset(
    "filter include exclude stream credential erroraction ea warningaction wa errorvariable ev "
    "value encoding inputobject width delimiter".split()
)
#: One switch, or several run together: ``/s``, ``//s``, ``/s/q``, ``/a:h``.
_CMD_SWITCH_RE = re.compile(r"(?:/{1,2}-?[A-Za-z?](?::[^/\s]*)?)+")
#: ``cmd``'s own command line up to the text it runs: ``/c``, ``//c``, ``/d/crd``.
_CMD_RUN_RE = re.compile(r"(?:/{1,2}[a-bd-jl-qs-z](?::\w+)?)*/{1,2}[ckr](.*)", re.I | re.S)
#: ``cd..``, ``rd/s``, ``cd\\x``: ``cmd`` needs no space after its own verbs.
_CMD_GLUED_RE = re.compile(r"(cd|chdir|rd|rmdir|del|erase|move|copy)([./\\].*)", re.I | re.S)
_PS_FLAG_RE = re.compile(r"(?:--?|/)([A-Za-z?]+)")
_PS_SWITCHES = ("sta", "mta", "login", "l", "interactive", "i", "help", "h", "?")

#: Stands for an operand this module cannot read. ``resolve`` ranks a delete or a
#: write to it as it ranks one to any other substitution.
UNKNOWN_VALUE = "native-shell-value"
_UNREADABLE = f'"$({UNKNOWN_VALUE})"'


class Translation(NamedTuple):
    """``script`` for bash's walk, and why any of the text could not be read."""

    script: str = ""
    unresolved: str = ""


class _Word(NamedTuple):
    text: str
    opaque: bool = False  # holds a variable or a sub-expression
    more: bool = False  # follows a comma: the same PowerShell argument
    quoted: bool = False  # starts with a quote, so it is no parameter or switch
    string: tuple[int, int] | None = None  # where in the text, if one quoted string


class _Statement(NamedTuple):
    words: list[_Word]
    writes: list[tuple[str, _Word]]
    end: str
    inner: tuple[str, ...] = ()  # the text of each ``$(…)`` inside a string


class _Place(NamedTuple):
    """Where the native shell stands, in Guard's spelling."""

    drive: str = ""  # ``/c``, or empty where paths have no drives
    folder: str | None = None  # ``None`` once it cannot be known

    def moved(self, line: str) -> _Place:
        """The place after a translated ``cd``, ``pushd`` or ``popd``."""
        if not self.drive:
            return self
        to = shlex.split(line)[1:]
        if line.startswith("popd") or not to or "$(" in to[0] or to[0].startswith("~"):
            return self._replace(folder=None)
        text = hostpath.internal(to[0])
        if (rooted := re.match(r"/[a-z](?=/|$)", text)) is not None:
            return _Place(rooted[0], os.path.normpath(text))
        if text.startswith("/") or self.folder is None:
            return self._replace(folder=None)
        return self._replace(folder=os.path.normpath(f"{self.folder}/{text}"))


_CD_LINE_RE = re.compile(r"(?:cd|pushd|popd)(?: |$)")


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
    inner: list[str] = []
    started = opaque = quoted = more = bare = False
    redirect = quote = ""
    begun = 0
    closed = True
    escape = "`" if powershell else "^"
    separators = ";\n|&(){}" if powershell else "\n|&()"
    blanks = " \t\r" if powershell else " \t\r,;"

    def flush() -> None:
        nonlocal started, opaque, quoted, more, redirect, bare
        if started:
            span = (begun, i) if quoted and not bare else None
            word = _Word("".join(chars), opaque, more, quoted, span)
            if redirect:
                writes.append((redirect, word))
                redirect = ""
            else:
                words.append(word)
            more = False
        chars.clear()
        started = opaque = quoted = bare = False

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
            elif c == "$" and text[i : i + 1] == "(" and powershell and quote == '"':
                end = _closing(text, i)
                closed &= end < len(text)
                inner.append(text[i + 1 : end])
                i = end + 1
            else:
                chars.append(c)
        elif c == '"' or (c == "'" and powershell):
            bare |= started
            if not started:
                quoted, begun = True, i - 1
            quote, started = c, True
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
            out.append(_Statement(words, writes, c, tuple(inner)))
            words, writes, inner, more, redirect = [], [], [], False, ""
        elif c == "@" and powershell and not started:
            # ``@p`` passes whatever ``$p`` holds; ``@(`` and ``@{`` build a value.
            opaque = started = True
            chars.append(c)
        elif c == "," and powershell:
            flush()
            more = True
        elif c in blanks:
            flush()
        else:
            chars.append(c)
            started = bare = True
    flush()
    out.append(_Statement(words, writes, "", tuple(inner)))
    return out, closed and not quote


def _closing(text: str, start: int) -> int:
    """Where the PowerShell parenthesis at ``start`` closes; ``len(text)`` if never."""
    depth, quote, k = 0, "", start
    while k < len(text):
        c = text[k]
        if c == "`" and quote != "'":
            k += 1
        elif quote:
            quote = "" if c == quote else quote
        elif c in "'\"":
            quote = c
        elif c in "()":
            depth += 1 if c == "(" else -1
            if not depth:
                return k
        k += 1
    return len(text)


def _may_run(text: str, statements: Sequence[_Statement]) -> str:
    """``text`` without the strings that PowerShell plainly only prints.

    Any other string stays, because a later command may run it: one that is piped,
    assigned, inside brackets, or given to a command that does more than print.
    """
    depth = 0
    printed: list[tuple[int, int]] = []
    for statement in statements:
        words = statement.words
        alone = not (depth or statement.inner or statement.writes)
        if alone and words and statement.end in ("", ";", "\n"):
            if _PS_PRINTS_RE.fullmatch(words[0].text.casefold()):
                printed += [w.string for w in words[1:] if w.string is not None]
        depth += (statement.end in ("(", "{")) - (statement.end in (")", "}"))
    for begin, end in reversed(printed):
        text = f"{text[:begin]}''{text[end:]}"
    return text


def _at_drive_root(text: str, at: _Place) -> list[str]:
    """``text`` as Windows reads its ``..``: from the text alone, before looking at
    the disk, and never past the root of the drive.

    Both readings when ``..`` follows a name, because the walk that ranks them
    follows a link there and Windows does not.
    """
    if ".." not in text.split("/"):
        return [text]
    rooted = re.match(r"(?:[A-Za-z]:|/[a-z](?=/)|//[^/]+/[^/]+)(?=/)", text)
    if rooted is not None:
        anchor, names = rooted[0], text[rooted.end() :].split("/")
    elif not at.drive or re.match(r"[/~]|[A-Za-z]:", text) or at.folder is None:
        return [text]
    else:
        anchor, names = at.drive, [*at.folder.split("/")[2:], *text.split("/")]
    kept: list[str] = []
    past = False
    for name in names:
        if name == "..":
            past |= not kept
            del kept[-1:]
        elif name not in ("", "."):
            kept.append(name)
    lexical = "/".join((anchor, *kept)) + ("" if kept else "/")
    if past:
        return [lexical]
    leading = re.match(r"(?:\.{1,2}/)*(?:\.\.$)?", text) if rooted is None else None
    return [text] if leading and ".." not in text[leading.end() :].split("/") else [text, lexical]


def _bash_words(word: _Word, powershell: bool, at: _Place) -> list[str]:
    """``word`` as bash words naming the same files; none for the null device."""
    if word.text.casefold() in ("nul", "$null", "con"):
        return []
    if word.opaque:
        return [_UNREADABLE]
    # ``\??\C:\x`` is the NT namespace prefix, which :func:`hostpath.internal`
    # reads only with two backslashes; one slash past the separator is a drive-
    # rooted name.
    raw = re.sub(r"^\\\?\?\\", lambda _m: "\\\\?\\", word.text)
    text = raw.replace("\\", "/")
    if powershell:
        text = re.sub(r"^.*?filesystem::", "", text, flags=re.IGNORECASE)
    else:
        text = re.sub(r"(?<![^/])\*\.\*(?![^/])", "*", text)  # cmd's "every name"
    found = [text]
    if at.drive and re.match(r"/(?!/)", text):
        # ``\Users\me`` is on the current drive, a one-letter first folder included.
        # Only ``/d/x`` can also be bash's spelling of ``D:/x``, which it rewrites
        # for a program's arguments but not inside quoted text: rank both.
        mount = re.match(r"/([A-Za-z])(?=/|$)", word.text)
        if mount is None:
            found = [at.drive + text]
        elif mount[1].lower() != at.drive[1:]:
            found = [at.drive + text, text]
    found = [reading for name in found for reading in _at_drive_root(name, at)]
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
            into = named if path else positional
            into = dest if path in ("destination", "destinationpath") else into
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


def _cmd_start(words: Sequence[_Word], names: Sequence[str]) -> int:
    """Where the command starts after ``if exist x``, ``do``, ``else`` or ``start``."""
    k = 0
    while k < len(words) and names[k] in _CMD_PREFIXES:
        head = names[k]
        k += 1
        rest = [w.text.casefold() for w in words[k:]]
        if head == "for":
            return len(words)  # its command follows ``do``, in the next statement
        if head == "if":
            while rest and rest[0] in ("/i", "//i", "not"):
                k, rest = k + 1, rest[1:]
            if rest and rest[0] in ("exist", "defined", "errorlevel", "cmdextversion"):
                k += 2
            elif rest:
                k += 1 if "==" in rest[0].strip("=") else 3
        elif head == "start":
            while k < len(words) and (words[k].quoted or _TOOL_SWITCH_RE.fullmatch(words[k].text)):
                k += 1
    return k


def _program(name: str, args: Sequence[_Word]) -> list[str]:
    """The same program with the same words, as bash would start it."""
    if not _PROGRAM_RE.fullmatch(name):
        return []
    words = (_UNREADABLE if w.opaque else shlex.quote(w.text) for w in args)
    return [" ".join((shlex.quote(name), *words))]


def _tool(name: str, args: Sequence[_Word], powershell: bool, at: _Place) -> list[str]:
    """``robocopy``, ``xcopy`` and :data:`_WINDOWS_WRITERS`."""
    switches = {w.text.casefold().lstrip("/-") for w in args if _TOOL_SWITCH_RE.fullmatch(w.text)}
    paths = [w for w in args if not _TOOL_SWITCH_RE.fullmatch(w.text)]
    if len(paths) < 2:  # ``/c`` is a whole drive to bash, and no switch of its own
        paths += [w for w in args if re.fullmatch(r"/(?:[a-z]|tmp)", w.text)]
    if name not in _COPY_TOOLS:
        if any(_WINDOWS_READ_FLAG_RE.fullmatch(w.text) for w in args):
            return []
        return _overwrites(paths, powershell, at)
    ends = [_bash_words(w, powershell, at) or ["/dev/null"] for w in paths[:2]]
    if not ends:
        return []
    copy = "rsync -a --delete --" if switches & {"mir", "purge"} else _COPY_TREE
    sources, dests = ends[0], ends[1] if len(ends) > 1 else ["."]
    lines = [f"{copy} {source} {dest}" for source in sources for dest in dests]
    if _UNREADABLE in dests:
        lines.append(f"{_WRITE} {_UNREADABLE}")
    if switches & {"mov", "move"}:
        lines += [f"{_DELETE} {source}" for source in sources]
    return lines


def _overwrites(words: Sequence[_Word], powershell: bool, at: _Place) -> list[str]:
    """Each literal path in ``words``, as overwritten.

    Only what looks like a path: ``Stop-Process -Name node`` names no file.
    """
    return [
        f"{_PUT} {name}" for w in words if _is_path(w) for name in _bash_words(w, powershell, at)
    ]


def _is_path(word: _Word) -> bool:
    """Is ``word`` literal text that looks like a path?"""
    if word.opaque or _URL_RE.match(word.text):
        return False
    return re.search(r"[\\/~]|\.[A-Za-z]", word.text) is not None


#: The names ``forfiles`` fills in, one per file the mask matched.
_FORFILES_NAME_RE = re.compile(r"@(?:file|fname|ext|path|relpath|isdir|fsize|fdate|ftime)\b", re.I)


def _forfiles(args: Sequence[_Word], at: _Place, deletes: bool) -> Translation:
    """The command text a ``forfiles`` callback runs for each file it matches.

    ``@path`` and the other names stand for the file being visited, which is not
    known until the command runs. They become variables neither native shell can
    read, so a callback that deletes, moves or overwrites takes the same rating
    as that text written directly (review round 3, MAJOR 1).
    """
    for k, word in enumerate(args):
        if word.quoted:
            continue
        # ``/c/Users/me`` is the drive mount in Guard's spelling, not a switch of
        # the kind followed by a separator; ``/c:`` and ``-c"…"`` are switches.
        flag = re.fullmatch(r"[-/]{1,2}c(?::?((?!/).*))?", word.text, re.I | re.S)
        if flag is None:
            continue
        if flag[1]:
            callback = word._replace(text=flag[1])
        elif k + 1 < len(args):
            callback = args[k + 1]
        else:
            return Translation()
        if callback.opaque:
            reason = "forfiles runs text that deletes (not resolved)" if deletes else ""
            return Translation(unresolved=reason)
        text = _FORFILES_NAME_RE.sub(lambda m: f"%{m[0][1:]}%", callback.text)
        return _script(text, False, at)
    return Translation()


def _recursive_delete(word: _Word, at: _Place) -> list[str]:
    """``del /s DIR\\PATTERN``: every matching file below ``DIR``."""
    if word.opaque:
        return [f"{_DELETE} {_UNREADABLE}"]
    folder, slash, pattern = word.text.replace("\\", "/").rpartition("/")
    folder = folder + "/" if slash and (not folder or folder.endswith(":")) else folder or "."
    pattern = "*" if pattern in ("*.*", "") else pattern.replace("[", "\\[")
    lines = [
        f"find {name} -iname {shlex.quote(pattern)} -delete"
        for name in _bash_words(_Word(folder), False, at)
    ]
    if re.search(r"[*?]", pattern) is None:  # a folder's name empties that folder
        lines += [f"{_DELETE} {name}" for name in _bash_words(word, False, at)]
    return lines


def _translate(
    statement: _Statement, powershell: bool, at: _Place, deletes: bool, called: bool = False
) -> tuple[list[str], str]:
    """One statement's bash commands, and why it could not be read.

    ``called``: it follows PowerShell's ``&``, so a quoted first word is a command.
    """
    words = statement.words
    lines = [
        f"{op} {name}"
        for op, word in statement.writes
        for name in _bash_words(word, powershell, at)
    ]
    if powershell:
        # ``$x = Remove-Item y``, ``return Remove-Item y``, ``. Remove-Item y``
        while len(words) > 1 and (words[0].opaque or words[0].text in ("=", "return", ".")):
            glued = re.fullmatch(r"\$[\w:]+=(.+)", words[0].text, re.S)  # ``$x=Remove-Item y``
            words = [*([_Word(glued[1])] if glued and "$" not in glued[1] else []), *words[1:]]
            if glued:
                break
    elif words and not words[0].quoted:
        head = words[0].text.lstrip("@")
        glued = _CMD_GLUED_RE.fullmatch(head)
        words = [*map(_Word, glued.groups() if glued else (head,)), *words[1:]]
        if words[0].text.casefold() in _CMD_PREFIXES:  # ``do @del x``, ``if exist y @rd y``
            words = [w if w.quoted else w._replace(text=w.text.lstrip("@")) for w in words]
    verbs = _PS_VERBS if powershell else _CMD_VERBS
    names = [re.split(r"[\\/]", w.text)[-1].casefold().removesuffix(".exe") for w in words]
    start = 0
    if not powershell and names and names[0] in _CMD_PREFIXES:
        # A verb before a shell: ``if exist C:\x\bash.exe del y`` runs ``del``.
        hits = [k for known in (verbs, _ALL_SHELLS) for k, n in enumerate(names) if n in known]
        hits += [k for k, n in enumerate(names) if n.endswith(_BATCH)]
        start = hits[0] if hits else _cmd_start(words, names)
    if start >= len(words) or words[start].opaque:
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
        return [*lines, f". {_bash_words(words[start], powershell, at)[0]}"], ""
    if name == "forfiles":
        run = _forfiles(args, at, deletes)
        return [*lines, *([run.script] if run.script else [])], run.unresolved
    if name in _RUNS_TEXT:
        # Text held in a variable, or piped in, was written elsewhere in the command.
        named_here = DELETE_WORD_RE.search(" ".join(w.text for w in args)) is not None
        if named_here or (deletes and (not args or any(w.opaque for w in args))):
            return lines, f"{name} runs text that deletes (not resolved)"
        if name in ("start-process", "saps", "start") and powershell:
            named, args, _dest, _append = _ps_operands(args)
            run = [w for w in (*named, *args) if not (w.opaque and not named)]
            if run and not run[0].opaque:
                program = re.split(r"[\\/]", run[0].text)[-1].casefold().removesuffix(".exe")
                rest = [w._replace(text=t) for w in run[1:] for t in w.text.split() or [""]]
                if program in _COPY_TOOLS:
                    return [*lines, *_tool(program, rest, powershell, at)], ""
                return [*lines, *_program(program, rest)], ""
        return lines, ""
    if name in _COPY_TOOLS or name in _WINDOWS_WRITERS:
        return [*lines, *_tool(name, args, powershell, at)], ""
    if (writes := _WRITING_SWITCH.get(name)) is not None:
        saved = [b for a, b in zip(args, args[1:]) if writes.fullmatch(a.text)]
        lines += [f"{_WRITE} {path}" for w in saved for path in _bash_words(w, powershell, at)]
    verb = verbs.get(name)
    if powershell and name in ("curl", "wget"):  # aliases of iwr in Windows PowerShell
        if any(re.match(r"-outf", w.text, re.IGNORECASE) for w in args if not w.quoted):
            verb = _PUT_OUTFILE
    if verb is None:
        if powershell and _CMDLET_RE.fullmatch(name):
            if _PS_READ_RE.fullmatch(name):
                return lines, ""
            named, args, dest, _append = _ps_operands(args)
            return [*lines, *_overwrites([*named, *args, *dest], powershell, at)], ""
        if name in (_PS_READS if powershell else _CMD_READS):
            return lines, ""
        expression = powershell and (
            (words[start].quoted and not called) or re.match(r"\.\w", words[start].text)
        )
        return [*lines, *([] if expression else _program(name, args))], ""
    named: list[_Word] = []
    dest: list[_Word] = []
    if powershell:
        named, args, dest, append = _ps_operands(args)
        verb = _APPEND if append and verb == _WRITE else verb
        folder = [w for w in args if w.text.casefold() in ("directory", "container")]
        if verb == _PUT and folder:
            verb, args = _MKDIR, [w for w in args if w not in folder]
        if verb == _COPY and any(
            not w.quoted
            and re.fullmatch(r"-r(?:e|ec|ecu|ecur|ecurs|ecurse)?(?::.*)?", w.text, re.I)
            for w in words[start + 1 :]
        ):
            verb = _COPY_TREE
    else:
        switches = [w for w in args if not w.quoted and _CMD_SWITCH_RE.fullmatch(w.text)]
        args = [w for w in args if w not in switches]
        if verb == _DELETE and name in ("del", "erase"):
            if any(re.search(r"/s", w.text, re.IGNORECASE) for w in switches):
                found = [line for w in args for line in _recursive_delete(w, at)]
                return [*lines, *(found or [f"{_DELETE} {_UNREADABLE}"])], ""
        if verb == _CD and args:
            # ``cmd`` takes the rest of the line, blanks included, as one name.
            args = [_Word(" ".join(w.text for w in args), any(w.opaque for w in args))]
            target = hostpath.internal(hostpath.rooted(args[0].text, at.folder or at.drive))
            moves_drive = any(w.text.lower() in ("/d", "//d") for w in switches)
            if at.drive and not moves_drive and re.match(r"/[a-z]/", target):
                if not target.startswith(at.drive + "/"):
                    return lines, ""  # without ``/d`` the shell stays where it was
    if verb == _PUT and any(w.text.casefold() in ("directory", "container") for w in args):
        verb = _MKDIR  # makes a folder, and leaves one that is there alone
    if verb in (_WRITE, _APPEND, _PUT, _MKDIR) and powershell:
        # ``Set-Content PATH VALUE``: the path is named or comes first, unless the
        # value of a parameter this module does not know does.
        first = [] if named else args[:1]
        args = first + [w for w in args[len(first) :] if _is_path(w) or (first and w.more)]
    elif verb == _PUT_OUTFILE:
        if not named:
            return lines, ""
        verb, args = _PUT, []
    elif verb == _PUT_DEST:
        # ``-Path`` is read; without a destination the archive opens right here.
        rest = args if named else args[1:]
        into = dest or [w for w in rest if w.opaque or _is_path(w)] or rest[:1]
        splat = [w for w in args if w.opaque and w.text.startswith("@")]
        verb, named, args, dest = _PUT, splat, into or [_Word(".")], []
    elif verb == _RENAME:
        old = (named or args)[:1]
        new = (args if named else args[1:])[:1]
        if old and new and not (old[0].opaque or new[0].opaque):
            # The new name is in the old one's folder, wherever the shell stands.
            folder, slash, _leaf = old[0].text.replace("\\", "/").rpartition("/")
            new = [new[0]._replace(text=folder + slash + new[0].text)]
        verb, named, args, dest = _MOVE, [], [*old, *new], []
    operands = [*named, *args, *dest]
    if statement.end == "(":  # ``Remove-Item (Join-Path a b)``: an expression
        operands.append(_Word("", opaque=True))
    copies = verb in (_COPY, _COPY_TREE, _MOVE)
    found = [
        name
        for word in operands
        # Copying the null device is how ``cmd`` empties a file.
        for name in _bash_words(word, powershell, at) or (["/dev/null"] if copies else [])
    ]
    if copies and found and len(operands) > 1 and operands[-1].opaque:
        lines.append(f"{_WRITE} {_UNREADABLE}")  # written over, wherever that is
    if any(w.opaque and w.text.startswith("@") for w in operands):
        lines.append(f"{_WRITE} {_UNREADABLE}")
    if operands and not found:
        return lines, ""  # only the null device
    if verb == _PUT and _UNREADABLE in found:
        verb = _WRITE  # ranked as any other write to a place nobody can name
    if verb in (_WRITE, _APPEND, _PUT):
        return [*lines, *(f"{verb} {name}" for name in found or [_UNREADABLE])], ""
    if verb == _MKDIR:
        return ([*lines, " ".join((verb, *found))] if found else lines), ""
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
    at = _place(cwd)
    if start_in:
        word = _Word(start_in, opaque=any(c < "\t" for c in start_in))
        first = "cd " + (_bash_words(word, powershell, at) or [_UNREADABLE])[0]
        found = _script(text, powershell, at.moved(first))
        return found._replace(script="\n".join(filter(None, (first, found.script))))
    return _script(text, powershell, at)


def tool(name: str, args: Sequence[tuple[str, bool]], cwd: str | None) -> Translation:
    """One of :data:`BASH_TOOLS` started from bash, with its ``(text, opaque)`` words."""
    words = [_Word(name), *(_Word(text, opaque) for text, opaque in args)]
    deletes = any(DELETE_WORD_RE.search(w.text) for w in words)
    lines, unresolved = _translate(_Statement(words, [], ""), False, _place(cwd), deletes)
    return Translation("\n".join(lines), unresolved)


def _place(cwd: str | None) -> _Place:
    drive = re.match(r"/[a-z](?=/|$)", cwd or "") if hostpath.active() else None
    return _Place() if drive is None else _Place(drive[0], cwd)


def _script(text: str, powershell: bool, at: _Place) -> Translation:
    """:func:`translate`, for a shell that already stands at ``at``."""
    statements, closed = _statements(text, powershell)
    deletes = DELETE_WORD_RE.search(text) is not None
    lines: list[str] = []
    unresolved = ""
    if deletes and not closed:
        unresolved = "a native shell command with an unclosed quote deletes (not resolved)"
    elif powershell and (
        _METHOD_DELETE_RE.search(_may_run(text, statements))
        or (deletes and _RUNS_STRING_RE.search(text))
        # Walked below as well, which can only rank it higher.
        or any(DELETE_WORD_RE.search(part) for s in statements for part in s.inner)
    ):
        unresolved = "a PowerShell expression deletes (not resolved)"
    called = False
    for statement in statements:
        for part in statement.inner:
            nested = _script(part, powershell, at)
            lines += filter(None, (nested.script,))
            unresolved = unresolved or nested.unresolved
        found, reason = _translate(statement, powershell, at, deletes, called)
        called = statement.end == "&"
        head = statement.words[0].text if statement.words else ""
        if not powershell and re.fullmatch(r"[A-Za-z]:", head):
            found = [*found, f"cd {_UNREADABLE}"]  # that drive's own current directory
            at = _Place("/" + head[0].lower()) if at.drive else at
        else:
            for line in filter(_CD_LINE_RE.match, found):
                at = at.moved(line)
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
