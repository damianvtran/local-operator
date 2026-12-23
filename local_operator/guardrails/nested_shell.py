"""The commands a command line hands to another shell, for a check that reads text.

WHY. ``git commit`` in a heredoc, piped from ``echo`` or given to ``eval`` commits
exactly what a plain one does, but the secret scan read only the outermost line and
``bash -c``. The delete rating has followed such scripts for a long time, so this
module asks :mod:`resolve` the same questions with the same functions: where a line
splits, which heredoc belongs to which piece, what a pipe carries, what a shell's
arguments mean. It ranks nothing, and it is not a second parser.

WHY NOT THE RATING'S OWN WALK. That walk expands variables, looks files up and reads
a command several ways to find its worst case, and it gives up on a script it cannot
fully read. The scan wants the opposite there: ``bash -c "git commit -m \\"$MSG\\""`` is
a commit whatever the message says.

WHAT IS READ. Text that stands in the command itself, however it reaches the shell. A
filter on the way (``cat <<E | sed … | bash``) is taken to hand its input on unchanged,
as the rating takes it. A variable, another program's output, a file or a download is
not readable, and is left alone: :meth:`NestedScripts.scripts` returns what can be read
and says nothing of the rest.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import NamedTuple

from local_operator.guardrails import hostpath, native_shell
from local_operator.guardrails.resolve import (
    _ANSI_RE,
    _APPEND_RE,
    _ASSIGN_RE,
    _COMPOUND_CLOSER_OF,
    _MAX_PEEL_DEPTH,
    _NON_SHELL_CONSUMERS,
    _PREFIX_WORDS,
    _SHELL_C_WORDS,
    Expanded,
    _decode_ansi_c,
    _fd_redirect_merge,
    _peel_wrappers,
    _PipeFlow,
    _RawWord,
    _redirects_stdout_to_file,
    _shell_call,
    _strip_grouping,
    _strip_trailing_redirects,
    lex,
    scan,
)

#: How many times its own length one ``printf`` may print here. It repeats its
#: format for every argument, so what it prints can grow with the length squared.
_MAX_PRINTF_GROWTH = 32
#: File names under which a shell finds its own standard input.
_STDIN_FILES = frozenset({"-", "/dev/stdin", "/dev/fd/0"})
#: What the outer shell takes out of a heredoc whose delimiter is not quoted.
_HEREDOC_ESCAPE_RE = re.compile(r"\\(?:([$`\\])|\n)")
#: What each group or compound command ends with.
_CLOSER_OF = {"(": ")", "{": "}", **_COMPOUND_CLOSER_OF}
#: One word that opens a group (captured) or stands in front of one.
_OPENER_RE = re.compile(
    r"\s*(?:(\(|(?:\{|if|case|for|select|while|until)(?=\s))"
    r"|(?:!|time(?:\s+-p)?|do|then|else|elif)(?=\s))"
)
_CLOSER_RE = re.compile(r"\s*(\}|fi|done|esac)(?=[\s)]|$)")
#: What stands between two words when the second is the file of a redirect.
_REDIRECT_TO_RE = re.compile(r"[<>][-|&]?\s*\Z")
#: How far out a closer looks for its opener. Only text bash rejects needs more.
_MAX_UNMATCHED = 64
_SUBSTITUTION_RE = re.compile(r"[$<>]\(|`")
_ECHO_FLAG_RE = re.compile(r"-[neE]+")
_CONVERSION_RE = re.compile(r"%(?:%|[-+ #0]*[\d*]*(?:\.[\d*]*)?[A-Za-z])")


def _opening(text: str) -> tuple[list[str], int]:
    """The groups and compound commands that start with a piece, and where its command does.

    ``((`` counts as two subshells. Bash reads it so unless it is arithmetic, and that
    has no command in it and closes both again.
    """
    found: list[str] = []
    at = 0
    while (head := _OPENER_RE.match(text, at)) is not None:
        found += [head[1]] if head[1] else []
        at = head.end()
    return found, at


def _ending(text: str) -> tuple[int, list[str]]:
    """Where the command in ``text`` ends, and the closers from the first ``)`` after it.

    Bash takes redirects after a closer, and then more closers: ``ls > a) > b) fi``. A
    ``)`` with anything else behind it closes nothing, it ends a ``case`` pattern.
    """
    end, closers = len(text), list[str]()
    if ")" not in text:
        return end, closers
    spans: list[tuple[int, int]] = []
    scan(text, spans=spans, decode=_decoded)
    opened = last = 0
    for start, stop in spans:
        word = text[start:stop]
        if word == ")" and not opened:
            end = end if closers else start
            closers.append(word)
        elif closers and word in _CLOSER_OF.values():
            closers.append(word)
        elif not (closers and _REDIRECT_TO_RE.search(text[last:start])):
            end, closers = len(text), []
            opened += (word == "(") - (word == ")")
        last = stop
    return end, closers


def bare_command(text: str) -> str:
    """``text`` without the grouping around it: ``(git add .) 2>&1`` is ``git add .``.

    Also without ``NAME=$(…)`` in front, whose words are not this command's.
    """
    text = text[_opening(text)[1] :]
    end, closers = _ending(text)
    bare = _strip_grouping(text[:end])
    if _ASSIGN_RE.match(bare) and _SUBSTITUTION_RE.search(bare):
        spans: list[tuple[int, int]] = []
        scan(bare, spans=spans, decode=_decoded)
        at = 0
        for start, stop in spans:
            if not _ASSIGN_RE.match(bare[start:stop]):
                break
            at = stop
        bare = bare[at:].lstrip()
    ends = _strip_trailing_redirects(bare)
    inner = _strip_grouping(ends)
    return bare if inner == ends and not closers else inner


def _closers(text: str) -> list[str]:
    """Every closer in a piece. The lexer cuts before a word that is one, so those lead."""
    found: list[str] = []
    at = _opening(text)[1]
    while (head := _CLOSER_RE.match(text, at)) is not None:
        found.append(head[1])
        at = head.end()
    return found + _ending(text[at:])[1]


class Script(NamedTuple):
    """Text a piece runs as a script."""

    text: str
    #: Run by the calling shell itself (``eval``, ``source``), so a ``cd`` in it lasts.
    here: bool = False


class _Open(NamedTuple):
    """A group or compound command that has not ended yet."""

    closer: str
    cwd: str  #: Where the shell stood when it began
    child: bool  #: It is a process of its own, so a ``cd`` in it does not last


class _Words(NamedTuple):
    """A piece's program and arguments, past keywords, assignments and wrappers."""

    program: str = ""
    raw: Sequence[_RawWord] = ()
    herestrings: Sequence[_RawWord] = ()
    from_xargs: bool = False


class NestedScripts:
    """A command line split into pieces, and the scripts each piece runs."""

    def __init__(self, command: str, depth: int = 0) -> None:
        lexed = lex(command, split_substitutions=False)
        if lexed.open:  # no telling where a substitution ends
            lexed = lex(command)
        literal = {
            (owner, command[start:end].removesuffix("\n"))
            for start, end, owner in lexed.quoted_body_spans
        }
        # A body inside a complete ``$(…)`` is read with the word holding it.
        bodies = [
            [
                body if (k, body) in literal else _HEREDOC_ESCAPE_RE.sub(r"\1", body)
                for body, nested in zip(owned, flags)
                if not nested
            ]
            for k, (owned, flags) in enumerate(zip(lexed.bodies, lexed.nested_bodies))
        ]
        self._depth = depth
        self._lines, self._bodies = _fd_redirect_merge(lexed.segments, bodies)
        self._flow = _PipeFlow(self._lines, exact=True)
        self._followed = 0
        self.pieces = [text for text, _piped, _op in self._lines]
        self._open: list[_Open] = []
        self._back_to: str | None = None

    def starts_in(self, index: int, cwd: str) -> str:
        """Where piece ``index`` runs, when the piece before it ended in ``cwd``.

        Bash runs a ``( … )``, each stage of a pipeline and a ``&`` job in a process
        of its own: a ``cd`` in one ends with it. Ask for every piece, in order.
        """
        here = self.ends_in(cwd)
        text, _piped, op = self._lines[index]
        fed = self._flow.piped_in[index]
        split_off = op in ("|", "&")
        openers, _at = _opening(text)
        self._open += (
            _Open(_CLOSER_OF[opener], here, child=fed or opener == "(") for opener in openers
        )
        self._back_to = here if split_off or (fed and not openers) else None
        for closer in _closers(text):
            if closer == ")" and self._open and self._open[-1].closer == "esac":
                continue  # a pattern on a line of its own
            if not any(entry.closer == closer for entry in self._open[-_MAX_UNMATCHED:]):
                continue
            while (ended := self._open.pop()).closer != closer:
                pass
            if split_off or ended.child:
                self._back_to = ended.cwd
        return here

    def ends_in(self, cwd: str) -> str:
        """Where the shell stands once the piece asked about last is done in ``cwd``."""
        return cwd if self._back_to is None else self._back_to

    def scripts(self, index: int, cwd: str) -> list[Script]:
        """What piece ``index``, run in ``cwd``, hands to a shell, as bash text."""
        words = self._words(index)
        name = words.program
        if name == "eval":
            args = [self._text(word) for word in words.raw]
            return [Script(" ".join(args[args[:1] == ["--"] :]), here=True)]
        if name in ("source", "."):
            return [Script(self._file(index, words, 0), here=True)] if words.raw else []
        if name in _SHELL_C_WORDS:
            call = _shell_call([self._text(word) for word in words.raw])
            if call.checks_only:
                return []
            if call.script is not None:
                return [Script(self._text(words.raw[call.script]))]
            if call.wants_c:
                return []
            if call.file is not None:
                return [Script(self._file(index, words, call.file))]
            return [Script(self._stdin(index, words))]
        native = native_shell.shell_name(name)
        if native is None:
            return []
        run = native_shell.command_text(native, [self._text(word) for word in words.raw])
        text = self._stdin(index, words) if run.text is None else run.text
        script = native_shell.translate(
            text, powershell=native != "cmd", cwd=cwd, start_in=run.start_in
        ).script
        return [Script(script)]

    def substitutions(self, index: int) -> list[str]:
        """The commands piece ``index`` runs for its own words: ``out=$(git push)``."""
        text = self._lines[index][0]
        if not _SUBSTITUTION_RE.search(text):
            return []
        words, redirects = scan(text, decode=_decoded)
        return [
            part.text
            for word in (*words, *(target for _op, target in redirects))
            for part in word.parts
            if part.kind in ("sub", "proc")
        ]

    # -- words -----------------------------------------------------------------
    def _words(self, index: int) -> _Words:
        line = self._lines[index][0]
        raw, _redirects = scan(bare_command(line), decode=_decoded)
        # From the whole line: ``(cd x && bash) <<< '…'`` feeds the group.
        redirects = scan(line, decode=_decoded)[1] if "<<<" in line else []
        names = ["".join(part.text for part in word.parts) for word in raw]
        at = 0
        while at < len(raw) and (
            names[at] in _PREFIX_WORDS or _ASSIGN_RE.match(names[at]) or _APPEND_RE.match(names[at])
        ):
            at += 1
        peeled, from_xargs = _peel_wrappers([Expanded(text=name) for name in names[at:]])
        if not peeled:
            return _Words()
        return _Words(
            hostpath.program_name(peeled[0].text),
            raw[len(raw) - len(peeled) + 1 :],
            [word for op, word in redirects if op == "<<<"],
            from_xargs,
        )

    def _text(self, word: _RawWord) -> str:
        """The word as the program gets it. What cannot be read stays as written."""
        out: list[str] = []
        for part in word.parts:
            if part.kind == "sub":
                out.append(self._output_of(part.text).rstrip("\n") or f"$({part.text})")
            else:
                out.append(f"<({part.text})" if part.kind == "proc" else part.text)
        return "".join(out)

    # -- where a script comes from ---------------------------------------------
    def _file(self, index: int, words: _Words, at: int) -> str:
        """The script file ``words.raw[at]``, when it is this command's own text."""
        parts = words.raw[at].parts
        if len(parts) == 1 and parts[0].kind == "proc":  # ``source <(echo …)``
            return self._output_of(parts[0].text)
        return self._stdin(index, words) if self._text(words.raw[at]) in _STDIN_FILES else ""

    def _stdin(self, index: int, words: _Words) -> str:
        own = self._fed(index, words)
        if own or words.from_xargs:
            return "".join(own)
        # Read only when a shell asks: most commands pipe nothing into one.
        while self._followed < index:
            self._follow(self._followed)
            self._followed += 1
        return "".join(self._flow.read(index))

    def _fed(self, index: int, words: _Words) -> list[str]:
        """The heredocs and here-strings of the piece itself."""
        herestrings = [self._text(word) for word in words.herestrings]
        return [text + "\n" for text in (*herestrings, *self._bodies[index])]

    def _follow(self, index: int) -> None:
        self._flow.enter(index, len(_opening(self.pieces[index])[0]))
        words = self._words(index)
        name = words.program
        printed: list[str] = []
        if _redirects_stdout_to_file(self._lines[index][0]):
            pass
        elif name in ("echo", "printf"):
            args = [self._text(word) for word in words.raw]
            printed = [_echoed(args) if name == "echo" else _formatted(args)]
        elif not (
            name in _SHELL_C_WORDS or name in _NON_SHELL_CONSUMERS or native_shell.shell_name(name)
        ):
            # As the rating reads it: ``cat``, ``tee`` or a filter hands its input on.
            printed = self._fed(index, words) or self._flow.arriving
        self._flow.leave(index, printed, len(_closers(self.pieces[index])))

    def _output_of(self, command: str) -> str:
        """What ``command`` prints, as far as its own text shows."""
        if self._depth >= _MAX_PEEL_DEPTH:
            return ""
        inner = NestedScripts(command, self._depth + 1)
        out: list[str] = []
        for index in range(len(inner.pieces)):
            inner._follow(index)
            if inner._lines[index][2] != "|" and not inner._flow.grouped:
                out += inner._flow.arriving
        return "".join(out)


def _echoed(args: Sequence[str]) -> str:
    """What bash's ``echo`` prints."""
    at, escapes, end = 0, False, "\n"
    while at < len(args) and _ECHO_FLAG_RE.fullmatch(args[at]):
        escapes = args[at].rfind("e") > args[at].rfind("E") or (escapes and "E" not in args[at])
        end = "" if "n" in args[at] else end
        at += 1
    text = " ".join(args[at:])
    return _readable(_decoded(text) if escapes else text) + end


def _formatted(args: Sequence[str]) -> str:
    """What bash's ``printf`` prints; every value counts as text."""
    args = args[args[:1] == ["--"] :]
    if not args or args[0].startswith("-v"):  # ``-v NAME`` prints nothing
        return ""
    literals = [_decoded(part) for part in _CONVERSION_RE.split(args[0])]
    conversions = _CONVERSION_RE.findall(args[0])
    values, at = args[1:], 0
    room = _MAX_PRINTF_GROWTH * sum(len(arg) + 1 for arg in args)
    out: list[str] = []
    while True:
        started = at
        out.append(literals[0])
        for conversion, literal in zip(conversions, literals[1:]):
            if conversion == "%%":
                out.append("%")
            elif at < len(values):
                value = values[at]
                out.append(_decoded(value) if conversion[-1] == "b" else value)
                at += 1
            out.append(literal)
        room -= len(args[0]) + 1
        if at == started or at >= len(values) or room < 0:
            return _readable("".join(out))


def _decoded(body: str) -> str:
    """An escaped text as the rating reads it, but never an error.

    One number that is no character must not hide the rest of the command. Bash drops
    the largest; what it writes for the others is in no name or command here.
    """

    def one(escape: re.Match[str]) -> str:
        try:
            text = _decode_ansi_c(escape[0])
        except (OverflowError, ValueError):
            return ""
        # Half of a character pair cannot be passed to a program or a file call.
        return "\ufffd" if "\ud800" <= text <= "\udfff" else text

    return _ANSI_RE.sub(one, body)


def _readable(text: str) -> str:
    """A shell drops NUL characters from a script it reads."""
    return text.replace("\0", "")
